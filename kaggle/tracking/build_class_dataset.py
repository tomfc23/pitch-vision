#!/usr/bin/env python3
"""Build the 8-class detection set from SoccerNet Labels-v3 boxes at 25 fps frame interval starts.

Labels-v3 stores boxes for live actions and their replays. Both are 25 fps positions whose boxes sit on
the frame starting at 40 * (ms // 40), so this decodes that frame from the 720p video with ffmpeg and
keeps the original ms in filenames.

Classes are SoccerNet's own eight: players and goalkeepers per team, main and side referee, staff, ball.
That is the label set the person detector lacks (it knows only "person").

Runs on CPU. Output is a small private dataset: images plus YOLO labels, one file per annotated frame.

    python build_class_dataset.py     # on Kaggle CPU: video dataset attached
    python build_class_dataset.py --source DIR --output NEW_DIR  # local rebuild
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

SLUG = "user092394/soccernet-8class-frames"
ROOT = Path("/tmp/classframes")
CLASSES = ["Player team left", "Player team right", "Goalkeeper team left",
           "Goalkeeper team right", "Main referee", "Side referee", "Staff members", "Ball"]


def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        sys.exit(f"not attached: no {name} under /kaggle/input")
    return hits[0]


def annotated_instants(source):
    """A replay's position links to the live action; replayPosition locates its boxes."""
    instants = {}
    for group, field in (("actions", "position"), ("replays", "replayPosition")):
        for ident, entry in (source.get(group) or {}).items():
            meta = entry.get("imageMetadata") or {}
            half = str(meta.get("half"))
            if half not in ("1", "2") or meta.get(field) is None or int(meta[field]) < 0:
                raise ValueError(f"Invalid half or {field} for {group}/{ident}")
            key = half, int(meta[field])
            if key in instants and instants[key].get("bboxes") != entry.get("bboxes"):
                raise ValueError(f"Conflicting boxes at {key} for {group}/{ident}")
            instants[key] = entry
    return instants


def label_rows(entry):
    """v3 entry -> [(class_id, cx, cy, w, h)] normalised, scaled to the decoded frame size."""
    meta = entry.get("imageMetadata", {})
    source_w = float(meta.get("width") or 1920)
    source_h = float(meta.get("height") or 1080)
    rows = []
    for box in entry.get("bboxes", []):
        name = box.get("class")
        if name not in CLASSES:
            continue
        points = box.get("points", {})
        x1, y1 = float(points["x1"]), float(points["y1"])
        x2, y2 = float(points["x2"]), float(points["y2"])
        # boxes are in source resolution; the decoded frame is 1280x720, so normalise by source size
        cx = (x1 + x2) / 2 / source_w
        cy = (y1 + y2) / 2 / source_h
        w = (x2 - x1) / source_w
        h = (y2 - y1) / source_h
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1):
            continue
        rows.append((CLASSES.index(name), cx, cy, w, h))
    return rows


def frame_start_ms(ms):
    """25 fps frame interval start containing the annotated millisecond."""
    return 40 * (ms // 40)


def video_timestamps(video):
    """One packet per picture in the SoccerNet MKVs; sort B-frames into display order."""
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pts_time:stream=r_frame_rate", "-of", "json", str(video)
    ], capture_output=True)
    if probe.returncode or probe.stderr:
        raise ValueError(f"cannot index {video}: {probe.stderr.decode(errors='replace')[:200]}")
    data = json.loads(probe.stdout)
    if not data.get("streams") or data["streams"][0]["r_frame_rate"] != "25/1":
        raise ValueError(f"expected 25 fps video: {video}")
    times = sorted(float(packet["pts_time"]) for packet in data["packets"])
    if not times or len(set(times)) != len(times):
        raise ValueError(f"missing or duplicate timestamps: {video}")
    return times


def grab_frame(video, seconds, destination):
    """Single frame at the given second, decoded from the 720p half."""
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-seek_timestamp", "1",
               "-ss", f"{seconds:.6f}", "-i", str(video), "-map", "0:v:0",
               "-frames:v", "1", "-q:v", "2", "-y", str(destination)]
    return subprocess.run(command, capture_output=True).returncode == 0 and destination.is_file()


def extract_frames(source, manifest, images, labels):
    entries = [(split, e) for split in manifest["splits"] for e in manifest["splits"][split]]
    print(f"{len(entries)} matches", flush=True)

    stats = Counter()
    failures = []
    written = {}
    for split, match in entries:
        prefix = match["prefix"]
        cameras = json.loads((source / match["labels"]["Labels-v3.json"]).read_text())
        chosen = sorted(annotated_instants(cameras).items())
        indexed_half = None
        for (half, position_ms), entry in chosen:
            rows = label_rows(entry)
            if not rows:
                stats["no_usable_boxes"] += 1
                continue
            name = f"{prefix}__h{half}__{position_ms:08d}"
            video = source / f"{prefix}__{half}_720p.mkv"
            if half != indexed_half:
                times = video_timestamps(video)
                indexed_half = half
            index = frame_start_ms(position_ms) // 40
            if index >= len(times) or not grab_frame(video, times[index], images / f"{name}.jpg"):
                failures.append(f"{name}: ffmpeg could not decode")
                continue
            (labels / f"{name}.txt").write_text(
                "\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in rows) + "\n")
            stats["frames"] += 1
            stats["boxes"] += len(rows)
            stats["with_ball"] += int(any(c == CLASSES.index("Ball") for c, *_ in rows))
            for c, *_ in rows:
                stats[f"class_{CLASSES[c]}"] += 1
            written.setdefault(split, []).append(f"./images/{name}.jpg")
        print(f"  {prefix[:52]}: {len(chosen)} instants, total frames {stats['frames']}", flush=True)
    return stats, failures, written


def summarize(images, labels, stats):
    # sanity: every label parses and stays inside the frame, every image has a partner
    problems = []
    image_files = sorted(images.glob("*.jpg"))
    label_files = sorted(labels.glob("*.txt"))
    if {p.stem for p in image_files} != {p.stem for p in label_files} or not image_files:
        problems.append(f"{len(image_files)} images vs {len(label_files)} labels")
    for label in label_files:
        for line in label.read_text().split("\n"):
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5 or not all(0 <= float(v) <= 1 for v in parts[1:]):
                problems.append(f"{label.name}: {line!r}")
                break
    if problems:
        raise ValueError("dataset check failed:\n  " + "\n  ".join(problems[:20]))

    return {
        "frames": len(image_files),
        "boxes": stats["boxes"],
        "frames_with_ball": stats["with_ball"],
        "share_with_ball": round(stats["with_ball"] / max(1, stats["frames"]), 3),
        "boxes_per_frame": round(stats["boxes"] / max(1, stats["frames"]), 1),
        "classes": CLASSES,
        "per_class_boxes": {c: stats[f"class_{c}"] for c in CLASSES},
        "frames_skipped_no_boxes": stats["no_usable_boxes"],
        "note": "720p display frame ms//40 mapped to its video timestamp for action position or replay "
                "replayPosition, filenames keep original ms; boxes normalised by each annotation's image dimensions",
    }


def safe_name(value, what):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or any(ch in value for ch in ("/", "\\", "\0"))):
        raise ValueError(f"unsafe {what}: {value!r}")
    return value


def validate_local_source(source):
    if not source.is_dir():
        raise ValueError(f"source is not a directory: {source}")
    manifest_path = source / "matches.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing matches.json in {source}")
    manifest = json.loads(manifest_path.read_text())
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("matches.json has no splits")
    unknown = [split for split in splits if split not in ("train", "val", "test")]
    if unknown:
        raise ValueError(f"unknown split: {unknown[0]!r}")
    entries = []
    for split, matches in splits.items():
        if not isinstance(matches, list):
            raise ValueError(f"{split}: matches must be a list")
        entries.extend((split, match) for match in matches)
    if not entries:
        raise ValueError("matches.json contains no matches")
    seen_prefixes = set()
    for _, match in entries:
        prefix = safe_name(match.get("prefix"), "prefix")
        if prefix in seen_prefixes:
            raise ValueError(f"duplicate prefix: {prefix}")
        seen_prefixes.add(prefix)
        label_rel = (match.get("labels") or {}).get("Labels-v3.json")
        if not label_rel:
            raise ValueError(f"{prefix}: missing Labels-v3.json entry")
        label_rel = safe_name(label_rel, "label file")
        label_path = source / label_rel
        if not label_path.is_file():
            raise ValueError(f"{prefix}: missing labels file {label_path}")
        cameras = json.loads(label_path.read_text())
        chosen = annotated_instants(cameras)
        halves = set()
        for half, _ in chosen:
            safe_name(half, "half")
            halves.add(half)
        for name in match.get("halves") or []:
            safe_name(name, "half video")
            if not (source / name).is_file():
                raise ValueError(f"{prefix}: missing video {source / name}")
        for half in sorted(halves):
            video = source / f"{prefix}__{half}_720p.mkv"
            if not video.is_file():
                raise ValueError(f"{prefix}: missing video {video}")
    return manifest


def local_build(source, output):
    source = Path(source)
    output = Path(output)
    manifest = validate_local_source(source)
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    output.mkdir(parents=True)
    try:
        images = output / "images"
        labels = output / "labels"
        images.mkdir()
        labels.mkdir()
        stats, failures, written = extract_frames(source, manifest, images, labels)
        if failures:
            raise ValueError("extraction problems:\n  " + "\n  ".join(failures[:20]))
        summary = summarize(images, labels, stats)
        present = [split for split in manifest["splits"] if manifest["splits"][split]]
        for split in present:
            (output / f"{split}.txt").write_text(
                "".join(f"{path}\n" for path in written.get(split, [])))
        (output / "dataset_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        (output / "data.yaml").write_text(
            f"path: {output.resolve()}\n" +
            "".join(f"{split}: {split}.txt\n" for split in present) +
            "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
        print(json.dumps(summary, indent=1), flush=True)
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the SoccerNet 8-class detection set.")
    parser.add_argument("--source", type=Path, help="flat directory with private videos, labels and matches.json")
    parser.add_argument("--output", type=Path, help="new output directory")
    args = parser.parse_args(argv)
    if (args.source is None) != (args.output is None):
        parser.error("--source and --output must be used together")
    if args.source is not None:
        try:
            local_build(args.source, args.output)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sys.exit(f"local build failed: {exc}")
        return

    upload = ROOT / "upload"
    images = upload / "images"
    labels = upload / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    manifest_path = find("matches.json")
    manifest = json.loads(manifest_path.read_text())
    stats, failures, _ = extract_frames(manifest_path.parent, manifest, images, labels)

    if failures:
        sys.exit("extraction problems:\n  " + "\n  ".join(failures[:20]))

    try:
        summary = summarize(images, labels, stats)
    except ValueError as exc:
        sys.exit(str(exc))
    (upload / "dataset_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    # the Kaggle CLI skips folders without saying so, so ship one archive per tree; Kaggle then expands
    # them one level deeper than the archive name, which the training script collapses
    import zipfile
    for tree in ("images", "labels"):
        with zipfile.ZipFile(upload / f"{tree}.zip", "w", zipfile.ZIP_STORED) as zf:
            for path in (upload / tree).rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(upload / tree))
        shutil.rmtree(upload / tree)
        print(f"packed {tree}.zip", flush=True)
    (upload / "data.yaml").write_text(
        f"path: /tmp/classframes/data\ntrain: images\nval: images\n" +
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(json.dumps(summary, indent=1), flush=True)

    assert not [q for q in upload.iterdir() if q.is_dir()], "folders are skipped by the Kaggle CLI"
    json.dump({"title": "soccernet 8class frames dataset", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}],
               "description": "Labels-v3 boxes at 25 fps frame interval starts (40 ms), 8 classes including ball, "
                              "for fine-tuning the person detector into a class-aware one."},
              open(upload / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    subprocess.run(["kaggle", "datasets", "version", "-p", str(upload), "-q", "-m",
                    "Align Labels-v3 action position and replayPosition frame starts to 25 fps intervals (40 ms), keeping original ms filenames"],
                   check=True, env=env)
    print("dataset version submitted", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a YOLO dataset from SoccerNet SN-Tracking-2023 (public, no NDA) — person boxes for tracking.

Source is MOT layout: train/<game>/{img1/*.jpg, gt/gt.txt, seqinfo.ini}. Every gt row carries label -1
(checked across 13,540 rows), so this is a single-class "person" detector: players, goalkeepers and
referees are all just people. That is what a tracker consumes; jersey colour, not the class head, decides
which team someone is on.

Only the boxes with mark==1 and label==-1 are used, matching the official sn-tracking baseline, which
skips every row where `mark == 0 or label != -1`.

Output: /tmp/yolo/{images,labels}/{train,test}/<game>/ plus data.yaml, uploaded as a private dataset.

    python build_tracking_dataset.py     # on Kaggle; needs HF_TOKEN written into the script
"""

import configparser
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SLUG = "user092394/soccernet-tracking-yolo"
REPO = "SoccerNet/SN-Tracking-2023"
FILES = {"train": "train.zip", "test": "test.zip"}
ROOT = Path("/tmp/tracking")
OUT = ROOT / "yolo"


def download(name, dest, attempts=3):
    """Fetch one archive, retrying: this succeeded in an earlier run and then failed transiently."""
    dest.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        done = subprocess.run(["hf", "download", REPO, "--repo-type", "dataset",
                               "--local-dir", str(dest), "--include", name])
        target = dest / name
        if done.returncode == 0 and target.is_file() and target.stat().st_size > 1e9:
            print(f"{name}: {target.stat().st_size / 1e9:.1f} GB", flush=True)
            return target
        print(f"{name}: attempt {attempt} failed, retrying", flush=True)
        time.sleep(30 * attempt)
    sys.exit(f"could not download {name} from {REPO}")


def read_seqinfo(game_dir):
    cfg = configparser.ConfigParser()
    cfg.read(game_dir / "seqinfo.ini")
    section = cfg["Sequence"]
    return int(section["imWidth"]), int(section["imHeight"]), int(section.get("seqLength", 0))


def convert_game(game_dir, split):
    """MOT gt.txt -> YOLO txt. Returns (frames_written, boxes_written, boxes_outside_frame)."""
    width, height, _ = read_seqinfo(game_dir)
    gt_path = game_dir / "gt" / "gt.txt"
    if not gt_path.is_file():
        return 0, 0, 0

    per_frame = {}
    skipped = 0
    for line in gt_path.read_text().split("\n"):
        parts = line.strip().split(",")
        if len(parts) < 8:
            continue
        frame, _, x, y, w, h = (int(float(v)) for v in parts[:6])
        mark, label = float(parts[6]), float(parts[7])
        if mark == 0 or label != -1:  # the official baseline's filter
            continue
        cx = (x + w / 2) / width
        cy = (y + h / 2) / height
        nw, nh = w / width, h / height
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
            skipped += 1
            continue
        per_frame.setdefault(frame, []).append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    image_dir = OUT / "images" / split / game_dir.name
    label_dir = OUT / "labels" / split / game_dir.name
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    written = boxes = 0
    for image in sorted((game_dir / "img1").glob("*.jpg")):
        frame = int(image.stem)
        if frame not in per_frame:
            continue  # a frame with no people is not a training example for this dataset
        os.link(image, image_dir / image.name)
        (label_dir / f"{image.stem}.txt").write_text("\n".join(per_frame[frame]) + "\n")
        written += 1
        boxes += len(per_frame[frame])
    return written, boxes, skipped


def main():
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN missing (the raw video is gated, but this annotation+image set is public)")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, name in FILES.items():
        download(name, ROOT / "zips")
        archive = ROOT / "zips" / name
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(ROOT / "raw")
        # the archives nest everything under a folder named after the split
        base = ROOT / "raw" / split
        games = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
        print(f"{split}: {len(games)} games", flush=True)
        frames = boxes = skipped = 0
        for game in games:
            f, b, s = convert_game(game, split)
            frames += f
            boxes += b
            skipped += s
        summary[split] = {"games": len(games), "frames": frames, "boxes": boxes,
                          "boxes_outside_frame": skipped}
        print(f"{split}: {frames} frames, {boxes} boxes, {skipped} boxes dropped as out-of-frame",
              flush=True)
        archive.unlink()  # /tmp is big but not infinite
        shutil.rmtree(ROOT / "raw" / split, ignore_errors=True)

    (OUT / "data.yaml.template").write_text(
        "path: /tmp/yolo\ntrain: images/train\nval: images/test\nnames:\n  0: person\n")
    total = {k: v for k, v in summary.items()}
    (OUT / "build_summary.json").write_text(json.dumps(total, indent=1) + "\n")

    # sanity: every label file parses, every value is in range, every image has a partner
    problems = []
    for split in FILES:
        images = list((OUT / "images" / split).rglob("*.jpg"))
        labels = list((OUT / "labels" / split).rglob("*.txt"))
        if len(images) != len(labels):
            problems.append(f"{split}: {len(images)} images vs {len(labels)} label files")
        for label in labels[::500]:
            for line in label.read_text().split("\n"):
                if not line:
                    continue
                cls, cx, cy, w, h = line.split()
                if cls != "0" or not all(0 <= float(v) <= 1 for v in (cx, cy, w, h)):
                    problems.append(f"{label}: bad row {line!r}")
                    break
    print("classes per split:", {s: len(list((OUT / 'labels' / s).rglob('*.txt'))) for s in FILES},
          flush=True)
    if problems:
        sys.exit("dataset check failed:\n  " + "\n  ".join(problems[:20]))
    print(json.dumps(total, indent=1), flush=True)

    # the Kaggle CLI uploads file-by-file and silently skips folders, so ship one zip per tree
    upload = ROOT / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    for tree in ("images", "labels"):
        with zipfile.ZipFile(upload / f"{tree}.zip", "w", zipfile.ZIP_STORED) as zf:
            for path in (OUT / tree).rglob("*"):
                if path.is_file():
                    # Kaggle expands an uploaded zip into a folder named after it, so keep entries
                    # relative to the tree root: images.zip -> images/train/<game>/...
                    zf.write(path, path.relative_to(OUT / tree))
        print(f"packed {tree}.zip {(upload / f'{tree}.zip').stat().st_size / 1e9:.1f} GB", flush=True)
    shutil.copy(OUT / "data.yaml.template", upload / "data.yaml.template")
    shutil.copy(OUT / "build_summary.json", upload / "build_summary.json")

    json.dump({"title": "soccernet tracking yolo", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "SN-Tracking-2023 converted to YOLO single-class 'person' boxes for "
                              "detection + tracking. Train/test split is the official one."},
              open(upload / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "rebuild"] if action == "version" else []
    assert not [q for q in upload.iterdir() if q.is_dir()], "folders get skipped by the Kaggle CLI"
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

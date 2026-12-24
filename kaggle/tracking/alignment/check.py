"""Private CPU comparison on validation only. Coordinates are normalized xyxy."""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def score(truth, pred, confidence):
    """Return people, predictions, one-to-one hits, same-class hits among those."""
    t = truth[truth[:, 4] != 7]
    p = pred[(pred[:, 5] != 7) & (pred[:, 4] >= confidence)]
    lo = np.maximum(t[:, None, :2], p[:, :2])
    hi = np.minimum(t[:, None, 2:4], p[:, 2:4])
    intersection = (hi - lo).clip(min=0).prod(axis=2)
    area_t = (t[:, 2:4] - t[:, :2]).prod(axis=1)
    area_p = (p[:, 2:4] - p[:, :2]).prod(axis=1)
    iou = intersection / (area_t[:, None] + area_p - intersection)
    # Maximize match count first, then overlap.
    valid = iou >= .5
    i, j = linear_sum_assignment(valid * (len(t) + 1 + iou), maximize=True)
    hits = valid[i, j]
    return len(t), len(p), int(hits.sum()), int((hits & (t[i, 4] == p[j, 5])).sum())


def candidates(entry):
    meta = entry["imageMetadata"]
    ms = int(meta["position"])
    current = (ms + 39) // 40 * 40
    times = {"previous": current - 40, "current": current, "next": current + 40}
    for delta in (-5000, -1000, -200, 200, 1000, 5000):
        times[f"offset{delta:+}"] = current + delta
    for obj in (entry, meta):
        for key, value in obj.items():
            if key == "position" and obj is meta:
                continue
            if any(s in key.lower() for s in ("position", "timestamp", "start", "stop", "end", "time")):
                try:
                    times[key] = int(float(value))
                except (TypeError, ValueError, OverflowError):
                    pass
    if "replayStart" in times and "replayStop" in times:
        times["midpoint"] = (times["replayStart"] + times["replayStop"]) // 2
    return {k: v for k, v in times.items() if 0 <= v < 3600000}


def compare_video(model, folder, samples, report):
    import cv2

    rows = defaultdict(Counter)
    errors = Counter()
    differences = []
    for prefix, half, entry, boxes, path in samples:
        video = folder / f"{prefix}__{half}_720p.mkv"
        assert video.is_file(), video.name
        stored = cv2.imread(str(path))
        seen = {}
        for key, ms in candidates(entry).items():
            if ms not in seen:
                cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2",
                       "-ss", f"{ms / 1000:.3f}", "-i", str(video), "-frames:v", "1",
                       "-q:v", "2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
                try:
                    buf = subprocess.run(cmd, capture_output=True, timeout=30, check=True).stdout
                except (subprocess.SubprocessError, OSError):
                    buf = b""
                image = cv2.imdecode(np.frombuffer(buf, np.uint8), 1) if buf else None
                if image is None:
                    errors[key] += 1
                    continue
                b = model.predict(image, device="cpu", imgsz=1280, conf=.05, verbose=False)[0].boxes
                seen[ms] = (np.column_stack((b.xyxyn.numpy(), b.conf.numpy(), b.cls.numpy())),
                            float(cv2.absdiff(stored, image).mean()))
            pred, diff = seen[ms]
            if key == "current":
                differences.append(diff)
            n, p, hits, _ = score(boxes, pred, .05)
            rows[key].update(frames=1, people=n, predictions=p, hits=hits, any_hits=int(hits > 0))
        report.update(timing=rows, decode_errors=errors, current_mean_pixel_errors=differences)
        Path("/kaggle/working/diagnosis.json").write_text(json.dumps(report, indent=2))


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.235"],
                   check=True)
    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    inputs = Path("/kaggle/input")
    root = next(inputs.rglob("dataset_summary.json")).parent
    names = json.loads((root / "dataset_summary.json").read_text())["classes"]
    assert names[7] == "Ball"
    manifest = next(inputs.rglob("matches.json"))
    matches = json.loads(manifest.read_text())["splits"]["val"]
    source = defaultdict(list)
    schema = defaultdict(Counter)
    for match in matches:
        v3 = json.loads((manifest.parent / match["labels"]["Labels-v3.json"]).read_text())
        for group in ("actions", "replays"):
            for ident, entry in (v3.get(group) or {}).items():
                meta = entry.get("imageMetadata") or {}
                schema[group].update(entry.keys())
                schema[group + "_meta"].update(meta.keys())
                if group == "replays":
                    action_id = entry.get("actionId", entry.get("actionID", ident))
                    action = (v3.get("actions") or {}).get(str(action_id), {})
                    linked = action.get("imageMetadata") or action
                    if str(linked.get("half")) == str(meta.get("half")):
                        entry["linkedPosition"] = linked.get("position")
                if meta.get("position") is not None:
                    key = match["prefix"], str(meta.get("half")), int(meta["position"])
                    source[key].append((group, entry))

    paths, labels, groups = [], [], []
    dimensions = Counter()
    outside = 0
    audit = Counter()
    by_match = defaultdict(list)
    for path in sorted((root / "images").glob("*.jpg")):
        prefix, half, ms = path.stem.rsplit("__", 2)
        if prefix not in {m["prefix"] for m in matches}:
            continue
        entries = source[prefix, half[1:], int(ms)]
        audit["duplicate_keys"] += int(len(entries) > 1)
        audit["action_replay_collisions"] += int(len({g for g, _ in entries}) > 1)
        group, entry = entries[-1]
        meta = entry["imageMetadata"]
        size = f"{meta.get('width')}x{meta.get('height')}"
        dimensions[size] += 1
        data = np.loadtxt(root / "labels" / (path.stem + ".txt"), ndmin=2)
        center, radius = data[:, 1:3], data[:, 3:5] / 2
        boxes = np.column_stack((center - radius, center + radius, data[:, 0]))
        raw = []
        for obj in entry.get("bboxes", []):
            if obj.get("class") not in names:
                continue
            pts = obj["points"]
            raw.append([float(pts[k]) / float(meta[axis]) for k, axis in
                        zip(("x1", "y1", "x2", "y2"), ("width", "height") * 2)]
                       + [names.index(obj["class"])])
        audit["source_boxes"] += len(raw)
        audit["matching_frames"] += int(len(raw) == len(boxes) and
                                        np.allclose(raw, boxes, atol=1e-6, rtol=0))
        by_match[prefix].append((prefix, half[1:], entry, boxes, path))
        outside += int(((boxes[:, :4] < -1e-6) | (boxes[:, :4] > 1.000001)).any(axis=1).sum())
        labels.append(boxes)
        paths.append(path)
        groups.append(("all", prefix, group))
    assert len(paths) == 155 and sum(map(len, labels)) == 1390
    report = dict(frames=len(paths), source_dimensions=dimensions, outside=outside,
                  audit=audit, schema=schema)
    transforms = defaultdict(Counter)
    order = np.random.default_rng(42).permutation(len(paths))
    shuffled = np.empty_like(order)
    shuffled[order] = np.roll(order, 1)
    for model_name in ("person", "8class"):
        model = YOLO(str(next(inputs.rglob(f"yolo26s_{model_name}.pt"))))
        if model_name == "8class":
            assert list(model.names.values()) == names
        counts = defaultdict(Counter)
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            assert image.shape[:2] == (720, 1280)
            result = model.predict(image, device="cpu", imgsz=1280, conf=.001, verbose=False)[0]
            b = result.boxes
            pred = np.column_stack((b.xyxyn.numpy(), b.conf.numpy(), b.cls.numpy()))
            if model_name == "person":
                for scale in (2/3, .75, 1, 1.5, 2):
                    target = labels[i].copy()
                    target[:, :4] *= scale
                    n, p, hits, _ = score(target, pred, .05)
                    transforms[str(scale)].update(people=n, hits=hits, any_hits=int(hits > 0))
            for threshold in (.001, .05, .25):
                for mode, target in (("aligned", labels[i]), ("shuffled", labels[shuffled[i]])):
                    n, p, hit, same = score(target, pred, threshold)
                    for group in groups[i]:
                        row = counts[f"{group}/{mode}/{threshold}"]
                        row.update(frames=1, people=n, predictions=p, hits=hit)
                        if model_name == "8class":
                            row.update(same_class=same)
        report[model_name] = counts
        Path("/kaggle/working/alignment.json").write_text(json.dumps(report, indent=2))
        if model_name == "person":
            report["scales"] = transforms
            samples = [items[i] for items in by_match.values()
                       for i in np.linspace(0, len(items) - 1, 5, dtype=int)]
            compare_video(model, manifest.parent, samples, report)


if __name__ == "__main__":
    main()

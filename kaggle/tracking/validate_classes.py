"""Validate the mounted rebuild. Bundle with alignment.check and classes.train on Kaggle."""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from alignment.check import score
from classes.train import stage


def main():
    import cv2

    inputs = Path("/kaggle/input")
    summary_path = next(inputs.rglob("dataset_summary.json"))
    summary = json.loads(summary_path.read_text())
    names = summary["classes"]
    assert len(names) == 8 and names[-1] == "Ball" and "replayPosition" in summary["note"]
    manifest = next(inputs.rglob("matches.json"))
    splits = json.loads(manifest.read_text())["splits"]
    root = summary_path.parent
    counts = stage(root, splits, Path("/tmp/validation"))
    assert sum(counts.values()) == summary["frames"] == len(list((root / "labels").glob("*.txt")))
    groups = defaultdict(Counter)
    totals = Counter()
    val = defaultdict(list)
    seen = set()
    for split, matches in splits.items():
        for match in matches:
            source = json.loads((manifest.parent / match["labels"]["Labels-v3.json"]).read_text())
            for group in ("actions", "replays"):
                for entry in source[group].values():
                    meta = entry["imageMetadata"]
                    ms = int(meta["replayPosition" if group == "replays" else "position"])
                    stem = f"{match['prefix']}__h{meta['half']}__{ms:08d}"
                    expected = []
                    for obj in entry["bboxes"]:
                        if obj["class"] not in names:
                            continue
                        x, y, r, b = [float(obj["points"][k]) for k in ("x1", "y1", "x2", "y2")]
                        w, h = float(meta["width"]), float(meta["height"])
                        if (0 < r-x <= w and 0 < b-y <= h and
                                0 <= x+r <= 2*w and 0 <= y+b <= 2*h):
                            expected.append([x/w, y/h, r/w, b/h, names.index(obj["class"])])
                    if not expected:
                        continue
                    data = np.loadtxt(root / "labels" / (stem + ".txt"), ndmin=2)
                    center, radius = data[:, 1:3], data[:, 3:5] / 2
                    boxes = np.column_stack((center - radius, center + radius, data[:, 0]))
                    assert len(boxes) == len(expected) and np.allclose(boxes, expected, atol=1e-6, rtol=0), stem
                    if stem in seen:
                        continue
                    seen.add(stem)
                    path = root / "images" / (stem + ".jpg")
                    image = cv2.imread(str(path))
                    assert image is not None and image.shape[:2] == (720, 1280), stem
                    totals.update(names[int(c)] for c in data[:, 0])
                    groups[split + "/" + group].update(frames=1, boxes=len(data),
                                                        ball_frames=int(7 in data[:, 0]))
                    if split == "val":
                        val[group].append((path, boxes))
    assert len(seen) == summary["frames"] and totals == summary["per_class_boxes"]
    assert sum(totals.values()) == summary["boxes"]
    assert sum(g["ball_frames"] for g in groups.values()) == summary["frames_with_ball"]
    assert len(val["actions"]) > 1 and len(val["replays"]) > 1
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.235"], check=True)
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(next(inputs.rglob("yolo26s_person.pt"))))
    results = defaultdict(Counter)
    for group, items in val.items():
        order = np.random.default_rng(42).permutation(len(items))
        for i, j in zip(order, np.roll(order, 1)):
            path, truth = items[i]
            b = model.predict(str(path), device="cpu", imgsz=1280, conf=.001, verbose=False)[0].boxes
            pred = np.column_stack((b.xyxyn.numpy(), b.conf.numpy(), b.cls.numpy()))
            for threshold in (.05, .25):
                for kind, target in (("aligned", truth), ("shuffled", items[j][1])):
                    n, p, hits, _ = score(target, pred, threshold)
                    results[f"{group}/{kind}/{threshold}"].update(frames=1, people=n, predictions=p, hits=hits)
    report = dict(summary=summary, splits=counts, groups=groups, validation=results)
    Path("/kaggle/working/validation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Fine-tune the person detector on broadcast frames. Only matches.json uses the video mount."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def stage(root, splits, out):
    assignment = {}
    counts = dict.fromkeys(splits, 0)
    for split, matches in splits.items():
        for tree in ("images", "labels"):
            (out / tree / split).mkdir(parents=True)
        for match in matches:
            prefix = match["prefix"]
            if prefix in assignment:
                raise ValueError(f"Repeated match: {prefix}")
            assignment[prefix] = split

    seen = set()
    for image in sorted((root / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        split = assignment[prefix]
        label = root / "labels" / image.with_suffix(".txt").name
        if not label.is_file():
            raise ValueError(f"Missing {label}")
        (out / "images" / split / image.name).symlink_to(image)
        (out / "labels" / split / label.name).symlink_to(label)
        counts[split] += 1
        seen.add(prefix)
    if seen != assignment.keys():
        raise ValueError(f"Missing matches: {assignment.keys() - seen}")
    return counts


def main():
    inputs = Path("/kaggle/input")
    summary = next(inputs.rglob("dataset_summary.json"))
    data = json.loads(summary.read_text())
    splits = json.loads(next(inputs.rglob("matches.json")).read_text())["splits"]
    weights = next(inputs.rglob("yolo26s_person.pt"))
    root = Path("/tmp/classdata")
    counts = stage(summary.parent, splits, root)
    assert sum(counts.values()) == data["frames"] and len(data["classes"]) == 8, data
    print(counts, flush=True)
    config = root / "data.yaml"
    config.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                      f"names: {json.dumps(data['classes'])}\n")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import ultralytics
    from ultralytics import YOLO

    # Keep early features; the new eight-class head must learn. Flips would invert team sides.
    model = YOLO(str(weights))
    options = dict(data=str(config), imgsz=1280, batch=4, workers=2, device=0,
                   project="/tmp/runs", plots=False, seed=0)
    model.train(**options, name="classes", freeze=10, optimizer="AdamW", lr0=0.0005,
                time=1.5, patience=8, fliplr=0, mosaic=0, scale=0.2, amp=True)
    output = Path("/kaggle/working")
    best = output / "yolo26s_8class.pt"
    shutil.copyfile(model.trainer.best, best)
    shutil.copyfile(model.trainer.save_dir / "results.csv", output / "results.csv")
    report = {"ultralytics": ultralytics.__version__, "frames": counts, "classes": data["classes"]}
    for split in ("val", "test"):
        metrics = YOLO(str(best)).val(**options, split=split, name=split)
        box = metrics.box
        per_class = {}
        for i, class_id in enumerate(box.ap_class_index):
            name = data["classes"][int(class_id)]
            per_class[name] = dict(zip(("precision", "recall", "mAP50", "mAP50_95"),
                                       map(float, box.class_result(i))))
            per_class[name]["boxes"] = int(metrics.nt_per_class[class_id])
        report[split] = {"mAP50": float(box.map50), "mAP50_95": float(box.map),
                         "per_class": per_class}
        (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

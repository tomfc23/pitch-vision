#!/usr/bin/env python3
"""Train YOLO26s as the person detector for tracking, on SN-Tracking-2023.

Single class ('person'): the tracker consumes people, and team identity comes from appearance later.
Evaluated on SN-Tracking's official test games, which are disjoint from the training games.

    python train_detector.py     # on Kaggle GPU: soccernet-tracking-yolo dataset attached
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SLUG = "user092394/soccernet-yolo26s-person"
DATA_ROOT = Path("/tmp/yolo")
MODEL = "yolo26s.pt"
EPOCHS = 20
IMGSZ = 1280          # like-for-like rerun at 1280 now that staging is fast
TIME_BUDGET_H = 2.2    # hard stop so a session always yields weights
BATCH = 8
WORKERS = 4


def locate(tree):
    """Find the directory that directly contains a `train` subdir of images or labels.

    Kaggle expands uploaded zips server-side into folders named after the archive, so this dataset
    arrives as images/images/train/... rather than a single images.zip.
    """
    for candidate in sorted(Path("/kaggle/input").rglob(tree)):
        if candidate.is_dir() and (candidate / "train").is_dir():
            return candidate
    sys.exit(f"not attached: no expanded {tree}/train under /kaggle/input")


def unpack():
    """Copy the dataset tree into /tmp: 79k small files read straight off the dataset mount are slow."""
    if (DATA_ROOT / "images" / "train").is_dir():
        return
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for tree in ("images", "labels"):
        source = locate(tree)
        print(f"linking {source} -> {DATA_ROOT / tree}", flush=True)
        # symlink rather than copy: copying the 18 GB tree cost 1.5-3 h per kernel
        for split in ("train", "test"):
            for path in (source / split).rglob("*"):
                if path.is_file():
                    target = DATA_ROOT / tree / split / path.relative_to(source / split)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(path)
    (DATA_ROOT / "data.yaml").write_text(
        f"path: {DATA_ROOT}\ntrain: images/train\nval: images/test\nnames:\n  0: person\n")


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)
    import ultralytics
    from ultralytics import YOLO

    print("ultralytics", ultralytics.__version__, flush=True)
    unpack()
    for split in ("train", "test"):
        images = len(list((DATA_ROOT / "images" / split).rglob("*.jpg")))
        labels = len(list((DATA_ROOT / "labels" / split).rglob("*.txt")))
        print(f"{split}: {images} images, {labels} labels", flush=True)
        if images != labels or not images:
            sys.exit(f"{split} split is inconsistent ({images} images vs {labels} labels)")

    model = YOLO(MODEL)
    results = model.train(
        data=str(DATA_ROOT / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
        workers=WORKERS, project="/tmp/run", name="person", exist_ok=True,
        patience=8, amp=True, cos_lr=True, seed=0, time=TIME_BUDGET_H,
        # small objects are the whole point here, so keep heavy scale jitter and no mosaic-off tail
        scale=0.5, mosaic=1.0, close_mosaic=5, hsv_h=0.02, hsv_s=0.4, hsv_v=0.4,
    )
    print("train done", flush=True)

    best = Path("/tmp/run/person/weights/best.pt")
    metrics = YOLO(str(best)).val(data=str(DATA_ROOT / "data.yaml"), imgsz=IMGSZ,
                                  split="val", project="/tmp/run", name="eval", exist_ok=True)
    summary = {
        "model": MODEL, "epochs_requested": EPOCHS, "imgsz": IMGSZ, "batch": BATCH,
        "time_budget_h": TIME_BUDGET_H,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "eval_split": "SN-Tracking test games (49, disjoint from the 57 train games)",
        "class_names": ["person"],
    }
    for split in ("train", "test"):
        summary[f"frames_{split}"] = len(list((DATA_ROOT / "images" / split).rglob("*.jpg")))
    print(json.dumps(summary, indent=1), flush=True)

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, upload / "yolo26s_person.pt")
    (upload / "detector_config.json").write_text(json.dumps(summary, indent=1) + "\n")
    json.dump({"title": "soccernet yolo26s person detector", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "YOLO26s single-class person detector trained on SN-Tracking-2023, for the "
                              "tracking stage. See detector_config.json for the measured metrics."},
              open(upload / "dataset-metadata.json", "w"), indent=1)

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "retrain"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

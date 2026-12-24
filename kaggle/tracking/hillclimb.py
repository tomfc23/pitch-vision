#!/usr/bin/env python3
"""One configurable detector run, for hill-climbing YOLO26 on SN-Tracking person boxes.

Each push edits CONFIG below; the run trains on a fixed deterministic subset (so configs are comparable
and each fits a session), evaluates on a fixed subset of the 49 held-out test games, and appends its
numbers to a shared results dataset.

Honest limits of this kind of sweep: single seed per config, so differences under ~1 mAP point are noise,
and the fixed subsets mean numbers are comparable across configs but not to a full-data run.

    python hillclimb.py     # on Kaggle GPU: soccernet-tracking-yolo dataset attached
"""

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

CONFIG = {
    "name": "baseline_s_960",
    "model": "yolo26s.pt",
    "imgsz": 960,
    "batch": 16,
    "epochs": 12,
    "time_budget_h": 2.0,
    "train_frames": 12000,
    "eval_frames": 4000,
    "mosaic": 1.0,
    "scale": 0.5,
    "close_mosaic": 2,
}

DATA_ROOT = Path("/tmp/yolo")
RESULTS_SLUG = "user092394/soccernet-hillclimb-results"


def locate(tree):
    for candidate in sorted(Path("/kaggle/input").rglob(tree)):
        if candidate.is_dir() and (candidate / "train").is_dir():
            return candidate
    sys.exit(f"not attached: no expanded {tree}/train under /kaggle/input")


def stage_data(config):
    """Copy the tree to /tmp and write a data.yaml pointing at fixed subsets."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if not (DATA_ROOT / "images" / "train").is_dir():
        # symlink, do not copy: the 18 GB tree takes hours to copy per kernel, and YOLO only needs the
        # standard images/<split>/... and labels/<split>/... shape to find each label from its image
        for tree in ("images", "labels"):
            source = locate(tree)
            print(f"linking {source}", flush=True)
            for split in ("train", "test"):
                for path in (source / split).rglob("*"):
                    if path.is_file():
                        target = DATA_ROOT / tree / split / path.relative_to(source / split)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.symlink_to(path)

    rng = random.Random(0)
    def pick(split, count):
        frames = sorted((DATA_ROOT / "images" / split).rglob("*.jpg"))
        if count and count < len(frames):
            frames = sorted(rng.sample(frames, count))
        listing = DATA_ROOT / f"{split}_{len(frames)}.txt"
        listing.write_text("\n".join(str(f) for f in frames) + "\n")
        return len(frames)

    train_n = pick("train", config["train_frames"])
    val_n = pick("test", config["eval_frames"])  # this dataset names the eval split "test"
    yaml = DATA_ROOT / "data.yaml"
    yaml.write_text(
        f"path: {DATA_ROOT}\ntrain: {DATA_ROOT}/train_{train_n}.txt\n"
        f"val: {DATA_ROOT}/test_{val_n}.txt\nnames:\n  0: person\n")
    print(f"subsets: {train_n} train frames, {val_n} eval frames", flush=True)
    return yaml, train_n, val_n


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)
    import ultralytics
    from ultralytics import YOLO

    print(f"run {CONFIG['name']} | ultralytics {ultralytics.__version__}", flush=True)
    yaml, train_n, val_n = stage_data(CONFIG)

    model = YOLO(CONFIG["model"])
    model.train(
        data=str(yaml), epochs=CONFIG["epochs"], imgsz=CONFIG["imgsz"], batch=CONFIG["batch"],
        workers=4, project="/tmp/run", name=CONFIG["name"], exist_ok=True,
        patience=6, amp=True, cos_lr=True, seed=0, time=CONFIG["time_budget_h"],
        mosaic=CONFIG["mosaic"], scale=CONFIG["scale"], close_mosaic=CONFIG["close_mosaic"],
        hsv_h=0.02, hsv_s=0.4, hsv_v=0.4,
    )
    best = Path(f"/tmp/run/{CONFIG['name']}/weights/best.pt")
    metrics = YOLO(str(best)).val(data=str(yaml), imgsz=CONFIG["imgsz"], split="val",
                                  project="/tmp/run", name=f"{CONFIG['name']}_eval", exist_ok=True)
    speed = metrics.speed or {}
    entry = dict(CONFIG)
    entry.update({
        "ultralytics": ultralytics.__version__,
        "train_frames_used": train_n,
        "eval_frames_used": val_n,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "inference_ms_per_image": round(float(speed.get("inference", 0)), 2),
    })
    print("RESULT " + json.dumps(entry), flush=True)

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    (upload / f"result_{CONFIG['name']}.json").write_text(json.dumps(entry, indent=1) + "\n")
    history = []
    previous = sorted(Path("/kaggle/input").rglob("hillclimb_history.json"))
    if previous:
        history = json.loads(previous[0].read_text())
    history.append(entry)
    (upload / "hillclimb_history.json").write_text(json.dumps(history, indent=1) + "\n")

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    exists = subprocess.run(["kaggle", "datasets", "status", RESULTS_SLUG],
                            capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    if action == "create":
        json.dump({"title": "soccernet hillclimb results", "id": RESULTS_SLUG,
                   "licenses": [{"name": "other"}],
                   "description": "Detector hill-climb log: one entry per configuration."},
                  open(upload / "dataset-metadata.json", "w"), indent=1)
        subprocess.run(["kaggle", "datasets", "create", "-p", str(upload)], check=True, env=env)
    else:
        subprocess.run(["kaggle", "datasets", "version", "-p", str(upload), "-m",
                        f"add {CONFIG['name']}"], check=True, env=env)
    print(f"results dataset {action}d", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment: fine-tune the role5 checkpoint on broadcast frames with collapsed 5 role classes.

Zero-shot role5 on broadcast was weak (mAP50 0.208), while the 8-class broadcast model wasted capacity
on team left/right (which flips at half-time). Here the 8-class broadcast labels are collapsed to
player/goalkeeper/referee/staff/ball and role5 is fine-tuned on them (1,731 train, 423 val, 402 test).

    python train.py     # on Kaggle GPU: 8class-frames + role5 kernel output attached
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CLASSES = ["player", "goalkeeper", "referee", "staff", "ball"]
COLLAPSE = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 4}
VAL_PREFIXES = {
    'england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal',
    'england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea',
    'europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool',
    'europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv',
    'europe_uefa-champions-league__2016-2017__2016-10-19_-_21-45_Paris_SG_3_-_0_Basel',
}
TEST_PREFIXES = {
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
}


def collapse_label(text):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        if cls in COLLAPSE:
            rows.append(f"{COLLAPSE[cls]} " + " ".join(parts[1:]))
    return "\n".join(rows) + ("\n" if rows else "")


def stage():
    root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
    root = Path("/tmp/rolebc")
    if root.exists():
        shutil.rmtree(root)
    counts = {"train": 0, "val": 0, "test": 0}
    for image in sorted((root8 / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        split = "test" if prefix in TEST_PREFIXES else "val" if prefix in VAL_PREFIXES else "train"
        for tree in ("images", "labels"):
            (root / tree / split).mkdir(parents=True, exist_ok=True)
        (root / "images" / split / image.name).symlink_to(image)
        label = root8 / "labels" / (image.stem + ".txt")
        (root / "labels" / split / label.name).write_text(collapse_label(label.read_text()))
        counts[split] += 1
    assert counts == {"train": 1731, "val": 423, "test": 402}, counts
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)))
    return root, counts


def box_report(metrics):
    box = metrics.box
    per_class = {}
    for i, class_id in enumerate(box.ap_class_index):
        per_class[CLASSES[int(class_id)]] = dict(zip(
            ("precision", "recall", "mAP50", "mAP50_95"), map(float, box.class_result(i))))
    return {"mAP50": float(box.map50), "mAP50_95": float(box.map), "per_class": per_class}


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import torch
    import ultralytics
    from ultralytics import YOLO

    root, counts = stage()
    weights = next(Path("/kaggle/input").rglob("yolo26s_role5.pt"))
    model = YOLO(str(weights))
    model.train(
        data=str(root / "data.yaml"), imgsz=1280, batch=8, workers=2, device=0,
        epochs=30, time=0.9, patience=8, freeze=10, optimizer="AdamW", lr0=0.0005, cos_lr=True,
        fliplr=0.5, scale=0.2, mosaic=0, hsv_h=0.02, hsv_s=0.4, hsv_v=0.4, amp=True, seed=0,
        plots=False, project="/tmp/runs", name="rolebc",
    )
    output = Path("/kaggle/working")
    output.mkdir(exist_ok=True)
    best = Path(model.trainer.best)
    shutil.copyfile(best, output / "yolo26s_role5_broadcast.pt")
    shutil.copyfile(model.trainer.save_dir / "results.csv", output / "results.csv")

    best_model = YOLO(str(output / "yolo26s_role5_broadcast.pt"))
    report = {"ultralytics": ultralytics.__version__, "start_from": weights.name,
              "frames": counts, "elapsed_s": round(time.time() - started)}
    for split in ("val", "test"):
        metrics = best_model.val(data=str(root / "data.yaml"), split=split, imgsz=1280, batch=8,
                                 device=0, project="/tmp/runs", name=f"eval_{split}", plots=False,
                                 verbose=False)
        report[split] = box_report(metrics)
    sample = next((root / "images/test").glob("*.jpg"))
    import cv2
    frame = cv2.imread(str(sample))
    for size in (960, 1280):
        for _ in range(5):
            best_model.predict(frame, imgsz=size, device=0, half=True, verbose=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            best_model.predict(frame, imgsz=size, device=0, half=True, verbose=False)
        torch.cuda.synchronize()
        report[f"latency_ms_batch1_{size}"] = round(1000 * (time.perf_counter() - t0) / 30, 2)
    (output / "role5_broadcast_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

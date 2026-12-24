#!/usr/bin/env python3
"""Experiment: ball-only YOLO26s trained only on the SoccerNet_v3_H250 train split (~14k images).

Trains from COCO yolo26s.pt at imgsz 1280 on all images of `soccernet-ball-mixed-v1`, validates and
selects checkpoints on our own broadcast val split (5 matches), and scores the held-out broadcast test
split (402 frames, 291 ball boxes) with full-frame 960/1280 AP50, best-F1 and ms/frame.

    python train.py     # on Kaggle GPU: ball-mixed-v1 + 8class-frames attached
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCE_FILTER = "h250"          # only H250 train images
TAG = "h250long"
INIT_FILE = "yolo26s_ball_h250.pt"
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


H250_URL = "https://zenodo.org/records/7808511/files/YOLO.zip?download=1"
HF_SOURCES = {
    "pitch": "Totorotibo84/pitchlens-v002",
    "box": "Totorotibo84/box2boxcam-football-ball-detection-dataset",
    "martin": "martinjolif/football-ball-detection",
}


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def label_path_for(image):
    sibling = image.with_suffix(".txt")
    if sibling.is_file():
        return sibling
    parts = list(image.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        candidate = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        if candidate.is_file():
            return candidate
    for parent in image.parents:
        if parent.name == "images":
            other = parent.parent / "labels" / image.relative_to(parent).with_suffix(".txt")
            if other.is_file():
                return other
    return None


def ball_rows(label_file, ball_class=0):
    rows = []
    if not label_file.is_file():
        return rows
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5 and int(float(parts[0])) == ball_class:
            rows.append("0 " + " ".join(parts[1:]))
    return rows


def download_h250():
    dest = Path("/tmp/h250_src")
    images = dest / "YOLO/train/images"
    if images.is_dir() and any(images.glob("*.jpg")):
        return dest
    archive = Path("/tmp/h250.zip")
    if not archive.is_file() or archive.stat().st_size < 2_000_000_000:
        run(["curl", "-L", "--retry", "5", "--retry-delay", "10", "-o", str(archive), H250_URL])
    import zipfile
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if m.filename.startswith("YOLO/train/") and not m.is_dir()]
        print("extracting", len(members), "H250 train files", flush=True)
        for i, member in enumerate(members):
            zf.extract(member, dest)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(members)}", flush=True)
    archive.unlink()
    return dest


def download_hf(tag, repo):
    from huggingface_hub import snapshot_download
    dest = Path("/tmp/dl_src") / tag
    if not dest.is_dir() or not any(dest.rglob("*.jpg")):
        dest.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))
    return dest


def add_source(root, tag, images, label_for, counter, ball_class=0):
    pos = boxes = neg = 0
    for image in images:
        label = label_for(image)
        if label is None:
            continue
        rows = ball_rows(label, ball_class)
        idx = counter[tag]
        counter[tag] += 1
        stem = f"{tag}_{idx:06d}"
        target = root / "images/train" / f"{stem}{image.suffix.lower()}"
        if not target.exists():
            try:
                os.link(image, target)
            except OSError:
                shutil.copyfile(image, target)
        rows_out = "\n".join(rows) + ("\n" if rows else "")
        (root / "labels/train" / f"{stem}.txt").write_text(rows_out)
        if rows:
            pos += 1
            boxes += len(rows)
        else:
            neg += 1
    print(f"{tag}: {pos + neg} images, {pos} with ball, {boxes} boxes, {neg} negatives", flush=True)
    return pos + neg


def ball_label_from_8class(label_file):
    rows = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5 and int(float(parts[0])) == 7:
            rows.append("0 " + " ".join(parts[1:]))
    return "\n".join(rows) + ("\n" if rows else "")


def stage():
    from collections import Counter
    if SOURCE_FILTER is None:
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    root = Path("/tmp/ballmix_data")
    if root.exists():
        shutil.rmtree(root)
    for tree in ("images", "labels"):
        for split in ("train", "val", "test"):
            (root / tree / split).mkdir(parents=True, exist_ok=True)
    counter = Counter()
    train_total = 0

    h250 = download_h250()
    h_images = sorted((h250 / "YOLO/train/images").glob("*.jpg"))
    train_total += add_source(root, "h250", h_images, label_path_for, counter)

    if SOURCE_FILTER is None:
        root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
        own = []
        for image in sorted((root8 / "images").glob("*.jpg")):
            prefix = image.stem.rsplit("__h", 1)[0]
            if prefix not in VAL_PREFIXES and prefix not in TEST_PREFIXES:
                own.append(image)
        train_total += add_source(root, "own", own,
                                  lambda im: root8 / "labels" / (im.stem + ".txt"),
                                  counter, ball_class=7)
        for tag, repo in HF_SOURCES.items():
            local = download_hf(tag, repo)
            imgs = sorted([p for p in local.rglob("*")
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file()])
            if tag == "box":
                imgs = [p for p in imgs if "/images/train/" in str(p) or "/images/val/" in str(p)]
            train_total += add_source(root, tag, imgs, label_path_for, counter)
    print("train images staged:", train_total, flush=True)

    root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
    val_n = test_n = 0
    for image in sorted((root8 / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        split = "test" if prefix in TEST_PREFIXES else "val" if prefix in VAL_PREFIXES else None
        if split is None:
            continue
        (root / "images" / split / image.name).symlink_to(image)
        label = root8 / "labels" / (image.stem + ".txt")
        (root / "labels" / split / label.name).write_text(ball_label_from_8class(label))
        if split == "val":
            val_n += 1
        else:
            test_n += 1
    assert test_n == 402 and val_n == 423 and train_total > 1000, (train_total, val_n, test_n)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n")
    return root, train_total


def iou_single(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def average_precision(gt_by_image, preds_by_image, iou_thr=0.5):
    all_preds = sorted(((conf, image, box) for image, rows in preds_by_image.items()
                        for conf, box in rows), key=lambda row: -row[0])
    total_gt = sum(len(rows) for rows in gt_by_image.values())
    if total_gt == 0:
        return 0.0
    used = {image: [False] * len(rows) for image, rows in gt_by_image.items()}
    tp, fp, tp_c, fp_c = [], [], 0, 0
    for conf, image, box in all_preds:
        gts = gt_by_image.get(image, [])
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if used[image][j]:
                continue
            value = iou_single(box, gt)
            if value > best_iou:
                best_iou, best_j = value, j
        if best_j >= 0 and best_iou >= iou_thr:
            used[image][best_j] = True
            tp_c += 1
        else:
            fp_c += 1
        tp.append(tp_c)
        fp.append(fp_c)
    recall = [0.0] + [t / total_gt for t in tp] + [1.0]
    precision = [0.0] + [t / (t + f) for t, f in zip(tp, fp)] + [0.0]
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return float(sum((recall[i] - recall[i - 1]) * precision[i]
                     for i in range(1, len(recall)) if recall[i] > recall[i - 1]))


def operating_point(gt_by_image, preds_by_image, iou_thr=0.5):
    total_gt = sum(len(rows) for rows in gt_by_image.values())
    all_preds = sorted(((conf, image, box) for image, rows in preds_by_image.items()
                        for conf, box in rows), key=lambda row: -row[0])
    used = {image: [False] * len(rows) for image, rows in gt_by_image.items()}
    matched = []
    for conf, image, box in all_preds:
        gts = gt_by_image.get(image, [])
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if used[image][j]:
                continue
            value = iou_single(box, gt)
            if value > best_iou:
                best_iou, best_j = value, j
        hit = best_j >= 0 and best_iou >= iou_thr
        if hit:
            used[image][best_j] = True
        matched.append((conf, hit))
    best = {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    for i in range(1, 100):
        threshold = i / 100
        tp = sum(1 for conf, hit in matched if conf >= threshold and hit)
        fp = sum(1 for conf, hit in matched if conf >= threshold and not hit)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, total_gt)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        if f1 > best["f1"]:
            best = {"threshold": threshold, "precision": round(precision, 3),
                    "recall": round(recall, 3), "f1": round(f1, 3), "tp": tp, "fp": fp}
    return best


def evaluate_modes(model, root, torch, cv2):
    test_images = sorted((root / "images/test").glob("*.jpg"))
    arrays, gt = [], {}
    for path in test_images:
        image = cv2.imread(str(path))
        arrays.append(image)
        height, width = image.shape[:2]
        rows = []
        for line in (root / "labels/test" / (path.stem + ".txt")).read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            _, cx, cy, w, h = (float(v) for v in parts)
            rows.append([(cx - w / 2) * width, (cy - h / 2) * height,
                         (cx + w / 2) * width, (cy + h / 2) * height])
        gt[path.stem] = rows
    report = {}
    for size in (960, 1280):
        preds, ms = {}, 0.0
        for path, image in zip(test_images, arrays):
            res = model.predict(image, imgsz=size, conf=0.01, iou=0.7, half=True,
                                device=0, verbose=False)[0]
            boxes = res.boxes
            rows = [] if boxes is None or len(boxes) == 0 else [
                (float(c), [float(v) for v in b]) for c, b in zip(boxes.conf, boxes.xyxy)]
            preds[path.stem] = rows
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for image in arrays[:80]:
            model.predict(image, imgsz=size, conf=0.01, iou=0.7, half=True, device=0, verbose=False)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0) / 80
        report[f"full_{size}"] = {"AP50": round(average_precision(gt, preds), 4),
                                  "best_f1": operating_point(gt, preds),
                                  "ms_per_frame": round(ms, 1)}
    return report


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    root, train_count = stage()
    init_path = next(Path("/kaggle/input").rglob(INIT_FILE))
    print("continuing from", init_path, flush=True)
    model = YOLO(str(init_path))
    model.train(
        data=str(root / "data.yaml"), imgsz=960, batch=16, workers=4, device=0,
        epochs=40, time=2.5, patience=12, freeze=0, optimizer="AdamW", lr0=0.0008, cos_lr=True,
        fliplr=0.5, scale=0.2, mosaic=0, hsv_h=0.02, hsv_s=0.4, hsv_v=0.4, amp=True, seed=0,
        plots=False, project="/tmp/runs", name=f"ball_{TAG}",
    )
    output = Path("/kaggle/working")
    output.mkdir(exist_ok=True)
    best = Path(model.trainer.best)
    weights_name = f"yolo26s_ball_{TAG}.pt"
    shutil.copyfile(best, output / weights_name)
    shutil.copyfile(model.trainer.save_dir / "results.csv", output / "results.csv")
    print("train done", round(time.time() - started), "s", flush=True)

    best_model = YOLO(str(output / weights_name))
    report = {"ultralytics": ultralytics.__version__, "tag": TAG, "source_filter": SOURCE_FILTER,
              "train_images": train_count, "elapsed_s": round(time.time() - started),
              "reference_old": {"8class_ball_AP50": 0.198, "ball_only_AP50": 0.197}}
    for split in ("val", "test"):
        metrics = best_model.val(data=str(root / "data.yaml"), split=split, imgsz=960,
                                 batch=8, device=0, project="/tmp/runs", name=f"eval_{TAG}_{split}",
                                 plots=False, verbose=False)
        report[f"val_{split}_960"] = {"mAP50": float(metrics.box.map50),
                                       "mAP50_95": float(metrics.box.map),
                                       "precision": float(metrics.box.mp),
                                       "recall": float(metrics.box.mr)}
    report["test_modes"] = evaluate_modes(best_model, root, torch, cv2)
    (output / "ball_big_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

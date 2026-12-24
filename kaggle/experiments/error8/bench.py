#!/usr/bin/env python3
"""Experiment (CPU): error analysis of the shipped 8-class broadcast detector on its test split.

Runs the 8-class checkpoint on the 402 held-out broadcast frames at imgsz 960 and reports, at two
confidence thresholds: per-class recall/precision, a GT-class x predicted-class confusion matrix
(including "missed"), team-left/right swap rate, goalkeeper/referee confusion, and ball recall split by
ball box size (the ball is ~10 px at 720p).

    python bench.py     # on Kaggle CPU: 8class-frames dataset + 8class kernel output attached
"""

import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TEST_PREFIXES = {
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
}
IMGSZ = 960


def iou_matrix(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype="float32")
    g, p = np.asarray(gt_boxes, "float32"), np.asarray(pred_boxes, "float32")
    ix1 = np.maximum(g[:, None, 0], p[None, :, 0])
    iy1 = np.maximum(g[:, None, 1], p[None, :, 1])
    ix2 = np.minimum(g[:, None, 2], p[None, :, 2])
    iy2 = np.minimum(g[:, None, 3], p[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    area_p = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    return inter / np.maximum(1e-9, area_g[:, None] + area_p[None, :] - inter)


def greedy_match(gt, preds, iou_thr=0.5):
    """One-to-one greedy match by IoU; returns list of (gt_index, pred_index) pairs."""
    if not gt or not preds:
        return []
    matrix = iou_matrix([g[0] for g in gt], [p[0] for p in preds])
    pairs = sorted(((float(matrix[i, j]), i, j) for i in range(len(gt)) for j in range(len(preds))),
                   reverse=True)
    used_gt, used_pred, out = set(), set(), []
    for value, i, j in pairs:
        if value < iou_thr:
            break
        if i in used_gt or j in used_pred:
            continue
        used_gt.add(i)
        used_pred.add(j)
        out.append((i, j))
    return out


def analyse(gt_by_image, pred_by_image, classes, conf_threshold):
    confusion = defaultdict(Counter)
    gt_total, pred_total, matched_preds = Counter(), Counter(), 0
    for image, gts in gt_by_image.items():
        preds = [p for p in pred_by_image.get(image, []) if p[1] >= conf_threshold]
        for gt in gts:
            gt_total[classes[gt[1]]] += 1
        for pred in preds:
            pred_total[classes[pred[2]]] += 1
        pairs = greedy_match([(g[0], g[1]) for g in gts], [(p[0], p[2]) for p in preds])
        matched_gt = {i for i, _ in pairs}
        matched_preds += len(pairs)
        for i, j in pairs:
            confusion[classes[gts[i][1]]][classes[preds[j][2]]] += 1
        for i, gt in enumerate(gts):
            if i not in matched_gt:
                confusion[classes[gt[1]]]["missed"] += 1
    recall = {}
    for name, total in gt_total.items():
        row = confusion[name]
        hit = sum(v for k, v in row.items() if k != "missed")
        recall[name] = round(hit / total, 4) if total else None
    precision = {name: round(min(count, gt_total[name]) / max(1, count), 4)
                 for name, count in pred_total.items()}
    return {
        "conf": conf_threshold,
        "gt_boxes": dict(gt_total), "pred_boxes": dict(pred_total),
        "recall": recall, "precision": precision,
        "confusion": {name: dict(row) for name, row in sorted(confusion.items())},
        "box_precision_all_classes": round(matched_preds / max(1, sum(pred_total.values())), 4),
    }


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import torch
    from PIL import Image
    from ultralytics import YOLO

    torch.set_num_threads(4)
    inputs = Path("/kaggle/input")
    summary_path = next(inputs.rglob("dataset_summary.json"))
    root8 = summary_path.parent
    classes = json.loads(summary_path.read_text())["classes"]
    weights = next(inputs.rglob("yolo26s_8class.pt"))
    model = YOLO(str(weights))

    images = [p for p in sorted((root8 / "images").glob("*.jpg"))
              if p.stem.rsplit("__h", 1)[0] in TEST_PREFIXES]
    assert len(images) == 402, len(images)
    gt_by_image, pred_by_image, ball_sizes = {}, {}, []
    for index, path in enumerate(images):
        width, height = Image.open(path).size
        rows = []
        for line in (root8 / "labels" / (path.stem + ".txt")).read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = int(float(parts[0])), *(float(v) for v in parts[1:])
            rows.append(([(cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height], cls))
            if classes[cls] == "Ball":
                ball_sizes.append(round(h * height, 1))
        gt_by_image[path.stem] = rows
        result = model.predict(str(path), imgsz=IMGSZ, conf=0.01, iou=0.6, device="cpu",
                               verbose=False)[0]
        boxes = result.boxes
        rows = []
        if boxes is not None and len(boxes):
            for conf, cls, box in zip(boxes.conf.tolist(), boxes.cls.tolist(),
                                      boxes.xyxy.tolist()):
                rows.append((box, float(conf), int(cls)))
        pred_by_image[path.stem] = rows
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(images)} frames, {time.time() - started:.0f}s", flush=True)

    report = {"weights": weights.name, "imgsz": IMGSZ, "test_frames": len(images),
              "elapsed_s": round(time.time() - started), "thresholds": {}}
    for threshold in (0.25, 0.05):
        report["thresholds"][str(threshold)] = analyse(gt_by_image, pred_by_image, classes, threshold)

    # ball recall by box height, at the lower threshold where low-confidence balls still count
    ball_index = classes.index("Ball")
    bins = [(0, 8), (8, 11), (11, 14), (14, 1000)]
    stats = {}
    for low, high in bins:
        total = hits = hits_any = 0
        for image, gts in gt_by_image.items():
            preds = [p for p in pred_by_image.get(image, []) if p[1] >= 0.05]
            ball_pairs = greedy_match([(g[0], g[1] if g[1] == ball_index else -1) for g in gts],
                                      [(p[0], p[2]) for p in preds]) if preds else []
            # match any-class boxes to measure whether the ball location was detected as something
            any_pairs = greedy_match([(g[0], 0) for g in gts], [(p[0], 0) for p in preds])
            matched_ball = set()
            for i, j in ball_pairs:
                if gts[i][1] == ball_index and preds[j][2] == ball_index:
                    matched_ball.add(i)
            matched_any = {i for i, j in any_pairs if gts[i][1] == ball_index}
            for i, (box, cls) in enumerate(gts):
                if cls != ball_index:
                    continue
                size = box[3] - box[1]
                if low <= size < high:
                    total += 1
                    hits += int(i in matched_ball)
                    hits_any += int(i in matched_any)
        stats[f"{low}-{high}px"] = {"gt": total,
                                    "ball_recall_at_0.05": round(hits / max(1, total), 4),
                                    "any_class_hit_rate": round(hits_any / max(1, total), 4)}
    report["ball_recall_by_height_px"] = stats
    if ball_sizes:
        report["ball_height_px"] = {
            "min": min(ball_sizes), "median": float(np.median(ball_sizes)), "max": max(ball_sizes),
            "first_quartile": float(np.percentile(ball_sizes, 25)),
            "third_quartile": float(np.percentile(ball_sizes, 75))}

    out = Path("/kaggle/working")
    out.mkdir(exist_ok=True)
    (out / "error8_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

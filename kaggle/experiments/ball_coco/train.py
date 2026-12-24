#!/usr/bin/env python3
"""Experiment 2: ball-only YOLO26s initialised from COCO yolo26s.pt (sports-ball features) instead of the person checkpoint.

The 8-class broadcast model reached ball AP50 0.198 / recall 0.186. Here only the ball class (labels
class 7 -> 0, empty negatives kept) is trained from the person checkpoint, then the same weights are
evaluated full-frame at 960/1280 and with 4 overlapping 704x400 tiles upscaled to 960/1280, reporting
AP50, best-F1 operating point and ms/frame for each mode.

    python train.py     # on Kaggle GPU: soccernet-8class-frames + person weights attached
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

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
BALL_CLASS = 7
TILE_W, TILE_H = 704, 400
OLD_BALL_REFERENCE = {"model": "8-class YOLO26s", "AP50": 0.198, "recall": 0.186}


def ball_label(text):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5 and int(float(parts[0])) == BALL_CLASS:
            rows.append("0 " + " ".join(parts[1:]))
    return "\n".join(rows) + ("\n" if rows else "")


def iou_single(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.5):
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep = []
    for i in order:
        if all(iou_single(boxes[i], boxes[j]) <= iou_thr for j in keep):
            keep.append(i)
    return keep


def average_precision(gt_by_image, preds_by_image, iou_thr=0.5):
    all_preds = sorted(
        ((conf, image, box) for image, rows in preds_by_image.items() for conf, box in rows),
        key=lambda row: -row[0])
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
    recall = [t / total_gt for t in tp]
    precision = [t / (t + f) for t, f in zip(tp, fp)]
    recall = [0.0] + recall + [1.0]
    precision = [0.0] + precision + [0.0]
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    return float(sum((recall[i] - recall[i - 1]) * precision[i]
                     for i in range(1, len(recall)) if recall[i] > recall[i - 1]))


def operating_point(gt_by_image, preds_by_image, iou_thr=0.5, thresholds=None):
    """Greedy matching once, then P/R/F1 as a function of the confidence threshold."""
    total_gt = sum(len(rows) for rows in gt_by_image.values())
    all_preds = sorted(
        ((conf, image, box) for image, rows in preds_by_image.items() for conf, box in rows),
        key=lambda row: -row[0])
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
    thresholds = thresholds or [i / 100 for i in range(1, 100)]
    best = {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": total_gt}
    for threshold in thresholds:
        tp = sum(1 for conf, hit in matched if conf >= threshold and hit)
        fp = sum(1 for conf, hit in matched if conf >= threshold and not hit)
        fn = total_gt - tp
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, total_gt)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        if f1 > best["f1"]:
            best = {"threshold": threshold, "precision": round(precision, 3), "recall": round(recall, 3),
                    "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}
    return best


def tile_origins(length, tile):
    if length <= tile:
        return [0]
    return sorted({0, length - tile})


def tile_boxes(width, height):
    """Four overlapping tiles: two across, two down, clamped to the frame."""
    tiles = []
    for y0 in tile_origins(height, TILE_H):
        for x0 in tile_origins(width, TILE_W):
            tiles.append((x0, y0, min(width, x0 + TILE_W), min(height, y0 + TILE_H)))
    return tiles


def locate_eightclass():
    summary = next(Path("/kaggle/input").rglob("dataset_summary.json"))
    return summary.parent


def stage_dataset():
    root8 = locate_eightclass()
    split_of = {}
    for name, prefixes in (("val", VAL_PREFIXES), ("test", TEST_PREFIXES)):
        for prefix in prefixes:
            split_of[prefix] = name
    root = Path("/tmp/balldata")
    if root.exists():
        shutil.rmtree(root)
    counts = {"train": 0, "val": 0, "test": 0}
    boxes = {"train": 0, "val": 0, "test": 0}
    for image in sorted((root8 / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        split = split_of.get(prefix, "train")
        target = root / "images" / split
        target.mkdir(parents=True, exist_ok=True)
        (target / image.name).symlink_to(image)
        label = root8 / "labels" / image.with_suffix(".txt").name
        text = ball_label(label.read_text())
        out = root / "labels" / split
        out.mkdir(parents=True, exist_ok=True)
        (out / label.name).write_text(text)
        counts[split] += 1
        boxes[split] += len(text.splitlines())
    data = json.loads((root8 / "dataset_summary.json").read_text())
    assert sum(counts.values()) == data["frames"], (counts, data["frames"])
    assert counts == {"train": 1731, "val": 423, "test": 402}, counts
    print("ball dataset:", counts, "boxes:", boxes, flush=True)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n")
    return root, counts, boxes


def predict_mode(model, images, mode):
    """Return per-image [(conf, xyxy)] for a named inference mode."""
    full_size, tiled = mode
    import torch
    results = []
    for image in images:
        if not tiled:
            res = model.predict(image, imgsz=full_size, conf=0.01, iou=0.7, half=True,
                                device=0, verbose=False)[0]
            boxes = res.boxes
            rows = [] if boxes is None or len(boxes) == 0 else [
                (float(c), [float(v) for v in b]) for c, b in zip(boxes.conf, boxes.xyxy)]
            results.append(rows)
            continue
        height, width = image.shape[:2]
        all_boxes, all_scores = [], []
        for x0, y0, x1, y1 in tile_boxes(width, height):
            res = model.predict(image[y0:y1, x0:x1], imgsz=full_size, conf=0.01, iou=0.7,
                                half=True, device=0, verbose=False)[0]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for conf, box in zip(boxes.conf.tolist(), boxes.xyxy.tolist()):
                all_boxes.append([box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0])
                all_scores.append(float(conf))
        keep = nms(all_boxes, all_scores, 0.5)
        results.append([(all_scores[i], all_boxes[i]) for i in keep])
    return results


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import cv2
    import ultralytics
    from ultralytics import YOLO

    root, counts, boxes = stage_dataset()
    model = YOLO("yolo26s.pt")  # COCO weights include the sports-ball class
    model.train(
        data=str(root / "data.yaml"), imgsz=1280, batch=8, workers=4, device=0,
        epochs=60, time=1.2, patience=15, freeze=0, optimizer="AdamW", lr0=0.001, cos_lr=True,
        fliplr=0.5, scale=0.2, mosaic=0, hsv_h=0.02, hsv_s=0.4, hsv_v=0.4,
        amp=True, seed=0, plots=False, project="/tmp/runs", name="ball",
    )
    output = Path("/kaggle/working")
    output.mkdir(exist_ok=True)
    best = Path(model.trainer.best)
    shutil.copyfile(best, output / "yolo26s_ball.pt")
    shutil.copyfile(model.trainer.save_dir / "results.csv", output / "results.csv")
    print("train done", round(time.time() - started), "s", flush=True)

    best_model = YOLO(str(output / "yolo26s_ball.pt"))
    val_metrics = best_model.val(data=str(root / "data.yaml"), split="test", imgsz=1280,
                                 batch=16, device=0, project="/tmp/runs", name="ball_test")
    report = {
        "ultralytics": ultralytics.__version__,
        "train_frames": counts["train"], "val_frames": counts["val"], "test_frames": counts["test"],
        "test_ball_boxes": boxes["test"],
        "yolo_val_test": {"mAP50": float(val_metrics.box.map50), "mAP50_95": float(val_metrics.box.map),
                          "precision": float(val_metrics.box.mp), "recall": float(val_metrics.box.mr)},
        "old_8class_reference": OLD_BALL_REFERENCE,
        "modes": {},
    }

    test_images = sorted((root / "images/test").glob("*.jpg"))
    gt = {}
    arrays = []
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

    for name, mode in (("full_960", (960, False)), ("full_1280", (1280, False)),
                       ("tiled4_960", (960, True)), ("tiled4_1280", (1280, True))):
        preds_list = predict_mode(best_model, arrays, mode)
        preds = {path.stem: rows for path, rows in zip(test_images, preds_list)}
        best_op = operating_point(gt, preds)
        ap50 = average_precision(gt, preds)
        # timing: second pass, sync per frame, inputs preloaded
        import torch
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for image in arrays[:120]:
            predict_mode(best_model, [image], mode)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0) / 120
        report["modes"][name] = {
            "AP50": round(ap50, 4), "best_f1": best_op, "ms_per_frame": round(ms, 1),
            "mean_dets_at_0.25": round(sum(sum(1 for c, _ in rows if c >= 0.25)
                                           for rows in preds.values()) / len(preds), 2),
        }
        print(name, report["modes"][name], flush=True)

    (output / "ball_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

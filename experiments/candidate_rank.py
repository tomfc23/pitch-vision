"""Rank overnight_eval ball candidates with a small logistic model."""
import math
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.overnight_eval import _center, _iou

RADIUS = 10.0
MIN_SCORE = .01
TOP_K = 3


def _logit(p):
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _image_features(image, box):
    # 15 crop/patch stats; zeros if the image is unavailable.
    if image is None:
        return [0.0] * 15
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    if x2 <= x1 or y2 <= y1:
        return [0.0] * 15
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = gray[y1:y2, x1:x2].astype(np.float32)
    color = image[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half = max(x2 - x1, y2 - y1) * 2
    ox1, oy1 = max(0, cx - half), max(0, cy - half)
    ox2, oy2 = min(w, cx + half), min(h, cy + half)
    outer = gray[oy1:oy2, ox1:ox2].astype(np.float32)
    crop_mean, crop_std = float(crop.mean()), float(crop.std())
    outer_mean, outer_std = float(outer.mean()), float(outer.std())
    lap = cv2.Laplacian(crop, cv2.CV_32F)
    edges = float((np.abs(lap) > 20).mean())
    white = float((crop > 200).mean())
    sat = float((color.max(axis=1) - color.min(axis=1)).mean())
    outer_color = image[oy1:oy2, ox1:ox2].reshape(-1, 3).astype(np.float32)
    color_diff = float(np.abs(color.mean(axis=0) - outer_color.mean(axis=0)).mean())
    return [crop_mean / 255.0, crop_std / 255.0, outer_mean / 255.0,
            outer_std / 255.0, abs(crop_mean - outer_mean) / 255.0,
            edges, white, sat / 255.0, color_diff / 255.0,
            float(color[:, 0].mean()) / 255.0, float(color[:, 1].mean()) / 255.0,
            float(color[:, 2].mean()) / 255.0,
            float(lap.mean()) / 255.0, float(lap.std()) / 255.0,
            float(crop.max() - crop.min()) / 255.0]


def _keep(preds):
    kept = [p for p in preds if float(p[4]) >= MIN_SCORE]
    kept.sort(key=lambda p: -float(p[4]))
    return kept[:TOP_K]


def _person_features(box, people):
    cx, cy = _center(box)
    bh = max(1e-3, float(box[3]) - float(box[1]))
    bw = max(1e-3, float(box[2]) - float(box[0]))
    best = None
    for person in people or []:
        x1, y1, x2, y2, conf = map(float, person[:5])
        if y2 - y1 < 3.0 * bh:
            continue
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            if best is None or conf > best[4]:
                best = (x1, y1, x2, y2, conf)
    if best is None:
        return [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2, conf = best
    ph = y2 - y1
    return [(cy - y1) / ph, bw / ph, conf, 1.0]


def _features(stem, raw_preds, frames, path_root=Path("local-data/indexed-30/images"),
              people=None):
    kept = _keep(raw_preds)
    if not kept:
        return [], []
    frame = frames.get(stem)
    image_path = path_root / f"{stem}.jpg"
    if frame and frame.get("path"):
        image_path = Path(frame["path"])
    try:
        image = cv2.imread(str(image_path))
    except Exception:
        image = None
    h, w = (image.shape[:2] if image is not None else (1080, 1920))
    scores = [float(p[4]) for p in kept]
    stem_people = (people or {}).get(stem, [])
    rows, boxes = [], []
    for i, p in enumerate(kept):
        x1, y1, x2, y2 = map(float, p[:4])
        cx, cy = _center(p)
        bw, bh = max(1e-3, x2 - x1), max(1e-3, y2 - y1)
        area = bw * bh
        others = [q for j, q in enumerate(kept) if j != i]
        max_iou = max((_iou(p, q) for q in others), default=0.0)
        comp = max((float(q[4]) for q in others), default=0.0)
        top_gap = scores[0] - scores[i]
        next_gap = scores[i] - scores[i + 1] if i + 1 < len(scores) else scores[i]
        fp = _image_features(image, p)
        pf = _person_features(p, stem_people)
        rows.append([
            scores[i], _logit(scores[i]), _logit(comp) if comp > 0 else -9.0,
            cx / w, cy / h, bw / w, bh / h, area / (w * h), bw / bh,
            i / TOP_K, top_gap, next_gap, scores[i] / max(scores[0], 1e-6),
            max_iou, len(kept) / 10.0, comp,
        ] + fp + pf)
        boxes.append([x1, y1, x2, y2])
    return boxes, rows


def _flatten_frames(train_frames):
    flat = {}
    for key, value in (train_frames or {}).items():
        if isinstance(value, dict) and "frames" in value and "boxes" not in value:
            flat.update(value["frames"])
        else:
            flat[key] = value
    return flat


def _label(box, frame_boxes):
    if not frame_boxes:
        return 0
    c = _center(box)
    return int(any(math.dist(c, _center(gt)) <= RADIUS for gt in frame_boxes))


def fit_predict(train_predictions, train_frames, val_predictions, people=None):
    """Fit on labelled train candidates and score top-3 val candidates per frame."""
    frames = _flatten_frames(train_frames)
    xs, ys = [], []
    for stem, preds in train_predictions.items():
        frame = frames.get(stem, {})
        boxes, rows = _features(stem, preds, frames, people=people)
        for box, row in zip(boxes, rows):
            xs.append(row)
            ys.append(_label(box, frame.get("boxes", [])))
    if not xs or len(set(ys)) < 2:
        model = None
    else:
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=int))
    out = {}
    for stem, preds in val_predictions.items():
        boxes, rows = _features(stem, preds, {}, people=people)
        if not boxes:
            out[stem] = []
            continue
        if model is not None:
            scores = model.predict_proba(np.asarray(rows, dtype=np.float64))[:, 1]
        else:
            scores = [row[0] for row in rows]
        result = [[box[0], box[1], box[2], box[3], float(score)]
                  for box, score in zip(boxes, scores)]
        result.sort(key=lambda p: -p[4])
        out[stem] = result
    return out

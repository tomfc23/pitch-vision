"""Score a ball checkpoint on complete indexed-30 matches, offline on CPU."""
import argparse
import json
import math
import os
from pathlib import Path

from PIL import Image

FIXED_THRESHOLD = .17
CONF_FLOOR = .001
RADIUS = 10.0
BALL_CLASS = 7


def load_split(split, root=Path("local-data/indexed-30"),
               matches_path=Path("splits/matches.json")):
    """Return complete report-marked matches with pixel ball boxes (class 7)."""
    entries = json.loads(matches_path.read_text())["splits"][split]
    result = {}
    for index, entry in enumerate(entries):
        report = root / "reports" / f"{split}-{index}.json"
        if not report.is_file():
            continue
        prefix = entry["prefix"]
        paths = [
            path for path in sorted((root / "images").glob(f"{prefix}__h*.*"))
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        expected = json.loads(report.read_text()).get("frames")
        if (not isinstance(expected, int) or isinstance(expected, bool)
                or expected != len(paths)):
            raise ValueError(
                f"Report frame count mismatch for {prefix}: {expected!r} != {len(paths)}")
        frames = {}
        for path in paths:
            label = root / "labels" / f"{path.stem}.txt"
            if not label.is_file():
                raise ValueError(f"Missing label: {label}")
            with Image.open(path) as image:
                width, height = image.size
            boxes = []
            for line in label.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5 or int(float(parts[0])) != BALL_CLASS:
                    continue
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                              (cx + w / 2) * width, (cy + h / 2) * height])
            frames[path.stem] = {"path": path, "boxes": boxes}
        result[prefix] = {"frames": frames}
    return result


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return precision, recall, f1


def strongest_metrics(stems, predictions, frames, threshold):
    """Score the strongest candidate per frame within 10 px of a ball centre."""
    tp = fp = fn = with_ball = selected = candidates = 0
    for stem in stems:
        preds = predictions.get(stem, [])
        candidates += len(preds)
        kept = [p for p in preds if p[4] >= threshold]
        if kept:
            selected += 1
            top = max(kept, key=lambda p: p[4])
        boxes = frames[stem]["boxes"]
        if boxes:
            with_ball += 1
            hit = bool(kept) and any(
                math.dist(_center(top), _center(box)) <= RADIUS for box in boxes)
            tp += int(hit)
            fn += int(not hit)
            fp += int(bool(kept) and not hit)
        else:
            fp += int(bool(kept))
    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "frames": len(stems), "with_ball": with_ball,
        "candidates": candidates, "selected": selected,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def optimum_threshold(stems, predictions, frames):
    """Pooled validation F1 optimum; ties prefer the higher threshold."""
    thresholds = {
        max(p[4] for p in predictions.get(stem, []))
        for stem in stems if predictions.get(stem)
    }
    if not thresholds:
        return FIXED_THRESHOLD
    return max(thresholds, key=lambda t: (
        strongest_metrics(stems, predictions, frames, t)["f1"], t))


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def ap50(predictions, frames):
    """All-candidate box AP at IoU .5, all-point interpolation."""
    items = [
        (p[4], stem, p)
        for stem in frames
        for p in predictions.get(stem, [])
    ]
    items.sort(key=lambda item: -item[0])
    total_gt = sum(len(frame["boxes"]) for frame in frames.values())
    if not total_gt:
        return 0.0
    used = {stem: set() for stem in frames}
    precisions, recalls = [], []
    tp = fp = 0
    for _, stem, pred in items:
        best_iou, best_index = 0.0, None
        for index, box in enumerate(frames[stem]["boxes"]):
            if index in used[stem]:
                continue
            overlap = _iou(pred, box)
            if overlap > best_iou:
                best_iou, best_index = overlap, index
        if best_index is not None and best_iou >= .5:
            used[stem].add(best_index)
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_gt)
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]
               for i in range(len(mrec) - 1))


def _with_matches(split, predictions, threshold):
    flat = {}
    stems = []
    per_match = {}
    for prefix, match in split.items():
        match_stems = list(match["frames"])
        flat.update(match["frames"])
        stems.extend(match_stems)
        per_match[prefix] = strongest_metrics(
            match_stems, predictions, match["frames"], threshold)
    metrics = strongest_metrics(stems, predictions, flat, threshold)
    metrics["threshold"] = threshold
    metrics["per_match"] = per_match
    return metrics


def predict_images(weights, paths, imgsz):
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Local weights not found: {weights}")
    os.environ["YOLO_OFFLINE"] = "1"
    from ultralytics import YOLO

    model = YOLO(str(weights))
    class_id = next(
        (int(key) for key, name in model.names.items()
         if str(name).lower() == "ball"), None)
    if class_id is None:
        raise ValueError(f"Expected a ball class in checkpoint: {weights}")
    predictions = {}
    # Ultralytics materialises a full source list regardless of batch; keep each call small.
    for start in range(0, len(paths), 2):
        chunk = paths[start:start + 2]
        results = model.predict(
            source=[str(path) for path in chunk], imgsz=imgsz, conf=CONF_FLOOR,
            iou=.7, device="cpu", verbose=False)
        for path, result in zip(chunk, results, strict=True):
            predictions[path.stem] = [
                [float(x1), float(y1), float(x2), float(y2), float(conf)]
                for x1, y1, x2, y2, conf, cls in result.boxes.data.tolist()
                if int(cls) == class_id
            ]
    return predictions


def evaluate(weights, split, imgsz, threshold=None, root=Path("local-data/indexed-30"),
             matches_path=Path("splits/matches.json"), predict=None):
    predict = predict or predict_images
    data = load_split(split, root, matches_path)
    if not data:
        raise ValueError(f"No complete matches for split: {split}")
    flat = {stem: frame for match in data.values()
            for stem, frame in match["frames"].items()}
    paths = [frame["path"] for frame in flat.values()]
    predictions = predict(weights, paths, imgsz)
    metrics = {"fixed_017": _with_matches(data, predictions, FIXED_THRESHOLD)}
    if split == "val":
        chosen = optimum_threshold(list(flat), predictions, flat)
        metrics["optimum"] = _with_matches(data, predictions, chosen)
        selection = "validation_optimum"
    else:
        if threshold is None:
            raise ValueError("--threshold is required for the test split")
        chosen = threshold
        metrics["frozen"] = _with_matches(data, predictions, chosen)
        selection = "frozen_test"
    metrics["ap50"] = ap50(predictions, flat)
    return {
        "split": split, "weights": str(weights), "imgsz": imgsz,
        "selection": selection, "threshold": chosen,
        "matches": list(data), "images": len(flat),
        "metrics": metrics, "predictions": predictions,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--root", type=Path, default=Path("local-data/indexed-30"))
    parser.add_argument("--matches", type=Path, default=Path("splits/matches.json"))
    args = parser.parse_args(argv)
    if args.split == "test" and args.threshold is None:
        parser.error("--threshold is required for the test split")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    result = evaluate(args.weights, args.split, args.imgsz, args.threshold,
                      args.root, args.matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
    return result


if __name__ == "__main__":
    main()

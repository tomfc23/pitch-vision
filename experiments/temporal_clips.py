#!/usr/bin/env python3
"""Evaluate local ball models on pre-staged three-frame temporal clips."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import experiments.candidate_experiments as candidate_experiments
import experiments.motion as motion
from experiments.overnight_eval import _center

HEIGHT, WIDTH = 720, 1280
IMGSZ = 1280
CONF_FLOOR = .001
DEFAULT_THRESHOLD = .17
LABEL_FILES = (
    Path("docs/validation-burnley.json"),
    Path("docs/validation-madrid.json"),
    Path("docs/burnley-314400.json"),
    Path("docs/burnley-57000.json"),
)


def load_labels(path):
    path = Path(path)
    labels = json.loads(path.read_text())
    if not isinstance(labels, dict):
        raise ValueError(f"Labels must be a JSON object: {path}")
    for timestamp, points in labels.items():
        if not isinstance(points, list) or len(points) < 2 or points[:2] != [None, None]:
            raise ValueError(
                f"Expected labels starting with two null context frames: {path}:{timestamp}")
    return labels


def _require_local(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Local weights not found: {path}")
    return path


def load_yolo(weights):
    weights = _require_local(weights)
    os.environ["YOLO_OFFLINE"] = "1"
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.names != {0: "ball"}:
        raise ValueError(f"Expected the ball-only checkpoint: {weights}")
    return model


def predict_yolo_boxes(model, frames):
    """Return all ball boxes per frame, searching from confidence .001."""
    frames = list(frames)
    output = []
    for start in range(0, len(frames), 2):
        chunk = frames[start:start + 2]
        results = model.predict(
            source=chunk, imgsz=IMGSZ, conf=CONF_FLOOR, iou=.7,
            device="cpu", verbose=False)
        if len(results) != len(chunk):
            raise ValueError("YOLO returned a different number of results than frames")
        for result in results:
            boxes = [
                [float(x1), float(y1), float(x2), float(y2), float(conf)]
                for x1, y1, x2, y2, conf, cls in result.boxes.data.tolist()
                if int(cls) == 0
            ]
            output.append(boxes)
    return output


def predict_yolo(model, frames):
    """Return the strongest ball box per frame, searching from confidence .001."""
    return [max(boxes, key=lambda box: box[4]) if boxes else None
            for boxes in predict_yolo_boxes(model, frames)]


def load_heatmap(path):
    path = _require_local(path)
    metadata_path = path.parent / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Heatmap metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if (not isinstance(metadata, dict)
            or not {"channels", "threshold"} <= metadata.keys()):
        raise ValueError("Heatmap metadata must contain channels and threshold")
    channels = metadata["channels"]
    if isinstance(channels, bool) or channels not in (3, 9):
        raise ValueError("Heatmap channels must be 3 or 9")
    threshold = metadata["threshold"]
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)):
        raise ValueError("Heatmap threshold must be finite")
    import torch
    from experiments.temporal_net import BallHeatmap

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Heatmap checkpoint must be a raw state_dict")
    model = BallHeatmap(in_channels=channels)
    model.load_state_dict(state)
    model.eval()
    return model, channels, float(threshold)


def predict_heatmap(model, channels, triplets, batch_size=4):
    """Score the last frame of each triplet; peak scores are sigmoid probabilities."""
    import torch
    from experiments.temporal_train import _full_input

    triplets = list(triplets)
    output = []
    for start in range(0, len(triplets), batch_size):
        chunk = triplets[start:start + batch_size]
        inputs = torch.stack([_full_input(t, channels) for t in chunk])
        with torch.no_grad():
            logits = model(inputs)
        if logits.ndim != 4 or logits.shape[0] != len(chunk) or logits.shape[1] != 1:
            raise ValueError("Expected B,1,H,W heatmap output")
        probabilities = torch.sigmoid(logits)
        scores, indexes = probabilities.flatten(2).max(dim=2)
        width = probabilities.shape[-1]
        for score, index in zip(scores[:, 0].tolist(), indexes[:, 0].tolist(),
                                strict=True):
            y, x = divmod(int(index), width)
            output.append([float(x * 4), float(y * 4), float(x * 4), float(y * 4),
                           float(score)])
    return output


def verify_predictions(primary, frames, second_model, predict=None):
    """Apply agreement to the strongest candidate only when it needs a second check."""
    predict = predict or predict_yolo_boxes
    primary = list(primary)
    check = [i for i, box in enumerate(primary)
             if box is not None and candidate_experiments.needs_check([box])]
    if not check:
        return primary
    second = predict(second_model, [frames[i] for i in check])
    if len(second) != len(check):
        raise ValueError("Second detector returned a different number of results than frames")
    for i, other in zip(check, second):
        agreed = candidate_experiments.agreement([primary[i]], other)
        primary[i] = agreed[0] if agreed else None
    return primary


def _validate_frames(frames, path):
    if (frames.dtype != np.uint8 or frames.ndim != 4
            or frames.shape[1:] != (HEIGHT, WIDTH, 3)):
        raise ValueError(f"Expected uint8 (N,{HEIGHT},{WIDTH},3) clip: {path}")


def _preflight_clip(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing clip: {path}")
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    _validate_frames(frames, path)
    return frames.shape[0]


def load_clip(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing clip: {path}")
    with path.open("rb") as stream:
        frames = np.load(stream, allow_pickle=False)
    _validate_frames(frames, path)
    return frames


def _combine_metrics(values):
    combined = {}
    for value in values:
        for key, number in value.items():
            if key == "longest_miss":
                combined[key] = max(combined.get(key, 0), number)
            else:
                combined[key] = combined.get(key, 0) + number
    return combined


def evaluate(root, *, weights=None, heatmap=None, threshold=None, verify_with=None,
             label_files=None):
    if (weights is None) == (heatmap is None):
        raise ValueError("Provide exactly one of --weights or --heatmap")
    if label_files is None:
        label_files = LABEL_FILES

    file_plans = []
    for label_path in label_files:
        label_path = Path(label_path)
        labels = load_labels(label_path)
        entries = []
        for timestamp, points in labels.items():
            clip_id = f"{label_path.stem}__{timestamp}"
            path = Path(root) / f"{clip_id}.npy"
            count = _preflight_clip(path)
            if count != len(points):
                raise ValueError(
                    f"Clip frame count {count} does not match {len(points)} labels: {path}")
            entries.append((timestamp, clip_id, points, path))
        file_plans.append((label_path.stem, entries))

    if weights is not None:
        kind = "yolo"
        model = load_yolo(weights)
        channels = None
        selected_threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    else:
        kind = "heatmap"
        model, channels, saved_threshold = load_heatmap(heatmap)
        selected_threshold = saved_threshold if threshold is None else threshold
    if isinstance(selected_threshold, bool) or not math.isfinite(float(selected_threshold)):
        raise ValueError("Threshold must be finite")
    selected_threshold = float(selected_threshold)
    second = load_yolo(verify_with) if verify_with is not None else None

    metrics, clips, predictions = {}, {}, {}
    for file_stem, entries in file_plans:
        file_clips = []
        for timestamp, clip_id, points, path in entries:
            frames = load_clip(path)
            score_frames = [frames[i] for i in range(2, len(frames))]
            if kind == "yolo":
                boxes = predict_yolo(model, score_frames)
            else:
                triplets = [frames[i - 2:i + 1] for i in range(2, len(frames))]
                boxes = predict_heatmap(model, channels, triplets)
            if second is not None:
                boxes = verify_predictions(boxes, score_frames, second)
            preds = [[], []] + [
                [box] if box is not None and box[4] >= selected_threshold else []
                for box in boxes
            ]
            clip_metrics = motion.score(points, [[_center(b) for b in row] for row in preds])
            predictions[clip_id] = preds
            clips[clip_id] = clip_metrics
            file_clips.append(clip_metrics)
        metrics[file_stem] = _combine_metrics(file_clips)

    result = {
        "kind": kind,
        "weights": str(heatmap if heatmap is not None else weights),
        "threshold": selected_threshold,
        "metrics": metrics,
        "clips": clips,
        "predictions": predictions,
    }
    if channels is not None:
        result["channels"] = channels
    if verify_with is not None:
        result["verify_with"] = str(verify_with)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--weights", type=Path, help="Local ball-only YOLO checkpoint")
    models.add_argument("--heatmap", type=Path, help="Local BallHeatmap checkpoint")
    parser.add_argument("--threshold", type=float, help="Override the selection threshold")
    parser.add_argument("--verify-with", type=Path, metavar="PT",
                        help="Optional second local ball-only YOLO checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output file")
    parser.add_argument("--root", type=Path, default=Path("local-data/temporal-clips"),
                        help="Directory containing flat clip .npy files")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    result = evaluate(args.root, weights=args.weights, heatmap=args.heatmap,
                      threshold=args.threshold, verify_with=args.verify_with)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

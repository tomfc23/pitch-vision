#!/usr/bin/env python3
"""Train a CPU ball heatmap model on staged three-frame temporal .npz inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.overnight_eval import (
    FIXED_THRESHOLD, load_split, optimum_threshold, strongest_metrics,
)
from experiments.temporal_net import BallHeatmap, heatmap_loss, heatmap_target

CROP = 192
JITTER = 32
FOCUS_PROB = 2.0 / 3.0
SAMPLES_PER_FRAME = 3
EVAL_EVERY = 4
BGR_MEAN = np.array([0.406, 0.456, 0.485], np.float32)
BGR_STD = np.array([0.225, 0.224, 0.229], np.float32)


def _normalize(patches):
    return (patches.astype(np.float32) / 255.0 - BGR_MEAN) / BGR_STD


def _stack_input(frames, channels):
    """Return HxWxC normalized input for three BGR uint8 frames."""
    if channels == 3:
        return _normalize(frames[2])
    stacked = np.concatenate([_normalize(f) for f in frames], axis=-1)
    return stacked


def _centre(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def make_sample(frames, boxes, channels, rng):
    """Random 192x192 crop with synchronized flip and ball-focused jitter."""
    _, height, width, _ = frames.shape
    if height < CROP or width < CROP:
        raise ValueError(f"frames smaller than {CROP}x{CROP}: {height}x{width}")
    max_x, max_y = width - CROP, height - CROP
    if boxes and rng.random() < FOCUS_PROB:
        box = rng.choice(boxes)
        cx, cy = _centre(box)
        x0 = int(round(cx + rng.uniform(-JITTER, JITTER) - CROP / 2))
        y0 = int(round(cy + rng.uniform(-JITTER, JITTER) - CROP / 2))
    else:
        x0 = int(rng.integers(0, max_x + 1))
        y0 = int(rng.integers(0, max_y + 1))
    x0 = max(0, min(max_x, x0))
    y0 = max(0, min(max_y, y0))

    crop = frames[:, y0:y0 + CROP, x0:x0 + CROP]
    centres = []
    for box in boxes:
        bx, by = _centre(box)
        px, py = bx - x0, by - y0
        if 0 <= px < CROP and 0 <= py < CROP:
            centres.append([px, py])
    flip = rng.random() < 0.5
    if flip:
        crop = crop[:, :, ::-1]
        centres = [[CROP - 1 - px, py] for px, py in centres]

    tensor = torch.from_numpy(np.ascontiguousarray(_stack_input(crop, channels))).permute(2, 0, 1)
    target = heatmap_target(CROP, CROP, centres)
    return tensor, target


def _check_frames(frames, stem):
    if frames.ndim != 4 or frames.shape[0] != 3 or frames.shape[-1] != 3:
        raise ValueError(f"bad frames shape for {stem}: {frames.shape}")
    if frames.dtype != np.uint8:
        raise ValueError(f"expected uint8 frames for {stem}: {frames.dtype}")


def _load_frames(root, stem):
    path = root / f"{stem}.npz"
    with np.load(path) as data:
        frames = data["frames"]
    _check_frames(frames, stem)
    return np.ascontiguousarray(frames)


def _load_splits(root):
    paths = sorted(root.glob("*.npz"))
    if not paths:
        raise ValueError(f"no .npz frames in {root}")
    stems = [path.stem for path in paths]
    splits = {name: load_split(name) for name in ("train", "val", "test")}
    flat = {}
    for name, data in splits.items():
        for match in data.values():
            for stem, frame in match["frames"].items():
                if name == "test":
                    flat.setdefault("test", set()).add(stem)
                else:
                    flat.setdefault(name, {})[stem] = frame
    test_stems = flat["test"]
    train_frames = flat["train"]
    val_frames = flat["val"]

    leaked = sorted(set(stems) & test_stems)
    if leaked:
        raise ValueError(f"test split frames present in temporal root: {leaked[:5]}")
    overlap = sorted(set(train_frames) & set(val_frames))
    if overlap:
        raise ValueError(f"frames in both train and val: {overlap[:5]}")
    unknown = sorted(set(stems) - set(train_frames) - set(val_frames))
    if unknown:
        raise ValueError(f"frames not in train/val splits: {unknown[:5]}")

    train = [(stem, train_frames[stem]["boxes"]) for stem in stems if stem in train_frames]
    val = [(stem, val_frames[stem]["boxes"]) for stem in stems if stem in val_frames]
    if not train:
        raise ValueError("no staged train frames")
    if not val:
        raise ValueError("no staged val frames")
    return train, val


def _full_input(frames, channels):
    return torch.from_numpy(np.ascontiguousarray(_stack_input(frames, channels))).permute(2, 0, 1)


def _predict_val(model, root, val, channels):
    model.eval()
    predictions = {}
    frames_eval = {}
    with torch.no_grad():
        for stem, boxes in val:
            frames = _load_frames(root, stem)
            logits = model(_full_input(frames, channels)[None])
            flat_index = int(logits[0, 0].argmax())
            out_w = logits.shape[-1]
            row, col = divmod(flat_index, out_w)
            x, y = float(col * 4), float(row * 4)
            conf = float(torch.sigmoid(logits[0, 0, row, col]))
            predictions[stem] = [[x - 5.0, y - 5.0, x + 5.0, y + 5.0, conf]]
            frames_eval[stem] = {"boxes": boxes}
    model.train()
    return predictions, frames_eval


def _metrics(predictions, frames_eval, threshold):
    return strongest_metrics(list(frames_eval), predictions, frames_eval, threshold)


def _save_predictions(path, predictions_path, val_frames, predictions, threshold):
    optimum = _metrics(predictions, val_frames, threshold)
    fixed = _metrics(predictions, val_frames, FIXED_THRESHOLD)
    optimum["threshold"] = threshold
    fixed["threshold"] = FIXED_THRESHOLD
    result = {
        "split": "val",
        "weights": str(predictions_path),
        "imgsz": 1280,
        "selection": "validation_optimum",
        "threshold": threshold,
        "matches": [],
        "images": len(val_frames),
        "metrics": {"fixed_017": fixed, "optimum": optimum},
        "predictions": predictions,
    }
    path.write_text(json.dumps(result, indent=2))
    return optimum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("local-data/temporal"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--channels", type=int, choices=(3, 9), default=9)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch <= 0:
        parser.error("--epochs and --batch must be positive")
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")

    train, val = _load_splits(args.root)

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rng = np.random.default_rng(args.seed)
    model = BallHeatmap(in_channels=args.channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    args.output.mkdir(parents=True)
    best_path = args.output / "best.pt"
    best_f1 = -1.0
    best_meta = {}
    model.train()

    for epoch in range(args.epochs):
        order = rng.permutation(len(train))
        pending_x, pending_y, total_loss, batches = [], [], 0.0, 0
        samples_seen = 0

        def flush():
            nonlocal total_loss, batches, pending_x, pending_y
            if not pending_x:
                return
            x = torch.stack(pending_x)
            y = torch.stack(pending_y)
            optimizer.zero_grad()
            loss = heatmap_loss(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(pending_x)
            batches += 1
            pending_x, pending_y = [], []

        for index in order:
            stem, boxes = train[index]
            frames = _load_frames(args.root, stem)  # one np.load per frame per epoch
            for _ in range(SAMPLES_PER_FRAME):
                x, y = make_sample(frames, boxes, args.channels, rng)
                pending_x.append(x)
                pending_y.append(y)
                samples_seen += 1
                if len(pending_x) >= args.batch:
                    flush()
            del frames
        flush()
        train_loss = total_loss / max(1, samples_seen)
        print(f"epoch {epoch + 1}/{args.epochs} loss {train_loss:.4f}", flush=True)

        if (epoch + 1) % EVAL_EVERY == 0 or epoch + 1 == args.epochs:
            predictions, frames_eval = _predict_val(model, args.root, val, args.channels)
            stems = list(frames_eval)
            threshold = optimum_threshold(stems, predictions, frames_eval)
            metrics = _metrics(predictions, frames_eval, threshold)
            print(f"epoch {epoch + 1} val f1 {metrics['f1']:.4f} "
                  f"precision {metrics['precision']:.4f} recall {metrics['recall']:.4f} "
                  f"threshold {threshold:.4f}", flush=True)
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_meta = {
                    "epoch": epoch + 1,
                    "f1": metrics["f1"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "threshold": threshold,
                    "channels": args.channels,
                    "epochs": args.epochs,
                    "batch": args.batch,
                    "seed": args.seed,
                    "steps": batches,
                }
                torch.save(model.state_dict(), best_path)
                _save_predictions(args.output / "predictions.json", best_path,
                                  frames_eval, predictions, threshold)
                (args.output / "metadata.json").write_text(json.dumps(best_meta, indent=2))

    summary = {
        "output": str(args.output), "best_epoch": best_meta.get("epoch"),
        "f1": best_meta.get("f1"), "threshold": best_meta.get("threshold"),
        "channels": args.channels, "epochs": args.epochs, "seed": args.seed,
        "train_frames": len(train), "val_frames": len(val),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

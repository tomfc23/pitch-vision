#!/usr/bin/env python3
"""Fine-tune the wide-vs-skip tracking gate on clean local npz data.

    python gate/retrain.py --data local-data/gate-retrain --output local-data/gate-run
    python gate/retrain.py --evaluate-rm frames.npz --weights local-data/gate-run/best.pt --baseline
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import v2

HEIGHT, WIDTH = 126, 224
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "track_gate_v1.pt"

AUGMENT = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2),
    v2.RandomGrayscale(p=0.15),
    v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.1),
])


def auc(scores, labels):
    """Rank-based ROC AUC, averaged ranks for ties."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    ranks = np.empty(len(scores), float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and ordered[end] == ordered[start]:
            end += 1
        ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    rank_of = np.empty(len(scores), float)
    rank_of[order] = ranks
    return float((rank_of[labels].sum() - positives * (positives + 1) / 2.0)
                 / (positives * negatives))


def metrics(scores, labels, shots=None):
    """Per-shot AUC (mean probability per shot) when shot ids exist, else frame AUC."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    if scores.shape != labels.shape:
        raise ValueError(f"scores/labels length mismatch: {scores.shape} vs {labels.shape}")
    result = {"frames": int(len(labels))}
    if shots is None:
        result["auc"] = auc(scores, labels)
        return result
    shots = np.asarray(shots)
    if shots.shape != labels.shape:
        raise ValueError(f"shots/labels length mismatch: {shots.shape} vs {labels.shape}")
    ids = np.unique(shots)
    shot_scores = np.array([scores[shots == shot].mean() for shot in ids])
    shot_labels = np.array([labels[shots == shot].max() for shot in ids])
    result["auc"] = auc(shot_scores, shot_labels)
    result["shot_count"] = int(len(ids))
    return result


def load_split(path, require_labels=True):
    with np.load(path) as data:
        if "images" not in data:
            raise ValueError(f"{path}: missing images")
        images = np.ascontiguousarray(data["images"])
        labels = data["labels"] if "labels" in data else None
        shots = data["shots"] if "shots" in data else None
    if images.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8 images, got {images.dtype}")
    if images.ndim != 4 or images.shape[1:] != (HEIGHT, WIDTH, 3):
        raise ValueError(f"{path}: expected N,{HEIGHT},{WIDTH},3 images, got {images.shape}")
    if labels is None:
        if require_labels:
            raise ValueError(f"{path}: missing labels")
    else:
        if labels.dtype != np.float32:
            raise ValueError(f"{path}: expected float32 labels, got {labels.dtype}")
        if labels.shape != (len(images),):
            raise ValueError(f"{path}: expected labels shape {(len(images),)}, got {labels.shape}")
    if shots is not None:
        if shots.dtype != np.int32:
            raise ValueError(f"{path}: expected int32 shots, got {shots.dtype}")
        if shots.shape != (len(images),):
            raise ValueError(f"{path}: expected shots shape {(len(images),)}, got {shots.shape}")
    return images, labels, shots


def build_model(weights_path, seed=17, reset_head=True):
    """Load MobileNetV3-Small; optionally reset the decision head to fresh init for training."""
    torch.manual_seed(seed)
    model = mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    if reset_head:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def score_images(model, images, batch=128, device="cpu"):
    """Probabilities for uint8 N,H,W,3 RGB images, scaled to 0..1 like gate.infer."""
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            chunk = torch.from_numpy(np.ascontiguousarray(images[start:start + batch]))
            chunk = chunk.permute(0, 3, 1, 2).float().div_(255.0).to(device)
            logits = model(chunk)
            outputs.append(torch.sigmoid(logits).reshape(-1).cpu())
    if not outputs:
        return np.empty(0, np.float32)
    return torch.cat(outputs).numpy()


def _augment_batch(images):
    batch = images.float().div_(255.0)
    return AUGMENT(batch)


def evaluate_rm(args):
    images, labels, shots = load_split(args.evaluate_rm, require_labels=False)
    model = build_model(args.weights, seed=args.seed, reset_head=False)
    scores = score_images(model, images, batch=args.batch)
    result = {"weights": str(args.weights), "count": int(len(scores)), "scores": scores.tolist()}
    if labels is not None:
        result["metrics"] = metrics(scores, labels, shots)
    if args.baseline:
        baseline_model = build_model(DEFAULT_WEIGHTS, seed=args.seed, reset_head=False)
        baseline_scores = score_images(baseline_model, images, batch=args.batch)
        baseline = {"weights": str(DEFAULT_WEIGHTS), "scores": baseline_scores.tolist()}
        if labels is not None:
            baseline["metrics"] = metrics(baseline_scores, labels, shots)
        result["baseline"] = baseline
    print(json.dumps(result), flush=True)
    return 0


def train(args):
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    train_images, train_labels, _ = load_split(args.data / "train.npz")
    val_images, val_labels, val_shots = load_split(args.data / "val.npz")
    test_images, test_labels, test_shots = load_split(args.data / "test.npz")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.weights, seed=args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    x_train = torch.from_numpy(train_images).permute(0, 3, 1, 2)
    y_train = torch.from_numpy(train_labels)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=0)

    args.output.mkdir(parents=True)
    best_path = args.output / "best.pt"
    best_auc, best_epoch, best_state, best_val_metrics = -float("inf"), 0, None, {}
    selection = "shot_auc" if val_shots is not None else "frame_auc"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for images, targets in loader:
            batch = _augment_batch(images)
            optimizer.zero_grad()
            loss = criterion(model(batch).reshape(-1), targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
            seen += len(targets)
        val_scores = score_images(model, val_images)
        val_metrics = metrics(val_scores, val_labels, val_shots)
        val_auc = val_metrics["auc"]
        print(f"epoch {epoch}/{args.epochs} loss {total_loss / max(1, seen):.4f} "
              f"val_{selection} {val_auc:.4f}", flush=True)
        if best_state is None or val_auc > best_auc:
            best_auc, best_epoch, best_val_metrics = val_auc, epoch, val_metrics
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(best_state)
    test_scores = score_images(model, test_images)
    test_metrics = metrics(test_scores, test_labels, test_shots)
    metadata = {
        "weights": str(best_path),
        "epochs": args.epochs,
        "seed": args.seed,
        "batch": args.batch,
        "lr": args.lr,
        "best_epoch": best_epoch,
        "selection": selection,
        "val_auc": best_auc,
        "val_metrics": best_val_metrics,
        "val_shot_count": best_val_metrics.get("shot_count"),
        "test_auc": test_metrics["auc"],
        "test_metrics": test_metrics,
        "test_shot_count": test_metrics.get("shot_count"),
        "train_frames": int(len(train_labels)),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"test_{selection} {test_metrics['auc']:.4f}", flush=True)
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory with train.npz, val.npz, test.npz")
    parser.add_argument("--output", type=Path, help="fresh output directory")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="checkpoint to initialise features from / evaluate")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--evaluate-rm", type=Path, help="score images in this npz and print JSON")
    parser.add_argument("--baseline", action="store_true",
                        help="with --evaluate-rm, also score with the existing checkpoint")
    args = parser.parse_args(argv)
    if args.evaluate_rm is not None:
        return evaluate_rm(args)
    if args.data is None or args.output is None:
        parser.error("--data and --output are required unless --evaluate-rm is used")
    if args.epochs <= 0 or args.batch <= 0 or args.lr <= 0:
        parser.error("--epochs, --batch and --lr must be positive")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())

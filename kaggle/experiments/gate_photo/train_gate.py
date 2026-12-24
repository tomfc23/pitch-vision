#!/usr/bin/env python3
"""Experiment (Kaggle GPU): photo-robust gate with per-image normalization and strong photo augmentation.

Self-contained Kaggle script. Reads attached datasets under /kaggle/input:
    soccernet-30-matches-1fps-frames   (one directory per match half of JPEG frames)
    soccernet-30-matches-1fps-labels   (frames_labels.csv)
    soccernet-track-gate-v1            (track_gate_v1.pt)
Rebuilds the same cleaned dataset and shot split as gate/retrain_data.py in RAM, trains
MobileNetV3-Small with built-in per-image per-channel normalization and GPU photo augmentation
(hflip, luminance grayscale, per-sample gamma, exposure gain clipping, per-channel gamma, RGB
channel permutation, Gaussian noise), oversamples La Liga train rows 2x with seeded multinomial
sampling, selects by validation shot AUC, and evaluates test shot AUC plus fixed-threshold 0.4
overall and per-match test metrics and the Real Madrid-Liverpool diagnostic (never trained).
Writes best.pt, metadata.json, results.json, predictions.npz.

    python train_gate.py     # on Kaggle GPU, no arguments needed
"""

import argparse
import csv
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v3_small

try:
    from tqdm import tqdm
except Exception:  # tqdm is optional
    def tqdm(iterable, **kwargs):
        return iterable

# Exact 14 clean usable matches split as in splits/matches.json (9 train, 3 val, 2 test).
SPLITS = {
    "train": (
        "england_epl__2014-2015__2015-02-21_-_18-00_Chelsea_1_-_1_Burnley",
        "england_epl__2015-2016__2015-12-05_-_20-30_Chelsea_0_-_1_Bournemouth",
        "england_epl__2016-2017__2016-09-16_-_22-00_Chelsea_1_-_2_Liverpool",
        "europe_uefa-champions-league__2015-2016__2015-11-03_-_22-45_B._Monchengladbach_1_-_1_Juventus",
        "germany_bundesliga__2014-2015__2015-05-16_-_16-30_Wolfsburg_2_-_1_Dortmund",
        "italy_serie-a__2016-2017__2017-01-15_-_17-00_Napoli_3_-_1_Pescara",
        "italy_serie-a__2016-2017__2017-04-24_-_21-45_Pescara_1_-_4_AS_Roma",
        "spain_laliga__2015-2016__2015-09-12_-_17-00_Espanyol_0_-_6_Real_Madrid",
        "spain_laliga__2015-2016__2016-04-20_-_23-00_Real_Madrid_3_-_0_Villarreal",
    ),
    "val": (
        "england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal",
        "england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea",
        "europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv",
    ),
    "test": (
        "england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal",
        "spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad",
    ),
}
USABLE_MATCHES = tuple(m for split in ("train", "val", "test") for m in SPLITS[split])
MAIN_CAMERAS = ("Main camera center", "Main camera left", "Main camera right")
REPLAY_VALUES = ("real-time", "replay")
HEIGHT, WIDTH = 126, 224
IMAGE_SIZE = (WIDTH, HEIGHT)
CROP_TOP = 0.12
MAX_SAMPLES_PER_SHOT = 4

RM_MATCH = "europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool"
RM_HALF = "1_720p.mkv"
RM_SECONDS = (600, 899)
RM_REL_FPS = 25
RM_WIDE_INTERVALS = (
    (0, 796), (878, 2756), (2841, 3732), (3799, 4502),
    (5005, 5508), (6234, 6592), (6943, 7500),
)

EPS = 1e-3
NORMALIZATION_SPEC = {
    "type": "per_image_per_channel_standardize",
    "input": "RGB uint8 scaled to [0,1] by /255",
    "axes": "H,W",
    "mean": "per image per RGB channel",
    "std": "population std sqrt(mean((x-mean)^2)) over H,W",
    "eps": EPS,
    "formula": "(x - mean) / (std + 1e-3)",
    "applies_to": "training and inference",
}
LA_LIGA_MATCH_SUBSTRING = "spain_laliga"
LA_LIGA_SAMPLE_WEIGHT = 2.0
TEST_REPORT_THRESHOLD = 0.4
AUGMENTATION_SPEC = {
    "order": (
        "on [0,1] float RGB batch before normalization: "
        "horizontal_flip -> random_grayscale_luminance -> random_gamma -> "
        "random_exposure_gain -> random_per_channel_gamma -> "
        "random_channel_permutation -> gaussian_noise"
    ),
    "horizontal_flip": 0.5,
    "random_grayscale_luminance": 0.3,
    "random_gamma": {
        "probability": 0.7,
        "distribution": "log-uniform [0.4, 2.2], same gamma on all RGB channels",
        "range": [0.4, 2.2],
    },
    "random_exposure_gain": {
        "probability": 0.5,
        "gain": "uniform [0.5, 1.8] applied to all RGB channels, then clamp [0,1]",
        "range": [0.5, 1.8],
        "note": (
            "linear gain cancels under per-image per-channel normalization; only the "
            "clamped highlight clipping survives normalization"
        ),
    },
    "random_per_channel_gamma": {
        "probability": 0.3,
        "distribution": "independent per-channel uniform [0.6, 1.7]",
        "range": [0.6, 1.7],
    },
    "random_channel_permutation": 0.2,
    "gaussian_noise_std": 0.02,
    "gaussian_noise_probability": 0.3,
}


def sample_indices(count, limit=MAX_SAMPLES_PER_SHOT):
    """Evenly spaced unique row positions, capped at limit."""
    if count <= 0:
        return []
    picks = min(count, limit)
    return sorted(set(int(round(i)) for i in np.linspace(0, count - 1, picks)))


def normalize_batch(images, eps=EPS):
    """Standardize N,C,H,W float images: per image per channel over H,W."""
    mean = images.mean(dim=(-2, -1), keepdim=True)
    std = images.var(dim=(-2, -1), unbiased=False, keepdim=True).sqrt()
    return (images - mean) / (std + eps)


def augment_and_normalize(images):
    """GPU photo augmentation of N,H,W,3 uint8 RGB batch, then per-image channel normalization."""
    x = images.permute(0, 3, 1, 2).float() / 255.0
    n = x.shape[0]
    device = x.device
    flip = torch.rand(n, device=device) < 0.5
    if flip.any():
        x[flip] = x[flip].flip(-1)
    gray = torch.rand(n, device=device) < 0.3
    if gray.any():
        weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
        lum = (x[gray] * weights).sum(dim=1, keepdim=True)
        x[gray] = lum
    gamma_on = torch.rand(n, device=device) < 0.7
    if gamma_on.any():
        low, high = np.log(0.4), np.log(2.2)
        gamma = torch.exp(torch.empty(int(gamma_on.sum()), device=device).uniform_(low, high))
        x[gamma_on] = x[gamma_on].clamp(0.0, 1.0).pow(gamma.view(-1, 1, 1, 1))
    exposure_on = torch.rand(n, device=device) < 0.5
    if exposure_on.any():
        gain = 0.5 + 1.3 * torch.rand(int(exposure_on.sum()), 1, 1, 1, device=device)
        x[exposure_on] = (x[exposure_on] * gain).clamp_(0.0, 1.0)
    channel_gamma_on = torch.rand(n, device=device) < 0.3
    if channel_gamma_on.any():
        gamma = 0.6 + 1.1 * torch.rand(int(channel_gamma_on.sum()), 3, 1, 1, device=device)
        x[channel_gamma_on] = x[channel_gamma_on].clamp(0.0, 1.0).pow(gamma)
    perm_on = torch.rand(n, device=device) < 0.2
    if perm_on.any():
        order = torch.rand(int(perm_on.sum()), 3, device=device).argsort(dim=1)
        mask = order.view(-1, 3, 1, 1).expand(-1, 3, x.shape[2], x.shape[3])
        x[perm_on] = torch.gather(x[perm_on], 1, mask)
    noise = torch.rand(n, device=device) < 0.3
    if noise.any():
        x[noise] = (x[noise] + torch.randn_like(x[noise]) * 0.02).clamp_(0.0, 1.0)
    return normalize_batch(x)


def train_row_weights(matches, weight=LA_LIGA_SAMPLE_WEIGHT):
    """Per-row sampling weights: La Liga rows get weight, all others 1.0."""
    return torch.tensor(
        [weight if LA_LIGA_MATCH_SUBSTRING in str(match) else 1.0 for match in matches],
        dtype=torch.float32,
    )


def sample_train_indices(weights, num_samples, generator):
    """Sample num_samples train indices with replacement from per-row weights."""
    return torch.multinomial(weights, num_samples=num_samples, replacement=True, generator=generator)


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


def threshold_metrics(scores, labels, thresholds):
    """Precision/recall/F1 for score >= threshold against boolean labels."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    if scores.shape != labels.shape:
        raise ValueError(f"scores/labels length mismatch: {scores.shape} vs {labels.shape}")
    table = {}
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int((predicted & labels).sum())
        fp = int((predicted & ~labels).sum())
        fn = int((~predicted & labels).sum())
        tn = int((~predicted & ~labels).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        table[f"{threshold:g}"] = {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "predicted": int(predicted.sum()),
        }
    return table


def test_metrics_at_threshold(scores, labels, shots, matches, threshold=TEST_REPORT_THRESHOLD):
    """Overall and per-match metrics at a fixed threshold on test shot mean scores."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    shots = np.asarray(shots)
    matches = np.asarray(matches)
    if scores.shape != labels.shape or scores.shape != shots.shape or scores.shape != matches.shape:
        raise ValueError("scores, labels, shots and matches must have the same length")

    def summarize(shot_scores, shot_labels):
        predicted = shot_scores >= threshold
        tp = int((predicted & shot_labels).sum())
        fp = int((predicted & ~shot_labels).sum())
        fn = int((~predicted & shot_labels).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tp": tp, "fp": fp, "fn": fn, "shot_count": int(len(shot_scores)),
        }

    ids = np.unique(shots)
    if len(ids) == 0:
        empty = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                 "tp": 0, "fp": 0, "fn": 0, "shot_count": 0}
        return empty, {}
    shot_scores = np.array([scores[shots == shot].mean() for shot in ids])
    shot_labels = np.array([labels[shots == shot].max() for shot in ids])
    shot_matches = np.array([matches[shots == shot][0] for shot in ids])
    overall = summarize(shot_scores, shot_labels)
    per_match = {}
    for match in sorted(set(shot_matches.tolist())):
        selected = shot_matches == match
        per_match[match] = summarize(shot_scores[selected], shot_labels[selected])
    return overall, per_match


def rm_labels(seconds, intervals=RM_WIDE_INTERVALS, start=RM_SECONDS[0], fps=RM_REL_FPS):
    """Manual wide mask: relative 25 fps frame (second - start) * fps inside [a, b)."""
    labels = []
    for second in seconds:
        frame = (int(second) - start) * fps
        labels.append(1.0 if any(a <= frame < b for a, b in intervals) else 0.0)
    return np.asarray(labels, np.float32)


def plan_rows(rows, match_split, usable=USABLE_MATCHES, rm_match=RM_MATCH,
              rm_seconds=RM_SECONDS):
    """Return sampled plans per split, Real Madrid diagnostic rows, and missed usable matches."""
    usable = set(usable)
    grouped = defaultdict(list)
    rm_rows = []
    for row in rows:
        match = row["match"]
        if match == rm_match and row["half"] == RM_HALF:
            second = int(row["second"])
            if rm_seconds[0] <= second <= rm_seconds[1]:
                rm_rows.append(row)
        if match not in usable:
            continue
        camera = row["camera_angle"].strip()
        replay = row["replay"].strip()
        if not camera or replay not in REPLAY_VALUES:
            continue
        grouped[(match, row["half"])].append(row)

    plans = {split: [] for split in ("train", "val", "test")}
    shot_id = 0
    missed = []
    for match in sorted(usable):
        split = match_split.get(match)
        if split not in plans:
            missed.append(match)
            continue
        halves = sorted({half for m, half in grouped if m == match})
        for half in halves:
            run_rows = grouped[(match, half)]
            run_rows.sort(key=lambda r: int(r["frame"]))
            runs = []
            for row in run_rows:
                key = (row["camera_angle"].strip(), row["replay"].strip())
                if runs and runs[-1][0] == key:
                    runs[-1][1].append(row)
                else:
                    runs.append((key, [row]))
            for (camera, replay), members in runs:
                current_shot = shot_id
                shot_id += 1
                for index in sample_indices(len(members)):
                    plans[split].append({
                        "shot": current_shot,
                        "label": 1.0 if camera in MAIN_CAMERAS and replay == "real-time" else 0.0,
                        "row": members[index],
                    })
    return plans, rm_rows, missed


def prepare_image(path):
    """Decode JPEG, crop top 12%, resize to RGB uint8 HWC."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        image = image.crop((0, int(height * CROP_TOP), width, height))
        image = image.resize(IMAGE_SIZE)
        return np.asarray(image, dtype=np.uint8)


def build_model(weights_path, seed=17):
    """MobileNetV3-Small initialised from features, final Linear head reset (as gate/retrain.py)."""
    torch.manual_seed(seed)
    model = mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def score_images(model, images, batch=128, device="cpu"):
    """Probabilities for uint8 N,H,W,3 RGB images with built-in normalization."""
    device = torch.device(device)
    use_amp = device.type == "cuda"
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            chunk = torch.from_numpy(np.ascontiguousarray(images[start:start + batch])).to(device)
            x = chunk.permute(0, 3, 1, 2).float().div_(255.0)
            x = normalize_batch(x)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            outputs.append(torch.sigmoid(logits.float()).reshape(-1).cpu())
    if not outputs:
        return np.empty(0, np.float32)
    return torch.cat(outputs).numpy().astype(np.float32)


def load_split_images(frames_root, entries, with_meta, label):
    """Load frame entries into a uint8 N,H,W,3 array, printing progress."""
    rows = [entry["row"] for entry in entries] if with_meta else list(entries)
    images = np.empty((len(rows), HEIGHT, WIDTH, 3), dtype=np.uint8)
    paths = [frames_root / row["dir"] / f"{int(row['frame']):06d}.jpg" for row in rows]
    print(f"loading {len(rows)} {label} frames...", flush=True)
    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, image in enumerate(pool.map(prepare_image, paths)):
            images[i] = image
            if (i + 1) % 2000 == 0 or i + 1 == len(rows):
                print(f"  {label} {i + 1}/{len(rows)}", flush=True)
    if with_meta:
        labels = np.asarray([entry["label"] for entry in entries], dtype=np.float32)
        shots = np.asarray([entry["shot"] for entry in entries], dtype=np.int32)
        return images, labels, shots
    return images


def find_input_file(inputs, name):
    hits = sorted(inputs.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {inputs}")
    return hits[0]


def find_frames_root(inputs, rows):
    seen = set()
    for row in rows:
        directory = row["dir"]
        if directory in seen:
            continue
        seen.add(directory)
        for path in inputs.rglob(directory):
            if path.is_dir() and (path / "000000.jpg").exists():
                return path.parent
    raise FileNotFoundError(f"frames dataset not found under {inputs}")


def train(args):
    inputs = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels_path = Path(args.labels) if args.labels else find_input_file(inputs, "frames_labels.csv")
    weights_path = Path(args.weights) if args.weights else find_input_file(inputs, "track_gate_v1.pt")
    rows = list(csv.DictReader(labels_path.open()))
    frames_root = find_frames_root(inputs, rows)
    print(f"labels {labels_path}, weights {weights_path}, frames {frames_root}", flush=True)

    match_split = {match: split for split, matches in SPLITS.items() for match in matches}
    plans, rm_rows, missed = plan_rows(rows, match_split)
    rm_rows.sort(key=lambda r: int(r["frame"]))
    print(f"planned rows: " + ", ".join(f"{s}={len(plans[s])}" for s in ("train", "val", "test"))
          + f", rm={len(rm_rows)}, missed={missed}", flush=True)

    train_matches = np.asarray([entry["row"]["match"] for entry in plans["train"]])
    train_weights = train_row_weights(train_matches)
    test_matches = np.asarray([entry["row"]["match"] for entry in plans["test"]])
    is_laliga = np.asarray([LA_LIGA_MATCH_SUBSTRING in match for match in train_matches], bool)
    oversampling_meta = {
        "match_substring": LA_LIGA_MATCH_SUBSTRING,
        "la_liga_weight": LA_LIGA_SAMPLE_WEIGHT,
        "other_weight": 1.0,
        "sampling": "torch.multinomial(weights, num_samples=len(train), replacement=True, generator)",
        "train_rows": int(len(train_matches)),
        "la_liga_rows": int(is_laliga.sum()),
        "other_rows": int((~is_laliga).sum()),
        "weights_by_match": {
            match: float(w) for match, w in sorted(
                zip(train_matches.tolist(), train_weights.tolist()))
        },
    }

    data = {}
    split_meta = {}
    for split in ("train", "val", "test"):
        entries = plans[split]
        images, labels, shots = load_split_images(frames_root, entries, True, split)
        data[split] = (images, labels, shots)
        split_meta[split] = {
            "count": int(len(entries)),
            "positives": int(labels.sum()),
            "shots": int(len({entry["shot"] for entry in entries})),
            "matches": sorted({entry["row"]["match"] for entry in entries}),
        }
        print(f"{split}: {split_meta[split]}", flush=True)

    rm_images = load_split_images(frames_root, rm_rows, False, "rm")
    rm_seconds = np.asarray([int(row["second"]) for row in rm_rows], dtype=np.int32)
    rm_labels_array = rm_labels(rm_seconds)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"device {device}, amp {use_amp}", flush=True)

    model = build_model(weights_path, seed=args.seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_images, train_labels, _ = data["train"]
    val_images, val_labels, val_shots = data["val"]
    test_images, test_labels, test_shots = data["test"]
    x_train = torch.from_numpy(train_images)
    y_train = torch.from_numpy(train_labels)
    generator = torch.Generator().manual_seed(args.seed)

    best_path = out / "best.pt"
    best_auc, best_epoch, best_state, best_val_metrics = -float("inf"), 0, None, {}
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = sample_train_indices(train_weights, len(train_labels), generator)
        sampled_laliga = int(is_laliga[perm.numpy()].sum())
        total_loss, seen = 0.0, 0
        for start in tqdm(range(0, len(perm), args.batch), desc=f"epoch {epoch}", leave=False):
            idx = perm[start:start + args.batch]
            images = x_train[idx].to(device, non_blocking=True)
            targets = y_train[idx].to(device, non_blocking=True)
            batch = augment_and_normalize(images)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(batch).reshape(-1)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(targets)
            seen += len(targets)
        scheduler.step()
        mean_loss = total_loss / max(1, seen)
        val_scores = score_images(model, val_images, batch=args.batch, device=device)
        val_metrics = metrics(val_scores, val_labels, val_shots)
        val_auc = val_metrics["auc"]
        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "val_shot_auc": val_auc,
            "lr": optimizer.param_groups[0]["lr"],
            "sampled_la_liga": sampled_laliga,
            "sampled_other": int(len(train_labels) - sampled_laliga),
        })
        improved = bool(np.isfinite(val_auc) and val_auc > best_auc)
        print(f"epoch {epoch}/{args.epochs} loss {mean_loss:.4f} val_shot_auc {val_auc:.4f}"
              + (" *" if improved else ""), flush=True)
        if improved:
            best_auc, best_epoch, best_val_metrics = val_auc, epoch, val_metrics
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            torch.save(best_state, best_path)

    if best_state is None:
        raise RuntimeError("no epoch produced a finite validation AUC")
    model.load_state_dict(best_state)
    model.to(device)

    test_scores = score_images(model, test_images, batch=args.batch, device=device)
    test_metrics = metrics(test_scores, test_labels, test_shots)
    test_overall_04, test_per_match_04 = test_metrics_at_threshold(
        test_scores, test_labels, test_shots, test_matches, TEST_REPORT_THRESHOLD)
    rm_scores = score_images(model, rm_images, batch=args.batch, device=device)
    rm_auc = auc(rm_scores, rm_labels_array)
    rm_table = threshold_metrics(rm_scores, rm_labels_array, (0.05, 0.1, 0.2, 0.3, 0.5))

    metadata = {
        "weights": str(best_path),
        "initial_weights": str(weights_path),
        "best_epoch": best_epoch,
        "selection": "val_shot_auc",
        "val_auc": best_auc,
        "val_metrics": best_val_metrics,
        "test_auc": test_metrics["auc"],
        "test_metrics": test_metrics,
        "test_metrics_at_0_4": test_overall_04,
        "test_metrics_at_0_4_per_match": test_per_match_04,
        "train_oversampling": oversampling_meta,
        "args": {
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
            "seed": args.seed, "optimizer": "AdamW",
            "scheduler": f"CosineAnnealingLR(T_max={args.epochs})",
            "precision": "amp" if use_amp else "fp32",
            "model": "mobilenet_v3_small, final Linear reset",
        },
        "normalization": NORMALIZATION_SPEC,
        "augmentation": AUGMENTATION_SPEC,
        "rule": {
            "usable_matches": list(USABLE_MATCHES),
            "row_filter": "nonblank camera_angle and replay in ['real-time','replay']",
            "grouping": "consecutive (match, half, camera_angle, replay) runs after sorting by frame",
            "samples_per_shot": MAX_SAMPLES_PER_SHOT,
            "label_positive": {"camera_angle": list(MAIN_CAMERAS), "replay": "real-time"},
            "image": {"crop_top_fraction": CROP_TOP, "size": list(IMAGE_SIZE), "color": "RGB"},
            "real_madrid_liverpool": "diagnostic only, never train",
        },
        "splits": split_meta,
        "diagnostic": {
            "match": RM_MATCH,
            "half": RM_HALF,
            "second_range": list(RM_SECONDS),
            "count": int(len(rm_rows)),
            "wide": int(rm_labels_array.sum()),
            "other": int((1 - rm_labels_array).sum()),
            "wide_intervals_relative_frames_25fps": [list(iv) for iv in RM_WIDE_INTERVALS],
            "matches_missing_from_splits": missed,
        },
    }
    results = {
        "val_shot_auc": best_auc,
        "val_metrics": best_val_metrics,
        "test_shot_auc": test_metrics["auc"],
        "test_metrics": test_metrics,
        "test_metrics_at_0_4": test_overall_04,
        "test_metrics_at_0_4_per_match": test_per_match_04,
        "train_oversampling": oversampling_meta,
        "best_epoch": best_epoch,
        "rm": {
            "auc": rm_auc,
            "frames": int(len(rm_labels_array)),
            "wide": int(rm_labels_array.sum()),
            "other": int((1 - rm_labels_array).sum()),
            "thresholds": rm_table,
        },
        "epoch_history": history,
        "metadata": metadata,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(
        out / "predictions.npz",
        val_scores=val_scores.astype(np.float32), val_labels=val_labels, val_shots=val_shots,
        test_scores=test_scores.astype(np.float32), test_labels=test_labels, test_shots=test_shots,
        rm_scores=rm_scores.astype(np.float32), rm_labels=rm_labels_array, rm_seconds=rm_seconds,
    )

    print(f"best epoch {best_epoch} val_shot_auc {best_auc:.4f} test_shot_auc {test_metrics['auc']:.4f}",
          flush=True)
    print(f"test@0.4 p={test_overall_04['precision']:.3f} r={test_overall_04['recall']:.3f} "
          f"f1={test_overall_04['f1']:.3f} (" + ", ".join(
              f"{match}: p={row['precision']:.3f} r={row['recall']:.3f} f1={row['f1']:.3f}"
              for match, row in test_per_match_04.items()) + ")", flush=True)
    print(f"rm auc {rm_auc:.4f} (" + ", ".join(
        f"{key}: p={row['precision']:.3f} r={row['recall']:.3f} f1={row['f1']:.3f}"
        for key, row in rm_table.items()) + ")", flush=True)
    print(f"saved outputs to {out}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="/kaggle/input")
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--labels", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.epochs <= 0 or args.batch <= 0 or args.lr <= 0:
        parser.error("--epochs, --batch and --lr must be positive")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())

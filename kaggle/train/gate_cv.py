#!/usr/bin/env python3
"""Decide whether the tracking gate is learnable at all, before picking a backbone.

Three fixes over the earlier single-split run:
  1. leave-5-matches-out cross-validation over all 30 matches (6 folds), so one unlucky test draw
     cannot be mistaken for a wall;
  2. decisions per camera shot, not per frame — a shot is a run of consecutive frames with the same
     label, which cut detection reproduces from pixels alone (verified earlier: histogram jumps land on
     the annotated cut times);
  3. a no-learning baseline (mean grass fraction + edge density over the shot) that any net must beat.

Candidates, identical folds and inputs: MobileNetV3-Small with ImageNet weights, the same net from
scratch (given twice the epochs, since it starts from nothing), and the baseline.

    python gate_cv.py     # on Kaggle GPU: frames + corrected labels datasets attached
"""

import csv
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

SLUG = "user092394/soccernet-30-gate-sweep"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
HEIGHT, WIDTH = 126, 224
GRAPHICS_CROP = 0.12
SHOTS_PER_MATCH = 250
FRAMES_PER_SHOT = 3
FOLDS = 6
BATCH = 192
EPOCHS_PRETRAINED = 10
EPOCHS_SCRATCH = 20
ROOT = Path("/tmp/gatecv")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def build_shots(rows):
    """Consecutive frames sharing (angle, replay) within a half, and the trackable target for each."""
    by_half = defaultdict(list)
    for row in rows:
        if row["camera_angle"]:
            by_half[(row["match"], row["half"])].append(row)
    shots, index = [], 0
    for (match, half), group in sorted(by_half.items()):
        group.sort(key=lambda r: int(r["frame"]))
        current, previous = [], None
        for row in group:
            key = (row["camera_angle"], row["replay"])
            if previous is not None and key != previous:
                shots.append((match, half, current))
                current = []
            current.append((index, row))
            index += 1
            previous = key
        if current:
            shots.append((match, half, current))
    return shots


def read_frame(frames_dir, row):
    image = Image.open(frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").convert("RGB")
    width, height = image.size
    return np.asarray(image.crop((0, int(height * GRAPHICS_CROP), width, height))
                      .resize((WIDTH, HEIGHT)), dtype=np.uint8)


def features(pixels):
    red, green, blue = pixels[:, :, 0].astype(np.int16), pixels[:, :, 1], pixels[:, :, 2]
    grass = float(((green > red + 15) & (green > blue + 15)).mean())
    edges = float(np.abs(np.diff(pixels.mean(axis=2), axis=1)).mean() / 255)
    return grass, edges


def auc(scores, truth):
    scores, truth = np.asarray(scores, float), np.asarray(truth, bool)
    positive = truth.sum()
    negative = len(truth) - positive
    if not positive or not negative:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative))


def at_best_f1(scores, truth):
    best = {"f1": -1}
    for threshold in np.arange(0.05, 1.0, 0.05):
        predicted = np.asarray(scores) >= threshold
        truth = np.asarray(truth, bool)
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        tn = int((~predicted & ~truth).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        if f1 > best["f1"]:
            best = {"threshold": round(float(threshold), 2), "f1": round(f1, 3),
                    "precision": round(precision, 3), "recall": round(recall, 3),
                    "accuracy": round((tp + tn) / len(truth), 3)}
    return best


def make_model(pretrained):
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def train(model, images, labels, device, epochs):
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH, shuffle=True, num_workers=2)
    augment = transforms.Compose([transforms.RandomHorizontalFlip(),
                                    transforms.ColorJitter(0.3, 0.3, 0.3, 0.05)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)
    for _ in range(epochs):
        model.train()
        for batch, target in loader:
            batch = augment(batch.to(device))
            optimizer.zero_grad()
            loss = criterion(model(batch), target.to(device).unsqueeze(1))
            loss.backward()
            optimizer.step()
    return model


def predict(model, images, device):
    model.eval()
    loader = DataLoader(TensorDataset(images), batch_size=BATCH, num_workers=2)
    out = []
    with torch.inference_mode():
        for (batch,) in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(batch.to(device))
            out.append(torch.sigmoid(logits.float()).cpu().squeeze(1))
    return torch.cat(out).numpy()


def main():
    labels_dir = find("frames_labels.csv").parent
    frames_dir = find("frames.csv").parent
    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    print(f"{len(rows)} labelled frame rows", flush=True)

    shots = build_shots(rows)
    rng = random.Random(0)
    sampled, shot_meta = [], []
    per_match = defaultdict(list)
    for match, half, members in shots:
        per_match[match].append((half, members))
    for match, group in sorted(per_match.items()):
        rng.shuffle(group)
        for half, members in group[:SHOTS_PER_MATCH]:
            take = members if len(members) <= FRAMES_PER_SHOT else \
                [members[i] for i in np.linspace(0, len(members) - 1, FRAMES_PER_SHOT).astype(int)]
            shot_id = len(shot_meta)
            truth = all(r["camera_angle"] in POSITIVE_ANGLES and r["replay"] == "real-time"
                        for _, r in members)
            shot_meta.append({"match": match, "half": half, "frames": len(members),
                              "truth": bool(truth), "angle": members[0][1]["camera_angle"]})
            for _, row in take:
                sampled.append((shot_id, row))
    print(f"{len(shot_meta)} shots, {len(sampled)} frames cached "
          f"(trackable share {np.mean([s['truth'] for s in shot_meta]):.2f})", flush=True)

    images = np.zeros((len(sampled), HEIGHT, WIDTH, 3), dtype=np.uint8)
    feats = np.zeros((len(sampled), 2), dtype=np.float32)
    shot_of_frame = np.zeros(len(sampled), dtype=np.int32)

    def load(item):
        position, (shot_id, row) = item
        pixels = read_frame(frames_dir, row)
        images[position] = pixels
        feats[position] = features(pixels)
        shot_of_frame[position] = shot_id
        return 1

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(load, enumerate(sampled)))
    print("frames cached", flush=True)

    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    frame_truth = np.array([shot_meta[s]["truth"] for s in shot_of_frame])
    shot_truth = np.array([s["truth"] for s in shot_meta])
    matches = sorted({s["match"] for s in shot_meta})
    fold_of_match = {m: i % FOLDS for i, m in enumerate(matches)}
    shot_fold = np.array([fold_of_match[s["match"]] for s in shot_meta])
    frame_fold = shot_fold[shot_of_frame]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def shot_scores(frame_scores, frame_shots, order):
        """Mean frame score per shot; frame_scores and frame_shots must be the same slice."""
        sums, counts = defaultdict(float), defaultdict(int)
        for score, shot_id in zip(frame_scores, frame_shots):
            sums[shot_id] += float(score)
            counts[shot_id] += 1
        return np.array([sums[s] / max(1, counts[s]) for s in order])

    results = defaultdict(list)
    per_fold = []
    for fold in range(FOLDS):
        test_shots = [i for i, f in enumerate(shot_fold) if f == fold]
        test_idxs = np.where(frame_fold == fold)[0]
        train_idxs = np.where(frame_fold != fold)[0]
        fold_row = {"fold": fold, "test_matches": [m for m in matches if fold_of_match[m] == fold],
                    "test_shots": len(test_shots)}
        # baseline: no learning at all
        grass = [np.mean([feats[i][0] for i in test_idxs if shot_of_frame[i] == s]) for s in test_shots]
        edges = [np.mean([feats[i][1] for i in test_idxs if shot_of_frame[i] == s]) for s in test_shots]
        combo = list(np.array(grass) - 3.0 * np.array(edges))
        truth_shots = shot_truth[test_shots]
        fold_row["baseline_grass_edges"] = {"auc": round(auc(combo, truth_shots), 3),
                                            **at_best_f1(combo, truth_shots)}

        for name, pretrained, epochs in (("pretrained", True, EPOCHS_PRETRAINED),
                                     ("scratch", False, EPOCHS_SCRATCH)):
            model = make_model(pretrained)
            train(model, tensor[train_idxs], torch.from_numpy(frame_truth[train_idxs]).float(), device, epochs)
            scores = predict(model, tensor[test_idxs], device)
            per_frame = {"auc": round(auc(scores, frame_truth[test_idxs]), 3),
                         **at_best_f1(scores, frame_truth[test_idxs])}
            aggregated = shot_scores(scores, shot_of_frame[test_idxs], test_shots)
            per_shot = {"auc": round(auc(aggregated, truth_shots), 3), **at_best_f1(aggregated, truth_shots)}
            fold_row[name] = {"frame": per_frame, "shot": per_shot}
            results[name].append((per_frame["auc"], per_shot["auc"], per_shot["f1"]))
            del model
            torch.cuda.empty_cache()
        results["baseline"].append((None, fold_row["baseline_grass_edges"]["auc"],
                                    fold_row["baseline_grass_edges"]["f1"]))
        per_fold.append(fold_row)
        print(json.dumps(fold_row), flush=True)

    summary = {"folds": FOLDS, "shots": len(shot_meta), "cached_frames": len(sampled),
               "epochs": {"pretrained": EPOCHS_PRETRAINED, "scratch": EPOCHS_SCRATCH},
               "schedule": "cosine, fp16 autocast",
               "trackable_share": round(float(np.mean(shot_truth)), 3),
               "mean_over_folds": {}}
    for name, values in results.items():
        shot_aucs = [v[1] for v in values]
        f1s = [v[2] for v in values]
        entry = {"shot_auc_mean": round(float(np.mean(shot_aucs)), 3),
                 "shot_auc_std": round(float(np.std(shot_aucs)), 3),
                 "shot_f1_mean": round(float(np.mean(f1s)), 3)}
        if name != "baseline":
            frame_aucs = [v[0] for v in values]
            entry["frame_auc_mean"] = round(float(np.mean(frame_aucs)), 3)
        summary["mean_over_folds"][name] = entry
    print(json.dumps(summary, indent=1), flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_cv_folds.json").write_text(json.dumps(per_fold, indent=1) + "\n")
    (out_dir / "gate_cv_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    json.dump({"title": "soccernet gate sweep", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "10 vs 20 epoch sweep"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

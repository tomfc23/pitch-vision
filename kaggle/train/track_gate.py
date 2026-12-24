#!/usr/bin/env python3
"""Train the tracking gate: a small CNN that answers "is this frame a live wide main-camera shot?"

Target = camera angle in {Main camera center, left, right} AND replay == real-time, from the corrected
labels dataset. Split by match, using our own train/val/test match split, so no match leaks across.

Why a CNN: SubQ Snap and pixel heuristics both land at 0.67-0.68 accuracy on this exact question
(soccernet-30-track-gate), with ~0.59 precision — about 40% of frames it says "track" are close-ups or
replays. A ResNet18 on 224px frames should clear that comfortably.

    python track_gate.py     # on Kaggle GPU: frames + labels datasets attached
"""

import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

SLUG = "user092394/soccernet-30-track-gate"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
HEIGHT, WIDTH = 126, 256
GRAPHICS_CROP = 0.12
TRAIN_FRAMES, VAL_FRAMES, TEST_FRAMES = 14000, 2500, 2500
EPOCHS = 8
BATCH = 128
ROOT = Path("/tmp/gate")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def sample(rows, split, count, rng):
    """Even spread over matches, natural class balance within the split."""
    by_match = defaultdict(list)
    for row in rows:
        if row["split"] == split and row["camera_angle"]:
            by_match[row["match"]].append(row)
    per_match = max(1, count // max(1, len(by_match)))
    picked = []
    for group in by_match.values():
        group.sort(key=lambda r: int(r["frame"]))
        picked += group[:: max(1, len(group) // per_match)][:per_match]
    rng.shuffle(picked)
    return picked[:count]


def cache(frames_dir, rows):
    images = np.zeros((len(rows), HEIGHT, WIDTH, 3), dtype=np.uint8)
    labels = np.zeros(len(rows), dtype=np.float32)

    def load(index_row):
        index, row = index_row
        image = Image.open(frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").convert("RGB")
        width, height = image.size
        image = image.crop((0, int(height * GRAPHICS_CROP), width, height))  # drop clock/score bug
        images[index] = np.asarray(image.resize((WIDTH, HEIGHT)), dtype=np.uint8)
        labels[index] = float(row["camera_angle"] in POSITIVE_ANGLES and row["replay"] == "real-time")
        return 1

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(load, enumerate(rows)))
    return images, labels


def loader(images, labels, shuffle):
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    return DataLoader(TensorDataset(tensor, torch.from_numpy(labels)),
                      batch_size=BATCH, shuffle=shuffle, num_workers=2)


def evaluate(model, loader, device):
    model.eval()
    scores, truth = [], []
    with torch.inference_mode():
        for batch, target in loader:
            batch = batch.to(device)
            scores.append(torch.sigmoid(model(batch)).cpu().squeeze(1))
            truth.append(target)
    return torch.cat(scores).numpy(), torch.cat(truth).numpy()


def metrics(scores, truth, threshold=0.5):
    predicted = scores >= threshold
    positive = truth == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = positive.sum()
    negatives = len(truth) - positives
    auc = ((ranks[positive].sum() - positives * (positives + 1) / 2) / max(1.0, positives * negatives))
    return {"threshold": threshold, "accuracy": round((tp + tn) / len(truth), 3),
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "auc": round(float(auc), 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    labels_dir = find("frames_labels.csv").parent
    frames_dir = find("frames.csv").parent
    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    rng = random.Random(0)
    train_rows = sample(rows, "train", TRAIN_FRAMES, rng)
    val_rows = sample(rows, "val", VAL_FRAMES, rng)
    test_rows = sample(rows, "test", TEST_FRAMES, rng)
    print(f"frames: {len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_train, y_train = cache(frames_dir, train_rows)
    x_val, y_val = cache(frames_dir, val_rows)
    x_test, y_test = cache(frames_dir, test_rows)
    print(f"cached; train positive rate {y_train.mean():.3f}", flush=True)

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    augment = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
    ])

    train_loader = loader(x_train, y_train, True)
    val_loader = loader(x_val, y_val, False)
    test_loader = loader(x_test, y_test, False)

    for epoch in range(EPOCHS):
        model.train()
        running = 0.0
        for batch, target in train_loader:
            batch, target = batch.to(device), target.to(device).unsqueeze(1)
            batch = augment(batch)
            optimizer.zero_grad()
            loss = criterion(model(batch), target)
            loss.backward()
            optimizer.step()
            running += float(loss) * len(batch)
        scheduler.step()
        val_scores, val_truth = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}: loss {running / len(train_rows):.4f} | "
              f"val {json.dumps(metrics(val_scores, val_truth))}", flush=True)

    test_scores, test_truth = evaluate(model, test_loader, device)
    summary = {
        "test": metrics(test_scores, test_truth),
        "test_at_recall_0_95": next((m for m in (metrics(test_scores, test_truth, t / 100)
                                                  for t in range(5, 100))
                                      if m["recall"] >= 0.95),
                                     metrics(test_scores, test_truth, 0.05)),
        "positive_rate_test": round(float(test_truth.mean()), 3),
        "frames": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "snap_reference": {"accuracy": 0.676, "precision": 0.588, "recall": 0.903, "f1": 0.713},
    }
    windows = defaultdict(list)
    for row, score, truth in zip(test_rows, test_scores, test_truth):
        windows[(row["match"], row["half"], int(row["frame"]) // 10)].append((score, truth))
    full = [w for w in windows.values() if len(w) == 10]
    window_scores = [float(np.mean([s for s, _ in w])) for w in full]
    window_truth = np.array([1.0 if np.mean([t for _, t in w]) >= 0.5 else 0.0 for w in full])
    summary["window_of_10"] = {"windows": len(full),
                               "positive_rate": round(float(window_truth.mean()), 3) if len(full) else 0,
                               "metrics": metrics(np.array(window_scores), window_truth) if len(full) else None}

    by_angle = defaultdict(lambda: [0, 0])
    for row, score in zip(test_rows, test_scores):
        hit = (score >= 0.5) == (row["camera_angle"] in POSITIVE_ANGLES and row["replay"] == "real-time")
        by_angle[row["camera_angle"]][0] += int(hit)
        by_angle[row["camera_angle"]][1] += 1
    summary["test_per_angle"] = {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_angle.items())}
    print(json.dumps(summary, indent=1), flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "track_gate_resnet18.pt")
    (out_dir / "track_gate_scores.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (out_dir / "track_gate_predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "half", "frame", "angle", "replay", "truth", "score"])
        for row, score, truth in zip(test_rows, test_scores, test_truth):
            writer.writerow([row["match"], row["half"], row["frame"], row["camera_angle"],
                             row["replay"], int(truth), round(float(score), 4)])

    json.dump({"title": "soccernet track gate", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "trained resnet18 track gate"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

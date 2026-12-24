#!/usr/bin/env python3
"""Train the shipping tracking gate: pretrained MobileNetV3-Small on all 30 matches.

Uses the recipe the leave-5-matches-out cross-validation picked (10 epochs, cosine, fp16, graphics
cropped, 224x126), now fitted on every match, and publishes weights plus a config that records the
cross-validated expectation. There is no honest holdout left once all 30 matches are used — the numbers
to quote come from the CV, so they travel in gate_config.json.

    python track_gate_final.py     # on Kaggle GPU: frames + labels datasets attached
"""

import csv
import json
import os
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

SLUG = "user092394/soccernet-track-gate-v1"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
HEIGHT, WIDTH = 126, 224
GRAPHICS_CROP = 0.12
FRAMES_PER_SHOT = 4
EPOCHS = 10
BATCH = 192
ROOT = Path("/tmp/gatefinal")
CV_NUMBERS = {"shot_auc_mean": 0.827, "shot_auc_std": 0.067, "shot_f1_mean": 0.592,
              "frame_auc_mean": 0.779, "baseline_shot_auc": 0.747,
              "protocol": "leave-5-matches-out, 6 folds, 5444 shots, per-shot decisions"}


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def main():
    labels_dir = find("frames_labels.csv").parent
    frames_dir = find("frames.csv").parent
    rows = [r for r in csv.DictReader((labels_dir / "frames_labels.csv").open()) if r["camera_angle"]]

    by_half = defaultdict(list)
    for row in rows:
        by_half[(row["match"], row["half"])].append(row)
    sampled, shots = [], []
    for (match, half), group in sorted(by_half.items()):
        group.sort(key=lambda r: int(r["frame"]))
        current, previous = [], None
        for row in group:
            key = (row["camera_angle"], row["replay"])
            if previous is not None and key != previous:
                shots.append(current)
                current = []
            current.append(row)
            previous = key
        if current:
            shots.append(current)
    for members in shots:
        take = members if len(members) <= FRAMES_PER_SHOT else \
            [members[i] for i in np.linspace(0, len(members) - 1, FRAMES_PER_SHOT).astype(int)]
        sampled += take
    print(f"{len(shots)} shots, {len(sampled)} frames", flush=True)

    images = np.zeros((len(sampled), HEIGHT, WIDTH, 3), dtype=np.uint8)
    labels = np.zeros(len(sampled), dtype=np.float32)

    def load(item):
        index, row = item
        image = Image.open(frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").convert("RGB")
        width, height = image.size
        images[index] = np.asarray(image.crop((0, int(height * GRAPHICS_CROP), width, height))
                                   .resize((WIDTH, HEIGHT)), dtype=np.uint8)
        labels[index] = float(row["camera_angle"] in POSITIVE_ANGLES and row["replay"] == "real-time")
        return 1

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(load, enumerate(sampled)))
    print(f"cached {len(sampled)} frames, trackable {labels.mean():.3f}", flush=True)

    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    model.to(device)
    loader = DataLoader(TensorDataset(tensor, torch.from_numpy(labels)),
                        batch_size=BATCH, shuffle=True, num_workers=2)
    augment = transforms.Compose([transforms.RandomHorizontalFlip(),
                                  transforms.ColorJitter(0.3, 0.3, 0.3, 0.05)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for batch, target in loader:
            batch = augment(batch.to(device))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = criterion(model(batch), target.to(device).unsqueeze(1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(batch)
        scheduler.step()
        print(f"epoch {epoch + 1}: loss {total / len(sampled):.4f}", flush=True)

    config = {
        "model": "mobilenet_v3_small",
        "weights": "track_gate_v1.pt",
        "preprocess": {"graphics_crop": GRAPHICS_CROP, "size": [WIDTH, HEIGHT], "scale": "0..1, RGB"},
        "threshold": 0.2,
        "threshold_note": "CV best-F1 thresholds ranged 0.05-0.25; calibrate on your own matches, "
                          "lower it if a missed wide shot costs more than a wasted close-up.",
        "target": "live wide main camera (Main camera center/left/right AND replay == real-time)",
        "trained_on": {"matches": 30, "shots": len(shots), "frames": len(sampled),
                       "trackable_share": round(float(labels.mean()), 3),
                       "epochs": EPOCHS, "batch": BATCH},
        "note_on_metrics": "all real metrics come from the CV; there is no holdout once all 30 matches "
                           "are used for fitting",
        "expected_performance": CV_NUMBERS,
    }
    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "track_gate_v1.pt")
    (out_dir / "gate_config.json").write_text(json.dumps(config, indent=1) + "\n")
    print(json.dumps(config, indent=1), flush=True)

    json.dump({"title": "soccernet track gate v1", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}],
               "description": "Shipping wide-vs-skip tracking gate: pretrained MobileNetV3-Small trained on "
                              "all 30 SoccerNet matches, per-shot decisions. See gate_config.json. Use with "
                              "gate/infer.py from the pitch-vision repo."},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "retrain on all 30 matches"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

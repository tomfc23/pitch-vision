#!/usr/bin/env python3
"""Calibrate the tracking gate on 30 matches it has never seen.

The published gate (`soccernet-track-gate-v1`) was fitted on 30 matches; this scores it per camera shot
on the `soccernet-extra-30-1fps` set, which is disjoint from those, and reports the threshold table you
need to pick an operating point instead of trusting the default 0.2.

Target, same as training: trackable = camera angle in {Main camera center, left, right} AND
replay == real-time.

    python calibrate_gate.py     # on Kaggle GPU: extra frames + gate v1 datasets attached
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
from PIL import Image
from torchvision.models import mobilenet_v3_small

SLUG = "user092394/soccernet-extra-30-gate-calibration"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
GRAPHICS_CROP = 0.12
SIZE = (224, 126)
FRAMES_PER_SHOT = 2
BATCH = 192
ROOT = Path("/tmp/calib")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def build(rows):
    """Shots = runs of consecutive frames sharing (angle, replay); trackable flag per shot."""
    by_half = defaultdict(list)
    for row in rows:
        if row["camera_angle"]:
            by_half[(row["match"], row["half"])].append(row)
    shots = []
    for key, group in sorted(by_half.items()):
        group.sort(key=lambda r: int(r["frame"]))
        current, previous = [], None
        for row in group:
            pair = (row["camera_angle"], row["replay"])
            if previous is not None and pair != previous:
                shots.append(current)
                current = []
            current.append(row)
            previous = pair
        if current:
            shots.append(current)
    return shots


def auc(scores, truth):
    scores, truth = np.asarray(scores, float), np.asarray(truth, bool)
    positive, negative = truth.sum(), (~truth).sum()
    if not positive or not negative:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[truth].sum() - positive * (positive + 1) / 2) / (positive * negative))


def table(scores, truth):
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.05):
        predicted = np.asarray(scores) >= threshold
        truth = np.asarray(truth, bool)
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        tn = int((~predicted & ~truth).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        rows.append({"threshold": round(float(threshold), 2),
                     "precision": round(precision, 3), "recall": round(recall, 3),
                     "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
                     "accuracy": round((tp + tn) / len(truth), 3)})
    return rows


def main():
    labels_dir = find("frames_labels.csv").parent
    weights_path = find("track_gate_v1.pt")
    config = json.loads(find("gate_config.json").read_text())
    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    print(f"{len(rows)} frame rows in the calibration set", flush=True)

    shots = build(rows)
    sampled, shot_meta = [], []
    for members in shots:
        take = members if len(members) <= FRAMES_PER_SHOT else \
            [members[i] for i in np.linspace(0, len(members) - 1, FRAMES_PER_SHOT).astype(int)]
        shot_id = len(shot_meta)
        shot_meta.append({"angle": members[0]["camera_angle"], "replay": members[0]["replay"],
                          "league": members[0]["league"],
                          "truth": members[0]["camera_angle"] in POSITIVE_ANGLES
                                   and members[0]["replay"] == "real-time"})
        sampled += [(shot_id, row) for row in take]
    print(f"{len(shot_meta)} shots, {len(sampled)} frames", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mobilenet_v3_small()
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval().to(device)
    crop = config["preprocess"]["graphics_crop"]
    paths = [labels_dir / row["dir"] / f"{int(row['frame']):06d}.jpg" for _, row in sampled]
    frames = np.zeros((len(paths), SIZE[1], SIZE[0], 3), dtype=np.uint8)

    def load(item):
        index, path = item
        image = Image.open(path).convert("RGB")
        width, height = image.size
        frames[index] = np.asarray(image.crop((0, int(height * crop), width, height)).resize(SIZE))
        return 1

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(load, enumerate(paths)))
    print("frames loaded", flush=True)

    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(tensor), BATCH):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(tensor[start:start + BATCH].to(device))
            scores.append(torch.sigmoid(logits.float()).cpu().squeeze(1))
    frame_scores = torch.cat(scores).numpy()

    per_shot = defaultdict(list)
    for score, (shot_id, _) in zip(frame_scores, sampled):
        per_shot[shot_id].append(float(score))
    shot_scores = [float(np.mean(per_shot[i])) for i in range(len(shot_meta))]
    shot_truth = [s["truth"] for s in shot_meta]

    sweep = table(shot_scores, shot_truth)
    best_f1 = max(sweep, key=lambda r: r["f1"])
    high_recall = next((r for r in sweep if r["recall"] >= 0.95), None)
    high_precision = next((r for r in sweep if r["precision"] >= 0.9), None)
    by_league = {}
    for s, score in zip(shot_meta, shot_scores):
        by_league.setdefault(s["league"], []).append((score >= best_f1["threshold"], s["truth"]))
    summary = {
        "shots": len(shot_meta), "frames": len(sampled),
        "trackable_share": round(float(np.mean(shot_truth)), 3),
        "shot_auc": round(auc(shot_scores, shot_truth), 3),
        "frame_auc": round(auc(frame_scores, [shot_meta[shot_id]["truth"] for shot_id, _ in sampled]), 3),
        "best_f1": best_f1,
        "high_recall_point": high_recall,
        "high_precision_point": high_precision,
        "default_threshold_0_2": next(r for r in sweep if r["threshold"] == 0.2),
        "accuracy_by_league_at_best_f1": {
            league: round(float(np.mean([pred == truth for pred, truth in pairs])), 3)
            for league, pairs in by_league.items()},
        "cv_expectation": config.get("expected_performance"),
    }
    print(json.dumps(summary, indent=1), flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / "calibration_sweep.json").write_text(json.dumps(sweep, indent=1) + "\n")
    with (out_dir / "calibration_shots.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["league", "angle", "replay", "truth", "score", "frames"])
        for index, s in enumerate(shot_meta):
            writer.writerow([s["league"], s["angle"], s["replay"], int(s["truth"]),
                             round(shot_scores[index], 4), len(per_shot[index])])

    json.dump({"title": "soccernet gate calibration", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}],
               "description": "Gate v1 scored on 30 unseen matches: threshold sweep and per-shot scores."},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "recalibration"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

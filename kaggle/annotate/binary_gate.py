#!/usr/bin/env python3
"""Decide the one question that matters for tracking: is this frame a live wide main-camera shot?

Positive  = camera_angle in {Main camera center, left, right} AND replay == real-time.
Negative  = close-ups, crowd/stadium, spider, inside-goal, and any replay (even a wide one).

Compares three ways of asking SubQ Snap, plus a pixel-statistics baseline that costs nothing, on 400
class-balanced frames from the corrected labels.

    python binary_gate.py     # on Kaggle, frames + labels + secrets datasets attached
"""

import base64
import csv
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SLUG = "user092394/soccernet-30-track-gate"
API = "https://api.subq.ai/v1/systemone"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
PER_FOLD = 200  # positives and negatives
ROOT = Path("/tmp/gate")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def features(path):
    image = Image.open(path).convert("RGB").resize((320, 180))
    pixels = np.asarray(image, dtype=np.float32)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    grass = ((green > red + 15) & (green > blue + 15)).mean()
    grey = pixels.mean(axis=2)
    edges = np.abs(np.diff(grey, axis=1)).mean() / 255
    return {"grass": round(float(grass), 4), "edges": round(float(edges), 4),
            "sat": round(float((pixels.max(2) - pixels.min(2)).mean() / 255), 4)}


QUESTIONS = {
    "wide_live": {"type": "noul",
                  "instructions": "Is this a live wide shot from the main broadcast camera showing the "
                                  "football pitch from a distance, suitable for player tracking? Answer no "
                                  "for close-ups of people, crowd or stadium shots, replays, or graphics."},
    "is_wide": {"type": "noul",
                "instructions": "Is a large part of the football pitch visible from a high wide angle, "
                                "rather than one or two people filling the frame?"},
    "is_replay": {"type": "noul",
                  "instructions": "Is this frame replay footage, a slow-motion repeat, or shown with a "
                                  "replay/graphic treatment rather than live play?"},
    "gate": {"type": "choice",
             "instructions": "Which best describes this frame for player tracking purposes?",
             "criteria": {"track": "Live wide main-camera shot of the pitch",
                          "skip": "Close-up, crowd, replay, graphic or anything else"}},
}


def snap(key, image_bytes):
    body = {"model": "subq-snap-1.3",
            "state": "One still frame from a football (soccer) TV broadcast.",
            "images": [{"mediaType": "image/jpeg", "base64": base64.b64encode(image_bytes).decode()}],
            "questions": QUESTIONS}
    for attempt in range(3):
        try:
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.loads(response.read())["answers"]
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                time.sleep(2 ** attempt)
                continue
            return {"error": exc.code}
        except Exception:
            time.sleep(2 ** attempt)
    return {"error": "timeout"}


def metrics(scores, truth, threshold):
    predicted = [s >= threshold for s in scores]
    tp = sum(1 for p, t in zip(predicted, truth) if p and t)
    fp = sum(1 for p, t in zip(predicted, truth) if p and not t)
    fn = sum(1 for p, t in zip(predicted, truth) if not p and t)
    tn = sum(1 for p, t in zip(predicted, truth) if not p and not t)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"threshold": threshold, "accuracy": round((tp + tn) / len(truth), 3),
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_threshold(scores, truth):
    tried = [metrics(scores, truth, round(0.05 * i, 2)) for i in range(1, 20)]
    return max(tried, key=lambda m: m["f1"])


def main():
    labels_dir = find("frames_labels.csv").parent
    frames_dir = find("frames.csv").parent
    key = json.loads(find("env.json").read_text())["SUBQ_API_KEY"]

    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    positives, negatives = [], []
    for row in rows:
        if not row["camera_angle"]:
            continue
        if row["camera_angle"] in POSITIVE_ANGLES and row["replay"] == "real-time":
            positives.append(row)
        elif row["camera_angle"] not in POSITIVE_ANGLES or row["replay"] == "replay":
            negatives.append(row)
    print(f"pool: {len(positives)} trackable, {len(negatives)} skippable", flush=True)

    rng = random.Random(0)
    def spread(pool, n):
        by_match = defaultdict(list)
        for row in pool:
            by_match[row["match"]].append(row)
        picked = []
        for group in by_match.values():
            group.sort(key=lambda r: int(r["frame"]))
            picked += group[:: max(1, len(group) // max(1, n // 30))][: max(1, n // 30)]
        rng.shuffle(picked)
        return picked[:n]

    chosen = spread(positives, PER_FOLD) + spread(negatives, PER_FOLD)
    rng.shuffle(chosen)
    print(f"{len(chosen)} frames ({len({r['match'] for r in chosen})} matches, "
          f"{len({(r['match'], r['half']) for r in chosen})} halves)", flush=True)

    def work(row):
        path = frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg"
        return row, snap(key, path.read_bytes()), features(path)

    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(work, chosen))
    errors = sum(1 for _, answers, _ in done if "error" in answers)
    print(f"{len(done) - errors} answered, {errors} errors", flush=True)

    results = []
    for row, answers, feats in done:
        if "error" in answers:
            continue
        truth = row["camera_angle"] in POSITIVE_ANGLES and row["replay"] == "real-time"
        results.append({
            "row": row, "truth": truth, "feats": feats,
            "wide_live": answers["wide_live"]["noul"],
            "combined": min(answers["is_wide"]["noul"], 1 - answers["is_replay"]["noul"]),
            "choice": answers["gate"]["choice"], "choice_conf": answers["gate"]["confidence"],
        })
    print(f"{len(results)} scored, trackable share {np.mean([r['truth'] for r in results]):.2f}", flush=True)

    truth = [r["truth"] for r in results]
    scores = {
        "frames": len(results),
        "positives": sum(truth),
        "negatives": len(truth) - sum(truth),
        "snap_single_noul": best_threshold([r["wide_live"] for r in results], truth),
        "snap_wide_and_not_replay": best_threshold([r["combined"] for r in results], truth),
        "snap_choice": best_threshold([1.0 if r["choice"] == "track" else 0.0 for r in results], truth),
        "grass_baseline": best_threshold([r["feats"]["grass"] for r in results], truth),
        "edges_baseline": best_threshold([-r["feats"]["edges"] for r in results], truth),
        "grass_plus_edges": None,
        "at_0_5": {
            "snap_single_noul": metrics([r["wide_live"] for r in results], truth, 0.5),
            "snap_choice": metrics([1.0 if r["choice"] == "track" else 0.0 for r in results], truth, 0.5),
            "grass": metrics([r["feats"]["grass"] for r in results], truth, 0.5),
        },
        "negative_mix": dict(Counter(r["row"]["camera_angle"] for r in results if not r["truth"]).most_common(6)),
    }
    # tiny 2-feature logistic on grass+edges, 5-fold, as the honest classical baseline
    X = np.array([[r["feats"]["grass"], -r["feats"]["edges"]] for r in results])
    y = np.array([1.0 if t else 0.0 for t in truth])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    folds = np.arange(len(y)) % 5
    preds = np.zeros(len(y))
    for fold in range(5):
        train, test = folds != fold, folds == fold
        weights = np.zeros(2)
        bias = 0.0
        for _ in range(400):
            margin = X[train] @ weights + bias
            prob = 1 / (1 + np.exp(-margin))
            grad = X[train].T @ (prob - y[train]) / train.sum()
            weights -= 2.0 * grad
            bias -= 2.0 * float((prob - y[train]).mean())
        preds[test] = 1 / (1 + np.exp(-(X[test] @ weights + bias)))
    scores["grass_plus_edges"] = best_threshold(preds.tolist(), truth)
    print(json.dumps(scores, indent=1), flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "gate_predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "split", "half", "frame", "second", "truth_trackable",
                         "angle", "replay", "snap_wide_live", "snap_wide_not_replay", "snap_choice",
                         "grass", "edges", "sat"])
        for r in results:
            row = r["row"]
            writer.writerow([row["match"], row["split"], row["half"], row["frame"], row["second"],
                             int(r["truth"]), row["camera_angle"], row["replay"],
                             round(r["wide_live"], 4), round(r["combined"], 4), r["choice"],
                             r["feats"]["grass"], r["feats"]["edges"], r["feats"]["sat"]])
    (out_dir / "gate_scores.json").write_text(json.dumps(scores, indent=1) + "\n")

    json.dump({"title": "soccernet track gate", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "binary track gate benchmark"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

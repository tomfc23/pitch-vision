#!/usr/bin/env python3
"""Does a three-band policy beat one threshold? Only if something separates inside the middle band.

Bands are chosen from the calibration scores: hard-skip below 0.02, hard-keep at or above 0.50, everything
between (2,940 of 8,260 shots, 38.9% good — barely above the 25.1% base rate) is the middle band.

For the middle band only, this measures whether any cheap extra signal separates good shots from bad:

  * more frames — mean of up to 6 frames instead of 2, and the spread (max - min) across them;
  * grass fraction and edge density, the no-learning features;
  * SubQ Snap asked one yes/no question per frame, on a 400-shot subsample.

Reports AUC within the middle band for each signal, and the end-to-end precision/recall/F1 of the
resulting policies against the single-threshold baseline (precision 0.593, recall 0.697, F1 0.641).

    python three_band.py     # on Kaggle: extra-30 frames, gate v1, secrets datasets attached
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
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_small

SLUG = "user092394/soccernet-extra-30-band-policy"
POSITIVE_ANGLES = {"Main camera center", "Main camera left", "Main camera right"}
LOW, HIGH = 0.02, 0.50
MAX_FRAMES = 6
FIRST_PASS_FRAMES = 2
SNAP_SHOTS = 400
BATCH = 128
ROOT = Path("/tmp/band")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def shots_of(rows):
    by_half = defaultdict(list)
    for row in rows:
        if row["camera_angle"]:
            by_half[(row["match"], row["half"])].append(row)
    shots = []
    for group in by_half.values():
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


def end_to_end(keep_flags, truth):
    keep_flags, truth = np.asarray(keep_flags, bool), np.asarray(truth, bool)
    tp = int((keep_flags & truth).sum())
    fp = int((keep_flags & ~truth).sum())
    fn = int((~keep_flags & truth).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "kept": int(keep_flags.sum())}


def main():
    labels_dir = find("frames_labels.csv").parent
    weights = find("track_gate_v1.pt")
    key = json.loads(find("env.json").read_text()).get("SUBQ_API_KEY")
    config = json.loads(find("gate_config.json").read_text())
    crop = config["preprocess"]["graphics_crop"]

    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    shots = shots_of(rows)
    truth = np.array([s[0]["camera_angle"] in POSITIVE_ANGLES and s[0]["replay"] == "real-time"
                      for s in shots])
    print(f"{len(shots)} shots, {truth.mean():.1%} trackable", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mobilenet_v3_small()
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval().to(device)

    def load(path):
        image = Image.open(path).convert("RGB")
        width, height = image.size
        return np.asarray(image.crop((0, int(height * crop), width, height)).resize((224, 126)))

    def score_paths(paths):
        if not paths:
            return np.zeros(0)
        frames = np.zeros((len(paths), 126, 224, 3), dtype=np.uint8)
        with ThreadPoolExecutor(12) as pool:
            for index, pixels in enumerate(pool.map(load, paths)):
                frames[index] = pixels
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
        out = []
        with torch.inference_mode():
            for start in range(0, len(tensor), BATCH):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    logits = model(tensor[start:start + BATCH].to(device))
                out.append(torch.sigmoid(logits.float()).cpu().squeeze(1))
        return torch.cat(out).numpy()

    def path_of(row):
        return labels_dir / row["dir"] / f"{int(row['frame']):06d}.jpg"

    # ---- pass 1: two frames per shot, the shipping configuration
    picks = []
    for i, members in enumerate(shots):
        take = members if len(members) <= FIRST_PASS_FRAMES else \
            [members[j] for j in np.linspace(0, len(members) - 1, FIRST_PASS_FRAMES).astype(int)]
        picks += [(i, path_of(r)) for r in take]
    scores_flat = score_paths([p for _, p in picks])
    per_shot = defaultdict(list)
    for score, (i, _) in zip(scores_flat, picks):
        per_shot[i].append(float(score))
    base = np.array([np.mean(per_shot[i]) for i in range(len(shots))])
    print(f"pass 1 done; base policy {end_to_end(base >= 0.15, truth)}", flush=True)

    middle = np.where((base >= LOW) & (base < HIGH))[0]
    skip_band = base < LOW
    keep_band = base >= HIGH
    print(f"bands: skip {skip_band.sum()}, keep {keep_band.sum()} "
          f"(precision {truth[keep_band].mean():.3f}), middle {len(middle)} "
          f"(good {truth[middle].mean():.3f})", flush=True)

    # ---- pass 2: every remaining frame of middle-band shots, up to MAX_FRAMES
    extra_picks = []
    for i in middle:
        members = shots[i]
        if len(members) <= FIRST_PASS_FRAMES:
            continue
        wanted = [members[j] for j in np.linspace(0, len(members) - 1,
                                                 min(MAX_FRAMES, len(members))).astype(int)]
        for row in wanted:
            extra_picks.append((i, path_of(row)))
    extra_scores = score_paths([p for _, p in extra_picks])
    all_scores = defaultdict(list)
    for score, (i, _) in zip(extra_scores, extra_picks):
        all_scores[i].append(float(score))
    for i, values in per_shot.items():
        all_scores[i] = all_scores.get(i, []) + values
    dense = np.array([np.mean(all_scores[i]) if i in all_scores else base[i]
                      for i in range(len(shots))])
    spread = np.array([(max(all_scores[i]) - min(all_scores[i])) if len(all_scores.get(i, [])) > 1
                       else 0.0 for i in range(len(shots))])
    print(f"pass 2 done; {len(extra_picks)} extra frames for {len(middle)} middle shots", flush=True)

    # ---- pixel features for the middle band
    grass = np.zeros(len(shots))
    edges = np.zeros(len(shots))
    for i in middle:
        pixels = load(path_of(shots[i][0])).astype(np.int16)
        red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
        grass[i] = ((green > red + 15) & (green > blue + 15)).mean()
        edges[i] = np.abs(np.diff(pixels.mean(axis=2), axis=1)).mean() / 255
    print("pixel features done", flush=True)

    # ---- Snap on a subsample of the middle band
    rng = random.Random(0)
    snap_ids = sorted(rng.sample(list(middle), min(SNAP_SHOTS, len(middle))))
    question = {"wide_live": {"type": "noul",
                              "instructions": "Is this a live wide shot from the main broadcast camera "
                                              "showing the football pitch from a distance, suitable for "
                                              "player tracking? Answer no for close-ups, crowd or stadium "
                                              "shots, replays, or graphics."}}

    def ask(shot_id):
        row = shots[shot_id][min(1, len(shots[shot_id]) - 1)]
        image = base64.b64encode(path_of(row).read_bytes()).decode()
        body = {"model": "subq-snap-1.3", "state": "One still frame from a football broadcast.",
                "images": [{"mediaType": "image/jpeg", "base64": image}], "questions": question}
        for attempt in range(3):
            try:
                req = urllib.request.Request("https://api.subq.ai/v1/systemone",
                                             data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {key}",
                                                      "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    return shot_id, json.loads(response.read())["answers"]["wide_live"]["noul"]
            except urllib.error.HTTPError as exc:
                if exc.code == 429 or exc.code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                return shot_id, -1.0
            except Exception:
                time.sleep(2 ** attempt)
        return shot_id, -1.0

    snap = {}
    if key and snap_ids:
        with ThreadPoolExecutor(8) as pool:
            for shot_id, value in pool.map(ask, snap_ids):
                snap[shot_id] = value
        failed = sum(1 for v in snap.values() if v < 0)
        print(f"snap scored {len(snap) - failed} middle-band shots, {failed} failures", flush=True)

    # ---- how well does each signal separate inside the middle band?
    mid_truth = truth[middle]
    mid_ids = [i for i in middle if snap.get(i, -1) >= 0]
    signals = {
        "base_score (2 frames)": base[middle],
        "dense_score (up to 6 frames)": dense[middle],
        "frame_spread": spread[middle],
        "grass": grass[middle],
        "grass_minus_edges": grass[middle] - 3 * edges[middle],
        "snap_wide_live": [snap[i] for i in mid_ids],
    }
    truth_for = {"snap_wide_live": truth[mid_ids]}
    aucs = {name: round(auc(values, truth_for.get(name, mid_truth)), 3)
            for name, values in signals.items()}
    print("AUC inside the middle band:", json.dumps(aucs, indent=1), flush=True)

    # ---- end-to-end policies; middle-band decisions are lifted back to full length
    def lift(middle_values):
        mask = np.zeros(len(shots), bool)
        mask[middle] = middle_values
        return mask

    policies = {
        "single threshold 0.15 (shipping)": base >= 0.15,
        "three band, middle kept": ~skip_band,
        "three band, middle skipped": keep_band,
        "three band, middle by dense score >= 0.5": keep_band | lift(dense[middle] >= 0.5),
        "three band, middle by dense score >= 0.35": keep_band | lift(dense[middle] >= 0.35),
        "three band, middle by grass >= 0.5": keep_band | lift(grass[middle] >= 0.5),
    }
    results = {name: end_to_end(flags, truth) for name, flags in policies.items()}
    if len(snap) > 20:
        # Snap only answered a subsample, so score its policies on the shots it actually saw
        seen = np.array([i for i in middle if snap.get(i, -1) >= 0])
        snap_keep = np.array([snap[i] >= 0.5 for i in seen])
        results["subsample baseline, single 0.15"] = end_to_end(base[seen] >= 0.15, truth[seen])
        results["subsample baseline, middle kept"] = end_to_end(np.ones(len(seen), bool), truth[seen])
        results["subsample, middle by snap >= 0.5"] = end_to_end(snap_keep, truth[seen])
        results["subsample, middle by snap >= 0.35"] = end_to_end(
            np.array([snap[i] >= 0.35 for i in seen]), truth[seen])
        results["subsample, middle by dense >= 0.5"] = end_to_end(dense[seen] >= 0.5, truth[seen])
        results["subsample, snap and dense agree"] = end_to_end(snap_keep & (dense[seen] >= 0.5), truth[seen])

    summary = {
        "shots": len(shots), "trackable_share": round(float(truth.mean()), 3),
        "bands": {"low": LOW, "high": HIGH, "skip": int(skip_band.sum()),
                  "keep": int(keep_band.sum()), "middle": len(middle),
                  "keep_band_precision": round(float(truth[keep_band].mean()), 3),
                  "middle_good_share": round(float(truth[middle].mean()), 3)},
        "middle_band_auc": aucs,
        "policies": results,
        "escalation_cost": {"middle_shot_share": round(len(middle) / len(shots), 3),
                            "snap_calls": len(snap)},
    }
    print(json.dumps(summary, indent=1), flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "band_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (out_dir / "middle_band.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "half", "angle", "replay", "truth", "base", "dense", "spread",
                         "grass", "edges", "snap"])
        for i in middle:
            writer.writerow([shots[i][0]["match"], shots[i][0]["half"], shots[i][0]["camera_angle"],
                             shots[i][0]["replay"], int(truth[i]), round(base[i], 4),
                             round(dense[i], 4), round(spread[i], 4), round(grass[i], 4),
                             round(edges[i], 4), round(snap.get(i, -1), 4)])

    json.dump({"title": "soccernet extra 30 band policy", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}],
               "description": "Three-band gate policy on 30 held-out matches: middle-band separation "
                              "for extra frames, pixel features and SubQ Snap."},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "band policy"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

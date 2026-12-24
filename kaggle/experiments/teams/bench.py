#!/usr/bin/env python3
"""Experiment: per-match team clustering on broadcast player crops, accuracy vs CPU cost.

Compares cheap jersey-colour features (grass-filtered mean RGB, HSV histogram) with the Roboflow-style
SigLIP embedding pipeline (KMeans with and without UMAP-3), fitted per match on unlabelled player crops
and scored on held-out frames of the same match. Also assigns goalkeepers to the team whose players are
nearest on the pitch (in-frame x centroid) and counts how often that is right.

    python bench.py     # on Kaggle CPU: soccernet-8class-frames attached
"""

import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

VAL_PREFIXES = [
    'england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal',
    'england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea',
    'europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool',
    'europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv',
    'europe_uefa-champions-league__2016-2017__2016-10-19_-_21-45_Paris_SG_3_-_0_Basel',
]
TEST_PREFIXES = [
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
]
PLAYER_LEFT, PLAYER_RIGHT = 0, 1
GK_CLASSES = {2: 0, 3: 1}
FIT_CAP = 400
EVAL_CAP = 400


def torso_rgb(crop):
    """Upper-body jersey box: central 60% horizontally, 5-55% vertically."""
    h, w = crop.shape[:2]
    x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
    y0, y1 = int(h * 0.05), max(int(h * 0.55), int(h * 0.05) + 1)
    return crop[y0:y1, x0:x1]


def non_grass(pixels):
    """Keep pixels not dominated by green (grass bleed at the box edges)."""
    r, g, b = pixels[..., 0].astype(int), pixels[..., 1].astype(int), pixels[..., 2].astype(int)
    keep = ~((g > r + 15) & (g > b + 15))
    if keep.sum() < 10:
        return pixels.reshape(-1, 3)
    return pixels[keep].reshape(-1, 3)


def rgb_feature(crop):
    pixels = non_grass(torso_rgb(crop))
    mean = pixels.mean(axis=0) / 255.0
    return mean.astype("float32")


def hsv_feature(crop, cv2):
    import numpy as np
    torso = torso_rgb(crop)
    hsv = cv2.cvtColor(torso, cv2.COLOR_RGB2HSV)
    r, g, b = torso[..., 0].astype(int), torso[..., 1].astype(int), torso[..., 2].astype(int)
    keep = ~((g > r + 15) & (g > b + 15))
    pixels = hsv[keep] if keep.sum() >= 10 else hsv.reshape(-1, 3)
    hist, _ = np.histogramdd(pixels, bins=(8, 8, 4), range=((0, 180), (0, 256), (0, 256)))
    hist = hist.ravel().astype("float32")
    return hist / max(1e-9, hist.sum())


def cluster_to_label(pred, labels):
    """Map each cluster to the majority fit label; a degenerate tie splits the clusters."""
    mapping = {}
    for c in (0, 1):
        mask = pred == c
        if not mask.any():
            mapping[c] = c
            continue
        mapping[c] = int(labels[mask].mean() >= 0.5)
    if mapping[0] == mapping[1]:
        mapping[0], mapping[1] = 0, 1
    return mapping


def accuracy(pred_labels, truth):
    return float((pred_labels == truth).mean()) if len(truth) else 0.0


def gk_correct(predictions_by_frame, gk_by_frame, mapping, clusters_by_frame):
    """GK joins the team whose in-frame player x-centroid is nearer (predicted labels)."""
    correct = total = 0
    for frame, gks in gk_by_frame.items():
        players = predictions_by_frame.get(frame, [])
        clusters = clusters_by_frame.get(frame, [])
        if not players:
            continue
        xs = {0: [], 1: []}
        for (pcx, cluster) in zip(players, clusters):
            xs[mapping[cluster]].append(pcx)
        if not xs[0] or not xs[1]:
            continue
        centres = {team: sum(v) / len(v) for team, v in xs.items()}
        for gcx, gteam in gks:
            predicted = min(centres, key=lambda t: abs(gcx - centres[t]))
            correct += int(predicted == gteam)
            total += 1
    return correct, total


def load_matches(root8, cv2, prefixes):
    """Per match: fit/eval player crops (RGB uint8) and eval GK/player geometry."""
    matches = []
    for prefix in prefixes:
        fit, evaluation, gk_by_frame = [], [], defaultdict(list)
        player_geom_by_frame = defaultdict(list)
        gk_crop_by_frame = defaultdict(list)
        images = sorted((root8 / "images").glob(prefix.replace("[", "[[]") + "__h*.jpg"))
        for index, path in enumerate(images):
            label = root8 / "labels" / (path.stem + ".txt")
            rows = []
            for line in label.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    rows.append((int(float(parts[0])), *(float(v) for v in parts[1:])))
            if not rows:
                continue
            image = cv2.imread(str(path))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            split = fit if index % 2 == 0 else evaluation
            for cls, cx, cy, w, h in rows:
                x1 = max(0, int((cx - w / 2) * width))
                y1 = max(0, int((cy - h / 2) * height))
                x2 = min(width, int((cx + w / 2) * width))
                y2 = min(height, int((cy + h / 2) * height))
                if x2 <= x1 + 2 or y2 <= y1 + 2:
                    continue
                if cls in (PLAYER_LEFT, PLAYER_RIGHT):
                    record = {"crop": image[y1:y2, x1:x2].copy(), "team": cls,
                              "frame": path.stem, "cx": cx * width}
                    split.append(record)
                    if split is evaluation:
                        player_geom_by_frame[path.stem].append(cx * width)
                elif cls in GK_CLASSES:
                    gk_by_frame[path.stem].append((cx * width, GK_CLASSES[cls]))
        if len(fit) > FIT_CAP:
            step = len(fit) / FIT_CAP
            fit = [fit[int(i * step)] for i in range(FIT_CAP)]
        if len(evaluation) > EVAL_CAP:
            step = len(evaluation) / EVAL_CAP
            evaluation = [evaluation[int(i * step)] for i in range(EVAL_CAP)]
            kept = {r["frame"] for r in evaluation}
            gk_by_frame = {k: v for k, v in gk_by_frame.items() if k in kept}
        matches.append({"prefix": prefix, "fit": fit, "eval": evaluation,
                        "gk": dict(gk_by_frame), "players": dict(player_geom_by_frame)})
    return matches


class Siglip:
    def __init__(self):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, SiglipVisionModel
        torch.set_num_threads(4)
        self.torch = torch
        self.Image = Image
        self.processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
        self.model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224").eval()

    def embed(self, crops, batch_size=32):
        import numpy as np
        out = []
        with self.torch.no_grad():
            for start in range(0, len(crops), batch_size):
                batch = [self.Image.fromarray(c) for c in crops[start:start + batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt")
                outputs = self.model(**inputs)
                out.append(outputs.last_hidden_state.mean(dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype="float32")


def run_method(name, matches, siglip=None, cv2=None, umap=None, KMeans=None, np=None):
    per_match = []
    total_correct = total = gk_ok = gk_total = 0
    fit_seconds = predict_seconds = 0.0
    predict_crops = 0
    for match in matches:
        fit_crops = [r["crop"] for r in match["fit"]]
        eval_crops = [r["crop"] for r in match["eval"]]
        fit_truth = np.array([r["team"] for r in match["fit"]])
        eval_truth = np.array([r["team"] for r in match["eval"]])
        if len(fit_crops) < 4 or len(eval_crops) < 2 or len(set(fit_truth)) < 2:
            continue
        t0 = time.perf_counter()
        if name == "rgb_mean":
            fit_x = np.stack([rgb_feature(c) for c in fit_crops])
        elif name == "hsv_hist":
            fit_x = np.stack([hsv_feature(c, cv2) for c in fit_crops])
        else:
            fit_x = siglip.embed(fit_crops)
        km = KMeans(n_clusters=2, n_init=10, random_state=0)
        if name == "siglip_umap":
            reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=min(15, len(fit_x) - 1))
            fit_proj = reducer.fit_transform(fit_x)
            km.fit(fit_proj)
        else:
            reducer = None
            km.fit(fit_x)
        fit_seconds += time.perf_counter() - t0

        t1 = time.perf_counter()
        if name == "rgb_mean":
            eval_x = np.stack([rgb_feature(c) for c in eval_crops])
        elif name == "hsv_hist":
            eval_x = np.stack([hsv_feature(c, cv2) for c in eval_crops])
        else:
            eval_x = siglip.embed(eval_crops)
        if reducer is not None:
            eval_pred = km.predict(reducer.transform(eval_x))
        else:
            eval_pred = km.predict(eval_x)
        predict_seconds += time.perf_counter() - t1
        predict_crops += len(eval_crops)

        # name the clusters from fit-set labels (labels only used for scoring, not fitting)
        fit_pred = km.predict(fit_proj) if reducer is not None else km.predict(fit_x)
        mapping = cluster_to_label(fit_pred, fit_truth)
        mapped = np.array([mapping[int(c)] for c in eval_pred])
        acc = accuracy(mapped, eval_truth)
        purity = max(accuracy(eval_pred, eval_truth), accuracy(1 - eval_pred, eval_truth))
        total_correct += int((mapped == eval_truth).sum())
        total += len(eval_truth)

        frames = defaultdict(list)
        clusters = defaultdict(list)
        for record, cluster in zip(match["eval"], eval_pred):
            frames[record["frame"]].append(record["cx"])
            clusters[record["frame"]].append(int(cluster))
        ok, count = gk_correct(frames, match["gk"], mapping, clusters)
        gk_ok += ok
        gk_total += count
        per_match.append({"match": match["prefix"], "fit_crops": len(fit_crops),
                          "eval_crops": len(eval_crops), "accuracy": round(acc, 4),
                          "purity": round(purity, 4)})
    return {
        "player_accuracy": round(total_correct / max(1, total), 4),
        "player_crops": total,
        "purity": round(sum(p["purity"] * p["eval_crops"] for p in per_match) / max(1, total), 4),
        "gk_accuracy": round(gk_ok / max(1, gk_total), 4),
        "gk_cases": gk_total,
        "fit_seconds_total": round(fit_seconds, 2),
        "predict_ms_per_crop": round(1000 * predict_seconds / max(1, predict_crops), 3),
        "per_match": per_match,
    }


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "umap-learn",
                    "scikit-learn", "opencv-python-headless", "--extra-index-url",
                    "https://download.pytorch.org/whl/cpu"], check=False)
    import cv2
    import numpy as np
    from sklearn.cluster import KMeans
    import umap

    root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
    matches = load_matches(root8, cv2, VAL_PREFIXES + TEST_PREFIXES)
    print("matches:", len(matches), "fit/eval crops:",
          sum(len(m["fit"]) for m in matches), sum(len(m["eval"]) for m in matches), flush=True)

    report = {"matches": len(matches),
              "crops": {"fit": sum(len(m["fit"]) for m in matches),
                        "eval": sum(len(m["eval"]) for m in matches)},
              "note": "k-means cluster->team mapping fitted on the same-match even frames; "
                      "purity is the best mapping on eval (upper bound)",
              "methods": {}}
    for name in ("rgb_mean", "hsv_hist"):
        result = run_method(name, matches, cv2=cv2, KMeans=KMeans, np=np)
        report["methods"][name] = result
        print(name, {k: v for k, v in result.items() if k != "per_match"}, flush=True)

    t0 = time.time()
    siglip = Siglip()
    report["siglip_load_seconds"] = round(time.time() - t0, 1)
    for name in ("siglip_kmeans", "siglip_umap"):
        result = run_method(name, matches, siglip=siglip, cv2=cv2, umap=umap, KMeans=KMeans, np=np)
        report["methods"][name] = result
        print(name, {k: v for k, v in result.items() if k != "per_match"}, flush=True)

    Path("/kaggle/working/team_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

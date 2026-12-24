#!/usr/bin/env python3
"""Experiment (CPU): test whether team-left/right labels flip between halves.

The team bench got ~50-57% for every feature, including SigLIP. Hypothesis: SoccerNet's
"team left/right" is the side a team defends, so the same kit gets the opposite label in the second
half. Fit KMeans(2) on simple torso RGB per match, then score even/odd eval frames separately for each
half and print the cluster->label mapping each half learned.

    python bench.py     # on Kaggle CPU: soccernet-8class-frames attached
"""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

VAL_PREFIXES = {
    'england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal',
    'england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea',
    'europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool',
    'europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv',
    'europe_uefa-champions-league__2016-2017__2016-10-19_-_21-45_Paris_SG_3_-_0_Basel',
}
TEST_PREFIXES = {
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
}


def torso_rgb(crop):
    h, w = crop.shape[:2]
    x0, x1 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
    y0, y1 = int(h * 0.05), max(int(h * 0.55), int(h * 0.05) + 1)
    return crop[y0:y1, x0:x1]


def rgb_feature(crop):
    torso = torso_rgb(crop)
    r, g, b = torso[..., 0].astype(int), torso[..., 1].astype(int), torso[..., 2].astype(int)
    keep = ~((g > r + 15) & (g > b + 15))
    pixels = torso[keep] if keep.sum() >= 10 else torso.reshape(-1, 3)
    return (pixels.mean(axis=0) / 255.0).astype("float32")


def best_mapping(pred, labels):
    acc = float((pred == labels).mean())
    return (1 - acc), acc  # inverted mapping, direct mapping


def main():
    root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
    prefixes = sorted(VAL_PREFIXES | TEST_PREFIXES)
    report = {"matches": []}
    for prefix in prefixes:
        images = sorted((root8 / "images").glob(prefix + "__h*.jpg"))
        records = []
        for index, path in enumerate(images):
            rows = []
            for line in (root8 / "labels" / (path.stem + ".txt")).read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and int(float(parts[0])) in (0, 1):
                    rows.append((int(float(parts[0])), *(float(v) for v in parts[1:])))
            if not rows:
                continue
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            half = path.stem.split("__h", 1)[1].split("__", 1)[0]
            for cls, cx, cy, w, h in rows:
                x1, x2 = max(0, int((cx - w / 2) * width)), min(width, int((cx + w / 2) * width))
                y1, y2 = max(0, int((cy - h / 2) * height)), min(height, int((cy + h / 2) * height))
                if x2 > x1 + 2 and y2 > y1 + 2:
                    records.append({"half": half, "frame": path.stem, "team": cls,
                                    "feature": rgb_feature(image[y1:y2, x1:x2])})
        if len(records) < 20:
            continue
        x = np.stack([r["feature"] for r in records])
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(x)
        clusters = km.labels_
        by_half = defaultdict(list)
        for i, r in enumerate(records):
            by_half[r["half"]].append((int(clusters[i]), r["team"]))
        half_report = {}
        for half, rows in sorted(by_half.items()):
            if len(rows) < 10:
                continue
            pred = np.array([c for c, _ in rows])
            labels = np.array([t for _, t in rows])
            acc0, acc1 = best_mapping(pred, labels)
            # also within-half fit: cluster only this half, measure purity
            half_report[half] = {"crops": len(rows),
                                 "best_acc_pooled_clusters": round(max(acc0, acc1), 3),
                                 "mapping": {0: 0, 1: 1} if acc1 >= acc0 else {0: 1, 1: 0}}
        report["matches"].append({"match": prefix, "crops": len(records), "halves": half_report})

    pooled = []
    for m in report["matches"]:
        vals = [h["best_acc_pooled_clusters"] for h in m["halves"].values()]
        if vals:
            pooled.append(sum(vals) / len(vals))
        maps = [h["mapping"] for h in m["halves"].values()]
        if len(maps) == 2:
            m["mapping_inverted_between_halves"] = maps[0] != maps[1]
    report["mean_within_half_accuracy"] = round(float(np.mean(pooled)), 4) if pooled else None
    report["matches_with_inverted_mapping"] = sum(
        1 for m in report["matches"] if m.get("mapping_inverted_between_halves"))
    report["matches_with_two_halves"] = sum(1 for m in report["matches"] if len(m["halves"]) == 2)
    print(json.dumps(report, indent=2))
    Path("/kaggle/working/team_half_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

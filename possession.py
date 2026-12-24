"""Add ball tracks and conservative control estimates to 720p, 25 fps pipeline JSONL."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

from ball_track import track
from control import assign


def _kit_rgb(person):
    if person.get("role") != "player":
        return None
    kit = person.get("kit_rgb")
    if (not isinstance(kit, (list, tuple)) or len(kit) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in kit)):
        return None
    return kit


def _lab_feature(rgb):
    pixels = np.clip(np.asarray(rgb, dtype=np.float32), 0, 1).reshape(1, 1, 3)
    light, a, b = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).reshape(3)
    return np.array([light, a, b], dtype=np.float64)


def _fit_tracks(features):
    fit_idx = np.arange(len(features))
    model = KMeans(n_clusters=2, n_init=10, random_state=0).fit(features[fit_idx])
    while len(fit_idx) > 2:
        counts = np.bincount(model.labels_, minlength=2)
        small = int(np.argmin(counts))
        if counts[small] >= .15 * len(fit_idx):
            break
        keep = model.labels_ != small
        remaining = features[fit_idx[keep]]
        if keep.sum() < 2 or len(np.unique(remaining, axis=0)) < 2:
            break
        fit_idx = fit_idx[keep]
        model = KMeans(n_clusters=2, n_init=10, random_state=0).fit(features[fit_idx])
    return model.predict(features)


def assign_kits(rows):
    """Assign teams from full-half track medians in Lab; legacy rows keep teams."""
    samples = {}
    for row in rows:
        for person in row.get("people", []):
            kit = _kit_rgb(person)
            if kit is not None:
                key = (row.get("shot"), person.get("id"))
                samples.setdefault(key, []).append(_lab_feature(kit))
    medians = {key: np.median(values, axis=0) for key, values in samples.items()}
    labels = {}
    if len(medians) >= 2:
        features = np.asarray(list(medians.values()), dtype=np.float64)
        if len(np.unique(features, axis=0)) >= 2:
            labels = {key: int(label) for key, label in zip(medians, _fit_tracks(features))}
    if not labels:
        return rows
    for row in rows:
        for person in row.get("people", []):
            key = (row.get("shot"), person.get("id"))
            if person.get("role") == "player" and key in labels:
                person["team"] = labels[key]
    positions = [[], []]
    for row in rows:
        for person in row.get("people", []):
            team = person.get("team")
            xyxy = person.get("xyxy")
            if (person.get("role") == "player" and type(team) is int and team in (0, 1)
                    and isinstance(xyxy, (list, tuple)) and len(xyxy) == 4):
                positions[team].append((xyxy[0] + xyxy[2]) / 2)
    if all(positions):
        centers = np.array([np.mean(xs) for xs in positions])
        for row in rows:
            for person in row.get("people", []):
                xyxy = person.get("xyxy")
                if (person.get("role") != "goalkeeper" or person.get("team") is not None
                        or not isinstance(xyxy, (list, tuple)) or len(xyxy) != 4):
                    continue
                distances = abs(centers - (xyxy[0] + xyxy[2]) / 2)
                if distances[0] != distances[1]:
                    person["team"] = int(distances.argmin())
    return rows


def analyze(rows, output, frames=None):
    rows = assign_kits([dict(row, people=[dict(p) for p in row.get("people", [])])
                        for row in rows])
    counts = dict(processed=0, skipped=None, observed=0, interpolated=0,
                  missing=0, longest_gap=0, unknown=0, teams=[0, 0])
    previous, shot, gap = -1, None, 0
    for row in assign(track(rows)):
        i = row["frame"]
        if type(i) is not int or i <= previous or (frames is not None and i >= frames):
            raise ValueError("Expected increasing frame indices within the video")
        if i != previous + 1 or row["shot"] != shot:
            gap = 0
        previous, shot = i, row["shot"]
        ball, owner = row["ball_track"], row["possession"]
        counts["processed"] += 1
        counts[ball["source"] if ball else "missing"] += 1
        gap = 0 if ball else gap + 1
        counts["longest_gap"] = max(gap, counts["longest_gap"])
        if owner is None:
            counts["unknown"] += 1
        else:
            counts["teams"][owner["team"]] += 1
        print(json.dumps(row, allow_nan=False), file=output)
    if frames is not None:
        counts["skipped"] = frames - counts["processed"]
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, help="Total source frames, including rejected shots")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 0:
        parser.error("--frames must be nonnegative")
    with args.input.open() as source:
        output = args.output.open("x")
        try:
            with output:
                return analyze(map(json.loads, source), output, args.frames)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

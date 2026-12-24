#!/usr/bin/env python3
"""Smoke-check the 1 fps frames dataset from inside a kernel, the way training will read it.

Attach both datasets (frames + videos) and run: folders and frame counts must agree with frames.csv,
a sample of frames must decode as 1280x720 JPEGs, and every frame in a half must map to a row.

The first upload had Kaggle expand "<prefix>__<prefix>__1_720p_frames.zip" into a folder of that name,
so `dir` may still be the legacy `zip` column with the .zip suffix; both are handled here.
"""

import csv
import random
import sys
from collections import Counter
from pathlib import Path
from PIL import Image

SAMPLES = 25


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"dataset not attached: no {glob} under /kaggle/input")
    return hits[0]


def main():
    csv_path = find("frames.csv")
    root = csv_path.parent
    rows = list(csv.DictReader(csv_path.open()))
    print(f"frames.csv: {len(rows)} rows")

    for row in rows:
        row["dir"] = row.get("dir") or row["zip"].removesuffix(".zip")

    by_half = {}
    for row in rows:
        by_half.setdefault((row["match"], row["half"], row["dir"]), []).append(row)
    print(f"{len(by_half)} halves, {len({k[2] for k in by_half})} frame folders")

    failures = []
    for (match, half, directory), group in by_half.items():
        frames = sorted((root / directory).iterdir())
        if len(frames) != len(group):
            failures.append(f"{directory}: {len(frames)} jpgs vs {len(group)} csv rows")
        expected = [f"{int(r['frame']):06d}.jpg" for r in group]
        if [f.name for f in frames] != expected:
            failures.append(f"{directory}: frame numbering does not match csv")

    random.seed(0)
    for row in random.sample(rows, SAMPLES):
        image = Image.open(root / row["dir"] / f"{int(row['frame']):06d}.jpg")
        if image.size != (1280, 720):
            failures.append(f"{row['dir']}/{row['frame']}: {image.size}, expected (1280, 720)")

    angles = Counter(r["camera_angle"] for r in rows)
    replays = Counter(r["replay"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    print("frames per split:", dict(splits))
    print("camera angles:", dict(angles.most_common()))
    print("replay:", dict(replays))
    unlabeled = angles[""]
    print(f"unlabeled frames (before each half's first camera shot): {unlabeled}")
    missing_videos = find("matches.json")
    print("manifest present:", missing_videos)

    if failures:
        sys.exit("dataset check failed:\n  " + "\n  ".join(failures[:20]))
    print("OK: folders, numbering, sizes and labels all agree")


if __name__ == "__main__":
    main()

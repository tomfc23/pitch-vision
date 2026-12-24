"""Build cleaned 1 fps gate training arrays from corrected labels and frame zip."""

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

USABLE_MATCHES = (
    "england_epl__2014-2015__2015-02-21_-_18-00_Chelsea_1_-_1_Burnley",
    "england_epl__2015-2016__2015-12-05_-_20-30_Chelsea_0_-_1_Bournemouth",
    "england_epl__2016-2017__2016-09-16_-_22-00_Chelsea_1_-_2_Liverpool",
    "europe_uefa-champions-league__2015-2016__2015-11-03_-_22-45_B._Monchengladbach_1_-_1_Juventus",
    "germany_bundesliga__2014-2015__2015-05-16_-_16-30_Wolfsburg_2_-_1_Dortmund",
    "italy_serie-a__2016-2017__2017-01-15_-_17-00_Napoli_3_-_1_Pescara",
    "italy_serie-a__2016-2017__2017-04-24_-_21-45_Pescara_1_-_4_AS_Roma",
    "spain_laliga__2015-2016__2015-09-12_-_17-00_Espanyol_0_-_6_Real_Madrid",
    "spain_laliga__2015-2016__2016-04-20_-_23-00_Real_Madrid_3_-_0_Villarreal",
    "england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal",
    "england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea",
    "europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv",
    "england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal",
    "spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad",
)
RM_MATCH = (
    "europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool"
)
MAIN_CAMERAS = ("Main camera center", "Main camera left", "Main camera right")
REPLAY_VALUES = ("real-time", "replay")
IMAGE_SIZE = (224, 126)
MAX_SAMPLES_PER_SHOT = 4
RM_SECONDS = (600, 899)


def sample_indices(count, limit=MAX_SAMPLES_PER_SHOT):
    """Evenly spaced unique row positions, capped at limit."""
    if count <= 0:
        return []
    picks = min(count, limit)
    return sorted(set(int(round(i)) for i in np.linspace(0, count - 1, picks)))


def prepare_image(data):
    """Decode JPEG, crop top 12%, resize to RGB uint8 HWC."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    width, height = image.size
    image = image.crop((0, int(height * 0.12), width, height))
    image = image.resize(IMAGE_SIZE)
    return np.asarray(image, dtype=np.uint8)


def _is_positive(camera, replay):
    return camera in MAIN_CAMERAS and replay == "real-time"


def _entry(row):
    return f"{row['dir']}/{int(row['frame']):06d}.jpg"


def _read_rows(labels):
    with open(labels, newline="") as handle:
        return list(csv.DictReader(handle))


def _plan(rows, splits):
    """Return sampled plan per split, shot ids, and Real Madrid diagnostic rows."""
    usable = set(USABLE_MATCHES)
    match_split = {}
    for split, entries in splits["splits"].items():
        for entry in entries:
            match_split[entry["prefix"]] = split

    grouped = defaultdict(list)
    rm_rows = []
    for row in rows:
        match = row["match"]
        if match == RM_MATCH and row["half"] == "1_720p.mkv":
            second = int(row["second"])
            if RM_SECONDS[0] <= second <= RM_SECONDS[1]:
                rm_rows.append(row)
        if match not in usable:
            continue
        camera = row["camera_angle"].strip()
        replay = row["replay"].strip()
        if not camera or replay not in REPLAY_VALUES:
            continue
        grouped[(match, row["half"])].append(row)

    plans = {split: [] for split in ("train", "val", "test")}
    shot_id = 0
    missed = []
    for match in sorted(usable):
        split = match_split.get(match)
        if split not in plans:
            missed.append(match)
            continue
        halves = sorted({half for m, half in grouped if m == match})
        for half in halves:
            run_rows = grouped[(match, half)]
            run_rows.sort(key=lambda r: int(r["frame"]))
            runs = []
            for row in run_rows:
                key = (row["camera_angle"].strip(), row["replay"].strip())
                if runs and runs[-1][0] == key:
                    runs[-1][1].append(row)
                else:
                    runs.append((key, [row]))
            for (camera, replay), members in runs:
                current_shot = shot_id
                shot_id += 1
                for index in sample_indices(len(members)):
                    plans[split].append({
                        "shot": current_shot,
                        "label": 1.0 if _is_positive(camera, replay) else 0.0,
                        "row": members[index],
                    })
    return plans, rm_rows, missed


def _apply_limit(plans, limit):
    if limit is None:
        return
    if limit < 1:
        raise ValueError("limit must be positive")
    for split in plans:
        plans[split] = plans[split][:limit]


def _load_images(archive, entries, with_meta):
    zf = zipfile.ZipFile(archive)
    images = np.empty((len(entries), IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
    labels = np.empty(len(entries), dtype=np.float32) if with_meta else None
    shots = np.empty(len(entries), dtype=np.int32) if with_meta else None
    for i, entry in enumerate(entries):
        row = entry["row"] if with_meta else entry
        images[i] = prepare_image(zf.read(_entry(row)))
        if with_meta:
            labels[i] = entry["label"]
            shots[i] = entry["shot"]
    return images, labels, shots


def build_dataset(labels, archive, output, limit=None):
    """Build train/val/test npz, real_madrid.npz and metadata.json."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output directory is not fresh: {output}")

    splits_path = Path(__file__).resolve().parent.parent / "splits" / "matches.json"
    splits = json.loads(splits_path.read_text())
    rows = _read_rows(labels)
    plans, rm_rows, missed = _plan(rows, splits)
    _apply_limit(plans, limit)

    rm_rows.sort(key=lambda r: int(r["frame"]))
    output.mkdir(parents=True, exist_ok=True)

    metadata_splits = {}
    for split in ("train", "val", "test"):
        entries = plans[split]
        images, labels_arr, shots_arr = _load_images(archive, entries, with_meta=True)
        np.savez(output / f"{split}.npz", images=images, labels=labels_arr, shots=shots_arr)
        metadata_splits[split] = {
            "count": int(len(entries)),
            "positives": int(labels_arr.sum()),
            "shots": int(len({entry["shot"] for entry in entries})),
            "matches": sorted({entry["row"]["match"] for entry in entries}),
        }

    rm_images, _, _ = _load_images(archive, rm_rows, with_meta=False)
    rm_seconds = np.asarray([int(row["second"]) for row in rm_rows], dtype=np.int32)
    np.savez(output / "real_madrid.npz", images=rm_images, seconds=rm_seconds)

    metadata = {
        "rule": {
            "usable_matches": list(USABLE_MATCHES),
            "row_filter": "nonblank camera_angle and replay in ['real-time','replay']",
            "grouping": "consecutive (match, half, camera_angle, replay) runs after sorting by frame",
            "samples_per_shot": MAX_SAMPLES_PER_SHOT,
            "label_positive": {"camera_angle": list(MAIN_CAMERAS), "replay": "real-time"},
            "image": {"crop_top_fraction": 0.12, "size": list(IMAGE_SIZE), "color": "RGB"},
            "real_madrid_liverpool": "diagnostic only, never train",
        },
        "splits": metadata_splits,
        "diagnostic": {
            "file": "real_madrid.npz",
            "match": RM_MATCH,
            "half": "1_720p.mkv",
            "second_range": list(RM_SECONDS),
            "count": int(len(rm_rows)),
            "matches_missing_from_splits": missed,
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    metadata = build_dataset(args.labels, args.archive, args.output, limit=args.limit)
    print(json.dumps(metadata["splits"], indent=2))


if __name__ == "__main__":
    main()

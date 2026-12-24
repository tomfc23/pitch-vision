import csv
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

import gate.retrain_data as rd

TRAIN = "england_epl__2014-2015__2015-02-21_-_18-00_Chelsea_1_-_1_Burnley"
VAL = "england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal"
TEST = "england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal"
SUSPICIOUS = "europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke"
RM = "europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool"

FIELDS = [
    "match", "split", "league", "season", "half", "dir", "frame", "second",
    "camera_angle", "replay", "old_camera_angle", "old_replay",
]


def make_row(match, split, half, frame, camera, replay, second=None):
    directory = f"{match}__{half.removesuffix('.mkv')}_frames"
    return {
        "match": match,
        "split": split,
        "league": "x",
        "season": "x",
        "half": half,
        "dir": directory,
        "frame": str(frame),
        "second": str(frame if second is None else second),
        "camera_angle": camera,
        "replay": replay,
        "old_camera_angle": "",
        "old_replay": "",
    }


def solid_jpeg(size, top_fraction=0.12, color=(20, 120, 40)):
    w, h = size
    image = Image.new("RGB", (w, h), (255, 0, 0))
    bottom = int(h * top_fraction)
    image.paste(Image.new("RGB", (w, h - bottom), color), (0, bottom))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def write_fixture(tmp_path, rows, image_size=(320, 180)):
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    archive = tmp_path / "frames.zip"
    seen = set()
    with zipfile.ZipFile(archive, "w") as zf:
        for row in rows:
            name = f"{row['dir']}/{int(row['frame']):06d}.jpg"
            if name in seen:
                continue
            seen.add(name)
            zf.writestr(name, solid_jpeg(image_size))
    return labels, archive


def build(tmp_path, rows, limit=None):
    labels, archive = write_fixture(tmp_path, rows)
    output = tmp_path / "out"
    rd.build_dataset(labels, archive, output, limit=limit)
    return output, labels, archive


def synthetic_rows():
    train_h1 = [
        "Main camera center", "Main camera center", "Main camera center",
        "Main camera center", "Main camera center", "Main camera center",
    ]
    rows = [
        make_row(TRAIN, "train", "1_720p.mkv", i, cam, "real-time")
        for i, cam in enumerate(train_h1)
    ]
    rows += [
        make_row(TRAIN, "train", "1_720p.mkv", 6 + i,
                 "Close-up player or field referee", "real-time")
        for i in range(3)
    ]
    # Blank and replay=other rows must be dropped before grouping/sampling.
    rows += [make_row(TRAIN, "train", "1_720p.mkv", 9, "", "")]
    rows += [make_row(TRAIN, "train", "1_720p.mkv", 10, "", "")]
    rows += [make_row(TRAIN, "train", "1_720p.mkv", 11 + i,
                      "Main camera left", "replay") for i in range(2)]
    rows += [make_row(TRAIN, "train", "1_720p.mkv", 13 + i,
                      "Main camera right", "other") for i in range(2)]
    rows += [make_row(TRAIN, "train", "2_720p.mkv", 0,
                      "Main camera right", "real-time")]

    rows += [make_row(VAL, "val", "1_720p.mkv", i,
                      "Main camera center", "real-time") for i in range(2)]
    rows += [make_row(VAL, "val", "1_720p.mkv", 2, "", "")]

    rows += [make_row(TEST, "test", "1_720p.mkv", i,
                      "Close-up player or field referee", "real-time")
             for i in range(5)]
    rows += [make_row(TEST, "test", "1_720p.mkv", 5 + i,
                      "Main camera center", "real-time") for i in range(2)]

    # Non-usable match rows must be excluded entirely.
    rows += [make_row(SUSPICIOUS, "test", "1_720p.mkv", i,
                      "Main camera center", "real-time") for i in range(3)]

    # Real Madrid-Liverpool is never in train/val/test; diagnostic window is all rows.
    rows += [
        make_row(RM, "val", "1_720p.mkv", 599, "Main camera center", "real-time"),
        make_row(RM, "val", "1_720p.mkv", 600, "Main camera center", "real-time"),
        make_row(RM, "val", "1_720p.mkv", 700, "", ""),
        make_row(RM, "val", "1_720p.mkv", 899, "Other", "other"),
        make_row(RM, "val", "1_720p.mkv", 900, "Main camera center", "real-time"),
        make_row(RM, "val", "2_720p.mkv", 600, "Main camera center", "real-time"),
    ]
    # Shuffle to check frame sorting.
    rows.reverse()
    return rows


def test_prepare_image_crops_top_12_percent_and_resizes_rgb():
    raw = solid_jpeg((200, 100), top_fraction=0.12, color=(0, 0, 255))
    image = rd.prepare_image(raw)
    assert image.shape == (126, 224, 3)
    assert image.dtype == np.uint8
    # Top 12 rows were red, remainder blue; cropped image is blue-ish.
    assert image[0, 0, 2] > 150
    assert image[0, 0, 0] < 60


def test_sample_indices_caps_at_four_and_unique():
    assert rd.sample_indices(1) == [0]
    assert rd.sample_indices(2) == [0, 1]
    assert rd.sample_indices(5) == [0, 1, 3, 4]
    assert rd.sample_indices(6) == [0, 2, 3, 5]
    for n in range(1, 20):
        indices = rd.sample_indices(n)
        assert len(indices) <= 4
        assert len(set(indices)) == len(indices)
        assert indices == sorted(indices)
        assert indices[0] == 0 and indices[-1] == n - 1


def test_build_cleans_groups_caps_and_splits(tmp_path):
    output, _, _ = build(tmp_path, synthetic_rows())

    train = np.load(output / "train.npz")
    val = np.load(output / "val.npz")
    test = np.load(output / "test.npz")
    rm = np.load(output / "real_madrid.npz")
    metadata = json.loads((output / "metadata.json").read_text())

    assert set(train.files) == {"images", "labels", "shots"}
    assert train["images"].shape == (10, 126, 224, 3)
    assert train["images"].dtype == np.uint8
    assert train["labels"].dtype == np.float32
    assert train["shots"].dtype == np.int32
    # First run length 6 samples 4 positives; 3-frame close-up samples 3;
    # 2-frame replay run samples 2; second-half single row samples 1.
    assert train["labels"].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    assert len(set(train["shots"].tolist())) == 4
    assert len(set(train["shots"].tolist()[:4])) == 1
    assert train["shots"].dtype == np.int32

    assert val["images"].shape == (2, 126, 224, 3)
    assert val["labels"].tolist() == [1, 1]
    assert test["images"].shape == (6, 126, 224, 3)
    assert test["labels"].tolist() == [0, 0, 0, 0, 1, 1]

    # Disjoint global shot ids and disjoint match lists.
    train_shots = set(train["shots"].tolist())
    val_shots = set(val["shots"].tolist())
    test_shots = set(test["shots"].tolist())
    assert len(train_shots | val_shots | test_shots) == (
        len(train_shots) + len(val_shots) + len(test_shots)
    )
    split_matches = {name: set(metadata["splits"][name]["matches"]) for name in ("train", "val", "test")}
    assert split_matches["train"] == {TRAIN}
    assert split_matches["val"] == {VAL}
    assert split_matches["test"] == {TEST}
    assert not (split_matches["train"] & split_matches["val"])
    assert not (split_matches["train"] & split_matches["test"])
    assert not (split_matches["val"] & split_matches["test"])

    # Real Madrid-Liverpool only in diagnostic npz, with only images and seconds.
    assert set(rm.files) == {"images", "seconds"}
    assert rm["images"].shape == (3, 126, 224, 3)
    assert rm["images"].dtype == np.uint8
    assert np.issubdtype(rm["seconds"].dtype, np.integer)
    assert rm["seconds"].tolist() == [600, 700, 899]
    for name in ("train", "val", "test"):
        assert RM not in metadata["splits"][name]["matches"]
        assert RM not in metadata["splits"][name]["matches"]
    assert metadata["diagnostic"]["count"] == 3
    assert metadata["diagnostic"]["match"] == RM
    assert metadata["splits"]["train"]["count"] == 10
    assert metadata["splits"]["val"]["count"] == 2
    assert metadata["splits"]["test"]["count"] == 6
    assert "rule" in metadata


def test_limit_caps_each_split_and_rejects_nonfresh_output(tmp_path):
    output, labels, archive = build(tmp_path, synthetic_rows(), limit=2)
    for name in ("train", "val", "test"):
        data = np.load(output / f"{name}.npz")
        assert len(data["images"]) == 2
        assert len(data["labels"]) == 2
        assert len(data["shots"]) == 2
    assert len(np.load(output / "real_madrid.npz")["images"]) == 3

    with pytest.raises(FileExistsError):
        rd.build_dataset(labels, archive, output, limit=2)

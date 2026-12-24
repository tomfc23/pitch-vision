import json
import sys
from pathlib import Path

import pytest


def make_root(tmp_path, splits, reports, images):
    root = tmp_path / "indexed-30"
    (root / "reports").mkdir(parents=True)
    (root / "images").mkdir()
    (root / "labels").mkdir()
    for split, indices in reports.items():
        for i in indices:
            (root / "reports" / f"{split}-{i}.json").write_text("{}")
    for name, lines in images.items():
        (root / "images" / f"{name}.jpg").write_bytes(b"jpg")
        (root / "labels" / f"{name}.txt").write_text("".join(f"{line}\n" for line in lines))
    manifest = tmp_path / "matches.json"
    manifest.write_text(json.dumps({"splits": splits}))
    return root, manifest


def matches(*prefixes):
    return [{"prefix": p} for p in prefixes]


def test_stage_partial_remaps_ball_only_and_excludes_test(tmp_path):
    from experiments.overnight_train import stage

    train, val, test = "tr_a", "va_b", "te_c"
    root, manifest = make_root(
        tmp_path,
        {"train": matches(train), "val": matches(val), "test": matches(test)},
        {"train": [0], "val": [0]},
        {
            f"{train}__h1__0001": ["3 0.5 0.5 0.1 0.1", "7 0.2 0.3 0.05 0.07"],
            f"{train}__h1__0002": ["2 0.4 0.4 0.1 0.1"],
            f"{val}__h2__0001": ["7 0.1 0.2 0.03 0.04"],
            f"{test}__h1__0001": ["7 0.9 0.9 0.1 0.1"],
        },
    )
    out = tmp_path / "out"
    counts = stage(root, manifest, out)

    assert counts == {"train": 2, "val": 1}
    assert (out / "labels" / "train" / f"{train}__h1__0001.txt").read_text() == "0 0.2 0.3 0.05 0.07\n"
    assert (out / "labels" / "train" / f"{train}__h1__0002.txt").read_text() == ""
    image = out / "images" / "train" / f"{train}__h1__0001.jpg"
    assert image.is_symlink() and image.resolve() == (root / "images" / image.name).resolve()
    # Ultralytics resolves labels by swapping the images directory for labels.
    label = Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt")
    assert label.is_file()
    assert not any("te_c" in p.name for p in out.rglob("*"))
    config = (out / "data.yaml").read_text()
    assert str(out) in config and "train: images/train" in config and "val: images/val" in config
    assert "\ntest:" not in config


def test_stage_requires_nonempty_separate_splits(tmp_path):
    from experiments.overnight_train import stage

    root, manifest = make_root(
        tmp_path,
        {"train": matches("tr_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0]},
        {"tr_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    with pytest.raises(ValueError, match="val"):
        stage(root, manifest, tmp_path / "out")


def test_stage_rejects_duplicate_match_and_missing_pair(tmp_path):
    from experiments.overnight_train import stage

    root, manifest = make_root(
        tmp_path,
        {"train": matches("dup_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0], "val": [0]},
        {"dup_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    manifest.write_text(json.dumps({"splits": {"train": matches("dup_a", "dup_a"), "val": matches("va_b"), "test": matches("te_c")}}))
    with pytest.raises(ValueError, match="duplicate"):
        stage(root, manifest, tmp_path / "out")

    manifest.write_text(json.dumps({"splits": {"train": matches("dup_a"), "val": matches("va_b"), "test": matches("te_c")}}))
    (root / "labels" / "dup_a__h1__0001.txt").unlink()
    with pytest.raises(ValueError, match="Missing"):
        stage(root, manifest, tmp_path / "out2")


def test_stage_refuses_nonempty_output(tmp_path):
    from experiments.overnight_train import stage

    root, manifest = make_root(
        tmp_path,
        {"train": matches("tr_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0], "val": [0]},
        {"tr_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale").write_text("x")
    with pytest.raises(FileExistsError):
        stage(root, manifest, out)


def test_cli_stage_only_and_validation(tmp_path):
    from experiments.overnight_train import main

    root, manifest = make_root(
        tmp_path,
        {"train": matches("tr_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0], "val": [0]},
        {"tr_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    out = tmp_path / "out"
    assert main(["--output", str(out), "--stage-only", "--root", str(root), "--matches", str(manifest)]) == 0
    assert not (out / "runs").exists()
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "bad"), "--stage-only", "--epochs", "0", "--root", str(root), "--matches", str(manifest)])


def test_train_uses_local_cpu_offline_conservative_options(tmp_path, monkeypatch):
    import experiments.overnight_train as overnight_train
    monkeypatch.setenv("YOLO_OFFLINE", "1")
    from ultralytics.cfg import get_cfg

    root, manifest = make_root(
        tmp_path,
        {"train": matches("tr_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0], "val": [0]},
        {"tr_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"w")
    calls = {}

    class FakeYOLO:
        def __init__(self, path):
            calls["weights"] = path

        def train(self, **kwargs):
            calls["kwargs"] = kwargs

    fake = type(sys)("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.setattr(overnight_train, "WEIGHTS", weights)
    out = tmp_path / "out"
    assert overnight_train.main([
        "--output", str(out), "--epochs", "3", "--imgsz", "640", "--batch", "2",
        "--freeze", "10", "--time-hours", "0.5",
        "--root", str(root), "--matches", str(manifest),
    ]) == 0

    k = calls["kwargs"]
    assert calls["weights"] == str(weights)
    assert k["data"] == str(out / "data.yaml")
    assert (k["epochs"], k["imgsz"], k["batch"], k["freeze"], k["time"]) == (3, 640, 2, 10, 0.5)
    get_cfg(overrides=k)
    assert k["device"] == "cpu" and k["workers"] == 0
    assert k["warmup_bias_lr"] <= k["lr0"]
    assert k["optimizer"] == "AdamW" and 0 < k["lr0"] <= 0.0005
    assert k["amp"] is False and k["plots"] is False
    assert str(out) in str(k["project"])
    assert overnight_train.os.environ["YOLO_OFFLINE"] == "1"


def test_stage_only_rejects_missing_local_weights_only_when_training(tmp_path, monkeypatch):
    import experiments.overnight_train as overnight_train

    monkeypatch.setattr(overnight_train, "WEIGHTS", tmp_path / "missing.pt")
    root, manifest = make_root(
        tmp_path,
        {"train": matches("tr_a"), "val": matches("va_b"), "test": matches("te_c")},
        {"train": [0], "val": [0]},
        {"tr_a__h1__0001": ["7 0.5 0.5 0.1 0.1"], "va_b__h1__0001": ["7 0.5 0.5 0.1 0.1"]},
    )
    with pytest.raises(FileNotFoundError):
        overnight_train.main(["--output", str(tmp_path / "out"), "--root", str(root), "--matches", str(manifest)])

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import experiments.overnight_eval as overnight_eval
import experiments.temporal_train as temporal_train


def _write_frame(root, stem, value=40, height=192, width=192):
    frames = np.full((3, height, width, 3), value, np.uint8)
    frames[1, :, :, 1] = 60
    frames[2, :, :, 2] = 90
    np.savez(root / f"{stem}.npz", frames=frames)
    return frames


def _splits(root):
    train_stem = "match_a__h1__00000100"
    val_stem = "match_b__h1__00000100"
    test_stem = "match_c__h1__00000100"
    return {
        "train": {"a": {"frames": {"match_a__h1__00000100": {"boxes": [[90, 90, 102, 102]]}}}},
        "val": {"b": {"frames": {"match_b__h1__00000100": {"boxes": [[80, 80, 92, 92]]}}}},
        "test": {"c": {"frames": {"match_c__h1__00000100": {"boxes": []}}}},
    }


def _patch_splits(monkeypatch, splits):
    def fake_load_split(split, *args, **kwargs):
        return splits[split]
    monkeypatch.setattr(overnight_eval, "load_split", fake_load_split)
    monkeypatch.setattr(temporal_train, "load_split", fake_load_split)


def test_cli_rejects_test_split_frames_and_existing_output(tmp_path, monkeypatch):
    root = tmp_path / "temporal"
    root.mkdir()
    splits = _splits(root)
    for stem in ("match_a__h1__00000100", "match_b__h1__00000100", "match_c__h1__00000100"):
        _write_frame(root, stem)
    _patch_splits(monkeypatch, splits)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="test"):
        temporal_train.main(["--root", str(root), "--output", str(out), "--epochs", "1"])
    assert not out.exists()

    root_test_removed = tmp_path / "temporal2"
    root_test_removed.mkdir()
    _write_frame(root_test_removed, "match_a__h1__00000100")
    _write_frame(root_test_removed, "match_b__h1__00000100")
    out.mkdir()
    with pytest.raises(FileExistsError):
        temporal_train.main(["--root", str(root_test_removed), "--output", str(out), "--epochs", "1"])


def test_training_run_saves_checkpoint_metadata_and_predictions(tmp_path, monkeypatch):
    root = tmp_path / "temporal"
    root.mkdir()
    splits = _splits(root)
    splits["train"]["a"]["frames"] = {
        "match_a__h1__00000100": {"boxes": [[90, 90, 102, 102]]},
        "match_a2__h1__00000100": {"boxes": []},
    }
    splits["val"]["b"]["frames"] = {
        "match_b__h1__00000100": {"boxes": [[80, 80, 92, 92]]},
        "match_b2__h1__00000100": {"boxes": []},
    }
    _write_frame(root, "match_a__h1__00000100")
    _write_frame(root, "match_a2__h1__00000100", value=70)
    _write_frame(root, "match_b__h1__00000100", value=70)
    _write_frame(root, "match_b2__h1__00000100", value=70)
    loads = []
    real_load = np.load
    monkeypatch.setattr(temporal_train.np, "load", lambda *a, **k: loads.append(a[0]) or real_load(*a, **k))
    _patch_splits(monkeypatch, splits)
    out = tmp_path / "out"
    assert temporal_train.main(["--root", str(root), "--output", str(out), "--epochs", "1",
                                "--channels", "3", "--batch", "3", "--seed", "17"]) == 0
    assert sum('match_a' in str(p) for p in loads) == 2  # one np.load per train frame per epoch
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["channels"] == 3 and meta["seed"] == 17 and meta["epochs"] == 1
    assert "threshold" in meta
    state = torch.load(out / "best.pt", map_location="cpu")
    assert isinstance(state, dict)
    assert any(k.endswith("head.weight") for k in state)
    preds = json.loads((out / "predictions.json").read_text())
    assert preds["split"] == "val"
    assert set(preds["predictions"]) == {"match_b__h1__00000100", "match_b2__h1__00000100"}
    assert "optimum" in preds["metrics"] and "fixed_017" in preds["metrics"]
    assert preds["threshold"] == preds["metrics"]["optimum"]["threshold"]
    for boxes in preds["predictions"].values():
        assert len(boxes) == 1 and len(boxes[0]) == 5
        assert 0 <= boxes[0][4] <= 1


def test_same_seed_gives_identical_checkpoint_and_different_channels(tmp_path, monkeypatch):
    root = tmp_path / "temporal"
    root.mkdir()
    splits = _splits(root)
    splits["train"]["a"]["frames"] = {"match_a__h1__00000100": {"boxes": [[90, 90, 102, 102]]}}
    splits["val"]["b"]["frames"] = {"match_b__h1__00000100": {"boxes": [[80, 80, 92, 92]]}}
    _write_frame(root, "match_a__h1__00000100")
    _write_frame(root, "match_b__h1__00000100")
    _patch_splits(monkeypatch, splits)
    for name, channels in (("one", "3"), ("two", "3"), ("nine", "9")):
        temporal_train.main(["--root", str(root), "--output", str(tmp_path / name),
                             "--epochs", "1", "--channels", channels, "--batch", "3",
                             "--seed", "17"])
    a = torch.load(tmp_path / "one" / "best.pt", map_location="cpu")
    b = torch.load(tmp_path / "two" / "best.pt", map_location="cpu")
    for key in a:
        assert torch.equal(a[key], b[key])
    c = torch.load(tmp_path / "nine" / "best.pt", map_location="cpu")
    assert c["stem.0.weight"].shape[1] == 9


def test_crop_training_sample_is_synchronized_and_normalized():
    frames = np.zeros((3, 192, 192, 3), np.uint8)
    frames[:, :, :20] = 255
    frames[2, 90:102, 90:102] = 200

    class Rng:
        def __init__(self, randoms):
            self.randoms = list(randoms)
            self.i = 0
        def random(self):
            value = self.randoms[self.i % len(self.randoms)]
            self.i += 1
            return value
        def choice(self, seq):
            return seq[0]
        def uniform(self, low, high):
            return 0.0
        def integers(self, low, high):
            return low

    # focus (0.0), no flip (>=0.5): ball peak lands near crop centre
    x, target = temporal_train.make_sample(frames, [[90, 90, 102, 102]], 3, Rng([0.0, 0.9]))
    assert x.shape == (3, 192, 192)
    assert torch.isfinite(x).all()
    assert target.shape == (1, 48, 48)
    peak = target.view(-1).argmax().item()
    assert abs((peak % 48) * 4 + 2 - 96) <= 8

    no_flip, _ = temporal_train.make_sample(frames, [[90, 90, 102, 102]], 3, Rng([0.5, 0.9]))
    flipped, _ = temporal_train.make_sample(frames, [[90, 90, 102, 102]], 3, Rng([0.5, 0.1]))
    assert not torch.equal(no_flip, flipped)
    # horizontal strip on the left moves to the right when flipped
    assert flipped[0, :, :20].mean() < no_flip[0, :, :20].mean()

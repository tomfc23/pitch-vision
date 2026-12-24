import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import gate.retrain as retrain


def _write_split(path, images, labels=None, shots=None):
    arrays = {"images": np.asarray(images)}
    if labels is not None:
        arrays["labels"] = labels if isinstance(labels, np.ndarray) else np.asarray(labels, np.float32)
    if shots is not None:
        arrays["shots"] = shots if isinstance(shots, np.ndarray) else np.asarray(shots, np.int32)
    np.savez(path, **arrays)


def _make_data(root, shots=True, n=8):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    for split in ("train", "val", "test"):
        images = rng.integers(0, 256, (n, 126, 224, 3), dtype=np.uint8)
        labels = np.array([(i // 2) % 2 for i in range(n)], np.float32)
        _write_split(root / f"{split}.npz", images, labels,
                     (np.arange(n) // 2).astype(np.int32) if shots else None)


def test_auc_handles_ties_and_single_class():
    assert retrain.auc([0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]) == pytest.approx(1.0)
    assert retrain.auc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    assert np.isnan(retrain.auc([0.1, 0.2], [1, 1]))


def test_metrics_use_shot_mean_probability_when_shots_present():
    scores = np.array([0.1, 0.9, 0.8, 0.2])
    labels = np.array([0, 1, 0, 1], np.float32)
    shots = np.array([0, 1, 0, 1], np.int32)
    frame = retrain.metrics(scores, labels)
    shot = retrain.metrics(scores, labels, shots)
    assert frame["auc"] == pytest.approx(0.75)
    assert "shot_count" not in frame
    assert shot["auc"] == pytest.approx(1.0)
    assert shot["shot_count"] == 2


def test_load_split_validates_images_labels_and_shots(tmp_path):
    images = np.zeros((2, 126, 224, 3), np.uint8)
    good = tmp_path / "good.npz"
    _write_split(good, images, [0, 1], [0, 1])
    got_images, got_labels, got_shots = retrain.load_split(good)
    assert got_images.dtype == np.uint8
    assert got_labels.dtype == np.float32
    assert got_shots.dtype == np.int32

    bad_image_dtype = tmp_path / "bad_image_dtype.npz"
    _write_split(bad_image_dtype, images.astype(np.float32), [0, 1])
    with pytest.raises(ValueError, match="uint8"):
        retrain.load_split(bad_image_dtype)

    bad_shape = tmp_path / "bad_shape.npz"
    _write_split(bad_shape, np.zeros((2, 64, 64, 3), np.uint8), [0, 1])
    with pytest.raises(ValueError, match="126,224,3"):
        retrain.load_split(bad_shape)

    bad_label_dtype = tmp_path / "bad_label_dtype.npz"
    _write_split(bad_label_dtype, images, [0, 1])
    with np.load(bad_label_dtype) as data:
        payload = dict(data)
    payload["labels"] = payload["labels"].astype(np.float64)
    np.savez(bad_label_dtype, **payload)
    with pytest.raises(ValueError, match="float32"):
        retrain.load_split(bad_label_dtype)

    bad_shots = tmp_path / "bad_shots.npz"
    _write_split(bad_shots, images, [0, 1], np.array([0, 1], np.int64))
    with pytest.raises(ValueError, match="int32"):
        retrain.load_split(bad_shots)


class _MeanModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append((tuple(x.shape), x.dtype, float(x.min()), float(x.max())))
        return x.mean(dim=(1, 2, 3), keepdim=True)


def test_score_images_batches_and_scales_uint8_to_unit_float():
    images = np.zeros((5, 126, 224, 3), np.uint8)
    images[3:] = 255
    model = _MeanModel()
    scores = retrain.score_images(model, images, batch=2)
    assert scores.shape == (5,)
    assert [entry[0] for entry in model.seen] == [(2, 3, 126, 224), (2, 3, 126, 224), (1, 3, 126, 224)]
    assert all(entry[1] == torch.float32 and 0.0 <= entry[2] <= entry[3] <= 1.0 for entry in model.seen)
    assert scores[0] == pytest.approx(0.5, abs=1e-5)
    assert scores[4] == pytest.approx(float(torch.sigmoid(torch.tensor(1.0))), abs=1e-5)


def test_build_model_keeps_pretrained_features_and_resets_head():
    old = torch.load(retrain.DEFAULT_WEIGHTS, map_location="cpu", weights_only=True)
    first = retrain.build_model(retrain.DEFAULT_WEIGHTS, seed=17)
    second = retrain.build_model(retrain.DEFAULT_WEIGHTS, seed=17)
    state = first.state_dict()
    assert torch.equal(state["features.0.0.weight"], old["features.0.0.weight"])
    assert not torch.allclose(state["classifier.3.weight"], old["classifier.3.weight"])
    assert torch.equal(state["classifier.3.weight"], second.state_dict()["classifier.3.weight"])


def test_build_model_reset_head_false_preserves_custom_head(tmp_path):
    model = retrain.build_model(retrain.DEFAULT_WEIGHTS, reset_head=False)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.fill_(10.0)
    checkpoint = tmp_path / "biased.pt"
    torch.save(model.state_dict(), checkpoint)

    preserved = retrain.build_model(checkpoint, reset_head=False)
    assert torch.equal(preserved.classifier[-1].weight, torch.zeros_like(preserved.classifier[-1].weight))
    assert torch.equal(preserved.classifier[-1].bias, torch.full_like(preserved.classifier[-1].bias, 10.0))
    reset = retrain.build_model(checkpoint)
    assert not torch.allclose(reset.classifier[-1].bias, torch.full_like(reset.classifier[-1].bias, 10.0))


def test_evaluate_preserves_checkpoint_head_and_baseline(tmp_path, capsys):
    images = np.random.default_rng(11).integers(0, 256, (2, 126, 224, 3), dtype=np.uint8)
    path = tmp_path / "frames.npz"
    _write_split(path, images)
    biased = retrain.build_model(retrain.DEFAULT_WEIGHTS, reset_head=False)
    with torch.no_grad():
        biased.classifier[-1].weight.zero_()
        biased.classifier[-1].bias.fill_(10.0)
    checkpoint = tmp_path / "biased.pt"
    torch.save(biased.state_dict(), checkpoint)

    assert retrain.main(["--evaluate-rm", str(path), "--weights", str(checkpoint), "--baseline"]) == 0
    payload = json.loads(capsys.readouterr().out)
    expected = float(torch.sigmoid(torch.tensor(10.0)))
    assert payload["scores"] == pytest.approx([expected, expected], abs=1e-5)

    baseline_model = retrain.build_model(retrain.DEFAULT_WEIGHTS, reset_head=False)
    expected_baseline = retrain.score_images(baseline_model, images)
    assert payload["baseline"]["scores"] == pytest.approx(expected_baseline.tolist(), abs=1e-5)


def test_cli_rejects_existing_output(tmp_path):
    root = tmp_path / "data"
    _make_data(root)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        retrain.main(["--data", str(root), "--output", str(out), "--epochs", "1", "--batch", "4"])


def test_cli_trains_saves_best_checkpoint_and_metadata(tmp_path, capsys):
    root = tmp_path / "data"
    _make_data(root)
    out = tmp_path / "run"
    code = retrain.main(["--data", str(root), "--output", str(out), "--seed", "17",
                         "--epochs", "1", "--batch", "4"])
    assert code == 0
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["epochs"] == 1
    assert metadata["seed"] == 17
    assert metadata["batch"] == 4
    assert metadata["lr"] == pytest.approx(0.0002)
    assert metadata["selection"] == "shot_auc"
    assert metadata["best_epoch"] == 1
    assert 0.0 <= metadata["val_auc"] <= 1.0
    assert metadata["val_metrics"]["shot_count"] == 4
    assert metadata["test_metrics"]["shot_count"] == 4
    assert metadata["test_auc"] == metadata["test_metrics"]["auc"]
    state = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert isinstance(state, dict)
    assert "classifier.3.weight" in state

    from gate.infer import TrackGate
    gate = TrackGate(out / "best.pt")
    assert gate.model.classifier[-1].out_features == 1
    assert '"best_epoch": 1' in capsys.readouterr().out


class _StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.conv(x)).flatten(1)


@pytest.mark.parametrize("shots_present", [True, False])
def test_epoch_selection_uses_shot_auc_or_falls_back_to_frame_auc(tmp_path, monkeypatch, shots_present):
    root = tmp_path / "data"
    root.mkdir()
    images = np.random.default_rng(5).integers(0, 256, (4, 126, 224, 3), dtype=np.uint8)
    labels = np.array([0, 0, 1, 1], np.float32)
    shots = np.array([0, 0, 1, 1], np.int32)
    for split in ("train", "val", "test"):
        _write_split(root / f"{split}.npz", images, labels, shots if shots_present else None)
    monkeypatch.setattr(retrain, "build_model", lambda *a, **k: _StubModel())

    # Both epochs have frame AUC 0.75; epoch 1 has shot AUC 0.5, epoch 2 has shot AUC 1.0.
    epoch1 = np.array([0.1, 0.9, 0.2, 0.8])
    epoch2 = np.array([0.1, 0.3, 0.4, 0.2])
    if not shots_present:
        epoch1 = epoch2  # frame AUC ties at 0.75, so keep epoch 1
    scores = iter([epoch1, epoch2, epoch2])
    monkeypatch.setattr(retrain, "score_images", lambda *a, **k: next(scores))

    out = tmp_path / "run"
    assert retrain.main(["--data", str(root), "--output", str(out),
                         "--epochs", "2", "--batch", "2"]) == 0
    metadata = json.loads((out / "metadata.json").read_text())
    if shots_present:
        assert metadata["selection"] == "shot_auc"
        assert metadata["best_epoch"] == 2
        assert metadata["val_auc"] == pytest.approx(1.0)
        assert metadata["val_metrics"]["shot_count"] == 2
    else:
        assert metadata["selection"] == "frame_auc"
        assert metadata["best_epoch"] == 1
        assert "shot_count" not in metadata["val_metrics"]
        assert metadata["test_metrics"].get("shot_count") is None


def test_evaluate_cli_outputs_scores_metrics_and_baseline(tmp_path, capsys):
    path = tmp_path / "real_madrid.npz"
    images = np.random.default_rng(7).integers(0, 256, (4, 126, 224, 3), dtype=np.uint8)
    _write_split(path, images, [0, 0, 1, 1], [0, 0, 1, 1])
    code = retrain.main(["--evaluate-rm", str(path), "--weights", str(retrain.DEFAULT_WEIGHTS),
                         "--baseline", "--batch", "2"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 4
    assert len(payload["scores"]) == 4
    assert all(0.0 <= score <= 1.0 for score in payload["scores"])
    assert len(payload["baseline"]["scores"]) == 4
    assert payload["metrics"]["shot_count"] == 2
    assert payload["baseline"]["metrics"]["shot_count"] == 2

    images_only = tmp_path / "images_only.npz"
    _write_split(images_only, images)
    assert retrain.main(["--evaluate-rm", str(images_only), "--weights", str(retrain.DEFAULT_WEIGHTS)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["scores"]) == 4
    assert "metrics" not in payload
    assert "baseline" not in payload

import json
import math
import os
import sys
import types

import numpy as np
import pytest

import experiments.temporal_clips as temporal_clips
import experiments.temporal_train as temporal_train


def _write_clip(root, clip_id, clip_marker=0, count=5):
    root.mkdir(parents=True, exist_ok=True)
    frames = np.zeros((count, 720, 1280, 3), np.uint8)
    for index in range(count):
        frames[index, 0, 0, 0] = index
        frames[index, 0, 0, 1] = clip_marker
    np.save(root / f"{clip_id}.npy", frames)


def test_evaluate_scores_triplets_preserves_indices_and_reports_per_file(tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    docs = tmp_path / "docs"
    docs.mkdir()
    burnley = docs / "validation-burnley.json"
    burnley.write_text(json.dumps({
        "100": [None, None, [105, 205], [], None],
        "200": [None, None, [400, 400], None, None],
    }))
    throw_in = docs / "burnley-57000.json"
    throw_in.write_text(json.dumps({"57000": [None, None, [], [], None]}))
    _write_clip(clips, "validation-burnley__100", clip_marker=1)
    _write_clip(clips, "validation-burnley__200", clip_marker=2)
    _write_clip(clips, "burnley-57000__57000", clip_marker=3, count=5)

    monkeypatch.setattr(temporal_clips, "load_yolo", lambda weights: "model")
    seen = []

    def fake_predict(model, frames):
        assert model == "model"
        seen.append(len(frames))
        output = []
        for frame in frames:
            marker = int(frame[0, 0, 1])
            index = int(frame[0, 0, 0])
            if marker == 1 and index == 2:
                output.append([95, 195, 115, 215, .9])
            elif marker == 1 and index == 3:
                output.append([0, 0, 1, 1, .5])
            elif marker == 1 and index == 4:
                output.append([0, 0, 1, 1, .1])
            elif marker == 2 and index == 2:
                output.append([400, 400, 401, 401, .2])
            elif marker == 2 and index in (3, 4):
                output.append([0, 0, 1, 1, .9])
            else:
                output.append(None)
        return output

    monkeypatch.setattr(temporal_clips, "predict_yolo", fake_predict)
    result = temporal_clips.evaluate(
        clips, weights=tmp_path / "w.pt", threshold=.17,
        label_files=[burnley, throw_in])

    assert seen == [3, 3, 3]
    assert result["kind"] == "yolo"
    assert result["threshold"] == .17
    assert "channels" not in result
    assert result["metrics"]["validation-burnley"] == {
        "visible": 2, "absent": 1, "unknown": 7,
        "hits": 2, "false_positives": 1, "longest_miss": 0,
    }
    assert result["metrics"]["burnley-57000"] == {
        "visible": 0, "absent": 2, "unknown": 3,
        "hits": 0, "false_positives": 0, "longest_miss": 0,
    }
    predictions = result["predictions"]["validation-burnley__100"]
    assert len(predictions) == 5
    assert predictions[:2] == [[], []]
    assert predictions[2] == [[95, 195, 115, 215, .9]]
    assert predictions[3] == [[0.0, 0.0, 1.0, 1.0, .5]]
    assert predictions[4] == []
    assert result["clips"]["validation-burnley__100"]["hits"] == 1


def test_evaluate_heatmap_uses_metadata_threshold_and_override(tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    labels = tmp_path / "validation-burnley.json"
    labels.write_text(json.dumps({"1": [None, None, [10, 10]]}))
    _write_clip(clips, "validation-burnley__1", count=3)

    monkeypatch.setattr(temporal_clips, "load_heatmap", lambda path: ("model", 9, .4))
    calls = []

    def fake_predict(model, channels, triplets):
        assert model == "model" and channels == 9
        calls.append(len(triplets))
        return [[10, 10, 10, 10, .5] for _ in triplets]

    monkeypatch.setattr(temporal_clips, "predict_heatmap", fake_predict)
    checkpoint = tmp_path / "best.pt"
    result = temporal_clips.evaluate(clips, heatmap=checkpoint, label_files=[labels])
    assert result["kind"] == "heatmap"
    assert result["channels"] == 9
    assert result["threshold"] == .4
    assert calls == [1]
    assert result["metrics"]["validation-burnley"]["hits"] == 1
    assert result["predictions"]["validation-burnley__1"] == [
        [], [], [[10, 10, 10, 10, .5]]]

    overridden = temporal_clips.evaluate(
        clips, heatmap=checkpoint, threshold=.6, label_files=[labels])
    assert overridden["threshold"] == .6
    assert overridden["metrics"]["validation-burnley"]["hits"] == 0
    assert overridden["predictions"]["validation-burnley__1"] == [[], [], []]


def test_predict_heatmap_peak_scaling_and_training_normalization_parity():
    import torch

    frames = np.zeros((3, 8, 12, 3), np.uint8)
    frames[0, :, :, 0] = 10
    frames[0, :, :, 1] = 20
    frames[0, :, :, 2] = 30
    frames[1, :, :, 0] = 40
    frames[1, :, :, 1] = 50
    frames[1, :, :, 2] = 60
    frames[2, :, :, 0] = 70
    frames[2, :, :, 1] = 80
    frames[2, :, :, 2] = 90

    seen = []

    class FakeModel:
        def __call__(self, batch):
            seen.append(batch.clone())
            logits = torch.full((batch.shape[0], 1, 2, 3), -10.0)
            logits[:, 0, 1, 2] = 2.0
            return logits

    boxes = temporal_clips.predict_heatmap(FakeModel(), 3, [frames, frames], batch_size=2)
    assert boxes == [
        [8.0, 4.0, 8.0, 4.0, pytest.approx(torch.sigmoid(torch.tensor(2.0)).item())],
        [8.0, 4.0, 8.0, 4.0, pytest.approx(torch.sigmoid(torch.tensor(2.0)).item())],
    ]
    expected3 = temporal_train._full_input(frames, 3)
    assert torch.equal(seen[0], expected3[None].expand(2, -1, -1, -1))
    mean = torch.as_tensor(temporal_train.BGR_MEAN)
    std = torch.as_tensor(temporal_train.BGR_STD)
    manual3 = ((torch.from_numpy(frames[2]).float() / 255.0 - mean) / std).permute(2, 0, 1)
    assert torch.allclose(seen[0][0], manual3)

    seen.clear()
    temporal_clips.predict_heatmap(FakeModel(), 9, [frames])
    expected9 = temporal_train._full_input(frames, 9)
    assert expected9.shape == (9, 8, 12)
    assert torch.equal(seen[0], expected9[None])
    manual9 = torch.cat([
        ((torch.from_numpy(frame).float() / 255.0 - mean) / std).permute(2, 0, 1)
        for frame in frames
    ], dim=0)
    assert torch.allclose(seen[0][0], manual9)


def test_load_heatmap_reads_raw_state_dict_and_sibling_metadata(tmp_path, monkeypatch):
    import torch
    from experiments.temporal_net import BallHeatmap

    folder = tmp_path / "run"
    folder.mkdir()
    weights = folder / "best.pt"
    torch.save(BallHeatmap(in_channels=3).state_dict(), weights)
    (folder / "metadata.json").write_text(json.dumps({"channels": 3, "threshold": .42}))
    seen = {}
    real_load = torch.load

    def fake_load(*args, **kwargs):
        seen.update(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", fake_load)
    model, channels, threshold = temporal_clips.load_heatmap(weights)
    assert isinstance(model, BallHeatmap)
    assert channels == 3 and threshold == .42
    assert seen["weights_only"] is True
    assert seen["map_location"] == "cpu"

    with pytest.raises(FileNotFoundError):
        temporal_clips.load_heatmap(tmp_path / "missing.pt")

    (folder / "metadata.json").unlink()
    with pytest.raises(FileNotFoundError, match="metadata"):
        temporal_clips.load_heatmap(weights)

    (folder / "metadata.json").write_text(json.dumps({"channels": 5, "threshold": .4}))
    with pytest.raises(ValueError, match="channels"):
        temporal_clips.load_heatmap(weights)

    (folder / "metadata.json").write_text(json.dumps({"channels": 3}))
    with pytest.raises(ValueError, match="metadata"):
        temporal_clips.load_heatmap(weights)

    (folder / "metadata.json").write_text(json.dumps({"channels": 3, "threshold": .4}))
    bad = folder / "bad.pt"
    torch.save(torch.zeros(2), bad)
    with pytest.raises(ValueError, match="state_dict"):
        temporal_clips.load_heatmap(bad)


def test_predict_yolo_batches_top1_and_forces_offline(tmp_path, monkeypatch):
    weights = tmp_path / "ball.pt"
    weights.write_bytes(b"local")
    calls = []

    class Boxes:
        def __init__(self, rows):
            self.data = types.SimpleNamespace(tolist=lambda: rows)

    class Result:
        def __init__(self, rows):
            self.boxes = Boxes(rows)

    class FakeYOLO:
        names = {0: "ball"}

        def __init__(self, path):
            assert path == str(weights)
            assert os.environ.get("YOLO_OFFLINE") == "1"

        def predict(self, source, **kwargs):
            assert len(source) <= 2
            assert kwargs == {
                "imgsz": 1280, "conf": .001, "iou": .7,
                "device": "cpu", "verbose": False,
            }
            calls.append(len(source))
            results = []
            for frame in source:
                marker = int(frame[0, 0, 0])
                if marker == 0:
                    rows = [[1, 2, 3, 4, .2, 0], [10, 20, 30, 40, .8, 0],
                            [0, 0, 1, 1, .99, 1]]
                elif marker == 1:
                    rows = [[0, 0, 1, 1, .99, 1]]
                elif marker == 2:
                    rows = []
                elif marker == 3:
                    rows = [[5, 6, 7, 8, .01, 0]]
                else:
                    rows = [[9, 9, 10, 10, .001, 0]]
                results.append(Result(rows))
            return results

    frames = []
    for marker in range(5):
        frame = np.zeros((2, 2, 3), np.uint8)
        frame[0, 0, 0] = marker
        frames.append(frame)
    monkeypatch.delenv("YOLO_OFFLINE", raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics",
                        types.SimpleNamespace(YOLO=FakeYOLO))
    model = temporal_clips.load_yolo(weights)
    result = temporal_clips.predict_yolo(model, frames)
    assert calls == [2, 2, 1]
    assert result == [
        [10.0, 20.0, 30.0, 40.0, .8], None, None,
        [5.0, 6.0, 7.0, 8.0, .01], [9.0, 9.0, 10.0, 10.0, .001],
    ]

    class WrongYOLO(FakeYOLO):
        names = {0: "ball", 1: "person"}

    monkeypatch.setitem(sys.modules, "ultralytics",
                        types.SimpleNamespace(YOLO=WrongYOLO))
    with pytest.raises(ValueError, match="ball-only"):
        temporal_clips.load_yolo(weights)
    with pytest.raises(FileNotFoundError):
        temporal_clips.load_yolo(tmp_path / "missing.pt")


def test_verify_only_checks_borderline_strongest_and_uses_agreement():
    primary = [
        [0, 0, 10, 10, .2],
        [0, 0, 10, 10, .4],
        [0, 0, 10, 10, .005],
        [100, 100, 110, 110, .05],
        None,
    ]
    frames = [f"frame_{i}" for i in range(5)]
    seen = []

    def fake_predict(model, inputs):
        seen.append(list(inputs))
        return [
            [[100, 100, 110, 110, .99], [2, 2, 12, 12, .8]],
            [],
        ]

    result = temporal_clips.verify_predictions(
        primary, frames, object(), predict=fake_predict)
    assert seen == [["frame_0", "frame_3"]]
    assert len(result) == 5
    assert result[0][4] == pytest.approx(math.sqrt(.2 * .8))
    assert result[0][:4] == primary[0][:4]
    assert result[1] == primary[1]
    assert result[2] == primary[2]
    assert result[3][4] == pytest.approx(math.sqrt(.05 * .001))
    assert result[4] is None


def test_evaluate_wires_verify_with_second_yolo_for_borderline_only(tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    labels = tmp_path / "validation-burnley.json"
    labels.write_text(json.dumps({"1": [None, None, [10, 10]]}))
    _write_clip(clips, "validation-burnley__1", count=3)
    loaded = []
    primary_calls = []
    second_calls = []

    def fake_load_yolo(weights):
        loaded.append(str(weights))
        return str(weights)

    def fake_predict_yolo(model, frames):
        assert model == "main.pt"
        primary_calls.append(len(frames))
        return [[10, 10, 20, 20, .2] for _ in frames]

    def fake_predict_yolo_boxes(model, frames):
        assert model == "second.pt"
        second_calls.append(len(frames))
        return [[[100, 100, 110, 110, .99], [12, 12, 22, 22, .8]]
                for _ in frames]

    monkeypatch.setattr(temporal_clips, "load_yolo", fake_load_yolo)
    monkeypatch.setattr(temporal_clips, "predict_yolo", fake_predict_yolo)
    monkeypatch.setattr(temporal_clips, "predict_yolo_boxes", fake_predict_yolo_boxes)
    result = temporal_clips.evaluate(
        clips, weights="main.pt", threshold=.3, verify_with="second.pt",
        label_files=[labels])
    assert loaded == ["main.pt", "second.pt"]
    assert primary_calls == [1] and second_calls == [1]
    assert result["verify_with"] == "second.pt"
    assert result["predictions"]["validation-burnley__1"][2][0][4] == pytest.approx(
        math.sqrt(.2 * .8))
    assert result["metrics"]["validation-burnley"]["hits"] == 1


def test_cli_writes_new_output_returns_zero_and_validates_arguments(tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    labels = tmp_path / "validation-burnley.json"
    labels.write_text(json.dumps({"1": [None, None, [10, 10]]}))
    _write_clip(clips, "validation-burnley__1", count=3)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"local")
    out = tmp_path / "out.json"

    monkeypatch.setattr(temporal_clips, "LABEL_FILES", (labels,))
    monkeypatch.setattr(temporal_clips, "load_yolo", lambda path: "model")
    monkeypatch.setattr(
        temporal_clips, "predict_yolo",
        lambda model, frames: [[10, 10, 20, 20, .9] for _ in frames])

    assert temporal_clips.main([
        "--weights", str(weights), "--output", str(out),
        "--root", str(clips), "--threshold", ".2",
    ]) == 0
    data = json.loads(out.read_text())
    assert data["kind"] == "yolo" and data["threshold"] == .2
    assert data["metrics"]["validation-burnley"]["hits"] == 1
    assert data["predictions"]["validation-burnley__1"] == [
        [], [], [[10.0, 10.0, 20.0, 20.0, .9]]]

    with pytest.raises(SystemExit):
        temporal_clips.main([
            "--weights", str(weights), "--output", str(out), "--root", str(clips)])
    with pytest.raises(SystemExit):
        temporal_clips.main([
            "--weights", str(weights), "--heatmap", str(tmp_path / "best.pt"),
            "--output", str(tmp_path / "both.json"), "--root", str(clips)])
    with pytest.raises(SystemExit):
        temporal_clips.main(["--output", str(tmp_path / "none.json")])


def test_evaluate_rejects_missing_bad_and_mismatched_clips(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    labels = tmp_path / "validation-burnley.json"
    labels.write_text(json.dumps({"1": [None, None, []]}))

    with pytest.raises(FileNotFoundError, match="Missing clip"):
        temporal_clips.evaluate(clips, weights="w.pt", label_files=[labels])

    wrong = clips / "validation-burnley__1.npy"
    np.save(wrong, np.zeros((3, 10, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="720,1280"):
        temporal_clips.evaluate(clips, weights="w.pt", label_files=[labels])

    np.save(wrong, np.zeros((4, 720, 1280, 3), np.uint8))
    with pytest.raises(ValueError, match="frame count"):
        temporal_clips.evaluate(clips, weights="w.pt", label_files=[labels])

    bad_labels = tmp_path / "bad.json"
    bad_labels.write_text(json.dumps({"1": [[], None, []]}))
    with pytest.raises(ValueError, match="two null"):
        temporal_clips.load_labels(bad_labels)

    with pytest.raises(ValueError, match="exactly one"):
        temporal_clips.evaluate(clips, label_files=[labels])

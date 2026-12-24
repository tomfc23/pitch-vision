import json
from pathlib import Path

import pytest
from PIL import Image


def _make_split(tmp_path):
    root = tmp_path / "indexed"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "reports").mkdir()
    matches = tmp_path / "matches.json"
    entries = [
        {"prefix": "game_a"},
        {"prefix": "game_b"},
    ]
    matches.write_text(json.dumps({"splits": {"val": entries, "test": []}}))
    for prefix in ("game_a", "game_b"):
        for n in (0, 1):
            stem = f"{prefix}__h1__{n:02d}"
            Image.new("RGB", (100, 50)).save(root / "images" / f"{stem}.jpg")
            label = "7 0.500000 0.500000 0.200000 0.200000\n0 0.2 0.2 0.1 0.1\n"
            if prefix == "game_a" and n == 1:
                label = ""
            (root / "labels" / f"{stem}.txt").write_text(label)
    (root / "reports" / "val-0.json").write_text(json.dumps({"frames": 2}))
    return root, matches


def test_load_split_uses_reports_and_ball_class_only(tmp_path):
    from experiments.overnight_eval import load_split

    root, matches = _make_split(tmp_path)
    split = load_split("val", root, matches)
    assert list(split) == ["game_a"]
    frames = split["game_a"]["frames"]
    assert [f["path"].name for f in frames.values()] == [
        "game_a__h1__00.jpg", "game_a__h1__01.jpg"]
    boxes = frames["game_a__h1__00"]["boxes"]
    assert boxes == [pytest.approx([40.0, 20.0, 60.0, 30.0])]
    assert frames["game_a__h1__01"]["boxes"] == []


def test_load_split_refuses_missing_labels_and_wrong_report_count(tmp_path):
    from experiments.overnight_eval import load_split

    root, matches = _make_split(tmp_path)
    (root / "reports" / "val-0.json").write_text(json.dumps({"frames": 1}))
    with pytest.raises(ValueError, match="frame count"):
        load_split("val", root, matches)

    (root / "reports" / "val-0.json").write_text("{}")
    with pytest.raises(ValueError, match="frame count"):
        load_split("val", root, matches)

    (root / "reports" / "val-0.json").write_text(json.dumps({"frames": 2}))
    (root / "labels" / "game_a__h1__01.txt").unlink()
    with pytest.raises(ValueError, match="Missing label"):
        load_split("val", root, matches)


def test_predict_images_chunks_explicitly_and_forces_offline(tmp_path, monkeypatch):
    import sys
    import types
    import experiments.overnight_eval as overnight_eval

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"local")
    paths = [tmp_path / f"image_{i}.jpg" for i in range(5)]
    calls = []

    class Boxes:
        class Data:
            def tolist(self):
                return [[1, 2, 3, 4, .9, 0], [0, 0, 1, 1, .5, 1]]

        data = Data()

    class Result:
        boxes = Boxes()

    class FakeYOLO:
        names = {0: "ball"}

        def __init__(self, path):
            assert path == str(weights)

        def predict(self, source, **kwargs):
            assert len(source) <= 2
            assert kwargs["device"] == "cpu"
            assert __import__("os").environ.get("YOLO_OFFLINE") == "1"
            calls.append(list(source))
            return [Result() for _ in source]

    monkeypatch.setitem(sys.modules, "ultralytics",
                        types.SimpleNamespace(YOLO=FakeYOLO))
    result = overnight_eval.predict_images(weights, paths, 1280)
    assert [len(call) for call in calls] == [2, 2, 1]
    assert result[paths[0].stem] == [[1.0, 2.0, 3.0, 4.0, .9]]
    with pytest.raises(FileNotFoundError):
        overnight_eval.predict_images(tmp_path / "missing.pt", paths, 1280)


def test_strongest_center_metrics_count_wrong_and_extra_boxes(tmp_path):
    from experiments.overnight_eval import strongest_metrics

    frames = {
        "a__h1__00": {"boxes": [[40.0, 20.0, 60.0, 40.0]]},  # centre 50,30
        "a__h1__01": {"boxes": [[40.0, 20.0, 60.0, 40.0]]},
        "a__h1__02": {"boxes": []},
    }
    predictions = {
        # exactly 10 px away is a hit; a weaker wrong box is ignored
        "a__h1__00": [[55, 25, 65, 35, .5], [0, 0, 4, 4, .1]],
        # strongest box misses, weaker correct box does not rescue
        "a__h1__01": [[80, 30, 90, 40, .9], [45, 25, 55, 35, .8]],
        # no ball annotation: uncertain negative, extra candidate is FP
        "a__h1__02": [[1, 1, 3, 3, .2]],
    }
    result = strongest_metrics(["a__h1__00", "a__h1__01", "a__h1__02"],
                               predictions, frames, .17)
    assert result == {
        "frames": 3, "with_ball": 2, "candidates": 5, "selected": 3,
        "tp": 1, "fp": 2, "fn": 1, "precision": 1 / 3,
        "recall": .5, "f1": .4,
    }
    none = strongest_metrics(["a__h1__00"], {}, frames, .17)
    assert (none["tp"], none["fp"], none["fn"], none["f1"]) == (0, 0, 1, 0.0)


def test_optimum_threshold_is_pooled_and_prefers_higher_on_ties():
    from experiments.overnight_eval import optimum_threshold

    frames = {
        "pos": {"boxes": [[0, 0, 4, 4]]},
        "neg": {"boxes": []},
    }
    predictions = {
        "pos": [[0, 0, 4, 4, .9]],
        "neg": [[50, 50, 54, 54, .2]],
    }
    # .9 keeps only TP: F1 1.0; .2 adds FP. Ties cannot select .9 vs .8 here.
    assert optimum_threshold(["pos", "neg"], predictions, frames) == .9

    frames = {"pos": {"boxes": [[0, 0, 4, 4]]}}
    predictions = {"pos": [[0, 0, 4, 4, .9], [0, 0, 4, 4, .2]]}
    assert optimum_threshold(["pos"], predictions, frames) == .9


def test_all_candidate_ap50_uses_iou_and_confidence_order():
    from experiments.overnight_eval import ap50

    frames = {
        "a": {"boxes": [[0, 0, 10, 10]]},
        "b": {"boxes": [[0, 0, 10, 10]]},
    }
    predictions = {
        "a": [[0, 0, 10, 10, .9], [100, 100, 110, 110, .8]],
        "b": [[0, 0, 10, 10, .7], [0, 0, 10, 10, .6]],
    }
    assert ap50(predictions, frames) == pytest.approx((1 + 2 / 3) / 2)
    assert ap50({}, frames) == 0.0


def test_cli_requires_threshold_on_test_and_refuses_existing_output(tmp_path):
    from experiments.overnight_eval import main

    out = tmp_path / "out.json"
    with pytest.raises(SystemExit):
        main(["--weights", "w.pt", "--split", "test", "--output", str(out)])
    out.write_text("{}")
    with pytest.raises(SystemExit):
        main(["--weights", "w.pt", "--split", "val", "--output", str(out)])


def test_cli_saves_reusable_predictions_and_metrics(tmp_path, monkeypatch):
    import experiments.overnight_eval as overnight_eval
    from experiments.overnight_eval import main

    root, matches = _make_split(tmp_path)
    out = tmp_path / "val.json"
    seen = {}

    def fake_predict(weights, paths, imgsz):
        seen["imgsz"] = imgsz
        assert [p.name for p in paths] == [
            "game_a__h1__00.jpg", "game_a__h1__01.jpg"]
        return {
            "game_a__h1__00": [[40, 20, 60, 40, .9], [0, 0, 2, 2, .1]],
            "game_a__h1__01": [[70, 20, 80, 30, .2]],
        }

    monkeypatch.setattr(overnight_eval, "predict_images", fake_predict)
    main(["--weights", "w.pt", "--split", "val", "--output", str(out),
          "--root", str(root), "--matches", str(matches)])
    data = json.loads(out.read_text())
    assert seen["imgsz"] == 1280
    assert data["threshold"] == .9
    assert data["selection"] == "validation_optimum"
    assert data["predictions"]["game_a__h1__00"] == [
        [40, 20, 60, 40, .9], [0, 0, 2, 2, .1]]
    assert data["metrics"]["fixed_017"]["tp"] == 1
    assert data["metrics"]["fixed_017"]["fp"] == 1
    assert data["metrics"]["optimum"]["threshold"] == .9
    assert data["metrics"]["optimum"]["f1"] == 1.0
    assert data["metrics"]["ap50"] == pytest.approx(1.0)
    assert list(data["metrics"]["optimum"]["per_match"]) == ["game_a"]

    test_out = tmp_path / "test.json"
    test_root = tmp_path / "testroot"
    root.rename(test_root)
    matches.write_text(json.dumps({"splits": {"test": [{"prefix": "game_a"}]}}))
    (test_root / "reports" / "val-0.json").rename(
        test_root / "reports" / "test-0.json")
    monkeypatch.setattr(
        overnight_eval, "predict_images",
        lambda w, p, i: {Path(x).stem: [[40, 20, 60, 40, .2]] for x in p})
    main(["--weights", "w.pt", "--split", "test", "--output", str(test_out),
          "--threshold", ".25", "--root", str(test_root),
          "--matches", str(matches)])
    test = json.loads(test_out.read_text())
    assert test["threshold"] == .25
    assert test["selection"] == "frozen_test"
    assert test["metrics"]["frozen"]["threshold"] == .25
    assert test["metrics"]["frozen"]["tp"] == 0
    assert test["metrics"]["frozen"]["fn"] == 1
    assert test["metrics"]["fixed_017"]["tp"] == 1

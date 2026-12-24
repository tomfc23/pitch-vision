import json
from pathlib import Path

import pytest
from PIL import Image


def _fixture(tmp_path):
    root = tmp_path / "indexed"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "reports").mkdir()
    matches = tmp_path / "matches.json"
    matches.write_text(json.dumps({
        "splits": {"val": [{"prefix": "game_a"}], "test": []},
    }))
    stems = ["game_a__h1__01", "game_a__h1__02",
             "game_a__h2__01", "game_a__h2__02"]
    for stem in stems:
        Image.new("RGB", (100, 50)).save(root / "images" / f"{stem}.jpg")
        (root / "labels" / f"{stem}.txt").write_text(
            "7 0.500000 0.600000 0.200000 0.400000\n")
    (root / "reports" / "val-0.json").write_text(json.dumps({"frames": 4}))
    frame_types = tmp_path / "frame-types.json"
    frame_types.write_text(json.dumps({
        "game_a__h1__01": "live", "game_a__h1__02": "live",
        "game_a__h2__01": "replay", "game_a__h2__02": "replay",
    }))
    box = [40, 20, 60, 40]
    baseline = {
        "split": "val", "weights": "base.pt", "imgsz": 1280,
        "selection": "validation_optimum", "threshold": .4,
        "matches": ["game_a"], "images": 4,
        "predictions": {
            "game_a__h1__01": [box + [.45]],
            "game_a__h1__02": [box + [.1]],
            "game_a__h2__01": [box + [.3]],
            "game_a__h2__02": [],
        },
    }
    candidate = {
        "split": "val", "weights": "cand.pt", "imgsz": 1280,
        "selection": "validation_optimum", "threshold": .5,
        "matches": ["game_a"], "images": 4,
        "predictions": {
            "game_a__h1__01": [box + [.6]],
            "game_a__h1__02": [box + [.6]],
            "game_a__h2__01": [box + [.1]],
            "game_a__h2__02": [box + [.5]],
        },
    }
    return root, matches, frame_types, baseline, candidate


def test_compare_reports_groups_thresholds_and_paired_hits(tmp_path):
    from experiments.overnight_compare import compare
    from experiments.overnight_eval import load_split

    root, matches, frame_types_path, baseline, candidate = _fixture(tmp_path)
    frame_types = json.loads(frame_types_path.read_text())
    frames = {
        stem: frame
        for match in load_split("val", root, matches).values()
        for stem, frame in match["frames"].items()
    }
    result = compare(baseline, candidate, frame_types, frames)
    assert result["split"] == "val"
    assert result["imgsz"] == 1280
    assert result["images"] == 4
    assert result["frame_types"] == {"live": 2, "replay": 2}
    assert result["selection"] == "validation_optimum"

    fixed = result["thresholds"]["fixed_017"]
    assert fixed["threshold"] == .17
    live = fixed["groups"]["live"]
    assert live["baseline"]["tp"] == 1 and live["baseline"]["fn"] == 1
    assert live["candidate"]["tp"] == 2 and live["candidate"]["fn"] == 0
    assert live["paired"] == {"gains": 1, "losses": 0}
    replay = fixed["groups"]["replay"]
    assert replay["baseline"]["tp"] == 1 and replay["baseline"]["fn"] == 1
    assert replay["candidate"]["tp"] == 1 and replay["candidate"]["fn"] == 1
    assert replay["paired"] == {"gains": 1, "losses": 1}
    assert fixed["paired"] == {"gains": 2, "losses": 1}

    saved_base = result["thresholds"]["baseline_saved"]
    assert saved_base["threshold"] == .4
    assert saved_base["groups"]["live"]["paired"] == {"gains": 1, "losses": 0}
    assert saved_base["groups"]["replay"]["baseline"]["tp"] == 0
    assert saved_base["groups"]["replay"]["baseline"]["fn"] == 2
    assert saved_base["groups"]["replay"]["paired"] == {"gains": 1, "losses": 0}

    saved_cand = result["thresholds"]["candidate_saved"]
    assert saved_cand["threshold"] == .5
    assert saved_cand["groups"]["live"]["baseline"]["tp"] == 0
    assert saved_cand["groups"]["live"]["candidate"]["tp"] == 2
    assert saved_cand["groups"]["live"]["paired"] == {"gains": 2, "losses": 0}
    assert saved_cand["groups"]["replay"]["candidate"]["tp"] == 1
    assert saved_cand["groups"]["replay"]["paired"] == {"gains": 1, "losses": 0}


@pytest.mark.parametrize("field,value,message", [
    ("split", "test", "split"),
    ("imgsz", 960, "imgsz"),
    ("images", 3, "images"),
])
def test_compare_rejects_mismatched_result_metadata(
        tmp_path, field, value, message):
    from experiments.overnight_compare import compare
    from experiments.overnight_eval import load_split

    root, matches, frame_types_path, baseline, candidate = _fixture(tmp_path)
    frames = {
        stem: frame
        for match in load_split("val", root, matches).values()
        for stem, frame in match["frames"].items()
    }
    candidate[field] = value
    with pytest.raises(ValueError, match=message):
        compare(baseline, candidate, json.loads(frame_types_path.read_text()), frames)


def test_compare_rejects_mismatched_prediction_keys_and_missing_types(tmp_path):
    from experiments.overnight_compare import compare
    from experiments.overnight_eval import load_split

    root, matches, frame_types_path, baseline, candidate = _fixture(tmp_path)
    frames = {
        stem: frame
        for match in load_split("val", root, matches).values()
        for stem, frame in match["frames"].items()
    }
    types = json.loads(frame_types_path.read_text())
    del candidate["predictions"]["game_a__h1__01"]
    with pytest.raises(ValueError, match="keys|missing|extra"):
        compare(baseline, candidate, types, frames)

    root, matches, frame_types_path, baseline, candidate = _fixture(tmp_path / "b")
    frames = {
        stem: frame
        for match in load_split("val", root, matches).values()
        for stem, frame in match["frames"].items()
    }
    types = json.loads(frame_types_path.read_text())
    del types["game_a__h2__02"]
    with pytest.raises(ValueError, match="frame type"):
        compare(baseline, candidate, types, frames)


def test_compare_rejects_missing_label_frame_and_invalid_type(tmp_path):
    from experiments.overnight_compare import compare

    _, _, frame_types_path, baseline, candidate = _fixture(tmp_path)
    types = json.loads(frame_types_path.read_text())
    with pytest.raises(ValueError, match="label"):
        compare(baseline, candidate, types, {})

    _, _, frame_types_path, baseline, candidate = _fixture(tmp_path / "c")
    types = json.loads(frame_types_path.read_text())
    types["game_a__h1__01"] = "other"
    frames = {
        stem: {"boxes": []} for stem in baseline["predictions"]
    }
    with pytest.raises(ValueError, match="frame type"):
        compare(baseline, candidate, types, frames)


def test_cli_prints_json_with_two_paths(tmp_path, monkeypatch, capsys):
    import experiments.overnight_compare as overnight_compare
    from experiments.overnight_eval import load_split

    root, matches, frame_types_path, baseline, candidate = _fixture(tmp_path)
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base_path.write_text(json.dumps(baseline))
    cand_path.write_text(json.dumps(candidate))
    monkeypatch.setattr(overnight_compare, "FRAME_TYPES_PATH", frame_types_path)
    monkeypatch.setattr(overnight_compare, "ROOT", root)
    monkeypatch.setattr(overnight_compare, "MATCHES_PATH", matches)
    overnight_compare.main([str(base_path), str(cand_path)])
    out = json.loads(capsys.readouterr().out)
    assert out["images"] == 4
    assert out["thresholds"]["fixed_017"]["paired"] == {"gains": 2, "losses": 1}
    assert out["weights"] == {"baseline": "base.pt", "candidate": "cand.pt"}

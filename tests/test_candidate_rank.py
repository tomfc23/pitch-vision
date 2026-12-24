import numpy as np
import cv2
import pytest


def _setup(tmp_path, monkeypatch):
    root = tmp_path / "local-data/indexed-30/images"
    root.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    img = np.full((100, 160, 3), 80, np.uint8)
    img[40:60, 70:90] = 245
    cv2.rectangle(img, (70, 40), (90, 60), (20, 20, 20), 1)
    cv2.imwrite(str(root / "frame_a.jpg"), img)
    cv2.imwrite(str(root / "frame_b.jpg"), img)
    return img


def test_fit_predict_interface_shape_and_scores(tmp_path, monkeypatch):
    img = _setup(tmp_path, monkeypatch)
    from experiments.candidate_rank import fit_predict

    train_predictions = {}
    train_frames = {}
    rng = np.random.default_rng(0)
    for i in range(12):
        stem = f"tr_{i}"
        train_predictions[stem] = [
            [70, 40, 90, 60, 0.7 if i % 2 == 0 else 0.12],
            [10, 10, 30, 28, 0.2 if i % 2 else 0.9],
            [110, 10, 128, 28, 0.05],
            [100, 70, 118, 88, 0.2],
        ]
        cv2.imwrite(str(tmp_path / "local-data/indexed-30/images" / f"{stem}.jpg"), img)
        train_frames[stem] = {
            "path": tmp_path / "local-data/indexed-30/images" / f"{stem}.jpg",
            "boxes": [[70, 40, 90, 60]] if i % 2 == 0 else [[10, 10, 30, 28]],
        }
    val_predictions = {
        "frame_a": [[70, 40, 90, 60, 0.6], [10, 10, 30, 28, 0.5],
                    [110, 10, 128, 28, 0.04], [100, 70, 118, 88, 0.03],
                    [0, 0, 10, 10, 0.005]],
        "frame_b": [[10, 10, 30, 28, 0.4], [100, 70, 118, 88, 0.2]],
    }
    out = fit_predict(train_predictions, train_frames, val_predictions)
    assert set(out) == {"frame_a", "frame_b"}
    assert len(out["frame_a"]) == 3
    assert len(out["frame_b"]) == 2
    for stem, rows in out.items():
        for row in rows:
            assert len(row) == 5
            assert all(isinstance(v, float) for v in row[:5])
            assert np.isfinite(row[4])
    assert all(out["frame_a"][i][4] >= out["frame_a"][i + 1][4]
               for i in range(len(out["frame_a"]) - 1))


def test_empty_predictions_and_single_class_train(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from experiments.candidate_rank import fit_predict

    train_predictions = {"a": [[70, 40, 90, 60, 0.9]]}
    train_frames = {"a": {"path": tmp_path / "a.jpg", "boxes": [[70, 40, 90, 60]]}}
    out = fit_predict(train_predictions, train_frames, {"empty": [], "x": [[70, 40, 90, 60, 0.5]]})
    assert out["empty"] == []
    assert len(out["x"]) == 1 and out["x"][0][4] == pytest.approx(0.5)


def test_people_features_choose_containing_person_and_cache_image(tmp_path, monkeypatch):
    img = _setup(tmp_path, monkeypatch)
    import experiments.candidate_rank as candidate_rank

    # old/small person box is ignored; highest-confidence tall containing box wins
    people = {
        "frame_a": [
            [60, 10, 100, 70, 0.95, 0],   # height 60 >= 3*20, contains ball
            [65, 30, 95, 50, 0.80, 0],    # height 20 < 3*20, ignored
            [0, 0, 40, 90, 0.99, 0],      # high confidence but does not contain ball
        ],
    }
    boxes, rows = candidate_rank._features(
        "frame_a", [[70, 40, 90, 60, 0.8]], {}, people=people)
    assert len(rows) == 1
    # last 4 features: normalized y, ball width/person height, conf, indicator
    assert rows[0][-4] == pytest.approx((50 - 10) / 60.0)
    assert rows[0][-3] == pytest.approx(20 / 60.0)
    assert rows[0][-2] == pytest.approx(0.95)
    assert rows[0][-1] == pytest.approx(1.0)

    _, rows_none = candidate_rank._features(
        "frame_b", [[10, 10, 30, 28, 0.8]], {},
        people={"frame_b": [[0, 0, 40, 30, 0.9, 0]]})
    assert rows_none[0][-4:] == [0.0, 0.0, 0.0, 0.0]

    calls = []
    real_imread = cv2.imread

    def counting_imread(path, *args, **kwargs):
        calls.append(str(path))
        return real_imread(path, *args, **kwargs)

    monkeypatch.setattr(candidate_rank.cv2, "imread", counting_imread)
    out = candidate_rank.fit_predict(
        {"a": [[70, 40, 90, 60, 0.8]]},
        {"a": {"path": tmp_path / "x.jpg", "boxes": [[70, 40, 90, 60]]}},
        {"frame_a": [[70, 40, 90, 60, 0.8], [10, 10, 30, 28, 0.5]]},
        people=people,
    )
    assert len(out["frame_a"]) == 2
    assert len(calls) == len(set(calls))

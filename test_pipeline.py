import numpy as np
import pytest


def test_shots_end_at_cut_and_skip_rejected_frames():
    from pipeline import process

    frames = [np.full((20, 30, 3), i, np.uint8) for i in range(7)]
    decisions = iter([True, False, True])

    class Gate:
        def decide(self, images):
            return {"keep": next(decisions)}

    def detect(frame):
        assert frame[0, 0, 0] != 3
        box = [0, 0, 10, 20, .9, 0]
        return [np.array([box], dtype=np.float32)] * 3

    rows = list(process(frames, [120, 160], Gate(), detect))
    assert [r["frame"] for r in rows] == [0, 1, 2, 4, 5, 6]
    assert rows[2]["shot"] == 0 and rows[-1]["shot"] == 2
    assert rows[2]["people"][0]["role"] == "player"
    assert rows[2]["people"][0]["team"] is None
    assert rows[2]["balls"][0]["xyxy"] == [0, 0, 10, 20]
    assert len(rows[4]["people"]) == len(rows[1]["people"])


def test_roles_are_exclusive_and_ball_is_never_a_person():
    from pipeline import match_roles

    tracks = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]])
    roles = np.array([[1, 1, 11, 11, .9, 2], [30, 30, 40, 40, .95, 4]])
    assert match_roles(tracks, roles) == [None, "referee", None]
    assert match_roles(tracks, roles[:0]) == [None] * 3


def test_confirmed_ball_never_becomes_a_person_track():
    from pipeline import process
    from types import SimpleNamespace

    frame = np.zeros((720, 1280, 3), np.uint8)
    # A ball, another identified only by role5, a distant player, and an
    # unconfirmed small box. Keep the player even when both detectors disagree.
    boxes = np.array([[179, 323, 192, 336, .8, 0], [40, 50, 49, 60, .8, 0],
                      [100, 200, 112, 214, .8, 0], [300, 310, 321, 330, .8, 0]],
                     dtype=np.float32)
    roles = boxes[[1, 2]].copy()
    roles[0, 5] = 4
    balls = boxes[[0, 2]].copy()
    balls[0, :4] = [180, 324, 191, 334]
    gate = SimpleNamespace(decide=lambda samples: {"keep": True})
    rows = list(process([frame] * 4, [], gate, lambda f: (boxes, roles, balls)))
    assert sorted(p["xyxy"][0] for p in rows[-1]["people"]) == [100, 300]
    assert len(rows[-1]["balls"]) == 2


def test_kit_clusters_and_keeper_position_exclude_referees():
    from pipeline import Kits

    frame = np.zeros((20, 120, 3), np.uint8)
    frame[:, :60, 0] = 255
    frame[:, 60:, 2] = 255
    people = [dict(role=role, xyxy=[x, 0, x+8, 20])
              for role, x in [("player", 10), ("player", 90), ("referee", 20),
                              ("goalkeeper", 0)]]
    kits = Kits()
    for _ in range(10):
        kits.assign(frame, people)
    a, b, ref, keeper = [p["team"] for p in people]
    assert {a, b} == {0, 1} and ref is None and keeper == a
    kits.assign(frame, people[2:])
    assert people[-1]["team"] is None
    Kits().assign(frame, people)
    assert all(p["team"] is None for p in people)


def test_invalid_input_is_rejected(tmp_path):
    from pipeline import video_frames

    with pytest.raises(ValueError, match="video"):
        list(video_frames(tmp_path / "missing.mkv"))


def test_opt_in_returns_only_strongest_ball_and_keeps_track_filter_floor():
    from pipeline import process
    from types import SimpleNamespace

    frame = np.zeros((720, 1280, 3), np.uint8)
    boxes = np.array([
        [100, 200, 112, 212, .9, 0],
        [300, 300, 312, 312, .9, 0],
    ], dtype=np.float32)
    roles = np.empty((0, 6), dtype=np.float32)
    balls = np.array([
        [100, 200, 112, 212, .10, 0],
        [300, 300, 312, 312, .90, 0],
        [500, 500, 512, 512, .30, 0],
    ], dtype=np.float32)
    gate = SimpleNamespace(decide=lambda samples: {"keep": True})
    rows = list(process([frame] * 4, [], gate, lambda f: (boxes, roles, balls),
                        ball_threshold=.05))
    assert len(rows[-1]["balls"]) == 1
    assert rows[-1]["balls"][0]["confidence"] == pytest.approx(.90)
    assert rows[-1]["balls"][0]["xyxy"] == [300.0, 300.0, 312.0, 312.0]
    # The .10 ball must not remove a person track despite the .05 ball threshold.
    assert 100.0 in [p["xyxy"][0] for p in rows[-1]["people"]]
    assert 300.0 not in [p["xyxy"][0] for p in rows[-1]["people"]]


def test_detectors_uses_indexed_ball_checkpoint(tmp_path, monkeypatch):
    import sys
    import types
    from pipeline import BALL_CONFIDENCE, BALL_WEIGHTS, ROLES, detectors

    for name in ["yolo26s_person.pt", "yolo26s_role5_broadcast.pt", BALL_WEIGHTS]:
        (tmp_path / name).write_bytes(b"")
    names = {
        str(tmp_path / "yolo26s_person.pt"): {0: "person"},
        str(tmp_path / "yolo26s_role5_broadcast.pt"): dict(enumerate(ROLES)),
        str(tmp_path / BALL_WEIGHTS): {0: "ball"},
    }
    seen = []
    calls = []

    class FakeYOLO:
        def __init__(self, path):
            self.names = names[path]
            seen.append(path)

        def predict(self, frame, imgsz, conf, verbose):
            calls.append((self.names, imgsz, conf))
            scores = np.array([[0, 0, 2, 2, BALL_CONFIDENCE, 0]], dtype=np.float32)
            data = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: scores[scores[:, 4] > conf]))
            return [types.SimpleNamespace(boxes=types.SimpleNamespace(data=data))]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    detect = detectors(tmp_path)
    assert len(detect(None)[2]) == 1  # Validation includes the exact cutoff.
    assert seen == [
        str(tmp_path / "yolo26s_person.pt"),
        str(tmp_path / "yolo26s_role5_broadcast.pt"),
        str(tmp_path / BALL_WEIGHTS),
    ]
    assert calls[-1][1:] == (1280, pytest.approx(BALL_CONFIDENCE, abs=1e-6))


def test_detectors_requires_indexed_ball_checkpoint(tmp_path):
    from pipeline import BALL_WEIGHTS, detectors

    paths = ["yolo26s_person.pt", "yolo26s_role5_broadcast.pt"]
    balls = ["yolo26s_ball_ftown.pt", BALL_WEIGHTS]
    for name in paths:
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=BALL_WEIGHTS):
        detectors(tmp_path)


@pytest.mark.parametrize("extra", [
    ["--ball-weights", "weights/other.pt"],
    ["--ball-confidence", "0.2"],
])
def test_cli_rejects_removed_ball_options(tmp_path, monkeypatch, extra):
    import sys
    import pipeline

    output = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "video.mp4", str(output)] + extra)
    with pytest.raises(SystemExit):
        pipeline.main()
    assert not output.exists()


def _fake_tracker_factory():
    from types import SimpleNamespace
    created = []

    class FakeTracker:
        def __init__(self):
            self.base = len(created) * 100
            created.append(self)

        def update_with_detections(self, detections):
            ids = np.arange(len(detections.xyxy), dtype=float) + self.base
            return SimpleNamespace(xyxy=detections.xyxy, tracker_id=ids)

    return created, FakeTracker


def _gate_decisions(decisions):
    class Gate:
        def __init__(self):
            self.it = iter(decisions)

        def decide(self, images):
            return {"keep": next(self.it)}

    return Gate()


def test_periodic_gate_accepts_only_kept_frames(monkeypatch):
    import pipeline

    created, FakeTracker = _fake_tracker_factory()
    monkeypatch.setattr(pipeline, "make_tracker", FakeTracker)
    frames = [np.full((54, 96, 3), 0, np.uint8) for _ in range(50)]
    boxes = np.array([[0, 0, 10, 20, .9, 0]], dtype=np.float32)
    empty = np.empty((0, 6), dtype=np.float32)
    seen = []

    def detect(frame):
        seen.append(frame)
        return [boxes, empty, empty]

    rows = list(pipeline.process(frames, [], _gate_decisions([True, False]), detect))
    assert [r["frame"] for r in rows] == list(range(25))
    assert {r["shot"] for r in rows} == {0}
    assert len(created) == 1
    assert len(seen) == 25


def test_periodic_rejection_gap_resets_tracker_and_preserves_shot(monkeypatch):
    import pipeline

    created, FakeTracker = _fake_tracker_factory()
    monkeypatch.setattr(pipeline, "make_tracker", FakeTracker)
    frames = [np.full((54, 96, 3), 0, np.uint8) for _ in range(100)]
    boxes = np.array([[0, 0, 10, 20, .9, 0]], dtype=np.float32)
    empty = np.empty((0, 6), dtype=np.float32)

    rows = list(pipeline.process(frames, [], _gate_decisions([True, False, False, True]),
                                 lambda frame: [boxes, empty, empty]))
    assert [r["frame"] for r in rows] == list(range(25)) + list(range(75, 100))
    assert {r["shot"] for r in rows} == {0}
    assert len(created) == 2
    assert rows[0]["people"][0]["id"] == 0
    assert rows[25]["people"][0]["id"] == 100


def test_periodic_auto_cut_creates_new_shot_and_tracker(monkeypatch):
    import pipeline

    created, FakeTracker = _fake_tracker_factory()
    monkeypatch.setattr(pipeline, "make_tracker", FakeTracker)
    frames = ([np.full((54, 96, 3), 0, np.uint8) for _ in range(30)] +
              [np.full((54, 96, 3), 255, np.uint8) for _ in range(30)])
    boxes = np.array([[0, 0, 10, 20, .9, 0]], dtype=np.float32)
    empty = np.empty((0, 6), dtype=np.float32)

    rows = list(pipeline.process(frames, [], _gate_decisions([True] * 4),
                                 lambda frame: [boxes, empty, empty]))
    assert [r["frame"] for r in rows] == list(range(60))
    assert [r["shot"] for r in rows] == [0] * 30 + [1] * 30
    assert len(created) == 2
    assert rows[0]["people"][0]["id"] == 0
    assert rows[30]["people"][0]["id"] == 100


def test_periodic_rejected_frames_create_no_tracker(monkeypatch):
    import pipeline

    created, FakeTracker = _fake_tracker_factory()
    monkeypatch.setattr(pipeline, "make_tracker", FakeTracker)
    frames = [np.full((54, 96, 3), 0, np.uint8) for _ in range(50)]
    empty = np.empty((0, 6), dtype=np.float32)
    rows = list(pipeline.process(frames, [], _gate_decisions([False, False]),
                                 lambda frame: None))
    assert rows == []
    assert created == []


def test_cli_defaults_to_normalized_gate(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    import pipeline

    output = tmp_path / "out.jsonl"
    seen = {}

    class FakeGate:
        def __init__(self, path, **kwargs):
            seen["path"] = path
            seen.update(kwargs)

    def fake_process(frames, ends, gate, detect, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(pipeline, "TrackGate", FakeGate)
    monkeypatch.setattr(pipeline, "detectors", lambda *args: None)
    monkeypatch.setattr(pipeline, "video_frames", lambda path: iter(()))
    monkeypatch.setattr(pipeline, "process", fake_process)
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "video.mp4", str(output)])
    pipeline.main()
    assert seen == {"path": Path("weights/track_gate_v2_normalized.pt"),
                    "normalize": True,
                    "ball_threshold": pipeline.BALL_CONFIDENCE}


@pytest.mark.parametrize("flag", ["--gate-normalize", "--periodic-gate"])
def test_cli_rejects_removed_gate_selection_flags(tmp_path, monkeypatch, flag):
    import sys
    import pipeline

    monkeypatch.setattr(sys, "argv", [
        "pipeline.py", "video.mp4", str(tmp_path / "out.jsonl"), flag])
    with pytest.raises(SystemExit):
        pipeline.main()


def test_video_frames_tolerates_small_container_count_mismatch(monkeypatch):
    import pipeline

    class FakeCapture:
        def __init__(self, path):
            self.left = 7

        def isOpened(self):
            return True

        def get(self, prop):
            return 25.0 if prop == pipeline.cv2.CAP_PROP_FPS else 10.0

        def read(self):
            if self.left:
                self.left -= 1
                return True, np.zeros((2, 2, 3), np.uint8)
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", FakeCapture)
    assert len(list(pipeline.video_frames("fake.mkv"))) == 7

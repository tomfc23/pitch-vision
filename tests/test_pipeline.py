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

    rows = list(process(frames, [120, 160], Gate(), detect, role_stride=1))
    assert [r["frame"] for r in rows] == [0, 1, 2, 4, 5, 6]
    assert rows[2]["shot"] == 0 and rows[-1]["shot"] == 2
    assert rows[2]["people"][0]["role"] == "player"
    assert rows[2]["people"][0]["team"] is None
    assert len(rows[2]["people"][0]["kit_rgb"]) == 3
    assert all(isinstance(v, float) for v in rows[2]["people"][0]["kit_rgb"])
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
    rows = list(process([frame] * 4, [], gate, lambda f: (boxes, roles, balls),
                        role_stride=1))
    assert sorted(p["xyxy"][0] for p in rows[-1]["people"]) == [100, 300]
    assert len(rows[-1]["balls"]) == 2


def test_exclude_balls_works_without_role5_detections():
    from pipeline import exclude_balls

    boxes = np.array([[100, 100, 112, 112, .9, 0],
                      [300, 300, 312, 312, .9, 0]], dtype=np.float32)
    roles = np.empty((0, 6), dtype=np.float32)
    balls = np.array([[100, 100, 112, 112, .9, 0]], dtype=np.float32)
    kept = exclude_balls(boxes, roles, balls)
    assert kept[:, 0].tolist() == [300.0]


def test_process_emits_kit_rgb_only_for_player_crops():
    from pipeline import process
    from types import SimpleNamespace

    frame = np.zeros((40, 80, 3), np.uint8)
    frame[:, :40, 2] = 255
    boxes = np.array([[5, 5, 25, 35, .9, 0],
                      [45, 5, 65, 35, .9, 0]], dtype=np.float32)
    roles = boxes.copy()
    roles[0, 5] = 0
    roles[1, 5] = 2  # referee
    empty = np.empty((0, 6), dtype=np.float32)
    gate = SimpleNamespace(decide=lambda samples: {"keep": True})
    rows = list(process([frame] * 4, [], gate,
                        lambda f: (boxes, roles, empty), role_stride=1))
    players, referee = rows[-1]["people"]
    assert players["role"] == "player" and referee["role"] == "referee"
    assert len(players["kit_rgb"]) == 3 and referee["kit_rgb"] is None
    assert players["team"] is None and referee["team"] is None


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


def test_role_votes_do_not_leak_across_tracker_reset_within_shot(monkeypatch):
    import pipeline
    from types import SimpleNamespace

    class Tracker:
        def update_with_detections(self, detections):
            ids = np.zeros(len(detections.xyxy), dtype=float)
            return SimpleNamespace(xyxy=detections.xyxy, tracker_id=ids)

    monkeypatch.setattr(pipeline, "make_tracker", Tracker)
    frames = [np.zeros((54, 96, 3), np.uint8) for _ in range(100)]
    for frame in frames[50:]:
        frame[0, 0, 0] = 1
    boxes = np.array([[0, 0, 10, 20, .9, 0]], dtype=np.float32)
    referee = np.array([[0, 0, 10, 20, .9, 2]], dtype=np.float32)
    empty = np.empty((0, 6), dtype=np.float32)

    def detect(frame):
        return [boxes, referee if frame[0, 0, 0] == 0 else empty, empty]

    rows = list(pipeline.process(
        frames, [], _gate_decisions([True, False, False, True]), detect, role_stride=1))
    assert [r["frame"] for r in rows] == list(range(25)) + list(range(75, 100))
    assert {r["shot"] for r in rows} == {0}
    assert all(r["people"][0]["role"] == "referee" for r in rows[:25])
    assert all(r["people"][0]["role"] is None for r in rows[25:])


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
                    "ball_threshold": pipeline.BALL_CONFIDENCE,
                    "batch_size": 16,
                    "role_stride": 5}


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


def test_detectors_batches_identically_and_skips_role_frames(tmp_path, monkeypatch):
    import sys
    import types
    from pipeline import BALL_WEIGHTS, ROLES, detectors

    for name in ["yolo26s_person.pt", "yolo26s_role5_broadcast.pt", BALL_WEIGHTS]:
        (tmp_path / name).write_bytes(b"")
    names = {
        str(tmp_path / "yolo26s_person.pt"): {0: "person"},
        str(tmp_path / "yolo26s_role5_broadcast.pt"): dict(enumerate(ROLES)),
        str(tmp_path / BALL_WEIGHTS): {0: "ball"},
    }
    calls = []

    class FakeYOLO:
        def __init__(self, path):
            self.path = path
            self.names = names[path]

        def predict(self, source, imgsz, conf, verbose):
            frames = source if isinstance(source, list) else [source]
            calls.append((self.path, len(frames)))
            results = []
            for frame in frames:
                value = int(frame[0, 0, 0])
                score = np.float32(.9 if value < 5 else .2)
                scores = np.array([[0, 0, value + 1, 2, score, 0]], dtype=np.float32)

                def make(s=scores, c=conf):
                    return types.SimpleNamespace(
                        cpu=lambda: types.SimpleNamespace(
                            numpy=lambda: s[s[:, 4] > c]))

                results.append(types.SimpleNamespace(
                    boxes=types.SimpleNamespace(data=make())))
            return results

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    detect = detectors(tmp_path)
    f1 = np.full((4, 4, 3), 1, np.uint8)
    f2 = np.full((4, 4, 3), 6, np.uint8)
    single1, single2 = detect(f1), detect(f2)
    batch = detect([f1, f2])
    for a, b in zip(single1, batch[0]):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(single2, batch[1]):
        np.testing.assert_array_equal(a, b)

    calls.clear()
    masked = detect([f1, f2], [False, True])
    assert len(masked[0][1]) == 0
    for a, b in zip(single2, masked[1]):
        np.testing.assert_array_equal(a, b)
    assert calls[:2] == [(str(tmp_path / "yolo26s_person.pt"), 2),
                         (str(tmp_path / "yolo26s_role5_broadcast.pt"), 1)]
    assert calls[2] == (str(tmp_path / BALL_WEIGHTS), 2)


def test_process_batches_within_segment_preserving_order(monkeypatch):
    import pipeline
    from types import SimpleNamespace

    class Tracker:
        def update_with_detections(self, detections):
            ids = np.arange(len(detections.xyxy), dtype=float)
            return SimpleNamespace(xyxy=detections.xyxy, tracker_id=ids)

    monkeypatch.setattr(pipeline, "make_tracker", Tracker)
    frames = [np.full((40, 60, 3), i, np.uint8) for i in range(10)]
    gate = SimpleNamespace(decide=lambda samples: {"keep": True})

    def make_detect(batches):
        def detect(batch, role_mask):
            batches.append(([int(frame[0, 0, 0]) for frame in batch], list(role_mask)))
            results = []
            for frame, want in zip(batch, role_mask):
                x = float(frame[0, 0, 0])
                boxes = np.array([[x, 0, x + 10, 20, .9, 0]], dtype=np.float32)
                empty = np.empty((0, 6), dtype=np.float32)
                results.append((boxes, empty, empty))
            return results
        return detect

    batched = []
    rows = list(pipeline.process(frames, [], gate, make_detect(batched), batch_size=4))
    assert [len(batch) for batch, _ in batched] == [4, 4, 2]
    assert all(mask == [value % 5 == 0 for value in batch]
               for batch, mask in batched)
    assert [row["frame"] for row in rows] == list(range(10))
    assert [row["people"][0]["xyxy"][0] for row in rows] == [float(i) for i in range(10)]
    assert [row["people"][0]["id"] for row in rows] == [0] * 10

    single = []
    assert list(pipeline.process(frames, [], gate, make_detect(single), batch_size=1)) == rows
    assert [len(batch) for batch, _ in single] == [1] * 10


def test_role5_stride_uses_majority_vote_and_nulls_unmatched_tracks(monkeypatch):
    import pipeline
    from types import SimpleNamespace

    class Tracker:
        def update_with_detections(self, detections):
            ids = np.arange(len(detections.xyxy), dtype=float)
            return SimpleNamespace(xyxy=detections.xyxy, tracker_id=ids)

    monkeypatch.setattr(pipeline, "make_tracker", Tracker)
    frames = [np.full((40, 80, 3), i, np.uint8) for i in range(15)]
    for frame in frames:
        frame[:, :40, 2] = 255
    gate = SimpleNamespace(decide=lambda samples: {"keep": True})
    seen_masks = []

    def detect(batch, role_mask):
        seen_masks.extend(role_mask)
        results = []
        for frame, want in zip(batch, role_mask):
            boxes = np.array([[5, 5, 25, 35, .9, 0],
                              [45, 5, 65, 35, .9, 0]], dtype=np.float32)
            empty = np.empty((0, 6), dtype=np.float32)
            roles = empty
            if want:
                class_id = 2 if int(frame[0, 0, 0]) == 5 else 0
                roles = np.array([[5, 5, 25, 35, .9, class_id]], dtype=np.float32)
            results.append((boxes, roles, empty))
        return results

    rows = list(pipeline.process(frames, [], gate, detect, batch_size=4, role_stride=5))
    assert seen_masks == [i % 5 == 0 for i in range(15)]
    assert [row["frame"] for row in rows] == list(range(15))
    for row in rows:
        assert [p["role"] for p in row["people"]] == ["player", None]
        assert len(row["people"][0]["kit_rgb"]) == 3
        assert row["people"][1]["kit_rgb"] is None


def test_cli_passes_batch_and_role_stride_options(tmp_path, monkeypatch):
    import sys
    import pipeline

    output = tmp_path / "out.jsonl"
    seen = {}

    class FakeGate:
        def __init__(self, path, **kwargs):
            pass

    def fake_process(frames, ends, gate, detect, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(pipeline, "TrackGate", FakeGate)
    monkeypatch.setattr(pipeline, "detectors", lambda *args: None)
    monkeypatch.setattr(pipeline, "video_frames", lambda path: iter(()))
    monkeypatch.setattr(pipeline, "process", fake_process)
    monkeypatch.setattr(sys, "argv", [
        "pipeline.py", "video.mp4", str(output), "--batch-size", "4", "--role-stride", "2"])
    pipeline.main()
    assert seen == {"ball_threshold": pipeline.BALL_CONFIDENCE,
                    "batch_size": 4, "role_stride": 2}

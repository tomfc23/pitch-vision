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

def test_cli_annotate_writes_sibling_video(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    import pipeline

    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.jsonl"
    calls = []

    class FakeGate:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(pipeline, "TrackGate", FakeGate)
    monkeypatch.setattr(pipeline, "detectors", lambda *args: None)
    monkeypatch.setattr(pipeline, "video_frames", lambda path: iter(()))
    monkeypatch.setattr(pipeline, "process", lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(pipeline, "annotate_video",
                        lambda *paths: calls.append(paths))
    monkeypatch.setattr(sys, "argv", ["pipeline.py", str(video), str(output), "--annotate"])
    pipeline.main()
    assert calls == [(video, output, video.with_name("clip_annotated.mp4"))]


def test_annotate_video_draws_accepted_frames_and_keeps_timeline(tmp_path):
    import json
    import cv2
    import pipeline

    video = tmp_path / "clip.mp4"
    output = tmp_path / "clip_annotated.mp4"
    rows = tmp_path / "out.jsonl"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    rows.write_text(
        json.dumps({"frame": 0, "shot": 0, "people": [
            {"id": 1, "xyxy": [10, 10, 30, 40], "role": "player", "team": None}],
            "balls": [{"xyxy": [45, 25, 55, 35], "confidence": .9}]}) + "\n" +
        json.dumps({"frame": 2, "shot": 1, "people": [], "balls": []}) + "\n")
    pipeline.annotate_video(video, rows, output)
    cap = cv2.VideoCapture(str(output))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == 3
    assert frames[0].max() > 100
    assert frames[1].max() < 30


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

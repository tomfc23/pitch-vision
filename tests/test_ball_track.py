import pytest

from ball_track import track

def row(frame, balls=None, shot=0, extra=None):
    r = dict(frame=frame, shot=shot, people=[], balls=[] if balls is None else balls)
    if extra is not None:
        r.update(extra)
    return r

def ball(cx, cy, w=10, h=10, confidence=.9):
    return dict(xyxy=[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                confidence=confidence)

def test_single_valid_detection_observed_and_original_untouched():
    original = row(0, [ball(100, 200)], extra={"keep": 1})
    snapshot = {**original, "balls": [dict(original["balls"][0], xyxy=list(original["balls"][0]["xyxy"]))]}
    out = list(track([original]))
    assert out[0] is not original
    assert out[0]["keep"] == 1
    assert out[0]["ball_track"] == {"center": [100.0, 200.0], "source": "observed"}
    assert original == snapshot

def test_bad_or_multiple_detection_unknown_and_barrier():
    cases = [
        [ball(10, 10), ball(20, 20)],
        [dict(xyxy=[0, 0, 0, 10], confidence=.9)],
        [dict(xyxy=[10, 10, 5, 20], confidence=.9)],
        [dict(xyxy=[float("nan"), 0, 5, 5], confidence=.9)],
        [dict(xyxy=[0, 0, float("inf"), 5], confidence=.9)],
    ]
    for balls in cases:
        rows = [row(0, [ball(50, 50)]), row(1, balls), row(2, [ball(52, 50)])]
        out = list(track(rows))
        assert out[1]["ball_track"] is None
        # An ambiguous frame is a barrier, never bridged.
        assert out[2]["ball_track"] == {"center": [52.0, 50.0], "source": "observed"}

def test_interpolates_one_to_five_empty_frames_linearly():
    for gap in (1, 2, 3, 4, 5):
        rows = [row(0, [ball(100, 100)])]
        rows += [row(i) for i in range(1, gap + 1)]
        rows += [row(gap + 1, [ball(100 + 10 * (gap + 1), 100)])]
        out = list(track(rows))
        for i in range(1, gap + 1):
            assert out[i]["ball_track"] == {
                "center": pytest.approx([100 + 10 * i, 100.0]), "source": "interpolated"}
        assert out[0]["ball_track"]["source"] == "observed"
        assert out[-1]["ball_track"] == {
            "center": pytest.approx([100 + 10 * (gap + 1), 100.0]), "source": "observed"}

def test_six_empty_frames_not_interpolated():
    rows = [row(0, [ball(50, 50)])] + [row(i) for i in range(1, 7)] + [row(7, [ball(60, 50)])]
    out = list(track(rows))
    assert all(r["ball_track"] is None for r in out[1:7])
    assert out[7]["ball_track"]["source"] == "observed"

def test_no_extrapolation_leading_or_trailing():
    rows = [row(0), row(1), row(2, [ball(50, 50)]), row(3), row(4)]
    out = list(track(rows))
    assert out[0]["ball_track"] is None and out[1]["ball_track"] is None
    assert out[2]["ball_track"]["source"] == "observed"
    assert out[3]["ball_track"] is None and out[4]["ball_track"] is None

def test_speed_limit_per_elapsed_frame_at_35px():
    # Gap of 1 => elapsed 2 frames; 70px total is exactly 35px/frame.
    ok = [row(0, [ball(100, 100)]), row(1), row(2, [ball(170, 100)])]
    out = list(track(ok))
    assert out[1]["ball_track"] == {"center": pytest.approx([135.0, 100.0]), "source": "interpolated"}

    too_fast = [row(0, [ball(100, 100)]), row(1), row(2, [ball(170.1, 100)])]
    out = list(track(too_fast))
    assert out[1]["ball_track"] is None

def test_shot_change_prevents_interpolation():
    rows = [row(0, [ball(50, 50)]), row(1, shot=1), row(2, [ball(55, 50)], shot=1)]
    out = list(track(rows))
    assert out[1]["ball_track"] is None
    assert out[2]["ball_track"]["source"] == "observed"

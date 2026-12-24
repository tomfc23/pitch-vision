import cv2
import numpy as np
import pytest

from gate.cuts import shots


def solid(value, h=54, w=96):
    return np.full((h, w, 3), value, dtype=np.uint8)


def ids_and_indices(result):
    return [(s, i) for s, i, _ in result]


def test_isolated_spike_at_frame3_splits():
    frames = [solid(0), solid(0), solid(0), solid(255), solid(255), solid(255), solid(255)]
    result = list(shots(frames))
    assert [i for _, i, _ in result] == list(range(7))
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 1]


def test_high_motion_steps_do_not_split():
    # Every diff is large but none dominates its neighbours by 1.5x.
    frames = [solid(0), solid(40), solid(80), solid(120), solid(160), solid(200)]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0] * 6


def test_high_motion_big_first_step_does_not_split():
    frames = [solid(0), solid(255), solid(0), solid(255)]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0] * 4


def test_manual_boundary_forces_new_shot():
    frames = [solid(0) for _ in range(7)]
    result = list(shots(frames, ends_ms=(120,)))
    # 120ms is frame 3 at 25fps (40ms/frame).
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 1]


def test_manual_boundary_and_auto_cut_do_not_double_increment():
    frames = [solid(0), solid(0), solid(0), solid(255), solid(255), solid(255)]
    result = list(shots(frames, ends_ms=(120,)))
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1]


def test_multiple_manual_boundaries():
    frames = [solid(0) for _ in range(10)]
    result = list(shots(frames, ends_ms=(80, 200)))
    # Boundaries at frames 2 and 5.
    assert [s for s, _, _ in result] == [0, 0, 1, 1, 1, 2, 2, 2, 2, 2]


def test_consecutive_auto_cuts_get_unique_ids():
    frames = [solid(0)] * 3 + [solid(100)] * 3 + [solid(200)] * 3
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_short_streams(n):
    frames = [solid(0) for _ in range(n)]
    result = list(shots(frames))
    assert [i for _, i, _ in result] == list(range(n))
    assert all(s == 0 for s, _, _ in result)
    assert all(f is frames[i] for _, i, f in result)


def test_same_shot_id_continuous_and_no_mutation():
    frames = [solid(v) for v in (0, 5, 10, 15, 0, 5, 10, 15, 0)]
    # Sharp downward jumps are isolated spikes, so check a steady stream instead.
    steady = [solid(0) for _ in range(20)]
    before = [f.copy() for f in steady]
    result = list(shots(steady))
    assert [s for s, _, _ in result] == [0] * 20
    assert [i for _, i, _ in result] == list(range(20))
    for orig, now in zip(before, steady):
        assert np.array_equal(orig, now)
    for (_, i, f), orig in zip(result, steady):
        assert f is orig

    result0 = list(shots(frames))
    assert [i for _, i, _ in result0] == list(range(len(frames)))
    assert all(s == 0 for s, _, _ in result0)


def test_yielded_frames_are_raw_originals():
    frames = [solid(v) for v in (0, 0, 0, 255, 255)]
    result = list(shots(frames))
    for idx, (_, i, f) in enumerate(result):
        assert i == idx
        assert f is frames[idx]
        assert f.shape == (54, 96, 3)


def test_non_uniform_frames_are_resized_and_compared():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (108, 192, 3), dtype=np.uint8)
    frames = [solid(0)] * 3 + [base] * 4
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "colors,expected",
    [
        # Hard change at frame 1 (first two frames): d=[255,0,0,0], no auto cut.
        ([0, 255, 255, 255, 255], [0, 0, 0, 0, 0]),
        # Hard change at frame 2: d=[0,255,0,0], missing i-2 neighbour.
        ([0, 0, 255, 255, 255], [0, 0, 0, 0, 0]),
        # Hard change at frame 3 (last two): d=[0,0,255,0], missing i+1/i+2.
        ([0, 0, 0, 255, 255], [0, 0, 0, 0, 0]),
        # Hard change at frame 4 (last frame): d=[0,0,0,255], no auto cut.
        ([0, 0, 0, 0, 255], [0, 0, 0, 0, 0]),
        # n=6 allows a cut at frame 3 with all four neighbours present.
        ([0, 0, 0, 255, 255, 255], [0, 0, 0, 1, 1, 1]),
        # n=7 allows a cut at frame 3 with both sides present.
        ([0, 0, 0, 255, 255, 255, 255], [0, 0, 0, 1, 1, 1, 1]),
    ],
)
def test_first_two_and_last_two_never_auto_split(colors, expected):
    frames = [solid(c) for c in colors]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == expected


def test_manual_boundary_still_applies_at_short_stream_edges():
    frames = [solid(0), solid(0)]
    result = list(shots(frames, ends_ms=(40,)))
    assert [s for s, _, _ in result] == [0, 1]

    frames = [solid(0), solid(0), solid(255), solid(255)]
    result = list(shots(frames, ends_ms=(80,)))
    assert [s for s, _, _ in result] == [0, 0, 1, 1]


def test_pan_across_same_pitch_does_not_cut():
    # Large pixel diff from a fast pan, but same grass colour distribution.
    rng = np.random.default_rng(1)
    tex = rng.integers(0, 120, (54, 200, 3), dtype=np.uint8)
    tex[:, :, 1] += 90
    tex[:, :, 2] += 30
    frames = [tex[:, s : s + 96].copy() for s in (0, 0, 0, 60, 60, 60, 60)]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0] * 7


def test_textured_scene_cut_splits():
    rng = np.random.default_rng(2)
    grass = rng.integers(0, 80, (54, 96, 3), dtype=np.uint8)
    grass[:, :, 1] += 120
    crowd = rng.integers(0, 80, (54, 96, 3), dtype=np.uint8)
    crowd[:, :, 2] += 160
    frames = [grass, grass, grass, crowd, crowd, crowd, crowd]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "cut_index,n",
    [(1, 6), (2, 6), (3, 5), (4, 5)],
)
def test_textured_scene_cut_at_edges_never_auto_splits(cut_index, n):
    rng = np.random.default_rng(3)
    a = rng.integers(0, 80, (54, 96, 3), dtype=np.uint8)
    a[:, :, 1] += 120
    b = rng.integers(0, 80, (54, 96, 3), dtype=np.uint8)
    b[:, :, 2] += 160
    frames = [a if i < cut_index else b for i in range(n)]
    result = list(shots(frames))
    assert [s for s, _, _ in result] == [0] * n


def test_generator_is_lazy_and_bounded():
    produced = []
    consumed = 0

    def gen():
        nonlocal consumed
        for i in range(200):
            produced.append(i)
            yield solid(0)

    g = shots(gen())
    first = next(g)
    assert first[0] == 0 and first[1] == 0
    # Only a bounded lookahead of raw frames should have been pulled.
    assert len(produced) <= 5
    consumed += 1
    rest = list(g)
    assert len(rest) == 199
    assert consumed == 1

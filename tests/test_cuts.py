import numpy as np

from gate.cuts import shots

def solid(value, h=54, w=96):
    return np.full((h, w, 3), value, dtype=np.uint8)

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

def test_manual_boundary_forces_new_shot():
    frames = [solid(0) for _ in range(7)]
    result = list(shots(frames, ends_ms=(120,)))
    # 120ms is frame 3 at 25fps (40ms/frame).
    assert [s for s, _, _ in result] == [0, 0, 0, 1, 1, 1, 1]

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

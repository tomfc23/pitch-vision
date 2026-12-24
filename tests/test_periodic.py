import numpy as np

def make_frames(count, color=0):
    return [np.full((54, 96, 3), color, np.uint8) for _ in range(count)]

class EchoGate:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.calls = 0

    def decide(self, images):
        self.calls += 1
        assert len(images) == 1
        return {"keep": next(self.decisions)}

def test_filter_blocks_smooths_only_with_same_shot_neighbors():
    from gate.periodic import filter_blocks

    blocks = [
        (0, True, "a"),
        (0, False, "b"),
        (0, True, "c"),
        (1, True, "d"),
        (1, False, "e"),
        (2, True, "f"),
        (2, True, "g"),
    ]
    assert list(filter_blocks(blocks)) == [
        (0, True, "a"),
        (0, True, "b"),
        (0, True, "c"),
        (1, True, "d"),
        (1, False, "e"),
        (2, True, "f"),
        (2, True, "g"),
    ]
    assert list(filter_blocks(blocks, smooth=False)) == blocks

def test_segments_joins_kept_blocks_in_same_shot_and_splits_at_end():
    from gate.periodic import segments

    raw = make_frames(75)
    gate = EchoGate([True, False, True, True])
    got = list(segments(raw, [30 * 40], gate))

    assert [(s, sh) for s, sh, _, _ in got[:25]] == [(0, 0)] * 25
    assert [i for _, _, i, _ in got[:25]] == list(range(25))
    assert {(s, sh) for s, sh, _, _ in got[25:]} == {(1, 1)}
    assert [i for _, _, i, _ in got[25:]] == list(range(30, 75))
    assert [frame[0, 0, 0] for _, _, _, frame in got] == [0] * 70
    assert gate.calls == 4

def test_segments_pauses_at_rejection_and_restarts_new_segment():
    from gate.periodic import segments

    raw = make_frames(100)
    gate = EchoGate([True, False, False, True])
    got = list(segments(raw, [], gate))

    assert [(s, sh, i) for s, sh, i, _ in got[:25]] == [(0, 0, i) for i in range(25)]
    assert [(s, sh, i) for s, sh, i, _ in got[25:]] == [
        (1, 0, i) for i in range(75, 100)
    ]

def test_segments_smoothing_flips_isolated_block():
    from gate.periodic import segments

    raw = make_frames(75)
    gate = EchoGate([True, False, True])
    got = list(segments(raw, [], gate))
    assert [i for _, _, i, _ in got] == list(range(75))
    assert {(s, sh) for s, sh, _, _ in got} == {(0, 0)}

    raw = make_frames(75)
    gate = EchoGate([False, True, False])
    assert list(segments(raw, [], gate)) == []

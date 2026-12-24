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


def test_filter_blocks_regression_never_feeds_smoothed_values_back():
    from gate.periodic import filter_blocks

    raw = [(0, keep, keep) for keep in (False, True, False, True, False)]
    assert [keep for _, keep, _ in filter_blocks(raw)] == [False, False, True, False, False]

    raw = [(0, keep, keep) for keep in (True, False, True, False, True)]
    assert [keep for _, keep, _ in filter_blocks(raw)] == [True, True, False, True, True]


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


def test_filter_blocks_keeps_edges_and_rejected_payloads():
    from gate.periodic import filter_blocks

    assert list(filter_blocks([(0, False, [1, 2])])) == [(0, False, [1, 2])]
    assert list(filter_blocks([(0, False, "a"), (0, False, "b"), (0, True, "c")])) == [
        (0, False, "a"),
        (0, False, "b"),
        (0, True, "c"),
    ]
    assert list(filter_blocks([])) == []


def test_blocks_resample_each_second_and_gate_every_partial_block():
    from gate.periodic import blocks

    raw = make_frames(60)
    raw[12][:, :, 0] = 10
    raw[12][:, :, 1] = 20
    raw[12][:, :, 2] = 30
    gate = EchoGate([True, False, False])
    got = list(blocks(raw, [], gate))

    assert [(shot, keep, [i for i, _ in members]) for shot, keep, members in got] == [
        (0, True, list(range(25))),
        (0, False, list(range(25, 50))),
        (0, False, list(range(50, 60))),
    ]
    assert gate.calls == 3


def test_blocks_sends_rgb_sample_at_interior_frame():
    from gate.periodic import blocks

    raw = make_frames(25)
    raw[12][:, :, 0] = 10
    raw[12][:, :, 1] = 20
    raw[12][:, :, 2] = 30
    seen = []

    class Gate:
        def decide(self, images):
            image = images[0]
            seen.append(image.mode)
            seen.append(image.getpixel((0, 0)))
            return {"keep": True}

    list(blocks(raw, [], Gate()))
    assert seen == ["RGB", (30, 20, 10)]


def test_short_and_partial_blocks_use_last_frame_once():
    from gate.periodic import blocks

    raw = make_frames(26)
    raw[9][:, :, 0] = 10
    raw[9][:, :, 1] = 20
    raw[9][:, :, 2] = 30
    raw[25][:, :, 0] = 40
    raw[25][:, :, 1] = 50
    raw[25][:, :, 2] = 60
    seen = []

    class Gate:
        def decide(self, images):
            seen.append((images[0].mode, images[0].getpixel((0, 0))))
            return {"keep": True}

    got = list(blocks(raw, [], Gate()))
    assert [[i for i, _ in members] for _, _, members in got] == [
        list(range(25)),
        [25],
    ]
    assert seen == [("RGB", (0, 0, 0)), ("RGB", (60, 50, 40))]

    partial = make_frames(9)
    partial[4][:, :, 0] = 10
    partial[-1][:, :, 1] = 20
    seen = []

    class PartialGate:
        def decide(self, images):
            seen.append((images[0].mode, images[0].getpixel((0, 0))))
            return {"keep": True}

    got = list(blocks(partial, [], PartialGate()))
    assert [[i for i, _ in members] for _, _, members in got] == [list(range(9))]
    assert seen == [("RGB", (0, 20, 0))]


def test_blocks_provided_end_and_auto_cut_split_shots():
    from gate.periodic import blocks

    # Provided end at frame 30, automatic cut at frame 10 inside the first second.
    raw = make_frames(60)
    for frame in raw[10:]:
        frame[:] = 30
    for frame in raw[30:]:
        frame[:] = 60
    gate = EchoGate([False, True, False, True, False])
    got = list(blocks(raw, [30 * 40], gate))

    assert [(shot, keep, [i for i, _ in members]) for shot, keep, members in got] == [
        (0, False, list(range(10))),
        (1, True, list(range(10, 25))),
        (1, False, list(range(25, 30))),
        (2, True, list(range(30, 50))),
        (2, False, list(range(50, 60))),
    ]
    assert gate.calls == 5


def test_blocks_accepts_unsorted_ends_through_shots():
    from gate.periodic import blocks

    raw = make_frames(50)
    gate = EchoGate([True, False, True])
    got = list(blocks(raw, [1000, 400], gate))

    assert [(shot, keep, [i for i, _ in members]) for shot, keep, members in got] == [
        (0, True, list(range(10))),
        (1, False, list(range(10, 25))),
        (2, True, list(range(25, 50))),
    ]
    assert gate.calls == 3


def test_blocks_does_not_split_repeated_motion():
    from gate.periodic import blocks

    raw = [np.full((54, 96, 3), 60 * (i % 2), np.uint8) for i in range(50)]
    gate = EchoGate([True, True])
    got = list(blocks(raw, [], gate))

    assert [(shot, keep, [i for i, _ in members]) for shot, keep, members in got] == [
        (0, True, list(range(25))),
        (0, True, list(range(25, 50))),
    ]
    assert gate.calls == 2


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


def test_segments_cut_starts_new_segment_even_when_both_sides_kept():
    from gate.periodic import segments

    raw = make_frames(50)
    gate = EchoGate([True, True, True])
    got = list(segments(raw, [12 * 40], gate))

    assert [(s, sh) for s, sh, _, _ in got[:12]] == [(0, 0)] * 12
    assert {(s, sh) for s, sh, _, _ in got[12:25]} == {(1, 1)}
    assert [i for _, _, i, _ in got[12:]] == list(range(12, 50))
    assert gate.calls == 3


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

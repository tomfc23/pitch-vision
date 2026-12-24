import bisect
from collections import deque

import cv2

THUMB_SIZE = (96, 54)
MIN_DIFF = 25.0
DOMINANCE = 1.5
FRAME_MS = 40  # 25fps


def _thumb(frame):
    return cv2.resize(frame, THUMB_SIZE, interpolation=cv2.INTER_AREA)


def _auto_cut(i, diffs):
    d = diffs[i]
    if d < MIN_DIFF:
        return False
    # Need both sides of the cut; edge frames never auto-split.
    if any(j not in diffs for j in (i - 2, i - 1, i + 1, i + 2)):
        return False
    window = [diffs[j] for j in range(i - 2, i + 3)]
    if d < max(window):
        return False
    neighbours = [diffs[j] for j in (i - 2, i - 1, i + 1, i + 2)]
    return d >= DOMINANCE * max(neighbours)


def shots(frames, ends_ms=()):
    """Yield (shot_id, index, frame), splitting on hard cuts and manual ends.

    Smooth dissolves are out of scope.
    """
    ends = sorted(ends_ms)
    pending = deque()
    diffs = {}
    prev_thumb = None
    prev_bucket = None
    shot_id = 0
    expected = 0

    def finalize(idx, frame):
        nonlocal prev_bucket, shot_id, expected
        if idx != expected:
            raise ValueError(f"expected frame index {expected}, got {idx}")
        bucket = bisect.bisect_right(ends, idx * FRAME_MS)
        manual = idx > 0 and bucket != prev_bucket
        auto = idx > 0 and _auto_cut(idx, diffs)
        if manual or auto:
            shot_id += 1
        prev_bucket = bucket
        expected += 1
        return shot_id, idx, frame

    k = 0
    for frame in frames:
        pending.append((k, frame))
        thumb = _thumb(frame)
        if prev_thumb is not None:
            diffs[k] = float(cv2.absdiff(prev_thumb, thumb).mean())
        prev_thumb = thumb
        k += 1
        # Two-frame lookahead: frame i is decided once frame i+2 has arrived.
        while pending and pending[0][0] <= k - 3:
            idx, fr = pending.popleft()
            yield finalize(idx, fr)
            cutoff = expected - 2
            for j in [j for j in diffs if j < cutoff]:
                del diffs[j]

    while pending:
        idx, fr = pending.popleft()
        yield finalize(idx, fr)

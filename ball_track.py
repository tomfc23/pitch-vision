"""Conservative offline ball tracking over pipeline rows."""

from collections import deque
import math

MAX_GAP = 5
MAX_SPEED = 35.0


def _observation(row):
    balls = row["balls"]
    if len(balls) != 1:
        return None
    xyxy = balls[0]["xyxy"]
    if len(xyxy) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyxy):
        return None
    x1, y1, x2, y2 = xyxy
    if x2 <= x1 or y2 <= y1:
        return None
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def _with(row, ball_track):
    out = dict(row)
    out["ball_track"] = ball_track
    return out


def track(rows):
    last = None  # (shot, frame, center)
    pending = deque()  # (row, empty)
    for row in rows:
        observed = _observation(row)
        if observed is not None:
            if pending:
                yield from _flush(last, pending, row, observed)
            yield _with(row, {"center": observed, "source": "observed"})
            last = (row["shot"], row["frame"], observed)
        elif row["balls"]:
            # Multiple or invalid detections are an unknown barrier.
            for buffered, _ in pending:
                yield _with(buffered, None)
            pending.clear()
            last = None
            yield _with(row, None)
        elif last is None:
            yield _with(row, None)
        else:
            shot, frame, _ = last
            consecutive = row["shot"] == shot and row["frame"] == frame + len(pending) + 1
            if not consecutive:
                for buffered, _ in pending:
                    yield _with(buffered, None)
                pending.clear()
                last = None
                yield _with(row, None)
            elif len(pending) >= MAX_GAP:
                while pending:
                    buffered, _ = pending.popleft()
                    yield _with(buffered, None)
                last = None
                yield _with(row, None)
            else:
                pending.append((row, True))
    while pending:
        buffered, _ = pending.popleft()
        yield _with(buffered, None)


def _flush(last, pending, row, observed):
    shot, start_frame, start_center = last
    gap = len(pending)
    expected_frame = start_frame + gap + 1
    elapsed = expected_frame - start_frame
    distance = math.dist(start_center, observed)
    valid = (
        1 <= gap <= MAX_GAP
        and row["shot"] == shot
        and row["frame"] == expected_frame
        and distance <= MAX_SPEED * elapsed
    )
    if valid:
        for index, (buffered, _) in enumerate(pending, 1):
            t = index / elapsed
            center = [start_center[k] + (observed[k] - start_center[k]) * t for k in range(2)]
            yield _with(buffered, {"center": center, "source": "interpolated"})
    else:
        for buffered, _ in pending:
            yield _with(buffered, None)
    pending.clear()

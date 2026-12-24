"""Periodic 1-second gate decisions on gate.cuts shots with smoothing."""

from PIL import Image

from gate.cuts import shots


def blocks(frames, ends_ms, gate):
    """Group shots' frames by shot and absolute second with one gate decision each."""
    shot = None
    bucket = None
    members = []

    def decide(items):
        sample = next((frame for index, frame in items if index % 25 == 12), items[-1][1])
        image = Image.fromarray(sample[:, :, ::-1])
        return bool(gate.decide([image])["keep"])

    for frame_shot, index, frame in shots(frames, ends_ms):
        current_bucket = index // 25
        if members and (frame_shot != shot or current_bucket != bucket):
            yield shot, decide(members), members
            members = []
        shot = frame_shot
        bucket = current_bucket
        members.append((index, frame))

    if members:
        yield shot, decide(members), members


def filter_blocks(blocks, smooth=True):
    """Yield all blocks, smoothing interior blocks by their raw same-shot neighbors."""
    iterator = iter(blocks)
    try:
        previous = next(iterator)
    except StopIteration:
        return
    try:
        current = next(iterator)
    except StopIteration:
        yield previous
        return

    yield previous
    while True:
        try:
            following = next(iterator)
        except StopIteration:
            yield current
            return
        output = current
        if smooth and previous[0] == current[0] == following[0]:
            keep = bool(previous[1]) + bool(current[1]) + bool(following[1]) >= 2
            if keep != bool(current[1]):
                output = current[0], keep, current[2]
        yield output
        previous, current = current, following


def segments(frames, ends_ms, gate):
    """Yield (segment_id, shot, index, frame) for kept frames."""
    active_shot = None
    active_id = None
    next_id = 0
    for shot, keep, members in filter_blocks(blocks(frames, ends_ms, gate)):
        if not keep:
            active_shot = None
            continue
        if active_shot != shot:
            active_shot = shot
            active_id = next_id
            next_id += 1
        for index, frame in members:
            yield active_id, shot, index, frame

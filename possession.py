"""Add ball tracks and conservative control estimates to 720p, 25 fps pipeline JSONL."""
import argparse
import json
from pathlib import Path

from ball_track import track
from control import assign


def analyze(rows, output, frames=None):
    counts = dict(processed=0, skipped=None, observed=0, interpolated=0,
                  missing=0, longest_gap=0, unknown=0, teams=[0, 0])
    previous, shot, gap = -1, None, 0
    for row in assign(track(rows)):
        i = row["frame"]
        if type(i) is not int or i <= previous or (frames is not None and i >= frames):
            raise ValueError("Expected increasing frame indices within the video")
        if i != previous + 1 or row["shot"] != shot:
            gap = 0
        previous, shot = i, row["shot"]
        ball, owner = row["ball_track"], row["possession"]
        counts["processed"] += 1
        counts[ball["source"] if ball else "missing"] += 1
        gap = 0 if ball else gap + 1
        counts["longest_gap"] = max(gap, counts["longest_gap"])
        if owner is None:
            counts["unknown"] += 1
        else:
            counts["teams"][owner["team"]] += 1
        print(json.dumps(row, allow_nan=False), file=output)
    if frames is not None:
        counts["skipped"] = frames - counts["processed"]
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, help="Total source frames, including rejected shots")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 0:
        parser.error("--frames must be nonnegative")
    with args.input.open() as source:
        output = args.output.open("x")
        try:
            with output:
                return analyze(map(json.loads, source), output, args.frames)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

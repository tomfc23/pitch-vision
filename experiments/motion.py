"""Compare the fixed broadcast detector and short-range candidate support on uncut clips."""
import argparse
import json
import math
from pathlib import Path


def temporal(frames):
    def supported(i, point, direction):
        for step in (1, 2):
            j = i + step * direction
            if 0 <= j < len(frames):
                if any(math.dist(point[:2], q[:2]) <= 40 * step for q in frames[j]):
                    return True
        return False

    output = []
    for i, candidates in enumerate(frames):
        eligible = [p for p in candidates if p[2] >= .17 or
                    (supported(i, p, -1) and supported(i, p, 1))]
        output.append([max(eligible, key=lambda p: p[2])] if eligible else [])
    return output


def score(truth, predictions):
    visible = absent = unknown = hits = false_positives = gap = longest = 0
    for point, candidates in zip(truth, predictions, strict=True):
        if point is None:
            unknown += 1
            gap = 0
            continue
        hit = False
        if point:
            visible += 1
            hit = any(math.dist(point, p[:2]) <= 10 for p in candidates)
        else:
            absent += 1
        hits += int(hit)
        false_positives += len(candidates) - int(hit)
        gap = gap + 1 if point and not hit else 0
        longest = max(longest, gap)
    return dict(visible=visible, absent=absent, unknown=unknown, hits=hits,
                false_positives=false_positives, longest_miss=longest)


def evaluate(clips, labels):
    totals = {}
    for name, truth in labels.items():
        frames = clips[name]
        baseline = [[p for p in frame if p[2] >= .17] for frame in frames]
        low_top = [sorted(frame, key=lambda p: -p[2])[:1] for frame in frames]
        top = [frame if frame and frame[0][2] >= .17 else [] for frame in low_top]
        for method, preds in [("all_005", frames), ("top1_005", low_top),
                              ("baseline", baseline), ("top1", top),
                              ("temporal", temporal(frames))]:
            values = score(truth, preds)
            total = totals.setdefault(method, {})
            for k, v in values.items():
                prev = total.get(k, 0)
                total[k] = max(prev, v) if k == "longest_miss" else prev + v
    return totals


def validation_windows(labels):
    """Centre validation windows on the start of the timestamp's 40 ms interval."""
    for name, points in labels.items():
        if (len(points) < 5 or len(points) % 2 == 0 or
                points[:2] != [None, None] or points[-2:] != [None, None]):
            raise ValueError("Expected odd length and two unscored context frames on each side")
        yield name, int(name) // 40 - len(points) // 2, len(points)


def extract(video, weights, windows):
    import subprocess
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if model.names != {0: "ball"}:
        raise ValueError("Expected the ball-only checkpoint")
    for name, start, count in windows:
        if start < 0:
            raise ValueError("Window starts before video")
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", f"{start / 25:.3f}", "-i", str(video),
            "-frames:v", str(count), "-an", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
        frames = np.frombuffer(raw, np.uint8).reshape(count, 720, 1280, 3)
        rows = []
        for frame in frames:
            boxes = model.predict(frame, imgsz=1280, conf=.05, verbose=False)[0].boxes
            rows.append([[(x + r) / 2, (y + b) / 2, conf]
                         for x, y, r, b, conf, _ in boxes.data.tolist()])
        yield name, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--video", type=Path)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--events", type=int, nargs="+", help="Original 51-frame pilot (round up)")
    timing.add_argument("--validation", type=Path, help="Validation windows JSON (round down)")
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.video:
        if args.validation:
            windows = validation_windows(json.loads(args.validation.read_text()))
        elif args.events:
            windows = ((str(t), (t + 39) // 40 - 25, 51) for t in args.events)
        else:
            parser.error("Provide --events or --validation")
        with args.candidates.open("x") as out:
            clips = dict(extract(args.video, Path("weights/yolo26s_ball_ftown.pt"), windows))
            json.dump(clips, out)
    elif not args.labels:
        parser.error("Supply --video with --events, or --labels for scoring")
    if args.labels:
        print(json.dumps(evaluate(json.loads(args.candidates.read_text()),
                                  json.loads(args.labels.read_text())), indent=2))

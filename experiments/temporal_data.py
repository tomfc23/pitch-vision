#!/usr/bin/env python3
"""Stage three-frame temporal inputs for live labelled instants of one local MKV."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

HEIGHT, WIDTH = 720, 1280
FRAME_STEP = 0.04
GAP_TOLERANCE = 0.01
MATCH_DIFF = 8.0
CUT_DIFF = 50.0
VIDEO_RE = re.compile(r"^(.+)__(1|2)_720p\.mkv$")
STEM_RE = re.compile(r"^(.*)__h([12])__(\d+)$")


def frame_start_ms(ms):
    """25 fps frame interval start containing the annotated millisecond."""
    return 40 * (ms // 40)


def video_timestamps(video):
    """One packet per picture in the SoccerNet MKVs; sort B-frames into display order."""
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pts_time:stream=r_frame_rate", "-of", "json", str(video)
    ], capture_output=True)
    if probe.returncode or probe.stderr:
        raise ValueError(f"cannot index {video}: {probe.stderr.decode(errors='replace')[:200]}")
    data = json.loads(probe.stdout)
    if not data.get("streams") or data["streams"][0]["r_frame_rate"] != "25/1":
        raise ValueError(f"expected 25 fps video: {video}")
    times = sorted(float(packet["pts_time"]) for packet in data["packets"])
    if not times or len(set(times)) != len(times):
        raise ValueError(f"missing or duplicate timestamps: {video}")
    return times


def read_triplet(video, times, index):
    """Return three consecutive BGR uint8 frames ending at index."""
    if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
        raise ValueError(f"invalid frame index: {index!r}")
    index = int(index)
    if index < 2 or index >= len(times):
        raise ValueError(f"frame index {index} out of range for {len(times)} timestamps")
    if any(not np.isfinite(t) for t in times):
        raise ValueError("timestamps must be finite")
    selected = [float(times[i]) for i in range(index - 2, index + 1)]
    for a, b in zip(selected, selected[1:]):
        if b <= a:
            raise ValueError(f"timestamps are not strictly increasing: {selected}")
        if abs((b - a) - FRAME_STEP) > GAP_TOLERANCE:
            raise ValueError(f"gap: {b - a:.4f}s between frames near index {index}")

    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-seek_timestamp", "1",
               "-ss", f"{selected[0]:.6f}", "-i", str(video), "-map", "0:v:0",
               "-frames:v", "3", "-fps_mode", "passthrough", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "pipe:1"]
    result = subprocess.run(command, capture_output=True)
    expected = 3 * HEIGHT * WIDTH * 3
    if result.returncode != 0:
        raise ValueError(f"ffmpeg failed: {result.stderr.decode(errors='replace')[:200]}")
    if len(result.stdout) != expected:
        raise ValueError(f"partial decode: {len(result.stdout)} of {expected} bytes")
    return np.frombuffer(result.stdout, np.uint8).reshape(3, HEIGHT, WIDTH, 3).copy()


def _is_cut(frames):
    diffs = []
    for a, b in zip(frames, frames[1:]):
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        diffs.append(float(cv2.mean(cv2.absdiff(ga, gb))[0]))
    big, small = max(diffs), min(diffs)
    return big > CUT_DIFF and big > 2 * small + 1


def _read_split_stems(path):
    stems = set()
    prefixes = set()
    for line in Path(path).read_text().splitlines():
        name = Path(line.strip()).name
        if not name.lower().endswith(".jpg"):
            continue
        stem = name[:-4]
        match = STEM_RE.match(stem)
        if match:
            stems.add(stem)
            prefixes.add(match.group(1))
    if not prefixes:
        raise ValueError("Empty or invalid test split")
    return stems, prefixes


def stage_video(video, output, frame_types="local-data/frame-types.json",
                images="local-data/indexed-30/images",
                test_list="local-data/indexed-30/test.txt"):
    video = Path(video)
    match = VIDEO_RE.match(video.name)
    if not match:
        raise ValueError(f"video must be named <prefix>__1_720p.mkv or <prefix>__2_720p.mkv: {video.name}")
    prefix, half = match.groups()
    test_stems, test_prefixes = _read_split_stems(test_list)
    if prefix in test_prefixes:
        raise ValueError(f"test split video not allowed: {prefix}")

    frame_types = json.loads(Path(frame_types).read_text())
    images = Path(images)
    instants = []
    for stem, kind in frame_types.items():
        m = STEM_RE.match(stem)
        if kind == "live" and m and m.group(1) == prefix and m.group(2) == half:
            instants.append((stem, int(m.group(3))))
    instants.sort()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    times = None
    staged, skipped = [], {}
    for stem, ms in instants:
        if stem in test_stems:
            skipped[stem] = "test split"
            continue
        image_path = images / f"{stem}.jpg"
        if not image_path.is_file():
            skipped[stem] = "missing indexed image"
            continue
        if times is None:
            try:
                times = video_timestamps(video)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        index = frame_start_ms(ms) // 40
        try:
            frames = read_triplet(video, times, index)
        except ValueError as exc:
            skipped[stem] = str(exc)
            continue
        if _is_cut(frames):
            skipped[stem] = "camera cut inside triplet"
            continue
        expected = cv2.imread(str(image_path))
        if expected is None or expected.shape != frames[2].shape:
            skipped[stem] = "mismatch with indexed JPEG"
            continue
        diff = float(cv2.mean(cv2.absdiff(frames[2], expected))[0])
        if diff > MATCH_DIFF:
            skipped[stem] = f"mismatch with indexed JPEG (diff {diff:.1f})"
            continue
        np.savez(output / f"{stem}.npz", frames=frames)
        staged.append(stem)
    return {"video": video.name, "staged": staged, "skipped": skipped}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage three-frame .npz inputs for one MKV half.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    return stage_video(args.video, args.output)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=1))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"staging failed: {exc}")

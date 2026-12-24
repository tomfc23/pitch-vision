import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import experiments.temporal_data as temporal_data


def _encode_raw(path, colors, rate=25):
    width, height = 1280, 720
    data = b"".join(np.full((height, width, 3), color, np.uint8).tobytes() for color in colors)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", str(rate), "-i", "pipe:0",
         "-c:v", "ffv1", "-y", str(path)],
        input=data, check=True)


def _encode_mpeg(path, colors):
    width, height = 1280, 720
    data = b"".join(np.full((height, width, 3), color, np.uint8).tobytes() for color in colors)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", "25", "-i", "pipe:0",
         "-c:v", "mpeg4", "-q:v", "2", "-y", str(path)],
        input=data, check=True)


def test_read_triplet_validates_bounds_and_gaps():
    times = [0.0, 0.04, 0.08, 0.12]
    with pytest.raises(ValueError):
        temporal_data.read_triplet("none.mkv", times, 1)
    with pytest.raises(ValueError):
        temporal_data.read_triplet("none.mkv", times, 4)
    with pytest.raises(ValueError):
        temporal_data.read_triplet("none.mkv", [0.0, 0.04, 0.12], 2)
    with pytest.raises(ValueError):
        temporal_data.read_triplet("none.mkv", [0.0, 0.08, 0.04], 2)


def test_read_triplet_decodes_three_consecutive_frames(tmp_path):
    video = tmp_path / "sample__1_720p.mkv"
    colors = [(10 * i, 20 * i, 30 * i) for i in range(6)]
    _encode_raw(video, colors)
    times = temporal_data.video_timestamps(video)
    frames = temporal_data.read_triplet(video, times, 4)
    assert frames.shape == (3, 720, 1280, 3)
    assert frames.dtype == np.uint8
    for frame, expected in zip(frames, colors[2:5]):
        assert np.array_equal(frame, np.full((720, 1280, 3), expected, np.uint8))


def test_read_triplet_command_and_partial_decode(monkeypatch):
    calls = []

    class Result:
        def __init__(self, stdout, returncode=0):
            self.stdout, self.returncode, self.stderr = stdout, returncode, b""

    def fake_run(command, capture_output=False):
        calls.append(command)
        return Result(b"\x00" * (3 * 720 * 1280 * 3))

    monkeypatch.setattr(temporal_data.subprocess, "run", fake_run)
    frames = temporal_data.read_triplet("v.mkv", [0.0, 0.04, 0.08], 2)
    assert frames.shape == (3, 720, 1280, 3)
    command = calls[0]
    assert command[command.index("-seek_timestamp") + 1] == "1"
    assert command[command.index("-fps_mode") + 1] == "passthrough"
    assert command[command.index("-ss") + 1] == "0.000000"

    monkeypatch.setattr(temporal_data.subprocess, "run",
                        lambda command, capture_output=False: Result(b"\x00" * 100))
    with pytest.raises(ValueError):
        temporal_data.read_triplet("v.mkv", [0.0, 0.04, 0.08], 2)
    monkeypatch.setattr(temporal_data.subprocess, "run",
                        lambda command, capture_output=False: Result(b"", 1))
    with pytest.raises(ValueError):
        temporal_data.read_triplet("v.mkv", [0.0, 0.04, 0.08], 2)


def test_stage_video_skips_gaps_cuts_mismatches_and_test_split(tmp_path, monkeypatch):
    root = tmp_path / "local-data"
    images = root / "indexed-30" / "images"
    images.mkdir(parents=True)

    base = (20, 20, 20)
    other = (220, 220, 220)
    good_colors = [base] * 8
    _encode_mpeg(tmp_path / "good__1_720p.mkv", good_colors)
    _encode_mpeg(tmp_path / "cut__1_720p.mkv", [base, base, base, other, other, other, other, other])
    gap_video = tmp_path / "gap__1_720p.mkv"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
         "color=c=0x141414:s=1280x720:r=25:duration=0.4", "-vf", "select=not(eq(n\\,3))",
         "-fps_mode", "passthrough", "-c:v", "mpeg4", "-q:v", "2", "-y", str(gap_video)], check=True)

    stems = {
        "ok": "good__h1__00000160",
        "gap": "gap__h1__00000160",
        "cut": "cut__h1__00000160",
        "bad": "good__h1__00000200",
        "replay": "good__h1__00000240",
        "test": "lettuce__h1__00000080",
    }
    frame_types = {stems["ok"]: "live", stems["gap"]: "live", stems["cut"]: "live",
                   stems["bad"]: "live", stems["replay"]: "replay", stems["test"]: "live"}
    (root / "frame-types.json").write_text(json.dumps(frame_types))

    def jpeg(color):
        img = np.full((720, 1280, 3), color, np.uint8)
        return img

    cv2.imwrite(str(images / f"{stems['ok']}.jpg"), jpeg(base))
    cv2.imwrite(str(images / f"{stems['gap']}.jpg"), jpeg(base))
    cv2.imwrite(str(images / f"{stems['cut']}.jpg"), jpeg(other))
    cv2.imwrite(str(images / f"{stems['bad']}.jpg"), jpeg(other))
    cv2.imwrite(str(images / f"{stems['replay']}.jpg"), jpeg(base))
    cv2.imwrite(str(images / f"{stems['test']}.jpg"), jpeg(base))

    (root / "indexed-30" / "test.txt").write_text("./images/lettuce__h1__00000080.jpg\n")
    _encode_mpeg(tmp_path / "lettuce__1_720p.mkv", [base] * 8)

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    summary = temporal_data.main(["--video", str(tmp_path / "good__1_720p.mkv"),
                                  "--output", str(out)])
    assert summary["staged"] == [stems["ok"]]
    assert (out / f"{stems['ok']}.npz").is_file()
    with np.load(out / f"{stems['ok']}.npz") as data:
        assert data["frames"].shape == (3, 720, 1280, 3)
        assert data["frames"].dtype == np.uint8
    assert len(list(out.iterdir())) == 1

    summary = temporal_data.main(["--video", str(gap_video), "--output", str(out)])
    assert summary["staged"] == []
    assert "gap" in summary["skipped"][stems["gap"]].lower()

    summary = temporal_data.main(["--video", str(tmp_path / "cut__1_720p.mkv"),
                                  "--output", str(out)])
    assert summary["staged"] == []
    assert "cut" in summary["skipped"][stems["cut"]].lower()

    with pytest.raises(ValueError, match="test"):
        temporal_data.main(["--video", str(tmp_path / "lettuce__1_720p.mkv"),
                            "--output", str(out)])
    assert not (out / f"{stems['test']}.npz").exists()
    assert not (out / f"{stems['bad']}.npz").exists()


def test_stage_video_reports_mismatch_and_requires_video_naming(tmp_path, monkeypatch):
    root = tmp_path / "local-data"
    images = root / "indexed-30" / "images"
    images.mkdir(parents=True)
    base = (30, 30, 30)
    _encode_mpeg(tmp_path / "good__2_720p.mkv", [base] * 8)
    stem = "good__h2__00000160"
    (root / "frame-types.json").write_text(json.dumps({stem: "live"}))
    cv2.imwrite(str(images / f"{stem}.jpg"), np.full((720, 1280, 3), (200, 200, 200), np.uint8))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="test.txt"):
        temporal_data.stage_video("good__2_720p.mkv", "out")
    (root / "indexed-30" / "test.txt").write_text("./images/test__h1__00000080.jpg\n")
    summary = temporal_data.main(["--video", str(tmp_path / "good__2_720p.mkv"),
                                  "--output", str(tmp_path / "out")])
    assert summary["staged"] == []
    assert "mismatch" in summary["skipped"][stem].lower()
    with pytest.raises(ValueError):
        temporal_data.main(["--video", str(tmp_path / "good__3_720p.mkv"),
                            "--output", str(tmp_path / "out")])

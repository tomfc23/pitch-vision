#!/usr/bin/env python3
"""Extract 1 fps frames from the 30-match 720p dataset and label every frame from the SoccerNet annotations.

Runs on Kaggle with the video dataset attached (kernel-metadata.json), and creates a second private
dataset holding one zip of JPEGs per match half plus frames.csv (one row per frame).

Frame i of a half is at i seconds: the halves are constant 25 fps and the ffmpeg `fps=1` filter samples
at t = 0, 1, 2, ... Frame labels come from the camera annotations, which is the only per-frame ground
truth SoccerNet ships: `label` (11 shot types, e.g. "Main camera center") and `replay`
("real-time" | "replay"). Action labels (Labels-v2/v3) are single-instant events, so they are not
usable as dense frame labels.
"""

import bisect
import csv
import json
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SLUG = "user092394/soccernet-30-matches-1fps-frames"
INPUT_SLUG = "soccernet-30-matches-720p"
ROOT = Path("/tmp/frames-1fps")
HALF_OF = {"1_720p.mkv": "1", "2_720p.mkv": "2"}
WORKERS = 4


def find_input():
    # mounted under /kaggle/input/datasets/<owner>/<slug> on current Kaggle images, /kaggle/input/<slug> on older ones
    hits = sorted(Path("/kaggle/input").rglob("matches.json"))
    if not hits:
        sys.exit("video dataset not attached: no matches.json under /kaggle/input/*/*")
    return hits[0].parent


def shots(cameras, half):
    """[(position_ms, label, replay)] for one half, sorted; positions restart at 0 each half."""
    rows = [(int(a["position"]), a["label"], a["replay"])
            for a in cameras["annotations"] if a["gameTime"].startswith(half + " -")]
    rows.sort()
    return rows


def label_at(positions, rows, t_seconds):
    """Camera label for the second at t_seconds.

    SoccerNet's camera entry marks the END of the shot it names, not its start: on MUN-ARS
    2015-05-17 half 1 the entry at 50.0s reads 'Close-up player or field referee' and frame 48s is
    the goalkeeper close-up, while the entry at 72.3s reads 'Main camera center' and frame 51s is the
    wide kick-off. So a frame takes the label of the first entry after it, and the tail after the last
    entry stays unlabelled.
    """
    i = bisect.bisect_right(positions, int(t_seconds * 1000))
    if i >= len(rows):
        return "", ""
    return rows[i][1], rows[i][2]


def extract(job):
    src, out = job["video"], job["zip"]
    work = ROOT / "tmp" / Path(out).stem
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src),
                    "-vf", "fps=1", "-q:v", "3", "-start_number", "0", str(work / "%06d.jpg")], check=True)
    frames = sorted(work.iterdir())
    positions = [r[0] for r in job["shots"]]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for i, frame in enumerate(frames):
            angle, replay = label_at(positions, job["shots"], i)
            zf.write(frame, f"{i:06d}.jpg")
            job["rows"].append((i, angle, replay))
    shutil.rmtree(work)
    return job


def main():
    src = find_input()
    manifest = json.loads((src / "matches.json").read_text())
    video_report = {r["game"]: r for r in json.loads((src / "verification.json").read_text())}
    entries = [e for split in manifest["splits"] for e in manifest["splits"][split]]

    ROOT.mkdir(parents=True, exist_ok=True)
    upload = ROOT / "upload"
    upload.mkdir(exist_ok=True)

    jobs = []
    for e in entries:
        cameras = json.loads((src / e["labels"]["Labels-cameras.json"]).read_text())
        for half, flat in zip(HALF_OF, e["halves"]):
            jobs.append({"entry": e, "half": half, "video": src / flat,
                         "zip": upload / f"{e['prefix']}__{Path(half).stem}_frames.zip",  # Kaggle names the folder after the zip
                         "shots": shots(cameras, HALF_OF[half]), "rows": []})

    print(f"extracting 1 fps frames from {len(jobs)} halves with {WORKERS} workers", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        done = list(pool.map(extract, jobs))  # .submit().result() in the loop would serialize it
    print(f"extracted {sum(len(j['rows']) for j in done)} frames", flush=True)

    failures, per_half = [], []
    for j in done:
        n = len(j["rows"])
        expected = video_report.get(j["entry"]["game"], {}).get(Path(j["video"]).name, {}).get("probe")
        row = {"match": j["entry"]["prefix"], "split": j["entry"]["split"], "half": j["half"],
               "frames": n, "zip": j["zip"].name, "unlabeled": sum(1 for r in j["rows"] if not r[1])}
        if expected:
            row["video_seconds"] = round(expected[2])
            if abs(n - expected[2]) > 2:
                failures.append(f"{j['zip'].name}: {n} frames vs {expected[2]:.0f}s of video")
        if not n:
            failures.append(f"{j['zip'].name}: no frames extracted")
        per_half.append(row)

    with open(upload / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["match", "split", "league", "season", "half", "dir", "frame", "second",
                    "camera_angle", "replay"])
        for j in done:
            e = j["entry"]
            for i, angle, replay in j["rows"]:
                w.writerow([e["prefix"], e["split"], e["league"], e["season"], j["half"],
                            j["zip"].stem, i, i, angle, replay])

    angles, replays = {}, {}
    for j in done:
        for _, angle, replay in j["rows"]:
            angles[angle] = angles.get(angle, 0) + 1
            replays[replay] = replays.get(replay, 0) + 1
    summary = {"halves": per_half, "camera_angle_counts": dict(sorted(angles.items(), key=lambda kv: -kv[1])),
               "replay_counts": replays}
    (upload / "verification.json").write_text(json.dumps(summary, indent=1) + "\n")
    (upload / "matches.json").write_text((src / "matches.json").read_text())
    print(json.dumps({"frames": sum(len(j["rows"]) for j in done), "camera_angles": angles,
                      "replay": replays}, indent=1), flush=True)
    if failures:
        sys.exit("frame extraction failed:\n  " + "\n  ".join(failures[:20]))

    json.dump({"title": "soccernet 30 matches 1fps frames", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(upload / "dataset-metadata.json", "w"), indent=1)

    assert not [p for p in upload.iterdir() if p.is_dir()], \
        "a folder here gets silently skipped by the Kaggle CLI; keep the upload flat"

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    # the image ships kaggle 2.0.2, which rejects that token with a 403
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    existing = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if existing.returncode == 0 else "create"
    extra = ["-m", "30 matches, 1 fps 720p frames labelled with camera angle + replay"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

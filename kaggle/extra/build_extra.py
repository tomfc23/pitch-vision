#!/usr/bin/env python3
"""Fetch 30 extra SoccerNet matches and turn them into 1 fps frames + corrected labels, on Kaggle only.

Nothing touches local disk: the 720p videos (~57 GB) are downloaded into /tmp, decoded to 1 fps JPEGs,
zipped per half, and only the frames and labels are published as a private dataset. This set is
disjoint from the 30 matches the tracking gate was trained on, so it is a real calibration set.

Reuses the extraction and label-mapping logic from kaggle/frames/extract_frames.py, including the
corrected rule (a SoccerNet camera entry marks the END of the shot it names).

    python build_extra.py     # on Kaggle; needs HF_TOKEN written into the script before pushing
"""

import argparse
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

HF_VIDEOS = "SoccerNet/SoccerNet_raw_HQ"
HF_LABELS = "SoccerNet/SN-Labels"
SLUG = "user092394/soccernet-extra-30-1fps"
LABEL_FILES = ("Labels-v2.json", "Labels-v3.json", "Labels-cameras.json")
HALVES = ("1_720p.mkv", "2_720p.mkv")
WORKERS = 4
STAGE = Path("/tmp/extra30")
HALF_OF = {"1_720p.mkv": "1", "2_720p.mkv": "2"}

MATCHES = [
        "england_epl/2015-2016/2015-08-23 - 15-30 West Brom 2 - 3 Chelsea",
        "england_epl/2015-2016/2015-08-29 - 17-00 Chelsea 1 - 2 Crystal Palace",
        "england_epl/2015-2016/2015-11-29 - 15-00 Tottenham 0 - 0 Chelsea",
        "england_epl/2015-2016/2016-04-09 - 19-30 Manchester City 2 - 1 West Brom",
        "england_epl/2016-2017/2016-10-29 - 17-00 Tottenham 1 - 1 Leicester",
        "england_epl/2016-2017/2017-01-02 - 18-00 Sunderland 2 - 2 Liverpool",
        "europe_uefa-champions-league/2014-2015/2014-12-09 - 22-45 Dortmund 1 - 1 Anderlecht",
        "europe_uefa-champions-league/2014-2015/2015-03-18 - 22-45 Dortmund 0 - 3 Juventus",
        "europe_uefa-champions-league/2014-2015/2015-04-15 - 21-45 FC Porto 3 - 1 Bayern Munich",
        "europe_uefa-champions-league/2015-2016/2015-09-16 - 21-45 AS Roma 1 - 1 Barcelona",
        "europe_uefa-champions-league/2015-2016/2015-11-04 - 22-45 Lyon 0 - 2 Zenit Petersburg",
        "europe_uefa-champions-league/2016-2017/2016-09-13 - 21-45 Barcelona 7 - 0 Celtic",
        "france_ligue-1/2014-2015/2015-04-05 - 22-00 Marseille 2 - 3 Paris SG",
        "france_ligue-1/2016-2017/2016-11-27 - 22-45 Lyon 1 - 2 Paris SG",
        "france_ligue-1/2016-2017/2017-05-06 - 18-00 Paris SG 5 - 0 Bastia",
        "germany_bundesliga/2015-2016/2015-08-29 - 19-30 Bayern Munich 3 - 0 Bayer Leverkusen",
        "germany_bundesliga/2015-2016/2015-12-12 - 17-30 Bayern Munich 2 - 0 Ingolstadt",
        "germany_bundesliga/2016-2017/2016-12-10 - 17-30 FC Koln 1 - 1 Dortmund",
        "italy_serie-a/2014-2015/2015-05-03 - 21-45 Napoli 3 - 0 AC Milan",
        "italy_serie-a/2016-2017/2016-09-16 - 21-45 Sampdoria 0 - 1 AC Milan",
        "italy_serie-a/2016-2017/2016-11-20 - 17-00 Atalanta 2 - 1 AS Roma",
        "italy_serie-a/2016-2017/2016-11-20 - 22-45 AC Milan 2 - 2 Inter",
        "italy_serie-a/2016-2017/2017-02-19 - 20-00 AS Roma 4 - 1 Torino",
        "italy_serie-a/2016-2017/2017-05-14 - 21-45 AS Roma 3 - 1 Juventus",
        "spain_laliga/2015-2016/2015-09-23 - 22-00 Ath Bilbao 1 - 2 Real Madrid",
        "spain_laliga/2015-2016/2016-03-02 - 23-00 Levante 1 - 3 Real Madrid",
        "spain_laliga/2015-2016/2016-03-13 - 22-30 Las Palmas 1 - 2 Real Madrid",
        "spain_laliga/2016-2017/2016-10-15 - 21-45 Betis 1 - 6 Real Madrid",
        "spain_laliga/2016-2017/2017-01-29 - 14-00 Betis 1 - 1 Barcelona",
        "spain_laliga/2016-2017/2017-04-02 - 21-45 Granada CF 1 - 4 Barcelona",
]


def prefix_of(game):
    league, season, name = game.split("/")
    return f"{league}__{season}__{name.replace(' ', '_')}"


def hf_download(repo, revision, include, local_dir):
    cmd = ["hf", "download", repo, "--repo-type", "dataset", "--revision", revision,
           "--local-dir", local_dir]
    for pattern in include:
        cmd += ["--include", pattern]
    print("+", " ".join(cmd[:6]), f"... ({len(include)} patterns)", flush=True)
    subprocess.run(cmd, check=True)


def shots(cameras, half):
    rows = [(int(a["position"]), a["label"], a["replay"])
            for a in cameras["annotations"] if a["gameTime"].startswith(half + " -")]
    rows.sort()
    return rows


def label_at(positions, rows, second):
    """First annotation after `second`: SoccerNet marks the end of the shot it names."""
    i = bisect.bisect_right(positions, int(second) * 1000)
    if i >= len(rows):
        return "", ""
    return rows[i][1], rows[i][2]


def extract(job):
    work = STAGE / "tmp" / (job["prefix"] + "-" + job["half"])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(job["video"]),
                    "-vf", "fps=1", "-q:v", "3", "-start_number", "0", str(work / "%06d.jpg")], check=True)
    frames = sorted(work.iterdir())
    positions = [r[0] for r in job["shots"]]
    job["rows"] = []
    with zipfile.ZipFile(job["zip"], "w", zipfile.ZIP_STORED) as zf:
        for i, frame in enumerate(frames):
            angle, replay = label_at(positions, job["shots"], i)
            zf.write(frame, f"{i:06d}.jpg")
            job["rows"].append((i, angle, replay))
    shutil.rmtree(work)
    return job


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    return info["streams"][0]["width"], info["streams"][0]["height"], float(info["format"]["duration"])


def main():
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN missing: the 720p videos are gated on Hugging Face")
    upload = STAGE / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    videos = [f"{g}/{h}" for g in MATCHES for h in HALVES]
    labels = [f"{g}/{n}" for g in MATCHES for n in LABEL_FILES]

    hf_download(HF_VIDEOS, "videos-720p", videos, str(STAGE / "videos"))
    hf_download(HF_LABELS, "main", labels, str(STAGE / "labels"))

    jobs, durations, failures = [], {}, []
    for game in MATCHES:
        prefix = prefix_of(game)
        cameras = json.loads((STAGE / "labels" / game / "Labels-cameras.json").read_text())
        for half in HALVES:
            video = STAGE / "videos" / game / half
            if not video.is_file():
                failures.append(f"missing video {video}")
                continue
            width, height, duration = probe(video)
            if (width, height) != (1280, 720):
                failures.append(f"{video} is {width}x{height}")
            durations[f"{prefix}__{Path(half).stem}"] = duration
            jobs.append({"game": game, "prefix": f"{prefix}__{Path(half).stem}", "half": half,
                         "video": video, "zip": upload / f"{prefix}__{Path(half).stem}_frames.zip",
                         "shots": shots(cameras, HALF_OF[half]), "rows": []})
    if failures:
        sys.exit("pre-flight failed:\n  " + "\n  ".join(failures[:20]))

    print(f"extracting 1 fps frames from {len(jobs)} halves with {WORKERS} workers", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        done = list(pool.map(extract, jobs))
    print(f"extracted {sum(len(j['rows']) for j in done)} frames", flush=True)

    bad = [f"{j['prefix']}: {len(j['rows'])} frames vs {durations[j['prefix']]:.0f}s"
           for j in done if abs(len(j["rows"]) - durations[j["prefix"]]) > 2]
    if bad:
        sys.exit("frame count mismatch:\n  " + "\n  ".join(bad[:20]))

    with (upload / "frames_labels.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "split", "league", "season", "half", "dir", "frame", "second",
                         "camera_angle", "replay"])
        for j in done:
            league, season, _ = j["game"].split("/")
            for i, angle, replay in j["rows"]:
                writer.writerow([j["prefix"].rsplit("__", 1)[0], "calibration", league, season, j["half"],
                                 j["prefix"] + "_frames", i, i, angle, replay])

    matches = {prefix_of(g): {"game": g} for g in MATCHES}
    (upload / "matches.json").write_text(json.dumps({"matches": matches}, indent=1) + "\n")
    summary = {"matches": len(MATCHES), "halves": len(done), "frames": sum(len(j["rows"]) for j in done),
               "purpose": "calibration set for the tracking gate; disjoint from the 30 training matches"}
    (upload / "verification.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)

    json.dump({"title": "soccernet extra 30 matches 1fps", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(upload / "dataset-metadata.json", "w"), indent=1)
    assert not [p for p in upload.iterdir() if p.is_dir()], "folders are skipped by the Kaggle CLI"

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "extra 30 matches"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

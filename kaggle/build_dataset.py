#!/usr/bin/env python3
"""Build the private Kaggle dataset: 30 SoccerNet 720p matches + camera/replay labels + match-level split.

Runs on Kaggle (see kernel-metadata.json). Requires HF_TOKEN with NDA-approved access to
SoccerNet/SoccerNet_raw_HQ (the 720p videos are gated there; the legacy EXRCS/ownCloud
password access is retired).

    python build_dataset.py                # download 30 matches (~57 GB), verify, create private dataset
    python build_dataset.py --manifest-only  # only regenerate ../splits/matches.json

Staging goes to /tmp because /kaggle/working is capped at ~20 GB. Files are hardlinked into a flat
upload directory: the Kaggle CLI skips subdirectories ("Skipping folder: videos") unless it is told
to archive them, so the dataset holds flat files only and training code reads them directly.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HF_VIDEOS = "SoccerNet/SoccerNet_raw_HQ"
HF_LABELS = "SoccerNet/SN-Labels"
SLUG = "user092394/soccernet-30-matches-720p"
LABEL_FILES = ("Labels-v2.json", "Labels-v3.json", "Labels-cameras.json")
HALVES = ("1_720p.mkv", "2_720p.mkv")

# 20/5/5 matches, each drawn from SoccerNet's own train/valid/test split so the split stays
# comparable to the official benchmark. Only matches that ship Labels-v3 (replays) are used.
MATCHES = {
    "train": [
        "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley",
        "england_epl/2015-2016/2015-12-05 - 20-30 Chelsea 0 - 1 Bournemouth",
        "england_epl/2016-2017/2016-09-16 - 22-00 Chelsea 1 - 2 Liverpool",
        "england_epl/2016-2017/2016-12-27 - 20-15 Liverpool 4 - 1 Stoke City",
        "europe_uefa-champions-league/2014-2015/2014-12-09 - 22-45 Liverpool 1 - 1 Basel",
        "europe_uefa-champions-league/2014-2015/2015-05-06 - 21-45 Barcelona 3 - 0 Bayern Munich",
        "europe_uefa-champions-league/2015-2016/2015-11-03 - 22-45 B. Monchengladbach 1 - 1 Juventus",
        "europe_uefa-champions-league/2015-2016/2015-11-25 - 22-45 Malmo FF 0 - 5 Paris SG",
        "france_ligue-1/2015-2016/2015-09-26 - 18-30 Nantes 1 - 4 Paris SG",
        "france_ligue-1/2016-2017/2017-02-10 - 22-45 Bordeaux 0 - 3 Paris SG",
        "germany_bundesliga/2014-2015/2015-05-16 - 16-30 Wolfsburg 2 - 1 Dortmund",
        "germany_bundesliga/2016-2017/2016-10-14 - 21-30 Dortmund 1 - 1 Hertha Berlin",
        "italy_serie-a/2014-2015/2015-04-26 - 16-00 Torino 2 - 1 Juventus",
        "italy_serie-a/2016-2017/2016-10-23 - 16-00 Crotone 1 - 2 Napoli",
        "italy_serie-a/2016-2017/2017-01-15 - 17-00 Napoli 3 - 1 Pescara",
        "italy_serie-a/2016-2017/2017-04-24 - 21-45 Pescara 1 - 4 AS Roma",
        "spain_laliga/2015-2016/2015-09-12 - 17-00 Espanyol 0 - 6 Real Madrid",
        "spain_laliga/2015-2016/2016-04-20 - 23-00 Real Madrid 3 - 0 Villarreal",
        "spain_laliga/2016-2017/2016-11-19 - 22-45 Atl. Madrid 0 - 3 Real Madrid",
        "spain_laliga/2016-2017/2017-03-04 - 22-45 Barcelona 5 - 0 Celta Vigo",
    ],
    "val": [
        "england_epl/2014-2015/2015-04-11 - 19-30 Burnley 0 - 1 Arsenal",
        "england_epl/2015-2016/2016-02-27 - 18-00 Southampton 1 - 2 Chelsea",
        "europe_uefa-champions-league/2014-2015/2014-11-04 - 22-45 Real Madrid 1 - 0 Liverpool",
        "europe_uefa-champions-league/2015-2016/2015-09-16 - 21-45 Chelsea 4 - 0 Maccabi Tel Aviv",
        "europe_uefa-champions-league/2016-2017/2016-10-19 - 21-45 Paris SG 3 - 0 Basel",
    ],
    "test": [
        "england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal",
        "europe_uefa-champions-league/2014-2015/2015-03-10 - 22-45 Real Madrid 3 - 4 Schalke",
        "france_ligue-1/2016-2017/2016-11-30 - 23-00 Paris SG 2 - 0 Angers",
        "italy_serie-a/2015-2016/2015-09-27 - 21-45 Inter 1 - 4 Fiorentina",
        "spain_laliga/2014-2015/2015-05-09 - 19-00 Barcelona 2 - 0 Real Sociedad",
    ],
}


def manifest():
    games = [(split, game) for split, list_ in MATCHES.items() for game in list_]
    assert len(games) == 30, len(games)
    assert len({game for _, game in games}) == 30, "duplicate match across splits"
    return {
        "source": {"videos": f"hf://datasets/{HF_VIDEOS}@videos-720p", "labels": f"hf://datasets/{HF_LABELS}@main"},
        "splits": {split: [entry(split, game) for s, game in games if s == split] for split in MATCHES},
    }


def entry(split, game):
    league, season, name = game.split("/")
    prefix = f"{league}__{season}__{name.replace(' ', '_')}"
    return {
        "game": game,
        "split": split,
        "league": league,
        "season": season,
        "prefix": prefix,
        "halves": [f"{prefix}__{h}" for h in HALVES],
        "labels": {f: f"{prefix}__{f}" for f in LABEL_FILES},
    }


def hf_download(repo, revision, include, local_dir):
    cmd = ["hf", "download", repo, "--repo-type", "dataset", "--revision", revision,
           "--local-dir", local_dir]
    for pattern in include:
        cmd += ["--include", pattern]
    print("+", " ".join(cmd[:6]), f"... ({len(include)} patterns)", flush=True)
    subprocess.run(cmd, check=True)


def missing(stage, rel_paths):
    return [p for p in rel_paths if not (stage / p).is_file()]


def flatten(stage, upload, entries):
    """Hardlink the nested Hugging Face layout into the flat dataset root."""
    upload.mkdir(parents=True, exist_ok=True)
    for e in entries:
        for half, flat in zip(HALVES, e["halves"]):
            os.link(stage / "videos" / e["game"] / half, upload / flat)
        for name, flat in e["labels"].items():
            os.link(stage / "labels" / e["game"] / name, upload / flat)


def probe(path):
    """(width, height, duration_s) — None when ffprobe is unavailable."""
    if not shutil.which("ffprobe"):
        return None
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"ffprobe failed on {path}: {out.stderr.strip()[:200]}")
    info = json.loads(out.stdout)
    stream = info["streams"][0]
    return stream["width"], stream["height"], float(info["format"]["duration"])


def verify(upload, entries):
    """Every half must exist, decode as 1280x720, and every label file must parse."""
    report, failures = [], []
    for e in entries:
        row = {"game": e["game"], "split": e["split"]}
        for flat in e["halves"]:
            path = upload / flat
            if not path.is_file():
                failures.append(f"missing {flat}")
                continue
            size = path.stat().st_size
            meta = probe(path)
            row[flat] = {"bytes": size, "probe": meta}
            if size < 100e6:
                failures.append(f"suspiciously small {flat} ({size / 1e6:.0f} MB)")
            if meta and meta[:2] != (1280, 720):
                failures.append(f"{flat} is {meta[0]}x{meta[1]}, expected 1280x720")
        for name, flat in e["labels"].items():
            try:
                row[flat] = summarise(name, json.loads((upload / flat).read_text()))
            except Exception as exc:
                failures.append(f"{flat}: {exc}")
        report.append(row)
    return report, failures


def summarise(name, data):
    if name == "Labels-cameras.json":
        shots = data["annotations"]
        return {"shots": len(shots),
                "camera_angles": sorted({s["label"] for s in shots}),
                "replay_shots": sum(s["replay"] == "replay" for s in shots)}
    if name == "Labels-v3.json":
        return {"actions": len(data["actions"]), "replays": len(data["replays"])}
    return {"actions": len(data["annotations"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--root", default="/tmp/soccernet-30")
    args = ap.parse_args()

    manifest_path = Path(__file__).resolve().parent.parent / "splits" / "matches.json"
    if args.manifest_only:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest(), indent=1) + "\n")
        print(f"wrote {manifest_path} ({sum(len(v) for v in MATCHES.values())} matches)")
        return

    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN missing: the 720p videos are gated on Hugging Face (NDA approval required)")

    stage, upload = Path(args.root), Path(args.root + "-upload")
    m = manifest()
    entries = [e for split in MATCHES for e in m["splits"][split]]
    videos = [f"{e['game']}/{half}" for e in entries for half in HALVES]
    labels = [f"{e['game']}/{name}" for e in entries for name in LABEL_FILES]

    for attempt in (1, 2):
        todo = missing(stage, [f"videos/{p}" for p in videos])
        if not todo:
            break
        print(f"video download attempt {attempt}: {len(todo)} files missing", flush=True)
        hf_download(HF_VIDEOS, "videos-720p", videos, str(stage / "videos"))
    hf_download(HF_LABELS, "main", labels, str(stage / "labels"))

    flatten(stage, upload, entries)
    report, failures = verify(upload, entries)
    if failures:
        sys.exit("verification failed:\n  " + "\n  ".join(failures[:40]))

    (upload / "matches.json").write_text(json.dumps(manifest(), indent=1) + "\n")
    (upload / "verification.json").write_text(json.dumps(report, indent=1) + "\n")
    total = sum(v["bytes"] for r in report for k, v in r.items() if k.endswith(".mkv"))
    print(f"verified 30 matches, {total / 1e9:.1f} GB of 720p video, {len(report)} manifest rows", flush=True)

    json.dump({"title": "soccernet 30 matches 720p", "id": SLUG,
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
    # `datasets create` is private unless --public is passed
    extra = ["-m", "30 SoccerNet 720p matches + camera/replay labels + match split"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

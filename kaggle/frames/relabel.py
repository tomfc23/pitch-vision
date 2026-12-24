#!/usr/bin/env python3
"""Rebuild the 1 fps frame labels with the corrected camera-shot mapping.

The first frames dataset labelled each frame with the last camera annotation at or before it, which is
off by one shot: SoccerNet's entry marks the END of the shot it names (verified against frames 48s and
51s of MUN-ARS 2015-05-17 half 1, see label_at in extract_frames.py). Every label in that dataset's
frames.csv belongs to the previous shot, which is why two independent VLMs disagreed with them.

This recomputes labels for the frames that already exist — no video decode, no re-extraction — and
publishes them as their own private dataset, so the 16 GB of frames are never re-uploaded.

    python relabel.py     # on Kaggle, frames + video datasets attached
"""

import bisect
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

SLUG = "user092394/soccernet-30-matches-1fps-labels"
ROOT = Path("/tmp/relabel")


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def label_at(positions, rows, second):
    """First annotation after `second` (SoccerNet marks the end of the shot it names)."""
    i = bisect.bisect_right(positions, int(second) * 1000)
    if i >= len(rows):
        return "", ""
    return rows[i][1], rows[i][2]


def main():
    frames_dir = find("frames.csv").parent
    manifest = json.loads((frames_dir / "matches.json").read_text()) if (frames_dir / "matches.json").exists() \
        else json.loads(find("matches.json").read_text())
    videos = find("*Labels-cameras.json").parent  # video dataset root (its labels sit flat)

    entries = {e["game"]: e for split in manifest["splits"] for e in manifest["splits"][split]}
    rows = list(csv.DictReader((frames_dir / "frames.csv").open()))
    print(f"{len(rows)} frame rows in the old labels", flush=True)

    shots = {}
    for game, entry in entries.items():
        cameras = json.loads((videos / entry["labels"]["Labels-cameras.json"]).read_text())
        for half in ("1", "2"):
            pairs = sorted((int(a["position"]), a["label"], a["replay"])
                           for a in cameras["annotations"] if a["gameTime"].startswith(half + " -"))
            shots[(entry["prefix"], half)] = ([p for p, _, _ in pairs], pairs)

    out_rows, changes, angles, replays = [], 0, Counter(), Counter()
    for row in rows:
        half = row["half"][0]
        positions, pairs = shots[(row["match"], half)]
        angle, replay = label_at(positions, pairs, row["second"])
        changes += int(angle != row["camera_angle"])
        angles[angle] += 1
        replays[replay] += 1
        out_rows.append({
            "match": row["match"], "split": row["split"], "league": row["league"],
            "season": row["season"], "half": row["half"],
            "dir": row["dir"] if "dir" in row else row["zip"].removesuffix(".zip"),
            "frame": row["frame"], "second": row["second"],
            "camera_angle": angle, "replay": replay,
            "old_camera_angle": row["camera_angle"], "old_replay": row["replay"],
        })

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(out_rows[0])
    with (out_dir / "frames_labels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "rows": len(out_rows),
        "labels_changed": changes,
        "share_changed": round(changes / max(1, len(out_rows)), 3),
        "camera_angle_counts": dict(angles.most_common()),
        "replay_counts": dict(replays.most_common()),
        "unlabeled": angles[""],
        "convention": "frame takes the label of the first camera annotation after its second; "
                      "SoccerNet marks the end of the shot it names",
        "evidence": ["MUN-ARS 2015-05-17 H1: annotation 50.0s 'Close-up player or field referee' -> "
                     "frame 48s is the goalkeeper close-up",
                     "same half: annotation 72.3s 'Main camera center' -> frame 51s is the wide kick-off"],
    }
    (out_dir / "relabel_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / "matches.json").write_text((frames_dir / "matches.json").read_text())
    print(json.dumps({k: v for k, v in summary.items() if k != "camera_angle_counts"}, indent=1), flush=True)
    print("new angle counts:", dict(angles.most_common()), flush=True)

    json.dump({"title": "soccernet 30 matches 1fps labels", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}],
               "description": "Corrected camera-angle/replay labels for the soccernet-30-matches-1fps-frames "
                              "dataset (its own frames.csv is off by one shot). Join on match+half+frame."},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "corrected camera-shot mapping"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

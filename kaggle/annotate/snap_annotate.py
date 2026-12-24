#!/usr/bin/env python3
"""Annotate ~2,000 diverse frames with SubQ Snap, and score Snap against the SoccerNet labels.

Two frame pools, both deterministic (seed 0):
  * unlabeled frames — the 5,676 frames before each half's first camera annotation, 20 per half;
  * labeled frames  — up to 62 per camera-angle class, so rare shots (Spider camera, Inside the goal,
    Goal line technology) are represented and Snap can be scored against ground truth.

Each frame gets one Decisions API call carrying two choice questions (coarse 4-way and the 13 SoccerNet
shot types) plus a replay noul, so a frame costs one request. Results and per-class scores are uploaded
as a private dataset.

    python snap_annotate.py     # on Kaggle, frames + secrets datasets attached
"""

import base64
import csv
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SLUG = "user092394/soccernet-30-snap-annotations"
API = "https://api.subq.ai/v1/systemone"
MODEL = "subq-snap-1.3"
WORKERS = 12
PER_HALF_UNLABELED = 26
PER_CLASS_LABELED = 66
ROOT = Path("/tmp/snap")

SNAP_ANGLES = {  # SoccerNet camera label -> criteria text
    "Main camera center": "Wide main-camera shot on the halfway line, the usual tactical view",
    "Main camera left": "Wide main-camera shot panned so the action sits left of frame centre",
    "Main camera right": "Wide main-camera shot panned so the action sits right of frame centre",
    "Main behind the goal": "Wide camera behind one goal, play moving towards or away from it",
    "Close-up player or field referee": "Close-up of one player, two players duelling, or the referee",
    "Close-up side staff": "Close-up of the bench, manager, substitutes or touchline staff",
    "Close-up behind the goal": "Close-up shot from behind the goal",
    "Close-up corner": "Close-up from the corner-flag area",
    "Spider camera": "High cable / spidercam view looking down at the pitch",
    "Public": "Crowd, stadium exterior or city shot, no player in focus",
    "Goal line technology camera": "Camera used for goal-line technology, tight on the goal line",
    "Inside the goal": "Camera inside the goal net looking out",
    "Other": "None of the above",
}
COARSE = {
    "wide_pitch": "Wide or tactical view where many players and a lot of pitch are visible",
    "close_up_person": "Close-up where one or two people fill most of the frame",
    "crowd_or_stadium": "Crowd, stadium, bench, tunnel or city view rather than play",
    "other": "None of these clearly",
}


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def pick(rows):
    """Deterministic diverse sample: even spread per half for unlabeled, even spread per class for labeled."""
    rng = random.Random(0)
    by_half, by_class = defaultdict(list), defaultdict(list)
    for row in rows:
        row["dir"] = row.get("dir") or row["zip"].removesuffix(".zip")
        if row["camera_angle"]:
            by_class[row["camera_angle"]].append(row)
        else:
            by_half[(row["match"], row["half"])].append(row)

    chosen = []
    for rows_in_half in by_half.values():
        rows_in_half.sort(key=lambda r: int(r["frame"]))
        step = max(1, len(rows_in_half) // PER_HALF_UNLABELED)
        chosen += [rows_in_half[i] for i in range(0, len(rows_in_half), step)][:PER_HALF_UNLABELED]
    for label, rows_in_class in sorted(by_class.items()):
        rows_in_class.sort(key=lambda r: (r["match"], int(r["frame"])))
        step = max(1, len(rows_in_class) // PER_CLASS_LABELED)
        chosen += [rows_in_class[i] for i in range(0, len(rows_in_class), step)][:PER_CLASS_LABELED]
    rng.shuffle(chosen)  # spread the two pools across workers
    return chosen


def ask(key, frame_path, meta):
    body = {
        "model": MODEL,
        "state": {"source": "One still frame sampled at 1 fps from a football (soccer) TV broadcast.",
                  "context": f"match {meta['league']} {meta['season']}, half {meta['half'][0]}, second {meta['second']}"},
        "images": [{"mediaType": "image/jpeg", "base64": base64.b64encode(frame_path.read_bytes()).decode()}],
        "questions": {
            "shot": {"type": "choice",
                     "instructions": "Which camera shot is this frame? Judge the framing, not the action.",
                     "criteria": SNAP_ANGLES},
            "framing": {"type": "choice",
                        "instructions": "Roughly how much of the frame is pitch vs people?",
                        "criteria": COARSE},
            "is_replay": {"type": "noul",
                          "instructions": "Does this frame look like replay footage (slow motion, replay wipe, "
                                          "graphic overlay) rather than live action?"},
        },
    }
    payload = json.dumps(body).encode()
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(API, data=payload, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            last = f"{exc.code} {exc.read()[:200]!r}"
            if exc.code == 429 or exc.code >= 500:
                time.sleep(2 ** attempt)
                continue
            break
        except Exception as exc:  # timeouts, resets
            last = repr(exc)
            time.sleep(2 ** attempt)
    return {"error": last}


def main():
    key = json.loads(find("env.json").read_text())[os.environ.get("SECRET_NAME", "SUBQ_API_KEY")]
    frames_dir = find("frames.csv").parent
    rows = list(csv.DictReader((frames_dir / "frames.csv").open()))
    chosen = pick(rows)
    print(f"{len(chosen)} frames chosen: "
          f"{sum(1 for r in chosen if not r['camera_angle'])} unlabeled, "
          f"{sum(1 for r in chosen if r['camera_angle'])} labeled", flush=True)

    def work(row):
        started = time.time()
        result = ask(key, frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg", row)
        return row, result, round(time.time() - started, 2)

    with ThreadPoolExecutor(WORKERS) as pool:
        done = list(pool.map(work, chosen))
    errors = [r for _, r, _ in done if "error" in r]
    print(f"{len(done) - len(errors)} answered, {len(errors)} errors", flush=True)
    if errors:
        print("first errors:", errors[:2], flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["match", "split", "league", "season", "half", "frame", "second",
              "truth_angle", "truth_replay", "snap_angle", "snap_angle_conf", "snap_angle_p_truth",
              "snap_framing", "snap_framing_conf", "snap_replay_p", "latency_s", "tokens_in", "raw"]
    with (out_dir / "snap_annotations.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row, result, latency in done:
            answers = result.get("answers", {})
            angle = answers.get("shot", {})
            framing = answers.get("framing", {})
            probs = angle.get("probabilities") or angle.get("choice_probabilities") or {}
            writer.writerow({
                "match": row["match"], "split": row["split"], "league": row["league"],
                "season": row["season"], "half": row["half"], "frame": row["frame"],
                "second": row["second"], "truth_angle": row["camera_angle"],
                "truth_replay": row["replay"], "snap_angle": angle.get("choice", ""),
                "snap_angle_conf": round(angle.get("confidence", 0), 4),
                "snap_angle_p_truth": round(probs.get(row["camera_angle"], 0), 4) if row["camera_angle"] else "",
                "snap_framing": framing.get("choice", ""),
                "snap_framing_conf": round(framing.get("confidence", 0), 4),
                "snap_replay_p": round(answers.get("is_replay", {}).get("noul", -1), 4),
                "latency_s": latency, "tokens_in": result.get("usage", {}).get("input_tokens", ""),
                "raw": json.dumps(result)[:2000],
            })

    scored = [(r, res) for r, res, _ in done if r["camera_angle"] and "answers" in res]
    angle_hits = sum(1 for r, res in scored if res["answers"]["shot"].get("choice") == r["camera_angle"])
    coarse_truth = {"Main camera center": "wide_pitch", "Main camera left": "wide_pitch",
                    "Main camera right": "wide_pitch", "Main behind the goal": "wide_pitch",
                    "Spider camera": "wide_pitch", "Goal line technology camera": "wide_pitch",
                    "Close-up player or field referee": "close_up_person",
                    "Close-up side staff": "crowd_or_stadium",
                    "Close-up behind the goal": "close_up_person",
                    "Close-up corner": "close_up_person",
                    "Inside the goal": "other", "Public": "crowd_or_stadium", "Other": "other"}
    coarse_hits = sum(1 for r, res in scored
                      if res["answers"]["framing"].get("choice") == coarse_truth.get(r["camera_angle"]))
    replay_pairs = [(r, res) for r, res in scored if r["replay"] in ("real-time", "replay")]
    replay_hits = sum(1 for r, res in replay_pairs
                      if (res["answers"]["is_replay"]["noul"] >= 0.5) == (r["replay"] == "replay"))
    per_class = defaultdict(lambda: [0, 0])
    for r, res in scored:
        hits = per_class[r["camera_angle"]]
        hits[1] += 1
        hits[0] += int(res["answers"]["shot"].get("choice") == r["camera_angle"])
    scores = {
        "frames": len(done), "errors": len(errors), "scored_on_labels": len(scored),
        "angle_accuracy": round(angle_hits / max(1, len(scored)), 3),
        "coarse_framing_accuracy": round(coarse_hits / max(1, len(scored)), 3),
        "replay_accuracy": round(replay_hits / max(1, len(replay_pairs)), 3),
        "angle_per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
        "snap_angle_distribution": dict(Counter(res["answers"]["shot"].get("choice")
                                                for _, res, _ in done if "answers" in res).most_common()),
        "snap_framing_distribution": dict(Counter(res["answers"]["framing"].get("choice")
                                                 for _, res, _ in done if "answers" in res).most_common()),
        "unlabeled_selected": sum(1 for r in chosen if not r["camera_angle"]),
        "median_latency_s": sorted(lat for _, _, lat in done)[len(done) // 2],
    }
    (out_dir / "snap_scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1), flush=True)

    json.dump({"title": "soccernet snap annotations", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "snap annotations over 2k frames"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

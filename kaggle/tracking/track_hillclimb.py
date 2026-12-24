#!/usr/bin/env python3
"""Hill-climb the tracker's association settings to cut identity switches.

Identity switches dominate the tracking error: 683 across 9,000 frames, about one every 13 frames. They
come from association, not detection, so the expensive part runs once — detections are cached at a low
confidence threshold, then every tracker configuration is replayed over those cached boxes, which costs
seconds instead of minutes.

Reference point from the same games: ultralytics ByteTrack defaults gave MOTA 0.872, IDF1 0.735, 683
switches over 12 games / 9,000 frames.

    python track_hillclimb.py     # on Kaggle GPU (CPU works, slower): tracking-yolo + detector datasets
"""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SLUG = "user092394/soccernet-tracker-hillclimb"
REPO = "SoccerNet/SN-Tracking-2023"
GAMES = 8
CACHE_CONF = 0.05      # cache generously: the tracker's activation threshold decides what becomes a track
IMGSZ = 960
FRAME_RATE = 25

GRID = {
    "lost_track_buffer": [30, 90, 180],
    "minimum_matching_threshold": [0.8, 0.9, 0.95],
    "track_activation_threshold": [0.25, 0.5],
    "minimum_consecutive_frames": [1, 2],
}


def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        sys.exit(f"not attached: no {name} under /kaggle/input")
    return hits[0]


def ensure_gt(work):
    if work.is_dir() and any(work.rglob("gt.txt")):
        return work
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--include", "test.zip",
                    "--local-dir", str(work / "zips")], check=True)
    import zipfile
    archive = next((work / "zips").rglob("test.zip"))
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(work, members=[n for n in zf.namelist() if n.endswith("gt/gt.txt")])
    (work / "zips" / "test.zip").unlink()
    return work


def read_gt(path):
    per_frame = {}
    for line in path.read_text().split("\n"):
        parts = line.strip().split(",")
        if len(parts) < 7:
            continue
        frame, track_id = int(float(parts[0])), int(float(parts[1]))
        x, y, w, h = (float(v) for v in parts[2:6])
        if float(parts[6]) == 0 or w <= 1 or h <= 1:
            continue
        per_frame.setdefault(frame, []).append((track_id, x, y, w, h))
    return per_frame


def iou_distance(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    gt, pr = np.asarray(gt_boxes, float), np.asarray(pred_boxes, float)
    ix1 = np.maximum(gt[:, None, 0], pr[None, :, 0])
    iy1 = np.maximum(gt[:, None, 1], pr[None, :, 1])
    ix2 = np.minimum(gt[:, None, 0] + gt[:, None, 2], pr[None, :, 0] + pr[None, :, 2])
    iy2 = np.minimum(gt[:, None, 1] + gt[:, None, 3], pr[None, :, 1] + pr[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = (gt[:, 2] * gt[:, 3])[:, None] + (pr[:, 2] * pr[:, 3])[None, :] - inter
    return 1.0 - np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "motmetrics",
                    "supervision==0.24.0"], check=True)
    import motmetrics as mm
    import supervision as sv
    from ultralytics import YOLO

    gt_root = ensure_gt(Path("/tmp/gt"))
    images_root = next((c for c in sorted(Path("/kaggle/input").rglob("images"))
                        if (c / "test").is_dir()), None)
    if images_root is None:
        sys.exit("no images/<test> under /kaggle/input")
    model = YOLO(str(find("yolo26s_person.pt")))

    games = sorted(p for p in (images_root / "test").iterdir() if p.is_dir())[:GAMES]
    print(f"caching detections for {len(games)} games at conf {CACHE_CONF}", flush=True)
    cached = []  # [(game_name, {frame: (xyxy array, score array)})]
    for game in games:
        gt_candidates = sorted(gt_root.rglob(f"{game.name}/gt/gt.txt"))
        if not gt_candidates:
            continue
        frames = {}
        for result in model.predict(source=str(game), imgsz=IMGSZ, conf=CACHE_CONF, stream=True,
                                   verbose=False):
            position = int(Path(result.path).stem)
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                frames[position] = (np.zeros((0, 4)), np.zeros(0))
            else:
                frames[position] = (boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
        cached.append((game.name, frames, read_gt(gt_candidates[0])))
        print(f"  {game.name}: {len(frames)} frames, "
              f"{sum(len(v[1]) for v in frames.values())} detections", flush=True)

    results = []
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        config = dict(zip(keys, values))
        accumulators = {}
        for name, frames, gt in cached:
            tracker = sv.ByteTrack(
                lost_track_buffer=config["lost_track_buffer"],
                minimum_matching_threshold=config["minimum_matching_threshold"],
                track_activation_threshold=config["track_activation_threshold"],
                minimum_consecutive_frames=config["minimum_consecutive_frames"],
                frame_rate=FRAME_RATE)
            accumulator = mm.MOTAccumulator(auto_id=True)
            for position in sorted(frames):
                xyxy, scores = frames[position]
                if len(xyxy):
                    # supervision reads class_id when building its association matrix
                    detections = sv.Detections(xyxy=xyxy, confidence=scores,
                                               class_id=np.zeros(len(xyxy), dtype=int))
                    tracked = tracker.update_with_detections(detections)
                    pred_ids = tracked.tracker_id.tolist() if tracked.tracker_id is not None else []
                    boxes = tracked.xyxy
                else:
                    tracker.update_with_detections(sv.Detections.empty())
                    pred_ids, boxes = [], np.zeros((0, 4))
                entries = gt.get(position, [])
                gt_ids = [e[0] for e in entries]
                gt_boxes = [e[1:] for e in entries]
                pred_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]
                accumulator.update(gt_ids, pred_ids, iou_distance(gt_boxes, pred_boxes))
            accumulators[name] = accumulator

        metrics = mm.metrics.create()
        rows = {}
        for name, accumulator in accumulators.items():
            summary = metrics.compute(accumulator, metrics=["mota", "idf1", "num_switches",
                                                            "mostly_tracked", "mostly_lost"])
            rows[name] = summary.iloc[0].to_dict()
        entry = dict(config)
        entry.update({
            "mota": round(float(np.mean([r["mota"] for r in rows.values()])), 4),
            "idf1": round(float(np.mean([r["idf1"] for r in rows.values()])), 4),
            "id_switches": int(sum(r["num_switches"] for r in rows.values())),
            "mostly_tracked": int(sum(r["mostly_tracked"] for r in rows.values())),
        })
        results.append(entry)
        print(f"buffer {config['lost_track_buffer']:4d} match {config['minimum_matching_threshold']:.2f} "
              f"act {config['track_activation_threshold']:.2f} consec {config['minimum_consecutive_frames']}"
              f" -> MOTA {entry['mota']:.3f} IDF1 {entry['idf1']:.3f} IDSW {entry['id_switches']}",
              flush=True)

    # compare within one implementation: supervision's own default parameters sit in the grid, and
    # ultralytics' defaults (683 switches on 12 games) are context only, not a like-for-like baseline
    baseline_config = {"lost_track_buffer": 30, "minimum_matching_threshold": 0.9,
                       "track_activation_threshold": 0.25, "minimum_consecutive_frames": 1}
    baseline = next((r for r in results if all(r[k] == v for k, v in baseline_config.items())), None)
    reference = {"supervision_defaults": baseline,
                 "ultralytics_defaults_context": {"mota": 0.872, "idf1": 0.735, "id_switches": 683,
                                                  "note": "12 games / 9,000 frames, different "
                                                          "implementation, so not directly comparable"}}
    best = min(results, key=lambda r: (r["id_switches"], -r["idf1"]))
    best_idf1 = max(results, key=lambda r: r["idf1"])
    summary = {"games": len(cached), "frames": sum(len(f) for _, f, _ in cached),
               "configs_tested": len(results), "reference": reference,
               "best_fewest_switches": best, "best_idf1": best_idf1,
               "switch_reduction_vs_supervision_defaults_percent": round(
                   100 * (baseline["id_switches"] - best["id_switches"]) / max(1, baseline["id_switches"]), 1)
               if baseline else None,
               "all_results": results}
    print(json.dumps({k: v for k, v in summary.items() if k != "all_results"}, indent=1), flush=True)

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    (upload / "tracker_hillclimb.json").write_text(json.dumps(summary, indent=1) + "\n")
    json.dump({"title": "soccernet tracker hillclimb results", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "ByteTrack association settings replayed over cached detections to cut "
                              "identity switches on SN-Tracking test games."},
              open(upload / "dataset-metadata.json", "w"), indent=1)

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "rerun"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(upload)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

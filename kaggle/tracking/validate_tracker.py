#!/usr/bin/env python3
"""Validate the hill-climbed tracker settings on more games, and publish the per-game numbers.

The tuning was chosen on 8 games and the earlier untuned run of 12 games never published its per-game
table. This caches detections once across many games, then scores both the chosen settings and the
defaults on exactly the same frames, so the comparison is like-for-like and the artifact survives.

    python validate_tracker.py     # on Kaggle CPU: tracking-yolo + detector datasets attached
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SLUG = "user092394/soccernet-tracker-validation"
REPO = "SoccerNet/SN-Tracking-2023"
GAMES = 24
CACHE_CONF = 0.05
IMGSZ = 960
FRAME_RATE = 25

CONFIGS = {
    "chosen": {"lost_track_buffer": 90, "minimum_matching_threshold": 0.95,
               "track_activation_threshold": 0.25, "minimum_consecutive_frames": 2,
               "frame_rate": FRAME_RATE},
    "defaults": {"lost_track_buffer": 30, "minimum_matching_threshold": 0.90,
                 "track_activation_threshold": 0.25, "minimum_consecutive_frames": 1,
                 "frame_rate": FRAME_RATE},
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
    cached = []
    for game in games:
        gt_candidates = sorted(gt_root.rglob(f"{game.name}/gt/gt.txt"))
        if not gt_candidates:
            continue
        frames = {}
        for result in model.predict(source=str(game), imgsz=IMGSZ, conf=CACHE_CONF, stream=True,
                                    verbose=False):
            position = int(Path(result.path).stem)
            boxes = result.boxes
            frames[position] = ((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
                                if boxes is not None and len(boxes) else
                                (np.zeros((0, 4)), np.zeros(0)))
        cached.append((game.name, frames, read_gt(gt_candidates[0])))
        print(f"cached {game.name}: {len(frames)} frames", flush=True)

    metrics = mm.metrics.create()
    per_game, totals = [], {k: [] for k in CONFIGS}
    for name, frames, gt in cached:
        row = {"game": name, "frames": len(frames)}
        for config_name, settings in CONFIGS.items():
            tracker = sv.ByteTrack(**settings)
            accumulator = mm.MOTAccumulator(auto_id=True)
            for position in sorted(frames):
                xyxy, scores = frames[position]
                if len(xyxy):
                    tracked = tracker.update_with_detections(
                        sv.Detections(xyxy=xyxy, confidence=scores,
                                      class_id=np.zeros(len(xyxy), dtype=int)))
                    pred_ids = tracked.tracker_id.tolist() if tracked.tracker_id is not None else []
                    pred_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in tracked.xyxy]
                else:
                    tracker.update_with_detections(sv.Detections.empty())
                    pred_ids, pred_boxes = [], []
                entries = gt.get(position, [])
                accumulator.update([e[0] for e in entries], pred_ids,
                                   iou_distance([e[1:] for e in entries], pred_boxes))
            summary = metrics.compute(accumulator, metrics=["mota", "idf1", "num_switches",
                                                            "mostly_tracked", "mostly_lost"]).iloc[0]
            row[f"{config_name}_mota"] = round(float(summary["mota"]), 4)
            row[f"{config_name}_idf1"] = round(float(summary["idf1"]), 4)
            row[f"{config_name}_switches"] = int(summary["num_switches"])
            totals[config_name].append(row)
        per_game.append(row)
        print(f"{name}: chosen MOTA {row['chosen_mota']:.3f} IDF1 {row['chosen_idf1']:.3f} "
              f"IDSW {row['chosen_switches']} | defaults IDF1 {row['defaults_idf1']:.3f} "
              f"IDSW {row['defaults_switches']}", flush=True)

    if not per_game:
        sys.exit("no games evaluated")
    summary = {"games": len(per_game), "frames": int(sum(r["frames"] for r in per_game)),
               "weights": "yolo26s_person.pt", "imgsz": IMGSZ, "cache_conf": CACHE_CONF,
               "results": {}}
    for config_name in CONFIGS:
        rows = totals[config_name]
        switches = sum(r[f"{config_name}_switches"] for r in rows)
        summary["results"][config_name] = {
            "mota_mean": round(float(np.mean([r[f"{config_name}_mota"] for r in rows])), 4),
            "idf1_mean": round(float(np.mean([r[f"{config_name}_idf1"] for r in rows])), 4),
            "switches_total": switches,
            "switches_per_1000_frames": round(1000 * switches / max(1, summary["frames"]), 1),
            "mota_worst_game": round(float(min(r[f"{config_name}_mota"] for r in rows)), 3),
        }
    chosen, defaults = summary["results"]["chosen"], summary["results"]["defaults"]
    summary["switch_reduction_percent"] = round(
        100 * (defaults["switches_total"] - chosen["switches_total"]) / max(1, defaults["switches_total"]), 1)
    summary["idf1_gain"] = round(chosen["idf1_mean"] - defaults["idf1_mean"], 4)
    print(json.dumps(summary, indent=1), flush=True)

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    (upload / "validation_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (upload / "per_game.json").write_text(json.dumps(per_game, indent=1) + "\n")
    json.dump({"title": "soccernet tracker validation results", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "Hill-climbed tracker settings versus defaults, same cached detections, "
                              "per-game MOT metrics."},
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

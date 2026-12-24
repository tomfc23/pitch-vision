#!/usr/bin/env python3
"""Tracking stage: run ByteTrack on top of the person detector and score it against SN-Tracking ids.

The detector only finds people per frame; this adds identity over time, which is what "tracking" means.
Ground truth is the MOT `gt.txt` in the SN-Tracking test games (ids per frame), so real MOT metrics are
computable: MOTA, IDF1, ID switches, mostly-tracked and mostly-lost.

Runs on CPU so it does not wait behind GPU training. Frames are processed in filename order, which is
temporal order; games are taken in sorted order until the frame budget is reached so runtime is bounded.

    python track_eval.py     # on Kaggle CPU: soccernet-tracking-yolo + detector datasets attached
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SLUG = "user092394/soccernet-tracking-eval"
REPO = "SoccerNet/SN-Tracking-2023"   # public; the MOT ids live only inside these archives
FRAME_BUDGET = 9000
CONF = 0.25
IMGSZ = 960


def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        sys.exit(f"not attached: no {name} under /kaggle/input")
    return hits[0]


def iou_matrix(gt_boxes, pred_boxes):
    """1 - IoU distance matrix in the layout motmetrics expects."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    gt = np.asarray(gt_boxes, dtype=float)
    pr = np.asarray(pred_boxes, dtype=float)
    gx1, gy1 = gt[:, 0], gt[:, 1]
    gx2, gy2 = gt[:, 0] + gt[:, 2], gt[:, 1] + gt[:, 3]
    px1, py1 = pr[:, 0], pr[:, 1]
    px2, py2 = pr[:, 0] + pr[:, 2], pr[:, 1] + pr[:, 3]
    ix1 = np.maximum(gx1[:, None], px1[None, :])
    iy1 = np.maximum(gy1[:, None], py1[None, :])
    ix2 = np.minimum(gx2[:, None], px2[None, :])
    iy2 = np.minimum(gy2[:, None], py2[None, :])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    gt_area = (gt[:, 2] * gt[:, 3])[:, None]
    pr_area = (pr[:, 2] * pr[:, 3])[None, :]
    union = gt_area + pr_area - inter
    return 1.0 - np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def ensure_gt(work):
    """Fetch test.zip and extract only the */gt/gt.txt members — the ids are not in our YOLO dataset.

    8.7 GB to download for ~49 small text files, but it is a couple of minutes on Kaggle and it keeps the
    evaluation honest: real MOT ids, not images re-annotated by the detector itself.
    """
    marker = work / "gt"
    if marker.is_dir() and any(marker.rglob("gt.txt")):
        return marker
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--include", "test.zip",
                    "--local-dir", str(work / "zips")], check=True)
    import zipfile
    archive = next((work / "zips").rglob("test.zip"))
    print(f"extracting gt.txt from {archive}", flush=True)
    with zipfile.ZipFile(archive) as zf:
        wanted = [n for n in zf.namelist() if n.endswith("gt/gt.txt")]
        zf.extractall(marker, members=wanted)
    (work / "zips" / "test.zip").unlink()
    return marker


def read_gt(path):
    """gt.txt -> {frame: [(id, x, y, w, h)]}, skipping mark==0 rows the way the baseline does."""
    per_frame = {}
    if not path.is_file():
        return per_frame
    for line in path.read_text().split("\n"):
        parts = line.strip().split(",")
        if len(parts) < 7:
            continue
        frame, track_id = int(float(parts[0])), int(float(parts[1]))
        x, y, w, h = (float(v) for v in parts[2:6])
        mark = float(parts[6])
        if mark == 0 or w <= 1 or h <= 1:
            continue
        per_frame.setdefault(frame, []).append((track_id, x, y, w, h))
    return per_frame


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "motmetrics"],
                   check=True)
    import motmetrics as mm
    from ultralytics import YOLO

    weights = find("yolo26s_person.pt")
    model = YOLO(str(weights))
    # the dataset is an expanded zip: images/ may contain another images/ that holds train and test
    images_root = next((c for c in sorted(Path("/kaggle/input").rglob("images"))
                        if (c / "test").is_dir()), None)
    if images_root is None:
        sys.exit("no images/<test> directory found under /kaggle/input")
    games_root = images_root / "test"
    games = sorted(p for p in games_root.iterdir() if p.is_dir())
    print(f"{len(games)} test games available", flush=True)

    gt_root = ensure_gt(Path("/tmp/gt"))
    print(f"{len(list(gt_root.rglob('gt.txt')))} gt.txt files extracted", flush=True)

    summary_rows, processed = [], 0
    for game in games:
        if processed >= FRAME_BUDGET:
            break
        candidates = sorted(gt_root.rglob(f"{game.name}/gt/gt.txt"))
        gt = read_gt(candidates[0]) if candidates else {}
        if not gt:
            continue
        frames = sorted(game.glob("*.jpg"))
        if not frames:
            continue
        accumulator = mm.MOTAccumulator(auto_id=True)
        used = 0
        # track() keeps identity across calls when persistent trackers are passed the same model state
        for result in model.track(source=str(game), imgsz=IMGSZ, conf=CONF, tracker="bytetrack.yaml",
                                  persist=True, stream=True, verbose=False):
            position = int(Path(result.path).stem)
            used += 1
            entries = gt.get(position, [])
            gt_ids = [e[0] for e in entries]
            gt_boxes = [e[1:] for e in entries]
            boxes = result.boxes
            if boxes is not None and len(boxes) and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                pred_ids = [int(v) for v in boxes.id.cpu().numpy()]
                pred_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in xyxy]
            else:
                pred_ids, pred_boxes = [], []
            accumulator.update(gt_ids, pred_ids, iou_matrix(gt_boxes, pred_boxes))
        processed += used
        metrics = mm.metrics.create()
        score = metrics.compute(accumulator, metrics=["num_frames", "mota", "idf1", "num_switches",
                                                      "mostly_tracked", "mostly_lost", "num_objects"],
                                name="game")
        row = {k: (float(v.iloc[0]) if hasattr(v, "iloc") else v) for k, v in score.to_dict("index")["game"].items()}
        row["game"] = game.name
        summary_rows.append(row)
        print(f"{game.name}: frames {used} MOTA {row.get('mota', float('nan')):.3f} "
              f"IDF1 {row.get('idf1', float('nan')):.3f} IDSW {int(row.get('num_switches', 0))}",
              flush=True)

    if not summary_rows:
        sys.exit("no games evaluated")
    # mean over the games evaluated, which is the number worth quoting
    totals = {k: np.nanmean([r[k] for r in summary_rows]) for k in
              ("mota", "idf1", "mostly_tracked", "mostly_lost")}
    worst = sorted(summary_rows, key=lambda r: r.get("mota", 1))[:3]
    summary = {
        "games_evaluated": len(summary_rows),
        "frames_evaluated": int(processed),
        "mean_mota": round(float(totals["mota"]), 4),
        "mean_idf1": round(float(totals["idf1"]), 4),
        "total_id_switches": int(sum(r.get("num_switches", 0) for r in summary_rows)),
        "detector": {"weights": "yolo26s_person.pt", "imgsz": IMGSZ, "conf": CONF},
        "tracker": "bytetrack.yaml defaults",
        "ground_truth": "SN-Tracking test games, gt.txt ids per frame, mark==0 rows skipped",
        "worst_three_games": [{"game": r["game"], "mota": round(r.get("mota", 0), 3)} for r in worst],
        "caveat": "frames are only those with at least one annotated person, so gaps exist where a game "
                  "had frames with no people; ids can switch across a gap",
    }
    print(json.dumps(summary, indent=1), flush=True)

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    (upload / "tracking_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (upload / "tracking_per_game.json").write_text(json.dumps(summary_rows, indent=1) + "\n")

    json.dump({"title": "soccernet tracking eval results", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "ByteTrack on the trained person detector, scored with MOT metrics on "
                              "SN-Tracking test games."},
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

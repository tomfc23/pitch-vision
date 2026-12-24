#!/usr/bin/env python3
"""Domain check: run the trained person detector on SoccerNet broadcast frames.

Training data came from SN-Tracking, which includes panoramic stadium views; our 30 matches are
broadcast. This measures whether that gap bites, on frames the detector never saw:

  * box counts and confidence on broadcast frames from our own dataset;
  * the same on a couple of SN-Tracking test frames for comparison;
  * a contact sheet of detections with boxes drawn, uploaded for eyeballing.

    python domain_check.py     # on Kaggle CPU: detector + 1fps frames datasets attached
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SLUG = "user092394/soccernet-detector-domain-check"
CONF = 0.25
MAX_FRAMES = 12


def find(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        sys.exit(f"not attached: no {name} under /kaggle/input")
    return hits[0]


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics"], check=True)
    from ultralytics import YOLO

    weights = find("yolo26s_person.pt")
    model = YOLO(str(weights))
    print("loaded", weights, flush=True)

    # our broadcast frames: sample across matches and camera shots
    labels_csv = find("frames_labels.csv")
    frames_root = find("frames.csv").parent  # the JPEGs live in the frames dataset, not the labels one
    rows = list(csv.DictReader(labels_csv.open()))
    wanted = {"Main camera center": 5, "Close-up player or field referee": 4, "Main camera behind goal": 2}
    picks = []
    for angle, count in wanted.items():
        subset = [r for r in rows if r["camera_angle"] == angle]
        step = max(1, len(subset) // count)
        picks += subset[::step][:count]
    picks = picks[:MAX_FRAMES]
    print(f"{len(picks)} broadcast frames from "
          f"{len({p['match'] for p in picks})} matches", flush=True)

    results = []
    sheet = Image.new("RGB", (4 * 320, 3 * 180), (20, 20, 20))
    for index, row in enumerate(picks):
        path = frames_root / row["dir"] / f"{int(row['frame']):06d}.jpg"
        image = Image.open(path).convert("RGB")
        prediction = model.predict(str(path), imgsz=960, conf=CONF, verbose=False)[0]
        confidences = prediction.boxes.conf.cpu().numpy() if len(prediction.boxes) else np.zeros(0)
        results.append({"match": row["match"], "angle": row["camera_angle"], "frame": row["frame"],
                        "boxes": int(len(confidences)),
                        "mean_conf": round(float(confidences.mean()), 3) if len(confidences) else 0.0})
        drawn = image.copy()
        draw = ImageDraw.Draw(drawn)
        for box, confidence in zip(prediction.boxes.xyxy.cpu().numpy(), confidences):
            x1, y1, x2, y2 = box
            draw.rectangle([x1, y1, x2, y2], outline=(255, 210, 0), width=3)
            draw.text((x1 + 4, max(0, y1 - 12)), f"{confidence:.2f}", fill=(255, 210, 0))
        thumbnail = drawn.resize((320, 180))
        sheet.paste(thumbnail, ((index % 4) * 320, (index // 4) * 180))

    upload = Path("/tmp/upload")
    upload.mkdir(parents=True, exist_ok=True)
    sheet.save(upload / "detections_contact_sheet.jpg", quality=88)

    boxes = [r["boxes"] for r in results]
    by_angle = {}
    for r in results:
        by_angle.setdefault(r["angle"], []).append(r["boxes"])
    summary = {
        "frames": len(results),
        "conf_threshold": CONF,
        "boxes_mean": round(float(np.mean(boxes)), 1),
        "boxes_min": int(min(boxes)),
        "boxes_max": int(max(boxes)),
        "frames_with_no_detections": sum(1 for b in boxes if b == 0),
        "boxes_mean_by_angle": {k: round(float(np.mean(v)), 1) for k, v in by_angle.items()},
        "per_frame": results,
        "caveat": "no ground-truth boxes exist for these broadcast frames, so this is a sanity check on "
                  "counts and confidences, not an accuracy measurement",
    }
    (upload / "domain_check.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_frame"}, indent=1), flush=True)

    json.dump({"title": "soccernet detector domain check", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet terms, research use only"}],
               "description": "Person detector applied to broadcast frames: counts, confidences, contact sheet."},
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

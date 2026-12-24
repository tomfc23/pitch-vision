#!/usr/bin/env python3
"""Cross-check SubQ Snap's annotations with an independent open-weights VLM (Qwen2.5-VL-3B-Instruct).

Runs on a Kaggle GPU with the frames dataset mounted. Labels the same deterministic frame pools Snap
saw, then reports on the labelled subset only:
  * Qwen accuracy per shot class vs the SoccerNet labels,
  * Snap accuracy on the identical frames,
  * agreement between the two models, and where they disagree on the 13-way choice.

Qwen is a genuinely different model family and runs locally with no shared vendor, which is what makes
this a cross-check rather than a re-run.

    python qwen_crosscheck.py
"""

import csv
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

SLUG = "user092394/soccernet-30-vlm-crosscheck"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
LABELS = ["Main camera center", "Main camera left", "Main camera right", "Main behind the goal",
          "Close-up player or field referee", "Close-up side staff", "Close-up behind the goal",
          "Close-up corner", "Spider camera", "Public", "Goal line technology camera",
          "Inside the goal", "Other"]
PER_CLASS = 66          # same 858-frame labelled pool Snap was scored on
PER_HALF_UNLABELED = 5  # 300 unlabelled frames to compare models on unseen data
MAX_PIXELS = 512 * 512
ROOT = Path("/tmp/crosscheck")

PROMPT = """This is one frame from a football (soccer) TV broadcast.

Pick the single camera shot type that matches this frame:
- "Main camera center": wide main camera on the halfway line, the usual tactical view
- "Main camera left": wide main camera panned so play sits left of centre
- "Main camera right": wide main camera panned so play sits right of centre
- "Main behind the goal": wide camera behind one goal
- "Close-up player or field referee": close-up of one or two players, or the referee
- "Close-up side staff": close-up of the bench, manager or touchline staff
- "Close-up behind the goal": close-up from behind the goal
- "Close-up corner": close-up from the corner flag
- "Spider camera": high cable camera looking down at the pitch
- "Public": crowd, stadium or city shot with no player in focus
- "Goal line technology camera": tight shot of the goal line
- "Inside the goal": camera inside the goal net
- "Other": none of the above

Answer with JSON only, no other text: {"shot": "<one of the labels above>"}"""


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def pick(rows):
    by_half, by_class = defaultdict(list), defaultdict(list)
    for row in rows:
        row["dir"] = row.get("dir") or row["zip"].removesuffix(".zip")
        (by_class[row["camera_angle"]] if row["camera_angle"]
         else by_half[(row["match"], row["half"])]).append(row)
    chosen = []
    for group in by_half.values():
        group.sort(key=lambda r: int(r["frame"]))
        chosen += group[::max(1, len(group) // PER_HALF_UNLABELED)][:PER_HALF_UNLABELED]
    for label, group in sorted(by_class.items()):
        group.sort(key=lambda r: (r["match"], int(r["frame"])))
        chosen += group[::max(1, len(group) // PER_CLASS)][:PER_CLASS]
    random.Random(0).shuffle(chosen)
    return chosen


def parse(text):
    match = re.search(r'"shot"\s*:\s*"([^"]+)"', text)
    if match and match.group(1) in LABELS:
        return match.group(1)
    for label in sorted(LABELS, key=len, reverse=True):
        if label.lower() in text.lower():
            return label
    return "unparsed"


def main():
    frames_dir = find("frames.csv").parent
    rows = list(csv.DictReader((frames_dir / "frames.csv").open()))
    chosen = pick(rows)
    print(f"{len(chosen)} frames: {sum(1 for r in chosen if r['camera_angle'])} labelled, "
          f"{sum(1 for r in chosen if not r['camera_angle'])} unlabelled", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=MAX_PIXELS)
    print("model ready on", model.device, flush=True)

    predictions = []
    for i, row in enumerate(chosen, 1):
        image = Image.open(frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        predictions.append({"row": row, "pred": parse(answer), "raw": answer.strip()[:200]})
        if i % 50 == 0:
            print(f"  {i}/{len(chosen)}", flush=True)

    snap_path = sorted(Path("/kaggle/input").rglob("snap_annotations.csv"))
    snap = {}
    if snap_path:
        for row in csv.DictReader(snap_path[0].open()):
            snap[(row["match"], row["half"], row["frame"])] = row
    print(f"snap rows available for comparison: {len(snap)}", flush=True)

    out_dir = ROOT / "upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "qwen_annotations.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "split", "half", "frame", "second", "truth_angle",
                         "qwen_angle", "snap_angle", "agree"])
        for item in predictions:
            row = item["row"]
            key = (row["match"], row["half"], row["frame"])
            snap_angle = snap.get(key, {}).get("snap_angle", "")
            writer.writerow([row["match"], row["split"], row["half"], row["frame"], row["second"],
                             row["camera_angle"], item["pred"], snap_angle,
                             int(bool(snap_angle) and snap_angle == item["pred"])])

    labelled = [p for p in predictions if p["row"]["camera_angle"]]
    qwen_hits = sum(1 for p in labelled if p["pred"] == p["row"]["camera_angle"])
    per_class = defaultdict(lambda: [0, 0, 0])
    for p in labelled:
        bucket = per_class[p["row"]["camera_angle"]]
        bucket[1] += 1
        bucket[0] += int(p["pred"] == p["row"]["camera_angle"])
        snap_angle = snap.get((p["row"]["match"], p["row"]["half"], p["row"]["frame"]), {}).get("snap_angle", "")
        bucket[2] += int(snap_angle == p["row"]["camera_angle"])
    compared = [p for p in predictions
                if (p["row"]["match"], p["row"]["half"], p["row"]["frame"]) in snap]
    agree = sum(1 for p in compared
                if snap[(p["row"]["match"], p["row"]["half"], p["row"]["frame"])]["snap_angle"] == p["pred"])
    scores = {
        "frames": len(predictions),
        "labelled_scored": len(labelled),
        "qwen_angle_accuracy": round(qwen_hits / max(1, len(labelled)), 3),
        "snap_angle_accuracy_same_frames": round(sum(v[2] for v in per_class.values()) / max(1, len(labelled)), 3),
        "qwen_vs_snap_agreement": round(agree / max(1, len(compared)), 3),
        "frames_snap_compared": len(compared),
        "qwen_per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
        "qwen_distribution": dict(Counter(p["pred"] for p in predictions).most_common()),
        "unlabelled_frames": sum(1 for p in predictions if not p["row"]["camera_angle"]),
    }
    (out_dir / "crosscheck_scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1), flush=True)

    json.dump({"title": "soccernet vlm crosscheck", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "qwen2.5-vl crosscheck of snap annotations"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted", flush=True)


if __name__ == "__main__":
    main()

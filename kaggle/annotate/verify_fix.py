#!/usr/bin/env python3
"""Re-score SubQ Snap and Qwen2.5-VL against the CORRECTED labels, to prove the mapping fix.

Before the fix both models scored ~4% on the 13-way camera-shot task and agreed with each other 85% of
the time: they were reading the frames correctly and the labels were shifted by one shot. This runs
260 frames (20 per class) through both models against the corrected labels from
soccernet-30-matches-1fps-labels.

    python verify_fix.py     # on Kaggle GPU, frames + labels + secrets datasets attached
"""

import base64
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

SLUG = "user092394/soccernet-30-labels-verified"
API = "https://api.subq.ai/v1/systemone"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PER_CLASS = 20
MAX_PIXELS = 512 * 512
LABELS = ["Main camera center", "Main camera left", "Main camera right", "Main behind the goal",
          "Close-up player or field referee", "Close-up side staff", "Close-up behind the goal",
          "Close-up corner", "Spider camera", "Public", "Goal line technology camera",
          "Inside the goal", "Other"]

PROMPT = ("This is one frame from a football (soccer) TV broadcast.\n\n"
          "Pick the single camera shot type that matches this frame:\n" +
          "\n".join(f'- "{l}"' for l in LABELS) +
          '\n\nAnswer with JSON only, no other text: {"shot": "<one of the labels above>"}')
SNAP_CRITERIA = {l: l for l in LABELS}


def find(glob):
    hits = sorted(Path("/kaggle/input").rglob(glob))
    if not hits:
        sys.exit(f"not attached: no {glob} under /kaggle/input")
    return hits[0]


def parse(text):
    match = re.search(r'"shot"\s*:\s*"([^"]+)"', text)
    if match and match.group(1) in LABELS:
        return match.group(1)
    for label in sorted(LABELS, key=len, reverse=True):
        if label.lower() in text.lower():
            return label
    return "unparsed"


def snap(key, image_bytes):
    body = {"model": "subq-snap-1.3",
            "state": "One still frame from a football (soccer) TV broadcast.",
            "images": [{"mediaType": "image/jpeg", "base64": base64.b64encode(image_bytes).decode()}],
            "questions": {"shot": {"type": "choice",
                                   "instructions": "Which camera shot is this frame?",
                                   "criteria": SNAP_CRITERIA}}}
    for attempt in range(3):
        try:
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.loads(response.read())["answers"]["shot"]["choice"]
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                time.sleep(2 ** attempt)
                continue
            return f"error {exc.code}"
        except Exception:
            time.sleep(2 ** attempt)
    return "error"


def main():
    labels_dir = find("frames_labels.csv").parent
    frames_dir = find("frames.csv").parent
    key = json.loads(find("env.json").read_text())["SUBQ_API_KEY"]

    rows = list(csv.DictReader((labels_dir / "frames_labels.csv").open()))
    by_class = defaultdict(list)
    for row in rows:
        if row["camera_angle"]:
            by_class[row["camera_angle"]].append(row)
    chosen = []
    for label, group in sorted(by_class.items()):
        group.sort(key=lambda r: (r["match"], int(r["frame"])))
        chosen += group[::max(1, len(group) // PER_CLASS)][:PER_CLASS]
    random.Random(0).shuffle(chosen)
    print(f"{len(chosen)} frames, {len(by_class)} classes", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=MAX_PIXELS)
    print("qwen ready on", model.device, flush=True)

    with ThreadPoolExecutor(8) as pool:
        snap_answers = pool.map(
            lambda row: snap(key, (frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").read_bytes()),
            chosen)

    results = []
    for i, (row, snap_choice) in enumerate(zip(chosen, snap_answers), 1):
        image = Image.open(frames_dir / row["dir"] / f"{int(row['frame']):06d}.jpg").convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        qwen_choice = parse(processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                                   skip_special_tokens=True)[0])
        results.append({"row": row, "qwen": qwen_choice, "snap": snap_choice})
        if i % 40 == 0:
            print(f"  {i}/{len(chosen)}", flush=True)

    per_class = defaultdict(lambda: [0, 0, 0])
    for item in results:
        truth = item["row"]["camera_angle"]
        bucket = per_class[truth]
        bucket[1] += 1
        bucket[0] += int(item["qwen"] == truth)
        bucket[2] += int(item["snap"] == truth)
    n = len(results)
    agree = sum(1 for item in results if item["qwen"] == item["snap"])
    scores = {
        "frames": n,
        "qwen_accuracy_corrected": round(sum(v[0] for v in per_class.values()) / n, 3),
        "snap_accuracy_corrected": round(sum(v[2] for v in per_class.values()) / n, 3),
        "qwen_vs_snap_agreement": round(agree / n, 3),
        "qwen_per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
        "snap_per_class": {k: f"{v[2]}/{v[1]}" for k, v in sorted(per_class.items())},
        "qwen_distribution": dict(Counter(item["qwen"] for item in results).most_common()),
        "snap_distribution": dict(Counter(item["snap"] for item in results).most_common()),
    }
    out_dir = Path("/tmp/verified/upload")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "verified_predictions.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["match", "split", "half", "frame", "second", "truth", "qwen", "snap", "agree"])
        for item in results:
            row = item["row"]
            writer.writerow([row["match"], row["split"], row["half"], row["frame"], row["second"],
                             row["camera_angle"], item["qwen"], item["snap"],
                             int(item["qwen"] == item["snap"])])
    (out_dir / "verified_scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores, indent=1), flush=True)

    json.dump({"title": "soccernet labels verified", "id": SLUG,
               "licenses": [{"name": "other", "additionalInfo": "SoccerNet NDA, research use only"}]},
              open(out_dir / "dataset-metadata.json", "w"), indent=1)
    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
    exists = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if exists.returncode == 0 else "create"
    extra = ["-m", "re-score against corrected labels"] if action == "version" else []
    subprocess.run(["kaggle", "datasets", action, "-p", str(out_dir)] + extra, check=True, env=env)
    print(f"dataset {action} submitted: https://www.kaggle.com/datasets/{SLUG}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment (CPU): speed and score equivalence of the shipped gate in PyTorch vs ONNX vs ONNX int8.

Uses the shipped track_gate_v1.pt weights on 1 fps test-match shots (up to 2 frames per shot, same as
gate/infer.py's self-check). Measures per-frame inference time and per-shot end-to-end time, and checks
that the three-band decide() policy output is unchanged under ONNX fp32 and dynamic-int8 quantization.
Note: the gate was fitted on all 30 matches, so these accuracy numbers are in-sample; the point is speed
and numerical equivalence, not generalisation.

    python bench.py     # on Kaggle CPU: gate weights, 1fps frames, 1fps labels attached
"""

import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

GRAPHICS_CROP = 0.12
SIZE = (224, 126)
BAND_LOW, BAND_HIGH, GRASS_MIN = 0.02, 0.50, 0.5
SHOT_LIMIT = 400


def build_shots(rows, matches):
    by_half = defaultdict(list)
    for row in rows:
        if row["camera_angle"] and row["match"] in matches:
            by_half[(row["match"], row["half"])].append(row)
    shots = []
    for group in by_half.values():
        group.sort(key=lambda r: int(r["frame"]))
        current, previous = [], None
        for row in group:
            pair = (row["camera_angle"], row["replay"])
            if previous is not None and pair != previous:
                shots.append(current)
                current = []
            current.append(row)
            previous = pair
        if current:
            shots.append(current)
    step = max(1, len(shots) // SHOT_LIMIT)
    return shots[::step]


def grass_fraction(image):
    image = image.convert("RGB")
    width, height = image.size
    pixels = np.asarray(image.crop((0, int(height * GRAPHICS_CROP), width, height))
                        .resize((160, 90)), dtype=int)
    r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    return float(((g > r + 15) & (g > b + 15)).mean())


def auc_score(truth, scores):
    truth, scores = np.asarray(truth, bool), np.asarray(scores, float)
    pos, neg = scores[truth], scores[~truth]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[truth].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(truth, shots_decisions):
    keep = np.array([d["keep"] for d in shots_decisions], bool)
    truth = np.asarray(truth, bool)
    tp = int((keep & truth).sum())
    fp = int((keep & ~truth).sum())
    fn = int((~keep & truth).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
            "kept": int(keep.sum())}


def decide(scores, grass, truth):
    decisions = []
    for score, g, t in zip(scores, grass, truth):
        if score < BAND_LOW:
            keep = False
        elif score >= BAND_HIGH:
            keep = True
        else:
            keep = g >= GRASS_MIN
        decisions.append({"keep": keep, "score": float(score), "grass": float(g), "truth": bool(t)})
    return decisions


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"],
                   check=True)
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.set_num_threads(4)
    inputs = Path("/kaggle/input")
    weights = next(inputs.rglob("track_gate_v1.pt"))
    labels_path = next(inputs.rglob("frames_labels.csv"))
    manifest = json.loads(next(inputs.rglob("matches.json")).read_text())
    test_matches = {entry["prefix"] for entry in manifest["splits"]["test"]}
    # frames dataset root is the directory whose children match the csv `dir` column
    first_dir = None
    with labels_path.open() as fh:
        for row in csv.DictReader(fh):
            if row["match"] in test_matches:
                first_dir = row["dir"]
                break
    candidates = [p.parent.parent for p in inputs.rglob("000000.jpg") if p.parent.name == first_dir]
    assert candidates, "frames dataset directory not found"
    frames_root = candidates[0]

    model = mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    to_tensor = transforms.ToTensor()

    def preprocess_pil(image):
        image = image.convert("RGB")
        width, height = image.size
        crop = image.crop((0, int(height * GRAPHICS_CROP), width, height))
        return to_tensor(crop.resize(SIZE))

    rows = list(csv.DictReader(labels_path.open()))
    shots = build_shots(rows, test_matches)
    data = []
    for members in shots:
        take = members[:2] if len(members) > 1 else members
        images = [Image.open(frames_root / r["dir"] / f"{int(r['frame']):06d}.jpg") for r in take]
        truth = (members[0]["camera_angle"] in {"Main camera center", "Main camera left",
                                                "Main camera right"}
                 and members[0]["replay"] == "real-time")
        data.append((images, truth))
    print(f"shots {len(data)}, frames {sum(len(d[0]) for d in data)}", flush=True)

    # Torch baseline
    tensors = [[preprocess_pil(im) for im in images] for images, _ in data]
    t0 = time.perf_counter()
    torch_scores, torch_logits = [], []
    with torch.inference_mode():
        for batch in tensors:
            logits = model(torch.stack(batch)).squeeze(1).numpy()
            torch_logits.append(logits)
            torch_scores.append(float(torch.sigmoid(torch.tensor(logits)).mean()))
    torch_infer_s = time.perf_counter() - t0

    # End-to-end torch (decode+preprocess+infer per shot)
    t0 = time.perf_counter()
    grass = []
    for images, _ in data:
        grass.append(float(np.mean([grass_fraction(im) for im in images])))
        batch = torch.stack([preprocess_pil(im) for im in images])
        with torch.inference_mode():
            model(batch)
    torch_e2e_s = time.perf_counter() - t0

    # ONNX export + sessions
    model_path = Path("/tmp/gate.onnx")
    dummy = torch.randn(2, 3, SIZE[1], SIZE[0])
    torch.onnx.export(model, dummy, str(model_path), input_names=["x"], output_names=["y"],
                      opset_version=17, dynamic_axes={"x": {0: "n"}, "y": {0: "n"}})
    quantize_dynamic(str(model_path), "/tmp/gate_int8.onnx", weight_type=QuantType.QUInt8)
    sessions = {
        "onnx_fp32": ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"]),
        "onnx_int8": ort.InferenceSession("/tmp/gate_int8.onnx", providers=["CPUExecutionProvider"]),
    }
    results = {}
    arrays = [[t.numpy() for t in batch] for batch in tensors]
    truth = [t for _, t in data]

    def run_session(session):
        scores, logits_all = [], []
        for batch in arrays:
            x = np.stack(batch, axis=0)
            out = session.run(None, {"x": x})[0].reshape(-1)
            logits_all.extend(out.tolist())
            scores.append(float(1 / (1 + np.exp(-out)).mean()))
        return scores, logits_all

    torch_flat = np.concatenate(torch_logits)
    for name, session in sessions.items():
        t0 = time.perf_counter()
        scores, flat = run_session(session)
        elapsed = time.perf_counter() - t0
        decisions = decide(scores, grass, truth)
        diff = float(np.max(np.abs(np.asarray(flat) - torch_flat)))
        results[name] = {
            "inference_s": round(elapsed, 3),
            "ms_per_frame": round(1000 * elapsed / sum(len(b) for b in arrays), 3),
            "ms_per_shot": round(1000 * elapsed / len(arrays), 3),
            "max_abs_logit_diff_vs_torch": round(diff, 4),
            "auc": round(auc_score(truth, scores), 4),
            "policy": metrics(truth, decisions),
        }
        print(name, results[name], flush=True)

    # end-to-end onnx (includes PIL decode/preprocess) for context
    t0 = time.perf_counter()
    for images, _ in data:
        batch = [preprocess_pil(im).numpy() for im in images]
        x = np.stack(batch, axis=0)
        sessions["onnx_int8"].run(None, {"x": x})
    onnx_e2e_s = time.perf_counter() - t0

    decisions = decide(torch_scores, grass, truth)
    report = {
        "shots": len(data), "frames": sum(len(b) for b in arrays),
        "test_matches": len(test_matches),
        "note": "gate fitted on all 30 matches, so test-match accuracy is in-sample",
        "torch": {
            "inference_s": round(torch_infer_s, 3),
            "ms_per_frame": round(1000 * torch_infer_s / sum(len(b) for b in arrays), 3),
            "ms_per_shot": round(1000 * torch_infer_s / len(arrays), 3),
            "e2e_ms_per_shot_decode_preprocess_infer": round(1000 * torch_e2e_s / len(arrays), 2),
            "auc": round(auc_score(truth, torch_scores), 4),
            "policy": metrics(truth, decisions),
        },
        "onnx_int8_e2e_ms_per_shot": round(1000 * onnx_e2e_s / len(arrays), 2),
        "sessions": results,
        "elapsed_s": round(time.time() - started),
    }
    out = Path("/kaggle/working")
    out.mkdir(exist_ok=True)
    (out / "gate_speed_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

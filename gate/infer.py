"""Wide-vs-skip gate for football tracking: pretrained MobileNetV3-Small, decided per camera shot.

    from infer import TrackGate
    gate = TrackGate("track_gate_v1.pt")  # baseline
    normalized_gate = TrackGate("track_gate_v2_normalized.pt", normalize=True)  # pipeline default
    gate.decide([frame_1, frame_2, frame_3])["keep"]   # True = wide live play, feed the tracker

Preprocessing must match training exactly: crop the top 12% (broadcast clock/score graphics), resize to
224x126 and scale RGB to 0..1. For track_gate_v2_normalized.pt also standardize per image and channel
with epsilon 0.001; TrackGate(..., normalize=True) does both. Skipping preprocessing hurts performance.

Performance, measured per camera shot on 30 matches held out from fitting (soccernet-extra-30-1fps,
8,260 shots, 25.1% trackable):

  * raw score: AUC 0.847;
  * shipping policy `decide()` (three bands, grass tiebreaker): precision 0.630, recall 0.812,
    F1 0.710;
  * single threshold at 0.15: precision 0.593, recall 0.696, F1 0.640.

For a different trade-off, use the raw score: 0.05 gives recall 0.795 at precision 0.527, 0.5 gives
precision 0.871 at recall 0.293. Recall never reaches 0.95 at any threshold, so some good wide shots are
always dropped.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

GRAPHICS_CROP = 0.12
SIZE = (224, 126)
DEFAULT_THRESHOLD = 0.15
# Three-band policy, measured per shot on 8,260 held-out shots (30 unseen matches):
#   score < 0.02     -> skip   (4,621 shots, keeps 87% purity on what it drops)
#   score >= 0.50    -> keep   (696 shots, 87% of them genuinely trackable)
#   0.02 .. 0.50     -> uncertain, 36% of shots and only 39% good, so the score carries little
#                       information there (AUC 0.645). Grass fraction separates it far better
#                       (AUC 0.756), and using it as the tiebreaker lifts the whole policy to
#                       precision 0.630 / recall 0.812 / F1 0.710 against 0.593 / 0.696 / 0.640
#                       for a single threshold at 0.15.
BAND_LOW = 0.02
BAND_HIGH = 0.50
GRASS_MIN = 0.5
NORMALIZED_THRESHOLD = 0.4


class TrackGate:
    def __init__(self, weights_path, device="cpu", threshold=DEFAULT_THRESHOLD, normalize=False):
        self.device = device
        self.threshold = threshold
        self.normalize = normalize
        self.session = None
        if Path(weights_path).suffix == ".onnx":
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(weights_path), providers=["CPUExecutionProvider"])
            return
        self.model = mobilenet_v3_small()
        self.model.classifier[-1] = torch.nn.Linear(self.model.classifier[-1].in_features, 1)
        state = torch.load(weights_path, map_location=device)
        self.model.load_state_dict(state)
        self.model.eval().to(device)

    def export_onnx(self, path):
        torch.onnx.export(self.model, torch.zeros(2, 3, SIZE[1], SIZE[0], device=self.device),
                          str(path), input_names=["x"], output_names=["y"], opset_version=17,
                          dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False)

    def preprocess(self, image):
        image = image.convert("RGB")
        width, height = image.size
        cropped = image.crop((0, int(height * GRAPHICS_CROP), width, height))
        tensor = transforms.ToTensor()(cropped.resize(SIZE))
        if self.normalize:
            mean = tensor.mean(dim=(-2, -1), keepdim=True)
            std = tensor.var(dim=(-2, -1), unbiased=False, keepdim=True).sqrt()
            tensor = (tensor - mean) / (std + 1e-3)
        return tensor

    def score_frames(self, images):
        """Probability that each frame is live wide play; one score per PIL image or path."""
        loaded = [Image.open(i) if isinstance(i, (str, Path)) else i for i in images]
        batch = torch.stack([self.preprocess(i) for i in loaded])
        with torch.inference_mode():
            if self.session is not None:
                logits = torch.from_numpy(self.session.run(["y"], {"x": batch.numpy()})[0])
            else:
                logits = self.model(batch.to(self.device))
            return torch.sigmoid(logits).squeeze(1).cpu().numpy()

    def score_shot(self, images):
        """Score for a whole camera shot: the mean is far steadier than a single frame."""
        return float(np.mean(self.score_frames(images)))

    def trackable(self, score):
        """Single-threshold decision, kept for compatibility and for scoring precomputed values."""
        return bool(score >= self.threshold)

    @staticmethod
    def grass_fraction(image):
        """Share of the frame that looks like grass; the tiebreaker for uncertain shots."""
        import numpy as _np

        image = image.convert("RGB")
        width, height = image.size
        pixels = _np.asarray(image.crop((0, int(height * GRAPHICS_CROP), width, height))
                             .resize((160, 90)), dtype=int)
        red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
        return float(((green > red + 15) & (green > blue + 15)).mean())

    def decide(self, images):
        """Per-shot decision: {'keep': bool, 'band': str, 'score': float, 'grass': float}.

        This is the policy to use. `trackable()` on a bare score is the older single-threshold path.
        """
        loaded = [Image.open(i) if isinstance(i, (str, Path)) else i for i in images]
        score = float(np.mean(self.score_frames(loaded)))
        grass = float(np.mean([self.grass_fraction(i) for i in loaded]))
        if self.normalize:
            keep = score >= NORMALIZED_THRESHOLD
            band = "keep" if keep else "skip"
        elif score < BAND_LOW:
            band, keep = "skip", False
        elif score >= BAND_HIGH:
            band, keep = "keep", True
        else:
            band, keep = "uncertain", grass >= GRASS_MIN
        return {"keep": keep, "band": band, "score": score, "grass": grass}


def _resolve(name):
    """Find a file next to the script, or anywhere in an attached Kaggle dataset."""
    if Path(name).exists():
        return Path(name)
    hits = sorted(Path("/kaggle/input").rglob(name))
    return hits[0] if hits else None


def _shots(rows, limit=3000):
    """Runs of consecutive frames sharing (angle, replay), sampled down to `limit` shots."""
    from collections import defaultdict

    by_half = defaultdict(list)
    for row in rows:
        if row["camera_angle"]:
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
    step = max(1, len(shots) // limit)
    return shots[::step]


def _self_check():
    """Score held-out shots with the shipped weights and report the operating point.

    Run as a Kaggle script kernel with the gate and a frames dataset attached; prints the measured
    precision/recall/F1 at self.threshold so the numbers in the docstring stay honest.
    """
    import csv

    weights = _resolve("track_gate_v1.pt")
    labels = next(iter(sorted(Path("/kaggle/input").rglob("frames_labels.csv"))), None)
    if not (weights and labels):
        print("nothing to check: weights or a frames dataset not attached")
        return
    gate = TrackGate(weights)
    shots = _shots(list(csv.DictReader(labels.open())))
    decisions, truth = [], []
    for members in shots:
        take = members[:2] if len(members) > 1 else members
        images = [labels.parent / r["dir"] / f"{int(r['frame']):06d}.jpg" for r in take]
        decisions.append(gate.decide(images))
        truth.append(members[0]["camera_angle"] in {"Main camera center", "Main camera left",
                                                    "Main camera right"}
                     and members[0]["replay"] == "real-time")

    def score_of(keep):
        keep, truth_array = np.asarray(keep, bool), np.asarray(truth, bool)
        tp = int((keep & truth_array).sum())
        fp = int((keep & ~truth_array).sum())
        fn = int((~keep & truth_array).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        return {"precision": round(precision, 3), "recall": round(recall, 3),
                "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
                "kept": int(keep.sum())}

    bands = [d["band"] for d in decisions]
    print(json.dumps({
        "shots": len(shots),
        "trackable_share": round(float(np.mean(truth)), 3),
        "bands": {name: bands.count(name) for name in ("skip", "uncertain", "keep")},
        "shipped_decide_policy": score_of([d["keep"] for d in decisions]),
        "single_threshold_0_15": score_of([d["score"] >= 0.15 for d in decisions]),
    }, indent=1))


if __name__ == "__main__":
    _self_check()

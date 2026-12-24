"""Compare saved predictions on live validation images, holding out one match per cutoff."""
import json
import math
from pathlib import Path

from experiments.overnight_eval import _center, _prf, load_split, optimum_threshold, strongest_metrics

ROOT = Path("local-data")


def cross_validate(groups, frames, predictions):
    if set(frames) != set(predictions):
        raise ValueError("Expected one prediction list per validation image")
    folds = []
    for held in groups:
        cutoff = optimum_threshold(frames.keys() - set(held), predictions, frames)
        folds.append(dict(cutoff=cutoff, **strongest_metrics(held, predictions, frames, cutoff)))
    totals = {k: sum(row[k] for row in folds) for k in ("tp", "fp", "fn")}
    precision, recall, f1 = _prf(**totals)
    return dict(**totals, precision=precision, recall=recall, f1=f1, folds=folds)


def fuse(original, flipped):
    """Average scores across views; pair nearby centres once, retaining the original box."""
    remaining = sorted(flipped, key=lambda p: -p[4])
    result = []
    for box in sorted(original, key=lambda p: -p[4]):
        score = box[4]
        for i, other in enumerate(remaining):
            if math.dist(_center(box), _center(other)) <= 10:
                score += remaining.pop(i)[4]
                break
        result.append([*box[:4], score / 2])
    result.extend([*p[:4], p[4] / 2] for p in remaining)
    return result


def agreement(original, baseline):
    result = []
    for box in sorted(original, key=lambda p: -p[4])[:3]:
        if box[4] < .01:
            continue
        support = max((p[4] for p in baseline if math.dist(_center(box), _center(p)) <= 10),
                      default=.001)
        result.append([*box[:4], math.sqrt(box[4] * support)])
    return result


def needs_check(boxes):
    return .01 <= max((b[4] for b in boxes), default=0) < .30


def live(split):
    kinds = json.loads((ROOT / "frame-types.json").read_text())
    data = load_split(split)
    groups = [[s for s in m["frames"] if kinds[s] == "live"] for m in data.values()]
    frames = {s: f for m in data.values() for s, f in m["frames"].items() if kinds[s] == "live"}
    return groups, frames


if __name__ == "__main__":
    from experiments.candidate_rank import fit_predict

    groups, frames = live("val")
    _, train = live("train")
    train_predictions = json.loads((ROOT / "ft2-train-live.json").read_text())["predictions"]
    if train.keys() != train_predictions.keys() or train.keys() & frames.keys():
        raise ValueError("Training images incomplete or overlapping validation")
    raw = json.loads((ROOT / "ft2-val.json").read_text())["predictions"]
    original = {s: raw[s] for s in frames}
    flipped = json.loads((ROOT / "ft2-flipped-live.json").read_text())
    base = json.loads((ROOT / "base-val.json").read_text())["predictions"]
    variants = {
        "original": original,
        "flipped": flipped,
        "fused": {s: fuse(original[s], flipped[s]) for s in frames},
        "agreement": {s: agreement(original[s], base[s]) for s in frames},
        "selective": {s: agreement(original[s], base[s]) if needs_check(original[s])
                      else original[s] for s in frames},
        "verify_top": {s: agreement([max(original[s], key=lambda p: p[4])], base[s])
                       if needs_check(original[s]) else original[s] for s in frames},
        "learned": fit_predict(train_predictions, train, original),
    }
    if (ROOT / "people-train-live.json").exists():
        people = {s: boxes for split in ("train", "val")
                  for s, boxes in json.loads((ROOT / f"people-{split}-live.json").read_text()).items()}
        if people.keys() != train.keys() | frames.keys():
            raise ValueError("Incomplete person predictions")
        variants["with_people"] = fit_predict(train_predictions, train, original, people)
    print(json.dumps({k: cross_validate(groups, frames, v) for k, v in variants.items()}, indent=2))

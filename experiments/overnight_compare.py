"""Compare two saved overnight_eval results on the same frames and labels."""
import argparse
import json
import math
from pathlib import Path

from experiments.overnight_eval import FIXED_THRESHOLD, load_split, strongest_metrics

FRAME_TYPES_PATH = Path("local-data/frame-types.json")
ROOT = Path("local-data/indexed-30")
MATCHES_PATH = Path("splits/matches.json")
GROUPS = ("live", "replay")


def _hit(stem, predictions, frames, threshold):
    """Whether this labelled frame gets a hit under strongest_metrics."""
    if not frames[stem]["boxes"]:
        return False
    return strongest_metrics([stem], predictions, frames, threshold)["tp"] == 1


def _paired(stems, baseline, candidate, frames, threshold):
    gains = losses = 0
    for stem in stems:
        before = _hit(stem, baseline, frames, threshold)
        after = _hit(stem, candidate, frames, threshold)
        gains += int(after and not before)
        losses += int(before and not after)
    return {"gains": gains, "losses": losses}


def _threshold_entry(stems, frame_types, baseline, candidate, frames, threshold):
    groups = {}
    for group in GROUPS:
        group_stems = [stem for stem in stems if frame_types[stem] == group]
        groups[group] = {
            "baseline": strongest_metrics(
                group_stems, baseline, frames, threshold),
            "candidate": strongest_metrics(
                group_stems, candidate, frames, threshold),
            "paired": _paired(
                group_stems, baseline, candidate, frames, threshold),
        }
    return {
        "threshold": threshold,
        "groups": groups,
        "paired": _paired(stems, baseline, candidate, frames, threshold),
    }


def _saved_threshold(result):
    selection = result.get("selection")
    if selection not in {"validation_optimum", "frozen_test"}:
        raise ValueError(f"Unsupported selection: {selection!r}")
    threshold = result.get("threshold")
    if (not isinstance(threshold, (int, float)) or isinstance(threshold, bool)
            or not math.isfinite(threshold)):
        raise ValueError(f"Invalid saved threshold: {threshold!r}")
    return selection, threshold


def compare(baseline, candidate, frame_types, frames):
    """Return per-frame-type counts at saved thresholds and fixed .17."""
    for field in ("split", "imgsz", "images"):
        if baseline.get(field) != candidate.get(field):
            raise ValueError(
                f"{field} mismatch: {baseline.get(field)!r} != "
                f"{candidate.get(field)!r}")
    split = baseline["split"]
    base_pred = baseline.get("predictions")
    cand_pred = candidate.get("predictions")
    if not isinstance(base_pred, dict) or not isinstance(cand_pred, dict):
        raise ValueError("predictions must be objects")
    base_keys = set(base_pred)
    cand_keys = set(cand_pred)
    if base_keys != cand_keys:
        missing = sorted(base_keys - cand_keys)
        extra = sorted(cand_keys - base_keys)
        raise ValueError(
            f"prediction keys mismatch: missing {missing}, extra {extra}")
    if baseline["images"] != len(base_keys):
        raise ValueError(
            f"images mismatch: {baseline['images']} != {len(base_keys)} keys")
    stems = sorted(base_keys)
    for stem in stems:
        kind = frame_types.get(stem)
        if kind is None:
            raise ValueError(f"Missing frame type: {stem}")
        if kind not in GROUPS:
            raise ValueError(f"Invalid frame type for {stem}: {kind!r}")
        if stem not in frames:
            raise ValueError(f"Missing label frame: {stem}")

    selection, base_threshold = _saved_threshold(baseline)
    cand_selection, cand_threshold = _saved_threshold(candidate)
    if cand_selection != selection:
        raise ValueError(
            f"selection mismatch: {selection!r} != {cand_selection!r}")

    return {
        "split": split,
        "imgsz": baseline["imgsz"],
        "images": len(stems),
        "weights": {
            "baseline": baseline.get("weights"),
            "candidate": candidate.get("weights"),
        },
        "selection": selection,
        "frame_types": {
            group: sum(1 for stem in stems if frame_types[stem] == group)
            for group in GROUPS
        },
        "thresholds": {
            "fixed_017": _threshold_entry(
                stems, frame_types, base_pred, cand_pred, frames,
                FIXED_THRESHOLD),
            "baseline_saved": _threshold_entry(
                stems, frame_types, base_pred, cand_pred, frames,
                base_threshold),
            "candidate_saved": _threshold_entry(
                stems, frame_types, base_pred, cand_pred, frames,
                cand_threshold),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    frame_types = json.loads(FRAME_TYPES_PATH.read_text())
    split_data = load_split(baseline["split"], ROOT, MATCHES_PATH)
    frames = {
        stem: frame
        for match in split_data.values()
        for stem, frame in match["frames"].items()
    }
    print(json.dumps(compare(
        baseline, candidate, frame_types, frames), indent=2))
    return 0


if __name__ == "__main__":
    main()

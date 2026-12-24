"""Stage corrected indexed-30 frames and fine-tune the local ball detector on CPU."""

import argparse
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / "local-data/indexed-30"
MATCHES = BASE / "splits/matches.json"
WEIGHTS = BASE / "weights/yolo26s_ball_ftown.pt"
SPLITS = ("train", "val")


def stage(root, manifest, out):
    splits = json.loads(Path(manifest).read_text())["splits"]
    assignment = {}
    for split, matches in splits.items():
        for match in matches:
            prefix = match["prefix"]
            if prefix in assignment:
                raise ValueError(f"duplicate match: {prefix}")
            assignment[prefix] = split

    complete = {}
    for split in SPLITS:
        for i, match in enumerate(splits.get(split, [])):
            if (Path(root) / "reports" / f"{split}-{i}.json").is_file():
                complete[match["prefix"]] = split
    if not any(split == "train" for split in complete.values()):
        raise ValueError("no complete train matches")
    if not any(split == "val" for split in complete.values()):
        raise ValueError("no complete val matches")

    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"output directory not empty: {out}")
    for tree in ("images", "labels"):
        for split in SPLITS:
            (out / tree / split).mkdir(parents=True, exist_ok=True)

    seen = set()
    counts = dict.fromkeys(SPLITS, 0)
    for image in sorted((Path(root) / "images").glob("*.jpg")):
        if "__h" not in image.stem:
            raise ValueError(f"unexpected image name: {image.name}")
        prefix = image.stem.rsplit("__h", 1)[0]
        if prefix not in assignment:
            raise ValueError(f"unknown match image: {image.name}")
        split = complete.get(prefix)
        if split is None:
            # Test split and matches whose report is not present yet.
            continue
        label = Path(root) / "labels" / image.with_suffix(".txt").name
        if not label.is_file():
            raise ValueError(f"Missing {label}")
        converted = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"bad label line in {label}: {line!r}")
            if int(parts[0]) == 7:
                converted.append("0 " + " ".join(parts[1:]))
        (out / "labels" / split / label.name).write_text("".join(f"{box}\n" for box in converted))
        (out / "images" / split / image.name).symlink_to(image.resolve())
        counts[split] += 1
        seen.add(prefix)
    missing = set(complete) - seen
    if missing:
        raise ValueError(f"complete matches without images: {sorted(missing)}")

    config = out / "data.yaml"
    config.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n"
    )
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--time-hours", type=float, default=2.0)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--matches", type=Path, default=MATCHES)
    args = parser.parse_args(argv)
    for name in ("epochs", "imgsz", "batch", "time_hours"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.freeze < 0:
        parser.error("--freeze must be non-negative")

    weights = Path(WEIGHTS)
    if not args.stage_only:
        if "://" in str(weights):
            raise ValueError("weights must be a local file")
        if not weights.is_file():
            raise FileNotFoundError(f"local weights not found: {weights}")

    out = args.output
    counts = stage(args.root, args.matches, out)
    summary = {"counts": counts, "data": str(out / "data.yaml"), "stage_only": args.stage_only}
    if args.stage_only:
        print(json.dumps(summary, indent=2))
        return 0

    os.environ["YOLO_OFFLINE"] = "1"
    config = out / ".ultralytics"
    config.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config.resolve())
    from ultralytics import YOLO

    options = dict(
        data=str(out / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        device="cpu",
        workers=0,
        warmup_bias_lr=0.0,
        warmup_epochs=0.5,
        mosaic=0.0,
        time=args.time_hours,
        optimizer="AdamW",
        lr0=0.0001,
        lrf=0.1,
        cos_lr=True,
        amp=False,
        plots=False,
        seed=0,
        project=str((out / "runs").resolve()),
        name="ftown",
        exist_ok=False,
    )
    YOLO(str(weights)).train(**options)
    summary.update(weights=str(weights), run_dir=str(out / "runs" / "ftown"), options=options)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

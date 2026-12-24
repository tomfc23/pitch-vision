#!/usr/bin/env python3
"""Download free ball-detection datasets and publish one mixed ball-only YOLO dataset to Kaggle.

Sources (all downloaded inside the Kaggle CPU kernel, nothing stored locally):
  * SoccerNet_v3_H250 (Zenodo 7808511, CC BY 4.0)       -> train split only (ball + person -> ball)
  * Totorotibo84/pitchlens-v002 (HF, CC BY-NC 4.0)      -> audited superset of infactory ball frames
  * Totorotibo84/box2boxcam-football-ball-detection (HF, CC BY 4.0) -> train + val own footage
  * martinjolif/football-ball-detection (HF, CC BY 4.0) -> Roboflow ball frames
  * our soccernet-8class-frames train split (20 train matches only)

Output dataset `user092394/soccernet-ball-mixed-v1`: flat train/ images and labels (ball class 0),
empty label files = intentional negatives.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

SLUG = "user092394/soccernet-ball-mixed-v1"
VAL_PREFIXES = {
    'england_epl__2014-2015__2015-04-11_-_19-30_Burnley_0_-_1_Arsenal',
    'england_epl__2015-2016__2016-02-27_-_18-00_Southampton_1_-_2_Chelsea',
    'europe_uefa-champions-league__2014-2015__2014-11-04_-_22-45_Real_Madrid_1_-_0_Liverpool',
    'europe_uefa-champions-league__2015-2016__2015-09-16_-_21-45_Chelsea_4_-_0_Maccabi_Tel_Aviv',
    'europe_uefa-champions-league__2016-2017__2016-10-19_-_21-45_Paris_SG_3_-_0_Basel',
}
TEST_PREFIXES = {
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
}
HF_SOURCES = {
    "pitch": "Totorotibo84/pitchlens-v002",
    "box": "Totorotibo84/box2boxcam-football-ball-detection-dataset",
    "martin": "martinjolif/football-ball-detection",
}
H250_URL = "https://zenodo.org/records/7808511/files/YOLO.zip?download=1"
ROOT = Path("/tmp/bigball")
DATASET_SUMMARY = Path("/kaggle/working/build_summary.json")


def run(cmd, **kwargs):
    kwargs.setdefault("check", True)
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, **kwargs)


def download_h250():
    dest = Path("/tmp/h250")
    images = dest / "YOLO/train/images"
    if images.is_dir() and any(images.glob("*.jpg")):
        return dest
    archive = Path("/tmp/h250.zip")
    if not archive.is_file() or archive.stat().st_size < 2_000_000_000:
        run(["curl", "-L", "--retry", "5", "--retry-delay", "10", "-o", str(archive), H250_URL])
    print("H250 archive", archive.stat().st_size, flush=True)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if m.filename.startswith("YOLO/train/") and not m.is_dir()]
        print("extracting", len(members), "H250 train files", flush=True)
        for i, member in enumerate(members):
            zf.extract(member, dest)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(members)}", flush=True)
    archive.unlink()
    return dest


def download_hf(tag, repo):
    from huggingface_hub import snapshot_download
    dest = Path("/tmp/dl") / tag
    if not dest.is_dir() or not any(dest.rglob("*.jpg")):
        dest.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))
    return dest


def label_path_for(image):
    # 1) .txt beside the .txt/.jpg sibling style (infactory/pitch style)
    sibling = image.with_suffix(".txt")
    if sibling.is_file():
        return sibling
    # 2) images/... -> labels/... path replacement
    parts = list(image.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        candidate = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
        if candidate.is_file():
            return candidate
    # 3) images -> labels within same parent chain (e.g. train/images vs train/labels)
    for parent in image.parents:
        if parent.name == "images":
            other = parent.parent / "labels" / image.relative_to(parent).with_suffix(".txt")
            if other.is_file():
                return other
    return None


def ball_rows(label_file, ball_class=0):
    out = []
    if not label_file.is_file():
        return out
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5 and int(float(parts[0])) == ball_class:
            out.append("0 " + " ".join(parts[1:]))
    return out


def add_source(tag, images, label_for, stats, name_counter, ball_class=0):
    pos = boxes = neg = 0
    for image in images:
        label = label_for(image)
        if label is None:
            continue
        rows = ball_rows(label, ball_class)
        idx = name_counter[tag]
        name_counter[tag] += 1
        stem = f"{tag}_{idx:06d}"
        target_img = ROOT / "images/train" / f"{stem}{image.suffix.lower()}"
        target_lbl = ROOT / "labels/train" / f"{stem}.txt"
        if image.stat().st_dev == ROOT.stat().st_dev:
            os.link(image, target_img)
        else:
            shutil.copyfile(image, target_img)
        target_lbl.write_text("\n".join(rows) + ("\n" if rows else ""))
        if rows:
            pos += 1
            boxes += len(rows)
        else:
            neg += 1
    stats[tag] = {"images": pos + neg, "ball_images": pos, "boxes": boxes, "negative_images": neg}
    print(tag, stats[tag], flush=True)


def main():
    started = time.time()
    run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    if ROOT.exists():
        shutil.rmtree(ROOT)
    (ROOT / "images/train").mkdir(parents=True)
    (ROOT / "labels/train").mkdir(parents=True)
    stats = {}
    counter = Counter()

    # our own broadcast train frames (never val/test matches)
    root8 = next(Path("/kaggle/input").rglob("dataset_summary.json")).parent
    own = []
    for image in sorted((root8 / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        if prefix not in VAL_PREFIXES and prefix not in TEST_PREFIXES:
            own.append(image)
    add_source("own", own, lambda im: root8 / "labels" / (im.stem + ".txt"), stats, counter,
               ball_class=7)

    # H250 train: class 0 = ball, class 1 = person -> keep class 0 only
    h250 = download_h250()
    h_images = sorted((h250 / "YOLO/train/images").glob("*.jpg"))
    print("H250 train images:", len(h_images), flush=True)
    add_source("h250", h_images, label_path_for, stats, counter)

    for tag, repo in HF_SOURCES.items():
        local = download_hf(tag, repo)
        images = sorted([p for p in local.rglob("*")
                         if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file()])
        if tag == "box":
            images = [p for p in images if "/images/train/" in str(p) or "/images/val/" in str(p)]
        print(tag, "images found:", len(images), flush=True)
        add_source(tag, images, label_path_for, stats, counter)

    summary = {
        "sources": stats,
        "total_images": sum(s["images"] for s in stats.values()),
        "total_ball_images": sum(s["ball_images"] for s in stats.values()),
        "total_boxes": sum(s["boxes"] for s in stats.values()),
        "total_negative_images": sum(s["negative_images"] for s in stats.values()),
        "elapsed_s": round(time.time() - started),
    }
    assert summary["total_images"] > 20000, summary
    assert summary["total_boxes"] > 10000, summary

    # labels sanity: every line is class 0 with 4 values in [0,1]
    bad = 0
    for label in (ROOT / "labels/train").glob("*.txt"):
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5 or parts[0] != "0" or not all(0 <= float(v) <= 1 for v in parts[1:]):
                bad += 1
    assert bad == 0, f"{bad} bad label rows"
    print(json.dumps(summary, indent=2), flush=True)

    upload = Path("/tmp/ballup")
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir(parents=True)
    with zipfile.ZipFile(upload / "images.zip", "w", zipfile.ZIP_STORED) as zf:
        for path in sorted((ROOT / "images/train").iterdir()):
            zf.write(path, f"train/{path.name}")
    with zipfile.ZipFile(upload / "labels.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((ROOT / "labels/train").iterdir()):
            zf.write(path, f"train/{path.name}")
    (upload / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (upload / "data.yaml").write_text(
        "path: /tmp/bigball\ntrain: images/train\nval: images/train\nnames:\n  0: ball\n")
    json.dump({
        "title": "soccernet ball mixed v1",
        "id": SLUG,
        "licenses": [{"name": "other", "additionalInfo": "Mixed CC BY 4.0 / CC BY-NC 4.0 / SoccerNet terms; research use"}],
        "description": "Ball-only YOLO dataset mixing free public sources: SoccerNet_v3_H250 train (CC BY 4.0), "
                       "pitchlens-v002 (CC BY-NC 4.0), box2boxcam train+val (CC BY 4.0), martinjolif football ball "
                       "detection (CC BY 4.0), and our 8class broadcast train frames.",
    }, open(upload / "dataset-metadata.json", "w"), indent=1)
    assert not [p for p in upload.iterdir() if p.is_dir()]
    print("upload payload:", [(p.name, round(p.stat().st_size / 1e6, 1)) for p in upload.iterdir()], flush=True)

    env = dict(os.environ)
    if not env.get("KAGGLE_API_TOKEN") and os.path.exists("/etc/secrets/kaggle/api-v1-token"):
        env["KAGGLE_API_TOKEN"] = Path("/etc/secrets/kaggle/api-v1-token").read_text().strip()
    run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], env=env)
    status = subprocess.run(["kaggle", "datasets", "status", SLUG], capture_output=True, text=True, env=env)
    action = "version" if status.returncode == 0 else "create"
    cmd = ["kaggle", "datasets", action, "-p", str(upload), "-q"]
    if action == "version":
        cmd += ["-m", "mixed ball sources v1"]
    run(cmd, env=env)
    summary["dataset_action"] = action
    summary["upload_mb"] = round(sum(p.stat().st_size for p in upload.iterdir()) / 1e6, 1)
    DATASET_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

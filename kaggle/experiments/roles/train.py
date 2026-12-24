#!/usr/bin/env python3
"""Experiment: 5-class role detector from SN-Tracking-2023 gameinfo.ini tracklet roles.

The tracker YOLO26s was trained on single-class "person" boxes, and those boxes included the ball
(gt.txt labels every row -1, ball tracklets included). Here track IDs are joined to the role strings
in gameinfo.ini (player / goalkeeper / referee / staff / ball), every third train frame is used, and
the model is fine-tuned from the person checkpoint and scored both on held-out SN-Tracking test games
and on the broadcast 8-class test frames (collapsed to the same 5 classes).

    python train.py     # on Kaggle GPU: tracking-yolo + person weights + 8class frames attached
"""

import concurrent.futures
import json
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

REPO = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/"
CLASSES = ["player", "goalkeeper", "referee", "staff", "ball"]
# broadcast 8-class labels (player L/R, GK L/R, main/side ref, staff, ball) -> role class
BROADCAST_TO_ROLE = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 4}
TEST_PREFIXES = {
    'england_epl__2014-2015__2015-05-17_-_18-00_Manchester_United_1_-_1_Arsenal',
    'europe_uefa-champions-league__2014-2015__2015-03-10_-_22-45_Real_Madrid_3_-_4_Schalke',
    'france_ligue-1__2016-2017__2016-11-30_-_23-00_Paris_SG_2_-_0_Angers',
    'italy_serie-a__2015-2016__2015-09-27_-_21-45_Inter_1_-_4_Fiorentina',
    'spain_laliga__2014-2015__2015-05-09_-_19-00_Barcelona_2_-_0_Real_Sociedad',
}
TRAIN_STRIDE = 3
VAL_STRIDE = 2
VAL_GAMES = 6


def role_class(value):
    role = value.split(";", 1)[0].strip().lower()
    if role.startswith("player"):
        return 0
    if role.startswith("goalkeeper"):
        return 1
    if role.startswith("referee"):
        return 2
    if role in ("other", "staff", "staff member"):
        return 3
    if role.startswith("ball"):
        return 4
    return None


def parse_gameinfo(text):
    roles = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("trackletID_"):
            continue
        key, value = line.split("=", 1)
        roles[int(key[len("trackletID_"):])] = role_class(value)
    return roles


def parse_seqinfo(text):
    width = int(re.search(r"imWidth\s*=\s*(\d+)", text).group(1))
    height = int(re.search(r"imHeight\s*=\s*(\d+)", text).group(1))
    return width, height


def convert_gt(text, roles, width, height):
    """MOT gt.txt rows -> {frame: [label line, ...]} with role ids; mark==0 rows are skipped."""
    per_frame = {}
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 8:
            continue
        frame, track = int(float(parts[0])), int(float(parts[1]))
        x, y, w, h = (float(v) for v in parts[2:6])
        mark = float(parts[6])
        cls = roles.get(track)
        if mark == 0 or cls is None or w <= 0 or h <= 0:
            continue
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        nw, nh = w / width, h / height
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
            continue
        per_frame.setdefault(frame, []).append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return per_frame


def convert_broadcast_labels(text):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        if cls in BROADCAST_TO_ROLE:
            rows.append(f"{BROADCAST_TO_ROLE[cls]} " + " ".join(parts[1:]))
    return "\n".join(rows) + ("\n" if rows else "")


def _range(url, start, end, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as response:
                data = response.read()
            if len(data) == end - start + 1:
                return data
            raise IOError(f"short range read {len(data)} != {end - start + 1}")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def _size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        content_range = response.headers.get("Content-Range")
        if content_range and "/" in content_range:
            return int(content_range.rsplit("/", 1)[1])
        return int(response.headers["Content-Length"])


def zip_index(url):
    """Central directory of a (possibly zip64) remote zip: [{name, offset, size, method}...]."""
    size = _size(url)
    tail = _range(url, max(0, size - 65536), size - 1)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("no EOCD")
    _, _, _, _, total, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", tail[end:end + 22])
    if cd_offset == 0xFFFFFFFF or total == 0xFFFF or cd_size == 0xFFFFFFFF:
        loc = tail[end - 20:end]
        _, _, off64, _ = struct.unpack("<IIQI", loc)
        record = _range(url, off64, off64 + 55)
        _, _, _, _, _, _, _, total, cd_size, cd_offset = struct.unpack("<IQHHIIQQQQ", record)
    cd = _range(url, cd_offset, cd_offset + cd_size - 1)
    entries, p = [], 0
    while p < len(cd) - 4 and cd[p:p + 4] == b"PK\x01\x02":
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        comp, csize, usize, nlen, elen, clen, lho = (
            fields[4], fields[8], fields[9], fields[10], fields[11], fields[12], fields[16])
        name = cd[p + 46:p + 46 + nlen].decode()
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if lho == 0xFFFFFFFF or csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:
            q = 0
            while q < len(extra) - 4:
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    values, k = extra[q + 4:q + 4 + hsz], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", values[k:k + 8])[0]
                        k += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", values[k:k + 8])[0]
                        k += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack("<Q", values[k:k + 8])[0]
                        k += 8
                q += 4 + hsz
        entries.append({"name": name, "offset": lho, "size": csize, "method": comp})
        p += 46 + nlen + elen + clen
    return entries


def read_zip_entry(url, entry):
    header = _range(url, entry["offset"], entry["offset"] + 29)
    _, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", header)
    start = entry["offset"] + 30 + nlen + elen
    data = _range(url, start, start + entry["size"] - 1)
    if entry["method"] == 8 or method == 8:
        return zlib.decompress(data, -15)
    return data


def fetch_games(split, wanted):
    """Fetch seqinfo.ini, gameinfo.ini and gt/gt.txt for the wanted SNMOT games."""
    url = REPO + split + ".zip"
    entries = [e for e in zip_index(url) if e["name"].startswith(split + "/")]
    by_game = {}
    for e in entries:
        parts = e["name"].split("/")
        if len(parts) == 4 and parts[1] in wanted and parts[2] in ("gt",) and parts[3] == "gt.txt":
            by_game.setdefault(parts[1], {})["gt"] = e
        if len(parts) == 3 and parts[1] in wanted and parts[2] in ("seqinfo.ini", "gameinfo.ini"):
            by_game.setdefault(parts[1], {})[parts[2]] = e

    def fetch(game):
        item = by_game[game]
        return (game,
                read_zip_entry(url, item["seqinfo.ini"]).decode(),
                read_zip_entry(url, item["gameinfo.ini"]).decode(),
                read_zip_entry(url, item["gt"]).decode())

    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(fetch, sorted(by_game)))
    return {game: (parse_seqinfo(seq), parse_gameinfo(info), convert_gt(gt, parse_gameinfo(info), *parse_seqinfo(seq)))
            for game, seq, info, gt in rows}


def locate_images_root():
    for path in sorted(Path("/kaggle/input").rglob("images")):
        if path.is_dir() and (path / "train").is_dir() and (path / "test").is_dir():
            return path
    sys.exit("tracking images root not found under /kaggle/input")


def locate_eightclass():
    summary = next(Path("/kaggle/input").rglob("dataset_summary.json"))
    return summary.parent


def write_data_yaml(root, train_rel, val_rel):
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: {train_rel}\nval: {val_rel}\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)))


def stage_roles():
    images_root = locate_images_root()
    train_games = sorted(p.name for p in (images_root / "train").iterdir() if p.is_dir())
    test_games = sorted(p.name for p in (images_root / "test").iterdir() if p.is_dir())
    val_games = test_games[::max(1, len(test_games) // VAL_GAMES)][:VAL_GAMES]
    data = {}
    data.update(fetch_games("train", set(train_games)))
    data.update(fetch_games("test", set(val_games)))

    root = Path("/tmp/roles")
    if root.exists():
        shutil.rmtree(root)
    counts = Counter()
    frames = Counter()
    for split, games, stride, source in (
            ("train", train_games, TRAIN_STRIDE, "train"),
            ("val", val_games, VAL_STRIDE, "test")):
        for game in games:
            (width, height), _, per_frame = data[game]
            label_dir = root / "labels" / split / game
            image_dir = root / "images" / split / game
            label_dir.mkdir(parents=True, exist_ok=True)
            image_dir.mkdir(parents=True, exist_ok=True)
            images = sorted((images_root / source / game).glob("*.jpg"))
            for index, image in enumerate(images):
                if index % stride:
                    continue
                frame = int(image.stem)
                rows = per_frame.get(frame)
                if not rows:
                    continue
                (label_dir / f"{image.stem}.txt").write_text("\n".join(rows) + "\n")
                (image_dir / image.name).symlink_to(image)
                frames[split] += 1
                for row in rows:
                    counts[(split, CLASSES[int(row.split()[0])])] += 1
        write_data_yaml(root, "images/train", "images/val")
    print("role dataset:", dict(frames), flush=True)
    print("boxes:", {f"{s}/{c}": counts[(s, c)] for s in ("train", "val") for c in CLASSES}, flush=True)
    assert frames["train"] > 1000 and frames["val"] > 1000
    # staff is very rare (483 train boxes) and absent from the sampled val games
    assert all(counts[("val", c)] > 0 for c in ("player", "goalkeeper", "referee", "ball")), counts
    return root


def stage_broadcast():
    root8 = locate_eightclass()
    out = Path("/tmp/roles_broadcast")
    if out.exists():
        shutil.rmtree(out)
    (out / "images" / "val").mkdir(parents=True)
    (out / "labels" / "val").mkdir(parents=True)
    n = 0
    for image in sorted((root8 / "images").glob("*.jpg")):
        prefix = image.stem.rsplit("__h", 1)[0]
        if prefix not in TEST_PREFIXES:
            continue
        label = root8 / "labels" / image.with_suffix(".txt").name
        (out / "labels" / "val" / label.name).write_text(
            convert_broadcast_labels(label.read_text()))
        (out / "images" / "val" / image.name).symlink_to(image)
        n += 1
    assert n == 402, n
    write_data_yaml(out, "images/val", "images/val")
    return out


def box_report(metrics, names):
    box = metrics.box
    per_class = {}
    for i, class_id in enumerate(box.ap_class_index):
        per_class[names[int(class_id)]] = dict(zip(
            ("precision", "recall", "mAP50", "mAP50_95"), map(float, box.class_result(i))))
    return {"mAP50": float(box.map50), "mAP50_95": float(box.map), "per_class": per_class}


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import torch
    import ultralytics
    from ultralytics import YOLO

    weights = next(Path("/kaggle/input").rglob("yolo26s_person.pt"))
    roles_root = stage_roles()
    broadcast_root = stage_broadcast()
    print(f"staged in {time.time() - started:.0f}s, ultralytics {ultralytics.__version__}", flush=True)

    model = YOLO(str(weights))
    model.train(
        data=str(roles_root / "data.yaml"), imgsz=960, batch=16, workers=4, device=0,
        epochs=12, time=1.5, patience=6, freeze=10, optimizer="AdamW", lr0=0.001, cos_lr=True,
        fliplr=0.5, scale=0.3, mosaic=0.5, close_mosaic=2, hsv_h=0.02, hsv_s=0.4, hsv_v=0.4,
        amp=True, seed=0, plots=False, project="/tmp/runs", name="roles",
    )
    best = Path(model.trainer.best)
    print("training done:", best, "elapsed", round(time.time() - started), "s", flush=True)

    output = Path("/kaggle/working")
    output.mkdir(exist_ok=True)
    shutil.copyfile(best, output / "yolo26s_role5.pt")
    shutil.copyfile(model.trainer.save_dir / "results.csv", output / "results.csv")

    report = {
        "ultralytics": ultralytics.__version__,
        "classes": CLASSES,
        "train_frames": len(list((roles_root / "images/train").rglob("*.jpg"))),
        "val_frames": len(list((roles_root / "images/val").rglob("*.jpg"))),
        "elapsed_s": round(time.time() - started),
    }
    best_model = YOLO(str(output / "yolo26s_role5.pt"))
    val_metrics = best_model.val(data=str(roles_root / "data.yaml"), split="val", imgsz=960,
                                 batch=16, device=0, project="/tmp/runs", name="val_roles")
    report["sn_tracking_val"] = box_report(val_metrics, CLASSES)
    bc_metrics = best_model.val(data=str(broadcast_root / "data.yaml"), split="val", imgsz=960,
                                batch=16, device=0, project="/tmp/runs", name="val_broadcast")
    report["broadcast_test"] = box_report(bc_metrics, CLASSES)

    sample = next((broadcast_root / "images/val").glob("*.jpg"))
    import numpy as np
    import cv2
    frame = cv2.imread(str(sample))
    for _ in range(5):
        best_model.predict(frame, imgsz=960, device=0, half=True, verbose=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        best_model.predict(frame, imgsz=960, device=0, half=True, verbose=False)
    torch.cuda.synchronize()
    report["latency_ms_per_frame_batch1_960"] = round(1000 * (time.perf_counter() - t0) / 30, 2)

    (output / "role5_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

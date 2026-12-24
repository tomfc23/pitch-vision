#!/usr/bin/env python3
"""Experiment: person detector accuracy vs inference speed on T4.

Scores yolo26s_person.pt at 640/800/960/1280 on a held-out SN-Tracking test subset, then measures
batch-1 latency and batch-16 throughput (PyTorch fp16/fp32), and attempts TensorRT fp16 / int8 engines.
The goal is a Pareto table: mAP50 / mAP50-95 / recall against ms per frame.

    python bench.py     # on Kaggle GPU: tracking-yolo + person weights attached
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SIZES = (640, 800, 960, 1280)
VAL_GAMES = 6
VAL_STRIDE = 2


def locate(tree):
    for path in sorted(Path("/kaggle/input").rglob(tree)):
        if path.is_dir() and (path / "train").is_dir() and (path / "test").is_dir():
            return path
    sys.exit(f"no {tree} root with train/test under /kaggle/input")


def stage_val():
    images_root, labels_root = locate("images"), locate("labels")
    games = sorted(p for p in (images_root / "test").iterdir() if p.is_dir())
    step = max(1, len(games) // VAL_GAMES)
    picked = games[::step][:VAL_GAMES]
    root = Path("/tmp/speed_val")
    if root.exists():
        shutil.rmtree(root)
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    count = 0
    for game in picked:
        for index, image in enumerate(sorted(game.glob("*.jpg"))):
            if index % VAL_STRIDE:
                continue
            label = labels_root / "test" / game.name / (image.stem + ".txt")
            if not label.is_file():
                continue
            name = f"{game.name}__{image.name}"
            (root / "images" / name).symlink_to(image)
            (root / "labels" / f"{game.name}__{label.name}").symlink_to(label)
            count += 1
    yaml_path = root / "data.yaml"
    yaml_path.write_text(f"path: {root}\ntrain: images\nval: images\nnames:\n  0: person\n")
    print(f"val subset: {count} frames from {[g.name for g in picked]}", flush=True)
    assert count > 500
    return yaml_path, count


def box_metrics(metrics):
    box = metrics.box
    speeds = {}
    for key, value in (getattr(metrics, "speed", None) or {}).items():
        try:
            speeds[key] = round(float(value), 2)
        except (TypeError, ValueError):
            pass
    return {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4),
            "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
            "val_speed": speeds}


def time_latency(model, image, imgsz, half, torch):
    for _ in range(5):
        model.predict(image, imgsz=imgsz, device=0, half=half, verbose=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(40):
        model.predict(image, imgsz=imgsz, device=0, half=half, verbose=False)
    torch.cuda.synchronize()
    return round(1000 * (time.perf_counter() - start) / 40, 2)


def time_throughput(model, images, imgsz, half, batch=16):
    list(model.predict(source=images[:batch], imgsz=imgsz, device=0, half=half,
                       batch=batch, stream=True, verbose=False))
    start = time.perf_counter()
    for _ in model.predict(source=images, imgsz=imgsz, device=0, half=half,
                           batch=batch, stream=True, verbose=False):
        pass
    return round(1000 * (time.perf_counter() - start) / len(images), 2)


def main():
    started = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4,<8.5"], check=True)
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    weights = next(Path("/kaggle/input").rglob("yolo26s_person.pt"))
    yaml_path, frames = stage_val()
    model = YOLO(str(weights))
    report = {"ultralytics": ultralytics.__version__, "weights": weights.name,
              "val_frames": frames, "accuracy": {}, "latency_ms_batch1": {},
              "throughput_ms_per_frame_batch16": {}, "exports": {}}

    for size in SIZES:
        metrics = model.val(data=str(yaml_path), imgsz=size, batch=16, split="val", device=0,
                            project="/tmp/val", name=f"torch_{size}", plots=False, verbose=False)
        report["accuracy"][f"torch_{size}"] = box_metrics(metrics)
        print("accuracy", size, report["accuracy"][f"torch_{size}"], flush=True)

    sample = cv2.imread(str(next(Path("/tmp/speed_val/images").glob("*.jpg"))))
    images = [sample] * 64
    for size in SIZES:
        report["latency_ms_batch1"][f"torch_fp16_{size}"] = time_latency(
            model, sample, size, True, torch)
    report["latency_ms_batch1"]["torch_fp32_960"] = time_latency(model, sample, 960, False, torch)
    for size in (640, 960, 1280):
        report["throughput_ms_per_frame_batch16"][f"torch_fp16_{size}"] = time_throughput(
            model, images, size, True)
        print("latency/throughput", size,
              report["latency_ms_batch1"].get(f"torch_fp16_{size}"),
              report["throughput_ms_per_frame_batch16"].get(f"torch_fp16_{size}"), flush=True)

    output = Path("/kaggle/working")
    output.mkdir(exist_ok=True)
    shutil.copyfile(weights, output / "yolo26s_person.pt")

    writable_weights = Path("/tmp/yolo26s_person.pt")
    shutil.copyfile(weights, writable_weights)

    def try_export(name, **kwargs):
        try:
            exporter = YOLO(str(writable_weights))
            engine = exporter.export(format="engine", device=0, workspace=4, verbose=False, **kwargs)
            engine = str(engine)
            shutil.copyfile(engine, output / Path(engine).name)
            trt = YOLO(engine)
            info = {"engine": Path(engine).name,
                    "latency_ms_batch1": time_latency(trt, sample, kwargs["imgsz"], kwargs.get("half", True), torch),
                    "throughput_ms_per_frame_batch16": time_throughput(
                        trt, images, kwargs["imgsz"], kwargs.get("half", True))}
            val = trt.val(data=str(yaml_path), imgsz=kwargs["imgsz"], batch=16, split="val",
                          device=0, project="/tmp/val", name=name, plots=False, verbose=False)
            info["accuracy"] = box_metrics(val)
            report["exports"][name] = info
            print("export", name, info, flush=True)
        except Exception as exc:  # noqa: BLE001 - an export failure is a result, not a crash
            report["exports"][name] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            print("export failed", name, report["exports"][name], flush=True)

    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tensorrt"], check=True,
                       timeout=300)
        report["tensorrt_install"] = "ok"
    except Exception as exc:  # noqa: BLE001
        report["tensorrt_install"] = f"{type(exc).__name__}: {exc}"[:300]
    try_export("tensorrt_fp16_960", imgsz=960, half=True)
    try_export("tensorrt_fp16_640", imgsz=640, half=True)
    try_export("tensorrt_int8_960", imgsz=960, half=True, int8=True, data=str(yaml_path))
    report["elapsed_s"] = round(time.time() - started)

    (output / "speed_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

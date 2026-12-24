# Pitch Vision

Track people in 25 fps football broadcasts, attach roles and anonymous kit colours, and emit ball candidates. [Architecture](docs/architecture.md) · [Remaining work](docs/roadmap.md)

## Current selection · 22 December 2026

| Stage | Selection | Evidence |
|---|---|---|
| Live wide shots | Normalized MobileNetV3, shot score ≥ 0.4 (PyTorch) | Clean val/test precision .926/.945 recall .998/.913 F1 .961/.929; reviewed passages outperform old gate |
| People | YOLO26s at 960 + tuned ByteTrack | Full detector AP50 .946; 24.6% fewer ID switches in tracker recheck |
| Roles | Five-class broadcast detector matched to tracks | .534 mAP50 on 402 broadcast frames |
| Teams | Offline CIELAB per-track medians + 2-means | Full-clip `(shot, track_id)` medians, unweighted Lab, outlier-track trim and GK nearest-centroid heuristic |
| Ball | `yolo26s_ball_indexed.pt`, confidence 0.22557 | [Test AP50 .669; live centre F1 .796](docs/overnight.md) |

These are separate component results. The eight-class run is historical. Training scripts and their Kaggle metadata remain at their original paths.

## v1.0 runtime

- **Cut detection (`gate/cuts.py`):** downscaled pixel mean-abs-diff is paired with HSV colour-histogram correlation (`HISTCMP_CORREL`) on the thumbnail; an automatic hard cut requires both a dominant pixel jump and a correlation drop, so fast pans across the same pitch do not trigger false cuts.
- **Batched YOLO and strided roles (`pipeline.py`):** accepted frames are buffered within each shot segment into mini-batches (default `batch_size=16`) while preserving frame order and sequential ByteTrack updates. The `role5` detector runs every `ROLE_STRIDE` frames (default `5`) with per-`(shot, track_id)` majority-voted roles and `null` fallback.
- **Decoupled kit features (`kits/features.py`):** runtime has zero imports from `kaggle/`. Torso crops use an OpenCV HSV grass mask (`H ∈ [35, 85]`, `S ≥ 40`, `V ≥ 40`) and emit per-player `kit_rgb` in JSONL.
- **Offline kit clustering (`possession.py`):** converts `kit_rgb` to unweighted CIELAB `[L*, a*, b*]`, aggregates per-`(shot, track_id)` medians, fits 2-means with iterative outlier-track trimming (`< 15%` cluster drop + refit, assigning all tracks to nearest final centroid), then applies the GK nearest-centroid heuristic.
- **Touch-to-possession state machine (`control.py`):** strict 3-frame sole-player touch rule (`observed` ball starts a touch; `interpolated` ball can maintain an active run) feeds a team-possession state machine that holds across passes and short missing-ball gaps (`MAX_POSSESSION_GAP=50`), resetting on an opponent touch, shot cut, or long gap.

## v1.0 3-Clip Held-Out Test Benchmark

| Clip | Match (split, start) | Accepted | Cuts / shots | Pipeline s (fps) | Possession s | Ball obs / interp / total; max gap | Kit T0 / T1 | Touch-only | State possession (T0 / T1) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Barcelona 2–0 Real Sociedad (La Liga, test, 10:00) | 1007 (67.1%) | 7 / 8 | 748.5 (2.00) | 1.54 | 66.4% / 13.2% / 79.6%; 51f | 49.4% / 50.6% | 13.9% | 82.1% (67.5% / 14.6%) |
| 2 | Inter 1–4 Fiorentina (Serie A, test, 10:00) | 825 (55.0%) | 6 / 7 | 511.9 (2.93) | 1.81 | 86.1% / 4.2% / 90.3%; 20f | 43.2% / 56.8% | 7.9% | 86.9% (52.4% / 34.5%) |
| 3 | Paris SG 2–0 Angers (Ligue 1, test, 10:00) | 350 (23.3%) | 4 / 5 | 226.9 (6.61) | 1.29 | 84.0% / 6.3% / 90.3%; 14f | 57.0% / 43.0% | 26.6% | 78.0% (14.0% / 64.0%) |
| **Pooled** | **3 held-out test clips (60 s each, 25 fps)** | **2182 (48.5%)** | **17 / 20** | **1487.3 (3.03)** | **4.64** | **76.7% / 8.7% / 85.4%; 51f** | **48.6% / 51.4%** | **13.7%** | **83.3% (53.2% / 30.1%)** |

Caveats:
- CPU-only benchmark (AMD Ryzen 5 PRO 4650U, no CUDA); wall times are not comparable to GPU runs.
- Clips come from held-out test-split matches; Team 0/1 are anonymous per-clip kit clusters.
- Current runtime test suite: `40 passed` (`uv run pytest -q`).

## Offline tracking and possession

After running the indexed detector, use `uv run python possession.py indexed.jsonl tracked.jsonl` to add ball positions, offline kit teams and touch-to-possession estimates. Supply `--frames N` with the total source frame count to count skipped footage. See [rules, output and benchmark](docs/possession.md). Team numbers are anonymous kit groups.

The pipeline uses the [normalized Kaggle gate](docs/gate-retrain.md) (`weights/track_gate_v2_normalized.pt`) with automatic hard-cut detection, one-second gate sampling and smoothing by default. See [camera-gate](docs/camera-gate.md).

## Run locally

This workspace has a CPU `.venv` and private `weights/` directory. Keep the weights and footage private. To recreate the environment, use Python 3.12 and install the [verified checkpoints](docs/models.md) separately. Keep the Kaggle CLI in its own environment to avoid shadowing the local `kaggle/` scripts.

```sh
uv venv --python 3.12
uv pip install --torch-backend cpu -r requirements.txt pytest
uv run pytest -q
```

The default gate runs in PyTorch on normalized inputs. The old `weights/track_gate_v1.pt` and `weights/gate.onnx` remain for rollback and are not selected automatically.

From the project root, choose **one** input form and a new output filename. The first example requires a single continuous camera shot. For an entire half supply the matching SoccerNet camera file and half number.

```sh
uv run python pipeline.py shot.mp4 shot.jsonl
uv run python pipeline.py shot.mp4 shot.jsonl --annotate   # also writes shot_annotated.mp4
uv run python pipeline.py 1_720p.mkv half1.jsonl --cameras Labels-cameras.json --half 1
```

### Annotated output

`--annotate` overlays tracked people (ID and role) and ball candidates on accepted frames in `<video>_annotated.mp4`, keeping the full original timeline with rejected frames unannotated. Colours: green player, cyan goalkeeper, yellow referee, magenta staff, red ball. Actual frame (Manchester United–Arsenal) annotated by `pipeline.py --annotate`:

![Annotated pipeline preview](assets/pipeline-annotated-example.jpg)

The default pipeline uses the locally trained `yolo26s_ball_indexed.pt` at confidence 0.22557 and returns at most one ball per accepted frame; see [training and evaluation](docs/overnight.md). Use `--batch-size` (default 16) and `--role-stride` (default 5) to tune the batched detector buffer and `role5` decimation. On the ThinkPad prefix inference with `dev-job --name soccer-inference --memory 1500M --max-memory 2500M --` for the CPU setup. The CLI writes only accepted frames. A successful run can be empty if the gate rejects all shots. Discard incomplete output after a failed run.

## Evidence and data

- [Checkpoint sources and checksums](docs/models.md) · [Dataset versions and restrictions](docs/datasets.md)
- [Model choices and speed tests](docs/experiments.md) · [Ball experiments](docs/ball-detection.md) · [Full-half end-to-end run](docs/fullhalf-e2e.md)
- [Original data builds and label corrections](docs/data-history.md) · [Eight-class diagnosis](docs/eight-class-diagnosis.md)

The [continuous-play pilot](docs/continuous-play.md) surfaced a timing issue. The [four-match follow-up](docs/validation.md) covers training alignment, a filter for balls entering person tracks, and confidence selection on separate validation footage. [Local fine-tuning](docs/overnight.md) uses the corrected 30-match rebuild. The private v3 dataset and original checkpoints are unchanged.

For a local rebuild, use `python kaggle/tracking/build_class_dataset.py --source DIR --output NEW_DIR` with FFmpeg, ffprobe and the flat private source files. The builder maps 25 fps frame indices to video timestamps so gaps in the opening seconds do not shift the labels. The no-argument workflow publishes on Kaggle.

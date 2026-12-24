# Soccer CV

Track people in 25 fps football broadcasts, attach roles and anonymous kit colours, and emit ball candidates. [Status dashboard](status.html) · [Architecture](docs/architecture.md) · [Remaining work](docs/roadmap.md)

## Current selection · 22 December 2026

| Stage | Selection | Evidence |
|---|---|---|
| Live wide shots | Normalized MobileNetV3, shot score ≥ 0.4 (PyTorch) | Clean val/test precision .926/.945 recall .998/.913 F1 .961/.929; reviewed passages outperform old gate |
| People | YOLO26s at 960 + tuned ByteTrack | Full detector AP50 .946; 24.6% fewer ID switches in tracker recheck |
| Roles | Five-class broadcast detector matched to tracks | .534 mAP50 on 402 broadcast frames |
| Teams | Grass-filtered torso RGB + KMeans | 82.5% with labelled crops and best mapping per half; runtime accuracy unknown |
| Ball | `yolo26s_ball_indexed.pt`, confidence 0.22557 | [Test AP50 .669; live centre F1 .796](docs/overnight.md) |

These are separate component results. The eight-class run is historical. Training scripts and their Kaggle metadata remain at their original paths.

## Offline tracking and possession

After running the indexed detector, use `.venv/bin/python possession.py indexed.jsonl tracked.jsonl` to add ball positions and conservative control estimates. Supply `--frames N` with the total source frame count to count skipped footage. See [rules, output and benchmark](docs/possession.md). Team numbers are anonymous kit groups.

The pipeline uses the [normalized Kaggle gate](docs/gate-retrain.md) (`weights/track_gate_v2_normalized.pt`) with automatic hard-cut detection, one-second gate sampling and smoothing by default. See [camera-gate](docs/camera-gate.md).

## Run locally

This workspace has a CPU `.venv` and private `weights/` directory. Keep the weights and footage private. To recreate the environment, use Python 3.12 and install the [verified checkpoints](docs/models.md) separately. Keep the Kaggle CLI in its own environment to avoid shadowing the local `kaggle/` scripts.

```sh
uv venv --python 3.12
uv pip install --torch-backend cpu -r requirements.txt pytest
.venv/bin/python -m pytest -q
```

The default gate runs in PyTorch on normalized inputs. The old `weights/track_gate_v1.pt` and `weights/gate.onnx` remain for rollback and are not selected automatically.

From the project root, choose **one** input form and a new output filename. The first example requires a single continuous camera shot. For an entire half supply the matching SoccerNet camera file and half number.

```sh
.venv/bin/python pipeline.py shot.mp4 shot.jsonl
.venv/bin/python pipeline.py 1_720p.mkv half1.jsonl --cameras Labels-cameras.json --half 1
```

The default pipeline uses the locally trained `yolo26s_ball_indexed.pt` at confidence 0.22557 and returns at most one ball per accepted frame; see [training and evaluation](docs/overnight.md). On the ThinkPad prefix inference with `dev-job --name soccer-inference --memory 1500M --max-memory 2500M --` for the CPU setup. The CLI writes only accepted frames. A successful run can be empty if the gate rejects all shots. Discard incomplete output after a failed run.

## Evidence and data

- [Checkpoint sources and checksums](docs/models.md) · [Dataset versions and restrictions](docs/datasets.md)
- [Model choices and speed tests](docs/experiments.md) · [Ball experiments](docs/ball-detection.md) · [Full-half end-to-end run](docs/fullhalf-e2e.md)
- [Original data builds and label corrections](docs/data-history.md) · [Eight-class diagnosis](docs/eight-class-diagnosis.md)

The [continuous-play pilot](docs/continuous-play.md) surfaced a timing issue. The [four-match follow-up](docs/validation.md) covers training alignment, a filter for balls entering person tracks, and confidence selection on separate validation footage. [Local fine-tuning](docs/overnight.md) uses the corrected 30-match rebuild. The private v3 dataset and original checkpoints are unchanged.

For a local rebuild, use `python kaggle/tracking/build_class_dataset.py --source DIR --output NEW_DIR` with FFmpeg, ffprobe and the flat private source files. The builder maps 25 fps frame indices to video timestamps so gaps in the opening seconds do not shift the labels. The no-argument workflow publishes on Kaggle.

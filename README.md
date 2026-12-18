# OmniGuard: warehouse video safety agent

OmniGuard watches several warehouse CCTV streams at once, flags PPE violations and aisle hazards,
double-checks the flagged moments with a vision-language model, and has an LLM write
timestamped incident briefings for the operations team.

It is a two-stage pipeline:

1. **Fast stage (every frame):** a CUDA-accelerated **YOLOv8** detector (PyTorch or a TensorRT engine)
   runs batched across all streams. Lightweight rules turn detections into candidate violations, and a
   k-of-n filter keeps only the ones that persist across frames.
2. **Slow stage (flagged events only):** a short **event clip** for each candidate goes to **NVIDIA VILA**
   via NIM for vision-language verification. Verified observations are grouped into incidents, and a
   **Nemotron** reasoning loop via NIM correlates the multi-frame evidence and files a briefing.

```mermaid
flowchart LR
  subgraph Ingest
    C1[RTSP cam 1] --> R
    C2[RTSP cam 2] --> R
    C3[RTSP cam 3] --> R
    C4[RTSP cam 4] --> R[Reader threads<br/>latest-frame, drop stale]
  end
  R --> Y[YOLOv8 batch<br/>TensorRT FP16 / CUDA]
  Y --> T[IoU tracker]
  T --> RU[Rules: PPE, aisle zones,<br/>forklift proximity]
  RU --> K[k-of-n temporal filter]
  K -- flagged only --> V[VILA via NIM<br/>event-clip verification]
  V --> A[Incident aggregator<br/>stream, kind, track]
  A --> N[Nemotron via NIM<br/>tool-calling loop]
  N --> L[(incidents.jsonl<br/>+ webhook)]
```

> **About performance numbers.** Every figure in [docs/RESULTS.md](docs/RESULTS.md) is written by
> `scripts/runpod/run_all.sh` from a real run. No GPU at hand? [docs/RUNPOD.md](docs/RUNPOD.md) walks
> through renting an L40S and running the whole measurement with one command.

## What is in here

| Piece | Where | Status |
|---|---|---|
| Multi-stream RTSP / file / webcam ingestion with reconnect and frame dropping | `omniguard/ingest.py` | unit-tested with files |
| YOLOv8 detector, batched, `.pt` or TensorRT `.engine`, class-name mapping | `omniguard/detectors/yolo.py` | needs a GPU + weights |
| Rules: missing helmet/vest (negative-class or positive-only models), aisle obstruction by zone polygon, person near forklift | `omniguard/rules.py` | unit-tested |
| IoU tracker and k-of-n persistence filter | `omniguard/tracking.py`, `rules.py` | unit-tested |
| VILA event-clip verifier (async, per-track cooldown) and optional whole-frame scan | `omniguard/vlm.py` | tested with a mock endpoint |
| Incident aggregation and Nemotron tool-calling loop with deterministic fallback | `omniguard/incidents.py` | tested with a mock endpoint |
| Throughput benchmark | `omniguard bench` | needs a GPU |
| Event-level recall / precision eval with per-kind, rare and tag slices | `omniguard/evaluation.py` | end-to-end tested on synthetic clips |
| Omniverse Replicator scene generator (occlusion, low light) | `tools/omniverse/generate_scenes.py` | **not run here**: needs Isaac Sim |
| Replicator → YOLO converter | `tools/omniverse/replicator_to_yolo.py` | unit-tested |
| Low-light / occlusion augmentation for datasets and clips | `omniguard/augment.py` | unit-tested |
| YOLOv8 fine-tuning and checkpoint comparison | `omniguard/train.py` | needs a GPU |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu,dev]"
pytest -q                                   # runs on CPU, no GPU or API key needed

export NVIDIA_API_KEY=nvapi-...             # build.nvidia.com key for VILA and Nemotron
```

### Simulate four cameras

```bash
mkdir clips && cp your_videos/{cam1,cam2,cam3,cam4}.mp4 clips/
docker compose -f deploy/docker-compose.yml up rtsp cams     # rtsp://localhost:8554/cam1..cam4
```

### Run

```bash
omniguard export-trt --weights weights/omniguard_yolov8s.pt --batch 4   # on the target GPU
omniguard run --config configs/default.yaml
tail -f outputs/incidents.jsonl
```

Edit `configs/default.yaml` for your camera URLs and aisle polygons (normalized `[x, y]` points of the
walkway floor in each view). `--no-vlm` and `--no-reasoning` turn off the slow stage.

## Model endpoints

| Role | Default | Self-hosted NIM |
|---|---|---|
| VLM verification | `nvidia/vila` at `https://ai.api.nvidia.com/v1/vlm/nvidia/vila` | `http://<host>:8000/v1/chat/completions` |
| Reasoning | `nvidia/nemotron-3-nano-30b-a3b` at `https://integrate.api.nvidia.com/v1/chat/completions` | `http://<host>:8000/v1/chat/completions` |

Both are called through a small OpenAI-compatible client, so any NIM, vLLM or similar server works.
VILA gets `clip_frames` padded crops spread across the last `clip_seconds`, with the flagged box drawn
in red on the latest frame. Crops are kept small (448 px, JPEG 80) because hosted NIM rejects large
inline images.

### The Nemotron loop

For each closed incident (or every `max_open_s` for long-running ones) Nemotron gets an overview
(stream, kind, track, start/end, observation count, VILA yes/no counts, sample VILA notes) and three
tools:

- `get_observations(limit)`: the frame-level evidence, sampled evenly
- `get_recent_incidents(minutes)`: what was already filed on this camera, to spot repeats
- `file_incident(title, severity, summary, recommended_action, false_positive)`: ends the loop

It has `max_steps` turns; on the last one `file_incident` is forced. If the endpoint fails, a
deterministic template fills the entry instead, and `reasoning_source` records which path was taken.

### Incident log format

One JSON object per line in `outputs/incidents.jsonl`. The values below only illustrate the fields:

```json
{"incident_id": "3f2a9c1d0b7e", "stream_id": "aisle_3", "kind": "no_helmet", "track_id": 12,
 "start_iso": "2026-12-18T14:02:11.400", "end_iso": "2026-12-18T14:02:19.050", "duration_s": 7.65,
 "n_observations": 41, "n_vlm_verified": 2, "max_confidence": 0.81, "severity": "medium",
 "title": "...", "summary": "...", "recommended_action": "...", "false_positive": false,
 "reasoning_source": "nemotron", "vlm_notes": ["..."], "interim": false}
```

## One-command measurement run

```bash
export NVIDIA_API_KEY=nvapi-...
bash scripts/runpod/run_all.sh
```

This downloads the public [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/)
dataset (CC BY 4.0) and remaps it to OmniGuard's classes. It holds out half of the val images as a test set and
builds low-light and occlusion test variants. Then it trains a baseline YOLOv8s on real data and a fine-tuned
YOLOv8s on real + augmented data (+ Omniverse if `OMNIVERSE_DIR` is set). It compares them per class, runs
event-level eval through the pipeline with and without VILA, exports TensorRT, benchmarks 4 RTSP streams served
by MediaMTX (with and without VILA + Nemotron), and renders `docs/RESULTS.md`. Step-by-step for beginners:
[docs/RUNPOD.md](docs/RUNPOD.md).

## Training data: Omniverse + augmentation + fine-tuning

```bash
# 1. Synthetic scenes (inside Isaac Sim / Omniverse)
./python.sh tools/omniverse/generate_scenes.py --out /data/ov_raw --frames 5000
python tools/omniverse/replicator_to_yolo.py --src /data/ov_raw --dst data/omniverse

# 2. Low-light / occlusion variants of real data
omniguard augment --src data/real --dst data/real_aug --copies 2

# 3. Train on real + synthetic + augmented, validate on real only
omniguard build-data --roots data/real data/omniverse data/real_aug --out data/omniguard.yaml
omniguard finetune --data data/omniguard.yaml --base yolov8s.pt --epochs 80

# 4. Compare against the baseline on the same real val split
omniguard compare --data data/omniguard.yaml \
  --weights yolov8s_baseline.pt runs/omniguard/finetune/weights/best.pt --rare spill debris no_helmet
```

Class order is `omniguard.train.DEFAULT_CLASSES`: person, helmet, no_helmet, vest, no_vest, forklift,
pallet, box, spill, debris. If your model uses other names (for example `NO-Hardhat`), map them in
`detector.label_map`.

The Replicator script uses placeholder asset paths for the helmet and spill props. Point them at your
own USDs before running.

## Evaluation

### Throughput

```bash
omniguard bench --config configs/default.yaml --duration 300                    # YOLOv8 stage only
omniguard bench --config configs/default.yaml --duration 300 --vlm --reasoning  # full pipeline
omniguard bench --sources a.mp4 b.mp4 c.mp4 d.mp4 --max-throughput             # upper bound from files
```

The report gives per-stream and aggregate processed FPS, p50/p95 capture-to-decision latency, frames
dropped by each reader, VILA call count, and the GPU / CUDA / torch versions.

### Recall on labeled clips

Write a `labels.json` (format in the docstring of `omniguard/evaluation.py`) listing clips, aisle zones,
tags such as `low_light` or `occlusion`, and ground-truth events with `rare: true` where relevant. Then:

```bash
omniguard eval --labels data/eval/labels.json \
  --weights yolov8s_baseline.pt runs/omniguard/finetune/weights/best.pt --ablate-vlm --no-reasoning
```

An event counts as recalled when an incident of the same kind overlaps it (±`--tolerance` seconds).
The output has overall, rare-event, per-kind and per-tag recall, precision, and the recall delta between
the first and last configuration. Clips are processed frame by frame offline, with VILA calls run inline,
so results are repeatable.

`omniguard augment --clip --src clip.mp4 --dst clip_dark.mp4 --mode low_light` makes low-light or
occluded variants of real eval clips.

## Deploying on a cloud L40S

- Export the TensorRT engine on the L40S itself (`omniguard export-trt --batch 4`). Engines aren't
  portable across GPU models or TensorRT versions.
- `max_batch: 4` sends one frame from each stream per forward pass.
- VILA and Nemotron can be the hosted endpoints, or NIM containers on the same or another GPU
  (`deploy/docker-compose.yml`, profile `nim`; image tags there are placeholders, check NGC).
- `deploy/Dockerfile` builds the runtime image on the NGC PyTorch base.

**About Metropolis:** OmniGuard uses Metropolis building blocks (TensorRT-accelerated detection, NIM
microservices for VILA and Nemotron) but does its own ingestion with OpenCV/FFmpeg rather than a
DeepStream graph. For higher stream counts, swap `ingest.py` + `detectors/yolo.py` for a DeepStream
pipeline and feed its metadata into `Engine.process`.

## Layout

```
omniguard/
  ingest.py        multi-stream readers
  detectors/       YOLOv8 (+ a scripted detector for tests)
  tracking.py      IoU tracker
  rules.py         violation rules + temporal filter
  vlm.py           VILA verification
  incidents.py     aggregation + Nemotron loop
  pipeline.py      Engine and live runner
  evaluation.py    event-level recall / precision
  augment.py       low-light / occlusion
  train.py         YOLOv8 fine-tune + compare
  cli.py           `omniguard` command
tools/omniverse/   Replicator scene generator + converter
configs/           default.yaml
deploy/            Dockerfile, docker-compose (RTSP sim, NIMs)
docs/RESULTS.md    template for your measured results
tests/             CPU-only tests (pytest)
```

## License

MIT

#!/usr/bin/env bash
# OmniGuard: one command that measures everything on a rented GPU (built for a RunPod L40S).
#
#   export NVIDIA_API_KEY=nvapi-...      # from build.nvidia.com
#   bash scripts/runpod/run_all.sh
#
# What it does, in order (about 1.5-2 h on an L40S with the defaults):
#   1. installs dependencies and runs the unit tests
#   2. checks the API key against VILA and Nemotron (fails fast, before any GPU time)
#   3. downloads Construction-PPE and builds splits, low-light/occlusion test sets and event clips
#   4. trains the baseline (real data) and the fine-tuned model (real + augmented [+ Omniverse])
#   5. compares them on held-out test images, then runs event-level eval through the pipeline,
#      with and without VILA
#   6. exports a TensorRT engine and benchmarks 4 concurrent RTSP streams, with and without
#      VILA + Nemotron
#   7. writes docs/RESULTS.md and outputs/omniguard_results.zip
#
# Knobs (environment variables):
#   EPOCHS=60  BASE_MODEL=yolov8s.pt  BENCH_SECONDS=180  AUG_COPIES=2  VLM_SUBSET=30
#   OMNIVERSE_DIR=/path/to/yolo/omniverse/dataset   (optional; Omniverse does not run on RunPod)
#   SKIP_TRAIN=1  (reuse weights from a previous run)   SKIP_NIM=1 (no VILA/Nemotron steps)
set -euo pipefail

cd "$(dirname "$0")/../.."
ROOT=$(pwd)
RUN_DIR=${RUN_DIR:-outputs/run}
DATA=${DATA:-data/ppe}
EPOCHS=${EPOCHS:-60}
BASE_MODEL=${BASE_MODEL:-yolov8s.pt}
BENCH_SECONDS=${BENCH_SECONDS:-180}
AUG_COPIES=${AUG_COPIES:-2}
VLM_SUBSET=${VLM_SUBSET:-30}
IMGSZ=${IMGSZ:-640}
BATCH=${BATCH:-32}
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
# Resumable: a step whose output file already exists is skipped. Delete the file (or RUN_DIR) to redo it.
have() { if [[ -s "$1" ]]; then echo "skip (already done): $1"; return 0; fi; return 1; }
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

step "0/8 checks"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if [[ -z "${NVIDIA_API_KEY:-}" && -z "${SKIP_NIM:-}" ]]; then
  echo "NVIDIA_API_KEY is not set. Run: export NVIDIA_API_KEY=nvapi-...  (or SKIP_NIM=1 to skip VILA/Nemotron)"
  exit 1
fi

step "1/8 install"
if ! command -v ffmpeg >/dev/null; then
  (apt-get update -qq && apt-get install -y -qq ffmpeg zip) || { echo "could not install ffmpeg"; exit 1; }
fi
command -v zip >/dev/null || apt-get install -y -qq zip || true
python -m pip install -q --upgrade pip
python -m pip install -q -e ".[gpu,dev]"
python -m pytest -q

if [[ -z "${SKIP_NIM:-}" ]]; then
  step "2/8 find working vision-language and Nemotron models for this API key"
  if ! have "$RUN_DIR/nim_models.env"; then
    omniguard check-nim --config configs/runpod_bench.yaml --write-env "$RUN_DIR/nim_models.env.tmp"
    mv "$RUN_DIR/nim_models.env.tmp" "$RUN_DIR/nim_models.env"
  fi
  # shellcheck disable=SC1091
  source "$RUN_DIR/nim_models.env"
  cat "$RUN_DIR/nim_models.env"
fi

step "3/8 prepare data"
PREP_ARGS=(--out "$DATA" --aug-copies "$AUG_COPIES" --vlm-subset "$VLM_SUBSET")
[[ -n "${OMNIVERSE_DIR:-}" ]] && PREP_ARGS+=(--omniverse "$OMNIVERSE_DIR")
[[ -f "$DATA/prep.json" ]] || omniguard prepare-ppe "${PREP_ARGS[@]}"
cp "$DATA/prep.json" "$RUN_DIR/prep.json"

# Ultralytics may save under runs/omniguard/<name> or runs/detect/runs/omniguard/<name> depending on version.
find_best() {
  local p
  for p in "runs/omniguard/$1/weights/best.pt" "runs/detect/runs/omniguard/$1/weights/best.pt"; do
    [[ -f "$p" ]] && { echo "$p"; return 0; }
  done
  find runs -path "*omniguard/$1/weights/best.pt" 2>/dev/null | head -1
}
train_one() {  # name data-yaml label
  local name=$1 data=$2 out="$RUN_DIR/$1.pt" found
  step "4/8 train $name ($3), $EPOCHS epochs"
  if have "$out"; then return 0; fi
  found=$(find_best "$name")
  if [[ -n "$found" && -z "${RETRAIN:-}" ]]; then
    echo "found finished weights at $found; reusing (set RETRAIN=1 to train again)"
  else
    omniguard finetune --data "$data" --base "$BASE_MODEL" --epochs "$EPOCHS" \
      --imgsz "$IMGSZ" --batch "$BATCH" --device 0 --name "$name"
    found=$(find_best "$name")
  fi
  [[ -n "$found" ]] || { echo "could not find best.pt for $name under runs/"; exit 1; }
  cp "$found" "$out"
}
if [[ -z "${SKIP_TRAIN:-}" ]]; then
  train_one baseline "$DATA/baseline.yaml" "real data only"
  train_one finetuned "$DATA/finetune.yaml" "real + augmented${OMNIVERSE_DIR:+ + Omniverse}"
else
  for n in baseline finetuned; do [[ -f "$RUN_DIR/$n.pt" ]] || cp "$(find_best $n)" "$RUN_DIR/$n.pt"; done
fi
BASE_W="$RUN_DIR/baseline.pt"
FT_W="$RUN_DIR/finetuned.pt"
[[ -f "$BASE_W" && -f "$FT_W" ]] || { echo "missing trained weights ($BASE_W, $FT_W)"; exit 1; }

step "5/8 image-level comparison on held-out test sets"
for t in clean low_light occlusion; do
  have "$RUN_DIR/compare_$t.json" || omniguard compare --data "$DATA/test_$t.yaml" --weights "$BASE_W" "$FT_W" \
    --rare forklift no_vest no_helmet --imgsz "$IMGSZ" --device 0 --out "$RUN_DIR/compare_$t.json"
done

step "6/8 event-level eval through the pipeline"
have "$RUN_DIR/eval_detector.json" || omniguard eval --config configs/runpod_eval.yaml --labels "$DATA/clips_full/labels.json" \
  --weights "$BASE_W" "$FT_W" --no-vlm --no-reasoning --out "$RUN_DIR/eval_detector.json"
if [[ -z "${SKIP_NIM:-}" ]]; then
  have "$RUN_DIR/eval_ablation.json" || omniguard eval --config configs/runpod_eval.yaml --labels "$DATA/clips_subset/labels.json" \
    --weights "$BASE_W" "$FT_W" --ablate-vlm --no-reasoning --out "$RUN_DIR/eval_ablation.json"
fi

step "7/8 TensorRT export + 4-stream benchmark"
ENGINE_W="$FT_W"; ENGINE_KIND="pytorch fp16"
ENGINE_FILE="${FT_W%.pt}.engine"
if [[ -s "$ENGINE_FILE" ]]; then
  ENGINE_W="$ENGINE_FILE"; ENGINE_KIND="tensorrt fp16"; echo "skip (already done): $ENGINE_FILE"
elif ENGINE=$(omniguard export-trt --weights "$FT_W" --imgsz "$IMGSZ" --batch 4 | tail -1) && [[ -f "$ENGINE" ]]; then
  ENGINE_W="$ENGINE"; ENGINE_KIND="tensorrt fp16"
else
  echo "TensorRT export failed; benchmarking the PyTorch model instead"
fi

# H.264 source for RTSP (OpenCV wrote mp4v).
SRC="$DATA/bench_source_h264.mp4"
[[ -f "$SRC" ]] || ffmpeg -loglevel error -y -i "$DATA/bench_source.mp4" -c:v libx264 -preset veryfast \
  -pix_fmt yuv420p -r 30 -g 30 "$SRC"

MTX_DIR=tools/bin; mkdir -p "$MTX_DIR"
if [[ ! -x "$MTX_DIR/mediamtx" ]]; then
  MTX_VERSION=${MTX_VERSION:-v1.15.0}
  curl -fsSL "https://github.com/bluenviron/mediamtx/releases/download/$MTX_VERSION/mediamtx_${MTX_VERSION}_linux_amd64.tar.gz" \
    | tar -xz -C "$MTX_DIR" mediamtx
fi
printf 'paths:\n  all_others:\n' > "$MTX_DIR/mediamtx.yml"   # accept any stream name
"$MTX_DIR/mediamtx" "$MTX_DIR/mediamtx.yml" >"$RUN_DIR/mediamtx.log" 2>&1 & PIDS+=($!)
sleep 2
for i in 1 2 3 4; do
  ffmpeg -loglevel error -re -stream_loop -1 -i "$SRC" -c copy -f rtsp -rtsp_transport tcp \
    "rtsp://127.0.0.1:8554/cam$i" & PIDS+=($!)
done
sleep 5

have "$RUN_DIR/bench_rtsp_yolo.json" || omniguard bench --config configs/runpod_bench.yaml --weights "$ENGINE_W" --duration "$BENCH_SECONDS" \
  --incident-log "$RUN_DIR/bench_yolo_incidents.jsonl" --out "$RUN_DIR/bench_rtsp_yolo.json"
if [[ -z "${SKIP_NIM:-}" ]]; then
  have "$RUN_DIR/bench_rtsp_full.json" || omniguard bench --config configs/runpod_bench.yaml --weights "$ENGINE_W" --duration "$BENCH_SECONDS" \
    --vlm --reasoning --incident-log "$RUN_DIR/bench_full_incidents.jsonl" --out "$RUN_DIR/bench_rtsp_full.json"
fi
cleanup; PIDS=()
have "$RUN_DIR/bench_files.json" || omniguard bench --config configs/runpod_bench.yaml --weights "$ENGINE_W" --duration 60 --max-throughput \
  --sources "$SRC" "$SRC" "$SRC" "$SRC" --incident-log "$RUN_DIR/bench_files_incidents.jsonl" \
  --out "$RUN_DIR/bench_files.json"

step "8/8 report"
python - "$RUN_DIR" "$BASE_W" "$FT_W" "$ENGINE_KIND" "$EPOCHS" "$BASE_MODEL" "$IMGSZ" <<'PY'
import json, os, subprocess, sys, datetime
from pathlib import Path
run, base_w, ft_w, engine, epochs, base_model, imgsz = sys.argv[1:]
import torch, ultralytics, yaml
prep = json.loads(Path(run, "prep.json").read_text())
cfg = yaml.safe_load(Path("configs/runpod_bench.yaml").read_text())
try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception:
    commit = "unknown"
meta = {
    "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": commit,
    "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
    "ultralytics": ultralytics.__version__, "engine": engine, "epochs": int(epochs), "base_model": base_model,
    "imgsz": int(imgsz), "baseline_weights": base_w, "finetuned_weights": ft_w,
    "split_sizes": prep["split_sizes"], "rare_classes": prep["rare_classes"],
    "omniverse_used": prep["omniverse_used"],
    "vila_model": os.environ.get("OMNIGUARD_VLM_MODEL") or cfg["vlm"]["model"],
    "nemotron_model": os.environ.get("OMNIGUARD_REASONING_MODEL") or cfg["reasoning"]["model"],
}
Path(run, "meta.json").write_text(json.dumps(meta, indent=2))
PY
omniguard report --run-dir "$RUN_DIR" --out docs/RESULTS.md
cp docs/RESULTS.md "$RUN_DIR/RESULTS.md"
(cd "$RUN_DIR" && zip -q -r "$ROOT/outputs/omniguard_results.zip" . -x '*.pt' '*.engine')
step "done"
echo "Results:  $ROOT/docs/RESULTS.md"
echo "Bundle:   $ROOT/outputs/omniguard_results.zip  (download this and send it back)"

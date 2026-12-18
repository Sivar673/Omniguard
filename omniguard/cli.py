"""omniguard command line.

  omniguard run       --config configs/default.yaml
  omniguard bench     --config configs/bench.yaml --duration 120
  omniguard eval      --config configs/default.yaml --labels data/eval/labels.json --weights a.pt b.pt
  omniguard export-trt --weights weights/omniguard_yolov8s.pt --batch 4
  omniguard augment   --src data/real --dst data/aug --copies 2
  omniguard build-data --roots data/real data/omniverse data/aug --out data/omniguard.yaml
  omniguard finetune  --data data/omniguard.yaml --base yolov8s.pt
  omniguard compare   --data data/omniguard.yaml --weights yolov8s_base.pt runs/.../best.pt --rare spill debris
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from pathlib import Path

from .config import Config, load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _engine(cfg: Config, use_vlm: bool, use_reasoning: bool, sync: bool = False, with_sinks: bool = True):
    from .detectors import build_detector
    from .pipeline import Engine
    from .sinks import IncidentSinks
    from .vlm import VLMVerifier

    cfg.vlm.enabled = cfg.vlm.enabled and use_vlm
    cfg.reasoning.enabled = cfg.reasoning.enabled and use_reasoning
    det = build_detector(cfg.detector)
    det.warmup()
    vlm = VLMVerifier(cfg.vlm) if cfg.vlm.enabled else None
    sinks = (IncidentSinks(cfg.output.incident_log, cfg.output.webhook_url, cfg.output.detections_log)
             if with_sinks else None)
    eng = Engine(cfg, det, vlm=vlm, sinks=sinks, sync=sync)
    if not cfg.reasoning.enabled:
        eng.reasoner.client = None
    return eng, det, vlm


def _gpu_info() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__}
        return {"gpu": None, "torch": torch.__version__}
    except ImportError:
        return {"gpu": None}


def cmd_run(a) -> int:
    from .pipeline import run_live

    cfg = load_config(a.config)
    if a.weights:
        cfg.detector.weights = a.weights
    eng, *_ = _engine(cfg, not a.no_vlm, not a.no_reasoning)
    rep = run_live(cfg, eng, duration_s=a.duration)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_bench(a) -> int:
    """Throughput benchmark. Reports what was *measured* on this machine; nothing is assumed."""
    from .pipeline import run_live

    cfg = load_config(a.config)
    if a.sources:
        from .config import StreamConfig

        cfg.streams = [StreamConfig(id=f"s{i}", url=u, loop=True) for i, u in enumerate(a.sources)]
    cfg.output.incident_log = a.incident_log
    if a.weights:
        cfg.detector.weights = a.weights
    eng, *_ = _engine(cfg, a.vlm, a.reasoning)
    rep = run_live(cfg, eng, duration_s=a.duration, realtime=not a.max_throughput)
    rep["host"] = {"python": sys.version.split()[0], "platform": platform.platform(), **_gpu_info()}
    rep["config"] = {"weights": cfg.detector.weights, "imgsz": cfg.detector.imgsz, "half": cfg.detector.half,
                     "streams": len(cfg.streams), "vlm": cfg.vlm.enabled, "reasoning": cfg.reasoning.enabled,
                     "max_throughput": a.max_throughput}
    print(json.dumps(rep, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2))
    return 0


def cmd_eval(a) -> int:
    from .detectors import YoloDetector
    from .evaluation import evaluate
    from .vlm import VLMVerifier

    base = load_config(a.config)
    results = {}
    for w in a.weights:
        for use_vlm in ([False, True] if a.ablate_vlm else [not a.no_vlm]):
            cfg = base.model_copy(deep=True)
            cfg.detector.weights = w
            cfg.vlm.enabled = use_vlm
            det = YoloDetector(cfg.detector)
            vlm = VLMVerifier(cfg.vlm) if use_vlm else None
            # Nemotron does not change which incidents exist (only how they are described),
            # except via false_positive flags; --no-reasoning makes eval cheaper and deterministic.
            cfg.reasoning.enabled = not a.no_reasoning
            rep = evaluate(cfg, det, a.labels, vlm=vlm, stride=a.stride, tol=a.tolerance)
            results[f"{w} | vlm={'on' if use_vlm else 'off'}"] = rep
    keys = list(results)
    if len(keys) >= 2 and results[keys[0]]["recall"] is not None and results[keys[-1]]["recall"] is not None:
        results["delta_recall_last_vs_first"] = round(results[keys[-1]]["recall"] - results[keys[0]]["recall"], 4)
        if results[keys[0]]["rare_recall"] is not None and results[keys[-1]]["rare_recall"] is not None:
            results["delta_rare_recall_last_vs_first"] = round(
                results[keys[-1]]["rare_recall"] - results[keys[0]]["rare_recall"], 4)
    print(json.dumps(results, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=2))
    return 0


def cmd_export(a) -> int:
    from .detectors.yolo import export_tensorrt

    print(export_tensorrt(a.weights, imgsz=a.imgsz, batch=a.batch, half=not a.fp32))
    return 0


def cmd_augment(a) -> int:
    from .augment import augment_clip, augment_yolo_dataset

    if a.clip:
        augment_clip(a.src, a.dst, mode=a.mode, seed=a.seed)
        print(a.dst)
    else:
        print(f"wrote {augment_yolo_dataset(a.src, a.dst, copies=a.copies, seed=a.seed)} images")
    return 0


def cmd_build_data(a) -> int:
    from .train import build_data_yaml

    print(build_data_yaml(a.roots, a.out, val_roots=a.val_roots))
    return 0


def cmd_finetune(a) -> int:
    from .train import finetune

    print(finetune(a.data, base=a.base, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                   name=a.name))
    return 0


def cmd_compare(a) -> int:
    from .train import compare_checkpoints

    rep = compare_checkpoints(a.weights, a.data, imgsz=a.imgsz, device=a.device, rare_classes=a.rare, out=a.out)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_prepare_ppe(a) -> int:
    from . import datasets as ds
    from .augment import augment_yolo_dataset

    out = Path(a.out)
    raw = ds.download_cppe(out / "raw")
    real = out / "real"
    sizes = ds.remap_cppe(raw, real, seed=a.seed)
    counts = ds.class_counts(real, "train")
    aug = out / "real_aug"
    n_aug = augment_yolo_dataset(real, aug, copies=a.aug_copies, seed=a.seed, splits=("train",))
    variants = {"clean": real}
    for mode in ("low_light", "occlusion"):
        ds.make_variant(real, out / f"test_{mode}", mode, seed=a.seed)
        variants[mode] = out / f"test_{mode}"
    yamls = {"baseline": ds.write_split_yaml(real, out / "baseline.yaml")}
    from .train import build_data_yaml

    roots = [str(real), str(aug)] + ([a.omniverse] if a.omniverse else [])
    yamls["finetune"] = build_data_yaml(roots, str(out / "finetune.yaml"), val_roots=[str(real)])
    for tag, root in variants.items():
        yamls[f"test_{tag}"] = ds.write_split_yaml(root, out / f"test_{tag}.yaml", train="test", val="test")
    full = ds.build_clips(variants, out / "clips_full")
    subset = ds.build_clips(variants, out / "clips_subset", limit=a.vlm_subset)
    clips = sorted((out / "clips_full").glob("clean_*.mp4"))
    bench = ds.build_bench_video(clips, out / "bench_source.mp4", seconds=60)
    info = {"split_sizes": sizes, "train_class_counts": counts, "augmented_images": n_aug,
            "rare_classes": ds.RARE_CLASSES, "yamls": yamls, "labels_full": full, "labels_subset": subset,
            "bench_video": bench, "omniverse_used": bool(a.omniverse)}
    (out / "prep.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return 0


def cmd_report(a) -> int:
    from .report import write

    print(write(a.run_dir, a.out))
    return 0


VLM_CANDIDATES = ["nvidia/nemotron-nano-12b-v2-vl", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                  "nvidia/llama-3.1-nemotron-nano-vl-8b-v1", "nvidia/vila"]
REASONING_CANDIDATES = ["nvidia/nemotron-3-nano-30b-a3b", "nvidia/nemotron-3-super-120b-a12b",
                        "nvidia/llama-3.3-nemotron-super-49b-v1.5", "nvidia/nvidia-nemotron-nano-9b-v2",
                        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "nvidia/nemotron-3-ultra-550b-a55b"]
NIM_CHAT = "https://integrate.api.nvidia.com/v1/chat/completions"


def cmd_check_nim(a) -> int:
    """Find a working VL model and a working Nemotron model before any GPU time is spent.

    Tries the configured model first, then known alternatives (hosted model IDs get retired).
    With --write-env, writes OMNIGUARD_* overrides for the models that answered.
    """
    import base64

    import cv2
    import numpy as np

    from .llm import OpenAICompatClient
    from .vlm import image_message

    cfg = load_config(a.config)
    img = np.full((64, 64, 3), 128, np.uint8)
    cv2.putText(img, "OK", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    b64 = base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()

    def first_working(name, configured, candidates, msgs):
        tried = [configured] + [c for c in candidates if c[1] != configured[1]]
        for ep, model in tried:
            try:
                msg = OpenAICompatClient(ep, model, cfg.vlm.api_key_env, timeout_s=90, max_retries=1).chat(
                    msgs, max_tokens=512)
                print(f"[ok]   {name}: {model}  -> {str(msg.get('content'))[:60]!r}")
                return ep, model
            except Exception as e:
                print(f"[skip] {name}: {model}: {str(e)[:120]}")
        return None

    vlm = first_working("VLM", (cfg.vlm.endpoint, cfg.vlm.model), [(NIM_CHAT, m) for m in VLM_CANDIDATES],
                        image_message("What text is in this image? Answer in one word.", [b64]))
    rsn = first_working("Nemotron", (cfg.reasoning.endpoint, cfg.reasoning.model),
                        [(NIM_CHAT, m) for m in REASONING_CANDIDATES],
                        [{"role": "user", "content": "Reply with the single word OK."}])
    if a.write_env:
        lines = []
        if vlm:
            lines += [f"export OMNIGUARD_VLM_ENDPOINT={vlm[0]}", f"export OMNIGUARD_VLM_MODEL={vlm[1]}"]
        if rsn:
            lines += [f"export OMNIGUARD_REASONING_ENDPOINT={rsn[0]}", f"export OMNIGUARD_REASONING_MODEL={rsn[1]}"]
        Path(a.write_env).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write_env).write_text("\n".join(lines) + "\n")
    if not (vlm and rsn):
        print("No working model found for:", ", ".join(n for n, r in (("VLM", vlm), ("Nemotron", rsn)) if not r))
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="omniguard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("run", help="run live on the configured streams")
    s.add_argument("--config", default="configs/default.yaml")
    s.add_argument("--weights", help="override detector.weights")
    s.add_argument("--duration", type=float)
    s.add_argument("--no-vlm", action="store_true")
    s.add_argument("--no-reasoning", action="store_true")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("bench", help="measure FPS / latency across concurrent streams")
    s.add_argument("--config", default="configs/default.yaml")
    s.add_argument("--sources", nargs="*", help="override streams (rtsp urls or files, looped)")
    s.add_argument("--duration", type=float, default=60)
    s.add_argument("--vlm", action="store_true", help="include VILA verification")
    s.add_argument("--reasoning", action="store_true", help="include Nemotron")
    s.add_argument("--max-throughput", action="store_true",
                   help="read files as fast as possible instead of at native FPS")
    s.add_argument("--weights", help="override detector.weights")
    s.add_argument("--incident-log", default="outputs/bench_incidents.jsonl")
    s.add_argument("--out", default="outputs/bench.json")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("eval", help="event-level recall on labeled clips")
    s.add_argument("--config", default="configs/default.yaml")
    s.add_argument("--labels", required=True)
    s.add_argument("--weights", nargs="+", required=True, help="baseline first, candidate last")
    s.add_argument("--no-vlm", action="store_true")
    s.add_argument("--ablate-vlm", action="store_true", help="run each checkpoint with and without VILA")
    s.add_argument("--no-reasoning", action="store_true")
    s.add_argument("--stride", type=int, default=1)
    s.add_argument("--tolerance", type=float, default=1.0)
    s.add_argument("--out", default="outputs/eval.json")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("export-trt", help="export YOLOv8 weights to a TensorRT engine")
    s.add_argument("--weights", required=True)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=4)
    s.add_argument("--fp32", action="store_true")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("augment", help="low-light / occlusion augmentation")
    s.add_argument("--src", required=True)
    s.add_argument("--dst", required=True)
    s.add_argument("--copies", type=int, default=1)
    s.add_argument("--clip", action="store_true", help="src/dst are video files")
    s.add_argument("--mode", choices=["low_light", "occlusion", "both"], default="low_light")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_augment)

    s = sub.add_parser("build-data", help="write a data.yaml over several YOLO dataset roots")
    s.add_argument("--roots", nargs="+", required=True, help="real data first")
    s.add_argument("--val-roots", nargs="*")
    s.add_argument("--out", default="data/omniguard.yaml")
    s.set_defaults(fn=cmd_build_data)

    s = sub.add_parser("finetune", help="fine-tune YOLOv8")
    s.add_argument("--data", required=True)
    s.add_argument("--base", default="yolov8s.pt")
    s.add_argument("--epochs", type=int, default=80)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--device", default="0")
    s.add_argument("--name", default="finetune")
    s.set_defaults(fn=cmd_finetune)

    s = sub.add_parser("compare", help="per-class recall of checkpoints on the same val set")
    s.add_argument("--data", required=True)
    s.add_argument("--weights", nargs="+", required=True)
    s.add_argument("--rare", nargs="*", default=["spill", "debris", "no_helmet"])
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--device", default="0")
    s.add_argument("--out", default="outputs/compare.json")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("prepare-ppe", help="download Construction-PPE and build splits, variants and clips")
    s.add_argument("--out", default="data/ppe")
    s.add_argument("--aug-copies", type=int, default=2)
    s.add_argument("--vlm-subset", type=int, default=30, help="test images per variant for the VILA ablation")
    s.add_argument("--omniverse", help="YOLO-format Omniverse dataset root to add to fine-tuning")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_prepare_ppe)

    s = sub.add_parser("report", help="render docs/RESULTS.md from a run directory")
    s.add_argument("--run-dir", default="outputs/run")
    s.add_argument("--out", default="docs/RESULTS.md")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("check-nim", help="find working VL and Nemotron models for your API key")
    s.add_argument("--config", default="configs/default.yaml")
    s.add_argument("--write-env", help="write OMNIGUARD_* model overrides to this file")
    s.set_defaults(fn=cmd_check_nim)

    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

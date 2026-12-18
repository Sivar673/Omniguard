"""Render docs/RESULTS.md from the JSON files a run writes. Only measured values are shown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load(d: Path, name: str) -> Any:
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _num(x: Any, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _delta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "n/a"
    pts = (b - a) * 100
    rel = f", {((b - a) / a) * 100:+.1f}% relative" if a else ""
    return f"{pts:+.1f} pts{rel}"


def _bench_row(name: str, b: dict | None) -> str:
    if not b:
        return f"| {name} | not run | | | | | |"
    streams = {k: v for k, v in b.items() if isinstance(v, dict) and "fps" in v}
    per = ", ".join(f"{v['fps']:.1f}" for v in streams.values())
    p95 = max((v["latency_p95_ms"] or 0) for v in streams.values()) if streams else None
    drops = sum((b.get("dropped") or {}).values())
    return (f"| {name} | {len(streams)} | {per} | {_num(b.get('aggregate_fps'))} | {_num(p95, 0)} ms | {drops} | "
            f"{b.get('vlm_calls', 0)} |")


def render(run_dir: str | Path) -> str:
    d = Path(run_dir)
    meta = _load(d, "meta.json") or {}
    base_w, ft_w = meta.get("baseline_weights"), meta.get("finetuned_weights")
    L: list[str] = []
    L += ["# Results", "",
          f"Measured on **{meta.get('gpu', 'unknown GPU')}** on {meta.get('date', '?')} "
          f"(commit `{meta.get('commit', '?')}`), by `scripts/runpod/run_all.sh`. "
          "Every number below was produced by that run; raw JSON is in the results bundle.", ""]
    L += ["## Setup", "",
          f"- Data: Ultralytics Construction-PPE (CC BY 4.0), classes remapped to OmniGuard's. "
          f"Split sizes: {meta.get('split_sizes')}.",
          f"- Rare-hazard classes (least frequent in train): {', '.join(meta.get('rare_classes', []))}.",
          f"- Baseline: `{meta.get('base_model')}` fine-tuned on the real train split only.",
          f"- Fine-tuned: same model, epochs ({meta.get('epochs')}) and seed, trained on real + "
          f"{'Omniverse synthetic + ' if meta.get('omniverse_used') else ''}low-light/occlusion augmented copies.",
          f"- Synthetic data: {'Omniverse Replicator scenes were included.' if meta.get('omniverse_used') else 'Omniverse was **not** used in this run (no Isaac Sim on the pod); only the OpenCV low-light/occlusion augmenter.'}",
          f"- Detector runtime: {meta.get('engine', '?')}, imgsz {meta.get('imgsz')}. "
          f"torch {meta.get('torch')}, CUDA {meta.get('cuda')}, ultralytics {meta.get('ultralytics')}.",
          f"- Vision-language verifier: `{meta.get('vila_model')}`; Nemotron: `{meta.get('nemotron_model')}` (hosted NIM).", ""]

    # Headline
    cmp = {k: _load(d, f"compare_{k}.json") for k in ("clean", "low_light", "occlusion")}
    L += ["## Detector: baseline vs fine-tuned (held-out test images)", "",
          "| Test set | Baseline rare-class recall | Fine-tuned rare-class recall | Change | "
          "Baseline mAP50 | Fine-tuned mAP50 |", "|---|---|---|---|---|---|"]
    for k, c in cmp.items():
        if not c or base_w not in c or ft_w not in c:
            L.append(f"| {k} | not run | | | | |")
            continue
        a, b = c[base_w], c[ft_w]
        L.append(f"| {k} | {_pct(a['rare_class_recall'])} | {_pct(b['rare_class_recall'])} | "
                 f"{_delta(a['rare_class_recall'], b['rare_class_recall'])} | {_num(a['mAP50'], 3)} | "
                 f"{_num(b['mAP50'], 3)} |")
    L += ["", "Per-class recall (fine-tuned minus baseline), all three test sets:", "",
          "| Class | clean | low_light | occlusion |", "|---|---|---|---|"]
    classes = sorted({cl for c in cmp.values() if c and ft_w in c for cl in c[ft_w]["per_class_recall"]})
    for cl in classes:
        cells = []
        for c in cmp.values():
            if c and base_w in c and ft_w in c:
                cells.append(_delta(c[base_w]["per_class_recall"].get(cl), c[ft_w]["per_class_recall"].get(cl))
                             .split(",")[0])
            else:
                cells.append("n/a")
        L.append(f"| {cl} | " + " | ".join(cells) + " |")

    for fname, title in (("eval_detector.json", "Event-level recall through the full pipeline (VLM verifier off)"),
                         ("eval_ablation.json", "Event-level ablation with the VLM verifier (subset of clips)")):
        e = _load(d, fname)
        L += ["", f"## {title}", ""]
        if not e:
            L.append("Not run.")
            continue
        L += ["| Config | Recall | Precision | GT events | Incidents | clean | low_light | occlusion |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in e.items():
            if not isinstance(v, dict):
                continue
            name = k.replace(str(base_w), "baseline").replace(str(ft_w), "fine-tuned").replace(" | ", ", ")
            t = v.get("per_tag_recall", {})
            L.append(f"| {name} | {_pct(v['recall'])} | {_pct(v['precision'])} | {v['gt_events']} | "
                     f"{v['incidents']} | {_pct(t.get('clean'))} | {_pct(t.get('low_light'))} | "
                     f"{_pct(t.get('occlusion'))} |")
        if "delta_recall_last_vs_first" in e:
            L.append(f"\nRecall change, last config vs first: {e['delta_recall_last_vs_first'] * 100:+.1f} pts.")

    L += ["", "## Throughput (4 concurrent streams)", "",
          "| Setup | Streams | Per-stream FPS | Aggregate FPS | p95 latency | Dropped frames | VLM calls |",
          "|---|---|---|---|---|---|---|",
          _bench_row("RTSP, YOLOv8 stage only", _load(d, "bench_rtsp_yolo.json")),
          _bench_row("RTSP, + VILA + Nemotron", _load(d, "bench_rtsp_full.json")),
          _bench_row("Files, max throughput (upper bound)", _load(d, "bench_files.json")),
          "", "RTSP sources are 30 FPS H.264 streams served locally by MediaMTX, so per-stream FPS cannot "
          "exceed 30. Latency is capture to decision for the detection stage."]

    inc_path = d / "bench_full_incidents.jsonl"
    if inc_path.exists():
        rows = [json.loads(x) for x in inc_path.read_text().splitlines() if x.strip()]
        good = [r for r in rows if r.get("reasoning_source") == "nemotron"] or rows
        L += ["", "## Sample Nemotron incident briefings", "",
              f"{len(rows)} incidents were filed during the full benchmark "
              f"({sum(r.get('reasoning_source') == 'nemotron' for r in rows)} by Nemotron). First three:", ""]
        for r in good[:3]:
            L += [f"- **{r.get('title')}** ({r.get('severity')}, {r.get('stream_id')}, "
                  f"{r.get('start_iso')} to {r.get('end_iso')}): {r.get('summary')} "
                  f"_Action:_ {r.get('recommended_action')}"]
    L += ["", "## Caveats", "",
          "- Construction-PPE is mostly construction-site imagery, not warehouse CCTV. Treat the numbers as a "
          "measurement of the method, and re-run on your own footage for a site-specific claim.",
          "- Event clips are built from still test images (each held 2 s), so tracking is easier than in "
          "real video.",
          "- The low-light and occlusion test sets use the same augmentation family as the training data, "
          "which favours the fine-tuned model on those sets; the `clean` row has no such advantage."]
    return "\n".join(L) + "\n"


def write(run_dir: str | Path, out: str | Path) -> str:
    Path(out).write_text(render(run_dir))
    return str(out)

"""Event-level recall/precision on labeled clips.

Label file (JSON):

{
  "clips": [
    {
      "path": "clips/aisle3_lowlight.mp4",
      "stream_id": "aisle3",                      # optional, defaults to the file stem
      "aisle_zones": [[[0.3,1.0],[0.45,0.4],[0.55,0.4],[0.7,1.0]]],
      "tags": ["low_light", "synthetic"],          # optional, for sliced reporting
      "events": [
        {"kind": "no_helmet", "start_s": 3.0, "end_s": 8.5, "rare": false},
        {"kind": "aisle_obstruction", "start_s": 12.0, "end_s": 30.0, "rare": true}
      ]
    }
  ]
}

A ground-truth event is *recalled* when an incident of the same kind overlaps
[start_s - tol, end_s + tol]. Incidents matching nothing count as false positives.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2

from .config import Config, StreamConfig
from .detectors import Detector
from .pipeline import Engine
from .types import Frame, Incident

log = logging.getLogger(__name__)


def load_labels(path: str | Path) -> list[dict]:
    path = Path(path)
    data = json.loads(path.read_text())
    clips = data["clips"]
    for c in clips:
        p = Path(c["path"])
        if not p.is_absolute():
            c["path"] = str(path.parent / p)
        c.setdefault("stream_id", Path(c["path"]).stem)
    return clips


def run_clip(config: Config, detector: Detector, clip: dict, vlm=None, reasoner_client=None,
             stride: int = 1) -> list[Incident]:
    """Process every `stride`-th frame of a clip offline, deterministically."""
    cfg = config.model_copy(deep=True)
    cfg.streams = [StreamConfig(id=clip["stream_id"], url=clip["path"], aisle_zones=clip.get("aisle_zones", []))]
    cfg.output.annotated_dir = None
    engine = Engine(cfg, detector, vlm=vlm, reasoner_client=reasoner_client, sinks=None, sync=True)
    cap = cv2.VideoCapture(clip["path"])
    if not cap.isOpened():
        raise FileNotFoundError(clip["path"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0:
            engine.process([Frame(clip["stream_id"], i, i / fps, img)])
        i += 1
    cap.release()
    return engine.close()


def match(clips: list[dict], incidents: dict[str, list[Incident]], tol: float = 1.0) -> dict:
    per_kind = defaultdict(lambda: {"gt": 0, "hit": 0})
    per_tag = defaultdict(lambda: {"gt": 0, "hit": 0})
    rare = {"gt": 0, "hit": 0}
    fp = 0
    n_inc = 0
    for c in clips:
        incs = [i for i in incidents.get(c["stream_id"], []) if not i.false_positive]
        n_inc += len(incs)
        used = set()
        for ev in c.get("events", []):
            lo, hi = ev["start_s"] - tol, ev["end_s"] + tol
            hit = [k for k, inc in enumerate(incs) if inc.kind == ev["kind"] and inc.start_ts <= hi and inc.end_ts >= lo]
            used.update(hit)
            ok = bool(hit)
            per_kind[ev["kind"]]["gt"] += 1
            per_kind[ev["kind"]]["hit"] += ok
            for t in c.get("tags", []):
                per_tag[t]["gt"] += 1
                per_tag[t]["hit"] += ok
            if ev.get("rare"):
                rare["gt"] += 1
                rare["hit"] += ok
        fp += len(incs) - len(used)
    gt = sum(v["gt"] for v in per_kind.values())
    hit = sum(v["hit"] for v in per_kind.values())

    def r(d):
        return round(d["hit"] / d["gt"], 4) if d["gt"] else None

    return {
        "recall": round(hit / gt, 4) if gt else None,
        "rare_recall": r(rare),
        "precision": round((n_inc - fp) / n_inc, 4) if n_inc else None,
        "gt_events": gt, "incidents": n_inc, "false_positives": fp,
        "per_kind_recall": {k: r(v) for k, v in sorted(per_kind.items())},
        "per_tag_recall": {k: r(v) for k, v in sorted(per_tag.items())},
    }


def evaluate(config: Config, detector: Detector, labels: str | Path, vlm=None, reasoner_client=None,
             stride: int = 1, tol: float = 1.0) -> dict:
    clips = load_labels(labels)
    incidents = {}
    for c in clips:
        log.info("eval clip %s", c["path"])
        incidents[c["stream_id"]] = run_clip(config, detector, c, vlm=vlm, reasoner_client=reasoner_client,
                                             stride=stride)
    return match(clips, incidents, tol)

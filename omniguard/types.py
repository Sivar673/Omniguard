"""Core data types shared across the pipeline."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class Frame:
    stream_id: str
    index: int
    timestamp: float  # wall-clock seconds (live) or media seconds (offline)
    image: np.ndarray  # BGR uint8
    captured_at: float = field(default_factory=time.monotonic)


@dataclass
class Detection:
    label: str  # canonical label, see config.LabelMap
    confidence: float
    box: Box
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-center point: where the object touches the floor."""
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, y2


@dataclass
class Violation:
    """A single-frame safety violation candidate."""

    kind: str  # no_helmet | no_vest | aisle_obstruction | person_near_forklift | vlm_hazard
    stream_id: str
    timestamp: float
    frame_index: int
    box: Box
    confidence: float
    track_id: int | None = None
    source: str = "rules"  # rules | vlm_scan
    details: dict[str, Any] = field(default_factory=dict)
    verified: bool | None = None  # None = not checked by the VLM
    vlm_note: str | None = None

    @property
    def key(self) -> tuple[str, str, int | None]:
        return (self.stream_id, self.kind, self.track_id)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        d["confidence"] = round(self.confidence, 3)
        return d


@dataclass
class Incident:
    stream_id: str
    kind: str
    track_id: int | None
    start_ts: float
    end_ts: float
    observations: list[Violation] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    # Filled in by the reasoning loop.
    title: str | None = None
    severity: str | None = None  # low | medium | high | critical
    summary: str | None = None
    recommended_action: str | None = None
    false_positive: bool = False
    reasoning_source: str | None = None  # nemotron | fallback

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_ts - self.start_ts)

    @property
    def max_confidence(self) -> float:
        return max((o.confidence for o in self.observations), default=0.0)

    def to_record(self) -> dict[str, Any]:
        verified = [o for o in self.observations if o.verified]
        return {
            "incident_id": self.id,
            "stream_id": self.stream_id,
            "kind": self.kind,
            "track_id": self.track_id,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "start_iso": _iso(self.start_ts),
            "end_iso": _iso(self.end_ts),
            "duration_s": round(self.duration_s, 2),
            "n_observations": len(self.observations),
            "n_vlm_verified": len(verified),
            "max_confidence": round(self.max_confidence, 3),
            "title": self.title,
            "severity": self.severity,
            "summary": self.summary,
            "recommended_action": self.recommended_action,
            "false_positive": self.false_positive,
            "reasoning_source": self.reasoning_source,
            "vlm_notes": sorted({o.vlm_note for o in self.observations if o.vlm_note})[:5],
        }


def _iso(ts: float) -> str:
    # Media timestamps (offline clips) are small numbers; render them as offsets.
    if ts < 10**8:
        return f"+{ts:.2f}s"
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)) + f".{int((ts % 1) * 1000):03d}"

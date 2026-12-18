"""Lightweight per-stream IoU tracker.

Good enough to keep a stable id on a person or obstacle across consecutive
frames so that multi-frame logic (temporal filtering, incident grouping) can
key on it. Swap for ByteTrack / NvDCF if you need re-identification.
"""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import iou
from .types import Box, Detection


@dataclass
class _Track:
    id: int
    label: str
    box: Box
    misses: int = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_misses: int = 15,
                 tracked_labels: set[str] | None = None) -> None:
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.tracked_labels = tracked_labels
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        candidates = [d for d in detections
                      if self.tracked_labels is None or d.label in self.tracked_labels]
        # Greedy matching by IoU, highest first, same label only.
        pairs = []
        for ti, t in enumerate(self._tracks):
            for di, d in enumerate(candidates):
                if d.label != t.label:
                    continue
                s = iou(t.box, d.box)
                if s >= self.iou_threshold:
                    pairs.append((s, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self._tracks[ti]
            t.box, t.misses = candidates[di].box, 0
            candidates[di].track_id = t.id
        for ti, t in enumerate(self._tracks):
            if ti not in used_t:
                t.misses += 1
        for di, d in enumerate(candidates):
            if di not in used_d:
                t = _Track(self._next_id, d.label, d.box)
                self._next_id += 1
                self._tracks.append(t)
                d.track_id = t.id
        self._tracks = [t for t in self._tracks if t.misses <= self.max_misses]
        return detections

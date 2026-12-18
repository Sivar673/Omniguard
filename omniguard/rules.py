"""Turn per-frame detections into safety-violation candidates.

Supports two kinds of PPE models:
  * models with explicit negative classes (``no_helmet`` / ``no_vest``), and
  * models with only positive classes (``helmet`` / ``vest``), in which case a
    person whose head/torso band has no matching PPE box is flagged.
"""

from __future__ import annotations

from collections import defaultdict, deque

from .config import RulesConfig, StreamConfig
from .geometry import box_gap, overlap_fraction, point_in_polygon, sub_box
from .types import Detection, Frame, Violation

# Where each PPE item is expected on a person box (fractions of its height).
_PPE_BANDS = {"helmet": (0.0, 0.3), "vest": (0.2, 0.7)}


class RuleEngine:
    def __init__(self, rules: RulesConfig, stream: StreamConfig,
                 model_labels: set[str] | None = None) -> None:
        self.cfg = rules
        self.stream = stream
        # Canonical labels the detector can emit; decides how PPE absence is inferred.
        self.model_labels = model_labels if model_labels is not None else {
            "person", "helmet", "vest", "no_helmet", "no_vest", "forklift", *rules.obstacle_labels}

    def evaluate(self, frame: Frame, dets: list[Detection]) -> list[Violation]:
        h, w = frame.image.shape[:2]
        out: list[Violation] = []
        persons = [d for d in dets if d.label == "person"
                   and (d.box[3] - d.box[1]) >= self.cfg.min_person_height_px]
        out += self._ppe(frame, persons, dets)
        out += self._aisles(frame, dets, w, h)
        out += self._forklift(frame, persons, dets)
        return out

    def _v(self, frame: Frame, kind: str, d: Detection, conf: float, **details) -> Violation:
        return Violation(kind=kind, stream_id=frame.stream_id, timestamp=frame.timestamp,
                         frame_index=frame.index, box=d.box, confidence=conf,
                         track_id=d.track_id, details=details)

    def _ppe(self, frame: Frame, persons: list[Detection], dets: list[Detection]) -> list[Violation]:
        out = []
        for item in self.cfg.required_ppe:
            neg = f"no_{item}"
            if neg in self.model_labels:
                # Model has an explicit negative class: trust it, attach to the owning person.
                for d in dets:
                    if d.label != neg:
                        continue
                    owner = max(persons, key=lambda p: overlap_fraction(d.box, p.box), default=None)
                    if owner is not None and overlap_fraction(d.box, owner.box) > 0.5:
                        out.append(self._v(frame, neg, owner, min(d.confidence, owner.confidence),
                                           evidence=d.label))
                    else:
                        out.append(self._v(frame, neg, d, d.confidence, evidence=d.label))
            elif item in self.model_labels:
                # Positive-only model: flag persons with no PPE box in the expected band.
                items = [d for d in dets if d.label == item]
                top, bottom = _PPE_BANDS.get(item, (0.0, 1.0))
                for p in persons:
                    band = sub_box(p.box, top, bottom)
                    if not any(overlap_fraction(i.box, band) > 0.4 for i in items):
                        out.append(self._v(frame, neg, p, p.confidence * 0.8,
                                           evidence="missing_positive"))
            # else: the detector cannot see this PPE item at all; leave it to the VLM scan.
        return out

    def _aisles(self, frame: Frame, dets: list[Detection], w: int, h: int) -> list[Violation]:
        out = []
        for zi, zone in enumerate(self.stream.aisle_zones):
            poly = [(x * w, y * h) for x, y in zone]
            for d in dets:
                if d.label in self.cfg.obstacle_labels and point_in_polygon(d.foot, poly):
                    out.append(self._v(frame, "aisle_obstruction", d, d.confidence,
                                       zone=zi, object=d.label))
        return out

    def _forklift(self, frame: Frame, persons: list[Detection], dets: list[Detection]) -> list[Violation]:
        out = []
        forklifts = [d for d in dets if d.label == "forklift"]
        for p in persons:
            ph = p.box[3] - p.box[1]
            for f in forklifts:
                gap = box_gap(p.box, f.box)
                if gap <= self.cfg.forklift_proximity * ph:
                    out.append(self._v(frame, "person_near_forklift", p,
                                       min(p.confidence, f.confidence),
                                       gap_person_heights=round(gap / ph, 2),
                                       forklift_track=f.track_id))
        return out


class TemporalFilter:
    """k-of-n persistence filter keyed by (stream, kind, track).

    Suppresses single-frame flicker: a violation is only emitted once it has
    been seen in ``hits`` of the last ``window`` frames for that key.
    """

    def __init__(self, window: int, hits: int) -> None:
        self.window, self.hits = window, hits
        self._hist: dict[tuple, deque[bool]] = defaultdict(lambda: deque(maxlen=window))

    def update(self, stream_id: str, violations: list[Violation]) -> list[Violation]:
        seen = {v.key: v for v in violations}
        confirmed = []
        keys = {k for k in self._hist if k[0] == stream_id} | set(seen)
        for k in keys:
            hist = self._hist[k]
            hist.append(k in seen)
            if k in seen and sum(hist) >= self.hits:
                v = seen[k]
                v.details["persistence"] = f"{sum(hist)}/{len(hist)}"
                confirmed.append(v)
            if not any(hist):
                del self._hist[k]
        return confirmed

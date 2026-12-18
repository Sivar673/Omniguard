"""The OmniGuard engine: ingest -> YOLOv8 -> rules -> VILA -> incidents -> Nemotron -> logs."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config, StreamConfig
from .detectors import Detector
from .incidents import IncidentAggregator, IncidentReasoner
from .ingest import MultiStreamIngest
from .rules import RuleEngine, TemporalFilter
from .sinks import IncidentSinks
from .tracking import IoUTracker
from .types import Detection, Frame, Incident, Violation
from .vlm import AsyncVLM, FrameBuffer, VLMVerifier

log = logging.getLogger(__name__)


@dataclass
class StreamStats:
    frames: int = 0
    violations: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=2000))
    started: float = field(default_factory=time.monotonic)

    def fps(self) -> float:
        dt = time.monotonic() - self.started
        return self.frames / dt if dt > 0 else 0.0


class _StreamState:
    def __init__(self, cfg: StreamConfig, config: Config, labels: set[str]) -> None:
        self.cfg = cfg
        self.tracker = IoUTracker(tracked_labels={"person", "forklift", *config.rules.obstacle_labels,
                                                  "no_helmet", "no_vest"})
        self.rules = RuleEngine(config.rules, cfg, model_labels=labels or None)
        self.temporal = TemporalFilter(config.rules.window, config.rules.hits)
        self.buffer = FrameBuffer(config.vlm.clip_frames, config.vlm.clip_seconds)
        self.writer: cv2.VideoWriter | None = None
        self.last_ts = 0.0


class Engine:
    """Stateful, transport-agnostic core used by both the live runner and offline eval."""

    def __init__(self, config: Config, detector: Detector, vlm: VLMVerifier | None = None,
                 reasoner_client=None, sinks: IncidentSinks | None = None, sync: bool = False) -> None:
        self.config = config
        self.detector = detector
        self.sync = sync  # offline: wait for VILA / Nemotron inline, deterministic order
        self.streams = {s.id: _StreamState(s, config, getattr(detector, "labels", set()))
                        for s in config.streams}
        self.vlm = AsyncVLM(vlm, config.vlm) if (vlm is not None and config.vlm.enabled) else None
        self.aggregator = IncidentAggregator(config.reasoning)
        self.reasoner = IncidentReasoner(config.reasoning, self.aggregator, client=reasoner_client)
        self.sinks = sinks
        self.stats: dict[str, StreamStats] = defaultdict(StreamStats)
        self.incidents: list[Incident] = []
        self._reason_q: queue.Queue[tuple[Incident, bool] | None] = queue.Queue()
        self._reason_thread: threading.Thread | None = None
        if not sync:
            self._reason_thread = threading.Thread(target=self._reason_worker, name="nemotron", daemon=True)
            self._reason_thread.start()

    # ------------------------------------------------------------------ core
    def process(self, frames: list[Frame]) -> list[Violation]:
        if not frames:
            self._collect_vlm()
            return []
        batch = self.config.max_batch
        all_dets: list[list[Detection]] = []
        for i in range(0, len(frames), batch):
            all_dets += self.detector.detect([f.image for f in frames[i:i + batch]])
        confirmed: list[Violation] = []
        for frame, dets in zip(frames, all_dets):
            st = self.streams[frame.stream_id]
            st.last_ts = frame.timestamp
            st.buffer.push(frame)
            st.tracker.update(dets)
            candidates = st.rules.evaluate(frame, dets)
            hits = st.temporal.update(frame.stream_id, candidates)
            confirmed += hits
            for v in hits:
                self._route(frame, st, v)
            if self.vlm:
                self.vlm.maybe_scan(frame, now=frame.timestamp)
            s = self.stats[frame.stream_id]
            s.frames += 1
            s.violations += len(hits)
            s.latencies_ms.append((time.monotonic() - frame.captured_at) * 1000)
            if self.config.output.annotated_dir:
                self._annotate(st, frame, dets, hits)
        self._collect_vlm()
        self._tick()
        return confirmed

    def _route(self, frame: Frame, st: _StreamState, v: Violation) -> None:
        if self.sinks:
            self.sinks.violation(v)
        if self.vlm is None:
            self.aggregator.add(v)
            return
        ready = self.vlm.submit_verify(st.buffer.clip(frame), v, now=frame.timestamp)
        if ready is not None:
            self.aggregator.add(ready)

    def _collect_vlm(self) -> None:
        if self.vlm:
            for v in self.vlm.drain(wait=self.sync):
                self.aggregator.add(v)

    def _tick(self, flush: bool = False) -> None:
        now = {sid: st.last_ts for sid, st in self.streams.items()}
        closed, interim = self.aggregator.tick(now, flush=flush)
        for inc in closed:
            self._reason(inc, False)
        for inc in interim:
            self._reason(inc, True)

    def _reason(self, inc: Incident, interim: bool) -> None:
        if self.sync:
            self._finish(self.reasoner.summarize(inc, interim), interim)
        else:
            self._reason_q.put((inc, interim))

    def _reason_worker(self) -> None:
        while (item := self._reason_q.get()) is not None:
            inc, interim = item
            try:
                self._finish(self.reasoner.summarize(inc, interim), interim)
            except Exception:  # pragma: no cover
                log.exception("reasoning worker error")

    def _finish(self, inc: Incident, interim: bool) -> None:
        if not interim:
            self.incidents.append(inc)
        if self.sinks:
            self.sinks.incident(inc, interim)

    def close(self) -> list[Incident]:
        if self.vlm:
            for v in self.vlm.drain(wait=True):
                self.aggregator.add(v)
        self._tick(flush=True)
        if self._reason_thread:
            self._reason_q.put(None)
            self._reason_thread.join(timeout=self.config.reasoning.timeout_s * 2)
        if self.vlm:
            self.vlm.shutdown()
        for st in self.streams.values():
            if st.writer:
                st.writer.release()
        return self.incidents

    # ------------------------------------------------------------ helpers
    def _annotate(self, st: _StreamState, frame: Frame, dets: list[Detection], hits: list[Violation]) -> None:
        img = frame.image.copy()
        for d in dets:
            cv2.rectangle(img, (int(d.box[0]), int(d.box[1])), (int(d.box[2]), int(d.box[3])), (0, 200, 0), 1)
            cv2.putText(img, f"{d.label}#{d.track_id or ''} {d.confidence:.2f}", (int(d.box[0]), int(d.box[1]) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
        h, w = img.shape[:2]
        for zone in st.cfg.aisle_zones:
            pts = np.array([[x * w, y * h] for x, y in zone], dtype=np.int32)
            cv2.polylines(img, [pts], True, (255, 160, 0), 1)
        for v in hits:
            cv2.rectangle(img, (int(v.box[0]), int(v.box[1])), (int(v.box[2]), int(v.box[3])), (0, 0, 255), 2)
            cv2.putText(img, v.kind, (int(v.box[0]), int(v.box[3]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1)
        if st.writer is None:
            out = Path(self.config.output.annotated_dir) / f"{st.cfg.id}.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            st.writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        st.writer.write(img)

    def stats_report(self) -> dict:
        rep = {}
        for sid, s in self.stats.items():
            lat = sorted(s.latencies_ms)
            rep[sid] = {"fps": round(s.fps(), 2), "frames": s.frames, "violations": s.violations,
                        "latency_p50_ms": round(lat[len(lat) // 2], 1) if lat else None,
                        "latency_p95_ms": round(lat[int(len(lat) * 0.95)], 1) if lat else None}
        rep["aggregate_fps"] = round(sum(v["fps"] for v in rep.values() if isinstance(v, dict)), 2)
        rep["vlm_calls"] = self.vlm.calls if self.vlm else 0
        return rep


def run_live(config: Config, engine: Engine, duration_s: float | None = None,
             realtime: bool = True) -> dict:
    ingest = MultiStreamIngest(config.streams, realtime=realtime)
    ingest.start()
    t0 = last_stats = time.monotonic()
    try:
        while True:
            frames = ingest.gather(timeout=0.05)
            engine.process(frames)
            now = time.monotonic()
            if now - last_stats >= config.output.stats_interval_s:
                last_stats = now
                rep = engine.stats_report()
                dropped = {r.cfg.id: r.frames_dropped for r in ingest.readers}
                log.info("stats %s dropped=%s", rep, dropped)
            if duration_s is not None and now - t0 >= duration_s:
                break
            if ingest.finished and not frames:
                break
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        ingest.stop()
        engine.close()
    rep = engine.stats_report()
    rep["dropped"] = {r.cfg.id: r.frames_dropped for r in ingest.readers}
    rep["wall_s"] = round(time.monotonic() - t0, 2)
    return rep

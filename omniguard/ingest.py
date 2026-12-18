"""Multi-stream video ingestion.

One reader thread per source. Live sources (RTSP, webcams) keep only the most
recent frame so slow inference never builds latency: stale frames are dropped
and counted. File sources can either be paced at their native FPS (to simulate a
camera) or read as fast as the consumer pulls them (offline evaluation).
"""

from __future__ import annotations

import logging
import os
import threading
import time

import cv2

from .config import StreamConfig
from .types import Frame

log = logging.getLogger(__name__)


def _open(url: str) -> cv2.VideoCapture:
    if url.isdigit():
        return cv2.VideoCapture(int(url))
    if url.startswith("rtsp://"):
        # TCP is far more reliable than UDP across warehouse Wi-Fi / NAT.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(url)


class StreamReader(threading.Thread):
    def __init__(self, cfg: StreamConfig, realtime: bool = True, reconnect_s: float = 2.0) -> None:
        super().__init__(name=f"reader-{cfg.id}", daemon=True)
        self.cfg = cfg
        self.realtime = realtime
        self.reconnect_s = reconnect_s
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: Frame | None = None
        self._consumed = True
        self._stop = threading.Event()
        self.frames_read = 0
        self.frames_dropped = 0
        self.eof = False
        self.is_live = cfg.url.startswith("rtsp://") or cfg.url.isdigit()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def run(self) -> None:
        index = 0
        while not self._stop.is_set():
            cap = _open(self.cfg.url)
            if not cap.isOpened():
                log.warning("[%s] cannot open %s, retrying in %.1fs", self.cfg.id, self.cfg.url, self.reconnect_s)
                if not self.is_live and not self.cfg.loop:
                    self.eof = True
                    return
                time.sleep(self.reconnect_s)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            period = 1.0 / fps if fps > 0 else 1 / 30
            next_t = time.monotonic()
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                ts = time.time() if (self.is_live or self.realtime) else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                frame = Frame(self.cfg.id, index, ts, img)
                index += 1
                self.frames_read += 1
                with self._cond:
                    if self.realtime:
                        if not self._consumed:
                            self.frames_dropped += 1
                    else:
                        # Lossless mode: wait until the consumer took the previous frame.
                        while not self._consumed and not self._stop.is_set():
                            self._cond.wait(0.5)
                    self._latest, self._consumed = frame, False
                    self._cond.notify_all()
                if self.realtime and not self.is_live:
                    next_t += period
                    delay = next_t - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_t = time.monotonic()
            cap.release()
            if self.is_live:
                log.warning("[%s] stream dropped, reconnecting", self.cfg.id)
                time.sleep(self.reconnect_s)
            elif self.cfg.loop:
                continue
            else:
                self.eof = True
                with self._cond:
                    self._cond.notify_all()
                return

    def take(self, timeout: float = 0.0) -> Frame | None:
        """Return the newest unseen frame, or None."""
        with self._cond:
            if self._consumed and timeout > 0 and not self.eof:
                self._cond.wait(timeout)
            if self._consumed or self._latest is None:
                return None
            self._consumed = True
            self._cond.notify_all()
            return self._latest


class MultiStreamIngest:
    def __init__(self, streams: list[StreamConfig], realtime: bool = True) -> None:
        self.readers = [StreamReader(s, realtime=realtime) for s in streams]

    def start(self) -> None:
        for r in self.readers:
            r.start()

    def stop(self) -> None:
        for r in self.readers:
            r.stop()

    @property
    def finished(self) -> bool:
        return all(r.eof for r in self.readers)

    def gather(self, timeout: float = 0.05) -> list[Frame]:
        """Collect at most one fresh frame per stream."""
        frames = [f for r in self.readers if (f := r.take()) is not None]
        if not frames:
            deadline = time.monotonic() + timeout
            for r in self.readers:
                remaining = deadline - time.monotonic()
                f = r.take(timeout=max(0.0, remaining))
                if f is not None:
                    frames.append(f)
        return frames

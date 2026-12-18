"""Stage 2: vision-language verification with NVIDIA VILA (via NIM).

Only *flagged* events reach this stage. For each candidate from the YOLOv8 +
rules stage we build a short event clip (a handful of padded crops spread over
the last few seconds, taken from a per-stream frame buffer) and ask VILA a
targeted yes/no question about it. Multi-frame context is what lets VILA reject
detector false positives caused by occlusion, motion blur or low light.

An optional whole-frame scan (off by default) can look for hazards YOLO has no
class for.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from .config import VLMConfig
from .geometry import pad_box
from .llm import ChatClient, OpenAICompatClient, extract_json
from .types import Box, Frame, Violation

log = logging.getLogger(__name__)

VERIFY_QUESTIONS = {
    "no_helmet": "Across these frames, is the highlighted worker NOT wearing a hard hat / safety helmet?",
    "no_vest": "Across these frames, is the highlighted worker NOT wearing a high-visibility safety vest?",
    "aisle_obstruction": "Across these frames, is an object (pallet, box, spill or debris) obstructing the aisle or walkway?",
    "person_near_forklift": "Across these frames, is a pedestrian dangerously close to (within about one metre of) a forklift?",
}

SCAN_PROMPT = (
    "You are a warehouse safety inspector looking at one CCTV frame. List any safety hazards you can SEE: "
    "liquid spills, fallen or leaning stock, blocked aisles or emergency exits, people under raised forks or "
    "loads, workers without hard hats or hi-vis vests, people climbing racking. "
    'Reply with JSON only: {"hazards": [{"type": "<short_snake_case>", "description": "<one sentence>", '
    '"confidence": <0..1>}]}. Use an empty list if the scene looks safe. Do not guess.'
)


def encode_jpeg(img: np.ndarray, max_side: int, quality: int) -> str:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode()


def image_message(prompt: str, images_b64: list[str]) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in images_b64]
    return [{"role": "user", "content": content}]


class FrameBuffer:
    """Per-stream ring of recent frames, sampled so it always spans ~`seconds`."""

    def __init__(self, frames: int, seconds: float) -> None:
        self.min_gap = seconds / max(1, frames)
        self._buf: deque[Frame] = deque(maxlen=frames)

    def push(self, f: Frame) -> None:
        if not self._buf or f.timestamp - self._buf[-1].timestamp >= self.min_gap:
            self._buf.append(f)

    def clip(self, current: Frame) -> list[Frame]:
        frames = list(self._buf)
        if not frames or frames[-1] is not current:
            frames.append(current)
        return frames[-self._buf.maxlen:]


def _draw_highlight(img: np.ndarray, box: Box) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
    return out


class VLMVerifier:
    def __init__(self, cfg: VLMConfig, client: ChatClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or OpenAICompatClient(cfg.endpoint, cfg.model, cfg.api_key_env, cfg.timeout_s)

    def build_clip(self, frames: list[Frame], v: Violation) -> list[str]:
        """Padded crops around the flagged box (same region in every frame), as base64 JPEGs."""
        out = []
        for f in frames:
            h, w = f.image.shape[:2]
            x1, y1, x2, y2 = pad_box(v.box, self.cfg.crop_padding, w, h)
            img = _draw_highlight(f.image, v.box) if f.index == v.frame_index else f.image
            crop = img[y1:y2, x1:x2]
            if crop.size:
                out.append(encode_jpeg(crop, self.cfg.max_side, self.cfg.jpeg_quality))
        return out

    def verify(self, frames: list[Frame], v: Violation) -> Violation:
        question = VERIFY_QUESTIONS.get(v.kind)
        if question is None or not frames:
            return v
        clip = self.build_clip(frames, v)
        if not clip:
            return v
        prompt = (f"These {len(clip)} images are consecutive CCTV crops from a warehouse camera, oldest first; "
                  f"the last one marks the flagged region in red. {question} "
                  'Answer with JSON only: {"answer": "yes" | "no" | "unclear", "confidence": <0..1>, '
                  '"reason": "<one short sentence>"}')
        try:
            msg = self.client.chat(image_message(prompt, clip), temperature=0.0, max_tokens=200)
            data = extract_json(msg.get("content")) or {}
        except Exception as e:  # keep the stage-1 result, mark unverified
            log.warning("VILA verify failed for %s: %s", v.kind, e)
            v.details["vlm_error"] = type(e).__name__
            return v
        ans = str(data.get("answer", "unclear")).lower()
        v.vlm_note = str(data.get("reason", ""))[:200] or None
        v.details["vlm_answer"] = ans
        v.details["clip_frames"] = len(clip)
        if ans == "yes":
            v.verified = True
        elif ans == "no":
            v.verified = False
        return v

    def scan(self, frame: Frame) -> list[Violation]:
        h, w = frame.image.shape[:2]
        try:
            msg = self.client.chat(image_message(SCAN_PROMPT, [encode_jpeg(frame.image, self.cfg.max_side,
                                                                           self.cfg.jpeg_quality)]),
                                   temperature=0.0, max_tokens=512)
            data = extract_json(msg.get("content")) or {}
        except Exception as e:
            log.warning("VILA scan failed on %s: %s", frame.stream_id, e)
            return []
        out = []
        for hz in data.get("hazards", []) or []:
            try:
                out.append(Violation(
                    kind=normalize_hazard_type(str(hz.get("type", "hazard"))), stream_id=frame.stream_id,
                    timestamp=frame.timestamp, frame_index=frame.index, box=(0.0, 0.0, float(w), float(h)),
                    confidence=float(hz.get("confidence", 0.5)), source="vlm_scan", verified=True,
                    vlm_note=str(hz.get("description", ""))[:200], details={"raw_type": hz.get("type")}))
            except (TypeError, ValueError, AttributeError):
                continue
        return out


def normalize_hazard_type(t: str) -> str:
    t = t.lower().strip().replace(" ", "_").replace("-", "_")
    if any(k in t for k in ("helmet", "hard_hat", "hardhat")):
        return "no_helmet"
    if any(k in t for k in ("vest", "hi_vis", "high_vis")):
        return "no_vest"
    if "fork" in t:
        return "person_near_forklift"
    if "spill" in t or "liquid" in t:
        return "spill"
    if any(k in t for k in ("aisle", "walkway", "obstruct", "block", "exit")):
        return "aisle_obstruction"
    return "vlm_hazard"


class AsyncVLM:
    """Runs VILA calls off the frame loop, with per-(stream, kind, track) cooldowns."""

    def __init__(self, verifier: VLMVerifier, cfg: VLMConfig) -> None:
        self.verifier = verifier
        self.cfg = cfg
        self._pool = ThreadPoolExecutor(max_workers=cfg.max_workers, thread_name_prefix="vila")
        self._pending: list[Future] = []
        self._last_verify: dict[tuple, float] = {}
        self._verdicts: dict[tuple, tuple[bool | None, str | None]] = {}
        self._last_scan: dict[str, float] = {}
        self._lock = threading.Lock()
        self.calls = 0

    def submit_verify(self, clip: list[Frame], v: Violation, now: float | None = None) -> Violation | None:
        """Return `v` at once (with the cached verdict) inside the cooldown, else queue a VILA call."""
        now = time.monotonic() if now is None else now
        with self._lock:
            last = self._last_verify.get(v.key)
            if last is not None and now - last < self.cfg.verify_cooldown_s:
                v.verified, v.vlm_note = self._verdicts.get(v.key, (None, None))
                return v
            self._last_verify[v.key] = now
        self.calls += 1
        self._pending.append(self._pool.submit(self._verify, clip, v))
        return None

    def _verify(self, clip: list[Frame], v: Violation) -> list[Violation]:
        v = self.verifier.verify(clip, v)
        with self._lock:
            self._verdicts[v.key] = (v.verified, v.vlm_note)
        return [v]

    def maybe_scan(self, frame: Frame, now: float | None = None) -> None:
        if not self.cfg.scene_scan_enabled:
            return
        now = time.monotonic() if now is None else now
        last = self._last_scan.get(frame.stream_id)
        if last is not None and now - last < self.cfg.scene_scan_interval_s:
            return
        self._last_scan[frame.stream_id] = now
        self.calls += 1
        self._pending.append(self._pool.submit(self.verifier.scan, frame))

    def drain(self, wait: bool = False) -> list[Violation]:
        done, still = [], []
        for f in self._pending:
            if wait or f.done():
                try:
                    done.extend(f.result())
                except Exception as e:  # pragma: no cover
                    log.warning("VILA task failed: %s", e)
            else:
                still.append(f)
        self._pending = still
        return done

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)

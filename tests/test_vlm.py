import json

from omniguard.config import VLMConfig
from omniguard.types import Violation
from omniguard.vlm import AsyncVLM, FrameBuffer, VLMVerifier, normalize_hazard_type


def test_frame_buffer_spans_time(frame):
    buf = FrameBuffer(frames=4, seconds=2.0)
    for i in range(40):
        buf.push(frame(index=i, ts=i * 0.05))
    clip = buf.clip(frame(index=40, ts=2.0))
    assert len(clip) == 4
    assert clip[-1].index == 40
    assert clip[-1].timestamp - clip[0].timestamp >= 1.0


def test_verify_sends_clip_and_parses(frame, fake_chat):
    client = fake_chat([{"content": json.dumps({"answer": "no", "confidence": 0.9, "reason": "helmet visible"})}])
    ver = VLMVerifier(VLMConfig(), client=client)
    frames = [frame(index=i, ts=i * 0.5) for i in range(3)]
    v = Violation("no_helmet", "s0", 1.0, 2, (100, 100, 200, 300), 0.7, track_id=1)
    out = ver.verify(frames, v)
    assert out.verified is False and out.vlm_note == "helmet visible"
    content = client.requests[0]["messages"][0]["content"]
    assert sum(1 for c in content if c["type"] == "image_url") == 3


def test_async_cooldown_reuses_verdict(frame, fake_chat):
    client = fake_chat([{"content": '{"answer": "yes", "reason": "bare head"}'}])
    cfg = VLMConfig(verify_cooldown_s=10)
    a = AsyncVLM(VLMVerifier(cfg, client=client), cfg)
    f = frame()
    v1 = Violation("no_helmet", "s0", 0, 0, (0, 0, 50, 100), 0.7, track_id=1)
    assert a.submit_verify([f], v1, now=0) is None
    done = a.drain(wait=True)
    assert done[0].verified is True
    v2 = Violation("no_helmet", "s0", 1, 1, (0, 0, 50, 100), 0.7, track_id=1)
    again = a.submit_verify([f], v2, now=1)
    assert again is v2 and again.verified is True and a.calls == 1
    a.shutdown()


def test_normalize_hazard_type():
    assert normalize_hazard_type("Liquid spill") == "spill"
    assert normalize_hazard_type("blocked emergency exit") == "aisle_obstruction"
    assert normalize_hazard_type("worker missing hard hat") == "no_helmet"

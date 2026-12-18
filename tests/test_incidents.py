import json

from omniguard.config import ReasoningConfig
from omniguard.incidents import IncidentAggregator, IncidentReasoner
from omniguard.llm import extract_json
from omniguard.types import Violation


def obs(t, kind="no_helmet", track=1, verified=None, stream="s0"):
    return Violation(kind, stream, t, int(t * 10), (0, 0, 10, 10), 0.8, track_id=track, verified=verified)


def test_aggregator_groups_and_closes():
    agg = IncidentAggregator(ReasoningConfig(close_after_s=2, min_observations=3))
    for t in (0.0, 0.5, 1.0, 1.5):
        agg.add(obs(t))
    agg.add(obs(1.0, track=2))  # different track -> separate, too short to report
    closed, _ = agg.tick({"s0": 2.0})
    assert closed == []
    closed, _ = agg.tick({"s0": 10.0})
    assert len(closed) == 1
    inc = closed[0]
    assert inc.track_id == 1 and inc.start_ts == 0.0 and inc.end_ts == 1.5 and len(inc.observations) == 4


def test_aggregator_drops_vlm_rejections():
    agg = IncidentAggregator(ReasoningConfig(min_observations=1))
    agg.add(obs(0, verified=False))
    assert agg.tick({"s0": 100}, flush=True)[0] == []


def test_gap_splits_incident():
    agg = IncidentAggregator(ReasoningConfig(close_after_s=2, min_observations=1))
    agg.add(obs(0))
    agg.add(obs(10))
    closed, _ = agg.tick({"s0": 100})
    assert len(closed) == 2


def _closed_incident():
    agg = IncidentAggregator(ReasoningConfig(close_after_s=1, min_observations=1))
    for t in (0, 1, 2):
        agg.add(obs(t, verified=True))
    return agg, agg.tick({"s0": 50})[0][0]


def test_reasoner_tool_loop(fake_chat):
    agg, inc = _closed_incident()
    client = fake_chat([
        {"content": "", "tool_calls": [{"id": "1", "function": {"name": "get_observations", "arguments": "{}"}}]},
        {"content": "", "tool_calls": [{"id": "2", "function": {"name": "file_incident", "arguments": json.dumps({
            "title": "Worker without hard hat", "severity": "medium",
            "summary": "Track 1 seen without a hard hat from +0.00s to +2.00s.",
            "recommended_action": "Notify supervisor."})}}]},
    ])
    r = IncidentReasoner(ReasoningConfig(), agg, client=client)
    out = r.summarize(inc)
    assert out.reasoning_source == "nemotron"
    assert out.title == "Worker without hard hat" and out.severity == "medium"
    # The tool result was fed back to the model on the second call.
    tool_msgs = [m for m in client.requests[1]["messages"] if m["role"] == "tool"]
    assert len(json.loads(tool_msgs[0]["content"])) == 3


def test_reasoner_falls_back_on_error():
    agg, inc = _closed_incident()

    class Boom:
        def chat(self, *a, **k):
            raise RuntimeError("down")

    out = IncidentReasoner(ReasoningConfig(), agg, client=Boom()).summarize(inc)
    assert out.reasoning_source == "fallback" and "no helmet" in out.summary.lower()


def test_reasoner_accepts_plain_json(fake_chat):
    agg, inc = _closed_incident()
    client = fake_chat([{"content": '<think>hmm</think>```json\n{"title":"t","severity":"high","summary":"s",'
                                    '"recommended_action":"a"}\n```'}])
    out = IncidentReasoner(ReasoningConfig(), agg, client=client).summarize(inc)
    assert out.severity == "high" and out.summary == "s"


def test_extract_json():
    assert extract_json('noise {"a": {"b": 1}} tail') == {"a": {"b": 1}}
    assert extract_json("nothing") is None


def test_reasoner_falls_back_to_no_tools_on_400():
    import httpx

    agg, inc = _closed_incident()

    class NoTools:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, **kw):
            self.calls += 1
            if tools:
                req = httpx.Request("POST", "http://x")
                raise httpx.HTTPStatusError("bad", request=req, response=httpx.Response(400, request=req))
            return {"content": '{"title":"t","severity":"low","summary":"s","recommended_action":"a"}'}

    out = IncidentReasoner(ReasoningConfig(), agg, client=NoTools()).summarize(inc)
    assert out.reasoning_source == "nemotron" and out.severity == "low"

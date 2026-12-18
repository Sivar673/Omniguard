"""Group multi-frame violations into incidents and summarize them with Nemotron.

IncidentAggregator  - stateful grouping by (stream, kind, track) with a gap timeout.
IncidentReasoner    - an agentic tool-calling loop over an OpenAI-compatible
                      Nemotron endpoint. The model can inspect the frame-level
                      observations and the stream's recent history before it
                      files a structured incident (title, severity, summary,
                      recommended action, false-positive flag).
"""

from __future__ import annotations

import json
import logging
from collections import deque
from typing import Any

from .config import ReasoningConfig
from .llm import ChatClient, OpenAICompatClient, extract_json
from .types import Incident, Violation

log = logging.getLogger(__name__)

SEVERITY = {
    "person_near_forklift": "high",
    "no_helmet": "medium",
    "no_vest": "medium",
    "aisle_obstruction": "medium",
    "spill": "high",
    "vlm_hazard": "medium",
}
ACTIONS = {
    "person_near_forklift": "Alert the floor supervisor and forklift operator; review pedestrian/vehicle separation in this zone.",
    "no_helmet": "Notify the zone supervisor to have the worker put on a hard hat.",
    "no_vest": "Notify the zone supervisor to have the worker put on a hi-vis vest.",
    "aisle_obstruction": "Dispatch staff to clear the aisle and log the obstruction source.",
    "spill": "Cordon off and clean the spill; check for the leak source.",
    "vlm_hazard": "Have a supervisor inspect the location.",
}


class IncidentAggregator:
    def __init__(self, cfg: ReasoningConfig, history: int = 500) -> None:
        self.cfg = cfg
        self.open: dict[tuple, Incident] = {}
        self.closed: deque[Incident] = deque(maxlen=history)
        self._interim_sent: set[str] = set()
        self._pending_close: list[Incident] = []

    def add(self, v: Violation) -> None:
        if v.verified is False:  # VLM explicitly rejected it
            return
        key = v.key
        inc = self.open.get(key)
        if inc is not None and v.timestamp - inc.end_ts > self.cfg.close_after_s:
            # Gap too long; the old one will be closed on the next tick.
            self._close(key)
            inc = None
        if inc is None:
            inc = Incident(stream_id=v.stream_id, kind=v.kind, track_id=v.track_id,
                           start_ts=v.timestamp, end_ts=v.timestamp)
            self.open[key] = inc
        inc.observations.append(v)
        inc.end_ts = max(inc.end_ts, v.timestamp)

    def _min_obs(self, inc: Incident) -> int:
        # Scene scans are sparse (one every N seconds), so one confirmed scan is enough.
        if all(o.source == "vlm_scan" for o in inc.observations):
            return 1
        return self.cfg.min_observations

    def _close(self, key: tuple) -> Incident | None:
        inc = self.open.pop(key, None)
        if inc is None:
            return None
        self._pending_close.append(inc)
        return inc

    def tick(self, now_by_stream: dict[str, float], flush: bool = False) -> tuple[list[Incident], list[Incident]]:
        """Return (closed incidents worth reporting, long-running incidents needing an interim report)."""
        for key, inc in list(self.open.items()):
            now = now_by_stream.get(inc.stream_id, inc.end_ts)
            if flush or now - inc.end_ts > self.cfg.close_after_s:
                self._close(key)
        closed, self._pending_close = self._pending_close, []
        reportable = []
        for inc in closed:
            if len(inc.observations) >= self._min_obs(inc):
                self.closed.append(inc)
                reportable.append(inc)
        interim = []
        for inc in self.open.values():
            if inc.duration_s >= self.cfg.max_open_s and inc.id not in self._interim_sent:
                self._interim_sent.add(inc.id)
                interim.append(inc)
        return reportable, interim

    def recent(self, stream_id: str, since_ts: float) -> list[Incident]:
        return [i for i in self.closed if i.stream_id == stream_id and i.end_ts >= since_ts]


_SYSTEM = """You are OmniGuard, a warehouse safety analyst. You receive incidents assembled from \
multi-frame computer-vision detections on CCTV streams. Your job is to write one concise, factual \
incident log entry for the operations team.

Rules:
- Base every statement on the observations you are given or can fetch with tools. Do not invent \
people, objects, injuries, or causes.
- Use the tools to look at observations or the stream's recent history when it helps (for example \
to spot a repeat offender track or a recurring hazard in the same zone).
- Mark false_positive=true only if the evidence is contradictory (e.g. most VLM checks said no).
- Severity: low, medium, high, or critical. Reserve critical for imminent risk of serious injury \
(e.g. a person in the path of a moving forklift for several seconds).
- Finish by calling file_incident exactly once."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_observations",
        "description": "Frame-level observations of this incident, oldest first (timestamp, confidence, VLM verdict and note, rule details).",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "description": "Max rows to return (default 20)"}}}}},
    {"type": "function", "function": {
        "name": "get_recent_incidents",
        "description": "Incidents already filed for the same camera stream in the last N minutes.",
        "parameters": {"type": "object", "properties": {
            "minutes": {"type": "number", "description": "Look-back window in minutes (default 30)"}}}}},
    {"type": "function", "function": {
        "name": "file_incident",
        "description": "File the final incident log entry.",
        "parameters": {"type": "object", "required": ["title", "severity", "summary", "recommended_action"],
                       "properties": {
                           "title": {"type": "string"},
                           "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                           "summary": {"type": "string", "description": "2-4 sentences, include times."},
                           "recommended_action": {"type": "string"},
                           "false_positive": {"type": "boolean"}}}}},
]


class IncidentReasoner:
    def __init__(self, cfg: ReasoningConfig, aggregator: IncidentAggregator,
                 client: ChatClient | None = None) -> None:
        self.cfg = cfg
        self.agg = aggregator
        self.client = client
        if client is None and cfg.enabled:
            self.client = OpenAICompatClient(cfg.endpoint, cfg.model, cfg.api_key_env, cfg.timeout_s)

    # -- tools -------------------------------------------------------------
    def _tool(self, inc: Incident, name: str, args: dict[str, Any]) -> Any:
        if name == "get_observations":
            limit = int(args.get("limit") or 20)
            obs = inc.observations
            if len(obs) > limit:  # keep first, last and an even sample in between
                step = len(obs) / limit
                obs = [obs[int(i * step)] for i in range(limit - 1)] + [obs[-1]]
            return [{"t": round(o.timestamp, 2), "frame": o.frame_index, "conf": round(o.confidence, 3),
                     "source": o.source, "vlm_verified": o.verified, "vlm_note": o.vlm_note,
                     "details": o.details} for o in obs]
        if name == "get_recent_incidents":
            minutes = float(args.get("minutes") or 30)
            return [i.to_record() for i in self.agg.recent(inc.stream_id, inc.start_ts - minutes * 60)
                    if i.id != inc.id][-10:]
        return {"error": f"unknown tool {name}"}

    def _overview(self, inc: Incident, interim: bool) -> str:
        r = inc.to_record()
        verdicts = [o.verified for o in inc.observations]
        return json.dumps({
            "status": "ongoing (interim report)" if interim else "closed",
            "incident_id": inc.id, "stream_id": inc.stream_id, "kind": inc.kind, "track_id": inc.track_id,
            "start": r["start_iso"], "end": r["end_iso"], "duration_s": r["duration_s"],
            "n_observations": len(inc.observations), "max_confidence": r["max_confidence"],
            "vlm_yes": verdicts.count(True), "vlm_no": verdicts.count(False), "vlm_unchecked": verdicts.count(None),
            "sample_vlm_notes": r["vlm_notes"],
        })

    # -- main loop ---------------------------------------------------------
    def summarize(self, inc: Incident, interim: bool = False) -> Incident:
        if self.client is None:
            return self._fallback(inc)
        messages: list[dict] = [{"role": "system", "content": _SYSTEM},
                                {"role": "user", "content": "New incident:\n" + self._overview(inc, interim)}]
        try:
            for step in range(self.cfg.max_steps):
                last = step == self.cfg.max_steps - 1
                kw: dict[str, Any] = {"temperature": self.cfg.temperature, "max_tokens": 1024}
                if last:
                    kw["tool_choice"] = {"type": "function", "function": {"name": "file_incident"}}
                msg = self.client.chat(messages, tools=TOOLS, **kw)
                calls = msg.get("tool_calls") or []
                if not calls:
                    data = extract_json(msg.get("content"))
                    if data and "summary" in data:
                        return self._apply(inc, data)
                    messages.append({"role": "assistant", "content": msg.get("content") or ""})
                    messages.append({"role": "user", "content": "Call file_incident now."})
                    continue
                messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
                for c in calls:
                    fn = c.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    if fn.get("name") == "file_incident":
                        return self._apply(inc, args)
                    result = self._tool(inc, fn.get("name", ""), args)
                    messages.append({"role": "tool", "tool_call_id": c.get("id", ""),
                                     "content": json.dumps(result, default=str)})
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (400, 422):
                # Some hosted models reject `tools`; ask for the same JSON in one shot instead.
                try:
                    return self._summarize_no_tools(inc, interim)
                except Exception as e2:
                    log.warning("Nemotron (no-tools) failed for %s: %s; using fallback", inc.id, e2)
            else:
                log.warning("Nemotron reasoning failed for %s: %s; using fallback", inc.id, e)
        return self._fallback(inc)

    def _summarize_no_tools(self, inc: Incident, interim: bool) -> Incident:
        prompt = ("New incident:\n" + self._overview(inc, interim) + "\nObservations:\n"
                  + json.dumps(self._tool(inc, "get_observations", {"limit": 20}), default=str)
                  + "\nRecent incidents on this stream:\n"
                  + json.dumps(self._tool(inc, "get_recent_incidents", {"minutes": 30}), default=str)
                  + '\nReply with JSON only: {"title": str, "severity": "low|medium|high|critical", '
                  '"summary": str, "recommended_action": str, "false_positive": bool}')
        msg = self.client.chat([{"role": "system", "content": _SYSTEM.replace(
            "- Finish by calling file_incident exactly once.", "")}, {"role": "user", "content": prompt}],
            temperature=self.cfg.temperature, max_tokens=2048)
        data = extract_json(msg.get("content"))
        if not data or "summary" not in data:
            raise ValueError("no JSON incident in reply")
        return self._apply(inc, data)

    def _apply(self, inc: Incident, data: dict) -> Incident:
        inc.title = str(data.get("title") or inc.kind)[:120]
        sev = str(data.get("severity", "")).lower()
        inc.severity = sev if sev in {"low", "medium", "high", "critical"} else SEVERITY.get(inc.kind, "medium")
        inc.summary = str(data.get("summary") or "")[:1200]
        inc.recommended_action = str(data.get("recommended_action") or ACTIONS.get(inc.kind, ""))[:400]
        inc.false_positive = bool(data.get("false_positive", False))
        inc.reasoning_source = "nemotron"
        return inc

    def _fallback(self, inc: Incident) -> Incident:
        r = inc.to_record()
        who = f"track {inc.track_id}" if inc.track_id is not None else "the scene"
        inc.title = f"{inc.kind.replace('_', ' ')} on {inc.stream_id}"
        inc.severity = SEVERITY.get(inc.kind, "medium")
        inc.summary = (f"{inc.kind.replace('_', ' ').capitalize()} involving {who} on stream {inc.stream_id} "
                       f"from {r['start_iso']} to {r['end_iso']} ({r['duration_s']}s, {r['n_observations']} "
                       f"observations, max confidence {r['max_confidence']}, {r['n_vlm_verified']} VLM-confirmed).")
        inc.recommended_action = ACTIONS.get(inc.kind, ACTIONS["vlm_hazard"])
        inc.reasoning_source = "fallback"
        return inc

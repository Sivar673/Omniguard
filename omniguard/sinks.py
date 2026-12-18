"""Where incident logs go: JSONL file, console, webhook."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import httpx

from .types import Incident, Violation

log = logging.getLogger(__name__)


class JsonlWriter:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")


class IncidentSinks:
    def __init__(self, incident_log: str, webhook_url: str | None = None,
                 detections_log: str | None = None) -> None:
        self.incidents = JsonlWriter(incident_log)
        self.detections = JsonlWriter(detections_log) if detections_log else None
        self.webhook_url = webhook_url
        self._http = httpx.Client(timeout=5.0) if webhook_url else None

    def incident(self, inc: Incident, interim: bool = False) -> None:
        rec = inc.to_record() | {"interim": interim}
        self.incidents.write(rec)
        tag = "INTERIM" if interim else ("FP?" if inc.false_positive else (inc.severity or "").upper())
        log.info("[%s] %s | %s %s-%s | %s", tag, inc.stream_id, inc.title, rec["start_iso"], rec["end_iso"],
                 inc.summary)
        if self._http and not inc.false_positive:
            try:
                self._http.post(self.webhook_url, json=rec)
            except httpx.HTTPError as e:
                log.warning("webhook failed: %s", e)

    def violation(self, v: Violation) -> None:
        if self.detections:
            self.detections.write(v.to_dict())

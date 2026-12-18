"""Minimal OpenAI-compatible chat client (NVIDIA NIM, build.nvidia.com, vLLM, ...)."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Protocol

import httpx

log = logging.getLogger(__name__)


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None, **kw: Any) -> dict: ...


class OpenAICompatClient:
    def __init__(self, endpoint: str, model: str, api_key_env: str = "NVIDIA_API_KEY",
                 timeout_s: float = 60.0, max_retries: int = 5) -> None:
        self.max_retries = max_retries
        # Full URL of the chat endpoint, e.g. https://integrate.api.nvidia.com/v1/chat/completions
        self.endpoint = endpoint
        self.model = model
        key = os.environ.get(api_key_env, "")
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(timeout=timeout_s, headers=headers)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, **kw: Any) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": messages, **kw}
        if tools:
            body["tools"] = tools
            body.setdefault("tool_choice", "auto")
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self._http.post(self.endpoint, json=body)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            # Hosted NIM endpoints rate-limit (429) and occasionally 5xx: back off and retry.
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                wait = float(r.headers.get("Retry-After") or delay)
                log.debug("%s from %s, retrying in %.1fs", r.status_code, self.endpoint, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]
        raise RuntimeError("unreachable")


_THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_json(text: str | None) -> dict | None:
    """Pull the first JSON object out of a model reply (tolerates <think> and ``` fences)."""
    if not text:
        return None
    text = _THINK.sub("", text)
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
        start = text.find("{", start + 1) if not candidates else -1
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None

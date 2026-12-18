import numpy as np
import pytest

from omniguard.types import Frame


@pytest.fixture
def frame():
    def make(stream="s0", index=0, ts=0.0, h=480, w=640):
        return Frame(stream, index, ts, np.zeros((h, w, 3), dtype=np.uint8))
    return make


class FakeChat:
    """Scripted chat client: returns queued messages in order, records requests."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None, **kw):
        self.requests.append({"messages": messages, "tools": tools, **kw})
        r = self.replies.pop(0) if self.replies else {"content": ""}
        return r(messages) if callable(r) else r


@pytest.fixture
def fake_chat():
    return FakeChat

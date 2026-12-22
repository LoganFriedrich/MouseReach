"""The small interface every provider adapter fills.

    send(system_blocks, messages, tools, max_tokens) -> Reply

Neutral shapes (plain dicts, so a transcript is JSON):
    block    {"type": "text", "text": str}
             {"type": "image", "media_type": str, "data": bytes}
             {"type": "tool_result", "tool_call_id": str, "content": [text / image blocks], "is_error": bool}
             any block may carry "cache": True: "everything up to here is the same in the next request" (an adapter with a prompt cache marks
             it, another ignores it)
    message  {"role": "user", "content": [blocks]}
             {"role": "assistant", "content": [...], "raw": what the provider sent, given back to it unchanged}
    tool     {"name", "description", "input_schema"} (JSON Schema)

An adapter translates and nothing else: no retry (http.py owns it), no scoring, no file. It never puts the API key into an exception, a
transcript or a log. ``Reply.model_reported`` is the model the PROVIDER says answered; the qualification is tied to it.

ASCII-only text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

STOP_TOOL, STOP_END, STOP_MAX, STOP_REFUSAL, STOP_OTHER = "tool_use", "end", "max_tokens", "refusal", "other"


@dataclass
class Usage:
    input: int = 0            # fresh input tokens (not read from a cache)
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def add(self, other: "Usage") -> "Usage":
        self.input += other.input
        self.output += other.output
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        return self

    def as_dict(self) -> Dict[str, int]:
        return {"input": self.input, "output": self.output, "cache_read": self.cache_read, "cache_write": self.cache_write}

    @property
    def new_tokens(self) -> int:
        """What the token caps count: everything but cache reads (those are counted in money, at their own price)."""
        return self.input + self.output + self.cache_write


@dataclass
class ToolCall:
    id: str
    name: str
    args: Dict[str, Any]


@dataclass
class Reply:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    stop: str = STOP_END
    usage: Usage = field(default_factory=Usage)
    model_reported: str = ""
    request_id: str = ""
    raw: Any = None           # the assistant turn as the provider sent it; goes back unchanged in the next request


class ProviderError(Exception):
    """A request that did not give a reply. ``kind``: auth, rate, overloaded, server, network, bad_request, too_large, other. The text never
    holds the key."""

    def __init__(self, kind: str, message: str, status: Optional[int] = None, request_id: str = ""):
        super().__init__(message)
        self.kind, self.status, self.request_id = kind, status, request_id


class Provider:
    """One model at one provider. Subclasses set ``name`` and fill ``send``."""
    name = "?"

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None, settings=None, transport=None):
        self.model, self._key, self.base_url, self.settings = model, api_key, base_url, settings
        self.transport = transport           # http.Transport; None = the real one

    def send(self, system_blocks: List[dict], messages: List[dict], tools: List[dict], max_tokens: int) -> Reply:
        raise NotImplementedError

    def __repr__(self) -> str:                # never the key
        return "<%s provider, model %s>" % (self.name, self.model)


def text_block(text: str, cache: bool = False) -> dict:
    b = {"type": "text", "text": text}
    if cache:
        b["cache"] = True
    return b


def image_block(media_type: str, data: bytes, cache: bool = False) -> dict:
    b = {"type": "image", "media_type": media_type, "data": data}
    if cache:
        b["cache"] = True
    return b

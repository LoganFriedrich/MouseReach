"""Claude through the Messages API (POST /v1/messages), the default and reference adapter.

Written from the Claude API reference (claude-api skill, cached 2026-12-10); plain HTTPS so recorded exchanges replay:
    headers       x-api-key, anthropic-version: 2026-10-21, content-type: application/json
    no sampling   temperature / top_p / top_k are an error on this API version and are never sent
    thinking      always on for the current models; the ``thinking`` field is left out (adaptive), depth is ``output_config.effort`` when the
                  settings name one. Thinking blocks of a reply go back UNCHANGED in the next request (Reply.raw), as the API requires.
    tools         client tools, tool_choice left on auto (a forced choice is an error on the current models); the brief names the tools
    vision        base64 image blocks; pictures come first in a tool result, the words after them
    prompt cache  a mark on the last system block (caches tools + rules + brief), a mark where the neutral messages say "cache" (the end of the
                  first user turn: every item's pictures, byte-identical for the three checkers of a batch, so checkers 2 and 3 read them from
                  the cache), and the top-level automatic mark for the growing tail of the tool loop. At most 4 marks.
    usage         input_tokens (fresh), cache_creation_input_tokens, cache_read_input_tokens, output_tokens
    stop_reason   tool_use | end_turn | max_tokens | refusal | pause_turn ...; a refusal is HTTP 200 and is reported, never retried here
    no fallbacks  the server-side model fallback is NOT asked for: an answer must come from the model that passed the gate, so a refusal ends
                  the checker instead of being answered by another model.

ASCII-only text.
"""
from __future__ import annotations

import base64
from typing import List

from . import http
from .base import (Provider, Reply, ToolCall, Usage, STOP_END, STOP_MAX, STOP_OTHER, STOP_REFUSAL, STOP_TOOL)

API_VERSION = "2026-10-21"
DEFAULT_BASE_URL = "https://api.anthropic.com"
_STOPS = {"tool_use": STOP_TOOL, "end_turn": STOP_END, "stop_sequence": STOP_END, "max_tokens": STOP_MAX, "refusal": STOP_REFUSAL}


class AnthropicProvider(Provider):
    name = "anthropic"

    def _cache_mark(self) -> dict:
        ttl = getattr(self.settings, "cache_ttl", "5m") if self.settings is not None else "5m"
        return {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}

    def _block(self, b: dict) -> dict:
        if b["type"] == "text":
            out = {"type": "text", "text": b["text"]}
        elif b["type"] == "image":
            out = {"type": "image", "source": {"type": "base64", "media_type": b["media_type"], "data": base64.standard_b64encode(b["data"]).decode("ascii")}}
        elif b["type"] == "tool_result":
            out = {"type": "tool_result", "tool_use_id": b["tool_call_id"], "content": [self._block(x) for x in b["content"]]}
            if b.get("is_error"):
                out["is_error"] = True
        else:
            raise ValueError("unknown block type %r" % b["type"])
        if b.get("cache"):
            out["cache_control"] = self._cache_mark()
        return out

    def body(self, system_blocks: List[dict], messages: List[dict], tools: List[dict], max_tokens: int) -> dict:
        """The request body (also what the identical-first-request test compares)."""
        system = [{"type": "text", "text": b["text"]} for b in system_blocks]
        if system:
            system[-1]["cache_control"] = self._cache_mark()
        msgs = []
        for m in messages:
            if m["role"] == "assistant":
                msgs.append({"role": "assistant", "content": m["raw"] if m.get("raw") is not None else [self._block(b) for b in m["content"]]})
            else:
                msgs.append({"role": "user", "content": [self._block(b) for b in m["content"]]})
        body = {"model": self.model, "max_tokens": int(max_tokens), "system": system,
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]} for t in tools],
                "messages": msgs}
        if len(msgs) > 1:
            body["cache_control"] = {"type": "ephemeral"}          # automatic mark on the growing tail
        effort = getattr(self.settings, "effort", None) if self.settings is not None else None
        if effort:
            body["output_config"] = {"effort": effort}
        return body

    def send(self, system_blocks, messages, tools, max_tokens) -> Reply:
        url = (self.base_url or DEFAULT_BASE_URL).rstrip("/") + "/v1/messages"
        headers = {"content-type": "application/json", "x-api-key": self._key, "anthropic-version": API_VERSION}
        timeout = float(getattr(self.settings, "request_timeout_s", 600) if self.settings is not None else 600)
        doc, rh = http.post_json(url, headers, self.body(system_blocks, messages, tools, max_tokens), secret=self._key, timeout=timeout,
                                 transport=self.transport, request_id_header="request-id")
        content = doc.get("content") or []
        u = doc.get("usage") or {}
        stop = _STOPS.get(str(doc.get("stop_reason")), STOP_OTHER)
        calls = [ToolCall(id=str(b.get("id")), name=str(b.get("name")), args=b.get("input") if isinstance(b.get("input"), dict) else {})
                 for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
        return Reply(text="".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"),
                     tool_calls=calls, stop=stop,
                     usage=Usage(input=int(u.get("input_tokens") or 0), output=int(u.get("output_tokens") or 0),
                                 cache_read=int(u.get("cache_read_input_tokens") or 0), cache_write=int(u.get("cache_creation_input_tokens") or 0)),
                     model_reported=str(doc.get("model") or ""), request_id=rh.get("request-id", "") or str(doc.get("id") or ""), raw=content)

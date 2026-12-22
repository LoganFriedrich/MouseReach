"""Any service that speaks the OpenAI chat-completions shape (POST <base_url>/chat/completions): OpenAI itself, or a compatible server.

    key           Authorization: Bearer <key>
    pictures      image_url parts with a data: URL. The "tool" role takes words only, so a look's picture follows its tool result in a user
                  message of its own.
    tools         "function" tools; arguments arrive as a JSON string and are parsed here (a string that does not parse gives empty arguments,
                  which the conversation answers as a refused call)
    usage         prompt_tokens (of which prompt_tokens_details.cached_tokens were read from a cache), completion_tokens
    cache marks   ignored: these services cache by themselves or not at all

``checkers.base_url`` must be set for this adapter (e.g. https://api.openai.com/v1). It is in the registry but a lab runs it only after adding
"openai_compat" to checkers.allowed_providers and qualifying the model.

ASCII-only text.
"""
from __future__ import annotations

import base64
import json
from typing import List

from . import http
from .base import Provider, ProviderError, Reply, ToolCall, Usage, STOP_END, STOP_MAX, STOP_OTHER, STOP_REFUSAL, STOP_TOOL

_STOPS = {"tool_calls": STOP_TOOL, "function_call": STOP_TOOL, "stop": STOP_END, "length": STOP_MAX, "content_filter": STOP_REFUSAL}


class OpenAICompatProvider(Provider):
    name = "openai_compat"

    @staticmethod
    def _parts(blocks: List[dict]) -> List[dict]:
        out = []
        for b in blocks:
            if b["type"] == "text":
                out.append({"type": "text", "text": b["text"]})
            elif b["type"] == "image":
                out.append({"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (b["media_type"], base64.standard_b64encode(b["data"]).decode("ascii"))}})
        return out

    def body(self, system_blocks, messages, tools, max_tokens) -> dict:
        msgs = [{"role": "system", "content": "\n\n".join(b["text"] for b in system_blocks)}] if system_blocks else []
        for m in messages:
            if m["role"] == "assistant":
                msgs.append(m["raw"] if m.get("raw") is not None else {"role": "assistant", "content": "".join(b.get("text", "") for b in m["content"])})
                continue
            results = [b for b in m["content"] if b["type"] == "tool_result"]
            pictures = []
            for r in results:
                words = " ".join(x["text"] for x in r["content"] if x["type"] == "text")
                imgs = [x for x in r["content"] if x["type"] == "image"]
                msgs.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": words or "(see the picture that follows)"})
                if imgs:
                    pictures += [{"type": "text", "text": "Picture for tool call %s:" % r["tool_call_id"]}] + imgs
            rest = [b for b in m["content"] if b["type"] != "tool_result"] + pictures
            if rest:
                msgs.append({"role": "user", "content": self._parts(rest)})
        return {"model": self.model, "max_tokens": int(max_tokens), "messages": msgs,
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]}

    def send(self, system_blocks, messages, tools, max_tokens) -> Reply:
        if not self.base_url:
            raise ProviderError("bad_request", "checkers.base_url is not set: the openai_compat provider needs the service's address")
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"content-type": "application/json", "authorization": "Bearer " + self._key}
        timeout = float(getattr(self.settings, "request_timeout_s", 600) if self.settings is not None else 600)
        doc, rh = http.post_json(url, headers, self.body(system_blocks, messages, tools, max_tokens), secret=self._key, timeout=timeout,
                                 transport=self.transport, request_id_header="x-request-id")
        choice = (doc.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append(ToolCall(id=str(c.get("id")), name=str(fn.get("name")), args=args if isinstance(args, dict) else {}))
        u = doc.get("usage") or {}
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        stop = _STOPS.get(str(choice.get("finish_reason")), STOP_OTHER)
        if calls and stop != STOP_MAX:
            stop = STOP_TOOL
        raw = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
        raw.setdefault("role", "assistant")
        return Reply(text=msg.get("content") if isinstance(msg.get("content"), str) else "", tool_calls=calls, stop=stop,
                     usage=Usage(input=max(0, int(u.get("prompt_tokens") or 0) - cached), output=int(u.get("completion_tokens") or 0), cache_read=cached),
                     model_reported=str(doc.get("model") or ""), request_id=rh.get("x-request-id", "") or str(doc.get("id") or ""), raw=raw)

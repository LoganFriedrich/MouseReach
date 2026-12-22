"""A provider that replays recorded checker behaviour: for tests, for ``--dry-run`` free rehearsals and for proving the run loop. No network.

It is NOT in the registry: a lab cannot run it by a setting. A test hands the runner a factory that makes one per (role, batch).

A script says what the recorded checker did: the looks it asked for (in order) and the rows it submitted.
    {"looks": [{"item", "frames", "step", "view", "zoom", "points"}, ...],
     "answers": {item: {"outcome", "causal_reach", "reason"}},
     "hold_back": [items left out of the first submit and given when asked again], "never": [items never given], "refuse": bool}
The fake is stateless: it reads where the conversation stands from the messages, as a real model does, so a redone checker behaves the same.
It keeps the sha256 of each first request it saw and "reads from cache" when it has seen the same bytes before: that is how a test sees that
the three checkers of a batch sent identical first requests.

ASCII-only text.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from typing import Dict, List, Optional

from .base import Provider, Reply, ToolCall, Usage, STOP_END, STOP_REFUSAL, STOP_TOOL

LOOKS_PER_TURN = 4


def request_hash(system_blocks, messages, tools) -> str:
    h = hashlib.sha256()

    def feed(o):
        if isinstance(o, (bytes, bytearray)):
            h.update(b"B" + hashlib.sha256(bytes(o)).digest())
        elif isinstance(o, dict):
            for k in sorted(o):
                h.update(k.encode())
                feed(o[k])
        elif isinstance(o, (list, tuple)):
            for x in o:
                feed(x)
        else:
            h.update(json.dumps(o).encode())

    feed([system_blocks, messages, tools])
    return h.hexdigest()


class FakeProvider(Provider):
    name = "fake"

    def __init__(self, model: str, script: dict, cache: Optional[set] = None, reported: Optional[str] = None, log: Optional[list] = None):
        super().__init__(model, api_key="")
        self.script, self.cache = script, cache if cache is not None else set()
        self.reported = reported or model
        self.log = log if log is not None else []            # one entry per request: {"first_hash", "turn", "model"}

    def send(self, system_blocks, messages, tools, max_tokens) -> Reply:
        turn = sum(1 for m in messages if m["role"] == "assistant")
        first = request_hash(system_blocks, messages[:1], tools)
        pic_bytes = sum(len(b["data"]) for b in messages[0]["content"] if b.get("type") == "image")
        hit = first in self.cache
        self.cache.add(first)
        prefix = 2000 + pic_bytes // 300
        usage = Usage(input=400 + 150 * turn, output=300,
                      cache_read=prefix if (hit or turn) else 0, cache_write=0 if (hit or turn) else prefix)
        self.log.append({"first_hash": first, "turn": turn, "model": self.model, "cached": hit})
        rep = dict(usage=usage, model_reported=self.reported, request_id="fake_%s_%02d" % (first[:8], turn))
        s = self.script
        if s.get("refuse"):
            return Reply(text="", stop=STOP_REFUSAL, **rep)
        looks = s.get("looks") or []
        n_look_turns = -(-len(looks) // LOOKS_PER_TURN)
        if turn < n_look_turns:
            chunk = looks[turn * LOOKS_PER_TURN:(turn + 1) * LOOKS_PER_TURN]
            return Reply(text="", stop=STOP_TOOL, tool_calls=[ToolCall(id="look_%d_%d" % (turn, i), name="look", args=dict(a)) for i, a in enumerate(chunk)], **rep)
        hold = set(s.get("hold_back") or []) | set(s.get("never") or [])
        rows = lambda keep: [dict(item=i, **a) for i, a in s["answers"].items() if keep(i)]
        if turn == n_look_turns:
            return Reply(text="", stop=STOP_TOOL, tool_calls=[ToolCall(id="submit_%d" % turn, name="submit_answers", args={"rows": rows(lambda i: i not in hold)})], **rep)
        asked = any(b.get("type") == "text" and b["text"].startswith("Rows are missing") for b in messages[-1]["content"]) if messages[-1]["role"] == "user" else False
        late = rows(lambda i: i in set(s.get("hold_back") or []))
        if asked and late:
            return Reply(text="", stop=STOP_TOOL, tool_calls=[ToolCall(id="submit_%d" % turn, name="submit_answers", args={"rows": late})], **rep)
        return Reply(text="Done.", stop=STOP_END, **rep)


def answers_from_csv(text: str) -> Dict[str, dict]:
    """A pilot answer file (item,outcome,causal_reach,reason; a comma inside the reason does not break a row)."""
    out = {}
    for line in io.StringIO(text.lstrip("\ufeff")):
        p = line.rstrip("\r\n").split(",", 3)
        k = p[0].strip().strip('"')
        if len(k) == 3 and k[0] == "C" and k[1:].isdigit() and len(p) >= 3 and p[1].strip().strip('"'):
            out[k] = {"outcome": p[1].strip().strip('"'), "causal_reach": p[2].strip().strip('"'), "reason": p[3].strip().strip('"') if len(p) > 3 else ""}
    return out


def looks_from_log(text: str) -> List[dict]:
    """A pilot look log (time,batch,item,first-last,step,view,zoom,points,seconds)."""
    out = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 8:
            out.append({"item": row[2], "frames": row[3], "step": int(row[4]), "view": row[5], "zoom": int(row[6]), "points": row[7]})
    return out

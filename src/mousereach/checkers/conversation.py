"""One checker judging one batch: one conversation, a tool loop for "look", answers through "submit_answers".

The first request is built from the batch alone (rules and brief as system text, then the item list and every item's standard pictures), so it
is byte-identical for every checker of the batch: nothing in it names the checker. A provider with a prompt cache therefore reads the pictures
from the cache for checkers 2 and 3. The conversation carries item ids only (C01, C02, ...): no file name, no animal, no word on which item is a
control.

Limits, all told to the checker in the tool results: ``max_looks_per_item`` looks per item, ``max_tiles_per_look`` frames per look,
``max_turns`` requests, and room for pictures in one request (``max_request_mb``).

Answers: rows may come in one call or several; a later row for an item replaces the earlier. When the checker stops with rows missing it is
asked ONCE more, for the missing items only. Still missing, declined by the provider, or out of turns: the checker has failed, and with it the
batch (a batch is never scored on part of its answers).

ASCII-only text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import pictures, prompts
from .providers.base import (Reply, Usage, image_block, text_block, STOP_MAX, STOP_REFUSAL)

OUTCOME_WORDS = ("retrieved", "displaced", "untouched", "cannot tell")


@dataclass
class CheckerResult:
    ok: bool
    answers: Dict[str, dict] = field(default_factory=dict)
    failed: str = ""
    usage: Usage = field(default_factory=Usage)
    messages: List[dict] = field(default_factory=list)
    requests: List[dict] = field(default_factory=list)
    looks: List[dict] = field(default_factory=list)
    model_reported: str = ""
    turns: int = 0


def system_blocks(escalation: bool) -> List[dict]:
    return [text_block(prompts.text("rules.txt")), text_block(prompts.text("escalation_brief.txt" if escalation else "brief.txt"))]


def item_list_text(batch: dict) -> str:
    lines = ["ITEM LIST (%d items). Each line: item, the segment's first and last frame, every detected reach with its first and last frame%s."
             % (len(batch["items"]), ", what is in dispute" if any(i.get("in_dispute") for i in batch["items"]) else "")]
    for it in batch["items"]:
        rr = "; ".join("R%d=%d-%d" % (k + 1, a, b) for k, (a, b) in enumerate(it["reaches"])) or "no reach detected"
        line = "%s | segment %d-%d | reaches: %s" % (it["item"], it["segment_start"], it["segment_end"], rr)
        if it.get("in_dispute"):
            line += " | in_dispute: %s" % it["in_dispute"]
        lines.append(line)
    return "\n".join(lines)


def first_message(batch: dict, pictures_dir, settings) -> dict:
    """The first user turn: the item list, then both standard pictures of every item in order. The same bytes for every checker."""
    content = [text_block(item_list_text(batch))]
    d = Path(pictures_dir)
    for it in batch["items"]:
        for kind, words in (("closeup", "close-up"), ("wide", "wide picture")):
            parts = pictures.payload_parts((d / ("%s_%s.png" % (it["item"], kind))).read_bytes(), settings.image_max_edge, settings.image_quality)
            for n, (mt, data) in enumerate(parts, 1):
                content.append(text_block("Item %s, %s%s:" % (it["item"], words, " (part %d of %d)" % (n, len(parts)) if len(parts) > 1 else "")))
                content.append(image_block(mt, data))
    content.append(text_block("Judge every item, look further as you need, then submit your answers.", cache=True))
    return {"role": "user", "content": content}


def _picture_bytes(messages: List[dict]) -> int:
    n = 0
    for m in messages:
        for b in m.get("content") or []:
            if b.get("type") == "image":
                n += len(b["data"])
            elif b.get("type") == "tool_result":
                n += sum(len(x["data"]) for x in b["content"] if x.get("type") == "image")
    return n


def _rows_of(args: dict, items: set) -> (Dict[str, dict], List[str]):
    good, bad = {}, []
    rows = args.get("rows")
    if not isinstance(rows, list):
        return good, ["rows must be a list"]
    for r in rows:
        if not isinstance(r, dict):
            bad.append("a row is not a record")
            continue
        item = str(r.get("item") or "").strip().upper()
        outcome = str(r.get("outcome") or "").strip().lower()
        if item not in items:
            bad.append("%s is not an item of the list" % (item or "(no item)"))
        elif outcome not in OUTCOME_WORDS and not outcome.startswith("displaced"):
            bad.append("%s: outcome must be one of retrieved, displaced, untouched, cannot tell" % item)
        else:
            good[item] = {"outcome": outcome, "causal_reach": str(r.get("causal_reach") or "").strip(), "reason": " ".join(str(r.get("reason") or "").split())}
    return good, bad


def run_checker(provider, batch: dict, pictures_dir, settings, looker: Callable[[str, dict], tuple], budget, role: str,
                escalation: bool = False, on_reply: Optional[Callable[[Reply], None]] = None) -> CheckerResult:
    """Run one checker over ``batch`` (the batch.json record). ``looker(item, args) -> (png bytes, info)`` makes a look (raising
    pictures.LookRefused with words for the checker). ``budget.check()`` runs before every request and may raise cost.CapReached, which goes
    up: the checker is then unfinished, not failed. ``on_reply`` sees every reply first (the reported-model check)."""
    items = [it["item"] for it in batch["items"]]
    item_set = set(items)
    system = system_blocks(escalation)
    res = CheckerResult(ok=False, messages=[first_message(batch, pictures_dir, settings)])
    looks_left = {i: settings.max_looks_per_item for i in items}
    room = int(settings.max_request_mb * 1024 * 1024 * 3 / 4)          # pictures are sent base64: 4 bytes for 3
    asked_again = False

    def missing() -> List[str]:
        return [i for i in items if i not in res.answers]

    for turn in range(settings.max_turns):
        budget.check()
        reply = provider.send(system, res.messages, prompts.TOOLS, settings.max_output_tokens)
        res.turns = turn + 1
        res.usage.add(reply.usage)
        cash = budget.spend(reply.usage, provider.model, batch["id"], role, reply.request_id)
        res.requests.append(dict(turn=turn + 1, request_id=reply.request_id, model_reported=reply.model_reported, stop=reply.stop,
                                 money=round(cash, 6), **reply.usage.as_dict()))
        res.model_reported = reply.model_reported or res.model_reported
        if on_reply:
            on_reply(reply)
        res.messages.append({"role": "assistant", "content": ([text_block(reply.text)] if reply.text else []) +
                             [{"type": "tool_call", "id": c.id, "name": c.name, "args": c.args} for c in reply.tool_calls], "raw": reply.raw})
        if reply.stop == STOP_REFUSAL:
            res.failed = "the provider declined to answer"
            return res
        left = settings.max_turns - turn - 1
        if reply.tool_calls:
            results = []
            for c in reply.tool_calls:
                if reply.stop == STOP_MAX:
                    results.append({"type": "tool_result", "tool_call_id": c.id, "is_error": True,
                                    "content": [text_block("Your reply was cut off before this call was complete. Send it again.")]})
                elif c.name == "look":
                    results.append(_look(c, item_set, looks_left, looker, settings, res, room))
                elif c.name == "submit_answers":
                    good, bad = _rows_of(c.args, item_set)
                    res.answers.update(good)
                    words = "Rows received: %d." % len(good)
                    if bad:
                        words += " Not taken: " + "; ".join(bad[:8]) + "."
                    words += (" Items still without a row: %s." % ", ".join(missing())) if missing() else " Every item has a row."
                    results.append({"type": "tool_result", "tool_call_id": c.id, "is_error": bool(bad and not good), "content": [text_block(words)]})
                else:
                    results.append({"type": "tool_result", "tool_call_id": c.id, "is_error": True, "content": [text_block("There is no such tool.")]})
            if not missing():
                res.ok = True
                return res
            if left <= 3:
                results[-1]["content"].append(text_block("You have %d request(s) left: submit a row for every item now." % left))
            res.messages.append({"role": "user", "content": results})
            continue
        if not missing():
            res.ok = True
            return res
        if asked_again:
            break
        asked_again = True
        res.messages.append({"role": "user", "content": [text_block("Rows are missing for: %s. Give them now with submit_answers (only these items)."
                                                                    % ", ".join(missing()))]})
    res.failed = "no answer for %s after %d request(s)" % (", ".join(missing()), res.turns)
    return res


def _look(call, item_set, looks_left, looker, settings, res: CheckerResult, room: int) -> dict:
    def refuse(words):
        return {"type": "tool_result", "tool_call_id": call.id, "is_error": True, "content": [text_block(words)]}

    item = str(call.args.get("item") or "").strip().upper()
    if item not in item_set:
        return refuse("%s is not an item of the list." % (item or "(no item)"))
    if looks_left[item] <= 0:
        return refuse("No looks left for %s: answer it with what you have seen." % item)
    try:
        png, info = looker(item, call.args)
    except pictures.LookRefused as e:
        return refuse("%s (This did not use up a look.)" % e)
    parts = pictures.payload_parts(png, settings.image_max_edge, settings.image_quality)
    if _picture_bytes(res.messages) + sum(len(d) for _, d in parts) > room:
        return refuse("There is no room for more pictures in this conversation: answer with what you have seen.")
    looks_left[item] -= 1
    res.looks.append(dict(item=item, frames="%d-%d" % (info["first"], info["last"]), step=info["step"], tiles=info["tiles"],
                          view=str(call.args.get("view") or "sa"), zoom=int(call.args.get("zoom") or 1), points=str(call.args.get("points") or "on")))
    content = [image_block(mt, d) for mt, d in parts]
    content.append(text_block("%s frames %d-%d, every %d frame(s), %d shown. Looks left for %s: %d."
                              % (item, info["first"], info["last"], info["step"], info["tiles"], item, looks_left[item])))
    return {"type": "tool_result", "tool_call_id": call.id, "content": content}


def looker_for(key_items: List[dict], pictures_dir, settings) -> Callable[[str, dict], tuple]:
    """The real look: renders from the item's video with the one renderer. ``key_items`` never leaves this closure."""
    by = {k["item"]: k for k in key_items}
    d = Path(pictures_dir)

    def look(item: str, args: dict):
        try:
            step, zoom = int(args.get("step") or 0), int(args.get("zoom") or 1)
        except (TypeError, ValueError):
            raise pictures.LookRefused("step and zoom must be whole numbers")
        return pictures.render_look(by[item], d / ("%s_pose.npz" % item), str(args.get("frames") or ""), step, str(args.get("view") or "sa"), zoom,
                                    str(args.get("points") or "on").lower() != "off", settings.max_tiles_per_look)

    return look

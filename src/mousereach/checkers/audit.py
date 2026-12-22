"""The record of what was asked and answered, kept beside each batch (batches/<id>/audit/).

checker_<role>_transcript.json   the whole conversation of one checker: every message and reply in order, pictures replaced by their sha256
                                 and size (the pictures themselves are in pictures/ and can be made again from the look's arguments), every
                                 request's id, usage and the model the provider reported.
record.json                      who decided: provider, model, the model as reported, prompt hash, code version, when.

Never in it: the API key (it is not in any message), the key of the batch (which item is a control and its truth).

ASCII-only text.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import List

from . import VERSION, state


def strip(obj):
    """A copy of messages / blocks that is JSON: picture bytes become {"sha256", "bytes"}; provider-raw content is kept (it is JSON)."""
    if isinstance(obj, (bytes, bytearray)):
        return {"sha256": hashlib.sha256(bytes(obj)).hexdigest(), "bytes": len(obj)}
    if isinstance(obj, dict):
        if obj.get("type") == "image" and isinstance(obj.get("source"), dict):          # a provider-shaped picture
            return {"type": "image", "source": "omitted"}
        return {k: strip(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strip(x) for x in obj]
    return obj


def write_transcript(batch_dir, role: str, messages: List[dict], requests: List[dict]) -> None:
    state.write_json(Path(batch_dir) / "audit" / ("checker_%s_transcript.json" % role), {"role": role, "messages": strip(messages), "requests": requests})


def write_record(batch_dir, doc: dict) -> None:
    state.write_json(Path(batch_dir) / "audit" / "record.json", dict(doc, code_version=VERSION, written_at=time.strftime("%Y-%m-%d %H:%M:%S")))

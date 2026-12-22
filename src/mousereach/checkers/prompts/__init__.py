"""The texts every checker is given (package data) and the hash that names them.

rules.txt             how to judge one item (the pilot's rules text; only the names of the pictures and of the item list follow the tool)
brief.txt             the first-stage checker's task
escalation_brief.txt  the second-stage checker's task

prompt_hash() covers everything that decides what a checker sees and may do: the three texts, the two tools' definitions, the picture layout
version, the pictures' size and quality as sent, and the look limits. A model is qualified for one provider | model | prompt hash; when any
part changes the hash changes and the model must pass the gate again before it may answer.

ASCII-only text.
"""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import List

TEXTS = ("rules.txt", "brief.txt", "escalation_brief.txt")

LOOK_TOOL = {
    "name": "look",
    "description": "Make one more picture of one item: the frames you name, at the view and zoom you choose. Returns the picture.",
    "input_schema": {
        "type": "object",
        "properties": {
            "item": {"type": "string", "description": "The item, e.g. C03"},
            "frames": {"type": "string", "description": "One frame or a range, e.g. 12340 or 12340-12360"},
            "step": {"type": "integer", "description": "Show every n-th frame of the range (default: as few as fit one picture)"},
            "view": {"type": "string", "enum": ["sa", "tray", "box"], "description": "sa = scoring-area close-up (default), tray = whole tray, box = box front and slit"},
            "zoom": {"type": "integer", "enum": [1, 2, 3], "description": "Enlargement (default 1)"},
            "points": {"type": "string", "enum": ["on", "off"], "description": "Draw the pose dots (default on); off when they cover the pellet"},
        },
        "required": ["item", "frames"],
        "additionalProperties": False,
    },
}

SUBMIT_TOOL = {
    "name": "submit_answers",
    "description": "Give your answers: one row per item. Call it when you are sure; every item of the list needs a row.",
    "input_schema": {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "string"},
                        "outcome": {"type": "string", "enum": ["retrieved", "displaced", "untouched", "cannot tell"]},
                        "causal_reach": {"type": "string", "description": "R1, R2, ... from the item list, or none, or cannot tell"},
                        "reason": {"type": "string", "description": "One short sentence naming the frames that decided it"},
                    },
                    "required": ["item", "outcome", "causal_reach", "reason"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["rows"],
        "additionalProperties": False,
    },
}

TOOLS: List[dict] = [LOOK_TOOL, SUBMIT_TOOL]


def text(name: str) -> str:
    if name not in TEXTS:
        raise ValueError("no such prompt text: %s" % name)
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")


def prompt_hash(settings=None) -> str:
    """sha256 over the texts, the tools, the picture layout and (from ``settings``) the picture and look limits; 16 hex digits are shown to
    people, the whole value is stored."""
    from .. import pictures
    h = hashlib.sha256()
    for name in TEXTS:
        h.update(name.encode() + b"\0" + text(name).replace("\r\n", "\n").encode("utf-8") + b"\0")
    h.update(json.dumps(TOOLS, sort_keys=True).encode())
    h.update(pictures.LAYOUT_VERSION.encode())
    if settings is not None:
        h.update(json.dumps({k: getattr(settings, k) for k in ("image_max_edge", "image_quality", "max_looks_per_item", "max_tiles_per_look",
                                                               "max_turns", "batch_cases", "batch_controls", "effort")}, sort_keys=True).encode())
    return h.hexdigest()

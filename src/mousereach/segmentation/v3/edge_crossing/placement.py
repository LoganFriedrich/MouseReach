"""What a check returns, and the one placement choice."""
from __future__ import annotations

from dataclasses import dataclass

# People cut a median 3 frames BEFORE the left edge reaches the middle (measured on the trusted videos). The driver
# places a crossing-based cut this many frames before the crossing (0 = at the crossing). Chosen once, from
# {0, 3}, by edgeseg_eval.py (which reports both).
BEFORE_CROSSING = 3
# The last cut: people cut a median 6 frames after the last frame at which all four corners are confident.
AFTER_LEAVE = 6


@dataclass
class Placement:
    frame: int
    check: str
    note: str = ""


@dataclass
class Unresolved:
    reason: str          # plain words a reviewer could act on
    frame: int | None = None

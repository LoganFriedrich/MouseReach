"""Check 1 (second pass), the clean cut: a new scoring area arrives (the tray was left of the middle, the left edge jumps right
by about a ruler) and its left edge then crosses the middle once, leftward, within 25 frames, with no lost frame and no
rise on the way, staying left afterwards. Placed at the crossing, 3 frames before (placement.BEFORE_CROSSING). The rest
position is NOT required."""
from __future__ import annotations

from . import pass2 as Q
from . import placement as P

NAME = "1_clean_pass"
MAX_T = 25
MIN_VEL = -0.09           # a flip of the tracker back to the neighbouring area reads as a fast drop, a pass is slow
MAX_RISE = 0.10


def resolve(g, ev, d=None):
    d = d if d is not None else Q.describe(g, ev)
    if ev["status"] != "ok" or d["jS"] is None or not Q.is_real_change(ev, d):
        return None
    if d["jS"] != d["j1"] or d["t_cross"] > MAX_T or d["pass_longest_gap"] > 0 or d["pass_lost_frac"] > 0:
        return None
    if d["pass_max_rise_r"] > MAX_RISE or d["vel_r"] is None or d["vel_r"] < MIN_VEL:
        return None
    if d["linger"] is None or d["linger"] > Q.LINGER_MAX:
        return None            # the edge lingers on the middle: the cut cannot be told within the stretch
    return P.Placement(d["jS"] - P.BEFORE_CROSSING, NAME, "crossing at %d, jump at %d" % (d["jS"], ev["s"]))

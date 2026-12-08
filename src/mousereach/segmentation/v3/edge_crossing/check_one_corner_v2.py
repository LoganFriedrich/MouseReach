"""Check 4 (second pass), one left corner lost: the pass has lost frames in the two-corner edge; the edge is taken from the good
left corner alone (fixed per-video offset) and judged by the conditions of check 1."""
from __future__ import annotations

from . import check_clean_v2 as K
from . import pass2 as Q
from . import placement as P

NAME = "4_one_left_corner"


def resolve(g, ev, d=None):
    if ev["status"] not in ("ok", "no_cross"):
        return None
    d1 = d if d is not None else Q.describe(g, ev)
    if d1["jS"] is not None and d1["pass_longest_gap"] == 0 and d1["pass_lost_frac"] == 0:
        return None            # nothing was lost: the other checks decide
    d2 = Q.describe(g, ev, e=g.edge2)
    if d2["jS"] is None or d2["jS"] != d2["j1"] or d2["t_cross"] > K.MAX_T or d2["pass_longest_gap"] > 0 or d2["pass_lost_frac"] > 0:
        return None
    if d2["pass_max_rise_r"] > K.MAX_RISE or d2["vel_r"] is None or d2["vel_r"] < K.MIN_VEL:
        return None
    if d2["linger"] is None or d2["linger"] > Q.LINGER_MAX:
        return None
    if not Q.is_real_change(ev, d2):
        return None
    return P.Placement(d2["jS"] - P.BEFORE_CROSSING, NAME, "left edge from one corner, crossing at %d" % d2["jS"])

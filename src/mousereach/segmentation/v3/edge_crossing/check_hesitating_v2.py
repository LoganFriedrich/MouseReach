"""Check 3 (second pass), the hesitating pass: as check 1 but the edge rises by more than 0.1 ruler on its way to the middle
(the tray is nudged or hesitates) before it crosses once and stays left. Placed at the crossing minus 3 frames."""
from __future__ import annotations

from . import check_clean_v2 as K
from . import pass2 as Q
from . import placement as P

NAME = "3_hesitating_pass"


def resolve(g, ev, d=None):
    d = d if d is not None else Q.describe(g, ev)
    if ev["status"] != "ok" or d["jS"] is None or d.get("pass_max_rise_r", 0) <= K.MAX_RISE or not Q.is_real_change(ev, d):
        return None
    if d["jS"] != d["j1"] or d["t_cross"] > K.MAX_T or d["pass_longest_gap"] > 0 or d["pass_lost_frac"] > 0:
        return None
    if d["vel_r"] is None or d["vel_r"] < K.MIN_VEL:
        return None
    if d["linger"] is None or d["linger"] > Q.LINGER_MAX:
        return None            # the edge lingers on the middle: the cut cannot be told within the stretch
    return P.Placement(d["jS"] - P.BEFORE_CROSSING, NAME, "hesitating pass, crossing at %d" % d["jS"])

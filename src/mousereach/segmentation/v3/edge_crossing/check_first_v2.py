"""The first cut (second pass): the first scoring area appears (all four corners confident for 20 frames after scatter) and its
left edge then passes the middle of the slit leftward and stays left: that crossing, minus 3 frames, is the cut (the same
convention as an interior cut; people's first cuts sit a median 3 frames before it). Nothing before the area is tracked is a
cut, and a recording that starts with the area already in place is not handled (one such trusted video: no rule supported)."""
from __future__ import annotations

from . import check_clean_v2 as K
from . import events as E
from . import pass2 as Q
from . import placement as P

NAME = "F1_first_area_appears"


def resolve(g):
    """-> (Placement or None, reason text, dict with appear frame or None)"""
    ap, _ = E.find_appear_leave(g)
    if not ap:
        if g.all4[:20].all():
            return None, "the recording starts with the first scoring area already in front of the slit; where the first cut is cannot be seen", None
        return None, "no scoring area ever appears in front of the slit", None
    stop = ap[1] - 1 if len(ap) > 1 else g.n - 1
    ev = dict(s=ap[0], stop=stop)
    d = Q.describe(g, ev)
    info = dict(s=ap[0], n_appear=len(ap))
    if d["jS"] is None:
        return None, "the first scoring area appears at frame %d but its left edge does not pass the slit middle and stay left" % ap[0], info
    if d["pass_longest_gap"] > 0 or d["pass_lost_frac"] > 0 or d["vel_r"] is None or d["vel_r"] < K.MIN_VEL:
        return None, "the first scoring area appears at frame %d but tracking of its left edge is lost or flickers while it passes the middle" % ap[0], info
    if d["linger"] is None or d["linger"] > Q.LINGER_MAX:
        return None, "the first scoring area appears at frame %d but its left edge lingers on the slit middle, so the cut cannot be told" % ap[0], info
    info["cross"] = d["jS"]
    return P.Placement(d["jS"] - P.BEFORE_CROSSING, NAME, "appears at %d, crosses at %d" % (ap[0], d["jS"])), "", info

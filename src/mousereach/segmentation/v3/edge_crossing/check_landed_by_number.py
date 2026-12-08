"""Check 6 (step 6), the border lands past the middle, a jump shorter than a full scoring area: candidate for a cut, to be accepted only when the
tray number shows the tray advanced (the number guard, in development\edgesteps6_run.py: n in the at-rest stretch before, n+1 in the at-rest stretch after).

The size of the tracker's jump depends on where the outgoing area was when the tracker let go, so a jump that lands with the border past the slit
middle is the next area arriving even when it is shorter than a whole area, provided it is the tray advancing and not a flicker. This module is check 5
(check_landed_nearest_middle) with ONE guard replaced: the size floor of 0.68 ruler is dropped (the jump is still 0.5 to 1.3 ruler, the chain's own
definition of a jump and of a real new area: events.JUMP_R, pass2.SIZE_LO/SIZE_HI, tested by pass2.is_real_change). Every other guard stays as it is, and
the frame is chosen as in check 5: of the frames where the one border is seen around the jump, the one nearest the middle. No new threshold.

It never places a cut by itself: driver6 lists what it returns as a CANDIDATE.
"""
from __future__ import annotations

from . import border as B
from . import pass2 as Q
from . import placement as P
from .check_landed_nearest_middle import MAX_POST

NAME = "6_landed_by_number"


def resolve(g, ev, d=None):
    d = d if d is not None else Q.describe(g, ev)
    if ev["status"] != "landed_left" or not Q.is_real_change(ev, d):
        return None
    if ev["after_r"] > 0 or ev["pass_lost_frac_wide"] > 0 or ev["post_max_r"] is None or ev["post_max_r"] > MAX_POST:
        return None
    s = ev["s"]
    lg = Q.linger(g, s + 1)
    if lg is None or lg > Q.LINGER_MAX:
        return None
    pre = B.right_before(g, s)
    post = B.left_after(g, s)
    if pre is None or post is None:
        return None
    (tp, xp), (tq, xq) = pre, post
    if not (xp > 0 and xq <= 0):                 # the border must be seen right of the middle before and at/left of it after
        return None
    frame = tp if abs(xp) < abs(xq) else tq
    return P.Placement(int(frame), NAME, "border %.1f px right of the middle at %d (before the jump), %.1f px at %d (after it): nearest at %d; jump %.2f ruler" % (xp, tp, xq, tq, frame, ev["size_r"]))

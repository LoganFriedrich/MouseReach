"""Check 5 (step 3), the border lands past the middle: the tracker's jump lands with the incoming area's left edge already at or left of the
slit middle, and the border was seen RIGHT of the middle before the jump (right corners of the outgoing area), so it crossed inside the jump
and no frame shows the crossing itself. The cut is called as close to the middle as the data allow: of the frames where this one border is
seen around the jump (the last frame before the jump at which the outgoing area's right corners are tracked, and the first frame after it at
which the incoming area's left corners are tracked) the one at which the border is nearest the middle. No +2 convention, no speed, no
spacing. The same jump-size and settling conditions as check 2 (written earlier): a real new area, jump 0.68-1.3 ruler, edge stays left,
reaches 0.2 ruler left of the middle within 40 frames, no lost frames around the jump.
Requires the right corners to be tracked before the jump (otherwise the border's earlier position is not seen and the check declines).
"""
from __future__ import annotations

from . import border as B
from . import pass2 as Q
from . import placement as P

NAME = "5_landed_nearest_middle"
SIZE_LO = 0.68
MAX_POST = 0.05


def resolve(g, ev, d=None):
    d = d if d is not None else Q.describe(g, ev)
    if ev["status"] != "landed_left" or not Q.is_real_change(ev, d) or ev["size_r"] < SIZE_LO:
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
    return P.Placement(int(frame), NAME, "border %.1f px right of the middle at %d (before the jump), %.1f px at %d (after it): nearest at %d" % (xp, tp, xq, tq, frame))

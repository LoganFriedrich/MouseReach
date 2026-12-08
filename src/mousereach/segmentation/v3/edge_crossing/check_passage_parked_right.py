"""Check 16 (step 16): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly one real tray change happened. Step 7b
refused every bracket in which the border PAUSES (15 or more observed frames inside 0.05 ruler) because a tray caught partway and freed later seemed to have more than one
candidate moment, and step 8 added the parked case but was dropped on its far-off cuts. Both pictured the cut as the tray's move. By the definition of a cut (apparatus
physics: the cut is the exact frame the border between the two scoring areas moves past the middle of the slit, not the tray's advance and not where it comes to rest) a tray
caught partway has ONE crossing: the border sits parked right of the middle for as long as the tray is caught and passes the middle once when it is freed. Where it was
parked, however long, is not a candidate moment; only the passage is.

General statement: inside a numbered bracket, a border that is parked clearly RIGHT of the middle (every frame of every parked stretch at least PARKED_MIN = 0.10 ruler right
of it) and then passes the middle ONCE, seen (the unseen gap in the passage under 20 frames, as in step 7b), and stays left of it until the n+1 stretch, crosses at the frame
it passes the middle, however long it was parked. A border that rests ON the middle (a pause within 0.10 ruler of it, or straddling a side) or crosses more than once is not
decided here (it stays with a person). A pause wholly LEFT of the middle (at least 0.10 ruler left: the tray at rest after the passage) is not part of the movement either
(as in step 8).

Everything else is step 7's (check_passage_in_bracket, imported, not edited): the border signal (corner by corner, the area counted from each corner's own jumps), the zones
of a VISIT (RIGHT = 0.12 ruler or more right of the middle, LEFT = 0.10 or more left, ON the middle between; a visit counts from 3 observed frames), the visits in order exactly
RIGHT then LEFT with at most 40 observed frames on the middle in all, the unseen gap under 20 frames, the cut at the observed frame between the last RIGHT and the first LEFT
frame nearest the middle, a pause = 15 or more observed frames inside 0.05 ruler lying at least 15 frames inside the bracket. The one new number is PARKED_MIN = 0.10, fixed
before any scoring and not tuned. (A tray parked between 0.10 and 0.12 ruler right of the middle still counts as ON the middle for the visits, so such a bracket is
declined by the 40-frame limit and goes to a person.)

Pure pose; the bracket comes from the number reader (development\\edgesteps16_run.py). No number and no person's cut is used here.
"""
from __future__ import annotations

import numpy as np

from . import check_passage_in_bracket as CP
from . import check_slide_from_parked as C8
from . import placement as P

NAME = "16_passage_after_parked_right"
PARKED_MIN = 0.10          # ruler: a parked stretch counts as parked RIGHT when every frame of it lies at least this far right of the slit middle


def parking(p):
    """p = (first, last, lowest, highest) of a pause: 'right' if every frame of it is at least PARKED_MIN right of the middle, 'left' if at least PARKED_MIN left of it,
    else 'middle' (on the middle or straddling it)"""
    if p[2] >= PARKED_MIN:
        return "right"
    if p[3] <= -PARKED_MIN:
        return "left"
    return "middle"


def resolve_bracket(g, A, B):
    """Check 16 on one bracket [A, B]. -> dict as CP.resolve_bracket (accepted, frame, kind, reason, gap, visits, ...), plus pauses (list of [first, last, lo, hi, zone]),
    parked_right (number of pauses wholly right of the middle) and slide_from (the last frame of the last parked-right pause, or None). kind 'one passage' (accepted), else
    as in step 7 ('several', 'none', 'untrackable'), 'unseen' (the passage is not seen) or 'paused' (a pause on the middle or straddling it)."""
    res = CP.resolve_bracket(g, A, B, strict=False)       # the step-7 geometry, not strict: visits exactly RIGHT then LEFT, at most 40 frames on the middle
    res.update(pauses=[], parked_right=0, slide_from=None)
    if not res["accepted"]:
        return res
    res["accepted"], res["frame"] = False, None
    if res["gap"] >= CP.MAX_UNSEEN:
        res.update(kind="unseen", reason="the passage is not seen: %d frames unseen between the last frame right of the middle and the first left of it" % res["gap"])
        return res
    tr = CP.border_track(g, A, B)
    b = tr["b"]
    ps = C8.all_pauses(b, A)
    res["pauses"] = [[p[0], p[1], round(p[2], 3), round(p[3], 3), parking(p)] for p in ps]
    bad = [p for p in ps if parking(p) == "middle"]
    if bad:
        p = bad[0]
        res.update(kind="paused", reason="the border rests on the middle or across it (frames %d-%d, %.2f to %.2f ruler): not parked clearly right of it" % (p[0], p[1], p[2], p[3]))
        return res
    right = [p for p in ps if parking(p) == "right"]
    res["parked_right"] = len(right)
    res["slide_from"] = max(p[1] for p in right) if right else None
    sides = []
    for z, a, c, n in res["visits"]:
        if z != 0 and (not sides or sides[-1][0] != z):
            sides.append([z, a, c])
        elif z != 0:
            sides[-1][2] = c
    tR, tL = sides[0][2], sides[1][1]
    w = np.arange(tR, tL + 1)
    vals = np.abs(b[w - A])
    ok = np.isfinite(vals)
    frame = int(w[int(np.nanargmin(np.where(ok, vals, np.nan)))])
    res.update(accepted=True, frame=frame, kind="one passage",
               reason="border seen right of the middle until %d (%.2f ruler) and left of it from %d (%.2f ruler)%s: crosses the middle at %d (%.2f ruler)" % (
                   tR, b[tR - A], tL, b[tL - A], (", parked right of the middle until %d" % res["slide_from"]) if right else "", frame, b[frame - A]))
    return res


def resolve(g, A, B):
    """Placement for the chain: a Placement at the passage frame, or None"""
    r = resolve_bracket(g, A, B)
    if not r["accepted"]:
        return None
    return P.Placement(int(r["frame"]), NAME, r["reason"])

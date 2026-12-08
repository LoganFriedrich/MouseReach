"""Check 8 (step 8): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly one real tray change happened, so the
tracker's "return from the neighbouring area" explanation is ruled out. Step 7b refuses a bracket in which the border PAUSES (15 or more observed frames inside
0.05 ruler) because a tray that stops partway and is freed later has more than one candidate moment. Step 8 adds one case to what step 7b accepts: the pause is
a PARKING on one side of the middle, and the movement that follows is one continuous seen slide through the middle.

General statement: when the tray number proves n in the at-rest stretch before and n+1 in the at-rest stretch after, a border that slides from right of the
middle to left of it in one continuous seen movement is the tray change, and the cut goes at the frame it crosses the middle. A pause of the border counts
against the movement only when it is ON the middle band or straddles a side (the movement stops where it is deciding); a pause wholly right of the middle (the
tray parked before the slide) or wholly left of it (the tray at rest after it) is not part of the movement.

Everything else is step 7's (check_passage_in_bracket, imported, not edited): the border signal (corner by corner, area counted from each corner's own
jumps), the zones (RIGHT = 0.12 ruler or more right of the middle, LEFT = 0.10 or more left, ON the middle between), a visit counts from 3 observed frames,
the visits in order exactly RIGHT then LEFT with at most 40 observed frames on the middle in all, the unseen gap between the last RIGHT frame and the first
LEFT frame under 20 frames, the cut at the observed frame in that span nearest the middle. A pause is the one of step 7b (PAUSE_MIN 15 frames, PAUSE_TOL 0.05
ruler, at least PAUSE_EDGE 15 frames inside the bracket). No number is new; nothing is fitted to a person's cut.

Pure pose; the bracket comes from the number reader (development\\edgesteps8_run.py).
"""
from __future__ import annotations

import numpy as np

from . import check_passage_in_bracket as CP
from . import placement as P

NAME = "8_slide_from_parked"


def all_pauses(b, A):
    """every pause of the border track b (frame A + index) in the sense of CP.longest_pause (same scan): list of (first frame, last frame, lowest value, highest value);
    a pause is PAUSE_MIN or more frames inside a range under PAUSE_TOL ruler, lying at least PAUSE_EDGE frames inside the bracket"""
    idx = [A + k for k, v in enumerate(b) if np.isfinite(v)]
    out, i = [], 0
    while i < len(idx):
        j, lo, hi = i, b[idx[i] - A], b[idx[i] - A]
        while j + 1 < len(idx):
            v = b[idx[j + 1] - A]
            if max(hi, v) - min(lo, v) >= CP.PAUSE_TOL:
                break
            lo, hi, j = min(lo, v), max(hi, v), j + 1
        if idx[i] > A + CP.PAUSE_EDGE and idx[j] < A + len(b) - 1 - CP.PAUSE_EDGE and idx[j] - idx[i] + 1 >= CP.PAUSE_MIN:
            out.append((int(idx[i]), int(idx[j]), float(lo), float(hi)))
        i += 1 if j == i else max(1, (j - i) // 2)
    return out


def parking(p):
    """'right' if the pause lies wholly in the RIGHT zone, 'left' if wholly in the LEFT zone, else 'middle' (on the middle band or straddling a zone)"""
    if p[2] >= CP.RIGHT_R:
        return "right"
    if p[3] <= CP.LEFT_R:
        return "left"
    return "middle"


def resolve_bracket(g, A, B):
    """Check 8 on one bracket [A, B]. -> dict as CP.resolve_bracket (accepted, frame, kind, reason, gap, visits, ...), plus pauses (list of [first, last, lo, hi, zone]),
    parked_right (number of pauses wholly right of the middle) and slide_from (the last frame of the last parked-right pause, or None). kind 'one passage' (accepted),
    else the reason as in step 7 ('several', 'none', 'untrackable', 'unseen') or 'paused' (a pause on the middle band or straddling a side)."""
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
    ps = all_pauses(b, A)
    res["pauses"] = [[p[0], p[1], round(p[2], 3), round(p[3], 3), parking(p)] for p in ps]
    bad = [p for p in ps if parking(p) == "middle"]
    if bad:
        p = bad[0]
        res.update(kind="paused", reason="the border stops on the middle band or across a side (frames %d-%d, %.2f to %.2f ruler) before it passes: not one continuous movement" % (p[0], p[1], p[2], p[3]))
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
               reason="border seen right of the middle until %d (%.2f ruler) and left of it from %d (%.2f ruler)%s: nearest the middle at %d (%.2f ruler)" % (
                   tR, b[tR - A], tL, b[tL - A], (", parked right of the middle until %d before the slide" % res["slide_from"]) if right else "", frame, b[frame - A]))
    return res


def resolve(g, A, B):
    """Placement for the chain: a Placement at the passage frame, or None"""
    r = resolve_bracket(g, A, B)
    if not r["accepted"]:
        return None
    return P.Placement(int(r["frame"]), NAME, r["reason"])

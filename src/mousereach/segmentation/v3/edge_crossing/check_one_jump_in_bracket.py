"""Check 10 (step 10): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly ONE tracker jump to the next scoring area
and no other movement of the tray: that jump is the tray change, and the cut goes at the frame nearest the slit middle among the frames the border is seen around
the jump (the last frame before it, the first after it), as in steps 3 and 6.

Why it can act where steps 3, 6 and 7 do not: step 3 and 6 need the border landed PAST the middle (at or left of it) after the jump; step 7 needs a passage SEEN
(a visit right of the middle, then a visit left of it). Here the jump may land on either side of the middle and no crossing needs to be seen: the number has
already proven that one tray change lies in the bracket, so a single jump and no other movement is the tray change.

What "no other movement" means (all constants fixed before anything was scored; none was fitted to a person's cut; every number but the first is an existing
constant of the chain or of step 7):
  - ONE JUMP: exactly one left-edge jump of the chain's own finder (events.find_jumps, 0.5 to 1.3 ruler, pass2.SIZE_LO / SIZE_HI) in the window (the n run, the
    bracket and the n+1 run); none of the chain's right-corner-only jumps (right_jump_unmatched) in the window; every corner that is present has exactly one tracker
    step in the window and it is +1 area (CP.corner_state; a leftward step is the tracker flipping back = a return, another rightward step = a second jump); the
    frames of the corners' seen steps lie within LEFT_NEAR (12 frames, driver3.LEFT_NEAR, the chain's own "same tray change").
  - NO PAUSE NEAR THE MIDDLE: no PAUSE_MIN (15) consecutive observed frames in which the border stays inside PAUSE_TOL (0.05 ruler, step 7's pause) with the whole
    stretch within PARK_NEAR (0.3 ruler) of the middle, anywhere in the window (the n run and the n+1 run included, not only the bracket between them: a tray caught
    and parked about 0.2 ruler right of the middle can still pass the reader's own rest test, so the parked stretch itself can be the n run). A caught tray freed
    later has more than one candidate moment (the project's open question), so the step does not act on it.
  - NO RETURN: the border's visits (CP.visits: right of the middle by 0.12 ruler or more, left by 0.10 or more, 3 observed frames) in order are RIGHT or RIGHT then
    LEFT, never a visit left first, never a visit right after a visit left.
  - SEEN: the border is seen on both sides of the jump (right corners of the outgoing area before, left corners of the incoming area after, CP.border_track's states),
    with fewer than MAX_UNSEEN (20 frames, the chain's LOST_MARK) between the last frame before and the first frame after.
The border and its states are those of step 7 (check_passage_in_bracket, imported, not edited). Pure pose; no number and no person's cut is used here (the bracket comes
from the number reader, in development\\edgesteps10_run.py).
"""
from __future__ import annotations

import warnings

import numpy as np

from . import check_passage_in_bracket as CP
from . import check_slide_from_parked as C8
from . import driver3 as D3
from . import events as E
from . import pass2 as Q
from . import placement as P

NAME = "10_one_jump_in_bracket"
PARK_NEAR = 0.3          # ruler: a pause of the border within this distance of the middle is a tray parked near the middle
MAX_UNSEEN = CP.MAX_UNSEEN
SIZE_LO, SIZE_HI = Q.SIZE_LO, Q.SIZE_HI
SPREAD = D3.LEFT_NEAR    # frames: the corners' jumps are one tracker jump when their frames lie this close


def border_parts(g, A, B):
    """CP.border_track with the two sides kept apart: -> dict(b, Lm, Rm, ok, why, corners); Rm = border from the right corners on area n (before the jump), Lm = border from the
    left corners on area n+1 (after it), b = Lm where present else Rm (as CP.border_track); corners[bp] = dict(steps, hidden, ok, why, present)"""
    cs = CP.corner_signals(g)
    est = {"L": [], "R": []}
    info = {}
    for bp, (x, edge, side) in cs.items():
        st, steps, hid, ok, why = CP.corner_state(x, A, B)
        info[bp] = dict(steps=[(int(t), int(d)) for t, d in steps], hidden=(None if hid is None else int(hid)), ok=bool(ok), why=why, present=bool(np.isfinite(x[A:B + 1]).any()))
        if not ok:
            continue
        want = 1 if side == "L" else 0
        sel = (st == want) & np.isfinite(edge[A:B + 1])
        est[side].append(np.where(sel, edge[A:B + 1], np.nan))
    out = dict(b=None, Lm=None, Rm=None, ok=False, why="", corners=info)
    if not est["L"] and not est["R"]:
        out["why"] = "no corner has an established state: " + "; ".join("%s: %s" % (k, v["why"]) for k, v in info.items() if not v["ok"])
        return out
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Lm = np.nanmean(np.vstack(est["L"]), axis=0) if est["L"] else np.full(B - A + 1, np.nan)
        Rm = np.nanmean(np.vstack(est["R"]), axis=0) if est["R"] else np.full(B - A + 1, np.nan)
    out.update(Lm=Lm, Rm=Rm, b=np.where(np.isfinite(Lm), Lm, Rm), ok=True)
    return out


def resolve_bracket(g, a0, A, B, b1, marks=None):
    """Check 10 on one bracket. a0 = first frame of the rest run reading n, A = its last frame, B = first frame of the rest run reading n+1, b1 = its last frame (the window is
    [a0, b1]). marks = the chain's marks (dict with right_jump_unmatched, ...) or None.
    -> dict(accepted, frame, kind, reason, ...) with kind: 'one jump' (accepted), 'no jump', 'several jumps', 'jump size', 'right-corner jump', 'corner flips or jumps again',
    'jumps apart', 'untrackable', 'not seen before', 'not seen after', 'unseen', 'parked', 'return'"""
    res = dict(a0=int(a0), A=int(A), B=int(B), b1=int(b1), accepted=False, frame=None, kind="", reason="", jump=None, size=None, t_pre=None, t_post=None, x_pre=None, x_post=None,
               gap=None, pauses=[], visits=[], corners={})
    R = g.ruler
    if getattr(g, "_jumps_all", None) is None:
        g._jumps_all = E.find_jumps(g)               # the chain's own left-edge jumps of the video, found once
    js = [j for j in g._jumps_all if a0 <= j["s"] <= b1]
    res["n_jumps"] = len(js)
    if len(js) != 1:
        res.update(kind="no jump" if not js else "several jumps",
                   reason="%d left-edge jumps of 0.5 ruler or more in the window (the tray's own jumps: frames %s)" % (len(js), ", ".join(str(j["s"]) for j in js[:6])))
        return res
    jp = js[0]
    res.update(jump=int(jp["s"]), size=round(float(jp["size_r"]), 3))
    if not (SIZE_LO <= jp["size_r"] <= SIZE_HI):
        res.update(kind="jump size", reason="the jump is %.2f ruler, not one scoring area (%.1f to %.1f)" % (jp["size_r"], SIZE_LO, SIZE_HI))
        return res
    rj = [f for f in ((marks or {}).get("right_jump_unmatched") or []) if a0 <= f <= b1]
    if rj:
        res.update(kind="right-corner jump", reason="the right corners jump at %s with no left-edge jump near it: a second jump" % ", ".join(str(f) for f in rj))
        return res
    tr = border_parts(g, a0, b1)
    res["corners"] = tr["corners"]
    if not tr["ok"]:
        res.update(kind="untrackable", reason="which area the tracker is on cannot be established: " + tr["why"])
        return res
    seen_frames = []
    for bp, c in tr["corners"].items():
        if not c["present"]:
            continue
        if len(c["steps"]) == 0:
            continue                              # hidden in a loss, or never moved (not used)
        if len(c["steps"]) == 1 and c["steps"][0][1] == 1 and c["ok"]:
            seen_frames.append(c["steps"][0][0])
        else:
            res.update(kind="corner flips or jumps again", reason="%s has tracker steps %s in the window (one step of +1 area is the tray change; anything else is a flip back or a second jump)" % (bp, c["steps"]))
            return res
    if not seen_frames:
        res.update(kind="no jump", reason="no corner shows its jump (every jump lies in a loss of the corner)")
        return res
    if max(seen_frames) - min(seen_frames) > SPREAD:
        res.update(kind="jumps apart", reason="the corners' jumps lie %d frames apart (frames %s), more than %d: not one tracker jump" % (max(seen_frames) - min(seen_frames), sorted(seen_frames), SPREAD))
        return res
    b, Lm, Rm = tr["b"], tr["Lm"], tr["Rm"]
    pre = np.flatnonzero(np.isfinite(Rm))
    post = np.flatnonzero(np.isfinite(Lm))
    if pre.size == 0:
        res.update(kind="not seen before", reason="the outgoing area's right corners are not seen before the jump: the border is not seen on the left of the jump")
        return res
    if post.size == 0:
        res.update(kind="not seen after", reason="the incoming area's left corners are not seen after the jump: the border is not seen on the right of the jump")
        return res
    # last frame the border is seen before the jump / first frame after it, within the bracket A..B
    jt = int(min(seen_frames))
    pre_f = [a0 + int(k) for k in pre if a0 + int(k) < jt]
    post_f = [a0 + int(k) for k in post if a0 + int(k) >= jt]
    if not pre_f:
        res.update(kind="not seen before", reason="the border is not seen before the jump at %d" % jt)
        return res
    if not post_f:
        res.update(kind="not seen after", reason="the border is not seen after the jump at %d" % jt)
        return res
    tp, tq = int(max(pre_f)), int(min(post_f))
    xp, xq = float(b[tp - a0]), float(b[tq - a0])
    res.update(t_pre=tp, t_post=tq, x_pre=round(xp, 3), x_post=round(xq, 3), gap=int(tq - tp))
    # return: the visits (zones, 3 observed frames), in order, may only be RIGHT or RIGHT then LEFT
    vs, nf = CP.visits(b, a0)
    res["visits"] = [[int(z), int(a), int(c), int(n)] for z, a, c, n in vs]
    sides = []
    for z, a, c, n in vs:
        if z != 0 and (not sides or sides[-1] != z):
            sides.append(z)
    res["sides"] = sides
    if sides not in ([1], [1, -1]):
        res.update(kind="return", reason="the border's side visits in order are %s (only right, or right then left, is one movement)" % (", ".join("right" if z > 0 else "left" for z in sides) or "none"))
        return res
    # a pause (15+ frames inside 0.05 ruler) wholly within 0.3 ruler of the middle, anywhere in the window
    ps = C8.all_pauses(b, a0)
    near = [p for p in ps if p[2] >= -PARK_NEAR and p[3] <= PARK_NEAR]
    res["pauses"] = [[p[0], p[1], round(p[2], 3), round(p[3], 3)] for p in ps]
    if near:
        p = near[0]
        res.update(kind="parked", reason="the border is parked within %.1f ruler of the middle for %d frames (frames %d-%d, %.2f to %.2f ruler): a tray caught and freed has more than one candidate moment" % (
            PARK_NEAR, p[1] - p[0] + 1, p[0], p[1], p[2], p[3]))
        return res
    if tq - tp >= MAX_UNSEEN:
        res.update(kind="unseen", reason="the border is unseen for %d frames around the jump (last seen %d, next seen %d)" % (tq - tp, tp, tq))
        return res
    frame = tp if abs(xp) < abs(xq) else tq
    res.update(accepted=True, frame=int(frame), kind="one jump",
               reason="one tracker jump at %d (%.2f ruler); border %.2f ruler at %d (last seen before it) and %.2f ruler at %d (first seen after it): nearest the middle at %d" % (
                   jt, jp["size_r"], xp, tp, xq, tq, frame))
    return res


def resolve(g, a0, A, B, b1, marks=None):
    """Placement for the chain: a Placement at the frame, or None"""
    r = resolve_bracket(g, a0, A, B, b1, marks)
    if not r["accepted"]:
        return None
    return P.Placement(int(r["frame"]), NAME, r["reason"])

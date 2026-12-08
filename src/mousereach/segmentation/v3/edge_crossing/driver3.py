"""Third version of the chain: the unit is the SEGMENT (one scoring area in front of the slit between two cuts), not the video.

Every cut the checks CAN place is kept. A stretch between two consecutive placed cuts is a SEGMENT when no tray change that the chain
saw but could not place (an 'unresolved' event) and no stretch of tracking lost while the tray moved lies inside it. The old
whole-video verdict is kept as a separate field (video_status, video_reasons: exactly the rule of driver2).

The number of a segment: counted from the start it is known only while the first cut and every cut up to it are placed with no gap
(unplaced tray change) in between; after the first gap the count is unknown. The tray number (edgesteps_numbers.py, the reader of the
tray_number_* scripts) is the step that confirms a counted number, or reports a disagreement, or - as a separate use the project has
not chosen between - names a stretch whose count is unknown. Nothing here renumbers silently.

Pure pose; no number, no person's cut is used here.
"""
from __future__ import annotations

import importlib

import numpy as np

from . import check_first_v2, check_last_v2
from . import driver2 as D2
from . import events as E
from . import pass2 as Q
from . import placement as P
from .signals import Geometry


LOST_MARK = 20            # frames: a stretch of this many frames without a left edge inside the span may hide a whole tray change
RIGHT_JUMP_R = 0.7        # ruler: the right corners of the outgoing area jump by about a scoring area at a tray change
RIGHT_CLUSTER = 15        # frames: right-corner jumps this close are one
LEFT_NEAR = 12            # frames: a left-edge jump this close to a right-corner jump is the same tray change


def lost_runs(g, lo, hi, run=LOST_MARK):
    """(a, b) of every stretch of >= `run` frames inside [lo, hi] without a left edge (whatever the edge level before and after: the tray rests at the
    same level after every tray change, so equal levels do not show that nothing happened)"""
    e = g.edge
    out = []
    t = lo
    while t < hi:
        if np.isfinite(e[t]):
            t += 1
            continue
        u = t
        while u < hi and not np.isfinite(e[u]):
            u += 1
        if u - t >= run:
            out.append((int(t), int(u - 1)))
        t = u
    return out


def right_jumps(g, lo, hi):
    """frames inside [lo, hi] at which SABR or SATR (both present around it) rise by at least RIGHT_JUMP_R ruler over 3 frames: the outgoing area's
    right corners jumping to the next area. Clustered."""
    cand = []
    for bp in ("SABR", "SATR"):
        x = g.x[bp]
        for t in range(max(3, lo), min(len(x) - 4, hi)):
            a, b = x[t - 1], x[t + 2]
            if np.isfinite(a) and np.isfinite(b) and (b - a) >= RIGHT_JUMP_R * g.ruler:
                cand.append(t)
    cand.sort()
    out = []
    for t in cand:
        if out and t - out[-1][-1] <= RIGHT_CLUSTER:
            out[-1].append(t)
        else:
            out.append([t])
    return [int(np.median(c)) for c in out]


def segment_video(p, delta=0, checks=None, extra_checks=None):
    """-> dict(video_status, video_reasons, placed, unresolved, ignored, lost_motion, span, first_reason, last_reason).
    `checks` = interior check module names (default driver2.INTERIOR_CHECKS); `extra_checks` are tried after them (step 3)."""
    P.BEFORE_CROSSING = delta
    names = list(checks or D2.INTERIOR_CHECKS) + list(extra_checks or [])
    mods = [importlib.import_module("%s.%s" % (__package__, n)) for n in names]
    g = Geometry(p)
    out = dict(video_status="person", video_reasons=[], placed=[], unresolved=[], ignored=[], lost_motion=[], n=g.n, ruler=g.ruler,
               first_reason="", last_reason="", span=None, checks=names)
    first, why_f, inf_f = check_first_v2.resolve(g)
    last, why_l, L = check_last_v2.resolve(g)
    reasons = []
    if first is None:
        reasons.append(why_f)
        out["first_reason"] = why_f
    else:
        out["placed"].append(dict(frame=first.frame, check=first.check, role="first", note=first.note))
    if last is None:
        reasons.append(why_l)
        out["last_reason"] = why_l
    else:
        out["placed"].append(dict(frame=last.frame, check=last.check, role="last", note=last.note))
    jumps = E.tray_change_events(g)
    lo = inf_f["s"] + D2.END_MARGIN if inf_f is not None else None
    hi = (L - D2.END_MARGIN) if L is not None else None
    for ev in [e for e in jumps if (lo is None or e["s"] > lo) and (hi is None or e["s"] < hi)]:
        d = Q.describe(g, ev)
        why_not = D2.ignored_kind(ev, d)
        if why_not is None and d["pre_far_r"] is not None and d["pre_far_r"] > Q.MIN_PRE_FAR:
            out["unresolved"].append(dict(frame=ev["s"], reason="the tray rests with its left edge on the slit middle before the jump at frame %d, so a pass through the middle cannot be told from a flicker" % ev["s"]))
            continue
        if why_not is not None:
            out["ignored"].append(dict(frame=ev["s"], kind=why_not))
            continue
        pl = None
        for ck in mods:
            pl = ck.resolve(g, ev, d)
            if pl is not None:
                break
        if pl is None:
            out["unresolved"].append(dict(frame=ev["s"], reason=D2.explain(ev, d)))
        else:
            out["placed"].append(dict(frame=pl.frame, check=pl.check, role="interior", note=pl.note, jump=ev["s"]))
    # tracking lost while the tray moved, over the span where the tray is in view (appear .. leave; else first .. last placed cut)
    a0 = inf_f["s"] if inf_f is not None else (min((q["frame"] for q in out["placed"]), default=None))
    b0 = L if L is not None else (max((q["frame"] for q in out["placed"]), default=None))
    if a0 is not None and b0 is not None and b0 > a0:
        out["span"] = [int(a0), int(b0)]
        out["lost_motion"] = [[int(x), int(y)] for x, y in D2.lost_motion(g, int(a0), int(b0))]
    # guards against a silent merge (a tray change the chain never saw lies inside a 'clean' stretch): long loss of the left edge, and a right-corner
    # jump with no left-edge jump near it. Both only mark stretches as holding a possible unplaced tray change.
    out["lost_runs"] = []
    out["right_jump_unmatched"] = []
    if out["span"] is not None:
        a0_, b0_ = out["span"]
        out["lost_runs"] = [list(x) for x in lost_runs(g, a0_, b0_)]
        for f in right_jumps(g, a0_ + D2.END_MARGIN, b0_ - D2.END_MARGIN):
            if not any(abs(e["s"] - f) <= LEFT_NEAR for e in jumps):
                out["right_jump_unmatched"].append(int(f))
    # the old whole-video verdict, exactly as driver2
    vr = list(reasons)
    if inf_f is not None and L is not None and out["lost_motion"]:
        vr.append("the tray moves while tracking of the left edge is lost (frames %s): a tray change there cannot be seen" %
                  ", ".join("%d-%d" % tuple(x) for x in out["lost_motion"][:3]))
    if out["unresolved"]:
        vr.append("%d tray change(s) could not be placed by any check" % len(out["unresolved"]))
    n_int = sum(1 for q in out["placed"] if q["role"] == "interior")
    if first is not None and last is not None and not out["unresolved"] and n_int != D2.N_INTERIOR:
        vr.append("%d tray changes found between the first and the last scoring area (%d needed)" % (n_int, D2.N_INTERIOR))
    if not vr:
        fr = sorted(q["frame"] for q in out["placed"])
        if len(fr) != D2.N_CUTS or any(b <= a for a, b in zip(fr, fr[1:])):
            vr.append("the placed cuts are not 21 distinct increasing frames")
        else:
            out["video_status"] = "cuts"
    out["video_reasons"] = vr
    return out


def stretches(out):
    """The chain's own view of its segments, from its placed cuts and gaps (no person, no number).
    -> list of dict(a, b, check_a, check_b, clean, count_known, k): a,b the bounding cuts; clean = no unplaced tray change and no tracking
    lost while the tray moved lies between them; k = the segment number counted from the first cut when count_known, else None.
    A stretch that is not clean is NOT a segment (it holds an unplaced tray change)."""
    cuts = sorted(out["placed"], key=lambda q: q["frame"])
    marks = ([u["frame"] for u in out["unresolved"]] + [a for a, b in out["lost_motion"]] + [a for a, b in out.get("lost_runs", [])]
             + list(out.get("right_jump_unmatched", [])))
    res = []
    known = bool(cuts) and cuts[0]["role"] == "first" and cuts[0]["check"].startswith("F1")
    k = 0
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        clean = not any(a["frame"] < m < b["frame"] for m in marks)
        if known:
            k += 1
        res.append(dict(a=a["frame"], b=b["frame"], check_a=a["check"], check_b=b["check"], clean=clean,
                        count_known=bool(known and clean), k=(k if (known and clean) else None)))
        if not clean:
            known = False
    return res

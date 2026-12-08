"""The second-pass chain. Same idea as driver.py: Step 0 finds the events, the checks resolve them in order, any tray change that
is a real new scoring area but that no check places, or a count other than 21, or tracking lost while the tray moves, sends the
WHOLE video to a person with a plain-words reason. What is physically NOT a new scoring area (the tray was parked right of the
middle before the left edge 'jumped': the tracker coming back from the neighbouring area; a jump that is not a whole area; a
left edge that never slid left before) is listed in 'ignored' with its kind and does not block the video. If an event is wrongly
ignored the count is not 21 and the video still goes to a person."""
from __future__ import annotations

import importlib

import numpy as np

from . import check_first_v2, check_last_v2
from . import events as E
from . import pass2 as Q
from . import placement as P
from .signals import Geometry

N_CUTS = 21
N_INTERIOR = 19
END_MARGIN = 30
LOST_RUN = 20            # a stretch of this many frames without a left edge, inside the recording of the 20 areas
MOVED_R = 0.15           # ruler: the left edge differs by more than this across the stretch, the tray moved unseen

# The checks the chain USES. Landed-left, stuck and several-passes are written and measured (edgeseg_run.py --checks ...) but are
# not used: in the first the edge passes the middle unseen, during the tracker's jump; in the other two the crossing cannot be
# established from the trace (stuck tray, back-and-forth), and the rule is that such a cut is neither right nor wrong and the
# video goes to a person.
INTERIOR_CHECKS = ["check_clean_v2", "check_hesitating_v2", "check_one_corner_v2"]
ALL_CHECKS = ["check_clean_v2", "check_landed_left_v2", "check_hesitating_v2", "check_one_corner_v2", "check_stuck", "check_multi_pass"]


def _load(names):
    return [importlib.import_module("%s.%s" % (__package__, n)) for n in names]


def ignored_kind(ev, d):
    """None if this jump may be a real new scoring area, else why it is not one."""
    pf = d["pre_far_r"]
    if pf is None:
        return None
    if pf > Q.PARKED_RIGHT:
        return "the tray was parked right of the middle before the jump (the tracker returning from the neighbouring area)"
    if ev["before_r"] > Q.MAX_BEFORE:
        return "the left edge had not slid left before the jump (a flip of the tracker, not an advance of the tray)"
    if not (Q.SIZE_LO <= ev["size_r"] <= Q.SIZE_HI):
        return "the jump is not about one scoring area wide"
    return None


def lost_motion(g, lo, hi):
    """Stretches of >= LOST_RUN frames inside [lo, hi] without a left edge across which the left edge differs by more than
    MOVED_R ruler (or cannot be compared): the tray may have moved while tracking was lost."""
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
        if u - t >= LOST_RUN:
            a = e[max(0, t - 15):t]
            b = e[u:min(g.n, u + 15)]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if a.size < 3 or b.size < 3 or abs(float(np.median(b)) - float(np.median(a))) > MOVED_R * g.ruler:
                out.append((t, u - 1))
        t = u
    return out


def segment_video(p, delta=None, checks=None):
    if delta is not None:
        P.BEFORE_CROSSING = delta
    checks = _load(checks or INTERIOR_CHECKS)
    g = Geometry(p)
    out = dict(status="person", cuts=None, reasons=[], placed=[], unresolved=[], ignored=[], n=g.n, ruler=g.ruler)
    first, why_f, inf_f = check_first_v2.resolve(g)
    last, why_l, L = check_last_v2.resolve(g)
    if first is None:
        out["reasons"].append(why_f)
    else:
        out["placed"].append(dict(frame=first.frame, check=first.check, role="first", note=first.note))
    if last is None:
        out["reasons"].append(why_l)
    else:
        out["placed"].append(dict(frame=last.frame, check=last.check, role="last", note=last.note))
    jumps = E.tray_change_events(g)
    lo = inf_f["s"] + END_MARGIN if inf_f is not None else None
    hi = (L - END_MARGIN) if L is not None else None
    interior = [e for e in jumps if (lo is None or e["s"] > lo) and (hi is None or e["s"] < hi)]
    out["n_jumps_all"] = len(jumps)
    out["n_interior_events"] = len(interior)
    for ev in interior:
        d = Q.describe(g, ev)
        why_not = ignored_kind(ev, d)
        if why_not is None and d["pre_far_r"] is not None and d["pre_far_r"] > Q.MIN_PRE_FAR:
            out["unresolved"].append(dict(frame=ev["s"], reason="the tray rests with its left edge on the slit middle (within %.2f ruler) before the jump at frame %d, so a pass through the middle cannot be told from a flicker" % (Q.PARKED_RIGHT, ev["s"])))
            continue
        if why_not is not None:
            out["ignored"].append(dict(frame=ev["s"], kind=why_not))
            continue
        pl = None
        for ck in checks:
            pl = ck.resolve(g, ev, d)
            if pl is not None:
                break
        if pl is None:
            out["unresolved"].append(dict(frame=ev["s"], reason=explain(ev, d)))
        else:
            out["placed"].append(dict(frame=pl.frame, check=pl.check, role="interior", note=pl.note, jump=ev["s"]))
    if inf_f is not None and L is not None:
        lm = lost_motion(g, inf_f["s"], L)
        if lm:
            out["reasons"].append("the tray moves while tracking of the left edge is lost (frames %s): a tray change there cannot be seen" % ", ".join("%d-%d" % x for x in lm[:3]))
            out["lost_motion"] = lm
    if out["unresolved"]:
        out["reasons"].append("%d tray change(s) could not be placed by any check: %s" % (
            len(out["unresolved"]), "; ".join(u["reason"] for u in out["unresolved"][:4]) + (" ..." if len(out["unresolved"]) > 4 else "")))
    n_int = sum(1 for q in out["placed"] if q["role"] == "interior")
    if first is not None and last is not None and not out["unresolved"] and n_int != N_INTERIOR:
        out["reasons"].append("%s tray changes found between the first and the last scoring area (%d needed)" % (
            ("only %d" % n_int) if n_int < N_INTERIOR else str(n_int), N_INTERIOR))
    if not out["reasons"]:
        cuts = sorted(out["placed"], key=lambda q: q["frame"])
        fr = [q["frame"] for q in cuts]
        if len(cuts) != N_CUTS or any(b <= a for a, b in zip(fr, fr[1:])):
            out["reasons"].append("the placed cuts are not 21 distinct increasing frames")
        else:
            out["status"] = "cuts"
            out["cuts"] = cuts
    return out


def explain(ev, d):
    s = ev["s"]
    if ev["status"] == "landed_left":
        return "the tray jumps at frame %d and lands left of the middle: the edge passes the middle unseen, during the tracker's jump" % s
    if d["jS"] is None:
        if d["n_cross"] == 0:
            return "the tray jumps at frame %d and never passes the middle within %d frames" % (s, E.HORIZON)
        return "the tray jumps at frame %d and passes the middle but comes back and never stays left" % s
    if d["pass_longest_gap"] > 0 or d["pass_lost_frac"] > 0:
        return "tracking of the left edge is lost while the tray passes the middle after the jump at frame %d" % s
    if d["t_cross"] > 25:
        return "the tray jumps at frame %d and passes the middle %d frames later (stuck tray): the crossing cannot be established" % (s, d["t_cross"])
    if d["jS"] != d["j1"]:
        return "the tray passes the middle more than once after the jump at frame %d (back and forth): the crossing cannot be established" % s
    return "the pass after the jump at frame %d is too fast, rises on the way or flickers, so it is not clearly one edge passing" % s

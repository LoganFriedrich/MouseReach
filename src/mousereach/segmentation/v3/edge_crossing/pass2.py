"""Second-pass description of a tray change: the cut is the moment the edge between two scoring areas is at the middle of the
slit, however long after the jump and whatever happened before it. Nothing else defines it.

Only two kinds of condition remain, each because it tells a real tray change from something that is not one:
  - the tray was LEFT of the middle for a long time before the jump (pre_far): a left edge that jumps right from a tray that was
    parked right of the middle is the tracker coming back from a brief flip onto the neighbouring area, not a new area;
  - the crossing is SUSTAINED: after it the edge stays left of the middle (a few frames of flicker below the middle that
    return to the right are not the edge passing; the edge finally passes the middle).
Nothing about where the tray comes to rest is required.
"""
from __future__ import annotations

import numpy as np

from . import events as E

SUSTAIN_FRAMES = 60       # frames after a crossing in which the edge must stay left (<= SUSTAIN_TOL ruler)
SUSTAIN_MIN_PRESENT = 30  # ... and at least this many of them must be present (lost frames are not evidence)
SUSTAIN_TOL = 0.05
PRE_LO, PRE_HI = 25, 120  # the tray's side of the middle is read from frames s-120 .. s-25
MIN_PRE_FAR = -0.10       # ruler: the tray must have been at least this far left of the middle before the jump
PARKED_RIGHT = 0.12       # ruler: parked clearly right of the middle before the jump = not a new area; between -0.10 and this = on the middle, cannot be told
MAX_BEFORE = -0.40        # ruler: level just before the jump (a tray advancing to the next area has slid left)
SIZE_LO, SIZE_HI = 0.5, 1.3
LINGER_LEFT = -0.20       # ruler: after the crossing the edge must get this far left of the middle ...
LINGER_MAX = 40           # ... within this many frames; a tray that lingers on the middle for longer has its edge at the middle
                          # for the whole stretch, so where the cut is cannot be told


def _crossings(e, s, end):
    out = []
    for t in range(s + 1, end + 1):
        if np.isfinite(e[t]) and np.isfinite(e[t - 1]) and e[t - 1] > 0 >= e[t]:
            out.append(t)
    return out


def _sustained(e, j, R, stop, e_cons=None):
    """After j the edge stays left; judged on the conservative edge (right-most left corner) when given."""
    e = e if e_cons is None else e_cons
    hi = min(len(e), j + 1 + SUSTAIN_FRAMES, stop + 1 if stop > j else len(e))
    w = e[j + 1:hi]
    w = w[np.isfinite(w)]
    return w.size >= SUSTAIN_MIN_PRESENT and bool(np.all(w <= SUSTAIN_TOL * R))


def linger(g, j, e=None):
    """frames from j until BOTH left corners are at most LINGER_LEFT ruler left of the middle (None: not within 3 x LINGER_MAX)"""
    w = g.edge_max[j:j + 3 * LINGER_MAX]
    idx = np.flatnonzero(np.isfinite(w) & (w <= LINGER_LEFT * g.ruler))
    return int(idx[0]) if idx.size else None


def pre_far(g, s, e=None):
    e = g.edge if e is None else e
    w = e[max(0, s - PRE_HI):max(0, s - PRE_LO)]
    w = w[np.isfinite(w)]
    return float(np.median(w) / g.ruler) if w.size >= 10 else None


def describe(g, ev, e=None):
    """v2 description of one jump event ev (from events.tray_change_events) on the left-edge signal e."""
    e = g.edge if e is None else e
    R = g.ruler
    s, stop = ev["s"], ev["stop"]
    end = int(min(g.n - 1, stop, s + E.HORIZON))
    cr = _crossings(e, s, end)
    sus = [j for j in cr if _sustained(e, j, R, stop, g.edge_max)]
    d = dict(n_cross=len(cr), j1=cr[0] if cr else None, jS=sus[0] if sus else None)
    d["pre_far_r"] = pre_far(g, s, e)
    if d["jS"] is not None:
        jS = d["jS"]
        d["t_cross"] = jS - s
        d["linger"] = linger(g, jS, e)
        pas = e[s + 1:jS + 1]
        d["pass_lost_frac"] = float(np.mean(~np.isfinite(pas)))
        d["pass_longest_gap"] = E._longest_nan_run(pas)
        a0 = s + 3
        if jS - a0 >= 2:
            seg = e[a0:jS + 1]
            runmin = np.fmin.accumulate(np.where(np.isfinite(seg), seg, np.inf))
            d["pass_max_rise_r"] = float(np.max(np.where(np.isfinite(seg), seg - runmin, 0.0)) / R)
        else:
            d["pass_max_rise_r"] = 0.0
        lo, hi = max(0, jS - 3), min(g.n - 1, jS + 2)
        d["vel_r"] = float((e[hi] - e[lo]) / max(1, hi - lo) / R) if np.isfinite(e[lo]) and np.isfinite(e[hi]) else None
    return d


def is_real_change(ev, d):
    """What tells a new scoring area coming in front of the slit from the tracker flipping or a nudge."""
    pf = d["pre_far_r"]
    return (pf is not None and pf <= MIN_PRE_FAR and SIZE_LO <= ev["size_r"] <= SIZE_HI and ev["before_r"] <= MAX_BEFORE)

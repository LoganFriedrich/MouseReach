"""Step 0: every tray-change event of one video, from the pose file alone.

A tray change shows in the left edge of the scoring area in front of the slit (SABL and SATL, their mean x) as a
right JUMP of about one ruler, followed by a slow LEFTWARD pass through the slit middle (the crossing). This module
finds every jump and, for each, describes what the left edge does afterwards. It decides nothing: the checks decide.

No spacing and no expected count is used to find or place anything. Lost frames stay lost: a crossing is only
declared between two frames that are both present, and every feature that reads a stretch also reports how much of
that stretch was lost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

JUMP_R = 0.5        # a jump is a rise of the left edge of at least this many rulers (a real one is about 1 ruler)
HORIZON = 600       # frames after a jump searched for the crossing


def _roll_med(e, w, minp):
    return pd.Series(e).rolling(w, min_periods=minp).median().to_numpy()


def find_jumps(g, min_r=JUMP_R):
    """Every right jump of the left edge: dicts with frame s (the frame of the largest one-frame step), the level
    before (median of 7 present-or-missing frames ending 3 before) and after (7 frames starting 3 after), in ruler units."""
    e = g.edge
    n = g.n
    R = g.ruler
    if not np.isfinite(R) or R <= 0:
        return []
    med7 = _roll_med(e, 7, 4)                      # value at t = median e[t-6..t]
    before = np.full(n, np.nan)
    after = np.full(n, np.nan)
    before[3:] = med7[:n - 3]                      # at s: median e[s-9..s-3]
    after[:n - 9] = med7[9:]                       # at s: median e[s+3..s+9]
    D = (after - before) / R
    big = np.where(np.isfinite(D) & (D >= min_r))[0]
    out = []
    if big.size == 0:
        return out
    runs = np.split(big, np.where(np.diff(big) > 1)[0] + 1)
    for r in runs:
        pk = int(r[np.argmax(D[r])])
        lo, hi = max(1, pk - 5), min(n - 2, pk + 5)
        step = np.full(hi - lo + 1, np.nan)
        for k, t in enumerate(range(lo, hi + 1)):
            if np.isfinite(e[t]) and np.isfinite(e[t - 1]):
                step[k] = e[t] - e[t - 1]
        s = lo + int(np.nanargmax(step)) if np.isfinite(step).any() else pk
        out.append(dict(s=s, before_r=float(before[pk] / R), after_r=float(after[pk] / R), size_r=float(D[pk])))
    # a second peak inside the same disturbance (within 10 frames) is the same jump
    keep = []
    for ev in out:
        if keep and ev["s"] - keep[-1]["s"] <= 10:
            if ev["size_r"] > keep[-1]["size_r"]:
                keep[-1] = ev
            continue
        keep.append(ev)
    return keep


def _longest_nan_run(a):
    m = ~np.isfinite(a)
    if not m.any():
        return 0
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return best


def describe_pass(g, s, stop, e=None):
    """What the left edge does after a jump at frame s, looking no further than frame `stop` (the next jump).
    All lengths in ruler units; frames are frame counts."""
    e = g.edge if e is None else e
    n = g.n
    R = g.ruler
    f = {}
    end = int(min(n - 1, stop, s + HORIZON))
    # crossing: the first leftward step through zero between two PRESENT frames
    j = None
    for t in range(s + 1, end + 1):
        if np.isfinite(e[t]) and np.isfinite(e[t - 1]) and e[t - 1] > 0 >= e[t]:
            j = t
            break
    f["cross"] = j
    if j is None:
        seg = e[s + 1:min(n, s + 12)]
        seg = seg[np.isfinite(seg)]
        f["status"] = "landed_left" if seg.size and np.median(seg) <= 0 else "no_cross"
        f["t_cross"] = None
        # what the edge does after such a jump (no crossing exists): rises, losses and where it settles
        post = e[s + 1:min(n, s + 61, stop if stop > s else n)]
        f["post_max_r"] = float(np.nanmax(post) / R) if np.isfinite(post).any() else None
        f["pass_lost_frac_wide"] = float(np.mean(~np.isfinite(e[max(0, s - 5):min(n, s + 61)])))
        rest = e[s + 40:min(n, s + 91, stop if stop > s + 40 else n)]
        rest = rest[np.isfinite(rest)]
        f["rest_n"] = int(rest.size)
        f["rest_r"] = float(np.median(rest) / R) if rest.size >= 15 else None
        f["rest_spread_r"] = float((np.percentile(rest, 90) - np.percentile(rest, 10)) / R) if rest.size >= 15 else None
        return f
    f["status"] = "ok"
    f["t_cross"] = j - s
    f["cross_frac"] = float((j - 1) + e[j - 1] / (e[j - 1] - e[j]))
    # the stretch from the jump to the crossing
    pas = e[s + 1:j + 1]
    f["pass_lost_frac"] = float(np.mean(~np.isfinite(pas)))
    f["pass_longest_gap"] = _longest_nan_run(pas)
    f["pass_lost_frac_wide"] = float(np.mean(~np.isfinite(e[max(0, s - 5):min(n, j + 31)])))
    # rises during the pass (a leftward pass has none): largest rise above the running minimum, after 3 landing frames
    a0 = s + 3
    if j - a0 >= 2:
        seg = e[a0:j + 1]
        runmin = np.fmin.accumulate(np.where(np.isfinite(seg), seg, np.inf))
        rise = np.where(np.isfinite(seg), seg - runmin, 0.0)
        f["pass_max_rise_r"] = float(np.max(rise) / R)
    else:
        f["pass_max_rise_r"] = 0.0
    # landing level just after the jump
    lv = e[s + 1:s + 5]
    lv = lv[np.isfinite(lv)]
    f["land_r"] = float(np.median(lv) / R) if lv.size else None
    # after the crossing: does it stay left (no second crossing) and where does it settle
    post = e[j + 1:min(n, j + 61, stop if stop > j else n)]
    f["post_max_r"] = float(np.nanmax(post) / R) if np.isfinite(post).any() else None
    f["post_lost_frac"] = float(np.mean(~np.isfinite(post))) if post.size else None
    rest = e[j + 40:min(n, j + 91, stop if stop > j + 40 else n)]
    rest = rest[np.isfinite(rest)]
    f["rest_n"] = int(rest.size)
    f["rest_r"] = float(np.median(rest) / R) if rest.size >= 15 else None
    f["rest_spread_r"] = float((np.percentile(rest, 90) - np.percentile(rest, 10)) / R) if rest.size >= 15 else None
    # velocity at the crossing (ruler units per frame, over 5 present frames around it)
    lo, hi = max(0, j - 3), min(n - 1, j + 2)
    if np.isfinite(e[lo]) and np.isfinite(e[hi]):
        f["vel_r"] = float((e[hi] - e[lo]) / max(1, hi - lo) / R)
    else:
        f["vel_r"] = None
    # number of sign changes of the edge between the jump and 60 frames after the crossing (present frames only)
    sg = np.sign(e[s + 1:min(n, j + 61)])
    sg = sg[np.isfinite(sg)]
    sg = sg[sg != 0]
    f["sign_changes"] = int(np.sum(sg[1:] != sg[:-1])) if sg.size > 1 else 0
    return f


def tray_change_events(g):
    """Step 0: all jumps, each with the description of the pass after it. Time order."""
    jumps = find_jumps(g)
    ev = []
    for i, jp in enumerate(jumps):
        stop = jumps[i + 1]["s"] - 1 if i + 1 < len(jumps) else g.n - 1
        d = describe_pass(g, jp["s"], stop)
        d.update(jp)
        d["stop"] = stop
        ev.append(d)
    return ev


# ---------------------------------------------------------------------------------------------------------------
# the two end cases: a scoring area appearing (first cut) and leaving (last cut)
# ---------------------------------------------------------------------------------------------------------------
RUN = 20            # frames all four corners must stay confident for an appearance (or have been, for a leaving)


def _clusters(frames, pick, gap=40):
    out, cur = [], []
    for t in frames:
        if cur and t - cur[-1] > gap:
            out.append(pick(cur))
            cur = []
        cur.append(int(t))
    if cur:
        out.append(pick(cur))
    return out


def find_appear_leave(g, run=RUN, mask=None):
    """Appear: first frame of a stretch where all four corners are confident for `run` frames after a stretch that
    was mostly not (at most half the previous `run` frames). Leave: the last frame of the mirror stretch."""
    n = g.n
    ps = pd.Series((g.all4 if mask is None else mask).astype(float))
    fwd = ps[::-1].rolling(run, min_periods=1).mean()[::-1].to_numpy()
    back = ps.rolling(run, min_periods=1).mean().to_numpy()
    ar = np.arange(n)
    sust_fwd = (fwd >= 0.999) & (ar <= n - run)
    sust_back = (back >= 0.999) & (ar >= run - 1)
    before = np.r_[back[0], back[:-1]]
    after = np.r_[fwd[1:], fwd[-1]]
    ap = np.flatnonzero(sust_fwd & (before <= 0.5))
    lv = np.flatnonzero(sust_back & (after <= 0.5))
    return _clusters(ap, min), _clusters(lv, max)

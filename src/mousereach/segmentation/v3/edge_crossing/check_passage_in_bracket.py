"""Check 7 (step 7): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly one real tray change happened. If the
BORDER between the two scoring areas passes the slit middle exactly once, that passage is the tray change, however fast or poorly tracked, and the cut goes at
the frame of the passage nearest the middle. If the border passes, rests on or returns across the middle more than once, the check does not act.

The border (the edge shared by area n and area n+1) is seen through the corners of whichever area the tracker is on:
  - tracker on area n (before its jump): the RIGHT corners (SABR, SATR) of the outgoing area;
  - tracker on area n+1 (after its jump): the LEFT corners (SABL, SATL) of the incoming area.
Which area each CORNER is on is counted from the corner's own jumps inside the bracket (the corners of a pair do not always jump on the same frame, and one of them
may flicker): a rightward step of 0.5 ruler or more between two consecutive observed frames of the corner (the chain's own definition of a tracker jump,
events.JUMP_R) moves it on by one area, a leftward one within 3 frames is the tracker flipping back. Every corner starts on area n at the end of the n stretch and
ends on area n+1 at the start of the n+1 stretch; a jump that falls inside a loss of the corner (equal levels before and after the loss, because the tray rests at
the same level after every tray change) is counted at the longest loss; a corner whose count does not end on n+1 is not used. At each frame the border is the mean of
what the left corners on area n+1 give, else of what the right corners on area n give; no frame is read from a corner on any other area (not seen).

Plain pose-geometry thresholds, in ruler units, all taken from the chain's own earlier definitions and fixed before any scoring (nothing fitted to a person's cut):
  RIGHT of the middle = border at or beyond +PARKED_RIGHT (0.12 ruler, pass2.PARKED_RIGHT, "parked clearly right of the middle");
  LEFT of the middle  = border at or beyond -MIN_PRE_FAR (0.10 ruler, pass2.MIN_PRE_FAR, "on the middle" is anything between);
  ON the middle       = between those two;
  a VISIT to a side counts when it lasts MIN_VISIT observed frames in a row (3, the reader's minimum number of frames); a shorter one is a flicker, not a visit;
  RESTS on the middle = more than LINGER_MAX observed frames (40, pass2.LINGER_MAX) on the middle in the bracket;
  PASSES = a visit RIGHT followed by a visit LEFT; RETURNS = a visit RIGHT after a visit LEFT.
Acts only when the visits, in order, are exactly RIGHT then LEFT (visits to the middle may lie between and around them, at most LINGER_MAX frames in all). The cut is the
observed frame, from the last frame of the RIGHT visit to the first frame of the LEFT visit, at which the border is nearest the middle.

VERSION 7b (strict=True, replaces v7a's step 7): the same, with two more conditions. General statement: a tray that stops partway (caught) and is freed later has more than
one candidate moment (which of them is the cut is the project's open question), so it stays with a person; a passage the tracker did not see is not placed.
  ONE CONTINUOUS EPISODE: no PAUSE of the border, i.e. no PAUSE_MIN (15) consecutive observed frames in which it stays inside a range of PAUSE_TOL (0.05 ruler), lying at least PAUSE_EDGE (15) frames
  inside the bracket; the border is at rest there before it passes the middle (a tray parked partway) - kind "paused";
  SEEN: the unseen gap between the last RIGHT frame and the first LEFT frame is shorter than MAX_UNSEEN (20 frames, the chain's LOST_MARK) - kind "unseen".
The two numbers were proposed after the gate of v7a failed on nine cuts and are not adjusted further.

Pure pose; no number and no person's cut is used here (the bracket comes from the number reader, in development\\edgesteps7_run.py).
"""
from __future__ import annotations

import warnings

import numpy as np

from . import events as E
from . import pass2 as Q
from . import placement as P

NAME = "7_passage_in_bracket"
NAME_B = "7b_passage_in_bracket"
# version 7b (strict): the passage must be ONE continuous episode and SEEN. Two numbers, both existing constants of the chain / reader, not fitted to any person's cut:
PAUSE_TOL = 0.05        # ruler: the border is at rest while it stays inside this range ...
PAUSE_MIN = 15          # ... for this many consecutive observed frames (the reader's smallest rest run, tray_number MIN_RUN); a pause counts when it lies at least
PAUSE_EDGE = 15         # this many frames inside the bracket (the tray starts and stops slowly at the ends of the bracket)
MAX_UNSEEN = 20         # frames: an unseen gap in the passage (last RIGHT frame to first LEFT frame) must be shorter than this (the chain's own LOST_MARK)
JUMP_R = E.JUMP_R
FLIP_GAP = 3
RIGHT_R = Q.PARKED_RIGHT
LEFT_R = -Q.MIN_PRE_FAR
MIN_VISIT = 3
REST_MAX = Q.LINGER_MAX


def corner_signals(g):
    """per corner, x in ruler units relative to the slit middle (5-frame median smoothed, NaN where lost), and the border each corner gives when it is on the
    border's own side: a LEFT corner of the incoming area gives the left edge = the corner plus (or minus) half the usual offset of the top corner from the bottom
    one; a RIGHT corner of the outgoing area gives the right edge the same way. The offsets are per-video medians."""
    R = g.ruler
    xs = {bp: g.xs[bp] / R for bp in ("SABL", "SATL", "SABR", "SATR")}
    out = {}
    for side, (bot, top) in (("L", ("SABL", "SATL")), ("R", ("SABR", "SATR"))):
        both = np.isfinite(xs[bot]) & np.isfinite(xs[top])
        off = float(np.median((xs[top] - xs[bot])[both])) if both.sum() >= 50 else 0.0
        out[bot] = (xs[bot], xs[bot] + off / 2, side)
        out[top] = (xs[top], xs[top] - off / 2, side)
    return out


def corner_state(x, A, B):
    """Per frame A..B the area index one corner is on, relative to area n (0 = n, 1 = n+1), where the corner is present (NaN elsewhere). A tracker jump of the
    corner is a rightward step of JUMP_R ruler or more between two consecutive observed frames (as many areas as it measures); a leftward one within FLIP_GAP
    frames is the tracker flipping back. The corner starts on area n at A and ends on n+1 at B: a jump that fell inside a loss is counted at the longest loss
    (the tray rests at the same level after every tray change, so equal levels before and after a loss do not show that nothing happened).
    Returns (state array, steps [(frame, +/-areas)], hidden frame or None, ok, why)."""
    idx = [t for t in range(A, B + 1) if np.isfinite(x[t])]
    st = np.full(B - A + 1, np.nan)
    if not idx:
        return st, [], None, False, "the corner is never present in the bracket"
    steps, gaps = [], []
    for t1, t2 in zip(idx[:-1], idx[1:]):
        d = float(x[t2] - x[t1])
        if t2 - t1 > FLIP_GAP:
            gaps.append((t2 - t1, t1, t2))
        if d >= JUMP_R:
            steps.append((t2, max(1, int(round(d)))))
        elif d <= -JUMP_R and t2 - t1 <= FLIP_GAP:
            steps.append((t2, -1))
    j, k = 0, 0
    for t in idx:
        while k < len(steps) and steps[k][0] <= t:
            j += steps[k][1]
            k += 1
        st[t - A] = j
    hidden = None
    if j == 0:
        if not gaps:
            return st, steps, None, False, "no tracker jump seen and no loss that could hide one"
        hidden = max(gaps)[2]
        st = np.where(np.arange(A, B + 1) >= hidden, st + 1, st)
    elif j != 1:
        return st, steps, None, False, "the corner ends on area %+d from n, not n+1" % j
    return st, steps, hidden, True, ""


def border_track(g, A, B):
    """-> dict(b, ok, why, corners); b = border position per frame A..B in ruler units (NaN = not seen). At each frame the border is the mean of what the LEFT corners
    that are on area n+1 give, else the mean of what the RIGHT corners that are on area n give; a corner whose state cannot be established is not used."""
    cs = corner_signals(g)
    est = {"L": [], "R": []}
    info = {}
    for bp, (x, edge, side) in cs.items():
        st, steps, hid, ok, why = corner_state(x, A, B)
        info[bp] = dict(steps=[(int(t), int(d)) for t, d in steps], hidden=(None if hid is None else int(hid)), ok=bool(ok), why=why)
        if not ok:
            continue
        want = 1 if side == "L" else 0
        sel = (st == want) & np.isfinite(edge[A:B + 1])
        v = np.where(sel, edge[A:B + 1], np.nan)
        est[side].append(v)
    out = dict(b=None, ok=False, why="", corners=info)
    if not est["L"] and not est["R"]:
        out["why"] = "no corner has an established state: " + "; ".join("%s: %s" % (k, v["why"]) for k, v in info.items() if not v["ok"])
        return out
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Lm = np.nanmean(np.vstack(est["L"]), axis=0) if est["L"] else np.full(B - A + 1, np.nan)
        Rm = np.nanmean(np.vstack(est["R"]), axis=0) if est["R"] else np.full(B - A + 1, np.nan)
    out["b"] = np.where(np.isfinite(Lm), Lm, Rm)
    out["ok"] = True
    return out


def visits(b, A):
    """list of [zone, first frame, last frame, observed frames] of the border's visits: zone +1 right, -1 left, 0 on the middle; observed frames only, runs of one
    zone merged; a side visit shorter than MIN_VISIT observed frames is dropped (a flicker) and its neighbours merged again"""
    obs = [(A + k, 1 if v >= RIGHT_R else (-1 if v <= -LEFT_R else 0)) for k, v in enumerate(b) if np.isfinite(v)]

    def compress(seq):
        out = []
        for t, z in seq:
            if out and out[-1][0] == z:
                out[-1][2] = t
                out[-1][3] += 1
            else:
                out.append([z, t, t, 1])
        return out
    runs = compress(obs)
    flick = [(a, c) for z, a, c, n in runs if z != 0 and n < MIN_VISIT]
    seq = [(t, zz) for (t, zz) in obs if not any(a <= t <= c for a, c in flick)]
    return compress(seq), len(flick)


def longest_pause(b, A):
    """longest run of consecutive observed frames of the border track b (frame A + index) whose range stays under PAUSE_TOL ruler, lying at least PAUSE_EDGE frames inside
    the bracket; 0 if none"""
    idx = [A + k for k, v in enumerate(b) if np.isfinite(v)]
    best, i = 0, 0
    while i < len(idx):
        j, lo, hi = i, b[idx[i] - A], b[idx[i] - A]
        while j + 1 < len(idx):
            v = b[idx[j + 1] - A]
            if max(hi, v) - min(lo, v) >= PAUSE_TOL:
                break
            lo, hi, j = min(lo, v), max(hi, v), j + 1
        if idx[i] > A + PAUSE_EDGE and idx[j] < A + len(b) - 1 - PAUSE_EDGE:
            best = max(best, idx[j] - idx[i] + 1)
        i += 1 if j == i else max(1, (j - i) // 2)
    return best


def resolve_bracket(g, A, B, strict=False):
    """Check 7 on one bracket [A, B] (A = last frame of the stretch reading n, B = first frame of the stretch reading n+1).
    -> dict(accepted, frame, kind, reason, ...). kind: 'one passage' (accepted), 'several' (returns or rests), 'none' (no passage seen), with strict=True also 'paused' and 'unseen' (version 7b), 'untrackable' (state of the
    tracker not established)"""
    res = dict(A=int(A), B=int(B), accepted=False, frame=None, kind="", reason="", gap=None, m_frames=None, flickers=0, visits=[])
    tr = border_track(g, A, B)
    res["corners"] = tr["corners"]
    if not tr["ok"]:
        res.update(kind="untrackable", reason="which area the tracker is on cannot be established: " + tr["why"])
        return res
    b = tr["b"]
    if not np.isfinite(b).any():
        res.update(kind="none", reason="the border is never seen in the bracket")
        return res
    vs, nf = visits(b, A)
    res["flickers"] = nf
    res["visits"] = [[int(z), int(a), int(c), int(n)] for z, a, c, n in vs]
    m_frames = sum(n for z, a, c, n in vs if z == 0)
    res["m_frames"] = int(m_frames)
    sides = []
    for z, a, c, n in vs:
        if z != 0 and (not sides or sides[-1][0] != z):
            sides.append([z, a, c])
        elif z != 0:
            sides[-1][2] = c
    pat = [s[0] for s in sides]
    if pat == [1, -1]:
        if m_frames > REST_MAX:
            res.update(kind="several", reason="the border rests on the middle (%d observed frames within the middle band, more than %d)" % (m_frames, REST_MAX))
            return res
        tR = sides[0][2]                                  # last frame of the right visit
        tL = sides[1][1]                                  # first frame of the left visit
        w = np.arange(tR, tL + 1)
        vals = np.abs(b[w - A])
        ok = np.isfinite(vals)
        k = int(np.nanargmin(np.where(ok, vals, np.nan)))
        frame = int(w[k])
        res["gap"] = int(tL - tR)
        res["pause"] = int(longest_pause(b, A))
        if strict:
            if res["pause"] >= PAUSE_MIN:
                res.update(kind="paused", reason="the border stops partway (a pause of %d observed frames, range under %.2f ruler, inside the bracket) before it passes the middle: more than one candidate moment" % (res["pause"], PAUSE_TOL))
                return res
            if res["gap"] >= MAX_UNSEEN:
                res.update(kind="unseen", reason="the passage is not seen: %d frames unseen between the last frame right of the middle (%d) and the first left of it (%d)" % (res["gap"], tR, tL))
                return res
        res.update(accepted=True, frame=frame, kind="one passage",
                   reason="border seen right of the middle until %d (%.2f ruler) and left of it from %d (%.2f ruler): nearest the middle at %d (%.2f ruler)" % (
                       tR, b[tR - A], tL, b[tL - A], frame, b[frame - A]))
        return res
    if len(pat) == 0:
        res.update(kind="none", reason="the border is never clearly right or left of the middle for %d observed frames in a row" % MIN_VISIT)
    elif pat == [1]:
        res.update(kind="none", reason="the border is seen right of the middle but never left of it")
    elif pat == [-1]:
        res.update(kind="none", reason="the border is seen left of the middle only (never right of it before)")
    elif pat[0] == -1:
        res.update(kind="none", reason="the border starts left of the middle, not right of it")
    else:
        res.update(kind="several", reason="the border passes or returns across the middle more than once (sides in order: %s)" % ", ".join("right" if z > 0 else "left" for z in pat))
    return res


def resolve(g, A, B, strict=False):
    """Placement for the chain: a Placement at the passage frame, or None"""
    r = resolve_bracket(g, A, B, strict)
    if not r["accepted"]:
        return None
    return P.Placement(int(r["frame"]), NAME_B if strict else NAME, r["reason"])

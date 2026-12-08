"""The border shared by two scoring areas, seen through the two pairs of corners (step 3 helpers).

Before the tracker's jump the border to the next area is the RIGHT edge of the outgoing area (SABR, SATR); after it the border is the LEFT
edge of the incoming area (SABL, SATL). The corners do not jump on the same frame (the right corners usually first), so each pair has its own
jump frame; between the two jump frames neither pair shows the border. All positions are relative to the slit middle (g.x), raw, at
likelihood >= 0.9 only; nothing is interpolated.
"""
from __future__ import annotations

import numpy as np


def jump_frame(g, bp, s, half=10):
    """frame of the corner's own right jump (largest one-frame rise over a 3-frame window of at least 0.4 ruler) within s +- half, or None"""
    x = g.x[bp]
    best, bt = 0.0, None
    for t in range(max(3, s - half), min(len(x) - 4, s + half + 1)):
        a, b = x[t - 1], x[t + 2]
        if np.isfinite(a) and np.isfinite(b) and (b - a) >= 0.4 * g.ruler:
            dd = np.diff(x[t - 1:t + 3])
            step = float(np.nanmax(dd)) if np.isfinite(dd).any() else 0.0
            if step > best:
                best, bt = step, t
    return bt


def pair_mean(g, a, b, t):
    """mean x of two corners at frame t where both are present, else nan"""
    xa, xb = g.x[a][t], g.x[b][t]
    return float((xa + xb) / 2) if np.isfinite(xa) and np.isfinite(xb) else float("nan")


def right_before(g, s, window=6):
    """(frame, x_px) of the last frame before the right corners' jump at which SABR and SATR are both present; None if none within `window`.
    The right corners' jump frame is found near s (the left edge's jump frame)."""
    u = [jump_frame(g, "SABR", s), jump_frame(g, "SATR", s)]
    u = [x for x in u if x is not None]
    if not u:
        return None
    uj = min(u)
    for t in range(uj - 1, uj - 1 - window, -1):
        if t >= 0:
            v = pair_mean(g, "SABR", "SATR", t)
            if np.isfinite(v):
                return t, v
    return None


def left_after(g, s, window=8):
    """(frame, x_px) of the first frame after the left corners' jump at which SABL and SATL are both present, within `window`; None if none"""
    w = [jump_frame(g, "SABL", s), jump_frame(g, "SATL", s)]
    w = [x for x in w if x is not None]
    wj = max(w) if w else s
    for t in range(wj + 1, wj + 1 + window):
        if t < g.n:
            v = pair_mean(g, "SABL", "SATL", t)
            if np.isfinite(v):
                return t, v
    return None

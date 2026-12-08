"""edgesteps 11: the last cut from the PICTURE of the tray band (constants fixed here, before anything was scored).

The statement (one): the last cut is the frame at which the edge between the twentieth scoring area and the bright tray end, seen in the picture of the tray band at the slit
middle (not in the corner points), passes the slit middle: the first frame after which the bright gap is at or past the middle.

Measure (all from the band rows of the reader's crop, tray_number_still.Ctx.roi: 1.0 ruler above the scoring area's bottom edge to 0.15 below it, the video's own medians, and
the slit middle = the middle of BOXL and BOXR; P[t, x] = the band's mean gray value of image column x, edgesteps11_extract.py):
  Dk(t)  = MEDIAN of P over the columns from 1.2 ruler left of the middle to 0.1 ruler left of it (the cell and its trailing wall; the twentieth area stays left of
           the middle once its edge has passed, so this side is the cell before and after the crossing; taken per frame, so a change of exposure moves it with the picture)
  M(t)   = mean of P over the three columns at the middle
  Rr(t)  = median of P over the columns from 0.1 to 0.8 ruler right of the middle (less than one cell: what is in front of the middle, the gap, not the next tray)
  thr(t) = max(1.5 x Dk(t), Dk(t) + 20)
  gap at the middle (t)  <=>  M(t) >= thr(t) and Rr(t) >= thr(t)
  indicator: 5-frame majority of that (a single frame of blur or a paw does not count)
Criterion: from START frames after the start of the window (the window starts 150 frames before the last PLACED non-last cut of the chain, so the search starts 30 frames after that
cut, the tray having settled), the first frame t* from which the indicator holds for HOLD consecutive frames (or, when the recording ends sooner, for every remaining frame, at
least MIN_TAIL). t* is the cut. Refused (no cut) when the indicator already holds for more than half of the first HOLD frames of the search (the gap would be at the middle
before the area was in front of it), or when no such t* exists before the recording ends (the bright gap never reaches the middle, or does not stay).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

NAME = "11_last_edge_from_picture"
LEFT_LO, LEFT_HI = -1.2, -0.1      # ruler
RIGHT_LO, RIGHT_HI = 0.1, 0.8      # ruler
DK_PCT = 50                        # first version 10 (the darkest part of the left side): the cell interior lighter than its digits and walls then counted as gap; changed once, to the median, after a picture-only look at the chain's own last cuts, before any person's cut was read
RATIO, ADD = 1.5, 20.0             # thr = max(RATIO x Dk, Dk + ADD)
MAJ = 5                            # frames of the majority filter
HOLD = 30                          # frames the gap must hold
MIN_TAIL = 15                      # frames the gap must hold when the recording ends sooner
START = 180                        # frames after the window start (= 30 after the last placed non-last cut)


def indicator(P, mid, R):
    """-> (bright bool[T] unsmoothed, Dk, M, Rr, thr)"""
    P = P.astype(np.float32)

    def sl(a, b):
        i0 = int(round(mid + a * R))
        return slice(i0, max(i0 + 1, int(round(mid + b * R))))
    c = int(round(mid))
    Dk = np.percentile(P[:, sl(LEFT_LO, LEFT_HI)], DK_PCT, axis=1)
    M = P[:, c - 1:c + 2].mean(axis=1)
    Rr = np.median(P[:, sl(RIGHT_LO, RIGHT_HI)], axis=1)
    thr = np.maximum(RATIO * Dk, Dk + ADD)
    return (M >= thr) & (Rr >= thr), Dk, M, Rr, thr


def picture_cut(P, mid, R, start=START):
    """-> dict(idx or None, reason, ...): idx = index into P's rows (add the window's first frame for the video frame)"""
    bright, Dk, M, Rr, thr = indicator(P, mid, R)
    T = len(bright)
    out = dict(idx=None, reason="", T=T)
    if T <= start + MIN_TAIL:
        out["reason"] = "window too short"
        return out
    ind = uniform_filter1d(bright.astype(np.float32), MAJ) >= 0.5
    if ind[start:start + HOLD].mean() > 0.5:
        out["reason"] = "the bright gap is at the middle already when the area should be in front of it"
        return out
    run = 0
    # first index i >= start with ind[i:i+HOLD] all true (or the rest of the recording, at least MIN_TAIL)
    cs = np.concatenate([[0], np.cumsum(ind.astype(np.int64))])
    for i in range(start, T - MIN_TAIL + 1):
        j = min(T, i + HOLD)
        if cs[j] - cs[i] == j - i:
            out.update(idx=int(i), Dk=float(np.median(Dk[max(start, i - 120):i + 1])), gap=float(np.median(Rr[i:j])), thr=float(np.median(thr[i:j])),
                       short_tail=bool(i + HOLD > T))
            return out
    out["reason"] = "the bright gap does not reach the middle and stay before the recording ends"
    return out

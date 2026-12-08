"""Step 5 of the chain (version v5a): right-corner flicker is not a tray change.

The border that matters is the LEFT edge of the scoring area in front of the slit. A jump of the right corners (SABR / SATR) with no jump
of the left edge and no motion of the left edge around it is the tracker flickering, not the tray moving, so it does not make a stretch
unclean (driver3 marks such a jump as `right_jump_unmatched`; here those marks are split into flicker and the rest).

A right-corner mark is flicker when, in the frames around it (LEFT_NEAR before to LEFT_NEAR + 2 after), the left edge
 - is present in at least PRESENT of the frames (a lost left edge is no evidence of rest: the guard against a long loss of the left edge,
   unplaced tray changes and half-size jumps stays as it is), and
 - stays inside a band of REST_R ruler (half of the 0.5 ruler the jump finder calls a jump; a half-size tray change moves the edge by
   about that much or more).
Nothing else is relaxed: lost-edge runs, unplaced tray changes, tracking lost while the tray moved and every right-corner jump that does
not meet both conditions keep their marks. The two constants are stated by the rule, not fitted to any person's cut.

Pure pose; no number, no person's cut is used here.
"""
from __future__ import annotations

import numpy as np

from . import driver3 as D3
from .signals import Geometry

REST_R = 0.25      # ruler: the left edge moves less than this around the right-corner jump = it did not move
PRESENT = 0.8      # share of the window's frames in which the left edge must be present
AFTER = 2          # right_jumps() measures a rise from t-1 to t+2; the window reaches that far past the frame


def left_edge_at_rest(g, f, near=D3.LEFT_NEAR):
    lo, hi = max(0, f - near), min(g.n - 1, f + near + AFTER)
    e = g.edge[lo:hi + 1]
    ok = np.isfinite(e)
    if ok.sum() < PRESENT * (hi - lo + 1):
        return False
    return bool((e[ok].max() - e[ok].min()) / g.ruler < REST_R)


def segment_video(p, delta=0, checks=None, extra_checks=None):
    """driver3.segment_video, with the right-corner marks split: `right_jump_unmatched` keeps the marks that count,
    `right_jump_flicker` lists the ones step 5 clears."""
    out = D3.segment_video(p, delta=delta, checks=checks, extra_checks=extra_checks)
    g = Geometry(p)
    keep, flick = [], []
    for f in out["right_jump_unmatched"]:
        (flick if left_edge_at_rest(g, f) else keep).append(int(f))
    out["right_jump_unmatched"] = keep
    out["right_jump_flicker"] = flick
    return out


stretches = D3.stretches

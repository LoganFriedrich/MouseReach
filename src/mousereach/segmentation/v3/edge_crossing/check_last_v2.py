"""The last cut (second pass). By the definition it is the moment the trailing edge of the twentieth scoring area (its right
edge, SABR and SATR) is at the middle of the slit. What can be seen: the right corners are confident and still right of the
middle (a median +0.13 ruler, about 4 px) when their likelihood collapses; they are never seen to reach the middle (no trusted
video shows it). What cannot be seen: the passing itself. So this check does NOT measure the crossing: it requires that the
trailing edge was last seen within a short distance of the middle, that the collapse is real (SABR stays lost, the picture does
not become a scoring area again) and places the cut at the people's convention, AFTER_LEAVE frames after the last confident
frame. That placement is inferred, not seen; every last cut says so in its note."""
from __future__ import annotations

import numpy as np

from . import events as E
from . import placement as P

NAME = "L1_last_area_leaves"
MAX_SABR_AFTER = 0.35      # mean SABR likelihood 5-25 frames after the leaving: a real leaving is a collapse
MAX_BACK_AFTER = 0.5       # share of frames after the leaving (from +25) at which all four corners are confident again
RIGHT_LO, RIGHT_HI = -0.15, 0.35   # ruler: where the trailing edge was last seen relative to the middle


def last_event(g):
    _, lv = E.find_appear_leave(g)
    return lv[-1] if lv else None


def resolve(g):
    L = last_event(g)
    if L is None:
        return None, "the recording ends with the twentieth scoring area still in view (its corners never collapse)", None
    after = g.lik["SABR"][L + 5:L + 26]
    if after.size < 5 or float(np.mean(after)) > MAX_SABR_AFTER:
        return None, "the last scoring area appears to leave at frame %d but its right corner does not lose tracking" % L, L
    tail = g.all4[L + 25:]
    if tail.size and float(np.mean(tail)) > MAX_BACK_AFTER:
        return None, "the picture looks like a scoring area again for most of the recording after frame %d (frozen or repeated picture?)" % L, L
    re = ((g.xs["SABR"] + g.xs["SATR"]) / 2)[max(0, L - 5):L + 1]
    re = re[np.isfinite(re)]
    if re.size < 3 or not (RIGHT_LO <= float(np.median(re)) / g.ruler <= RIGHT_HI):
        return None, "the last scoring area leaves at frame %d but its trailing edge was last seen far from the slit middle" % L, L
    return P.Placement(L + P.AFTER_LEAVE, NAME, "INFERRED: corners collapse after frame %d, trailing edge last seen %.2f ruler right of the middle" % (
        L, float(np.median(re)) / g.ruler)), "", L

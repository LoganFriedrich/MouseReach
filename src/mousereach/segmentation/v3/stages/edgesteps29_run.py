"""edgesteps 29: several areas between two readings = version v29a (on v23b). No person's cut is read.

Between a proven n at rest (a decided wall-placed reading, its end A) and the next proven m at rest (the next decided reading, its start B) with m > n + 1 and no placed cut
between, the tray advanced m - n areas. Follow the unwrapped wall track (edgesteps17_wall2; steps modulo the pitch) and the m - n borders n|n+1, ..., m-1|m (the first wall right
of the middle at A and the walls 1, 2, ... pitches right of it). Each border must cross the middle once and stay (step 20's rule: first frame within T = 5 px after which it
stays within T or left until B; right of T at A; never left of -T and back before), seen, in order; the unwrapped motion A -> B must match the numbers within a quarter cell;
the wall test of step 21 on [A, B]. Then each crossing is a cut, named n+1, n+2, ... Any other outcome goes to a person.

Arguments (read from sys.argv by the runner): 
"""
import csv
import json
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps17_wall2 as W
from . import edgesteps20_run as E20
from . import edgesteps21_run as E21
from ..edge_crossing.signals import Geometry


def resolve(vw, A, B, k):
    p, T = vw.pitch, E20.T_PX
    lo, u, _ = vw.window(A, B)
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size < 10:
        return None, "the wall is not seen"
    x = E20.unwrap(u, p)
    ia, ib = fin[0], fin[-1]
    right_a = u[ia] if u[ia] > 0 else u[ia] + p
    left_b = u[ib] if u[ib] < 0 else u[ib] - p
    need = left_b - right_a - (k - 1) * p
    if abs((x[ib] - x[ia]) - need) > 0.25 * p:
        return None, "the unwrapped motion does not match %d areas" % k
    if right_a <= T:
        return None, "the first border is not right of the middle at the start"
    cuts = []
    for j in range(k):
        b = x - x[ia] + right_a + j * p
        f = None
        for kk, i in enumerate(fin):
            if b[i] <= T and all(b[jj] <= T for jj in fin[kk:]):
                f = i
                break
        if f is None:
            return None, "border %d never stays past the middle" % (j + 1)
        if any(b[i] < -T for i in fin if i < f):
            return None, "border %d passes back" % (j + 1)
        prev = max([i for i in fin if i < f], default=None)
        if prev is None or f - prev - 1 >= E20.MAX_UNSEEN:
            return None, "border %d's passage is not seen" % (j + 1)
        cuts.append(int(lo + f))
    if any(b2 <= b1 for b1, b2 in zip(cuts, cuts[1:])):
        return None, "the crossings are not in order"
    ok, why = E21.wall_quality(vw, A + E21.LEAD, B)
    if not ok:
        return None, "wall test: " + why
    return cuts, "%d single crossings in order; %s" % (k, why)



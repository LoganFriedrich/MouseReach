"""edgesteps 19: step 18 again on v18a with the stillness of the wall-placed reading defined by the WALL alone = version v19a.

Diagnosis (edgesteps19_diag.py, step19_diag_v17a_leftovers.csv): on the interior leftovers where the wall passes the middle once, the tray sits still OFF-CENTRE; the corner
reader's rest test refuses it by its centring limit (scoring-area centre within 0.35 ruler of the slit middle), not by stillness or likelihood. Step 18's wall-placed reading
then still refused part of them: a wall parked within 0.15 cell widths of the middle (CLEAR_P) was taken as 'cell in front undefined', and stillness was a pixel limit.
Change (fixed before scoring): the tray is still where the wall position is constant within STILL_P = 0.03 cell widths over 5 frames; the cell in front is read whenever the
wall is at least CLEAR_P = 0.05 cell widths from the middle (only a wall ON the middle leaves the cell in front undefined). Everything else is step 18 (edgesteps18_run.py):
same crop placement, same reader, same brackets, same resolve (v17b rule), same wall-agreement precondition.

Arguments (read from sys.argv by the runner): [--workers 2]     (label v19a, base v18a; rows in _step18_rows\\v19a, brackets step18_brackets_v19a.csv, chain _chain\\v19a0)
"""
import sys

import numpy as np

from . import edgesteps18_lattice as LT
from . import nextsteps_lib as NL

STILL_P = 0.03
CLEAR_P = 0.05


def still_runs(self, lo, hi):
    l0, u, _ = self.vw.window(lo, hi)
    n = len(u)
    p = self.p
    ok = np.zeros(n, bool)
    for t in range(2, n - 2):
        w = u[t - 2:t + 3]
        if not np.all(np.isfinite(w)):
            continue
        d = ((w - w[2] + p / 2) % p) - p / 2
        if np.max(np.abs(d)) <= STILL_P * p and abs(u[t]) >= CLEAR_P * p:
            ok[t] = True
    mask = np.zeros(l0 + n, bool)
    mask[l0:] = ok
    return NL.runs_in(mask, l0, l0 + n), l0, u


LT.LatticeReader.still_runs = still_runs
# the per-video crop constants are measured as in step 18 (LT.CLEAR_P unchanged), so the crop of a frame is the same and the reader's cache (_lp18) stays valid

def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    from . import edgesteps18_run as R18
    a = sys.argv
    for k, v in (("--label", "v19a"), ("--base", "v18a"), ("--workers", "2")):
        if k not in a:
            sys.argv += [k, v]
    sys.exit(R18.main())


if __name__ == "__main__":
    stage_main()

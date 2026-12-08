"""edgesteps 17b: step 17 with the resting-on-the-middle rule stated in cell widths = version v17b (on the stored v16a chain).

Everything as edgesteps17_run2.py (step 17, v17a), plus: a PAUSE of PAUSE_N or more consecutive frames with the wall seen within PAUSE_P cell widths (pitch) of the slit middle
anywhere in the bracket sends the bracket to a person (kind 'paused_on_middle'). This is the existing "resting on the middle" rule (step 7/16: 40 frames), stated in cell
widths; it catches a wall resting 4-5 px right of the middle, just outside the 0.10 band (<video>, <video> in v17a).

Arguments (read from sys.argv by the runner): [--label v17b] [--base v16a] [--workers 8]
"""
import sys

import numpy as np

from . import edgesteps17_run2 as R2
from . import edgesteps17_wall2 as W

PAUSE_N = 40
PAUSE_P = 0.15

_resolve = W.resolve


def resolve_b(vw, A, B, margin=30):
    r = _resolve(vw, A, B, margin)
    if not r["accepted"]:
        return r
    lo, u, _ = vw.window(A, B)
    near = np.isfinite(u) & (np.abs(u) <= PAUSE_P * vw.pitch)
    run = best = 0
    for x in near:
        run = run + 1 if x else 0
        best = max(best, run)
    if best >= PAUSE_N:
        r.update(accepted=False, frame=None, kind="paused_on_middle",
                 reason="the wall rests within %.2f cell widths of the middle for %d consecutive frames" % (PAUSE_P, best))
    return r


W.resolve = resolve_b


from . import edgeseg_common as _EC
_below = _EC.below_normal


def _init():
    _below()
    W.resolve = resolve_b


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    # workers re-import modules: patch there too by running the job function from this module
    R2.EC.below_normal = _init
    a = sys.argv
    if "--label" not in a:
        sys.argv += ["--label", "v17b"]
    sys.exit(R2.main())


if __name__ == "__main__":
    stage_main()

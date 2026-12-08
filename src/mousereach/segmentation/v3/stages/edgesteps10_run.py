"""edgesteps 10: run the chain with step 10 on the trusted videos = version v10a (steps 1 to 9 exactly as the stored v9a chain, plus step 10).
Pose files and the video images (number reader) only; no database, no pipeline command.
The person's cuts are NOT read here.

Step 10 (one statement): when the tray number proves n in the at-rest stretch before and n+1 in the at-rest stretch after, and between them there is exactly ONE tracker jump to
the next area and no other movement of the tray (no pause of 15 or more frames with the border parked within 0.3 ruler of the middle, no second jump, no return), that jump is the
tray change, and the cut goes at the frame nearest the middle among the frames the border is seen around the jump (as in steps 3 and 6). The geometry is
edge_crossing\\check_one_jump_in_bracket.py; this script finds the brackets exactly as steps 7 and 8 do:
  - the places where a bracket can lie: every chain stretch of v9a that is still not clean after the number-based merge (chain_stretches_v9a.csv, clean = False), and the stretch of
    the video before the first placed cut / after the last placed cut when that cut is not the first / last cut. A clean stretch (a decided segment) is never touched;
  - inside such a place: the tray's rest runs (the reader's own test, runs of 15+ frames, gaps up to 6 frames merged), each read with the reader unchanged (margin 8, 60 percent, 3
    frames). A rest run the reader cannot read is read once more by STEP 9 (tray_number_still.read_stretch on the run, unchanged: the still runs inside it, the crop from the
    majority state, the guards; the run takes the number only when every still run that decides gives the same one); a run the original reading read keeps its read. The readable
    reads in time order must never fall (else the place is left alone); a bracket is a pair of ADJACENT readable runs reading n and n+1;
  - an accepted bracket places a cut (check 10_one_jump_in_bracket) and clears the chain's marks inside it, as steps 7 and 8.
Then the usual number check (edgesteps_numbers.py, then edgesteps9_numbers.py; edgesteps10_score.py).

Arguments (read from sys.argv by the runner): --label v10a [--redo] [--workers 3]
Writes <steps folder>\\_chain\\<label>\\<video>.json, step10_brackets_<label>.csv (one row per bracket and per place with no bracket).
"""
import csv
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps7_run as R7


def read_places(ctx, ctx9, model, lo, hi, rec):
    """the rest runs of a place, each read by the original reader and, where it cannot read, by step 9 (the run unchanged otherwise)"""
    from . import nextsteps_lib as NL
    runs = NL.runs_in(ctx.mask, lo + 1, min(hi, len(ctx.mask)))
    reads = ctx.read_runs(runs) if runs else []
    for r in reads:
        r["step9"] = False
    todo = [r for r in reads if not r["decided"]]
    if todo:
        from . import tray_number_still as ST
        if ctx9[0] is None:
            ctx9[0] = ST.Ctx(rec)
        for r in todo:
            o = ST.read_stretch(ctx9[0], r["start"] - ST.M_CUT, r["end"] + ST.M_CUT, model)
            if o["decided"]:
                r.update(read=o["read"], margin=o["margin"], agree=o["agree"], decided=True, n_frames=o["n_frames"], frames=o["frames"], step9=True)
    return reads



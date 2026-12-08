"""edgesteps 23: step 22's first cut with the wall test applied only from the frame the lattice appears in front of the slit = version v23a (on v22a).

Step 22 refused 15 first cuts on its wall test because the plain plate before area 1 has no lattice (the test's seen share and pitch fail there). Here the test of the wall
itself (edgesteps21_run.wall_quality: seen share, regular pitch, continuity) runs only from the APPEARANCE of the lattice: the first seen frame of the tracked stretch that holds the
passage (the stretch ends backwards at the last unseen gap of 20 or more frames). Everything else is step 22's (first reading 1 with nothing read before, the leading wall reaching T
once, seen, several passes refused). Only videos with no first cut in v22a. Last cuts are not touched.

Arguments (read from sys.argv by the runner): [--workers 2]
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
from . import edgesteps22_run as E22
from ..edge_crossing.signals import Geometry

OUTLABEL = "v23a0"      # chain folder of the changed videos (edgesteps23b_run sets v23b0)


def first_cut(vw, B):
    p = vw.pitch
    T = E20.T_PX
    lo, u, _ = vw.window(max(0, B - E22.LOOK), B)
    t = np.arange(lo, lo + len(u))
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size == 0:
        return None, "the wall is not seen before the first 1"
    x = E20.unwrap(u, p)
    ib = fin[-1]
    left_b = u[ib] if u[ib] < 0 else u[ib] - p
    b = x - x[ib] + left_b
    f = None
    for k, i in enumerate(fin):
        if b[i] <= T and all(b[j] <= T for j in fin[k:]):
            f = i
            break
    if f is None or f == fin[0]:
        return None, "the wall is never seen right of the middle before it reaches it"
    if not any(b[j] > T for j in fin if j < f):
        return None, "the wall is not right of the middle by more than T before"
    if any(b[j] < -T for j in fin if j < f):
        return None, "several passes beyond T"
    prev = max(j for j in fin if j < f)
    if f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "the passage frame is not seen"
    # appearance of the lattice: start of the tracked stretch holding the passage (back to the last unseen gap of MAX_UNSEEN or more)
    k = int(np.searchsorted(fin, f))
    while k > 0 and fin[k] - fin[k - 1] - 1 < E20.MAX_UNSEEN:
        k -= 1
    appear = int(t[fin[k]])
    ok, why = E21.wall_quality(vw, appear + E21.LEAD, B)
    if not ok:
        return None, "wall test from the lattice's appearance at %d: %s" % (appear, why)
    return int(t[f]), "leading wall of area 1 reaches the middle at %d (%.1f px); lattice appears at %d; %s" % (t[f], b[f], appear, why)


def one(args):
    video, rec = args
    try:
        chain = json.loads((S.OUT / "_chain" / "v22a" / (video + ".json")).read_text(encoding="utf-8"))
        if "first" in {q.get("role") for q in chain["placed"]}:
            return []
        R = E22.runs_of(video)
        if not R:
            return [dict(video=video, which="first", accepted=False, reason="no wall-placed reading")]
        r0 = R[0]
        if r0["read"] != 1:
            return [dict(video=video, which="first", accepted=False, reason="the first reading is %d, not 1" % r0["read"])]
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        try:
            f, why = first_cut(vw, int(r0["start"]))
        finally:
            vw.close()
        placed = [q["frame"] for q in chain["placed"]]
        if f is not None and placed and f >= min(placed):
            f, why = None, "the passage is after a placed cut"
        row = dict(video=video, which="first", accepted=f is not None, frame=f, B=int(r0["start"]), reason=why)
        if f is not None:
            from ..edge_crossing import driver6 as D6
            res = json.loads(json.dumps(chain))
            res["placed"].append(dict(frame=f, check="23_first_wall_passage", role="first", note=why, bracket=[max(0, f - 100), int(r0["start"])]))
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / OUTLABEL / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return [row]
    except Exception:
        return [dict(video=video, which="error", accepted=False, reason=traceback.format_exc()[-300:])]



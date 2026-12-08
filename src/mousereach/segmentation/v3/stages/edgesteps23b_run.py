"""edgesteps 23b: v23a with the APPEARANCE of the lattice taken from the picture's periodicity, not from the wall tracker = version v23b (on v22a).

v23a placed nothing: on the plain plate the wall comb still reports ridges (spurious), so the "first seen frame" lay at the start of the video and the wall test ran over the plate.
Here the lattice has appeared from the first frame A0 (sampled every STEP frames in [B - 900, B]) after which the band's autocorrelation pitch is measured and within 5% of the
video's pitch on every sampled frame up to B (a plate has no periodic band). The passage must lie at or after A0, the wall must be right of the middle by more than T at some seen
frame at or after A0 before the passage, and the wall test (edgesteps21_run.wall_quality) runs on [A0, B]. Everything else as v23a / step 22.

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

STEP = 10


def appearance(vw, lo, B):
    import cv2
    g = vw.g
    fr = list(range(lo, B + 1, STEP))
    ok = []
    vw.cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    want = set(fr)
    f = lo
    while f <= B:
        good, im = vw.cap.read()
        if not good:
            break
        if f in want:
            G = W.gray(im)
            y0, y1 = int(round(g.slit_y + 8)), int(round(g.slit_y + 48))
            xa, xb = max(0, int(g.mid_x - 46)), min(G.shape[1], int(g.mid_x + 126))
            pp = W.autocorr_pitch(G[y0:y1, xa:xb].mean(axis=0))
            ok.append((f, pp is not None and abs(pp - vw.pitch) / vw.pitch <= E21.PITCH_TOL))
        f += 1
    a0 = None
    for f, good in reversed(ok):
        if not good:
            break
        a0 = f
    return a0


def first_cut(vw, B):
    p = vw.pitch
    T = E20.T_PX
    lo0 = max(0, B - E22.LOOK)
    a0 = appearance(vw, lo0, B)
    if a0 is None or a0 >= B - 20:
        return None, "no periodic lattice before the first 1"
    lo, u, _ = vw.window(a0, B)
    t = np.arange(lo, lo + len(u))
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size == 0:
        return None, "the wall is not seen after the lattice appears"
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
        return None, "the wall is not seen right of the middle after the lattice appears (appears %d)" % a0
    if not any(b[j] > T for j in fin if j < f):
        return None, "the wall is not right of the middle by more than T after the lattice appears"
    if any(b[j] < -T for j in fin if j < f):
        return None, "several passes beyond T"
    prev = max(j for j in fin if j < f)
    if f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "the passage frame is not seen"
    ok, why = E21.wall_quality(vw, a0 + E21.LEAD, B)
    if not ok:
        return None, "wall test from the lattice's appearance at %d: %s" % (a0, why)
    return int(t[f]), "leading wall of area 1 reaches the middle at %d (%.1f px); lattice appears at %d; %s" % (t[f], b[f], a0, why)


def one(args):
    from . import edgesteps23_run as E23
    E23.first_cut = first_cut
    E23.OUTLABEL = "v23b0"
    return E23.one(args)


def main():
    import collections
    from . import edgesteps23_run as E23
    a = sys.argv
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    EC.below_normal()
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / "v22a" / (r["video"] + ".json")).exists()]
    allrows = []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for rows in ex.map(one, jobs, chunksize=4):
            allrows += rows
    with open(S.OUT / "step23_v23b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "which", "accepted", "frame", "B", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    with open(S.OUT / "step18_brackets_v23b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in allrows:
            if r["accepted"]:
                w.writerow([r["video"], "bracket", "True", r["frame"], max(0, r["frame"] - 100), r["B"], 0, 1, "", ""])
    rr = [r for r in allrows if r["which"] == "first"]
    print("videos without a first cut:", len(rr), "placed:", sum(r["accepted"] for r in rr),
          dict(collections.Counter(r["reason"].split(":")[0][:60] for r in rr if not r["accepted"])))
    print("errors:", [r["video"] for r in allrows if r["which"] == "error"])


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

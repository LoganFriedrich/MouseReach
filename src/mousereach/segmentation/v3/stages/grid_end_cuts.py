"""grid backbone, round 8 (v51a): learned first / last cut from the picture, for the end cuts where the grid has no lattice.

Two classifiers (sklearn HistGradientBoosting; no GPU, no video decode: the cached column profiles of grid_prof, every 2nd frame):
  head 0  : has area 1's LEADING edge passed the slit middle (cut 0) in this frame?     label 1 after the cut, 0 before it
  head 20 : has area 20's TRAILING edge passed the slit middle (cut 20)?
Features of a frame: the column-intensity profile of the upper band and of the second-row band over the columns from 120 px left to 300 px right of the slit middle, averaged in bins of 5 px, each band
normalised by its own mean and spread in that frame (+ the two raw band means). Labels: v50's decided segment 1 (cut 0) / segment 20 (cut 20) where the cut was placed by a detection (every check except the
tray-end count 40_), trusted videos only. Frames within M = 30 frames of the cut are left out (the placed cuts of those detections lie within 10 frames of the person's cut for 98 percent of cuts, within 6 for 96:
distance tables of v50; 3 x 10 = 30 also equals the gate's 'wrong'); frames more than M before are 0, more than M after are 1, within WIN = 1500 frames of the cut, every 3rd profile sample (6 frames).
Split by video: the reader's own split (edgesteps_common.reader_split): train + unsplit fit; calib selects the confidence threshold (zero wrong); test measures it once; set-aside videos never appear.
PLACEMENT: over the inference window (cut 0: frame 0 to v50's cut 1 or 3000; cut 20: v50's cut 19 or the last 3000 frames, to the end) the 5-sample median of p must switch ONCE: confident-0 (p <= 1 - theta)
frames all before confident-1 (p >= theta) frames, with the gap between the last confident-0 and the first confident-1 at most ZONE = 60 frames and at least MINRUN confident samples on each side; the cut is the middle of
the gap. 'Wrong' = more than 30 frames from the v50 cut. theta = the smallest of a fixed grid with zero wrong on calib. Writes learn_end_v51a.txt, learned_cuts_v51a.json (the placements for the undecided end cuts), and
_learn\\end_models_v51.pkl is NOT kept (models are refitted: seconds). Arguments (read from sys.argv by the runner): 
"""
import collections
import csv
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import grid_run as GR
from . import late_tray_lib as L_

OUT = GR.OUT
M = 30
ZONE = 60
MINRUN = 10
LO_PX, HI_PX, BIN = 120, 300, 5
INFER_DEFAULT = 3000
QUIET = True
QUIET_FRAMES = 150
QUIET_SHARE = 0.05
INFERRED = ("40_",)           # checks that are inferences, not detections


def feats(PU, PL, mid):
    lo, hi = int(mid) - LO_PX, int(mid) + HI_PX
    cols = np.clip(np.arange(lo, hi), 0, PU.shape[1] - 1)
    out = []
    for P in (PU, PL):
        a = P[:, cols].astype(np.float32).reshape(len(P), -1, BIN).mean(axis=2)
        m = a.mean(axis=1, keepdims=True)
        s = a.std(axis=1, keepdims=True) + 1.0
        out += [(a - m) / s, m / 255.0]
    return np.hstack(out)


def load_video(v):
    z = np.load(OUT / "_profiles" / (v + ".npz"), allow_pickle=True)
    s = json.loads(str(z["setup"]))
    if not s.get("ok") or len(z["f"]) == 0:
        return None
    mid = int(s["mid_x"])
    sl = z["PU"][:, mid:mid + 300].astype(np.float32)
    d = np.r_[0.0, np.abs(np.diff(sl, axis=0)).mean(axis=1)]          # profile change per sample: the tray moving
    return z["f"].astype(int), feats(z["PU"], z["PL"], mid), d


def table():
    from . import grid_v46 as V46
    rows = V46.load_base("v50")
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["video"]][r["_seg"]] = r
    info = {}
    for v, segs in by.items():
        r1, r20 = segs[1], segs[20]
        d = dict(set=r1["set"], source=r1["source"])
        d["cut0"] = int(r1["chain_cut_k"]) if (r1["chain_cut_k"] != "" and r1["_how"] and r1["chain_cut_k_check"][:3] not in INFERRED) else None
        d["cut20"] = int(r20["chain_cut_k1"]) if (r20["chain_cut_k1"] != "" and r20["_how"] and r20["chain_cut_k1_check"][:3] not in INFERRED) else None
        d["cut1"] = int(r1["chain_cut_k1"]) if r1["chain_cut_k1"] != "" else None
        d["cut19"] = int(r20["chain_cut_k"]) if r20["chain_cut_k"] != "" else None
        d["need0"] = not r1["_how"]
        d["need20"] = not r20["_how"]
        d["person0"], d["person20"] = None, None      # v53a: no person's frame is read
        info[v] = d
    return info


def window(head, d, f):
    if head == 0:
        hi = d["cut1"] if d["cut1"] is not None else INFER_DEFAULT
        return 0, hi
    lo = d["cut19"] if d["cut19"] is not None else int(f[-1]) - INFER_DEFAULT
    return lo, int(f[-1])


def detect(f, p, theta):
    """-> (switch frame or None, reason)"""
    k = 5
    ps = np.array([np.median(p[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(p))])
    c0, c1 = ps <= 1 - theta, ps >= theta
    if c0.sum() < MINRUN or c1.sum() < MINRUN:
        return None, "not confident on both sides"
    last0 = int(np.flatnonzero(c0)[-1])
    first1 = int(np.flatnonzero(c1)[0])
    if first1 < last0:
        return None, "confident-1 before a confident-0 (flip)"
    if f[first1] - f[last0] > ZONE:
        return None, "gap of %d frames between the confident sides" % (f[first1] - f[last0])
    if c0[:last0 + 1].sum() < MINRUN or c1[first1:].sum() < MINRUN:
        return None, "too few confident samples"
    return int(round((f[last0] + f[first1]) / 2)), ""


def infer(models, v, info, head, cache, theta):
    if v not in cache:
        cache[v] = load_video(v)
    if cache[v] is None:
        return None, "no profiles", None
    f, F, dmov = cache[v]
    lo, hi = window(head, info[v], f)
    m = (f >= lo) & (f <= hi)
    if m.sum() < 4 * MINRUN:
        return None, "window too short", None
    p = models[head].predict_proba(F[m])[:, 1]
    sw, why = detect(f[m], p, theta)
    if sw is not None and QUIET:
        thr = max(4.0 * float(np.median(dmov)), 1.0)
        q = (f > sw + M) & (f <= sw + QUIET_FRAMES)
        if q.sum() and float((dmov[q] > thr).mean()) > QUIET_SHARE:
            return None, "the tray moves again within %d frames after the switch" % QUIET_FRAMES, (f[m], p)
    return sw, why, (f[m], p)



"""nextsteps: measurement helpers for the segments v3b sends to a person (no check is built here).

For a tray change the chain did not place (a person's cut j with no chain cut on the same tray change) the BRACKET is the stretch of frames in
which the tray change must lie: the last frame before the mess at which the tray is AT REST with the number reading n (the last rest run
reading n), and the first frame after the mess at which it is at rest and the number reads n+1. A rest frame is the reader's own test
(tray_number_common.usable: all four corners confident, tray moving under 1.5 px over 5 frames, rectangle sane, scoring area within 0.35 ruler of the
slit middle). Rest frames of a window around the person's cut are grouped into runs (gaps up to 6 frames merged, runs of at least 15 frames);
a run is READ with the reader unchanged (up to 6 frames spaced at least 5 apart; margin 8, 60 percent agree, at least 3 frames). The person's cut
only chooses the tray change and the window; it is a measurement, not a target.
Candidate moments inside a bracket come from the pose data only.
"""
from .. import run_env
import os
import re

import numpy as np
import pandas as pd

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps_numbers as EN
from . import tray_number_common as TC
from . import tray_number_reality_check as RC
from ..edge_crossing import border as B
from ..edge_crossing import driver2 as D2
from ..edge_crossing import events as E
from ..edge_crossing import pass2 as Q
from ..edge_crossing.signals import Geometry

WINDOW = 900          # frames either side of the person's cut searched for rest runs (clipped to the neighbouring person's cuts)
MIN_RUN = 15          # frames
GAP_MERGE = 6         # frames
N_SAMPLE = 6
MIN_SPACING = 5

DEFAULT_VERSION = "v3b"


def version_from_argv(argv):
    """Pull '--version <label>' out of argv (default v3b). Returns (label, remaining args). The label names the chain version whose outputs are surveyed:
    steps folder files per_segment_<label>.csv, _chain\\<label>\\, _numbers\\<label>\\ (written by the edgesteps*_run / edgesteps_numbers scripts)."""
    argv = list(argv)
    label = DEFAULT_VERSION
    if "--version" in argv:
        i = argv.index("--version")
        if i + 1 >= len(argv):
            raise SystemExit("--version needs a label such as v7b")
        label = argv[i + 1]
        del argv[i:i + 2]
    if not re.fullmatch(r"v\d+[a-z]?", label):
        raise SystemExit("version label %r is not of the form v3b / v7b" % label)
    return label, argv


def out_dir(label):
    """v3b keeps its original folder next_steps; any other version writes to next_steps_<label> (never over another version's results)"""
    return S.OUT / ("next_steps" if label == DEFAULT_VERSION else "next_steps_" + label)


def check_inputs(label):
    """the three stored inputs of a version must exist before anything is run"""
    need = [S.OUT / ("per_segment_%s.csv" % label), S.OUT / "_chain" / label, S.OUT / "_numbers" / label]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit("version %s has no stored output: %s" % (label, "; ".join(miss)))


def rest_mask(df, mid):
    """per frame: the reader's own 'usable' test (tray at rest, corners confident, rectangle sane, area near the slit middle)"""
    P = ["SABL", "SABR", "SATL", "SATR"]
    n = len(df)
    lik = np.min(np.stack([df[p + "_likelihood"].to_numpy(float) for p in P]), axis=0)
    likw = pd.Series(lik).rolling(5, center=True, min_periods=5).min().to_numpy()
    move = np.zeros(n)
    xs, ys = {}, {}
    for p in P:
        x, y = df[p + "_x"].astype(float), df[p + "_y"].astype(float)
        mv = (x.rolling(5, center=True, min_periods=5).max() - x.rolling(5, center=True, min_periods=5).min()).to_numpy()
        move = np.fmax(move, np.nan_to_num(mv, nan=99.0))
        xs[p] = x.rolling(5, center=True, min_periods=5).median().to_numpy()
        ys[p] = y.rolling(5, center=True, min_periods=5).median().to_numpy()
    ruler = np.hypot(xs["SABR"] - xs["SABL"], ys["SABR"] - ys["SABL"])
    top = np.hypot(xs["SATR"] - xs["SATL"], ys["SATR"] - ys["SATL"])
    centre = (xs["SABL"] + xs["SABR"]) / 2
    with np.errstate(invalid="ignore"):
        m = (likw >= 0.9) & (move <= 1.5) & (ruler > 22) & (ruler < 50) & (np.abs(top - ruler) <= 0.25 * ruler) & (np.abs(centre - mid) < 0.35 * ruler)
    return np.nan_to_num(m, nan=0).astype(bool)


def runs_in(mask, lo, hi):
    """maximal runs of rest frames in [lo, hi) (gaps up to GAP_MERGE merged), at least MIN_RUN long: list of (start, end) inclusive"""
    idx = np.flatnonzero(mask[lo:hi]) + lo
    out = []
    for t in idx:
        if out and t - out[-1][1] <= GAP_MERGE + 1:
            out[-1][1] = int(t)
        else:
            out.append([int(t), int(t)])
    return [(a, b) for a, b in out if b - a + 1 >= MIN_RUN]


def sample_run(run):
    a, b = run
    k = min(N_SAMPLE, max(1, (b - a) // MIN_SPACING))
    fr = np.unique(np.linspace(a + 2, b - 2, k).astype(int))
    return [int(f) for f in fr]


class VideoCtx:
    """everything needed for one video: pose (reader's loader), geometry (chain's), rest mask, reader model, frame-probability cache"""

    def __init__(self, rec, model):
        self.rec = rec
        self.video = rec["video"]
        self.df = TC.load_pose(rec["pose_path"])
        self.mid = TC.slit_mid_x(self.df)
        self.mask = rest_mask(self.df, self.mid)
        self.g = Geometry(EC.get_pose(self.video, rec["pose_path"]))
        self.model = model
        self.mp4 = run_env.video_path()
        self.cache_file = str(S.OUT / "_lp" / (self.video + ".npz"))
        self.lab = RC.label_table()
        self._events = None

    def events(self):
        if self._events is None:
            self._events = E.tray_change_events(self.g)
        return self._events

    def read_runs(self, runs):
        """read each run: dict(start, end, n_frames, read, margin, agree, decided, frames)"""
        plan = [sample_run(r) for r in runs]
        geo = {}
        for fl in plan:
            for f in fl:
                geo[f] = TC.frame_geometry(self.df, f)
        os.makedirs(str(S.OUT / "_lp"), exist_ok=True)
        cached = EN.lp_of_frames(self.video, self.rec["pose_path"], self.mp4, sorted(geo), geo, self.model, self.cache_file) if geo else {}
        out = []
        for (a, b), fl in zip(runs, plan):
            fl = [f for f in fl if f in cached]
            if len(fl):
                r = RC.read_segment(RC.evidence(np.array([cached[f] for f in fl]), self.lab))
            else:
                r = RC.read_segment(np.zeros((0, 20), np.float32))
            r.update(start=a, end=b, frames=fl)
            out.append(r)
        return out


def bracket(ctx, p, lo, hi, count_n=None):
    """Bracket for the tray change around the person's cut p, searched in [lo, hi]. ALL rest runs of the window are read; the bracket is the pair of
    ADJACENT readable runs whose numbers are n and n+1 (nearest to p; the person's frame only picks among pairs, it never decides which side a run is on).
    kind 'read both'; or 'count + read' (the left side unreadable, the chain's count says n, the first readable run after reads n+1).
    Returns dict(found, kind, reason, runs, a, b, width, nL, nR); a = last frame of the n run, b = first frame of the n+1 run."""
    runs = runs_in(ctx.mask, max(0, lo), min(len(ctx.mask), hi))
    reads = ctx.read_runs(runs) if runs else []
    res = dict(found=False, kind=None, reason="", runs=[dict(start=r["start"], end=r["end"], read=r["read"] if r["decided"] else None, margin=round(r["margin"], 1), n_frames=r["n_frames"]) for r in reads],
               a=None, b=None, width=None, nL=None, nR=None)
    if not reads:
        res["reason"] = "no rest run in the window (the tray is never at rest and centred with confident corners)"
        return res
    D = [r for r in reads if r["decided"]]
    pairs = [(D[i], D[i + 1]) for i in range(len(D) - 1) if D[i + 1]["read"] == D[i]["read"] + 1]

    def gap_dist(pr):
        x, y = pr[0]["end"], pr[1]["start"]
        return 0 if x <= p <= y else min(abs(p - x), abs(p - y))
    if pairs:
        L, Rr = min(pairs, key=gap_dist)
        res.update(found=True, kind="read both", a=L["end"], b=Rr["start"], width=Rr["start"] - L["end"], nL=L["read"], nR=Rr["read"])
        return res
    if count_n is not None:
        cands = [r for r in D if r["read"] == count_n + 1]
        cands.sort(key=lambda r: abs((r["start"] + r["end"]) / 2 - p))
        for Rr in cands:
            before = [r for r in reads if r["end"] < Rr["start"]]
            if before and not before[-1]["decided"]:
                res.update(found=True, kind="count + read", a=before[-1]["end"], b=Rr["start"], width=Rr["start"] - before[-1]["end"], nL=count_n, nR=Rr["read"])
                return res
    n_runs, n_dec = len(reads), len(D)
    if n_dec == 0:
        long_enough = sum(1 for r in reads if r["n_frames"] >= 3)
        res["reason"] = "no rest run can be read (%d runs; %d with 3 or more frames, so refused; %d too short)" % (n_runs, long_enough, n_runs - long_enough)
    elif n_dec == 1:
        side = "before" if (D[0]["start"] + D[0]["end"]) / 2 < p else "after"
        res["reason"] = "only one rest run can be read (%s the person's cut, reads %d) of %d runs" % (side, D[0]["read"], n_runs)
    elif all(r["read"] == D[0]["read"] for r in D):
        res["reason"] = "every readable rest run reads %d (no tray change between them)" % D[0]["read"]
    else:
        res["reason"] = "readable runs are not consecutive numbers (%s)" % ", ".join(str(r["read"]) for r in D[:6])
    return res


# ---------------------------------------------------------------------------------------------------------------------------------
# candidate moments inside a bracket (pose only)
# ---------------------------------------------------------------------------------------------------------------------------------

def right_edge(g):
    r = (g.xs["SABR"] + g.xs["SATR"]) / 2
    r[~(np.isfinite(g.xs["SABR"]) & np.isfinite(g.xs["SATR"]))] = np.nan
    return r


def crossings(sig, a, b):
    """(leftward, rightward) crossing frames of the slit middle by signal sig inside (a, b], between two present frames"""
    L, Rr = [], []
    for t in range(max(1, a + 1), min(len(sig) - 1, b) + 1):
        x0, x1 = sig[t - 1], sig[t]
        if np.isfinite(x0) and np.isfinite(x1):
            if x0 > 0 >= x1:
                L.append(t)
            elif x0 <= 0 < x1:
                Rr.append(t)
    return L, Rr


def candidates(ctx, a, b, p):
    """candidate moments and the four simple rules inside [a, b]; every frame is also given as distance from the person's cut p"""
    g = ctx.g
    e = g.edge
    r = right_edge(g)
    R = g.ruler
    out = dict(a=a, b=b)
    Lc, Rc = crossings(e, a, b)
    Lr, Rr_ = crossings(r, a, b)
    out["left_crossings"], out["right_crossings"] = Lc, Rc
    out["right_edge_left_crossings"], out["right_edge_right_crossings"] = Lr, Rr_
    jumps = [j for j in E.find_jumps(g) if a - 10 <= j["s"] <= b + 10]
    out["jumps"] = [j["s"] for j in jumps]
    rules = {}
    rules["first_leftward_pass"] = Lc[0] if Lc else None
    last = None
    for j in reversed(Lc):
        seg = e[j + 1:b + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 5 and np.all(seg <= 0.05 * R):
            last = j
            break
    rules["last_leftward_pass_then_stays_left"] = last
    # the border: right edge of the outgoing area before the first left-edge jump, left edge from the landing of the last jump on
    Bs = np.full(len(e), np.nan)
    if jumps:
        s1 = jumps[0]["s"]
        u = [B.jump_frame(g, "SABR", s1), B.jump_frame(g, "SATR", s1)]
        u = [x for x in u if x is not None]
        uj = min(u) if u else s1 - 2
        for t in range(a, min(b, uj - 1) + 1):
            Bs[t] = r[t]
        sl = jumps[-1]["s"]
        land = B.left_after(g, sl)
        t0 = land[0] if land else sl + 1
        for t in range(t0, b + 1):
            Bs[t] = e[t]
    else:
        for t in range(a, b + 1):
            Bs[t] = e[t]
    if np.isfinite(Bs[a:b + 1]).any():
        rules["nearest_the_middle"] = int(a + np.nanargmin(np.abs(Bs[a:b + 1])))
    else:
        rules["nearest_the_middle"] = None
    first_land = B.left_after(g, jumps[0]["s"]) if jumps else None
    last_land = B.left_after(g, jumps[-1]["s"]) if jumps else None
    rules["landing_first_jump"] = int(first_land[0]) if first_land else None
    rules["landing_last_jump"] = int(last_land[0]) if last_land else None
    out["rules"] = rules
    out["dist"] = {k: (None if v is None else int(v - p)) for k, v in rules.items()}
    out["n_candidates"] = dict(left=len(Lc), right=len(Rc), jumps=len(jumps))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# why step 1 and step 3 did not act (diagnostics only)
# ---------------------------------------------------------------------------------------------------------------------------------

LANDED_GUARDS = ["not a real new area: tray not left of the middle before the jump (pre_far)", "not a real new area: left edge had not slid left before (before_r)",
                 "not a real new area: jump not 0.5-1.3 ruler", "jump smaller than 0.68 ruler", "landing level above the middle", "lost left-edge frames around the jump",
                 "left edge rises above the middle again within 60 frames", "left edge does not get 0.2 ruler left of the middle within 40 frames",
                 "right corners not tracked before the jump", "left corners not tracked after the jump", "border not right of the middle before and at/left of it after"]


def landed_guards(g, ev, d):
    """the conditions of check 5 (step 3) that fail, in the order the check tests them (names from LANDED_GUARDS); [] = the check would place it"""
    fail = []
    pf = d["pre_far_r"]
    if pf is None or pf > Q.MIN_PRE_FAR:
        fail.append(LANDED_GUARDS[0])
    if ev["before_r"] > Q.MAX_BEFORE:
        fail.append(LANDED_GUARDS[1])
    if not (Q.SIZE_LO <= ev["size_r"] <= Q.SIZE_HI):
        fail.append(LANDED_GUARDS[2])
    if ev["size_r"] < 0.68:
        fail.append(LANDED_GUARDS[3])
    if ev["after_r"] > 0:
        fail.append(LANDED_GUARDS[4])
    if ev["pass_lost_frac_wide"] > 0:
        fail.append(LANDED_GUARDS[5])
    if ev["post_max_r"] is None or ev["post_max_r"] > 0.05:
        fail.append(LANDED_GUARDS[6])
    lg = Q.linger(g, ev["s"] + 1)
    if lg is None or lg > Q.LINGER_MAX:
        fail.append(LANDED_GUARDS[7])
    pre = B.right_before(g, ev["s"])
    post = B.left_after(g, ev["s"])
    if pre is None:
        fail.append(LANDED_GUARDS[8])
    if post is None:
        fail.append(LANDED_GUARDS[9])
    if pre is not None and post is not None and not (pre[1] > 0 and post[1] <= 0):
        fail.append(LANDED_GUARDS[10])
    return fail


def no_event_reason(ctx, p):
    """why the chain saw no tray change near the person's cut p (no unresolved event, nothing placed): the first of these that holds"""
    g = ctx.g
    R = g.ruler
    lo, hi = max(0, p - 300), min(g.n, p + 300)
    e = g.edge[lo:hi]
    valid = float(np.mean(np.isfinite(e)))
    if valid < 0.5:
        return "left corners not tracked near the person's cut (%.0f%% of the frames within 300)" % (100 * valid)
    es = e[np.isfinite(e)]
    # a smaller jump than the finder's 0.5 ruler (the finder's own measure: median of 7 frames ending 3 before vs 7 frames starting 3 after)
    near = [j for j in E.find_jumps(g, 0.25) if lo <= j["s"] <= hi]
    if near:
        j = max(near, key=lambda x: x["size_r"])
        return "the finder measures a jump of %.2f ruler at frame %d (it keeps 0.5 and more)" % (j["size_r"], j["s"])
    r = right_edge(g)
    rr = r[lo:hi]
    rj = 0.0
    for t in range(max(3, lo), min(g.n - 4, hi)):
        a, b = r[t - 1], r[t + 2]
        if np.isfinite(a) and np.isfinite(b):
            rj = max(rj, (b - a) / R)
    if rj >= 0.7:
        return "the right corners jump (%.2f ruler) but the left edge does not" % rj
    rng = float(np.nanmax(e) - np.nanmin(e)) / R if es.size else 0.0
    if rng < 0.25:
        return "the left edge does not move at all within 300 frames (range %.2f ruler)" % rng
    return "the left edge moves (range %.2f ruler) but with no jump of a scoring area and no jump the finder keeps" % rng

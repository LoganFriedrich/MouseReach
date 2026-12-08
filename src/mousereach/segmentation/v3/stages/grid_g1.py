"""grid backbone, STAGE 2 (g1): the grid ALONE labels frames and places cuts. No pose corner, no chain.

Per frame the exposed area is the integer nearest the position P = m + 0.5 - X (grid_track / grid_numbers). Boundary n | n+1 is the line P = n + 0.5; CUT j (j = 0..20) is the FIRST frame the position
crosses P = j + 0.5 upward (cut 0: the leading edge of area 1; cut 20: the trailing edge of area 20). The crossing frame is interpolated between the two tracked samples on either side.
A crossing is SEEN (and may be a cut) only when both bracketing samples belong to one decided track, lie at most GAP_MAX frames apart, and the grid has a tooth detection near the slit middle at
both (grid fit near_d <= SUPPORT_P cells). A crossing inside an unseen gap, or one with no detection near the middle, is not seen and is not a cut; the boundary then has no cut and the segments
it bounds go to a person. Later re-crossings do not move a cut (first-crossing-is-the-cut). Nothing uses equal spacing or the order of the cuts to place one.
A video whose labels are not one monotone run (the first crossings not in order, or a fair presentation of an area after a fair presentation of a larger one) goes to a person entire.
Fair presentation: a settled rest whose position is within T_FAIR of its area's centre after the video's own trend (fitted on its rests of areas 2-14, carried on) is removed.

Number check (the step after the cuts): inside each g1 segment the still frames the number vote read (grid_numbers, the reader's own argmax per frame, frame margin >= 8) must name the segment's
area: 'agree' = at least one decisive read and none disagrees; 'disagree' = more disagree than agree; otherwise 'cannot read'. (The grid's offset was voted from the same reads over the whole track, so
this is a check of consistency inside the track, not an independent second reading.)

Writes (grid_backbone\\) per_segment_g1.csv in the layout of the other versions' tables, crossings_g1.csv (every upward crossing of every boundary, seen or not) and gate_g1.txt.
Arguments (read from sys.argv by the runner): [--limit N]
"""
import collections
import csv
import sys

import numpy as np

from . import edgesteps_common as S
from . import grid_run as GR
from . import grid_stage1 as G1
from . import seg_report_steps as SR

SR.COUNT_OVERRIDES_VERSIONS.update(["v33a", "v33b", "v33c", "v34a", "v36b", "v36c", "v36f", "v39b", "v40b", "v41a", "g1", "v45a"])
SR.TAIL_COUNT_VERSIONS.update(["v41a", "g1", "v45a"])
if "45_" not in SR.PASSAGE_CHECKS:
    SR.PASSAGE_CHECKS = SR.PASSAGE_CHECKS + ("45_",)
SR.STEP_NAME[45] = "grid first crossing"

OUT = GR.OUT
GAP_MAX = 12            # frames between the two samples that bracket a crossing
SUPPORT_P = 0.35        # a detection (tooth of the fit) within this many cells of the slit middle at both bracketing samples
T_FAIR = 0.22           # cells: the measured spread (95th percentile of |position - the video's trend|, stage 1)
MIN_FAIR = 15          # samples (30 frames) of a fair presentation of its own area that a decided segment must contain (cuts-fall-between-fair-presentations: no fair period, to a person)
EDGE_N = 15             # samples (30 frames): a crossing needs this many tracked samples of its own track on both sides (round 7)
EDGE_CLEAR = 0.15       # cells: a track must start at least this far below the boundary (end this far above) for a crossing near its start (end) to count
JIT_BAND = 0.08         # cells around the boundary
JIT_ARRIVE = 0.15       # cells below the boundary that a clean arrival starts from
DEPART_FRAMES = 60      # frames after the crossing within which a clean departure must appear
ARRIVE_FRAMES = 24      # frames before the stretch within which that sample must lie
JIT_FRAMES = 30         # a stretch this long inside the band is a wall parked on the middle: its first crossing is not a dated event
FAR = 30                # frames
HYST = 0.10             # a boundary is re-armed after the position falls this far below it
CHECK = "45_grid_first_crossing"
UNSEEN = ("calib", "test")


class GridSeries:
    """position, crossings and fair stretches of one video"""

    def __init__(self, vv, support_p=None, need_strict=False, min_teeth=0, both_sides=False, count_low=False, extra=None, checks=False, veto=None):
        """checks: the round-7 rules on what a SEEN crossing is (all off by default, so versions up to v49 reproduce): a boundary is armed only by a sample of the same track at least HYST
        below it (nothing carries across a track change); not within EDGE_N samples of the start or end of its track; not inside a stretch of at least JIT_FRAMES frames within JIT_BAND
        of the boundary (the wall parked on the middle); not when a fair presentation of the area before it follows the first passage (first_cuts). veto: object with
        crossing(gs, a, b, j, frame) -> reason or '' (pose-based checks, grid_checks)."""
        self.extra = extra
        self.checks = checks
        self.veto = veto
        self.both_sides = both_sides
        self.count_low = count_low
        self.support_p = SUPPORT_P if support_p is None else support_p
        self.need_strict = need_strict
        self.min_teeth = min_teeth
        self.vv = vv
        f = vv.f
        self.f = f
        m = np.array([vv.m.get(t, np.nan) if t >= 0 else np.nan for t in vv.tr], float)
        self.P = np.where(np.isfinite(vv.X), m + 0.5 - vv.X, np.nan)
        self.track = vv.tr
        self.near = vv.z["near_d"].astype(float) / vv.pitch if "near_d" in vv.z else np.full(len(f), np.nan)
        self.seen = np.asarray(vv.z["seen"], bool)
        self.nteeth = vv.z["n_left"].astype(float) + vv.z["n_right"].astype(float) + (vv.z["n_low"].astype(float) if count_low else 0.0)
        self.nl = vv.z["n_left"].astype(float)
        self.nr = vv.z["n_right"].astype(float)
        self.crossings = self._crossings()
        self._trend()
        self.fair = self._fair()

    def _crossings(self):
        """every upward crossing of every boundary b = j + 0.5, j = 0..20: dict(j, frame, seen, why)"""
        f, P, tr, near = self.f, self.P, self.track, self.near
        idx = np.flatnonzero(np.isfinite(P))
        out = []
        armed = {j: not self.checks for j in range(21)}
        if self.checks:
            # position of every sample within its track (samples with a position), for the edge rule
            rank = {}
            cnt = collections.Counter(tr[idx])
            seq = collections.Counter()
            self._tfirst, self._tlast = {}, {}
            for i in idx:
                rank[i] = (seq[tr[i]], cnt[tr[i]] - 1 - seq[tr[i]])
                seq[tr[i]] += 1
                self._tfirst.setdefault(tr[i], P[i])
                self._tlast[tr[i]] = P[i]
            if idx.size:
                for j in range(21):
                    if P[idx[0]] < j + 0.5 - HYST:
                        armed[j] = True
        for a, b in zip(idx[:-1], idx[1:]):
            pa, pb = P[a], P[b]
            same = tr[a] == tr[b]
            if self.checks and not same:
                armed = {j: P[b] < j + 0.5 - HYST for j in range(21)}
            if pa < pb:
                for j in range(21):
                    bj = j + 0.5
                    if pa < bj <= pb and armed[j] and same:
                        g = f[b] - f[a]
                        fc = int(round(f[a] + (bj - pa) / (pb - pa) * g))
                        why = ""
                        if g > GAP_MAX:
                            why = "gap of %d frames at the crossing" % g
                        elif not (near[a] <= self.support_p and near[b] <= self.support_p):
                            why = "no detection near the middle (%.2f, %.2f cell)" % (near[a], near[b])
                        elif self.need_strict and not (self.seen[a] and self.seen[b]):
                            why = "bracketing frames are not clear fits"
                        elif self.both_sides and not (self.nl[a] >= 1 and self.nr[a] >= 1 and self.nl[b] >= 1 and self.nr[b] >= 1):
                            why = "walls not detected on both sides of the middle"
                        elif self.nteeth[a] < self.min_teeth or self.nteeth[b] < self.min_teeth:
                            why = "fewer than %d teeth at the crossing" % self.min_teeth
                        if why and self.extra is not None and (why.startswith("no detection near") or why.startswith("fewer than")) and g <= GAP_MAX and self.extra.check(self, a, b, j):
                            why = ""
                        rules = {}
                        if self.checks:
                            rules = self._edge_rules(a, b, j, rank)
                            if self.veto is not None:
                                rules.update(self.veto.rules(self, a, b, j, fc))
                            if not why and rules:
                                why = next(iter(rules.values()))
                        out.append(dict(j=j, frame=fc, seen=(why == ""), why=why, rules=rules))
                        armed[j] = False
            for j in range(21):
                if P[b] < j + 0.5 - HYST:
                    armed[j] = True
        # a boundary already passed when the first track of the video starts, or passed between two tracks, has no seen crossing: noted by the cut table
        return out

    def fair_conflict(self, j, frame):
        """'' or the reason: a fair presentation (at least MIN_FAIR samples) of area j, the area BEFORE boundary j + 0.5, after a first passage at `frame` (a slip back)"""
        if not 1 <= j <= 20:
            return ""
        i0 = np.searchsorted(self.f, frame)
        n_fair = int((self.fair[i0:] & (np.round(self.P[i0:]) == j)).sum())
        return "a fair presentation of area %d (%d samples) follows the first passage" % (j, n_fair) if n_fair >= MIN_FAIR else ""

    def _edge_rules(self, a, b, j, rank):
        """the edge and jitter rules of a crossing between samples a and b of one track: dict rule -> reason of the rules it fails (empty when it passes)"""
        rules = {}
        bj0 = j + 0.5
        # a track that starts within EDGE_CLEAR cell of the boundary (or ends within it) has not been SEEN to cross; one that starts clearly below it and rises through it with support has
        if (rank[a][0] + 1 < EDGE_N and self._tfirst[self.track[a]] > bj0 - EDGE_CLEAR) or (rank[b][1] + 1 < EDGE_N and self._tlast[self.track[b]] < bj0 + EDGE_CLEAR):
            rules["edge"] = "within %d samples of the start or end of its track, which begins (ends) at the boundary" % EDGE_N
        f, P, tr = self.f, self.P, self.track
        bj = j + 0.5
        inb = lambda i: abs(P[i] - bj) <= JIT_BAND
        lo, hi = a, b
        if inb(a):
            while lo - 1 >= 0 and tr[lo - 1] == tr[a] and np.isfinite(P[lo - 1]) and f[lo] - f[lo - 1] <= GAP_MAX and inb(lo - 1):
                lo -= 1
        else:
            lo = None
        if inb(b):
            while hi + 1 < len(f) and tr[hi + 1] == tr[b] and np.isfinite(P[hi + 1]) and f[hi + 1] - f[hi] <= GAP_MAX and inb(hi + 1):
                hi += 1
        else:
            hi = None
        # only a crossing INSIDE the stretch is jitter (both bracketing samples in the band): a clean approach to the boundary, or a clean departure from a park next to it, is dated by the move
        span = f[hi] - f[lo] if (lo is not None and hi is not None) else 0
        if span >= JIT_FRAMES:
            # a clean ARRIVAL (a sample of the same track at least JIT_ARRIVE cell below the boundary within ARRIVE_FRAMES before the stretch begins: the wall came up to the middle in a move and stopped
            # there) dates the crossing by the move; no arrival (the track starts in the stretch, or the position crept or wobbled into it) leaves the first crossing undated
            i = lo - 1
            while i >= 0 and tr[i] == tr[a] and f[lo] - f[i] <= ARRIVE_FRAMES:
                if np.isfinite(P[i]) and P[i] <= bj - JIT_ARRIVE:
                    span = 0
                    break
                i -= 1
        if span >= JIT_FRAMES:
            # a clean DEPARTURE (a sample of the same track at least JIT_ARRIVE cell above the boundary within DEPART_FRAMES after the crossing: the tray left in a move that follows) dates it too
            i = b + 1
            while i < len(f) and tr[i] == tr[b] and f[i] - f[b] <= DEPART_FRAMES:
                if np.isfinite(P[i]) and P[i] >= bj + JIT_ARRIVE:
                    span = 0
                    break
                i += 1
        if span >= JIT_FRAMES:
            rules["jitter"] = "the position stays within %.2f cell of the boundary for %d frames (wall parked on the middle)" % (JIT_BAND, span)
        return rules

    def _trend(self):
        """the video's own trend of the centre offset c = P - area over its rests of areas 2..14 (median slope), None when fewer than 6 such rests"""
        vv = self.vv
        pts = []
        for r in vv.rests:
            m = vv.m.get(r["track"])
            if m is None:
                continue
            P = m + 0.5 - r["x"]
            a = int(np.round(P))
            if 2 <= a <= 14:
                pts.append((a, P - a))
        self.trend = None
        if len(pts) >= 6:
            ks = np.array([p[0] for p in pts], float)
            cs = np.array([p[1] for p in pts], float)
            sl = [(cs[j] - cs[i]) / (ks[j] - ks[i]) for i in range(len(ks)) for j in range(i + 1, len(ks)) if ks[j] != ks[i]]
            slope = float(np.median(sl)) if sl else 0.0
            self.trend = (float(np.median(cs - slope * ks)), slope)

    def centre(self, a):
        return 0.0 if self.trend is None else self.trend[0] + self.trend[1] * a

    def _fair(self):
        """per sample: True when the position is within T_FAIR of an area centre (after the trend), areas 1..20"""
        P = self.P
        a = np.round(P)
        ok = np.isfinite(P) & (a >= 1) & (a <= 20)
        c = np.array([self.centre(x) if o else 0.0 for x, o in zip(a, ok)])
        return ok & (np.abs(P - a - c) <= T_FAIR)

    def fair_between(self, f0, f1):
        """(n fair samples, n unknown samples) strictly between two frames"""
        lo, hi = min(f0, f1), max(f0, f1)
        i0, i1 = np.searchsorted(self.f, lo), np.searchsorted(self.f, hi)
        seg = slice(i0, i1)
        return int(self.fair[seg].sum()), int((~np.isfinite(self.P[seg])).sum())

    def fair_area(self, a, b, k):
        """number of samples strictly inside frames (a, b) that present area k fairly"""
        i0, i1 = np.searchsorted(self.f, a), np.searchsorted(self.f, b)
        seg = slice(i0, i1)
        return int((self.fair[seg] & (np.round(self.P[seg]) == k)).sum())

    def first_cuts(self):
        """cut j -> dict(frame, seen, why) of the FIRST upward crossing of boundary j + 0.5 (seen or not); None when the position never crossed it"""
        res = {}
        for c in sorted(self.crossings, key=lambda c: c["frame"]):
            if c["j"] not in res:
                res[c["j"]] = c
        if self.checks:
            # first-crossing against fair-presentation: a fair presentation of the area BEFORE the boundary after its first passage (a slip back) keeps the cut with a person
            for j, c in list(res.items()):
                if c["seen"]:
                    why = self.fair_conflict(j, c["frame"])
                    if why:
                        res[j] = dict(c, seen=False, why=why)
        return res

    def non_monotone(self, cuts):
        """reasons the labels are not one monotone run"""
        why = []
        seen = [(j, c["frame"]) for j, c in sorted(cuts.items()) if c["seen"]]
        for (j0, f0), (j1, f1) in zip(seen[:-1], seen[1:]):
            if f1 <= f0:
                why.append("first crossings of boundaries %d and %d are out of order" % (j0, j1))
        vv = self.vv
        seq = []
        for r in vv.rests:
            m = vv.m.get(r["track"])
            if m is None:
                continue
            P = m + 0.5 - r["x"]
            a = int(np.round(P))
            if 1 <= a <= 20 and abs(P - a - self.centre(a)) <= T_FAIR:
                seq.append((r["s"], a))
        seq.sort()
        top = 0
        for s, a in seq:
            if a < top:
                why.append("a fair presentation of area %d at frame %d after area %d" % (a, s, top))
                break
            top = max(top, a)
        return why


def reads_in(vv, a, b):
    """decisive per-frame reads (the reader's argmax, frame margin >= 8) in frames (a, b): list of area numbers"""
    nf = vv.num_npz
    if nf is None:
        return []
    out = []
    for fr, ev in zip(nf["f"], nf["ev"]):
        if a < fr < b:
            o = np.argsort(-ev)
            if ev[o[0]] - ev[o[1]] >= 8.0:        # frame margin of 8 log units, the reader's threshold
                out.append(int(o[0]) + 1)
    return out


def number_check(vv, a, b, k):
    r = reads_in(vv, a + 30, b - 30)
    agree = sum(1 for x in r if x == k)
    other = [x for x in r if x != k]
    if agree >= 1 and not other:
        return "agree", k
    if other and len(other) > agree:
        return "disagree", collections.Counter(other).most_common(1)[0][0]
    return "cannot read", ""


def attach_numbers(vv, out_dir=OUT):
    p = out_dir / "_numbers" / (vv.video + ".npz")
    vv.num_npz = dict(np.load(p)) if p.exists() else None


def person_vs_crossings(j, pcut, crossings):
    """where the person's cut j lies among the crossings of boundary j: 'first', 'later' (nearest a later crossing), 'before the first', 'no crossing'"""
    cs = sorted(c["frame"] for c in crossings if c["j"] == j)
    if not cs:
        return "no crossing"
    d = [abs(c - pcut) for c in cs]
    n = int(np.argmin(d))
    if pcut < cs[0] - FAR:
        return "before the first"
    return "first" if n == 0 else "later"



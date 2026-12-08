"""Step 9: read the tray number from the tray's own position in a still stretch (development only; read-only on lab data).

The reader (tray_number_*.py: model, evidence, thresholds margin 8 / 60 percent agreement / at least 3 frames) is unchanged. What changes is where the crop is
placed and which frames are read. The old choice takes frames at least 150 from either cut at which all four corner points are confident (0.9+), at rest over 5
frames and centred, and places the crop from each frame's own corner points. Where the tray is parked and the tracker flips between the old and the new
area, or the stretch is short or flickery, no frame qualifies.

The general statement: where the tray is still, the picture of the tray does not depend on which area the tracker is labelling. So
  1. STILL stretches are found from the PICTURE (mean absolute difference of the tray band between a frame and the frame LAG earlier is small), not from the
     corner points;
  2. in a still run the crop is placed from the median position of the corner points over the frames in the MAJORITY labelling state (the corner states are
     clustered; the larger cluster must hold at least MIN_SHARE of the confident frames);
  3. the number is read on several frames of that run under that one crop (the frames themselves are not required to have confident corner points).
Guards (a crop that fails any of them is not used; nothing shifts the crop to rescue it): the median corner points must be a proper rectangle of the usual
size, the area must be centred on the slit middle within the reader's own centring limit (0.35 ruler), the ruler must be within RULER_TOL of the video's own
typical ruler, and the majority-state corners must be stable over the run.
One read per still run; the runs of a stretch are never pooled. A stretch gets a number only if every run that gives a decision gives the same number.

All constants are fixed here, before anything was scored against a label.
"""
from .. import run_env
import os

import cv2
import numpy as np

from . import tray_number_common as TC
from ..apparatus import SCORING_AREA_CORNERS

# ---- constants (fixed before scoring) --------------------------------------------------------------------------------------------------------------------
M_CUT = 30            # frames kept clear of either cut of the stretch (the tray is still sliding in or out just after / before a cut)
LAG = 6               # picture difference between frame t and frame t - LAG (60 fps recordings repeat every other frame)
T_CAP, T_FLOOR, T_MULT = 1.5, 0.3, 3.0   # still when D <= clip(T_MULT x 25th percentile of the video's own D, T_FLOOR, T_CAP)
MIN_RUN = 30          # frames of a still run
GAP = 6               # frames of motion inside a run that are bridged (as the rest runs of the bracket finder)
CONF = 0.9            # likelihood of a corner point that counts as confident
CLUSTER = 2.5         # px: corner states are told apart by SABL_x / SABR_x, a state is a cluster of this half-width
MIN_MAJ = 15          # confident frames in the majority state
MIN_SHARE = 0.6       # share of the confident frames of the run that the majority state must hold
MAX_SPREAD = 3.0      # px, 5th to 95th percentile of SABL_x over the majority-state frames
RULER_TOL = 0.12      # |ruler - the video's typical ruler| / typical ruler
SIDE_LO, SIDE_HI = 1.3, 1.8        # side length of the area / ruler (genuine rest frames: 1.40 to 1.71)
SIDE_DIFF, TILT, TILT_DIFF, BOT_TILT = 0.15, 8.0, 8.0, 6.0   # parallel sides, in degrees (genuine rest frames: under 4.4 and 3.2)
N_READ, MIN_SPACING = 6, 5          # frames read per run, at least this far apart
MAX_RUNS = 4          # a stretch is read on at most this many still runs (the longest); the others are left unread
CENTRE_LIMIT = 0.35   # ruler, the reader's own limit (tray_number_common.usable)

STEP9 = os.path.join(str(run_env.steps_dir()), "_step9")
PARTS4 = SCORING_AREA_CORNERS


# ---- the video's own context ------------------------------------------------------------------------------------------------------------------------------

class Ctx:
    """pose, slit middle, the video's typical ruler and the tray band (image coordinates), for one video"""

    def __init__(self, rec):
        from . import nextsteps_lib as NL
        self.video = rec["video"]
        self.pose_path = rec["pose_path"]
        self.mp4 = run_env.video_path()
        self.df = TC.load_pose(self.pose_path)
        self.n = len(self.df)
        self.mid = TC.slit_mid_x(self.df)
        mask = NL.rest_mask(self.df, self.mid)
        idx = np.flatnonzero(mask)
        if len(idx) < 50:
            idx = np.arange(self.n)
        bl = self.df[["SABL_x", "SABL_y"]].to_numpy()[idx]
        br = self.df[["SABR_x", "SABR_y"]].to_numpy()[idx]
        self.R = float(np.median(np.hypot(*(br - bl).T)))
        self.ybot = float(np.median((bl[:, 1] + br[:, 1]) / 2))
        # the tray band of the reader's crop in image coordinates: x from the slit middle -1.2 to +8.4 ruler, y from 1 ruler above the area's bottom edge to 0.15 below
        self.roi = (int(self.mid - 1.2 * self.R), int(self.mid + 8.4 * self.R), int(self.ybot - 1.0 * self.R), int(self.ybot + 0.15 * self.R))
        self._D = None

    # ---- the picture signal ----
    def picture_diff(self, cache=True):
        """D[t] = mean absolute difference of the tray band (half resolution) between frame t and frame t - LAG; nan where not available"""
        if self._D is not None:
            return self._D
        path = os.path.join(STEP9, "D", self.video + ".npz")
        if cache and os.path.exists(path):
            z = np.load(path)
            if len(z["D"]) == self.n and tuple(z["roi"]) == self.roi:
                self._D = z["D"]
                return self._D
        x0, x1, y0, y1 = self.roi
        x0, y0 = max(0, x0), max(0, y0)
        cap = cv2.VideoCapture(self.mp4)
        D = np.full(self.n, np.nan, np.float32)
        ring = []
        for t in range(self.n):
            ok, im = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            ring.append(g)
            if len(ring) > LAG + 1:
                ring.pop(0)
            if len(ring) == LAG + 1:
                D[t] = cv2.absdiff(ring[-1], ring[0]).mean()
        cap.release()
        if cache:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".%d.tmp.npz" % os.getpid()
            np.savez_compressed(tmp, D=D, roi=np.array(self.roi))
            os.replace(tmp, path)
        self._D = D
        return D

    def threshold(self):
        D = self.picture_diff()
        ok = D[np.isfinite(D)]
        if not len(ok):
            return T_FLOOR
        return float(min(T_CAP, max(T_FLOOR, T_MULT * np.percentile(ok, 25))))

    # ---- still runs ----
    def still_runs(self, lo, hi):
        """maximal runs of still frames in [lo, hi) (gaps up to GAP bridged), at least MIN_RUN long: list of (start, end) inclusive"""
        D = self.picture_diff()
        thr = self.threshold()
        lo, hi = max(lo, 0), min(hi, self.n)
        if hi <= lo:
            return []
        s = np.isfinite(D[lo:hi]) & (D[lo:hi] <= thr)
        idx = np.flatnonzero(s) + lo
        out = []
        for t in idx:
            if out and t - out[-1][1] <= GAP + 1:
                out[-1][1] = int(t)
            else:
                out.append([int(t), int(t)])
        return [(a, b) for a, b in out if b - a + 1 >= MIN_RUN]

    # ---- crop placement from the majority state ----
    def run_geometry(self, s, e):
        """-> (G or None, info). G = dict(SABL, SABR, SATL, SATR) medians over the majority-state frames, only if every guard holds."""
        w = self.df.iloc[s:e + 1]
        lik = np.min(np.stack([w[p + "_likelihood"].to_numpy() for p in PARTS4]), axis=0)
        conf = lik >= CONF
        info = dict(start=s, end=e, n_conf=int(conf.sum()), n_maj=0, share=0.0, why="")
        if conf.sum() < MIN_MAJ:
            info["why"] = "too few confident corner frames"
            return None, info
        xl = w["SABL_x"].to_numpy()[conf]
        xr = w["SABR_x"].to_numpy()[conf]
        order = np.sort(xl)
        cnt = np.searchsorted(order, order + CLUSTER, "right") - np.searchsorted(order, order - CLUSTER, "left")
        c = order[int(np.argmax(cnt))]
        m1 = np.abs(xl - c) <= CLUSTER
        c = float(np.median(xl[m1]))
        m1 = np.abs(xl - c) <= CLUSTER
        cr = float(np.median(xr[m1]))
        m2 = m1 & (np.abs(xr - cr) <= CLUSTER)
        n_maj = int(m2.sum())
        info.update(n_maj=n_maj, share=round(n_maj / int(conf.sum()), 3))
        if n_maj < MIN_MAJ:
            info["why"] = "majority state holds fewer than %d frames" % MIN_MAJ
            return None, info
        if n_maj / int(conf.sum()) < MIN_SHARE:
            info["why"] = "no majority state (share %.2f)" % (n_maj / int(conf.sum()))
            return None, info
        xs = xl[m2]
        if float(np.percentile(xs, 95) - np.percentile(xs, 5)) > MAX_SPREAD:
            info["why"] = "majority-state corner points drift"
            return None, info
        G = {}
        for p in PARTS4:
            G[p] = np.array([np.median(w[p + "_x"].to_numpy()[conf][m2]), np.median(w[p + "_y"].to_numpy()[conf][m2])], np.float32)
        why = self.guard(G)
        if why:
            info["why"] = why
            return None, info
        return G, info

    def guard(self, G):
        """'' when the geometry may place a crop, else the reason it may not"""
        bl, br, tl, tr = G["SABL"], G["SABR"], G["SATL"], G["SATR"]
        R = float(np.linalg.norm(br - bl))
        top = float(np.linalg.norm(tr - tl))
        if not (22 < R < 50):
            return "ruler %.1f out of range" % R
        if abs(top - R) > 0.25 * R:
            return "top edge %.2f ruler" % (top / R)
        if abs(R - self.R) > RULER_TOL * self.R:
            return "ruler %.1f against the video's typical %.1f" % (R, self.R)
        lv, rv = tl - bl, tr - br
        ll, rl = float(np.linalg.norm(lv)), float(np.linalg.norm(rv))
        if not (SIDE_LO * R <= ll <= SIDE_HI * R and SIDE_LO * R <= rl <= SIDE_HI * R):
            return "side lengths %.2f / %.2f ruler" % (ll / R, rl / R)
        if abs(ll - rl) / max(ll, rl) > SIDE_DIFF:
            return "sides differ by %.2f" % (abs(ll - rl) / max(ll, rl))
        tilt = lambda v: float(np.degrees(np.arctan2(v[0], -v[1])))
        if abs(tilt(lv)) > TILT or abs(tilt(rv)) > TILT or abs(tilt(lv) - tilt(rv)) > TILT_DIFF:
            return "sides tilted %.1f / %.1f degrees" % (tilt(lv), tilt(rv))
        d = br - bl
        if abs(float(np.degrees(np.arctan2(d[1], d[0])))) > BOT_TILT:
            return "bottom edge tilted"
        centre = (bl[0] + br[0]) / 2
        if abs(centre - self.mid) >= CENTRE_LIMIT * R:
            return "off-centre by %.2f ruler" % ((centre - self.mid) / R)
        return ""

    # ---- frames and reading ----
    @staticmethod
    def frames_of(s, e):
        k = min(N_READ, max(1, (e - s) // MIN_SPACING))
        return [int(f) for f in np.unique(np.linspace(s + 2, e - 2, k).astype(int))]

    def plan(self, a, b):
        """still runs of the stretch [a, b] with a usable crop: list of dict(start, end, G, frames, info); and the refused runs' infos"""
        used, refused = [], []
        for s, e in self.still_runs(a + M_CUT, b - M_CUT):
            G, info = self.run_geometry(s, e)
            if G is None:
                refused.append(info)
            else:
                used.append(dict(start=s, end=e, G=G, frames=self.frames_of(s, e), info=info))
        if len(used) > MAX_RUNS:
            used = sorted(sorted(used, key=lambda r: r["start"] - r["end"])[:MAX_RUNS], key=lambda r: r["start"])
        return used, refused


def log_probs(ctx, jobs, model):
    """jobs: list of (frame, G). -> log-probabilities (n, 7, 21), the frames cropped with the given geometry (no cache: a crop placed from the median
    geometry differs from the per-frame crop the _lp cache holds for the same frame number)"""
    import torch
    from . import tray_number_train as T
    from . import tray_number_reality_check as RC
    torch.set_num_threads(2)
    order = sorted(range(len(jobs)), key=lambda i: jobs[i][0])
    cap = cv2.VideoCapture(ctx.mp4)
    strips = [None] * len(jobs)
    for i in order:
        f, G = jobs[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        strips[i] = TC.crop(im, G) if ok else np.zeros((TC.CROP_H, TC.CROP_W), np.uint8)
    cap.release()
    if not strips:
        return np.zeros((0, RC.N_CELLS, 21), np.float32), []
    S = np.array(strips, np.uint8).reshape(-1, TC.CROP_H, TC.CROP_W)
    with torch.no_grad():
        x = torch.from_numpy(T.cells_of(S).reshape(-1, 1, TC.CROP_H, T.CELL_W))
        lp = torch.log_softmax(RC.net_of(model)(x), 1).numpy().reshape(len(S), RC.N_CELLS, 21)
    return lp.astype(np.float32), S


def read_stretch(ctx, a, b, model, keep_strips=False):
    """step-9 reading of the stretch [a, b]: dict(read, margin, agree, decided, n_frames, frames, runs, refused, note)"""
    from . import tray_number_reality_check as RC
    used, refused = ctx.plan(a, b)
    out = dict(read=0, margin=0.0, agree=0.0, decided=False, n_frames=0, frames=[], runs=[], refused=refused, note="")
    if not used:
        out["note"] = "no still run with a usable crop" + (" (%d refused: %s)" % (len(refused), refused[0]["why"]) if refused else "")
        return out
    jobs = [(f, r["G"]) for r in used for f in r["frames"]]
    lp, S = log_probs(ctx, jobs, model)
    lab = RC.label_table()
    ev = RC.evidence(lp, lab)
    i = 0
    for r in used:
        n = len(r["frames"])
        rd = RC.read_segment(ev[i:i + n])
        rr = dict(start=r["start"], end=r["end"], frames=r["frames"], read=rd["read"], margin=rd["margin"], agree=rd["agree"], decided=rd["decided"],
                  n_frames=rd["n_frames"], share=r["info"]["share"], n_maj=r["info"]["n_maj"], G={p: r["G"][p].tolist() for p in PARTS4})
        if keep_strips:
            rr["strips"] = S[i:i + n]
        out["runs"].append(rr)
        i += n
    dec = [r for r in out["runs"] if r["decided"]]
    if not dec:
        out["note"] = "%d still runs, none readable" % len(out["runs"])
        return out
    nums = {r["read"] for r in dec}
    if len(nums) > 1:
        out["note"] = "still runs read different numbers %s" % sorted(nums)
        out["conflict"] = True
        return out
    out.update(read=dec[0]["read"], margin=min(r["margin"] for r in dec), agree=min(r["agree"] for r in dec), decided=True,
               n_frames=sum(r["n_frames"] for r in dec), frames=[f for r in dec for f in r["frames"]], note="%d of %d still runs read" % (len(dec), len(out["runs"])))
    return out

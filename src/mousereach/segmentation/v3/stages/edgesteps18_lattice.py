"""edgesteps 18: the tray-number reader with its crop placed from the WALLS found in the picture (edgesteps17_wall2), not from the corner points of the moment.

Why: the reader reads only where the corner points say the tray is at rest AND the scoring area is centred on the slit (within 0.35 ruler); a tray parked off-centre is
never read, so most leftover tray changes have no numbered window. Here the cell in front of the slit is the one between the two walls nearest the slit middle (BOXL/BOXR,
fixed), and the crop is placed on that cell. The reader itself is unchanged (same model per video, same crop size in ruler units, margin 8, 60 percent, 3 frames:
tray_number_reality_check.read_segment).

Placement: the crop needs SABL and SABR (bottom corners of the cell). From the wall lattice: SABL = (wL + OFF, slit_y + DY), SABR = SABL + (RULER, 0), wL = the wall left of the
slit middle that bounds the cell in front of it. OFF, DY and RULER are per-video CONSTANTS: medians over up to 40 frames where the corner reader's own rest test holds and the wall
is seen (the cell's inner corner relative to its wall, the bottom edge's height under the slit, the cell width). No per-frame corner point is used.
Still: the wall is seen in every frame of t-2..t+2 and moves at most STILL_PX px there, and lies at least CLEAR_P cell widths from the middle (a wall ON the middle leaves the
cell in front of the slit undefined). Still frames are grouped into runs (gaps up to 6 frames merged, at least 15 frames), sampled as nextsteps_lib.sample_run, and read.
Constants fixed before any reading was compared with a person's cut.
"""
import os

import numpy as np

from . import edgesteps_common as S
from . import edgesteps_numbers as EN
from . import nextsteps_lib as NL
from . import tray_number_common as TC
from . import tray_number_reality_check as RC

STILL_PX = 1.5
CLEAR_P = 0.15
N_CONST = 40


class LatticeReader:
    def __init__(self, ctx, vw):
        """ctx = nextsteps_lib.VideoCtx (pose, rest mask, model), vw = edgesteps17_wall2.VideoWall"""
        self.ctx, self.vw = ctx, vw
        g = ctx.g
        self.mid, self.sy, self.p = g.mid_x, g.slit_y, vw.pitch
        self.cache_file = str(S.OUT / "_lp18" / (ctx.video + ".npz"))
        self.const = self._constants()

    def wall_left(self, u):
        return self.mid + u if u < 0 else self.mid + u - self.p

    def _constants(self):
        import cv2
        idx = np.flatnonzero(self.ctx.mask)
        if idx.size == 0 or not np.isfinite(self.p):
            return None
        pick = idx[np.linspace(0, idx.size - 1, min(N_CONST * 3, idx.size)).astype(int)]
        off, dy, rl = [], [], []
        cap = self.vw.cap
        from . import edgesteps17_wall2 as W
        for f in pick:
            if len(off) >= N_CONST:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            if not ok:
                continue
            u, seen, c = W.wall_u(W.gray(im), self.mid, self.sy, self.p)
            if not seen or abs(u) < CLEAR_P * self.p:
                continue
            geo = TC.frame_geometry(self.ctx.df, int(f))
            wl = self.wall_left(u)
            off.append(float(geo["SABL"][0] - wl))
            dy.append(float(geo["SABL"][1] - self.sy))
            rl.append(float(np.linalg.norm(geo["SABR"] - geo["SABL"])))
        if len(off) < 10:
            return None
        return dict(off=float(np.median(off)), dy=float(np.median(dy)), ruler=float(np.median(rl)), n=len(off))

    def geometry(self, u):
        c = self.const
        x = self.wall_left(u) + c["off"]
        y = self.sy + c["dy"]
        return {"SABL": np.array([x, y], np.float32), "SABR": np.array([x + c["ruler"], y], np.float32)}

    def still_runs(self, lo, hi):
        """-> (runs, lo, u): runs of still frames in [lo, hi]"""
        l0, u, _ = self.vw.window(lo, hi)
        n = len(u)
        p = self.p
        ok = np.zeros(n, bool)
        for t in range(2, n - 2):
            w = u[t - 2:t + 3]
            if not np.all(np.isfinite(w)):
                continue
            d = ((w - w[2] + p / 2) % p) - p / 2
            if np.max(np.abs(d)) <= STILL_PX and abs(u[t]) >= CLEAR_P * p:
                ok[t] = True
        mask = np.zeros(l0 + n, bool)
        mask[l0:] = ok
        return NL.runs_in(mask, l0, l0 + n), l0, u

    def read(self, lo, hi):
        """read every still run in [lo, hi]: list of dict(start, end, read, decided, margin, n_frames, frames)"""
        if self.const is None:
            return []
        runs, l0, u = self.still_runs(lo, hi)
        plan = [NL.sample_run(r) for r in runs]
        geo = {}
        for fl in plan:
            for f in fl:
                geo[f] = self.geometry(u[f - l0])
        os.makedirs(str(S.OUT / "_lp18"), exist_ok=True)
        cached = EN.lp_of_frames(self.ctx.video, self.ctx.rec["pose_path"], self.ctx.mp4, sorted(geo), geo, self.ctx.model, self.cache_file) if geo else {}
        out = []
        for (a, b), fl in zip(runs, plan):
            fl = [f for f in fl if f in cached]
            r = RC.read_segment(RC.evidence(np.array([cached[f] for f in fl]), self.ctx.lab)) if fl else RC.read_segment(np.zeros((0, 20), np.float32))
            out.append(dict(start=int(a), end=int(b), read=(int(r["read"]) if r["decided"] else None), decided=bool(r["decided"]), margin=round(float(r["margin"]), 1),
                            n_frames=int(r["n_frames"]), frames=fl))
        return out

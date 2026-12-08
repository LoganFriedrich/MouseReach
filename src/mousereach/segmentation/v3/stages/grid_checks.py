"""grid backbone, round 7: pose-based and rest-based vetoes on a crossing (what makes a crossing NOT seen), beyond the edge and jitter rules built into grid_g1.GridSeries(checks=True).

  1. whole-cell displacement: between the settled rests of one track that bracket a crossing, the position change must be a whole number of cells (within INT_TOL) and the boundary must lie
     between the two rest positions (a one-cell move crosses one boundary: a second, later boundary that the rest after the move has not reached is a wobble of the move, not a crossing).
  2. wrong lock: the corner-independent pose (Pellet on its pillar, Pillar) must show the area where the grid says it is. Per track the median over its rests of
     (point x - (slit middle + (n - P) pitch)), n the area, is compared with the video's median over tracks; a track off by more than LOCK_TOL cell is locked onto the wrong feature (half a cell off)
     and places no cut. The reference is the video's own median over tracks, never the track's own rests.
  3. fast moves: when the corner points of the pose (SABL, SABR, SATL, SATR, median over the points seen, offsets calibrated per video) show the tray already still at the crossing frame, whereas
     the grid's position moves by at least CATCH cell across the bracketing samples, the crossing is dated after the move ended: not a seen crossing.
Used as GridSeries(veto=PoseVeto(vv, rec)). Reads only the pose cache _pose\\<video>.npz (grid_pose_cache) and the video's tracks; no video is opened.
"""
import numpy as np

from . import grid_run as GR

OUT = GR.OUT
INT_TOL = 0.18        # cells: the 95th percentile of |D - round(D)| over consecutive rests of one track (grid_checks_calibration.txt: 50% 0.011, 90% 0.09, 95% 0.18, 99% 0.42)
INT_VETO = False       # the whole-cell test is measured (grid_recheck) but does not veto: a tray that sticks short moves by part of a cell
LOCK_MAX = 0.75       # cells
LOCK_TOL = 0.25       # cells
CATCH = 0.30          # cells of grid movement across the bracketing samples
WIN = 12              # frames before the bracketing sample over which a jump of the grid position is looked for
STILL = 0.10          # cells: the pose's range over [crossing, later sample] under which the tray is still


class PoseVeto:
    def __init__(self, vv, rec=None, flags=("int", "lock", "fast")):
        self.vv = vv
        self.flags = flags
        z = np.load(OUT / "_pose" / (vv.video + ".npz"))
        self.z = {k: z[k] for k in z.files if not k.startswith("stamp")}
        self.mid = float(self.z["mid"])
        self.p = float(vv.pitch)
        self._tx = None
        self._lock = None
        self.log = []

    # ------------------------------------------------------------------ pose tray x
    def tx(self):
        """per-frame tray x in px from the corner points (NaN where none is confident), median over the points with calibrated offsets, then a 5-frame median"""
        if self._tx is not None:
            return self._tx
        z = self.z
        pts = [k for k in ("SABL", "SABR", "SATL", "SATR") if k + "_x" in z]
        n = len(z["SABL_x"])
        ref = z["SABL_x"].astype(float)
        cols = []
        for k in pts:
            x = z[k + "_x"].astype(float)
            ok = (z[k + "_l"] > 0.9) & (z["SABL_l"] > 0.9)
            off = float(np.median(x[ok] - ref[ok])) if ok.sum() >= 30 else np.nan
            xx = np.where(z[k + "_l"] > 0.9, x - off, np.nan) if np.isfinite(off) else np.full(n, np.nan)
            cols.append(xx)
        A = np.vstack(cols)
        with np.errstate(all="ignore"):
            t = np.nanmedian(A, axis=0)
        # 5-frame running median
        out = t.copy()
        for i in range(n):
            w = t[max(0, i - 2):i + 3]
            w = w[np.isfinite(w)]
            if w.size >= 2:
                out[i] = np.median(w)
        self._tx = out
        return out

    # ------------------------------------------------------------------ track-level lock
    def lock(self):
        """track id -> (median residual in cells of the pose point against the grid, n samples), and the video's reference"""
        if self._lock is not None:
            return self._lock
        vv = self.vv
        res = {}
        for r in vv.rests:
            m = vv.m.get(r["track"])
            if m is None:
                continue
            P = m + 0.5 - r["x"]
            n = np.round(P)
            for bp in ("Pellet", "Pillar"):
                x, lk = self.z[bp + "_x"], self.z[bp + "_l"]
                for fr in range(r["s"] + 10, r["e"] - 10, 12):
                    if fr < len(x) and lk[fr] >= 0.9:
                        res.setdefault((r["track"], bp), []).append((x[fr] - (self.mid + (n - P) * self.p)) / self.p)
        out = {}
        for bp in ("Pellet", "Pillar"):
            per = {t: float(np.median(v)) for (t, b), v in res.items() if b == bp and len(v) >= 4}
            if len(per) >= 3:
                ref = float(np.median(list(per.values())))
                out[bp] = (ref, per)
        self._lock = out
        return out

    def locked(self, t):
        """True when the pose puts track t half a cell off: the Pillar point (fixed to the area centre) AND, where it is usable, the Pellet point both sit between LOCK_TOL and LOCK_MAX cell from the
        video's reference (a deviation near a whole cell is another area or a pellet that is elsewhere, not a half-cell lock; the Pellet alone is never enough: a pellet moves)"""
        lk = self.lock()
        if "Pillar" not in lk or t not in lk["Pillar"][1]:
            return False
        for bp, (ref, per) in lk.items():
            if t in per and not (LOCK_TOL < abs(per[t] - ref) < LOCK_MAX):
                return False
        return True

    # ------------------------------------------------------------------ the veto
    def rules(self, gs, a, b, j, fc):
        """dict rule -> reason of every veto rule the crossing fails (independent of each other)"""
        out = {}
        vv = self.vv
        t = int(gs.track[a])
        if "lock" in self.flags and self.locked(t):
            out["lock"] = "track %d sits off the pose (Pellet/Pillar): locked on the wrong feature" % t
        bj = j + 0.5
        if "int" in self.flags:
            m = vv.m.get(t)
            if m is not None:
                prev = [r for r in vv.rests if r["track"] == t and r["e"] <= gs.f[a]]
                nxt = [r for r in vv.rests if r["track"] == t and r["s"] >= gs.f[b]]
                if prev and nxt:
                    P1 = m + 0.5 - prev[-1]["x"]
                    P2 = m + 0.5 - nxt[0]["x"]
                    D = P2 - P1
                    self.log.append((j, int(fc), float(D)))
                    if INT_VETO and abs(D - np.round(D)) > INT_TOL:
                        out["int"] = "rests %d -> %d move %.2f cell (not a whole number)" % (prev[-1]["e"], nxt[0]["s"], D)
                    if not (P1 < bj < P2):
                        out["between"] = "boundary %.1f is not between the rests that bracket it (%.2f -> %.2f)" % (bj, P1, P2)
        if "fast" in self.flags:
            # the grid's position rises by CATCH cell or more within WIN frames up to the bracketing sample b (a jump of the lattice). A real move shows in the corner points of the pose (they slide
            # with the tray, then snap to the next rectangle): when the pose's range over the same window is under STILL cell the tray was still, and the grid's jump is a catch-up, not a move
            fa, fb = int(gs.f[a]), int(gs.f[b])
            i0 = int(np.searchsorted(gs.f, fa - WIN))
            Pw = gs.P[i0:b + 1]
            Pw = Pw[np.isfinite(Pw)]
            if Pw.size and gs.P[b] - Pw.min() >= CATCH:
                tx = self.tx()
                w = tx[max(0, fa - WIN):min(len(tx), fb + 4)]
                w = w[np.isfinite(w)]
                if w.size >= 5 and np.ptp(w) / self.p <= STILL:
                    out["fast"] = "the pose shows the tray still around the crossing frame %d (the grid jumps %.2f cell)" % (fc, gs.P[b] - Pw.min())
        return out

    def crossing(self, gs, a, b, j, fc):
        r = self.rules(gs, a, b, j, fc)
        return next(iter(r.values())) if r else ""

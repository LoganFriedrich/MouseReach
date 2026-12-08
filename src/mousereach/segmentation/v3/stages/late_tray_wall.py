"""late-tray study, part 1: the picture wall trace over the WHOLE recording of every trusted video (measurement only).

Same tracker as the leftover sheets (edgesteps17_wall2: light vertical ridge between cells, lattice comb, u = signed distance from the slit middle to the nearest
wall, positive right), computed on every STRIDE-th frame of the whole recording instead of a window; the per-frame function is a faster re-write that gives
the same numbers (checked against edgesteps17_wall2.wall_u by --selftest). Output per video: <out>\\_wall\\<video>.npz with
  f (frame numbers computed), u (px, NaN = wall not seen), pitch, mid_x, slit_y, ruler, n_frames.
Reads: pose cache (edgeseg_common.get_pose), the video file (read only). Writes only into the output folder. No database, no pipeline command.
At most 2 workers, Idle priority.

Arguments (read from sys.argv by the runner): --workers 2 [--stride 2] [--limit N] [--selftest]
"""
from .. import run_env
import csv
import ctypes
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor
from pathlib import Path

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import late_tray_lib as L

OUT = S.OUT / "late_tray_sheets_v41a"
WALLDIR = OUT / "_wall"
STRIDE = 2


def idle_priority():
    run_env.set_priority()


def pct_cols(B, q):
    """q-th percentile (linear interpolation, as numpy) along axis 0 of a (h, w) array"""
    h = B.shape[0]
    pos = (h - 1) * q / 100.0
    lo = int(np.floor(pos))
    hi = min(lo + 1, h - 1)
    P = np.partition(B, (lo, hi), axis=0)
    fr = pos - lo
    return P[lo] * (1.0 - fr) + P[hi] * fr


class FastWall:
    def __init__(self, W, mid_x, slit_y, p, H):
        self.W, self.mid_x, self.slit_y, self.p = W, mid_x, slit_y, p
        self.y0, self.y1 = W.band_rows(slit_y, p, H)
        self.x0 = max(1, int(mid_x - W.LEFT_P * p))
        self.x1 = int(mid_x + W.RIGHT_P * p)
        self.xs = np.arange(self.x0, self.x1 + 1)
        self.a_all = np.arange(0.0, p, 0.25)
        self.kk = np.arange(0, int((self.x1 - self.x0) / p) + 1)
        self.T = self.x0 + self.a_all[:, None] + p * self.kk[None, :]
        self.M = self.T <= self.x1
        self.cnt = self.M.sum(axis=1)

    def crop(self, im):
        return L.mean3(im[self.y0:self.y1, self.x0 - 1:self.x1 + 2])

    def u_of(self, G):
        W = self.W
        Pc = pct_cols(G, W.WALL_PCT)
        P = (Pc[:-2] + Pc[1:-1] + Pc[2:]) / 3.0
        med = float(np.median(P))
        if med <= 1:
            return np.nan
        V = np.interp(self.T.ravel(), self.xs, P).reshape(self.T.shape)
        mean = np.where(self.cnt >= W.MIN_TEETH, (V * self.M).sum(axis=1) / np.maximum(self.cnt, 1), -np.inf)
        j = int(np.argmax(mean))
        if not np.isfinite(mean[j]):
            return np.nan
        m, a, v = float(mean[j]), float(self.a_all[j]), V[j][self.M[j]]
        con = (m - med) / med
        teeth = int(np.sum(v >= med * (1 + W.MIN_CONTRAST / 2)))
        if not (con >= W.MIN_CONTRAST and teeth >= W.MIN_TEETH):
            return np.nan
        p = self.p
        return float(((self.x0 + a - self.mid_x + p / 2.0) % p) - p / 2.0)


class _Fuse:
    """v53a speed: the column profiles that grid_run's build_profiles would make (the same frames, the same code, the same file with the same stamp) are made in the decode pass of the
    wall trace, so the recording is decoded once. Anything unusual (no pitch, setup failed, cache already there) -> nothing is fused and grid_run does its own pass as before."""

    def __init__(self, rec, g, pitch, stride, n):
        import cv2
        from . import grid_prof as GP
        from . import grid_run as GR
        self.ok = False
        self.rec, self.stride, self.GP = rec, stride, GP
        self.fn = GR.OUT / "_profiles" / (rec["video"] + ".npz")
        if not np.isfinite(pitch):
            return
        cap = cv2.VideoCapture(GP.mp4_of(rec))
        nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        Sx, _ = GP.make_setup(cap, nvid, g.mid_x, g.slit_y, float(pitch))
        cap.release()
        if not Sx.ok or n != min(nvid, int(g.n) + 50):
            return
        self.Sx = Sx
        self.fs, self.PU, self.PL, self.prev = [], [], [], None
        self.ok = True

    def frame(self, i, im):
        GP, Sx = self.GP, self.Sx
        sub = L.mean3(im[Sx.y0u:, ::2][::2])
        if self.prev is not None and sub.shape == self.prev.shape and float(np.abs(sub - self.prev).max()) < 1.0:
            self.PU.append(self.PU[-1])
            self.PL.append(self.PL[-1])
        else:
            self.PU.append(np.clip(np.rint(GP.profile(im, Sx.y0u, Sx.y1u)), 0, 255).astype(np.uint8))
            self.PL.append(np.clip(np.rint(GP.profile(im, Sx.y0l, Sx.y1l)), 0, 255).astype(np.uint8) if Sx.y1l - Sx.y0l >= 12 else np.zeros(Sx.W, np.uint8))
        self.prev = sub
        self.fs.append(i)

    def finish(self):
        """after the wall file is in place (its date and size are part of the stamp)"""
        GP = self.GP
        commits = GP.commits_of(GP.SCRIPTS_PROF)
        inputs = GP.stamp_inputs(self.rec)
        params = "stride=%d" % self.stride
        GP.savez_retry(self.fn, f=np.array(self.fs, np.int32), PU=np.array(self.PU, np.uint8), PL=np.array(self.PL, np.uint8), setup=json.dumps(self.Sx.to_dict()),
                       stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)


def process_video(args):
    rec, stride, redo = args
    import cv2
    from . import edgesteps17_wall2 as W
    from ..edge_crossing.signals import Geometry
    video = rec["video"]
    fn = WALLDIR / (video + ".npz")
    mp4 = run_env.video_path()
    commits = L.script_commit("late_tray_wall.py", "edgesteps17_wall2.py")
    inputs = L.input_stamp([mp4, str(EC.CACHE / (video + ".npz")), rec["pose_path"]])
    params = "stride=%d" % stride
    if fn.exists() and not redo and L.stamp_matches(fn, commits, inputs, params):
        return video, "skip", 0.0
    idle_priority()
    t0 = time.time()
    try:
        g = Geometry(EC.get_pose(video, rec["pose_path"]))
        vw = W.VideoWall(rec, g)
        pitch = vw.pitch
        if not np.isfinite(pitch):
            np.savez_compressed(fn, f=np.zeros(0, np.int32), u=np.zeros(0, np.float32), pitch=np.nan, mid_x=g.mid_x, slit_y=g.slit_y, ruler=g.ruler, n_frames=g.n, stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)
            vw.close()
            return video, "no_pitch", time.time() - t0
        cap = vw.cap
        n = min(int(vw.n), int(g.n) + 50)
        fuse = None
        try:
            from . import grid_prof as GP_
            if not redo and not GP_.DEV:
                fz = _Fuse(rec, g, pitch, stride, n)
                commits_ = GP_.commits_of(GP_.SCRIPTS_PROF)
                already = fz.fn.exists() and L.stamp_matches(fz.fn, commits_, GP_.stamp_inputs(rec), "stride=%d" % stride)
                fuse = fz if (fz.ok and not already) else None
        except Exception:
            fuse = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, im = cap.read()
        fw = FastWall(W, g.mid_x, g.slit_y, pitch, im.shape[0])
        fs, us = [], []
        prevG, prevu = None, np.nan
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for i in range(n):
            if i % stride:
                if not cap.grab():
                    break
                continue
            ok, im = cap.read()
            if not ok:
                break
            if fuse is not None:
                fuse.frame(i, im)
            G = fw.crop(im)
            if prevG is not None and float(np.abs(G[::2, ::2] - prevG[::2, ::2]).max()) < 1.0:
                u = prevu
            else:
                u = fw.u_of(G)
            prevG, prevu = G, u
            fs.append(i)
            us.append(u)
        vw.close()
        tmp = fn.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, f=np.array(fs, np.int32), u=np.array(us, np.float32), pitch=pitch, mid_x=g.mid_x, slit_y=g.slit_y, ruler=g.ruler, n_frames=g.n,
                            stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)
        os.replace(tmp, fn)
        if fuse is not None and len(fuse.fs) == len(fs) and fuse.fs == fs:
            try:
                fuse.finish()
            except Exception:
                pass
        return video, "ok", time.time() - t0
    except Exception:
        (WALLDIR / (video + ".error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error", time.time() - t0


def selftest():
    import cv2
    from . import edgesteps17_wall2 as W
    from ..edge_crossing.signals import Geometry
    recs = S.trusted()
    bad = tot = 0
    for rec in [recs[0], recs[100], recs[200]]:
        g = Geometry(EC.get_pose(rec["video"], rec["pose_path"]))
        vw = W.VideoWall(rec, g)
        fw = FastWall(W, g.mid_x, g.slit_y, vw.pitch, 540)
        cap = cv2.VideoCapture(W.mp4_of(rec))
        for f in np.linspace(500, g.n - 500, 60).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = cap.read()
            G0 = W.gray(im[: int(g.slit_y + W.BAND_BOT * vw.pitch) + 2])
            u0, seen, _ = W.wall_u(G0, g.mid_x, g.slit_y, vw.pitch)
            u0 = u0 if seen else np.nan
            u1 = fw.u_of(fw.crop(im))
            tot += 1
            if not ((np.isnan(u0) and np.isnan(u1)) or abs(u0 - u1) < 1e-3):
                bad += 1
                print("DIFF", rec["video"], f, u0, u1)
        vw.close()
    print("selftest: %d frames, %d different" % (tot, bad))


def main():
    a = sys.argv[1:]
    if "--selftest" in a:
        return selftest()
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    stride = int(a[a.index("--stride") + 1]) if "--stride" in a else STRIDE
    lim = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    idle_priority()
    WALLDIR.mkdir(parents=True, exist_ok=True)
    recs = S.trusted()
    if lim:
        recs = recs[:lim]
    t0 = time.time()
    cnt = {}
    with SerialExecutor(max_workers=workers, initializer=idle_priority) as ex:
        for i, (v, st, dt) in enumerate(ex.map(process_video, [(r, stride, "--redo" in a) for r in recs], chunksize=1)):
            cnt[st] = cnt.get(st, 0) + 1
            print("%d/%d %s %s %.0fs (total %.0fs)" % (i + 1, len(recs), v, st, dt, time.time() - t0), flush=True)
    print("done", cnt, flush=True)


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

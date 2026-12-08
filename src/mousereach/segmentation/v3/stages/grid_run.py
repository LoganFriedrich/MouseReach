"""grid backbone, part A (runner): per trusted video, (1) the column profiles of the upper-row band and of the second-row band on every STRIDE-th frame
(cache _profiles\\<video>.npz), (2) the per-frame lattice fit (cache _fit\\<video>.npz: f, a, u, seen, n_left, n_right, n_low, rms, amb, score; grid_lib).

Reads: the video file (read only), the pose cache (slit middle / slit line = fixed points BOXL / BOXR), the old wall trace (only its stored pitch, the starting value of the
pitch refinement). Writes only into <steps folder>\\grid_backbone. No database, no pipeline command.
Cache stamps: every cache file carries the development code commit of each script that made it and path|mtime|size of each input it read; it is reused only when all match (and never
when a script has uncommitted changes).
At most 2 workers, Idle priority.

Arguments (read from sys.argv by the runner): [--workers 2] [--stride 2] [--videos a,b,c] [--limit N] [--out <folder>] [--redo]
"""
import sys
import time
import traceback
from ..serial_executor import SerialExecutor
from pathlib import Path

import numpy as np

from . import edgesteps_common as S
from . import grid_lib as GL
from . import late_tray_lib as L
from .grid_prof import DEV, OLD_WALL, STRIDE, build_profiles, commits_of, idle_priority, load_setup, mp4_of, savez_retry, stamp_inputs  # noqa: F401

OUT = S.OUT / "grid_backbone"
SCRIPTS = ("grid_run.py", "grid_lib.py", "grid_prof.py", "late_tray_lib.py")


def trusted_checked():
    return S.trusted()


def fit_profiles(prof_fn, out_dir, redo=False):
    """per-frame fits from a profile cache -> (status, path)"""
    video = Path(prof_fn).stem
    fn = Path(out_dir) / "_fit" / (video + ".npz")
    commits = commits_of(SCRIPTS)
    inputs = L.input_stamp([str(prof_fn)])
    if fn.exists() and not redo and not DEV and L.stamp_matches(fn, commits, inputs, ""):
        return "skip", fn
    fn.parent.mkdir(parents=True, exist_ok=True)
    z = np.load(prof_fn)
    Sx = load_setup(z)
    f = z["f"]
    if len(f) == 0 or not getattr(Sx, "ok", False):
        np.savez_compressed(fn, f=np.zeros(0, np.int32), pitch=np.nan, stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params="")
        return "no_setup", fn
    PU, PL = z["PU"].astype(np.float32), z["PL"].astype(np.float32)
    n = len(f)
    keys = ["a", "u", "n_left", "n_right", "n_low", "rms", "amb", "score", "u2", "rms2", "d_left", "d_right", "d_low", "near_d"]
    bkeys = ["seen", "valid1", "valid2"]
    arr = {k: np.full(n, np.nan, np.float32) for k in keys}
    seen = np.zeros(n, bool)
    # a frame whose two profiles are within 1 grey level of the previous frame's reuses the previous result
    chg = np.ones(n, bool)
    chg[1:] = (np.abs(PU[1:] - PU[:-1]).max(axis=1) >= 1.0) | (np.abs(PL[1:] - PL[:-1]).max(axis=1) >= 1.0)
    uidx = np.flatnonzero(chg)
    res = {k: [] for k in keys + bkeys}
    for s in range(0, len(uidx), 128):
        ii = uidx[s:s + 128]
        o = GL.fit_batch(PU[ii], PL[ii], Sx)
        for k in keys + bkeys:
            res[k].append(o[k])
    barr = {}
    for k in keys + bkeys:
        v = np.concatenate(res[k])
        full = np.full(n, np.nan if k not in bkeys else False, dtype=(np.float32 if k not in bkeys else bool))
        full[uidx] = v
        # forward fill
        last = np.maximum.accumulate(np.where(chg, np.arange(n), 0))
        full = full[last]
        if k in bkeys:
            barr[k] = full
        else:
            arr[k] = full
    seen = barr["seen"]
    savez_retry(fn, f=f, seen=seen, valid1=barr["valid1"], valid2=barr["valid2"], pitch=Sx.pitch, p0=Sx.p0, mid_x=Sx.mid_x, slit_y=Sx.slit_y, delta=(np.nan if Sx.delta is None else Sx.delta),
                        delta_sd=(np.nan if Sx.delta_sd is None else Sx.delta_sd), setup_json=str(z["setup"]), n_delta=Sx.n_delta, wall_y=Sx.wall_y, mask_cols=np.array(Sx.mask_cols if Sx.mask_cols else (-1, -1)),
                **arr, stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params="")
    return "ok", fn


def one(args):
    rec, out_dir, stride, redo = args
    idle_priority()
    t0 = time.time()
    try:
        st1, pf = build_profiles(rec, out_dir, stride, redo)
        st2, ff = fit_profiles(pf, out_dir, redo)
        return rec["video"], "%s/%s" % (st1, st2), time.time() - t0
    except Exception:
        (Path(out_dir) / ("_%s.error.txt" % rec["video"])).write_text(traceback.format_exc(), encoding="utf-8")
        return rec["video"], "error", time.time() - t0


def main():
    a = sys.argv[1:]
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    stride = int(a[a.index("--stride") + 1]) if "--stride" in a else STRIDE
    out_dir = Path(a[a.index("--out") + 1]) if "--out" in a else OUT
    recs = trusted_checked()
    if "--videos" in a:
        want = a[a.index("--videos") + 1].split(",")
        recs = [r for r in recs if r["video"] in want]
    if "--limit" in a:
        recs = recs[:int(a[a.index("--limit") + 1])]
    idle_priority()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cnt = {}
    with SerialExecutor(max_workers=workers, initializer=idle_priority) as ex:
        for i, (v, st, dt) in enumerate(ex.map(one, [(r, out_dir, stride, "--redo" in a) for r in recs], chunksize=1)):
            cnt[st] = cnt.get(st, 0) + 1
            print("%d/%d %s %s %.0fs (total %.0fs)" % (i + 1, len(recs), v, st, dt, time.time() - t0), flush=True)
    print("done", cnt, flush=True)


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

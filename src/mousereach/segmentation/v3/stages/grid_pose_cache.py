"""round 5: cache of the pose points a learned tray-position estimator needs (x and likelihood of SABL, SABR, SATL, SATR, Pillar, Pellet; slit middle and ruler), one npz per trusted video in
grid_backbone\_pose. Read only on the pose files; stamped with the commit of this script and path|mtime|size of the pose file; reused only when they match. Idle priority, one process."""
import sys

import numpy as np
import pandas as pd

from . import grid_prof as GP
from . import grid_run as GR
from . import late_tray_lib as L
from ..apparatus import POSE_POINTS_CACHED

OUT = GR.OUT / "_pose"
PTS = POSE_POINTS_CACHED
SCRIPTS = ("grid_pose_cache.py", "late_tray_lib.py")


def build(rec):
    v = rec["video"]
    fn = OUT / (v + ".npz")
    commits = GP.commits_of(SCRIPTS)
    inputs = L.input_stamp([rec["pose_path"]])
    if fn.exists() and not GP.DEV and L.stamp_matches(fn, commits, inputs, ""):
        return "skip"
    df = pd.read_hdf(rec["pose_path"])
    d = {}
    for bp in PTS + ("BOXL", "BOXR"):
        col = {c[2]: c for c in df.columns if c[1] == bp}
        d[bp + "_x"] = df[col["x"]].to_numpy(np.float32)
        d[bp + "_l"] = df[col["likelihood"]].to_numpy(np.float32)
    mid = float((np.nanmedian(d["BOXL_x"]) + np.nanmedian(d["BOXR_x"])) / 2)
    ok = (d["SABL_l"] > 0.9) & (d["SABR_l"] > 0.9)
    ruler = float(np.nanmedian(np.abs(d["SABR_x"][ok] - d["SABL_x"][ok]))) if ok.sum() > 50 else float("nan")
    fn.parent.mkdir(parents=True, exist_ok=True)
    GP.savez_retry(fn, mid=mid, ruler=ruler, **{k: d[k] for k in d if k.startswith(PTS) if True}, stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params="")
    return "ok"


def main():
    GP.idle_priority()
    recs = GR.trusted_checked()
    for i, r in enumerate(recs):
        try:
            st = build(r)
        except Exception as e:
            st = "error " + type(e).__name__
        print("%d/%d %s %s" % (i + 1, len(recs), r["video"], st), flush=True)
    print("done")


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

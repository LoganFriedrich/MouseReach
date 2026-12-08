"""edgesteps 5a: run the chain with step 5 (driver5: right-corner flicker is not a tray change) on the trusted videos = version v5a
(steps 1 to 4 exactly as v3b, plus step 5). Pose files only (cached arrays), below-normal priority, resumable.

Arguments (read from sys.argv by the runner): --label v5a [--redo] [--workers 3] [--check-v3b]
Writes <steps folder>\\_chain\\<label>\\<video>.json. --check-v3b re-runs driver3 with the v3b settings on a few videos and compares with the stored
v3b chain (reproducibility), writing nothing.
"""
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

from . import edgesteps_common as S
from . import edgeseg_common as EC

EXTRA = ["check_landed_nearest_middle"]


def one(args):
    video, pose_path, label, redo = args
    out = S.OUT / "_chain" / label / (video + ".json")
    if out.exists() and not redo:
        return video, "skip"
    try:
        from ..edge_crossing import driver5
        p = EC.get_pose(video, pose_path)
        res = driver5.segment_video(p, delta=0, extra_checks=EXTRA)
        res["stretches"] = driver5.stretches(res)
        res["video"] = video
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        os.replace(tmp, out)
        return video, res["video_status"]
    except Exception:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error"


def check_v3b(n=12):
    from ..edge_crossing import driver3
    bad = 0
    recs = S.trusted()[:n]
    for r in recs:
        res = driver3.segment_video(EC.get_pose(r["video"], r["pose_path"]), delta=0, extra_checks=EXTRA)
        res["stretches"] = driver3.stretches(res)
        old = json.loads((S.OUT / "_chain" / "v3b" / (r["video"] + ".json")).read_text(encoding="utf-8"))
        same = all(res[k] == old[k] for k in ("placed", "unresolved", "right_jump_unmatched", "lost_runs", "stretches"))
        bad += (not same)
        print(r["video"], "same as stored v3b" if same else "DIFFERENT")
    print("different:", bad, "of", len(recs))


def main():
    a = sys.argv
    if "--check-v3b" in a:
        return check_v3b()
    label = a[a.index("--label") + 1]
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    EC.below_normal()
    jobs = [(r["video"], r["pose_path"], label, redo) for r in S.trusted()]
    t0 = time.time()
    counts = {}
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for v, st in ex.map(one, jobs, chunksize=4):
            counts[st] = counts.get(st, 0) + 1
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

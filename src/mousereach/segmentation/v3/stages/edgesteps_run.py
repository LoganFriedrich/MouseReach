"""edgesteps 1: run the chain per segment (driver3) on the trusted videos. Pose files only (cached arrays), below-normal priority,
at most 4 workers, one result file per video, resumable.

Arguments (read from sys.argv by the runner): --label v3a [--extra check_shared_edge] [--redo] [--workers 3]
Writes <steps folder>\\_chain\\<label>\\<video>.json: the driver3 output plus 'stretches' (the chain's own segments, no number, no person).
"""
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

from . import edgesteps_common as S
from . import edgeseg_common as EC


def one(args):
    video, pose_path, label, extra, redo = args
    out = S.OUT / "_chain" / label / (video + ".json")
    if out.exists() and not redo:
        return video, "skip"
    try:
        from ..edge_crossing import driver3
        p = EC.get_pose(video, pose_path)
        res = driver3.segment_video(p, delta=0, extra_checks=extra)
        res["stretches"] = driver3.stretches(res)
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


def main():
    a = sys.argv
    label = a[a.index("--label") + 1]
    extra = a[a.index("--extra") + 1].split(",") if "--extra" in a else None
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    EC.below_normal()
    jobs = [(r["video"], r["pose_path"], label, extra, redo) for r in S.trusted()]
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

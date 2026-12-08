"""edgesteps 11 (extraction): the brightness profile of the tray band along x around the slit middle, for the frames at the end of each video.

For every video  the tray band is
the reader's crop rows in image coordinates: from 1.0 ruler above the scoring area's bottom edge (the video's own median over the tray-at-rest frames) to 0.15 ruler
below it (tray_number_still.Ctx.roi, the same band as the reader's crop and the step-9 picture signal). For every frame t of the window the band's mean gray value
is taken over the band rows for each image column x from the slit middle -3 ruler to +3 ruler: P[t, x]. Nothing here uses a cut of a person. The window starts 150
frames before the last PLACED non-last cut of the stored v9a chain (the twentieth area's start, or an earlier cut) and runs to the end of the recording (capped at
+7000 frames; the cap is far beyond any frame the criterion looks at).

Arguments (read from sys.argv by the runner): [--workers 4] [--redo]
Writes <steps folder>\_step11\P\<video>.npz (P uint8 [T, W], t0, x0, mid, R, ybot, n).
"""
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

import cv2
import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S

OUTP = S.OUT / "_step11" / "P"
CAP_FRAMES = 7000
HALF = 3.0          # ruler: columns kept each side of the slit middle
BASE = "v9a"


def window_of(chain):
    pl = sorted(chain["placed"], key=lambda q: q["frame"])
    nl = [q for q in pl if q["role"] != "last"]
    lo = max(0, (nl[-1]["frame"] if nl else 0) - 150)
    return lo, min(chain["n"], lo + CAP_FRAMES)


def one(args):
    video, rec, redo = args
    out = OUTP / (video + ".npz")
    if out.exists() and not redo:
        return video, "skip"
    try:
        from . import tray_number_still as ST
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        ctx = ST.Ctx(rec)
        lo, hi = window_of(chain)
        R = ctx.R
        x0 = int(round(ctx.mid - HALF * R))
        x1 = int(round(ctx.mid + HALF * R))
        y0, y1 = ctx.roi[2], ctx.roi[3]
        cap = cv2.VideoCapture(ctx.mp4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        rows = []
        for t in range(lo, hi):
            ok, im = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(im[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
            rows.append(np.round(g.mean(axis=0)).astype(np.uint8))
        cap.release()
        w = x1 - max(0, x0)
        P = np.array(rows, np.uint8).reshape(-1, w)
        OUTP.mkdir(parents=True, exist_ok=True)
        tmp = str(out) + ".%d.tmp.npz" % os.getpid()
        np.savez_compressed(tmp, P=P, t0=lo, x0=max(0, x0), mid=ctx.mid, R=R, ybot=ctx.ybot, n=chain["n"], y0=y0, y1=y1)
        os.replace(tmp, out)
        return video, "ok"
    except Exception:
        OUTP.mkdir(parents=True, exist_ok=True)
        (OUTP / (video + ".error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error"


def main():
    a = sys.argv
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    import csv
    trusted = S.trusted()
    jobs = [(r["video"], r, redo) for r in trusted]
    t0 = time.time()
    counts = {}
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for i, (v, st) in enumerate(ex.map(one, jobs, chunksize=2)):
            counts[st] = counts.get(st, 0) + 1
            if (i + 1) % 25 == 0:
                print("%d/%d %.0fs %s" % (i + 1, len(jobs), time.time() - t0, counts), flush=True)
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

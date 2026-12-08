"""edgesteps 22: first and last cut from the wall in the picture = version v22a (on v21a), only where the chain has no first / last cut. No person's cut is read.

FIRST CUT: the first decided wall-placed reading of the video (v19a rows: every lattice run read) must read 1, with no run reading any number before it; B = its start. Follow the
leading wall of area 1 back from B (edgesteps17_wall2, unwrapped; at B it is the left wall of the cell in front). The cut = the first frame it is within T (5 px, step 20) of the
slit middle after which it stays within T or left of it until B; it must have been right of the middle by more than T before, never left of -T and back (one passage), the frame
seen, and the wall must pass step 21's test of the wall itself on [cut - 100, B].
LAST CUT, the mirror: the last decided reading reads 20, nothing after it; E = its end. Follow the right wall of the cell in front at E (the trailing wall of area 20) forward:
the cut = the first frame after E it is within T of the middle and stays within T or left of it for the next 300 frames; right of the middle by more than T at E; seen; wall test
on [E - 40, cut]; and after it no lattice in front of the slit (the wall seen on under half of the frames 60-360 after the cut: the bright tray end).
Number check afterwards as always.

Arguments (read from sys.argv by the runner): [--workers 2]
"""
import csv
import json
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps17_wall2 as W
from . import edgesteps20_run as E20
from . import edgesteps21_run as E21
from ..edge_crossing.signals import Geometry

LOOK = 900
AFTER = 300


def runs_of(video):
    p = S.OUT / "_step18_rows" / "v19a" / (video + ".json")
    if not p.exists():
        return []
    return sorted([r for r in json.loads(p.read_text(encoding="utf-8"))["runs"] if r["decided"]], key=lambda r: r["start"])


def first_cut(vw, B):
    p = vw.pitch
    T = E20.T_PX
    lo, u, _ = vw.window(max(0, B - LOOK), B)
    t = np.arange(lo, lo + len(u))
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size == 0:
        return None, "the wall is not seen before the first 1"
    x = E20.unwrap(u, p)
    ib = fin[-1]
    left_b = u[ib] if u[ib] < 0 else u[ib] - p
    b = x - x[ib] + left_b
    f = None
    for k, i in enumerate(fin):
        if b[i] <= T and all(b[j] <= T for j in fin[k:]):
            f = i
            break
    if f is None or f == fin[0]:
        return None, "the wall is never seen right of the middle before it reaches it"
    if not any(b[j] > T for j in fin if j < f):
        return None, "the wall is not right of the middle by more than T before"
    if any(b[j] < -T for j in fin if j < f):
        return None, "several passes beyond T"
    prev = max(j for j in fin if j < f)
    if f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "the passage frame is not seen"
    ok, why = E21.wall_quality(vw, int(t[f]) - 60, B)
    if not ok:
        return None, "wall test: " + why
    return int(t[f]), "leading wall of area 1 reaches the middle at %d (%.1f px); %s" % (t[f], b[f], why)


def last_cut(vw, E):
    p = vw.pitch
    T = E20.T_PX
    lo, u, _ = vw.window(E, min(vw.n - 1, E + LOOK + AFTER))
    t = np.arange(lo, lo + len(u))
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size == 0 or fin[0] > 5:
        return None, "the wall is not seen at the end of the last 20"
    x = E20.unwrap(u, p)
    ie = fin[0]
    right_e = u[ie] if u[ie] > 0 else u[ie] + p
    b = x - x[ie] + right_e
    if b[ie] <= T:
        return None, "the trailing wall is not right of the middle by more than T at the end of the 20"
    f = None
    for k, i in enumerate(fin):
        if b[i] <= T:
            win = [j for j in fin[k:] if t[j] <= t[i] + AFTER]
            if all(b[j] <= T for j in win):
                f = i
                break
            return None, "the trailing wall comes back right of the middle by more than T within %d frames" % AFTER
    if f is None:
        return None, "the trailing wall never reaches the middle"
    prev = max([j for j in fin if j < f], default=None)
    if prev is None or f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "the passage frame is not seen"
    ok, why = E21.wall_quality(vw, E + 40, int(t[f]))
    if not ok:
        return None, "wall test: " + why
    s = slice(f + 60, f + 360)
    seen_after = float(np.mean(np.isfinite(u[s]))) if len(u[s]) else 1.0
    if seen_after >= 0.5:
        return None, "a lattice is still in front of the slit after the passage (seen %.2f)" % seen_after
    return int(t[f]), "trailing wall of area 20 reaches the middle at %d (%.1f px); no lattice after (seen %.2f); %s" % (t[f], b[f], seen_after, why)


def one(args):
    video, rec = args
    try:
        chain = json.loads((S.OUT / "_chain" / "v21a" / (video + ".json")).read_text(encoding="utf-8"))
        roles = {q.get("role") for q in chain["placed"]}
        need_first, need_last = "first" not in roles, "last" not in roles
        rows = []
        if not (need_first or need_last):
            return rows
        R = runs_of(video)
        if not R:
            return [dict(video=video, which="both", accepted=False, reason="no wall-placed reading")]
        res = json.loads(json.dumps(chain))
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        placed = [q["frame"] for q in chain["placed"]]
        try:
            if need_first:
                r0 = R[0]
                if r0["read"] != 1:
                    rows.append(dict(video=video, which="first", accepted=False, reason="the first reading is %d, not 1" % r0["read"]))
                else:
                    f, why = first_cut(vw, int(r0["start"]))
                    if f is not None and placed and f >= min(placed):
                        f, why = None, "the passage is after a placed cut"
                    rows.append(dict(video=video, which="first", accepted=f is not None, frame=f, B=int(r0["start"]), reason=why))
                    if f is not None:
                        res["placed"].append(dict(frame=f, check="22_first_wall_passage", role="first", note=why, bracket=[max(0, f - 100), int(r0["start"])]))
            if need_last:
                rl = R[-1]
                if rl["read"] != 20:
                    rows.append(dict(video=video, which="last", accepted=False, reason="the last reading is %d, not 20" % rl["read"]))
                else:
                    f, why = last_cut(vw, int(rl["end"]))
                    if f is not None and placed and f <= max(placed):
                        f, why = None, "the passage is before a placed cut"
                    rows.append(dict(video=video, which="last", accepted=f is not None, frame=f, B=int(rl["end"]), reason=why))
                    if f is not None:
                        res["placed"].append(dict(frame=f, check="22_last_wall_passage", role="last", note=why, bracket=[int(rl["end"]), f + 100]))
        finally:
            vw.close()
        if any(r["accepted"] for r in rows):
            from ..edge_crossing import driver6 as D6
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / "v22a0" / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return rows
    except Exception:
        return [dict(video=video, which="error", accepted=False, reason=traceback.format_exc()[-300:])]


def main():
    import collections
    a = sys.argv
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    EC.below_normal()
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / "v21a" / (r["video"] + ".json")).exists()]
    allrows = []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for rows in ex.map(one, jobs, chunksize=4):
            allrows += rows
    with open(S.OUT / "step22_v22a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "which", "accepted", "frame", "B", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    for wh in ("first", "last"):
        rr = [r for r in allrows if r["which"] == wh]
        print(wh, "videos without a chain cut:", len(rr), "placed:", sum(r["accepted"] for r in rr),
              dict(collections.Counter(r["reason"].split(":")[0][:50] for r in rr if not r["accepted"])))
    print("errors:", [r["video"] for r in allrows if r["which"] == "error"])


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

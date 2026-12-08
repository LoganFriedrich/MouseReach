"""edgesteps 20: the border reaching the slit middle = version v20a (on the stored v19b chain; the person's cuts are NOT read here).

Statement: inside a numbered bracket [A, B] (the tray at rest reading n up to A, at rest reading n+1 from B; the wall-placed brackets of v19a / v19b that no step placed), follow
the border between cells n and n+1 in the picture (edgesteps17_wall2, unwrapped frame to frame); the cut is the FIRST frame the border comes within T of the slit middle and after
which it never goes back right of the middle by more than T before B. Resting on the middle within T is then the cut, not a reason to send to a person; a border parked further
right than T is cut where it reaches T. Sent to a person: the border is not right of the middle by more than T at A; it goes LEFT of the middle by more than T and comes back
right of it by more than T (several passes beyond T); it is never within T; the passage frame is unseen (the last seen frame before it 20 or more frames earlier); an unseen
stretch of 20+ frames hides motion; the unwrapped displacement from A to B disagrees with the one the numbers demand (the right wall of cell n at A to the left wall of cell n+1
at B) by more than a quarter cell (a jump of about half a cell cannot be unwrapped safely); the video's wall does not agree with its clean-pass cuts (as steps 17-19).

T = the measurement uncertainty of the slit middle itself: the answer key  found the visible gap in the slit wall centred about
5 px from the BOXL/BOXR midpoint; T = 5 px in cell widths of each video (5 / pitch, about 0.12). Fixed before scoring; no person's cut was read to set it.

Arguments (read from sys.argv by the runner): [--workers 2]
Writes _chain\\v20a0\\<video>.json (changed videos), _step20_rows\\v20a\\<video>.json, step18_brackets_v20a.csv (the tile script's input).
"""
import csv
import json
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps17_run2 as R2
from . import edgesteps17_wall2 as W
from ..edge_crossing.signals import Geometry

NAME = "20_border_reaches_middle"
T_PX = 5.0
MAX_UNSEEN = 20
LEAD = 40
STILL = 6          # v56a: seen frames without motion that end the arrival of the border
MOVE_MIN = 0.5      # v56a: px


def unwrap(u, p):
    x = np.full(len(u), np.nan)
    prev = None
    for i, v in enumerate(u):
        if not np.isfinite(v):
            continue
        if prev is None:
            x[i] = v
        else:
            d = ((v - u[prev] + p / 2) % p) - p / 2
            x[i] = x[prev] + d
        prev = i
    return x


def decide(vw, A, B):
    p = vw.pitch
    T = T_PX / p * p          # in px: T_PX; kept in px for the comparisons, reported in cell widths
    lo, u, _ = vw.window(A - LEAD, B)
    t = np.arange(lo, lo + len(u))
    out = dict(accepted=False, frame=None, T_cells=round(T_PX / p, 3))
    fin = np.isfinite(u)
    ia = [i for i in np.flatnonzero(fin) if t[i] <= A]
    ib = [i for i in np.flatnonzero(fin) if t[i] >= B - 5]
    if not ia or not ib:
        out.update(kind="untracked", reason="the wall is not seen at the bracket's ends")
        return out
    ia, ib = ia[-1], ib[-1]
    x = unwrap(u, p)
    ua, ub = u[ia], u[ib]
    right_a = ua if ua > 0 else ua + p          # right wall of cell n at A
    left_b = ub if ub < 0 else ub - p           # left wall of cell n+1 at B
    need = left_b - right_a
    got = x[ib] - x[ia]
    if abs(got - need) > 0.25 * p:
        out.update(kind="unwrap", reason="the unwrapped motion %.1f px does not match the numbers' %.1f px" % (got, need))
        return out
    b = x - x[ia] + right_a                      # the border n|n+1, px from the slit middle
    for a_, c_ in zip(np.flatnonzero(fin)[:-1], np.flatnonzero(fin)[1:]):
        if t[a_] >= A - 1 and c_ - a_ - 1 >= MAX_UNSEEN and abs(b[c_] - b[a_]) > 0.1 * p:
            out.update(kind="hidden", reason="an unseen stretch %d-%d hides motion" % (t[a_], t[c_]))
            return out
    if b[ia] <= T:
        out.update(kind="not right", reason="the border is not right of the middle by more than T at the bracket start (%.1f px)" % b[ia])
        return out
    seg = [i for i in np.flatnonzero(fin) if t[i] >= A]
    f = None
    for k, i in enumerate(seg):
        if b[i] <= T and all(b[j] <= T for j in seg[k:]):
            f = i
            break
    if f is None:
        out.update(kind="never", reason="the border never stays within T of the middle or left of it")
        return out
    # v56a: the cut is the frame the border is ON the slit middle, not the frame it first comes within T of it. T is the measurement uncertainty of the middle: while the
    # border is still ARRIVING (moving toward the middle) the cut is the first frame it reaches the middle (b <= 0), which lies inside the T band the old rule stopped at
    # (v55a cut 31417 with the border 3.8 px right of the middle; the border is on the middle at 31421). A border that comes to rest within T (it stops moving for STILL seen
    # frames, or turns back) without reaching the middle is not arriving any more: resting within T is then the cut, the first frame within T, as before. The refinement
    # never reaches past a rest, so it cannot skip the presentation that follows.
    k0 = seg.index(f)
    for k in range(k0, len(seg)):
        i = seg[k]
        if b[i] <= 0:
            f = i
            break
        if k > k0 and b[i] > b[seg[k - 1]] + MOVE_MIN:
            break
        if k - k0 >= STILL and b[seg[k - STILL]] - b[i] < MOVE_MIN:
            break
    before = [i for i in seg if t[i] < t[f]]
    if any(b[i] < -T for i in before):
        out.update(kind="several", reason="the border goes left of the middle by more than T and comes back right of it")
        return out
    prev_seen = max([i for i in np.flatnonzero(fin) if i < f], default=None)
    if prev_seen is None or f - prev_seen - 1 >= MAX_UNSEEN:
        out.update(kind="unseen", reason="the frame the border reaches the middle is not seen")
        return out
    on = int(sum(1 for i in seg if abs(b[i]) <= T))
    out.update(accepted=True, frame=int(t[f]), kind="reaches the middle", on_frames=on, gap=int(f - prev_seen - 1),
               reason="the border reaches %.1f px of the middle at %d and stays within T or left of it until the n+1 rest (%d frames within T)" % (b[f], t[f], on))
    return out


def brackets_for(video):
    rows = []
    for lab in ("v19b", "v19a"):
        p = S.OUT / "_step18_rows" / lab / (video + ".json")
        if p.exists():
            rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
            break
    return [r for r in rows if r.get("place_outcome") == "bracket" and not r.get("accepted")]


def one(args):
    video, rec = args
    rp = S.OUT / "_step20_rows" / "v20a" / (video + ".json")
    try:
        chain = json.loads((S.OUT / "_chain" / "v19b" / (video + ".json")).read_text(encoding="utf-8"))
        placed = [q["frame"] for q in chain["placed"]]
        brs = [r for r in brackets_for(video) if not any(r["A"] <= f <= r["B"] for f in placed)]
        res = json.loads(json.dumps(chain))
        rows = []
        if brs:
            agree, why = R2.wall_agrees(video)
            vw = None
            try:
                for r in brs:
                    base = dict(video=video, place_lo=r["place_lo"], place_hi=r["place_hi"], place_outcome="bracket", A=r["A"], B=r["B"], nL=r["nL"], nR=r["nR"],
                                width=r["B"] - r["A"], v19_kind=r.get("kind"))
                    if not agree:
                        d = dict(accepted=False, kind="wall_not_agreeing", reason=why)
                    else:
                        if vw is None:
                            vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
                        d = decide(vw, int(r["A"]), int(r["B"]))
                    rows.append(dict(base, **d))
                    if d["accepted"]:
                        from . import edgesteps7_run as R7
                        mk = R7.marks_in(res, int(r["A"]), int(r["B"]))
                        res["unresolved"] = [x for x in res["unresolved"] if x["frame"] not in mk["unresolved"]]
                        res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                        res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                        res["right_jump_unmatched"] = [x for x in res.get("right_jump_unmatched", []) if x not in mk["right_jump_unmatched"]]
                        res["placed"].append(dict(frame=int(d["frame"]), check=NAME, role="interior", note=d["reason"], bracket=[int(r["A"]), int(r["B"])],
                                                  number_kind="lattice bracket n=%d" % int(r["nL"])))
                        res["placed"].sort(key=lambda q: q["frame"])
            finally:
                if vw is not None:
                    vw.close()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rows), encoding="utf-8")
        if any(x["accepted"] for x in rows):
            from ..edge_crossing import driver6 as D6
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / "v20a0" / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return rows
    except Exception:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return []


def main():
    import collections
    a = sys.argv
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    EC.below_normal()
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / "v19b" / (r["video"] + ".json")).exists()]
    allrows = []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for rows in ex.map(one, jobs, chunksize=4):
            allrows += rows
    keys = ["video", "place_lo", "place_hi", "place_outcome", "A", "B", "nL", "nR", "width", "v19_kind", "accepted", "kind", "reason", "frame", "gap", "on_frames", "T_cells"]
    with open(S.OUT / "step18_brackets_v20a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print("brackets %d, accepted %d, by kind %s" % (len(allrows), sum(r["accepted"] for r in allrows), dict(collections.Counter(r["kind"] for r in allrows))))
    print("accepted by v19 kind:", dict(collections.Counter(r["v19_kind"] for r in allrows if r["accepted"])))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

"""edgesteps 6a: run the chain with step 6 on the trusted videos = version v6a (steps 1 to 5 exactly as v5a, plus step 6).
Pose files and the video images (number reader) only; no database, no pipeline command.

Step 6: a jump that lands with the border past the slit middle is the next area arriving even when shorter than a full area (check 6 =
check 5 without its 0.68 ruler size floor; driver6 lists the candidates), provided the tray ADVANCED. The number guard decides that, with
constants fixed before any scoring (never tuned on the person's cuts, which are not read here):
  - the rest runs (the reader's own 'usable' test, runs of 15+ frames, gaps up to 6 frames merged) immediately before and immediately after the
    jump, searched inside the chain stretch the jump lies in (bounded by the neighbouring placed cuts) and at most WINDOW frames from the jump;
  - each is read with the reader unchanged (up to 6 frames, margin 8, 60 percent, 3 frames);
  - ACCEPT when the run before reads n and the run after reads n+1 ('read both'), or when the run before cannot be read (or there is none),
    the count from the start is known up to the candidate and says n, and the run after reads n+1 ('count + read');
  - DECLINE otherwise: after-run missing or unreadable, same number on both sides (flicker), numbers not consecutive, a read before the jump that
    differs from the count, or another tray-change candidate (an unplaced tray change, a lost left edge, a right-corner jump that counts, tracking
    lost while the tray moved) between the two runs (the n to n+1 change would then not be shown to be this jump). Declined = stays unresolved.
An accepted candidate moves from `unresolved` to `placed` (check 6_landed_by_number); candidates are processed in time order, so an accepted cut
extends the count for the next. Nothing else in the chain changes (checked against the stored v5a chain).

Arguments (read from sys.argv by the runner): --label v6a [--redo] [--workers 3] [--check-v5a]
Writes <steps folder>\\_chain\\<label>\\<video>.json and step6_candidates_<label>.csv (one row per candidate with its reads and the decision).
"""
import csv
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S

WINDOW = 900     # frames either side of the jump searched for the adjacent rest runs (as nextsteps_lib)


def count_before(out, pa):
    """the number of the segment that starts at placed cut pa, counted from the start: known only while the first cut is placed (F1) and every
    stretch before it is clean; else None"""
    from ..edge_crossing import driver6 as D6
    st = D6.stretches(out)
    if not st or not out["placed"]:
        return None
    cuts = sorted(out["placed"], key=lambda q: q["frame"])
    if not (cuts[0]["role"] == "first" and cuts[0]["check"].startswith("F1")):
        return None
    for i, s_ in enumerate(st):
        if s_["a"] == pa:
            return i + 1 if all(x["clean"] for x in st[:i]) else None
    return None


def marks_between(out, lo, hi, skip):
    """every tray-change candidate of the chain strictly inside (lo, hi) other than the jump `skip`: unplaced tray changes, lost-edge runs, right-corner
    jumps that count, tracking lost while the tray moved, placed interior cuts"""
    m = []
    for u in out["unresolved"]:
        if u["frame"] != skip and lo < u["frame"] < hi:
            m.append(("unplaced tray change", u["frame"]))
    for a, b in out.get("lost_runs", []) + out.get("lost_motion", []):
        if a < hi and b > lo:
            m.append(("left edge lost / tracking lost while the tray moved", a))
    for f in out.get("right_jump_unmatched", []):
        if lo < f < hi:
            m.append(("right-corner jump that counts", f))
    for q in out["placed"]:
        if lo < q["frame"] < hi:
            m.append(("placed cut", q["frame"]))
    return m


def gate(ctx, out, cand):
    """-> (accept: bool, kind, reason, info) for one candidate"""
    from ..edge_crossing import driver6 as D6
    from .nextsteps_lib import runs_in
    s = cand["jump"]
    cuts = sorted(q["frame"] for q in out["placed"])
    before = [f for f in cuts if f < s]
    after = [f for f in cuts if f > s]
    pa = before[-1] if before else None
    nb = after[0] if after else None
    lo = max(pa if pa is not None else 0, s - WINDOW)
    hi = min(nb if nb is not None else len(ctx.mask), s + WINDOW)
    runs = runs_in(ctx.mask, lo, hi)
    runsL = [r for r in runs if r[1] < s]
    runsR = [r for r in runs if r[0] > s]
    L = runsL[-1] if runsL else None
    R = runsR[0] if runsR else None
    info = dict(pa=pa, nb=nb, runL=L, runR=R, readL=None, readR=None, count=None)
    if R is None:
        return False, "", "no rest run after the jump", info
    reads = ctx.read_runs([r for r in (L, R) if r is not None])
    rR = reads[-1]
    rL = reads[0] if L is not None else None
    info["readR"] = int(rR["read"]) if rR["decided"] else None
    info["readL"] = int(rL["read"]) if (rL is not None and rL["decided"]) else None
    if not rR["decided"]:
        return False, "", "the rest run after the jump cannot be read", info
    k = count_before(out, pa) if pa is not None else None
    info["count"] = k
    if info["readL"] is not None:
        n = info["readL"]
        if k is not None and n != k:
            return False, "", "the number before the jump (%d) differs from the count (%d)" % (n, k), info
        if info["readR"] == n:
            return False, "", "same number on both sides (%d): not a tray change" % n, info
        if info["readR"] != n + 1:
            return False, "", "numbers %d then %d are not consecutive" % (n, info["readR"]), info
        other = marks_between(out, L[1], R[0], s)
        kind = "read both"
    else:
        if k is None:
            return False, "", "the run before the jump cannot be read (or there is none) and the count from the start is unknown", info
        n = k
        if info["readR"] != n + 1:
            return False, "", "count says %d before the jump, the run after reads %d" % (n, info["readR"]), info
        other = marks_between(out, pa, R[0], s)
        kind = "count + read"
    if other:
        return False, "", "another tray-change candidate between the two runs (%s at %d)" % other[0], info
    return True, kind, "", info


def one(args):
    video, rec, label, model, redo = args
    out_p = S.OUT / "_chain" / label / (video + ".json")
    if out_p.exists() and not redo:
        return video, "skip", []
    try:
        from ..edge_crossing import driver6 as D6
        p = EC.get_pose(video, rec["pose_path"])
        res = D6.segment_video(p, delta=0)
        rows = []
        ctx = None
        accepted = 0
        for cand in sorted(res["candidates6"], key=lambda c: c["jump"]):
            if ctx is None:
                from . import nextsteps_lib as NL
                ctx = NL.VideoCtx(rec, model)
            ok, kind, why, info = gate(ctx, res, cand)
            cand.update(accepted=bool(ok), kind=kind, reason=why, **{k: info[k] for k in ("readL", "readR", "count")})
            rows.append(dict(video=video, jump=cand["jump"], cut=cand["frame"], size_r=cand["size_r"], accepted=bool(ok), kind=kind, reason=why,
                             runL=info["runL"], runR=info["runR"], readL=info["readL"], readR=info["readR"], count=info["count"]))
            if ok:
                res["unresolved"] = [u for u in res["unresolved"] if u["frame"] != cand["jump"]]
                res["placed"].append(dict(frame=cand["frame"], check="6_landed_by_number", role="interior", note=cand["note"], jump=cand["jump"], number_kind=kind))
                res["placed"].sort(key=lambda q: q["frame"])
                accepted += 1
        res["stretches"] = D6.stretches(res)
        res["video"] = video
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        os.replace(tmp, out_p)
        return video, "ok", rows
    except Exception:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error", []


def check_v5a(n=12):
    """driver6 (before any acceptance) must give exactly the stored v5a chain"""
    from ..edge_crossing import driver6 as D6
    bad = 0
    for r in S.trusted()[:n]:
        res = D6.segment_video(EC.get_pose(r["video"], r["pose_path"]), delta=0)
        res["stretches"] = D6.stretches(res)
        old = json.loads((S.OUT / "_chain" / "v5a" / (r["video"] + ".json")).read_text(encoding="utf-8"))
        same = all(res[k] == old[k] for k in ("placed", "unresolved", "right_jump_unmatched", "right_jump_flicker", "lost_runs", "lost_motion", "stretches"))
        bad += (not same)
        print(r["video"], "same as stored v5a" if same else "DIFFERENT", "candidates:", len(res["candidates6"]))
    print("different:", bad)


def main():
    a = sys.argv
    if "--check-v5a" in a:
        return check_v5a()
    from . import edgesteps_numbers as EN
    label = a[a.index("--label") + 1]
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    EC.below_normal()
    sp = S.reader_split()
    jobs = [(r["video"], r, label, EN.model_name(r["video"], sp), redo) for r in S.trusted()]
    t0 = time.time()
    counts, allrows = {}, []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for v, st, rows in ex.map(one, jobs, chunksize=2):
            counts[st] = counts.get(st, 0) + 1
            allrows += rows
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))
    path = S.OUT / ("step6_candidates_%s.csv" % label)
    if allrows or not path.exists():
        keys = ["video", "jump", "cut", "size_r", "accepted", "kind", "reason", "runL", "runR", "readL", "readR", "count"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(sorted(allrows, key=lambda r: (r["video"], r["jump"])))
    print("candidates:", len(allrows), "accepted:", sum(r["accepted"] for r in allrows))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

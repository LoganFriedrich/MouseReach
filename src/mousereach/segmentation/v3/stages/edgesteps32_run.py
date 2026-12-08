"""edgesteps 32: first cut by following the leading wall of area 1 BACK from the first reading of 1 until it ENTERS the track = version v32a (on v31a).

Shared cause (leftover sheets v31a, first cuts, sheets 001-003 by eye): before area 1 the slit faces the plain plate, and the wall tracker reports a steady spurious ridge there
(a flat trace near -0.45 or +0.4 cell widths). When area 1 arrives its leading wall enters the track with a JUMP (it appears at about +0.4 to +0.5) and slides through the middle
at the person's cut. Unwrapping modulo the pitch (steps 22/23) joins the plate's ridge to the real wall (they are about one pitch apart) and so loses the passage.
Statement: take the first wall-placed reading (v19a/v19b runs) of the video; it must read 1 with nothing read before; B = its start. Follow the wall track BACK from B over seen
frames while each raw step (not modulo the pitch) is at most STEP_MAX = 0.25 cell widths and no unseen gap reaches 20 frames; where that chain starts is the wall's ENTRY.
The wall must enter right of the middle by more than T (5 px), never go left of -T before coming within T, and the first cut is the first frame within T after which it stays
within T or left of it until B (step 20's rule); the passage seen; step 21's wall test on [entry, B]. Constants are those of steps 20 and 21; nothing new fitted.
Only videos with no first cut in v31a.

Arguments (read from sys.argv by the runner): run | numbers13 | finalize
"""
import csv
import json
import shutil
import sys
import traceback
import zlib
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps_numbers as EN

LOOK = 900
STEP_MAX = 0.25


def first_run(video):
    for lab in ("v19b", "v19a"):
        p = S.OUT / "_step18_rows" / lab / (video + ".json")
        if p.exists():
            R = sorted([r for r in json.loads(p.read_text(encoding="utf-8"))["runs"] if r["decided"]], key=lambda r: r["start"])
            return R[0] if R else None
    return None


def first_cut(vw, B):
    from . import edgesteps20_run as E20
    from . import edgesteps21_run as E21
    p, T = vw.pitch, E20.T_PX
    lo, u, _ = vw.window(max(0, B - LOOK), B)
    t = np.arange(lo, lo + len(u))
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size < 10 or fin[-1] < len(u) - 5:
        return None, "the wall is not seen at the first reading of 1"
    k = len(fin) - 1
    while k > 0:
        a, b = fin[k - 1], fin[k]
        if b - a - 1 >= E20.MAX_UNSEEN or abs(u[b] - u[a]) > STEP_MAX * p:
            break
        k -= 1
    chain = fin[k:]
    entry = chain[0]
    if t[entry] <= lo and lo > 0:
        return None, "no entry of the wall within %d frames before the first 1" % LOOK
    if u[entry] <= T:
        return None, "the wall does not enter right of the middle (enters at %.2f cells)" % (u[entry] / p)
    if u[chain[-1]] > T:
        return None, "the wall is still right of the middle at the first 1"
    f = None
    for kk, i in enumerate(chain):
        if u[i] <= T and all(u[j] <= T for j in chain[kk:]):
            f = i
            break
    if f is None:
        return None, "never stays within T"
    if any(u[i] < -T for i in chain if i < f):
        return None, "several passes beyond T"
    ok, why = E21.wall_quality(vw, int(t[entry]) + E21.LEAD, B)
    if not ok:
        return None, "wall test from the entry at %d: %s" % (t[entry], why)
    return int(t[f]), "leading wall of area 1 enters at %d (%.2f cells), reaches the middle at %d; %s" % (t[entry], u[entry] / p, t[f], why)


def one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import edgesteps17_wall2 as W
        from ..edge_crossing.signals import Geometry
        chain = json.loads((S.OUT / "_chain" / "v31a" / (video + ".json")).read_text(encoding="utf-8"))
        if "first" in {q.get("role") for q in chain["placed"]}:
            return []
        r0 = first_run(video)
        if r0 is None:
            return [dict(video=video, accepted=False, reason="no wall-placed reading")]
        if r0["read"] != 1:
            return [dict(video=video, accepted=False, reason="the first reading is %d, not 1" % r0["read"])]
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        try:
            f, why = first_cut(vw, int(r0["start"]))
        finally:
            vw.close()
        placed = [q["frame"] for q in chain["placed"]]
        if f is not None and placed and f >= min(placed):
            f, why = None, "the passage is after a placed cut"
        if f is None:
            return [dict(video=video, accepted=False, frame=None, B=int(r0["start"]), reason=why)]
        from ..edge_crossing import driver6 as D6
        res = json.loads(json.dumps(chain))
        res["placed"].append(dict(frame=f, check="32_first_wall_entry_passage", role="first", note=why, bracket=[max(0, f - 100), int(r0["start"])]))
        res["placed"].sort(key=lambda q: q["frame"])
        res["stretches"] = D6.stretches(res)
        op = S.OUT / "_chain" / "v32a0" / (video + ".json")
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res), encoding="utf-8")
        return [dict(video=video, accepted=True, frame=f, B=int(r0["start"]), reason=why)]
    except Exception:
        return [dict(video=video, accepted=False, reason="ERROR " + traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / "v31a" / (r["video"] + ".json")).exists()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / "step32_v32a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "accepted", "frame", "B", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / "step18_brackets_v32a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r["accepted"]:
                w.writerow([r["video"], "bracket", "True", r["frame"], max(0, r["frame"] - 100), r["B"], 0, 1, "", ""])
    print("videos without a first cut: %d, placed %d" % (len(rows), sum(r["accepted"] for r in rows)))
    print(dict(collections.Counter(r["reason"].split(":")[0].split("(")[0][:55] for r in rows if not r["accepted"])))


def cmd_numbers13():
    from . import edgesteps31_run as E31
    src = E31.n13_one.__code__
    sp = S.reader_split()
    recs = {r["video"]: r for r in S.trusted()}
    vids = [p.stem for p in (S.OUT / "_chain" / "v32a0").glob("*.json")]
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for v, a, b in ex.map(n13, [(v, recs[v], EN.model_name(v, sp)) for v in vids]):
            print(v, a, b)


def n13(args):
    video, rec, model = args
    from . import edgesteps30_numbers as E30
    try:
        EC.below_normal()
        chain = json.loads((S.OUT / "_chain" / "v32a1" / (video + ".json")).read_text(encoding="utf-8"))
        nums = json.loads((S.OUT / "_numbers" / "v32a1" / (video + ".json")).read_text(encoding="utf-8"))
        todo = []
        for i, st in enumerate(chain["stretches"]):
            if st["clean"]:
                r = nums["stretches"].get(str(i))
                if r is not None and not r["decided"]:
                    todo.append(("stretch", str(i), None, int(st["a"]), int(st["b"]), zlib.crc32(video.encode()) * 7 + int(st["a"])))
            else:
                sub = nums["sub"].get(str(i))
                if sub:
                    for t, x in enumerate(sub["subs"]):
                        if not x["decided"]:
                            todo.append(("sub", str(i), t, int(x["a"]), int(x["b"]), zlib.crc32(video.encode()) * 11 + int(x["a"])))
        n = 0
        if todo:
            rd = E30.Reader(rec, model)
            try:
                for kind, i, t, a, b, seed in todo:
                    r = rd.read_stretch13(a, b, seed)
                    if not r["decided"]:
                        continue
                    n += 1
                    new = dict(n_frames=r["n_frames"], read=r["read"], margin=r["margin"], agree=r["agree"], decided=True, frames=r["frames"], step13=True, step13_note=r["note"])
                    if kind == "stretch":
                        nums["stretches"][i] = new
                    else:
                        sub = nums["sub"][i]["subs"][t]
                        new.update(a=sub["a"], b=sub["b"])
                        nums["sub"][i]["subs"][t] = new
            finally:
                rd.close()
        out = S.OUT / "_numbers" / "v32a2" / (video + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nums), encoding="utf-8")
        return video, len(todo), n
    except Exception:
        return video, -1, traceback.format_exc()[-200:]


def cmd_finalize():
    changed = {p.stem for p in (S.OUT / "_chain" / "v32a0").glob("*.json")}
    dc, dn = S.OUT / "_chain" / "v32a", S.OUT / "_numbers" / "v32a"
    dc.mkdir(parents=True, exist_ok=True)
    dn.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / "v31a").glob("*.json"):
        v = p.stem
        if v in changed:
            shutil.copyfile(S.OUT / "_chain" / "v32a1" / (v + ".json"), dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / "v32a2" / (v + ".json"), dn / (v + ".json"))
        else:
            shutil.copyfile(p, dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / "v31a" / (v + ".json"), dn / (v + ".json"))
    print("videos with a new cut", len(changed))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    {"run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

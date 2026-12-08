"""edgesteps 40: the last cut when the tray end is not a bright gap = version v40a (on v36f). No person's cut is read.

Shared cause (v36f leftover sheets 008-011, last cuts; step34b_v33c.csv 'a wall passes the middle after it'): the area in front near the end is proven (the last reading n, or all
20 earlier cuts: n = 20) and the walls keep passing the middle after it, but the tray end shows no bright gap (the next mouse's tray follows, or a grey end), so steps 11, 22, 24,
26 and 27, which wait for 'no lattice after', refuse. By the definition, the last cut is where the trailing wall of area 20 passes the middle; borders n|n+1 ... 19|20 pass
before it.
Statement: from S (the end of the last reading n, or the last placed cut + 30 when all 20 earlier cuts are placed: n = 20), follow the wall unwrapped (edgesteps20.unwrap); the
borders n|n+1, ..., 20|end are the right wall of cell n at S and the walls 1, 2, ... pitches right of it. Each of the k = 21 - n borders must cross the middle (step 20's rule: the
first frame within T after which it stays within T or left of it for STAY = 300 frames or to the end of the recording), in order, never left of -T and back before it, the
frame seen; step 21's wall test on [S, the last crossing]. The k-1 interior crossings are cuts n+1 ... 20 and the last is the last cut. Only videos with no last cut in v36f.

Arguments (read from sys.argv by the runner): run | numbers13 | finalize
"""
import csv
import json
import shutil
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S

BASE = "v36f"
LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v40a"
STAY = 300
PER_AREA = 2600


def start_of(video, chain):
    from . import edgesteps33_run as E33
    roles = [q.get("role") for q in chain["placed"]]
    placed = sorted(q["frame"] for q in chain["placed"])
    d = E33.runs_of(video)
    R = sorted([r for r in d["runs"] if r["decided"]], key=lambda r: r["start"]) if d else []
    if R and (not placed or R[-1]["end"] > placed[-1]):
        return int(R[-1]["end"]), int(R[-1]["read"]), "last reading %d" % R[-1]["read"]
    if "first" in roles and len(placed) == 20:
        return placed[-1] + 30, 20, "count: 20 cuts placed"
    return None, None, None


def resolve(vw, S0, n):
    from . import edgesteps20_run as E20
    from . import edgesteps21_run as E21
    p, T = vw.pitch, E20.T_PX
    k = 21 - n
    if k < 1:
        return None, "area %d" % n
    hi = min(vw.n - 1, S0 + k * PER_AREA + STAY)
    lo, u, _ = vw.window(S0, hi)
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size < 10 or fin[0] > 5:
        return None, "the wall is not seen at the start"
    x = E20.unwrap(u, p)
    ia = fin[0]
    right_a = u[ia] if u[ia] > 0 else u[ia] + p
    cuts = []
    for j in range(k):
        b = x - x[ia] + right_a + j * p
        f = None
        for kk, i in enumerate(fin):
            if b[i] > T:
                continue
            win = [jj for jj in fin[kk:] if jj <= i + STAY]
            if all(b[jj] <= T for jj in win) and (i + STAY <= len(u) - 1 or hi == vw.n - 1):
                f = i
            break
        if f is None:
            return None, "border %d of %d does not pass and stay" % (j + 1, k)
        if any(b[i] < -T for i in fin if i < f):
            return None, "border %d passes back" % (j + 1)
        prev = max([i for i in fin if i < f], default=None)
        if prev is None or f - prev - 1 >= E20.MAX_UNSEEN:
            return None, "border %d's passage is not seen" % (j + 1)
        cuts.append(int(lo + f))
    if any(c2 <= c1 for c1, c2 in zip(cuts, cuts[1:])):
        return None, "crossings not in order"
    # at the tray end fewer than three cells are in the band, so the pitch part of step 21's test cannot be measured; only its seen share and continuity apply
    l2, u2, _ = vw.window(S0, cuts[-1])
    f2 = np.flatnonzero(np.isfinite(u2))
    seen = float(np.mean(np.isfinite(u2)))
    st = [abs(((u2[b_] - u2[a_] + p / 2) % p) - p / 2) for a_, b_ in zip(f2[:-1], f2[1:])]
    if seen < E21.SEEN_MIN:
        return None, "wall test: seen on %.0f%%" % (100 * seen)
    if st and max(st) > E21.STEP_MAX * p:
        return None, "wall test: the wall jumps %.2f cell widths" % (max(st) / p)
    why = "seen %.2f" % seen
    return cuts, "%d crossings after area %d; the trailing wall of 20 passes at %d" % (k, n, cuts[-1])


def one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import edgesteps17_wall2 as W
        from ..edge_crossing.signals import Geometry
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        if "last" in {q.get("role") for q in chain["placed"]}:
            return []
        S0, n, how = start_of(video, chain)
        if S0 is None:
            return [dict(video=video, accepted=False, reason="the area in front near the end is not proven")]
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        try:
            cuts, why = resolve(vw, S0, n)
        finally:
            vw.close()
        if cuts is None:
            return [dict(video=video, accepted=False, n=n, reason="%s; %s" % (how, why))]
        from ..edge_crossing import driver6 as D6
        res = json.loads(json.dumps(chain))
        for j, f in enumerate(cuts):
            last = j == len(cuts) - 1
            res["placed"].append(dict(frame=f, check="40_tray_end_by_count", role="last" if last else "interior", note="%s; %s" % (how, why), bracket=[S0, f + STAY]))
        res["placed"].sort(key=lambda q: q["frame"])
        res["stretches"] = D6.stretches(res)
        op = S.OUT / "_chain" / (LABEL + "0") / (video + ".json")
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res), encoding="utf-8")
        return [dict(video=video, accepted=True, n=n, cuts=cuts, reason="%s; %s" % (how, why))]
    except Exception:
        return [dict(video=video, accepted=False, reason="ERROR " + traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / ("step40_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "accepted", "n", "cuts", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / ("step18_brackets_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r["accepted"]:
                for j, f in enumerate(r["cuts"]):
                    w.writerow([r["video"], "bracket", "True", f, max(0, f - 300), f + 300, r["n"] + j, r["n"] + j + 1, "", ""])
    print("videos without a last cut %d, accepted %d, cuts %d" % (len(rows), sum(r["accepted"] for r in rows), sum(len(r["cuts"]) for r in rows if r["accepted"])))
    for r in rows:
        print("  ", r["video"], r["accepted"], r.get("cuts"), r["reason"][:110])


def cmd_numbers13():
    sys.argv += ["--label", LABEL]
    from . import edgesteps33_run as E33
    E33.LABEL = LABEL
    E33.cmd_numbers13()


def cmd_finalize():
    changed = {p.stem for p in (S.OUT / "_chain" / (LABEL + "0")).glob("*.json")}
    dc, dn = S.OUT / "_chain" / LABEL, S.OUT / "_numbers" / LABEL
    dc.mkdir(parents=True, exist_ok=True)
    dn.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / BASE).glob("*.json"):
        v = p.stem
        if v in changed:
            shutil.copyfile(S.OUT / "_chain" / (LABEL + "1") / (v + ".json"), dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / (LABEL + "2") / (v + ".json"), dn / (v + ".json"))
        else:
            shutil.copyfile(p, dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / BASE / (v + ".json"), dn / (v + ".json"))
    print("videos with a new cut", len(changed))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    {"run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

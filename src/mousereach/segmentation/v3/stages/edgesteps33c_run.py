"""edgesteps 33c: the project's answer 2 without the wall requirement = version v33c (on v33a). No person's cut is read.

The recording ends with an area still in front of the slit: the area must be PROVEN - by the last wall-placed reading n (v19a/v19b runs; its end S after every placed cut) or
by count (first cut and all 19 interior cuts placed: area 20, S = the last + 30) - and no wall may pass the middle leftward from S to the end (crossings with hysteresis T; an
unseen wall passes nothing). The wall need not be seen. The cut is the last frame of the recording; it ends segment n. For n < 20 the cuts of the areas never shown stay
absent (those segments go to a person). Only videos whose v33a chain has no last cut.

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
from . import edgesteps_numbers as EN

LABEL, BASE = "v33c", "v33a"


def one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import cutkey_lib as K
        from . import edgesteps17_wall2 as W
        from . import edgesteps20_run as E20
        from . import edgesteps33_run as E33
        from ..edge_crossing.signals import Geometry
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        roles = [q.get("role") for q in chain["placed"]]
        if "last" in roles:
            return []
        placed = sorted(q["frame"] for q in chain["placed"])
        d = E33.runs_of(video)
        R = sorted([r for r in d["runs"] if r["decided"]], key=lambda r: r["start"]) if d else []
        S0, n, how = None, None, None
        if R and (not placed or R[-1]["end"] > placed[-1]):
            S0, n, how = int(R[-1]["end"]), int(R[-1]["read"]), "last reading %d" % R[-1]["read"]
        elif "first" in roles and len(placed) == 20:
            S0, n, how = placed[-1] + 30, 20, "count: 20 cuts placed"
        if S0 is None:
            return [dict(video=video, accepted=False, reason="the area in front at the end is not proven")]
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        try:
            end = vw.n - 1
            lo, u, pit = vw.window(S0, end)
            cr = [c for c in K.crossings(u, pit, lo, H=E20.T_PX) if c["dir"] == "left"]
        finally:
            vw.close()
        if cr:
            return [dict(video=video, accepted=False, n=n, reason="%s; a wall passes the middle at %d after it" % (how, cr[0]["frame"]))]
        from ..edge_crossing import driver6 as D6
        res = json.loads(json.dumps(chain))
        res["placed"].append(dict(frame=int(end), check="34b_last_frame_area_in_front", role="last" if n == 20 else "interior",
                                  note="%s; area %d in front at the end of the recording" % (how, n), bracket=[max(0, end - 300), end]))
        res["placed"].sort(key=lambda q: q["frame"])
        res["stretches"] = D6.stretches(res)
        op = S.OUT / "_chain" / (LABEL + "0") / (video + ".json")
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res), encoding="utf-8")
        return [dict(video=video, accepted=True, n=n, frame=end, reason="%s; area %d in front at the end" % (how, n))]
    except Exception:
        return [dict(video=video, accepted=False, reason="ERROR " + traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / BASE / (r["video"] + ".json")).exists()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / "step34b_v33c.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "accepted", "n", "frame", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / "step18_brackets_v33c.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r["accepted"]:
                w.writerow([r["video"], "bracket", "True", r["frame"], max(0, r["frame"] - 300), r["frame"], r["n"], "", "", ""])
    print("videos without a last cut %d, placed %d (area 20: %d, earlier: %d)" % (len(rows), sum(r["accepted"] for r in rows),
                                                                                 sum(r["accepted"] and r.get("n") == 20 for r in rows), sum(r["accepted"] and r.get("n") != 20 for r in rows)))
    print(dict(collections.Counter(r["reason"].split(";")[-1].split(" at ")[0].strip()[:50] for r in rows if not r["accepted"])))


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

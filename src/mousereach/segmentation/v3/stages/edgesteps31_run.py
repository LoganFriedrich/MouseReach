"""edgesteps 31: the full reading chain (original reader on the wall-placed crop, then the step-13 stretch reader of edgesteps30_numbers: original frames, step-9 still
runs, wall-placed still runs, every decided source agreeing) used where the BRACKETS are built = version v31a (on v30a). No person's cut is read.

Runs: the wall-still runs of every unplaced stretch, as read by v19a / v19b (_step18_rows; the original reader on the wall-placed crop). A run that reading could not decide is
now read by edgesteps30_numbers.Reader.read_stretch13 on [start, end]. Brackets = two adjacent decided runs reading n and n+1 (numbers never falling in the place), with no placed
cut of v30a inside; only NEW brackets (at least one end newly read) are resolved, by the chain's steps unchanged, in order:
  steps 17/18 as v19b (edgesteps19b_run.resolve_c: one passage, no rest near the middle looked from 80 frames before) ->
  step 20 (edgesteps20_run.decide) where the wall agrees with the video's clean-pass cuts -> step 21 (wall test, then step 20's decide) where it does not.
Numbers afterwards: edgesteps_numbers (v31a0), edgesteps9_numbers (v31a1), then the step-13 reader on every stretch still unread in the changed videos (v31a2); finalize on v30a.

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

KEYS = ["video", "A", "B", "nL", "nR", "new_left", "new_right", "accepted", "step", "kind", "reason", "frame"]


def rows_of(video):
    for lab in ("v19b", "v19a"):
        p = S.OUT / "_step18_rows" / lab / (video + ".json")
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def resolve_chain(vw, video, A, B):
    from . import edgesteps19b_run as R19B
    from . import edgesteps17_run2 as R2
    from . import edgesteps20_run as E20
    from . import edgesteps21_run as E21
    agree, _ = R2.wall_agrees(video)
    if agree:
        r = R19B.resolve_c(vw, A, B)
        if r["accepted"]:
            return r, "18"
        d = E20.decide(vw, A, B)
        return d, "20"
    ok, why = E21.wall_quality(vw, A, B)
    if not ok:
        return dict(accepted=False, kind="wall_test_failed", reason=why), "21"
    return E20.decide(vw, A, B), "21"


def one(args):
    video, rec, model = args
    try:
        EC.below_normal()
        d = rows_of(video)
        if d is None:
            return []
        chain = json.loads((S.OUT / "_chain" / "v30a" / (video + ".json")).read_text(encoding="utf-8"))
        placed = [q["frame"] for q in chain["placed"]]
        runs = sorted(d["runs"], key=lambda r: r["start"])
        old_pairs = {(int(r["A"]), int(r["B"])) for r in d["rows"] if r.get("place_outcome") == "bracket"}
        und = [r for r in runs if not r["decided"]]
        if not und:
            return []
        from . import edgesteps30_numbers as E30
        rd = E30.Reader(rec, model)
        out = []
        try:
            for r in und:
                x = rd.read_stretch13(int(r["start"]), int(r["end"]), zlib.crc32(video.encode()) * 17 + int(r["start"]))
                if x["decided"]:
                    r["decided"], r["read"], r["new"] = True, int(x["read"]), True
            res = None
            places = sorted({(r["place_lo"], r["place_hi"]) for r in runs})
            for lo, hi in places:
                D = [r for r in runs if r["place_lo"] == lo and r["place_hi"] == hi and r["decided"]]
                seq = [r["read"] for r in D]
                if any(b < a for a, b in zip(seq, seq[1:])):
                    continue
                for L, R in zip(D, D[1:]):
                    if R["read"] != L["read"] + 1:
                        continue
                    A, B = int(L["end"]), int(R["start"])
                    if (A, B) in old_pairs or any(A <= f <= B for f in placed):
                        continue
                    if not (L.get("new") or R.get("new")):
                        continue
                    rr, step = resolve_chain(rd.vw, video, A, B)
                    row = dict(video=video, A=A, B=B, nL=L["read"], nR=R["read"], new_left=bool(L.get("new")), new_right=bool(R.get("new")), accepted=bool(rr["accepted"]),
                               step=step, kind=rr.get("kind"), reason=rr.get("reason", "")[:200], frame=rr.get("frame"))
                    out.append(row)
                    if rr["accepted"]:
                        if res is None:
                            res = json.loads(json.dumps(chain))
                        res["placed"].append(dict(frame=int(rr["frame"]), check="31_step%s_on_step13_window" % step, role="interior", note=rr.get("reason", ""), bracket=[A, B],
                                                  number_kind="step-13 window n=%d" % L["read"]))
                        placed.append(int(rr["frame"]))
        finally:
            rd.close()
        if res is not None:
            from ..edge_crossing import driver6 as D6
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / "v31a0" / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        newly = sum(1 for r in und if r.get("new"))
        return out + [dict(video=video, kind="__runs__", A=len(und), B=newly)]
    except Exception:
        return [dict(video=video, kind="ERROR", reason=traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    sp = S.reader_split()
    recs = [r for r in S.trusted() if (S.OUT / "_chain" / "v30a" / (r["video"] + ".json")).exists()]
    jobs = [(r["video"], r, EN.model_name(r["video"], sp)) for r in recs]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs):
            rows += rr
    stats = [r for r in rows if r.get("kind") == "__runs__"]
    err = [r for r in rows if r.get("kind") == "ERROR"]
    br = [r for r in rows if r.get("kind") not in ("__runs__", "ERROR")]
    with open(S.OUT / "step18_brackets_v31a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, KEYS + ["place_outcome", "gap", "on_frames"], extrasaction="ignore")
        w.writeheader()
        for r in br:
            w.writerow(dict(r, place_outcome="bracket", gap="", on_frames=""))
    print("undecided runs re-read %d, newly read %d; new brackets (new numbered windows) %d; accepted %d by step %s; kinds %s; errors %d" % (
        sum(r["A"] for r in stats), sum(r["B"] for r in stats), len(br), sum(r["accepted"] for r in br),
        dict(collections.Counter(r["step"] for r in br if r["accepted"])), dict(collections.Counter(r["kind"] for r in br)), len(err)))
    for e in err[:5]:
        print("ERROR", e["video"], e["reason"])


def n13_one(args):
    video, rec, model = args
    from . import edgesteps30_numbers as E30
    try:
        EC.below_normal()
        chain = json.loads((S.OUT / "_chain" / "v31a1" / (video + ".json")).read_text(encoding="utf-8"))
        nums = json.loads((S.OUT / "_numbers" / "v31a1" / (video + ".json")).read_text(encoding="utf-8"))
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
        out = S.OUT / "_numbers" / "v31a2" / (video + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nums), encoding="utf-8")
        return video, len(todo), n
    except Exception:
        return video, -1, traceback.format_exc()[-200:]


def cmd_numbers13():
    sp = S.reader_split()
    recs = {r["video"]: r for r in S.trusted()}
    vids = [p.stem for p in (S.OUT / "_chain" / "v31a0").glob("*.json")]
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for v, a, b in ex.map(n13_one, [(v, recs[v], EN.model_name(v, sp)) for v in vids]):
            print(v, a, b)


def cmd_finalize():
    changed = {p.stem for p in (S.OUT / "_chain" / "v31a0").glob("*.json")}
    dc, dn = S.OUT / "_chain" / "v31a", S.OUT / "_numbers" / "v31a"
    dc.mkdir(parents=True, exist_ok=True)
    dn.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / "v30a").glob("*.json"):
        v = p.stem
        if v in changed:
            shutil.copyfile(S.OUT / "_chain" / "v31a1" / (v + ".json"), dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / "v31a2" / (v + ".json"), dn / (v + ".json"))
        else:
            shutil.copyfile(p, dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / "v30a" / (v + ".json"), dn / (v + ".json"))
    print("videos with a new cut", len(changed))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    {"run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

"""edgesteps 16a: step 16 on the stored chain of v11a = version v16a (nothing of v11a re-run; the person's cuts are NOT read here).

Step 16 (one statement): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly one real tray change happened; if the border between
the two scoring areas is parked clearly RIGHT of the slit middle (every frame of every parked stretch at least 0.10 ruler right of it, however long) and then passes the middle
ONCE, SEEN (unseen gap under 20 frames), and stays left until the n+1 stretch, the cut is the frame it passes the middle. A border that rests on the middle (within 0.10 ruler) or
crosses more than once stays with a person. This replaces step 7b's pause limit (15 frames) and step 8's refusal; the geometry is edge_crossing\\check_passage_parked_right.py.

Brackets are found exactly as in step 12 / step 7b: places = stretches of the stored chain not clean after the number-based merge (chain_stretches_v11a.csv) and the parts before the
first / after the last placed cut; rest runs read by the original reader, and by step 9 where it cannot read (edgesteps12_run's reading); a bracket = two ADJACENT readable runs
reading n and n+1. An accepted bracket places a cut (check 16_passage_after_parked_right) and clears the chain's marks inside it, as step 7.
Only videos where a cut is placed are written (_chain\\v16a0); edgesteps16_finalize.py assembles _chain\\v16a and _numbers\\v16a (changed videos: new numbers; every other video: the
v11a files copied unchanged).

Arguments (read from sys.argv by the runner): [--label v16a] [--base v11a] [--redo] [--workers 3]
Writes <steps folder>\\_chain\\<label>0\\<video>.json (changed videos only), step16_brackets_<label>.csv (one row per bracket and per place with no bracket).
"""
import csv
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps7_run as R7
from . import nextsteps_lib as NL

KEYS = ["video", "place_kind", "place_lo", "place_hi", "n_runs", "n_readable", "n_step9_reads", "reads", "place_outcome", "A", "B", "nL", "nR", "step9_L", "step9_R", "width",
        "accepted", "kind", "reason", "frame", "gap", "pause", "m_frames", "flickers", "visits", "pauses", "parked_right", "slide_from", "corners"]


def compute(video, rec, model, clean_post, base):
    """-> (chain dict with the step-16 cuts, bracket rows); writes nothing"""
    from . import edgesteps10_run as R10
    from ..edge_crossing import check_passage_parked_right as C16
    from ..edge_crossing import driver6 as D6
    chain = json.loads((S.OUT / "_chain" / base / (video + ".json")).read_text(encoding="utf-8"))
    res = json.loads(json.dumps(chain))
    rows = []
    ctx = None
    ctx9 = [None]
    for lo, hi, kind in R7.places(chain, clean_post):
        if ctx is None:
            ctx = NL.VideoCtx(rec, model)
        reads = R10.read_places(ctx, ctx9, model, lo, hi, rec)
        D = [r for r in reads if r["decided"]]
        seq = [int(r["read"]) for r in D]
        base_row = dict(video=video, place_kind=kind, place_lo=lo, place_hi=hi, n_runs=len(reads), n_readable=len(D), n_step9_reads=sum(bool(r["step9"]) for r in D),
                        reads=" ".join(("%d*" % x["read"]) if x["step9"] else str(x["read"]) for x in D))
        if any(b < a for a, b in zip(seq, seq[1:])):
            rows.append(dict(base_row, place_outcome="the readable numbers fall: place left alone"))
            continue
        pairs = [(D[i], D[i + 1]) for i in range(len(D) - 1) if D[i + 1]["read"] == D[i]["read"] + 1]
        if not pairs:
            rows.append(dict(base_row, place_outcome="no pair of adjacent readable runs reading n and n+1"))
            continue
        for L, Rr in pairs:
            A, B = int(L["end"]), int(Rr["start"])
            r = C16.resolve_bracket(ctx.g, A, B)
            rows.append(dict(base_row, place_outcome="bracket", A=A, B=B, nL=int(L["read"]), nR=int(Rr["read"]), step9_L=bool(L["step9"]), step9_R=bool(Rr["step9"]), width=B - A,
                             accepted=bool(r["accepted"]), kind=r["kind"], reason=r["reason"], frame=r["frame"], gap=r["gap"], pause=r.get("pause"), m_frames=r["m_frames"],
                             flickers=r["flickers"], visits=json.dumps(r["visits"]), pauses=json.dumps(r["pauses"]), parked_right=r["parked_right"], slide_from=r["slide_from"],
                             corners=json.dumps(r["corners"])))
            if r["accepted"]:
                mk = R7.marks_in(res, A, B)
                res["unresolved"] = [u for u in res["unresolved"] if u["frame"] not in mk["unresolved"]]
                res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                res["right_jump_unmatched"] = [f for f in res.get("right_jump_unmatched", []) if f not in mk["right_jump_unmatched"]]
                res["placed"].append(dict(frame=int(r["frame"]), check=C16.NAME, role="interior", note=r["reason"], bracket=[A, B], number_kind="bracket n=%d" % int(L["read"])))
                res["placed"].sort(key=lambda q: q["frame"])
    res["stretches"] = D6.stretches(res)
    res["video"] = video
    return res, rows


def one(args):
    video, rec, label, model, redo, clean_post, base = args
    out_p = S.OUT / "_chain" / (label + "0") / (video + ".json")
    rows_p = S.OUT / "_step16_rows" / label / (video + ".json")
    if rows_p.exists() and not redo:
        return video, "skip", json.loads(rows_p.read_text(encoding="utf-8"))
    try:
        res, rows = compute(video, rec, model, clean_post, base)
        rows_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = rows_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, rows_p)
        if any(r.get("accepted") is True for r in rows):
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(res), encoding="utf-8")
            os.replace(tmp, out_p)
        return video, "ok", rows
    except Exception:
        rows_p.parent.mkdir(parents=True, exist_ok=True)
        rows_p.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error", []


def main():
    from . import edgesteps_numbers as EN
    a = sys.argv
    label = a[a.index("--label") + 1] if "--label" in a else "v16a"
    base = a[a.index("--base") + 1] if "--base" in a else "v11a"
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    EC.below_normal()
    sp = S.reader_split()
    cf = R7.clean_flags(base)
    trusted = S.trusted()
    jobs = [(r["video"], r, label, EN.model_name(r["video"], sp), redo, cf.get(r["video"], {}), base) for r in trusted if (S.OUT / "_chain" / base / (r["video"] + ".json")).exists()]
    t0 = time.time()
    counts, allrows = {}, []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for i, (v, st, rows) in enumerate(ex.map(one, jobs, chunksize=2)):
            counts[st] = counts.get(st, 0) + 1
            allrows += rows
            if (i + 1) % 25 == 0:
                print("%d/%d %.0fs %s" % (i + 1, len(jobs), time.time() - t0, counts), flush=True)
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))
    path = S.OUT / ("step16_brackets_%s.csv" % label)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(allrows, key=lambda r: (r["video"], int(r["place_lo"]), int(r["A"]) if r.get("A") not in (None, "") else -1)))
    br = [r for r in allrows if r.get("place_outcome") == "bracket"]
    print("places:", len(allrows), "brackets:", len(br), "accepted:", sum(bool(r["accepted"]) for r in br))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

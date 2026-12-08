"""edgesteps 18: step 18 on the stored chain of v17b = version v18a (nothing of v17b re-run; the person's cuts are NOT read here).

Step 18 (one statement): in every stretch the chain leaves unplaced (edgesteps7_run.places, as steps 16/17), read the tray number with the crop placed from the WALLS
(edgesteps18_lattice: the cell between the two walls nearest the slit middle, read only where the wall picture is still and clear of the middle; reader unchanged). Where two
adjacent readable runs read n and n+1, the bracket [end of the n run, start of the n+1 run] is resolved exactly as step 17 in v17b (the wall passes the middle once, leftward,
seen; at most 40 frames within 0.10 cell widths in all and no 40-frame pause within 0.15; nothing hidden; only in videos where the wall agrees with the video's own clean-pass
cuts): the cut is the passage. Then the number check (edgesteps_numbers / edgesteps9_numbers, unchanged).

Arguments (read from sys.argv by the runner): [--label v18a] [--base v17b] [--workers 8] [--redo]
Writes _chain\\<label>0\\<video>.json (changed videos only), _step18_rows\\<label>\\<video>.json (places, every lattice run read, brackets), step18_brackets_<label>.csv.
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
from . import edgesteps16_run as R16
from . import edgesteps17_run2 as R2
from . import edgesteps17b_run as R17B
from . import edgesteps17_wall2 as W
from . import edgesteps18_lattice as LT
from . import nextsteps_lib as NL

NAME = "18_lattice_number_passage"
KEYS = ["video", "place_kind", "place_lo", "place_hi", "n_runs", "n_readable", "reads", "place_outcome", "A", "B", "nL", "nR", "width",
        "accepted", "kind", "reason", "frame", "gap", "n_left", "n_right", "on_frames", "valid_share", "crossings"]


def compute(video, rec, model, clean_post, base):
    from ..edge_crossing import driver6 as D6
    chain = json.loads((S.OUT / "_chain" / base / (video + ".json")).read_text(encoding="utf-8"))
    res = json.loads(json.dumps(chain))
    rows, runs_all = [], []
    places = list(R7.places(chain, clean_post))
    if not places:
        res["stretches"] = D6.stretches(res)
        res["video"] = video
        return res, rows, runs_all, None
    ctx = NL.VideoCtx(rec, model)
    vw = W.VideoWall(rec, ctx.g)
    try:
        lr = LT.LatticeReader(ctx, vw)
        agree, why = R2.wall_agrees(video)
        for lo, hi, kind in places:
            reads = lr.read(lo, hi)
            runs_all += [dict(r, place_lo=lo, place_hi=hi) for r in reads]
            D = [r for r in reads if r["decided"]]
            seq = [r["read"] for r in D]
            base_row = dict(video=video, place_kind=kind, place_lo=lo, place_hi=hi, n_runs=len(reads), n_readable=len(D), reads=" ".join(str(x) for x in seq))
            if any(b < a for a, b in zip(seq, seq[1:])):
                rows.append(dict(base_row, place_outcome="the readable numbers fall: place left alone"))
                continue
            pairs = [(D[i], D[i + 1]) for i in range(len(D) - 1) if D[i + 1]["read"] == D[i]["read"] + 1]
            if not pairs:
                rows.append(dict(base_row, place_outcome="no pair of adjacent readable runs reading n and n+1"))
                continue
            for L, Rr in pairs:
                A, B = int(L["end"]), int(Rr["start"])
                if not agree:
                    r = dict(accepted=False, kind="wall_not_agreeing", reason="the pixel wall does not agree with this video's clean-pass cuts: " + why)
                else:
                    r = R17B.resolve_b(vw, A, B)
                rows.append(dict(base_row, place_outcome="bracket", A=A, B=B, nL=L["read"], nR=Rr["read"], width=B - A,
                                 **{k: r.get(k) for k in ("accepted", "kind", "reason", "frame", "gap", "n_left", "n_right", "on_frames", "valid_share", "crossings")}))
                if r["accepted"]:
                    mk = R7.marks_in(res, A, B)
                    res["unresolved"] = [u for u in res["unresolved"] if u["frame"] not in mk["unresolved"]]
                    res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                    res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                    res["right_jump_unmatched"] = [f for f in res.get("right_jump_unmatched", []) if f not in mk["right_jump_unmatched"]]
                    res["placed"].append(dict(frame=int(r["frame"]), check=NAME, role="interior", note=r["reason"], bracket=[A, B], number_kind="lattice bracket n=%d" % L["read"]))
                    res["placed"].sort(key=lambda q: q["frame"])
        const = lr.const
    finally:
        vw.close()
    res["stretches"] = D6.stretches(res)
    res["video"] = video
    return res, rows, runs_all, const


def one(args):
    video, rec, label, model, redo, clean_post, base = args
    out_p = S.OUT / "_chain" / (label + "0") / (video + ".json")
    rows_p = S.OUT / "_step18_rows" / label / (video + ".json")
    if rows_p.exists() and not redo:
        d = json.loads(rows_p.read_text(encoding="utf-8"))
        return video, "skip", d["rows"]
    try:
        res, rows, runs, const = compute(video, rec, model, clean_post, base)
        rows_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = rows_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(rows=rows, runs=runs, const=const)), encoding="utf-8")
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


def _init():
    R17B._below()
    W.resolve = R17B.resolve_b


def main():
    from . import edgesteps_numbers as EN
    a = sys.argv
    label = a[a.index("--label") + 1] if "--label" in a else "v18a"
    base = a[a.index("--base") + 1] if "--base" in a else "v17b"
    workers = min(8, int(a[a.index("--workers") + 1])) if "--workers" in a else 8
    redo = "--redo" in a
    EC.below_normal()
    sp = S.reader_split()
    cf = R7.clean_flags(base)
    trusted = S.trusted()
    jobs = [(r["video"], r, label, EN.model_name(r["video"], sp), redo, cf.get(r["video"], {}), base) for r in trusted if (S.OUT / "_chain" / base / (r["video"] + ".json")).exists()]
    t0 = time.time()
    counts, allrows = {}, []
    with SerialExecutor(max_workers=workers, initializer=_init) as ex:
        for i, (v, st, rows) in enumerate(ex.map(one, jobs, chunksize=1)):
            counts[st] = counts.get(st, 0) + 1
            allrows += rows
            if (i + 1) % 25 == 0:
                print("%d/%d %.0fs %s" % (i + 1, len(jobs), time.time() - t0, counts), flush=True)
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))
    with open(S.OUT / ("step18_brackets_%s.csv" % label), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(allrows, key=lambda r: (r["video"], int(r["place_lo"]), int(r["A"]) if r.get("A") not in (None, "") else -1)))
    import collections
    br = [r for r in allrows if r.get("place_outcome") == "bracket"]
    print("places:", len(allrows), "brackets:", len(br), "accepted:", sum(bool(r["accepted"]) for r in br), dict(collections.Counter(r["kind"] for r in br)))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

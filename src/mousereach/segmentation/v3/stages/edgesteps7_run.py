"""edgesteps 7a: run the chain with step 7 on the trusted videos = version v7a (steps 1 to 6 exactly as the stored v6a chain, plus step 7).
Pose files and the video images (number reader) only; no database, no pipeline command. The person's cuts are NOT read here.

Step 7 (one statement): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after) exactly one real tray change happened; if the border
between the two scoring areas passes the slit middle exactly once, that passage is the tray change, however fast or poorly tracked, and the cut goes at the frame of
the passage nearest the middle; if the border passes, rests on or returns across the middle more than once, the step does not act. The geometry (passes / rests on /
returns, thresholds in ruler units) is edge_crossing\\check_passage_in_bracket.py; this script finds the brackets:
  - the places where a bracket can lie: every chain stretch of v6a that is still not clean after the number-based merge (chain_stretches_v6a.csv, clean = False), and the
    stretch of the video before the first placed cut when that cut is not the first cut (or after the last placed cut when it is not the last cut). A clean stretch (a
    segment v6a decided) is never touched, so no v6a-decided segment can be split or lost;
  - inside such a place: the tray's rest runs (the reader's own test, runs of 15+ frames, gaps up to 6 frames merged), each read with the reader unchanged (margin 8,
    60 percent, 3 frames). The readable reads in time order must never fall (else the place is left alone: the numbers contradict themselves); a bracket is a pair of
    ADJACENT readable runs reading n and n+1 (last frame of the n run, first frame of the n+1 run);
  - an accepted bracket places a cut (check 7_passage_in_bracket) and clears the chain's marks that lie inside it (unplaced tray changes, lost-edge runs, right-corner jumps, tracking
    lost while the tray moved): they are the mess of that one tray change. Marks outside the bracket stay, so a stretch with more than one open tray change stays not clean.
Then the usual number check (original frame choice) runs on the segments step 7 completes (edgesteps_numbers.py --label v7a; edgesteps7_score.py).

Arguments (read from sys.argv by the runner): --label v7a [--redo] [--workers 3]
Writes <steps folder>\\_chain\\<label>\\<video>.json, step7_brackets_<label>.csv (one row per bracket and per place with no bracket).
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

BASE = "v6a"
KEYS = ["video", "place_kind", "place_lo", "place_hi", "n_runs", "n_readable", "reads", "place_outcome", "A", "B", "nL", "nR", "width", "accepted", "kind", "reason", "frame",
        "gap", "pause", "m_frames", "flickers", "visits", "corners"]


def clean_flags(label):
    """per video: list of the post-merge clean flag of each chain stretch (from chain_stretches_<label>.csv)"""
    out = {}
    for r in csv.DictReader(open(S.OUT / ("chain_stretches_%s.csv" % label), encoding="utf-8")):
        out.setdefault(r["video"], {})[int(r["i"])] = (r["clean"] == "True")
    return out


def places(chain, clean_post):
    pl = sorted(chain["placed"], key=lambda q: q["frame"])
    n = chain["n"]
    out = []
    for i, st in enumerate(chain["stretches"]):
        if not clean_post.get(i, st["clean"]):
            out.append((st["a"], st["b"], "interior"))
    if not pl:
        out.append((0, n, "whole video"))
    else:
        if pl[0]["role"] != "first":
            out.append((0, pl[0]["frame"], "before the first placed cut"))
        if pl[-1]["role"] != "last":
            out.append((pl[-1]["frame"], n, "after the last placed cut"))
    return out


def marks_in(chain, A, B):
    """the chain's marks that lie inside [A, B] (they are the mess of the tray change the bracket holds)"""
    return dict(unresolved=[u["frame"] for u in chain["unresolved"] if A <= u["frame"] <= B],
                lost_motion=[x for x in chain["lost_motion"] if A <= x[0] <= B],
                lost_runs=[x for x in chain.get("lost_runs", []) if A <= x[0] <= B],
                right_jump_unmatched=[f for f in chain.get("right_jump_unmatched", []) if A <= f <= B])


def compute(video, rec, model, clean_post, strict=False):
    """-> (v7a chain dict, bracket rows); writes nothing"""
    if True:
        from . import nextsteps_lib as NL
        from ..edge_crossing import check_passage_in_bracket as CP
        from ..edge_crossing import driver6 as D6
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        res = json.loads(json.dumps(chain))
        rows = []
        ctx = None
        for lo, hi, kind in places(chain, clean_post):
            if ctx is None:
                ctx = NL.VideoCtx(rec, model)
            runs = NL.runs_in(ctx.mask, lo + 1, min(hi, len(ctx.mask)))
            reads = ctx.read_runs(runs) if runs else []
            D = [r for r in reads if r["decided"]]
            seq = [int(r["read"]) for r in D]
            base = dict(video=video, place_kind=kind, place_lo=lo, place_hi=hi, n_runs=len(runs), n_readable=len(D), reads=" ".join(map(str, seq)))
            if any(b < a for a, b in zip(seq, seq[1:])):
                rows.append(dict(base, place_outcome="the readable numbers fall: place left alone"))
                continue
            pairs = [(D[i], D[i + 1]) for i in range(len(D) - 1) if D[i + 1]["read"] == D[i]["read"] + 1]
            if not pairs:
                rows.append(dict(base, place_outcome="no pair of adjacent readable runs reading n and n+1"))
                continue
            for L, Rr in pairs:
                A, B = int(L["end"]), int(Rr["start"])
                r = CP.resolve_bracket(ctx.g, A, B, strict)
                row = dict(base, place_outcome="bracket", A=A, B=B, nL=int(L["read"]), nR=int(Rr["read"]), width=B - A, accepted=bool(r["accepted"]), kind=r["kind"], reason=r["reason"],
                           frame=r["frame"], gap=r["gap"], pause=r.get("pause"), m_frames=r["m_frames"], flickers=r["flickers"], visits=json.dumps(r["visits"]), corners=json.dumps(r["corners"]))
                rows.append(row)
                if r["accepted"]:
                    mk = marks_in(res, A, B)
                    res["unresolved"] = [u for u in res["unresolved"] if u["frame"] not in mk["unresolved"]]
                    res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                    res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                    res["right_jump_unmatched"] = [f for f in res.get("right_jump_unmatched", []) if f not in mk["right_jump_unmatched"]]
                    res["placed"].append(dict(frame=int(r["frame"]), check=(CP.NAME_B if strict else CP.NAME), role="interior", note=r["reason"], bracket=[A, B], number_kind="bracket n=%d" % int(L["read"])))
                    res["placed"].sort(key=lambda q: q["frame"])
        res["stretches"] = D6.stretches(res)
        res["video"] = video
        return res, rows


def one(args):
    video, rec, label, model, redo, clean_post, strict = args
    out_p = S.OUT / "_chain" / label / (video + ".json")
    if out_p.exists() and not redo:
        return video, "skip", []
    try:
        res, rows = compute(video, rec, model, clean_post, strict)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        os.replace(tmp, out_p)
        return video, "ok", rows
    except Exception:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error", []


def main():
    from . import edgesteps_numbers as EN
    a = sys.argv
    label = a[a.index("--label") + 1]
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    EC.below_normal()
    sp = S.reader_split()
    cf = clean_flags(BASE)
    strict = label.endswith("b")          # v7b = the strict check (one continuous episode, seen); v7a = as first specified
    jobs = [(r["video"], r, label, EN.model_name(r["video"], sp), redo, cf.get(r["video"], {}), strict) for r in S.trusted()]
    t0 = time.time()
    counts, allrows = {}, []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for v, st, rows in ex.map(one, jobs, chunksize=2):
            counts[st] = counts.get(st, 0) + 1
            allrows += rows
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))
    path = S.OUT / ("step7_brackets_%s.csv" % label)
    if allrows or not path.exists():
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

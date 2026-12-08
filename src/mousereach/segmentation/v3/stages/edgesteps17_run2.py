"""edgesteps 17: step 17 on the stored chain of v16a = version v17a (nothing of v16a re-run; the person's cuts are NOT read here).

Step 17 (one statement): inside a numbered bracket (the tray at rest reading n before, at rest reading n+1 after; the bracket finder is step 16's / step 12's, with step 9's
picture-still reading where the original reader cannot read) exactly one real tray change happened; follow the dark wall between the two cells IN THE PICTURE of the tray band at
the slit (edgesteps17_wall: the answer key's divider tracker; slit middle from the fixed points BOXL/BOXR; no corner point); if the wall passes the slit middle exactly once,
leftward, seen, and never rests on the middle (at most 40 frames within 0.10 ruler) and never crosses back, the cut is the frame it passes the middle. Parked clearly right of the
middle for any length is fine. Everything else stays with a person. Constants in edgesteps17_wall.py, fixed before scoring.

Second tracker (edgesteps17_wall2) and the precondition wall_agrees (acts only where the wall agrees with the video's own clean-pass cuts).
Arguments (read from sys.argv by the runner): [--label v17a] [--base v16a] [--redo] [--workers 6]
Writes <steps folder>\\_chain\\<label>0\\<video>.json (changed videos only), _step17b_rows\\<label>\\<video>.json, step17_brackets_<label>.csv.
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
from . import edgesteps17_wall2 as W
from . import nextsteps_lib as NL

KEYS = ["video", "place_kind", "place_lo", "place_hi", "n_runs", "n_readable", "n_step9_reads", "reads", "place_outcome", "A", "B", "nL", "nR", "step9_L", "step9_R", "width",
        "accepted", "kind", "reason", "frame", "gap", "n_left", "n_right", "on_frames", "valid_share", "crossings", "H_px"]


def wall_agrees(video):
    """Precondition (no person's cut): the pixel wall agrees with this video's own clean-pass cuts (edgesteps17_consistency2): at least AGREE_N clean-pass cuts with exactly
    one leftward and no rightward crossing in their window, the interquartile range of (pixel minus chain) at most AGREE_IQR frames, every one within AGREE_DEV of the median."""
    import numpy as np
    p = S.OUT / "_step17" / "consistency2_v16a" / (video + ".json")
    if not p.exists():
        return False, "no consistency rows"
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    d = np.array([r["d"] for r in rows if r["check"] == "1_clean_pass" and r["d"] is not None and r["n_left"] == 1 and r["n_right"] == 0], float)
    if d.size < AGREE_N:
        return False, "%d clean-pass cuts with one crossing" % d.size
    q = np.percentile(d, [25, 75])
    med = float(np.median(d))
    ok = (q[1] - q[0]) <= AGREE_IQR and bool(np.all(np.abs(d - med) <= AGREE_DEV))
    return ok, "n %d median %+.1f iqr %.1f maxdev %.1f" % (d.size, med, q[1] - q[0], float(np.max(np.abs(d - med))))


AGREE_N, AGREE_IQR, AGREE_DEV = 8, 6.0, 15.0


def compute(video, rec, model, clean_post, base):
    from . import edgesteps10_run as R10
    from ..edge_crossing import driver6 as D6
    chain = json.loads((S.OUT / "_chain" / base / (video + ".json")).read_text(encoding="utf-8"))
    res = json.loads(json.dumps(chain))
    rows = []
    ctx = None
    ctx9 = [None]
    vw = None
    try:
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
                agree, why = wall_agrees(video)
                if not agree:
                    r = dict(accepted=False, kind="wall_not_agreeing", reason="the pixel wall does not agree with this video's clean-pass cuts: " + why)
                else:
                    if vw is None:
                        vw = W.VideoWall(rec, ctx.g)
                    r = W.resolve(vw, A, B)
                rows.append(dict(base_row, place_outcome="bracket", A=A, B=B, nL=int(L["read"]), nR=int(Rr["read"]), step9_L=bool(L["step9"]), step9_R=bool(Rr["step9"]),
                                 width=B - A, **{k: r.get(k) for k in ("accepted", "kind", "reason", "frame", "gap", "n_left", "n_right", "on_frames", "valid_share", "crossings", "H_px")}))
                if r["accepted"]:
                    mk = R7.marks_in(res, A, B)
                    res["unresolved"] = [u for u in res["unresolved"] if u["frame"] not in mk["unresolved"]]
                    res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                    res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                    res["right_jump_unmatched"] = [f for f in res.get("right_jump_unmatched", []) if f not in mk["right_jump_unmatched"]]
                    res["placed"].append(dict(frame=int(r["frame"]), check=W.NAME, role="interior", note=r["reason"], bracket=[A, B], number_kind="bracket n=%d" % int(L["read"])))
                    res["placed"].sort(key=lambda q: q["frame"])
    finally:
        if vw is not None:
            vw.close()
    res["stretches"] = D6.stretches(res)
    res["video"] = video
    return res, rows


def one(args):
    video, rec, label, model, redo, clean_post, base = args
    out_p = S.OUT / "_chain" / (label + "0") / (video + ".json")
    rows_p = S.OUT / "_step17b_rows" / label / (video + ".json")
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
    label = a[a.index("--label") + 1] if "--label" in a else "v17a"
    base = a[a.index("--base") + 1] if "--base" in a else "v16a"
    workers = min(8, int(a[a.index("--workers") + 1])) if "--workers" in a else 6
    redo = "--redo" in a
    EC.below_normal()
    sp = S.reader_split()
    cf = R7.clean_flags(base)
    trusted = S.trusted()
    jobs = [(r["video"], r, label, EN.model_name(r["video"], sp), redo, cf.get(r["video"], {}), base) for r in trusted if (S.OUT / "_chain" / base / (r["video"] + ".json")).exists()]
    t0 = time.time()
    counts, allrows = {}, []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for i, (v, st, rows) in enumerate(ex.map(one, jobs, chunksize=1)):
            counts[st] = counts.get(st, 0) + 1
            allrows += rows
            if (i + 1) % 25 == 0:
                print("%d/%d %.0fs %s" % (i + 1, len(jobs), time.time() - t0, counts), flush=True)
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))
    path = S.OUT / ("step17_brackets_%s.csv" % label)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(allrows, key=lambda r: (r["video"], int(r["place_lo"]), int(r["A"]) if r.get("A") not in (None, "") else -1)))
    br = [r for r in allrows if r.get("place_outcome") == "bracket"]
    import collections
    print("places:", len(allrows), "brackets:", len(br), "accepted:", sum(bool(r["accepted"]) for r in br), dict(collections.Counter(r["kind"] for r in br)))




_wall_agrees_orig = wall_agrees


def wall_agrees(video):
    p = S.OUT / "_step17" / "consistency2_v16a" / (video + ".json")
    if not p.exists():
        from . import edgesteps17_consistency2 as C2
        rec = {r["video"]: r for r in S.trusted()}[video]
        C2.one((video, rec, "v16a"))
    return _wall_agrees_orig(video)

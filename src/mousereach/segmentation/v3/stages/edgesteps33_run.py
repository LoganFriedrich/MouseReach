"""edgesteps 33: the project's three answers = version v33a (on v32a). No person's cut is read by the rules (the measurement in edgesteps33_measure.py read them, before).

(1) step 33 - a tray RESTING within T of the middle (a run of 40+ seen frames within T) before it passes: the cut is placed at REST_RULE's frame (set from the measurement in
    step33_rest_measure.txt, see REST_RULE below), replacing step 20's arrival rule for these resting cases. Acts on numbered brackets (v19a/v19b rows) with no placed cut inside.
(2) step 34 - the recording ends with area 20 still in front (proven by the last reading 20, or by all 20 earlier cuts placed): no wall passes the middle leftward from there to the
    end of the recording (crossings with hysteresis T) and the wall is seen on at least half of the last 300 frames; the last cut = the last frame of the recording.
(3) step 35 - several areas between two readings (m > n + 1): step 29's rule (m - n single seen crossings in order), on v32a; and the classification takes the project's short-area
    answer (seg_report_steps.COUNT_OVERRIDES_VERSIONS: the length test of the neighbour proof is skipped when both bounding cuts are seen single passages).

Arguments (read from sys.argv by the runner): run | numbers13 | finalize [--label v33a] [--no-move]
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

REST_RULE = "pass"        # step33_rest_measure.txt: of 27 resting cases people cut within 30 frames of the arrival in 8 and of the pass in 5, neither in 17 (16 closer to the
                          # arrival, 7 to the pass): no consistent convention, so the project's default holds - the cut is where the wall actually PASSES the middle: the first frame
                          # after the arrival with the border left of the middle (b < 0) after which it never comes back right of it by more than T before the n+1 rest
REST_MIN = 40
LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v33a"
NO_MOVE = "--no-move" in sys.argv     # v33b: cuts already placed at the arrival by steps 20/21 are left where they are (only new cuts)


def runs_of(video):
    for lab in ("v19b", "v19a"):
        p = S.OUT / "_step18_rows" / lab / (video + ".json")
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d
    return None


def rest_cut(vw, A, B):
    """(1): -> (frame, why) or (None, why)"""
    from . import edgesteps20_run as E20
    from . import edgesteps21_run as E21
    p, T = vw.pitch, E20.T_PX
    lo, u, _ = vw.window(A, B)
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size < 10:
        return None, "wall not seen"
    x = E20.unwrap(u, p)
    ia, ib = fin[0], fin[-1]
    right_a = u[ia] if u[ia] > 0 else u[ia] + p
    left_b = u[ib] if u[ib] < 0 else u[ib] - p
    if abs((x[ib] - x[ia]) - (left_b - right_a)) > 0.25 * p:
        return None, "unwrap"
    b = x - x[ia] + right_a
    run = best = 0
    for i in fin:
        run = run + 1 if abs(b[i]) <= T else 0
        best = max(best, run)
    if best < REST_MIN:
        return None, "no rest within T"
    if b[ia] < 0:
        return None, "the border is already left of the middle at the bracket start"
    arr = None
    for k, i in enumerate(fin):
        if b[i] <= T and all(b[j] <= T for j in fin[k:]):
            arr = i
            break
    if arr is None:
        return None, "never stays within T"
    if any(b[i] < -T for i in fin if i < arr):
        return None, "several passes"
    if REST_RULE == "arrival":
        f = arr
    else:
        f = None
        for k, i in enumerate(fin):
            if i >= arr and b[i] < 0 and all(b[j] <= T for j in fin[k:]):
                f = i
                break
        if f is None:
            return None, "rests within T and never passes left of the middle before the n+1 rest"
    prev = max([j for j in fin if j < f], default=None)
    if prev is None or f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "not seen"
    ok, why = E21.wall_quality(vw, A, B)
    if not ok:
        return None, "wall test: " + why
    return int(lo + f), "rests within T %d frames; cut at the %s (%d)" % (best, REST_RULE, lo + f)


def last_frame_cut(vw, video, chain, d):
    """(2)"""
    from . import cutkey_lib as K
    from . import edgesteps20_run as E20
    roles = [q.get("role") for q in chain["placed"]]
    if "last" in roles:
        return None, None
    placed = sorted(q["frame"] for q in chain["placed"])
    R = sorted([r for r in d["runs"] if r["decided"]], key=lambda r: r["start"]) if d else []
    S0, how = None, None
    if R and R[-1]["read"] == 20 and (not placed or R[-1]["end"] > placed[-1]):
        S0, how = int(R[-1]["end"]), "reading 20"
    elif "first" in roles and len(placed) == 20:
        S0, how = placed[-1] + 30, "count: 20 cuts placed"
    if S0 is None:
        return None, "area 20 not proven"
    end = vw.n - 1
    lo, u, pit = vw.window(S0, end)
    cr = [c for c in K.crossings(u, pit, lo, H=E20.T_PX) if c["dir"] == "left"]
    if cr:
        return None, "a wall passes the middle after %s (at %d): not the area still in front" % (how, cr[0]["frame"])
    tail = u[-300:]
    if tail.size == 0 or float(np.mean(np.isfinite(tail))) < 0.5:
        return None, "the wall is not seen at the end of the recording"
    return end, "recording ends with area 20 in front (%s); last cut at the last frame %d" % (how, end)


def one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import edgesteps17_wall2 as W
        from . import edgesteps29_run as E29
        from ..edge_crossing.signals import Geometry
        chain = json.loads((S.OUT / "_chain" / "v32a" / (video + ".json")).read_text(encoding="utf-8"))
        d = runs_of(video)
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        res = json.loads(json.dumps(chain))
        placed = [q["frame"] for q in chain["placed"]]
        out = []
        try:
            # (1a) cuts placed by step 20/21 at the arrival of a resting border move to the pass
            for q in ([] if NO_MOVE else res["placed"]):
                if (q["check"].startswith("20_") or q["check"].startswith("21_")) and q.get("bracket"):
                    A, B = int(q["bracket"][0]), int(q["bracket"][1])
                    f, why = rest_cut(vw, A, B)
                    if f is not None and f != q["frame"]:
                        out.append(dict(video=video, part="1 rest (moved)", A=A, B=B, accepted=True, frame=f, reason="moved from %d: %s" % (q["frame"], why)))
                        q["note"] = "moved from the arrival %d: %s" % (q["frame"], why)
                        q["frame"], q["check"] = int(f), "33_rest_then_pass_moved"
            placed = [q["frame"] for q in res["placed"]]
            if d:
                # (1) resting brackets
                seen = set()
                for r in d["rows"]:
                    if r.get("place_outcome") != "bracket":
                        continue
                    A, B = int(r["A"]), int(r["B"])
                    if (A, B) in seen or any(A <= f <= B for f in placed):
                        continue
                    seen.add((A, B))
                    f, why = rest_cut(vw, A, B)
                    if why in ("no rest within T", "wall not seen", "unwrap"):
                        continue
                    out.append(dict(video=video, part="1 rest", A=A, B=B, accepted=f is not None, frame=f, reason=why))
                    if f is not None:
                        res["placed"].append(dict(frame=f, check="33_rest_then_%s" % REST_RULE, role="interior", note=why, bracket=[A, B]))
                        placed.append(f)
                # (3) several areas between two readings
                R = sorted([r for r in d["runs"] if r["decided"]], key=lambda r: r["start"])
                for r1, r2 in zip(R, R[1:]):
                    n, m = int(r1["read"]), int(r2["read"])
                    A, B = int(r1["end"]), int(r2["start"])
                    if m <= n + 1 or m - n > 4 or any(A <= f <= B for f in placed):
                        continue
                    cuts, why = E29.resolve(vw, A, B, m - n)
                    out.append(dict(video=video, part="3 count", A=A, B=B, accepted=cuts is not None, frame=cuts, reason=why))
                    if cuts:
                        for j, f in enumerate(cuts):
                            res["placed"].append(dict(frame=f, check="35_several_areas_by_count", role="interior", note="%s; %d of %d" % (why, j + 1, m - n), bracket=[A, B]))
                            placed.append(f)
            # (2) last frame
            f, why = last_frame_cut(vw, video, res, d)
            if why is not None:
                out.append(dict(video=video, part="2 last frame", accepted=f is not None, frame=f, reason=why))
                if f is not None:
                    res["placed"].append(dict(frame=int(f), check="34_last_frame_area20_in_front", role="last", note=why, bracket=[max(0, f - 300), f]))
        finally:
            vw.close()
        if any(o["accepted"] for o in out):
            from ..edge_crossing import driver6 as D6
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / (LABEL + "0") / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return out
    except Exception:
        return [dict(video=video, part="ERROR", accepted=False, reason=traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / "v32a" / (r["video"] + ".json")).exists()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / ("step33_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "part", "A", "B", "accepted", "frame", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / ("step18_brackets_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r["accepted"]:
                fs = r["frame"] if isinstance(r["frame"], list) else [r["frame"]]
                for f in fs:
                    A = r.get("A") if r.get("A") is not None else max(0, f - 300)
                    B = r.get("B") if r.get("B") is not None else f
                    w.writerow([r["video"], "bracket", "True", f, A, B, "", "", "", ""])
    for part in ("1 rest", "1 rest (moved)", "2 last frame", "3 count"):
        rr = [r for r in rows if r["part"] == part]
        print(part, "cases", len(rr), "accepted", sum(r["accepted"] for r in rr), dict(collections.Counter(r["reason"].split(":")[0].split("(")[0][:50] for r in rr if not r["accepted"])))
    print("errors", [r["video"] for r in rows if r["part"] == "ERROR"][:5])


def n13(args):
    video, rec, model, src_chain, src_nums = args      # v57a: the chain / numbers read are those of label1 for a video step 33 changed, of the base v32a for every other video
    from . import edgesteps30_numbers as E30
    try:
        EC.below_normal()
        chain = json.loads((S.OUT / "_chain" / src_chain / (video + ".json")).read_text(encoding="utf-8"))
        nums = json.loads((S.OUT / "_numbers" / src_nums / (video + ".json")).read_text(encoding="utf-8"))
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
                    if b - a < 10:
                        continue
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
        out = S.OUT / "_numbers" / (LABEL + "2") / (video + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nums), encoding="utf-8")
        return video, len(todo), n
    except Exception:
        return video, -1, traceback.format_exc()[-200:]


def cmd_numbers13():
    sp = S.reader_split()
    recs = {r["video"]: r for r in S.trusted()}
    vids = [p.stem for p in (S.OUT / "_chain" / (LABEL + "0")).glob("*.json")]
    jobs = [(v, recs[v], EN.model_name(v, sp), LABEL + "1", LABEL + "1") for v in vids]
    if LABEL == "v33a":
        # v57a: the reading of the short and unread stretches does not depend on which late step added a cut: every other video of the base v32a is read the same way
        # (only its undecided stretches are read; a video with none is copied unchanged)
        jobs += [(p.stem, recs[p.stem], EN.model_name(p.stem, sp), "v32a", "v32a") for p in sorted((S.OUT / "_chain" / "v32a").glob("*.json")) if p.stem not in vids and p.stem in recs]
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for v, a, b in ex.map(n13, jobs):
            print(v, a, b)


def cmd_finalize():
    changed = {p.stem for p in (S.OUT / "_chain" / (LABEL + "0")).glob("*.json")}
    dc, dn = S.OUT / "_chain" / LABEL, S.OUT / "_numbers" / LABEL
    dc.mkdir(parents=True, exist_ok=True)
    dn.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / "v32a").glob("*.json"):
        v = p.stem
        if v in changed:
            shutil.copyfile(S.OUT / "_chain" / (LABEL + "1") / (v + ".json"), dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / (LABEL + "2") / (v + ".json"), dn / (v + ".json"))
        else:
            shutil.copyfile(p, dc / (v + ".json"))
            r2 = S.OUT / "_numbers" / (LABEL + "2") / (v + ".json")      # v57a: the reading of every video (numbers13 above) replaces the base's numbers
            shutil.copyfile(r2 if (LABEL == "v33a" and r2.exists()) else S.OUT / "_numbers" / "v32a" / (v + ".json"), dn / (v + ".json"))
    print("videos with a new cut", len(changed))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    {"run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

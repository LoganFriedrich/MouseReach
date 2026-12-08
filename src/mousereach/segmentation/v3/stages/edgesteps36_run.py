"""edgesteps 36: half-offset reading while the wall sits ON the slit middle = version v36a (on v34a). No person's cut is read by the rules (only by gate A).

While the wall rests on the middle the cell in front is undefined and the reader refuses. The two cells either side of that wall are the outgoing and the incoming area: the
crop is placed from the walls so that the cell LEFT of the middle wall and the cell RIGHT of it are each read whole (step-13 cells: the 7 original cells, left cells, second
row; model and thresholds unchanged: RC.read_segment). A pair reading (k, k+1) proves that the border k|k+1 is the wall on the middle (a BORDER RUN).
Border runs: wall-still runs (wall constant within 0.03 cell over 5 frames, edgesteps19) with the wall within ON_P = 0.10 cell of the middle, at least 15 frames, inside the
unplaced places of the v19 rows; frames sampled as nextsteps_lib.sample_run.
Windows: tokens = the existing decided runs (cell n in front: position n) and the border runs (position k + 0.5). In a place the tokens must not fall. A window for the border
k|k+1 lies between a left token L (cell k read, or border run (k, k+1)) and the next token R (cell k+1 read, or border run (k+1, k+2)), at least one of them a border run, and no
placed cut of v34a inside. Resolve: the border b(t) is followed (unwrapped, edgesteps20.unwrap) from its anchor at A (the right wall of cell k, or the wall on the middle) and
must end where the numbers put it at B (the left wall of cell k+1, or one cell left of the wall on the middle) within a quarter cell; the cut is the PASS (the project's answer,
step 33): the first frame after the arrival within T at which b < 0 and after which b stays within T or left of it until B; never left of -T before the arrival; the pass seen
(unseen gap under 20); step 21's wall test on [A, B].

Arguments (read from sys.argv by the runner): read | gateA | run | numbers13 | finalize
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

BASE = "v34a"
LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v36a"      # v36b = the run after the overlap fix (v36a0 holds the first run)
ON_P = 0.10
STILL_P = 0.03
RD = S.OUT / "_step36" / "reads"


def rows_of(video):
    for lab in ("v19b", "v19a"):
        p = S.OUT / "_step18_rows" / lab / (video + ".json")
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def border_runs(vw, lo, hi):
    from . import nextsteps_lib as NL
    l0, u, _ = vw.window(lo, hi)
    p = vw.pitch
    n = len(u)
    ok = np.zeros(n, bool)
    for t in range(2, n - 2):
        w = u[t - 2:t + 3]
        if not np.all(np.isfinite(w)):
            continue
        d = ((w - w[2] + p / 2) % p) - p / 2
        if np.max(np.abs(d)) <= STILL_P * p and abs(u[t]) < ON_P * p:
            ok[t] = True
    mask = np.zeros(l0 + n, bool)
    mask[l0:] = ok
    return NL.runs_in(mask, l0, l0 + n), l0, u


def read_side(rd13, lr, frames_u, side):
    """side 'L': the cell left of the middle wall; 'R': the cell right of it. frames_u: [(frame, u)]"""
    from . import edgesteps30_numbers as E30
    from . import tray_number_reality_check as RC
    from . import tray_number_step13 as S13
    c = lr.const
    jobs = []
    for f, u in frames_u:
        wl = lr.mid + u - (lr.p if side == "L" else 0.0)
        x = wl + c["off"]
        y = lr.sy + c["dy"]
        jobs.append((f, {"SABL": np.array([x, y], np.float32), "SABR": np.array([x + c["ruler"], y], np.float32)}))
    lp, ok = E30.lp_frames(rd13.mp4, jobs, rd13.net)
    r = RC.read_segment(S13.evidence_ext(lp, ok, E30.LAB))
    return dict(read=int(r["read"]), decided=bool(r["decided"]), margin=float(r["margin"]))


def read_one(args):
    video, rec, model = args
    out = RD / (video + ".json")
    if out.exists():
        return video, "skip"
    try:
        EC.below_normal()
        from . import edgesteps19_run  # noqa: F401
        from . import edgesteps17_wall2 as W
        from . import edgesteps18_lattice as LT
        from . import edgesteps30_numbers as E30
        from . import nextsteps_lib as NL
        d = rows_of(video)
        res = dict(video=video, border_runs=[])
        if d:
            places = sorted({(int(r["place_lo"]), int(r["place_hi"])) for r in d["rows"]})
            if places:
                rd13 = E30.Reader(rec, model)
                try:
                    lr = rd13.lr
                    if lr.const is not None:
                        for lo, hi in places:
                            runs, l0, u = border_runs(rd13.vw, lo, hi)
                            for s, e in runs:
                                fl = [f for f in NL.sample_run((s, e)) if np.isfinite(u[f - l0])]
                                fu = [(f, float(u[f - l0])) for f in fl]
                                if len(fu) < 3:
                                    continue
                                L = read_side(rd13, lr, fu, "L")
                                R = read_side(rd13, lr, fu, "R")
                                res["border_runs"].append(dict(place=[lo, hi], start=int(s), end=int(e), u=round(float(np.median([x for _, x in fu])) / rd13.vw.pitch, 3),
                                                               left=L, right=R, frames=fl,
                                                               pair=(L["read"] if L["decided"] and R["decided"] and R["read"] == L["read"] + 1 else None)))
                finally:
                    rd13.close()
        RD.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res), encoding="utf-8")
        return video, "ok"
    except Exception:
        RD.mkdir(parents=True, exist_ok=True)
        (RD / (video + ".error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error"


def cmd_read():
    import collections
    from . import edgesteps16_run as R16
    sp = S.reader_split()
    jobs = [(r["video"], r, EN.model_name(r["video"], sp)) for r in S.trusted()]
    c = collections.Counter()
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for v, st in ex.map(read_one, jobs):
            c[st] += 1
    print(dict(c))


def cmd_gate():
    import cv2
    KNOWN_BAD = frozenset()
    recs = {r["video"]: r for r in S.trusted()}
    tot, dis = 0, []
    pairs = 0
    for p in sorted(RD.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cuts = np.array(recs[d["video"]]["truth_cuts"])
        for b in d["border_runs"]:
            if b["pair"] is None:
                continue
            pairs += 1
            if any(b["start"] < c <= b["end"] for c in cuts):
                continue
            k = int(np.sum(cuts <= (b["start"] + b["end"]) // 2))
            tot += 1
            if k not in (b["pair"], b["pair"] + 1):
                dis.append(dict(video=d["video"], start=b["start"], end=b["end"], pair=b["pair"], person=k, u=b["u"], frames=b["frames"], kb=d["video"] in KNOWN_BAD))
    L = ["GATE A v36a (half-offset pair reading while the wall is on the middle): border runs with a pair %d; comparable (no person's cut inside) %d; the person's segment is one of "
         "the two cells in %d; disagree %d (known-bad %d)" % (pairs, tot, tot - len(dis), len(dis), sum(x["kb"] for x in dis))]
    td = S.OUT / "_step36" / "gateA_tiles"
    td.mkdir(parents=True, exist_ok=True)
    from . import edgesteps17_wall2 as W
    from ..edge_crossing.signals import Geometry
    for x in dis:
        fn = td / ("%s_%d_pair%d-%d_person%d.png" % (x["video"], x["start"], x["pair"], x["pair"] + 1, x["person"]))
        L.append("  %s%s run %d-%d pair %d|%d person's segment %d (wall %.2f cell) tile %s" % (x["video"], " [known-bad]" if x["kb"] else "", x["start"], x["end"], x["pair"],
                                                                                         x["pair"] + 1, x["person"], x["u"], fn.name))
        try:
            rec = recs[x["video"]]
            g = Geometry(EC.get_pose(x["video"], rec["pose_path"]))
            cap = cv2.VideoCapture(W.mp4_of(rec))
            f = x["frames"][len(x["frames"]) // 2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            cap.release()
            cy, cx = int(g.slit_y), int(g.mid_x)
            c = im[max(0, cy - 30): cy + 90, max(0, cx - 120): cx + 200].copy()
            cv2.line(c, (cx - max(0, cx - 120), 0), (cx - max(0, cx - 120), c.shape[0]), (255, 0, 255), 1)
            c = cv2.resize(c, None, fx=2, fy=2)
            cv2.putText(c, "f%d pair %d|%d person %d" % (f, x["pair"], x["pair"] + 1, x["person"]), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imwrite(str(fn), c)
        except Exception as e:
            L.append("    tile failed %s" % e)
    txt = "\n".join(L)
    (S.OUT / "gateA_v36a.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def resolve(vw, A, B, left_kind, right_kind):
    from . import edgesteps20_run as E20
    from . import edgesteps21_run as E21
    p, T = vw.pitch, E20.T_PX
    lo, u, _ = vw.window(A, B)
    fin = np.flatnonzero(np.isfinite(u))
    if fin.size < 10:
        return None, "wall not seen"
    x = E20.unwrap(u, p)
    ia, ib = fin[0], fin[-1]
    if left_kind == "cell":
        b0 = u[ia] if u[ia] > 0 else u[ia] + p
    else:
        b0 = ((u[ia] + p / 2) % p) - p / 2
    if right_kind == "cell":
        bend = u[ib] if u[ib] < 0 else u[ib] - p
    else:
        bend = (((u[ib] + p / 2) % p) - p / 2) - p
    b = x - x[ia] + b0
    if abs(b[ib] - bend) > 0.25 * p:
        return None, "the unwrapped motion does not match the numbers"
    arr = None
    for k, i in enumerate(fin):
        if b[i] <= T and all(b[j] <= T for j in fin[k:]):
            arr = i
            break
    if arr is None:
        return None, "never stays within T"
    if any(b[i] < -T for i in fin if i < arr):
        return None, "several passes"
    f = None
    for k, i in enumerate(fin):
        if i >= arr and b[i] < 0 and all(b[j] <= T for j in fin[k:]):
            f = i
            break
    if f is None:
        return None, "no pass left of the middle"
    prev = max([j for j in fin if j < f], default=None)
    if prev is not None and f - prev - 1 >= E20.MAX_UNSEEN:
        return None, "the pass is not seen"
    ok, why = E21.wall_quality(vw, A, B)
    if not ok:
        return None, "wall test: " + why
    return int(lo + f), "border passes the middle at %d" % (lo + f)


def run_one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import edgesteps17_wall2 as W
        from ..edge_crossing.signals import Geometry
        p = RD / (video + ".json")
        if not p.exists():
            return []
        br = [b for b in json.loads(p.read_text(encoding="utf-8"))["border_runs"] if b["pair"] is not None]
        if not br:
            return []
        d = rows_of(video)
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        placed = [q["frame"] for q in chain["placed"]]
        out, res, vw = [], None, None
        try:
            places = sorted({tuple(b["place"]) for b in br})
            for lo, hi in places:
                toks = [dict(kind="cell", pos=float(r["read"]), start=int(r["start"]), end=int(r["end"])) for r in d["runs"]
                        if r["decided"] and int(r["place_lo"]) == lo and int(r["place_hi"]) == hi]
                bt = [dict(kind="border", pos=b["pair"] + 0.5, start=b["start"], end=b["end"]) for b in br if tuple(b["place"]) == (lo, hi)]
                # a cell run that overlaps a border run in time read the same resting frames with the cell-in-front crop (wall 0.05-0.10 cell from the middle):
                # the border run supersedes it
                toks = [t for t in toks if not any(t["start"] <= b["end"] and b["start"] <= t["end"] for b in bt)] + bt
                toks.sort(key=lambda t: t["start"])
                if any(b2["pos"] < a["pos"] for a, b2 in zip(toks, toks[1:])):
                    out.append(dict(video=video, A=lo, B=hi, accepted=False, reason="tokens fall"))
                    continue
                for L, R in zip(toks, toks[1:]):
                    k = int(np.floor(L["pos"]))
                    if R["pos"] not in (k + 1, k + 1.5) or (L["kind"] == "cell" and R["kind"] == "cell"):
                        continue
                    A, B = L["end"], R["start"]
                    if B <= A or any(L["start"] <= f <= R["end"] for f in placed):      # no cut of the chain anywhere across the two tokens (that tray change is cut)
                        continue
                    if vw is None:
                        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
                    f, why = resolve(vw, A, B, L["kind"], R["kind"])
                    out.append(dict(video=video, A=A, B=B, n=k, left=L["kind"], right=R["kind"], accepted=f is not None, frame=f, reason=why))
                    if f is not None and L["kind"] == "border":
                        # v54a: the wall RESTS on the middle from s_rest to the pass f, so the tray change k|k+1 may be cut anywhere in [s_rest, f] (the arrival is the first crossing, the pass is
                        # where this step cuts). The step answers "did the pass happen here" only when the stretch before the cut holds more than half of pellet k WHEREVER in the rest the cut
                        # falls, i.e. when the rest is not longer than the presentation before it (s_rest - previous cut). Otherwise the pellet named for that stretch depends on which frame of the
                        # rest is the cut: not sure, the step says no (any chain cut at the arrival stays where it is) and the pellet goes on to the next step / a person.
                        s_rest = L["start"]
                        for t_ in reversed([t_ for t_ in toks if t_["start"] < L["start"]]):
                            if t_["kind"] == "border" and t_["pos"] == L["pos"]:
                                s_rest = t_["start"]
                            else:
                                break
                        prev_ = [t_ for t_ in toks if t_["end"] < L["start"] and (t_["pos"] == k or t_["pos"] == k - 0.5)]
                        arr_ = [c_ for c_ in placed if (prev_[-1]["end"] if prev_ else lo) < c_ < L["start"]]
                        if len(arr_) == 1:
                            s_rest = min(s_rest, arr_[0])
                        p0_ = max([c_ for c_ in placed if c_ < s_rest], default=lo)
                        if f - s_rest > 0.9 * (s_rest - p0_):      # v55a: 0.9 of the presentation before (was 1.0): without the list, a rest as long as a whole presentation (ratio 0.98-1.0 in <video>, <video>, <video>) puts the cut far from the arrival; the kept cases lie at 0.75 and below
                            out[-1].update(accepted=False, frame=None, reason="the wall rests on the middle for %d frames, longer than the %d frames shown before it: where the cut falls in the rest is not sure" % (f - s_rest, s_rest - p0_))
                            continue
                    if f is not None:
                        if res is None:
                            res = json.loads(json.dumps(chain))
                        # the same border may already be cut at its ARRIVAL (step 20/21) before it came to rest on the middle: a chain cut between the end of the last
                        # token that still shows cell k in front (cell k read, or the border (k-1, k) on the middle) and the pass is that tray change; by the project's answer 1
                        # it moves to the pass instead of a second cut being added
                        prev = [t for t in toks if t["end"] < L["start"] and (t["pos"] == k or t["pos"] == k - 0.5)]
                        lo_k = prev[-1]["end"] if prev else lo
                        same = [q for q in res["placed"] if lo_k < q["frame"] < L["start"]]
                        if len(same) == 1:
                            # it is the same border only when the wall stays on the middle from that cut to the rest (no other cell moves past in between)
                            from . import edgesteps20_run as E20
                            l0, uu, _ = vw.window(same[0]["frame"], L["start"])
                            if not np.all(np.abs(uu[np.isfinite(uu)]) <= E20.T_PX):
                                # a chain cut between the last proof of cell k and the rest that is not this resting border: which tray change it is cannot be
                                # told from the wall (it may be this border passing and coming back) - to a person
                                out[-1].update(accepted=False, frame=None, reason="an earlier chain cut since the last proof of cell %d is not the resting border" % k)
                                continue
                        if len(same) > 1:
                            out[-1].update(accepted=False, reason="several chain cuts before the rest")
                            continue
                        if same:
                            q = same[0]
                            q["note"] = "moved from %d (arrival) to the pass: %s" % (q["frame"], why)
                            placed.remove(q["frame"])
                            q["frame"], q["check"], q["bracket"] = int(f), "37_pass_in_half_offset_window_moved", [A, B]
                            out[-1]["reason"] = "moved from the arrival: " + why
                        else:
                            res["placed"].append(dict(frame=f, check="37_pass_in_half_offset_window", role="interior", note=why, bracket=[A, B], number_kind="half-offset n=%d" % k))
                        placed.append(f)
        finally:
            if vw is not None:
                vw.close()
        if res is not None:
            from ..edge_crossing import driver6 as D6
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / (LABEL + "0") / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return out
    except Exception:
        return [dict(video=video, accepted=False, reason="ERROR " + traceback.format_exc()[-300:])]


def cmd_run():
    import collections
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(run_one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / ("step37_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "A", "B", "n", "left", "right", "accepted", "frame", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / ("step18_brackets_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r.get("accepted"):
                w.writerow([r["video"], "bracket", "True", r["frame"], r["A"], r["B"], r["n"], r["n"] + 1, "", ""])
    print("new windows %d, accepted %d" % (len(rows), sum(bool(r.get("accepted")) for r in rows)))
    print(dict(collections.Counter(r["reason"].split(":")[0][:45] for r in rows if not r.get("accepted"))))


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
    {"read": cmd_read, "gateA": cmd_gate, "run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

"""edgesteps 21: v20a with the per-video filter "the wall agrees with this video's clean-pass cuts" replaced by a test of the WALL ITSELF = version v21a (on v20a).

Why: on dark trays the wall is right and the chain's corner-based cut drifts (tile _step19\\wall_vs_chain_dark_tray_CNT0506_P1.png); the old filter rejected good walls for the
corner points' fault. The new test uses neither the person's cuts nor the chain's cuts. Fixed before scoring, on the bracket window [A - 40, B]:
  SEEN_MIN = 0.8      the wall ridge is found on at least 80% of the frames
  PITCH_TOL = 0.05    the lattice pitch measured by autocorrelation on N_PITCH = 8 frames spread over the bracket is within 5% of the video's median pitch on every frame
                      where it is measured, and measured on at least 6 of them
  STEP_MAX = 0.25     cell widths: between consecutive seen frames the wall moves at most a quarter cell (the one-pitch wrap excepted: steps are taken modulo the pitch)
Only the brackets v20a refused with "wall not agreeing" are tested (the step's other rules are unchanged: edgesteps20_run.decide); a bracket that passes gets step 20's decision.

Arguments (read from sys.argv by the runner): [--workers 2]
Writes _chain\\v21a0\\<video>.json (changed videos), _step21_rows\\v21a\\<video>.json, step18_brackets_v21a.csv (the tile script's input).
"""
import csv
import json
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps17_wall2 as W
from . import edgesteps20_run as E20
from ..edge_crossing.signals import Geometry

SEEN_MIN = 0.8
PITCH_TOL = 0.05
N_PITCH = 8
STEP_MAX = 0.25
LEAD = 40


def wall_quality(vw, A, B):
    import cv2
    g = vw.g
    lo, u, _ = vw.window(A - LEAD, B)
    fin = np.isfinite(u)
    seen = float(np.mean(fin))
    if seen < SEEN_MIN:
        return False, "the wall is seen on %.0f%% of the bracket's frames" % (100 * seen)
    p = vw.pitch
    idx = np.flatnonzero(fin)
    st = [abs(((u[b] - u[a] + p / 2) % p) - p / 2) for a, b in zip(idx[:-1], idx[1:])]
    if st and max(st) > STEP_MAX * p:
        return False, "the wall jumps %.2f cell widths between seen frames" % (max(st) / p)
    ps = []
    for f in np.linspace(A, B, N_PITCH).astype(int):
        vw.cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = vw.cap.read()
        if not ok:
            continue
        G = W.gray(im)
        y0, y1 = int(round(g.slit_y + 8)), int(round(g.slit_y + 48))
        xa, xb = max(0, int(g.mid_x - 46)), min(G.shape[1], int(g.mid_x + 126))
        pp = W.autocorr_pitch(G[y0:y1, xa:xb].mean(axis=0))
        if pp is not None:
            ps.append(pp)
    if len(ps) < 6:
        return False, "the pitch is measured on %d of %d frames" % (len(ps), N_PITCH)
    dev = max(abs(x - p) / p for x in ps)
    if dev > PITCH_TOL:
        return False, "the pitch deviates %.0f%% from the video's" % (100 * dev)
    return True, "seen %.2f, largest step %.2f cells, pitch within %.1f%%" % (seen, (max(st) / p) if st else 0, 100 * dev)


def one(args):
    video, rec = args
    rp = S.OUT / "_step21_rows" / "v21a" / (video + ".json")
    try:
        p20 = S.OUT / "_step20_rows" / "v20a" / (video + ".json")
        rows20 = json.loads(p20.read_text(encoding="utf-8")) if p20.exists() else []
        todo = [r for r in rows20 if r.get("kind") == "wall_not_agreeing"]
        if not todo:
            return []
        chain = json.loads((S.OUT / "_chain" / "v20a" / (video + ".json")).read_text(encoding="utf-8"))
        res = json.loads(json.dumps(chain))
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        rows = []
        try:
            for r in todo:
                A, B = int(r["A"]), int(r["B"])
                ok, why = wall_quality(vw, A, B)
                base = {k: r[k] for k in ("video", "place_lo", "place_hi", "place_outcome", "A", "B", "nL", "nR", "width")}
                base["v19_kind"] = r.get("v19_kind")
                base["wall_test"] = why
                if not ok:
                    d = dict(accepted=False, kind="wall_test_failed", reason=why)
                else:
                    d = E20.decide(vw, A, B)
                rows.append(dict(base, **d))
                if d["accepted"]:
                    from . import edgesteps7_run as R7
                    mk = R7.marks_in(res, A, B)
                    res["unresolved"] = [x for x in res["unresolved"] if x["frame"] not in mk["unresolved"]]
                    res["lost_motion"] = [x for x in res["lost_motion"] if x not in mk["lost_motion"]]
                    res["lost_runs"] = [x for x in res.get("lost_runs", []) if x not in mk["lost_runs"]]
                    res["right_jump_unmatched"] = [x for x in res.get("right_jump_unmatched", []) if x not in mk["right_jump_unmatched"]]
                    res["placed"].append(dict(frame=int(d["frame"]), check="21_border_reaches_middle_wall_test", role="interior", note=d["reason"] + "; " + why,
                                              bracket=[A, B], number_kind="lattice bracket n=%d" % int(r["nL"])))
                    res["placed"].sort(key=lambda q: q["frame"])
        finally:
            vw.close()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rows), encoding="utf-8")
        if any(x["accepted"] for x in rows):
            from ..edge_crossing import driver6 as D6
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / "v21a0" / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return rows
    except Exception:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return []


def main():
    import collections
    a = sys.argv
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    EC.below_normal()
    vids = sorted({r["video"] for p in (S.OUT / "_step20_rows" / "v20a").glob("*.json") for r in json.loads(p.read_text(encoding="utf-8"))
                   if r.get("kind") == "wall_not_agreeing"})
    recs = {r["video"]: r for r in S.trusted()}
    jobs = [(v, recs[v]) for v in vids]
    allrows = []
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for rows in ex.map(one, jobs):
            allrows += rows
    keys = ["video", "place_lo", "place_hi", "place_outcome", "A", "B", "nL", "nR", "width", "v19_kind", "wall_test", "accepted", "kind", "reason", "frame", "gap", "on_frames", "T_cells"]
    with open(S.OUT / "step18_brackets_v21a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print("videos %d, brackets %d, accepted %d, by kind %s" % (len(vids), len(allrows), sum(r["accepted"] for r in allrows), dict(collections.Counter(r["kind"] for r in allrows))))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

"""grid backbone, part C: number the grid. One integer offset m per track (per video when the series is continuous), chosen by a VOTE of tray-number reads from many frames.

Frames: still samples of the tracks (the lattice phase within STILL_CELLS over +-2 samples, the nearest wall at least CLEAR_P cells from the slit middle so the cell in front is
defined), up to PER_RUN frames per still run (a run of at least RUN_MIN frames), thinned to at most MAX_FRAMES per video, spread over the tracks.
Reader: the step-13 reader unchanged (tray_number_step13: its own 7 cells right of the slit, the left cells j = -3, -1, the second-row cells j = 0..4 that read 21 - n; model per
video exactly as edgesteps_numbers.model_name: calib/test/unsplit by model_clean, train by the cross-fitted fold model that did not see the video; thresholds of the reader's own
read_segment are NOT used here, the vote uses the log evidences). The crop is placed from the GRID: the wall left of the slit middle bounds the cell in front, SABL = (wall + OFF,
slit_y + DY), SABR = SABL + RULER; OFF, DY and RULER are per-video constants (medians over up to 40 rest frames of the corner reader where the wall is seen), no per-frame corner point.
Vote: area exposed at a frame = m + J(t), J(t) = round(0.5 - X(t)) (grid_track). evidence ev_t(n) = sum over the used cells of log(21 p(cell shows the number n expects)); a
hypothesis m scores sum_t [ev_t(J_t + m) - mean_n ev_t(n)] over the frames where J_t + m is in 1..20. m = argmax; margin = best minus second best (log units); flags = frames whose own
argmax (frame evidence margin >= FRAME_MARGIN) names another area than J_t + m*, with the source that disagrees (right cells / left cells / second row).
Writes _numbers\\<video>.json (+ .npz with the per-frame evidences). Stamped like the other caches.
"""
import json
import os
import sys
import time
import traceback
from ..serial_executor import SerialExecutor
from pathlib import Path

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import grid_run as GR
from . import grid_track as GT
from . import late_tray_lib as L

OUT = GR.OUT
STILL_CELLS = 0.03
CLEAR_P = 0.15
RUN_MIN = 16
PER_RUN = 3
MAX_FRAMES = 160
FRAME_MARGIN = 8.0
N_CONST = 40
SCRIPTS = ("grid_numbers.py", "grid_track.py", "grid_lib.py", "late_tray_lib.py", "tray_number_step13.py", "tray_number_common.py", "tray_number_train.py")
LOG21 = float(np.log(21.0))


def specs_and_lab():
    from . import tray_number_step13 as S13
    RIGHT_J = tuple(range(0, 7))
    specs = [("U", j, 0, 0) for j in RIGHT_J] + [("U", j, S13.LEFT_DX, 0) for j in S13.LEFT_J] + [("L", j, S13.LOWER_DX, S13.LOWER_DY_PX) for j in S13.LOWER_J]
    lab = S13.label_tables([(r, j) for r, j, _, _ in specs])
    return S13, specs, lab, len(RIGHT_J)


def lp_frames(mp4, jobs, net, S13, specs, n_right):
    """jobs: list of (frame, geometry dict with SABL, SABR). -> lp (n, S, 21), ok (n, S)"""
    import cv2
    from . import tray_number_common as TC
    from . import tray_number_train as T
    lp = np.zeros((len(jobs), len(specs), 21), np.float32)
    ok = np.zeros((len(jobs), len(specs)), bool)
    cap = cv2.VideoCapture(mp4)
    for i in sorted(range(len(jobs)), key=lambda i: jobs[i][0]):
        f, g = jobs[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        okr, im = cap.read()
        if not okr:
            continue
        w, valid = S13.wide_warp(im, g)
        cells, okc = S13.cut_cells(w, valid, specs)
        cells[:n_right] = T.cells_of(TC.crop(im, g)[None])[0]
        okc[:n_right] = True
        ok[i] = okc
        lp[i] = S13.log_probs_cells(net, cells)
    cap.release()
    return lp, ok


def evidence_sub(S13, lp, ok, lab, cols):
    return S13.evidence_ext(lp[:, cols], ok[:, cols], lab[:, cols])


def wall_left(u, mid, p):
    """x of the wall left of the slit middle (the one that bounds the cell in front of it on its left); u = signed distance slit middle -> nearest wall"""
    return mid + u if u < 0 else mid + u - p


def constants(rec, mid, slit_y, pitch, f, u, seen):
    """per-video crop constants from rest frames of the corner reader where the wall is seen"""
    from . import nextsteps_lib as NL
    from . import tray_number_common as TC
    df = TC.load_pose(rec["pose_path"])
    mask = NL.rest_mask(df, TC.slit_mid_x(df))
    off, dy, rl = [], [], []
    ok_idx = np.flatnonzero(seen & (np.abs(u) >= CLEAR_P * pitch))
    ok_idx = [i for i in ok_idx if f[i] < len(mask) and mask[f[i]]]
    if len(ok_idx) < 10:
        return None
    pick = np.array(ok_idx)[np.linspace(0, len(ok_idx) - 1, min(N_CONST, len(ok_idx))).astype(int)]
    for i in pick:
        geo = TC.frame_geometry(df, int(f[i]))
        off.append(float(geo["SABL"][0] - wall_left(u[i], mid, pitch)))
        dy.append(float(geo["SABL"][1] - slit_y))
        rl.append(float(np.linalg.norm(geo["SABR"] - geo["SABL"])))
    return dict(off=float(np.median(off)), dy=float(np.median(dy)), ruler=float(np.median(rl)), n=len(pick), off_sd=float(np.std(off)))


def geometry(u, mid, slit_y, pitch, c):
    x = wall_left(u, mid, pitch) + c["off"]
    y = slit_y + c["dy"]
    return {"SABL": np.array([x, y], np.float32), "SABR": np.array([x + c["ruler"], y], np.float32)}


def pick_frames(f, X, tr, u, pitch, seen):
    """still samples with a defined cell in front; -> list of sample indices"""
    n = len(f)
    cand = []
    for i in range(2, n - 2):
        if not np.isfinite(X[i]) or tr[i] < 0:
            continue
        w = X[i - 2:i + 3]
        if not np.all(np.isfinite(w)) or np.ptp(w) > STILL_CELLS or len(set(tr[i - 2:i + 3])) > 1:
            continue
        if abs(u[i]) < CLEAR_P * pitch:
            continue
        cand.append(i)
    # runs
    runs, cur = [], []
    for i in cand:
        if cur and (f[i] - f[cur[-1]] > 8 or tr[i] != tr[cur[-1]]):
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    runs = [r for r in runs if f[r[-1]] - f[r[0]] >= RUN_MIN]
    out = []
    for r in runs:
        q = np.unique(np.linspace(0, len(r) - 1, PER_RUN + 2)[1:-1].astype(int)) if len(r) >= PER_RUN + 2 else [len(r) // 2]
        out += [r[k] for k in q]
    if len(out) > MAX_FRAMES:
        out = [out[k] for k in np.unique(np.linspace(0, len(out) - 1, MAX_FRAMES).astype(int))]
    return out


def vote(J, ev, valid):
    """J (F,) integer cell index of the frame, ev (F, 20) evidence of the 20 hypotheses, valid (F,) frames used. -> (m_best, margin, scores dict m -> score, used per m)"""
    base = ev - ev.mean(axis=1, keepdims=True)
    scores = {}
    for m in range(-40, 41):
        n = J + m
        okf = valid & (n >= 1) & (n <= 20)
        if okf.sum() < 3:
            continue
        scores[m] = float(base[np.flatnonzero(okf), n[okf] - 1].sum())
    if not scores:
        return None, 0.0, {}
    order = sorted(scores, key=lambda m: -scores[m])
    best = order[0]
    margin = scores[best] - scores[order[1]] if len(order) > 1 else scores[best]
    return best, float(margin), scores


def number_video(rec, out_dir, redo=False):
    import torch
    from . import edgesteps_numbers as EN
    from . import tray_number_reality_check as RC
    video = rec["video"]
    ff = Path(out_dir) / "_fit" / (video + ".npz")
    fn = Path(out_dir) / "_numbers" / (video + ".json")
    commits = GR.commits_of(SCRIPTS)
    inputs = L.input_stamp([str(ff)])
    stamp = json.dumps(dict(commits=commits, inputs=inputs))
    if fn.exists() and not redo and not GR.DEV:
        try:
            if json.loads(fn.read_text(encoding="utf-8")).get("stamp") == stamp and not any(c.endswith("@uncommitted") for c in commits):
                return "skip"
        except Exception:
            pass
    fn.parent.mkdir(parents=True, exist_ok=True)
    z = np.load(ff)
    f = z["f"]
    if len(f) == 0:
        fn.write_text(json.dumps(dict(video=video, ok=False, reason="no grid fit", stamp=stamp)), encoding="utf-8")
        return "no_fit"
    pitch, mid, slit_y = float(z["pitch"]), float(z["mid_x"]), float(z["slit_y"])
    seen, u = z["seen"], z["u"].astype(float)
    X, tr, tracks, st = GT.unwrap_tracks(f, u, seen, pitch, z["valid1"], z["u2"].astype(float), z["valid2"], z["amb"])
    u = np.where(np.isfinite(X), (X - np.round(X)) * pitch, np.nan)          # the phase actually used (a loose frame may have used its second candidate)
    seen = np.isfinite(X)
    c = constants(rec, mid, slit_y, pitch, f, u, seen)
    out = dict(video=video, ok=c is not None, stamp=stamp, pitch=pitch, tracks=[], flags=[], constants=c)
    if c is None:
        out["reason"] = "no rest frames with a wall for the crop constants"
        fn.write_text(json.dumps(out), encoding="utf-8")
        return "no_const"
    S13, specs, lab, n_right = specs_and_lab()
    sp = S.reader_split()
    net = RC.net_of(EN.model_name(video, sp))
    idx = pick_frames(f, X, tr, u, pitch, seen)
    jobs = [(int(f[i]), geometry(u[i], mid, slit_y, pitch, c)) for i in idx]
    torch.set_num_threads(2)
    lp, ok = lp_frames(GR.mp4_of(rec), jobs, net, S13, specs, n_right)
    cols_all = list(range(len(specs)))
    cols_right = list(range(n_right))
    cols_left = [i for i, sp_ in enumerate(specs) if sp_[0] == "U" and sp_[1] < 0]
    cols_low = [i for i, sp_ in enumerate(specs) if sp_[0] == "L"]
    ev = evidence_sub(S13, lp, ok, lab, cols_all)
    ev_r = evidence_sub(S13, lp, ok, lab, cols_right)
    ev_l = evidence_sub(S13, lp, ok, lab, cols_left)
    ev_w = evidence_sub(S13, lp, ok, lab, cols_low)
    Jall = np.round(0.5 - X[idx]).astype(int) if len(idx) else np.zeros(0, int)
    trk = tr[idx] if len(idx) else np.zeros(0, int)
    for t in tracks:
        sel = np.flatnonzero(trk == t["id"])
        rec_t = dict(t)
        rec_t["n_frames_read"] = int(len(sel))
        rec_t["m"] = None
        if len(sel) >= 3:
            m, margin, scores = vote(Jall[sel], ev[sel], np.ones(len(sel), bool))
            if m is not None:
                rec_t["m"], rec_t["margin"] = int(m), margin
                # frames of this track that argue against the voted m (frame evidence margin high enough to decide)
                nbest = Jall[sel] + m
                nfr = 0
                for k, s_ in enumerate(sel):
                    n_ = nbest[k]
                    if not (1 <= n_ <= 20):
                        out["flags"].append(dict(track=t["id"], frame=int(f[idx[s_]]), implied=int(n_), read=None, why="implied area outside 1..20"))
                        continue
                    o = np.argsort(-ev[s_])
                    fm = float(ev[s_][o[0]] - ev[s_][o[1]])
                    if fm >= FRAME_MARGIN:
                        nfr += 1
                        if o[0] + 1 != n_:
                            srcs = []
                            for nm, e_ in (("right", ev_r), ("left", ev_l), ("second_row", ev_w)):
                                if np.any(e_[s_] != 0):
                                    oo = np.argsort(-e_[s_])
                                    if oo[0] + 1 != n_ and e_[s_][oo[0]] - e_[s_][oo[1]] >= FRAME_MARGIN:
                                        srcs.append(nm)
                            out["flags"].append(dict(track=t["id"], frame=int(f[idx[s_]]), implied=int(n_), read=int(o[0] + 1), frame_margin=round(fm, 1), sources=srcs))
                rec_t["frames_decisive"] = nfr
                top = sorted(scores, key=lambda m_: -scores[m_])[:3]
                rec_t["top"] = [[int(m_), round(scores[m_], 1)] for m_ in top]
        out["tracks"].append(rec_t)
    fn.write_text(json.dumps(out), encoding="utf-8")
    np.savez_compressed(fn.with_suffix(".npz"), idx=np.array(idx, int), f=f[idx] if len(idx) else np.zeros(0, int), ev=ev, ev_r=ev_r, ev_l=ev_l, ev_w=ev_w, J=Jall, track=trk)
    return "ok"


def one(args):
    rec, out_dir, redo = args
    GR.idle_priority()
    t0 = time.time()
    try:
        st = number_video(rec, out_dir, redo)
        return rec["video"], st, time.time() - t0
    except Exception:
        (Path(out_dir) / ("_%s.numbers.error.txt" % rec["video"])).write_text(traceback.format_exc(), encoding="utf-8")
        return rec["video"], "error", time.time() - t0


def main():
    a = sys.argv[1:]
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    out_dir = Path(a[a.index("--out") + 1]) if "--out" in a else OUT
    recs = GR.trusted_checked()
    if "--videos" in a:
        want = a[a.index("--videos") + 1].split(",")
        recs = [r for r in recs if r["video"] in want]
    GR.idle_priority()
    t0 = time.time()
    cnt = {}
    with SerialExecutor(max_workers=workers, initializer=GR.idle_priority) as ex:
        for i, (v, st, dt) in enumerate(ex.map(one, [(r, out_dir, "--redo" in a) for r in recs], chunksize=1)):
            cnt[st] = cnt.get(st, 0) + 1
            print("%d/%d %s %s %.0fs (total %.0fs)" % (i + 1, len(recs), v, st, dt, time.time() - t0), flush=True)
    print("done", cnt, flush=True)


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

"""edgesteps 2: step 2, read the tray number inside each clean stretch the chain made (v3a, v3b, ...).

Uses the tray-number reader unchanged (tray_number_*.py, imported, not edited): thresholds margin 8, at least 60 percent of the frames
agree, at least 3 frames; the ORIGINAL frame choice (frames at least 150 from either cut, tray at rest, confident corner points, scoring
area near the slit middle, up to 6 per stretch; random jitter seeded by the video and the stretch). The scaled frame choice is not used.
Models: calib, test, unsplit and other unseen videos by model_clean.pt (never trained on them); train videos by the two-fold cross-fitted
model that did not see them (as tray_number_reality_check.model_for).
Per-frame network output is cached per video (_lp\\<video>.npz) so that a later version re-reads only new frames.
Nothing places or moves a cut. A stretch that is not clean is not read.

Arguments (read from sys.argv by the runner): --label v3a [--workers 3]
Writes <steps folder>\\_numbers\\<label>\\<video>.json: per stretch (index in stretches): frames, n_frames, read, margin, agree, decided.
"""
from .. import run_env
import json
import os
import sys
import time
import traceback
import zlib
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import tray_number_common as TC
from . import tray_number_reality_check as RC

N_PER = RC.N_PER


def model_name(video, sp):
    return run_env.reader_model_name(video)


def lp_of_frames(video, pose_path, mp4, frames, geo, model, cache_file):
    """log-probabilities (n, 7, 21) of the cells for the given frames, from the cache and, for new frames, from the video."""
    import cv2
    import torch
    from . import tray_number_train as T
    torch.set_num_threads(2)
    cached = {}
    if os.path.exists(cache_file):
        with np.load(cache_file) as z:
            lpall, frall = z["lp"], z["frames"]
        cached = {int(f): lpall[i] for i, f in enumerate(frall)}
    need = [f for f in frames if f not in cached]
    if need:
        cap = cv2.VideoCapture(mp4)
        strips, ok_f = [], []
        for f in need:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if ok:
                strips.append(TC.crop(im, geo[f]))
                ok_f.append(f)
        cap.release()
        if strips:
            strips = np.array(strips, np.uint8).reshape(-1, TC.CROP_H, TC.CROP_W)
            with torch.no_grad():
                x = torch.from_numpy(T.cells_of(strips).reshape(-1, 1, TC.CROP_H, T.CELL_W))
                lp = torch.log_softmax(RC.net_of(model)(x), 1).numpy().reshape(len(strips), RC.N_CELLS, 21)
            for f, l in zip(ok_f, lp):
                cached[f] = l.astype(np.float32)
        fr = sorted(cached)
        tmp = cache_file + ".tmp.npz"
        np.savez_compressed(tmp, frames=np.array(fr, np.int32), lp=np.array([cached[f] for f in fr], np.float32))
        for attempt in range(8):
            try:
                os.replace(tmp, cache_file)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                import time as _t
                _t.sleep(1.5)
    return cached


def one(args):
    video, pose_path, label, model, redo = args
    out = S.OUT / "_numbers" / label / (video + ".json")
    if out.exists() and not redo:
        return video, "skip"
    try:
        RC.low_priority()
        chain = json.loads((S.OUT / "_chain" / label / (video + ".json")).read_text(encoding="utf-8"))
        df = TC.load_pose(pose_path)
        mid = TC.slit_mid_x(df)
        mp4 = run_env.video_path()
        plan, geo = {}, {}
        for i, st in enumerate(chain["stretches"]):
            if not st["clean"]:
                continue
            rng = np.random.default_rng(zlib.crc32(video.encode()) * 7 + int(st["a"]))
            fr = TC.sample_frames(df, [st["a"], st["b"]], 1, N_PER, mid, rng)
            plan[i] = [f for f, _ in fr]
            for f, g in fr:
                geo[f] = g
        # candidate cuts inside a stretch that is not clean: every mark the chain made (a tray change it saw but could not place, a right-corner jump with no
        # left-edge jump, a long loss of the left edge, tracking lost while the tray moved), merged within 15 frames. The stretch is cut at them into
        # sub-stretches whose numbers are read (the number-based check of candidate cuts).
        subplan = {}
        for i, st in enumerate(chain["stretches"]):
            if st["clean"]:
                continue
            marks = ([(u["frame"], "unplaced tray change") for u in chain["unresolved"]] + [(a_, "tracking lost while the tray moved") for a_, b_ in chain["lost_motion"]]
                     + [(a_, "left edge lost for a long stretch") for a_, b_ in chain.get("lost_runs", [])]
                     + [(f_, "right corners jump, no left-edge jump") for f_ in chain.get("right_jump_unmatched", [])])
            marks = sorted(m for m in marks if st["a"] < m[0] < st["b"])
            cand = []
            for m in marks:
                if not cand or m[0] - cand[-1][0] > 15:
                    cand.append(m)
            bounds = [st["a"]] + [m[0] for m in cand] + [st["b"]]
            subs = []
            for t in range(len(bounds) - 1):
                rng = np.random.default_rng(zlib.crc32(video.encode()) * 11 + int(bounds[t]))
                fr = TC.sample_frames(df, [bounds[t], bounds[t + 1]], 1, N_PER, mid, rng)
                subs.append([f for f, _ in fr])
                for f, g in fr:
                    geo[f] = g
            subplan[i] = (cand, bounds, subs)
        os.makedirs(str(S.OUT / "_lp"), exist_ok=True)
        cached = lp_of_frames(video, pose_path, mp4, sorted(geo), geo, model, str(S.OUT / "_lp" / (video + ".npz"))) if geo else {}
        lab = RC.label_table()
        res = {}
        for i, fl in plan.items():
            fl = [f for f in fl if f in cached]
            if fl:
                ev = RC.evidence(np.array([cached[f] for f in fl]), lab)
                r = RC.read_segment(ev)
            else:
                r = RC.read_segment(np.zeros((0, 20), np.float32))
            r["frames"] = fl
            res[str(i)] = r
        sub = {}
        for i, (cand, bounds, subs) in subplan.items():
            reads = []
            for t, fl in enumerate(subs):
                fl = [f for f in fl if f in cached]
                r = RC.read_segment(RC.evidence(np.array([cached[f] for f in fl]), lab)) if fl else RC.read_segment(np.zeros((0, 20), np.float32))
                r.update(frames=fl, a=int(bounds[t]), b=int(bounds[t + 1]))
                reads.append(r)
            sub[str(i)] = dict(candidates=[[int(f), k] for f, k in cand], subs=reads)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(video=video, model=model, stretches=res, sub=sub)), encoding="utf-8")
        os.replace(tmp, out)
        return video, "ok"
    except Exception:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error"


def main():
    a = sys.argv
    label = a[a.index("--label") + 1]
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    sp = S.reader_split()
    jobs = [(r["video"], r["pose_path"], label, model_name(r["video"], sp), redo) for r in S.trusted()
            if (S.OUT / "_chain" / label / (r["video"] + ".json")).exists()]
    t0 = time.time()
    counts = {}
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for i, (v, st) in enumerate(ex.map(one, jobs, chunksize=2)):
            counts[st] = counts.get(st, 0) + 1
            if (i + 1) % 25 == 0:
                print("%d/%d %.0fs %s" % (i + 1, len(jobs), time.time() - t0, counts), flush=True)
    print("done %d videos in %.0f s: %s" % (len(jobs), time.time() - t0, counts))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

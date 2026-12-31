#!/usr/bin/env python
"""Fit a CANDIDATE per-frame reach model from pose files and person-marked reaches.

A candidate is a model file for scoring, not for use: this script never writes
into the package's model folder and never overwrites a file. The detector
keeps loading the model it ships with until someone changes the package.

The recipe is the shipped model's: gradient-boosted trees over the detector's
own per-frame features (``mousereach.reach.v8.features``), each frame weighted
so reach frames and other frames count the same in total, and frames next to a
reach's start or stop weighted down (``--boundary-weight``, 1 frame of buffer
on each side of the change).

Two more weightings can be asked for, both meant to make short reaches count
for more (a per-frame fit otherwise counts a reach in proportion to its
length):

  --weighting small         frames of reaches of at most --small-frames frames
                            weigh --small-factor times as much and are not
                            weighted down at their start and stop
  --weighting equal-reach   every reach carries the same total weight whatever
                            its length

Inputs are the two tables ``score_reach_detection.py`` reads:

  VIDEOS.csv   video, pose_file[, exhaustive]
  TRUTH.csv    video, start_frame, end_frame

Only videos whose reaches were all marked can teach the model what is not a
reach, so a video with ``exhaustive`` 0 is left out of the fit.

One model from every listed video:

    python tools/train_reach_model_candidate.py --videos VIDEOS.csv --truth TRUTH.csv --out DIR/candidate_name.joblib

Models for scoring videos they were not fitted on (--folds K): the videos are
dealt into K groups; K models are written, each fitted without one group, and
beside them a copy of VIDEOS.csv with a ``model_file`` column that names, for
every video, the model that did not see it. ``score_reach_detection.py`` reads
that column, so its numbers are then for unseen videos throughout.

    python tools/train_reach_model_candidate.py --videos VIDEOS.csv --truth TRUTH.csv --out DIR/candidate_name.joblib --folds 5
    python tools/score_reach_detection.py --videos DIR/candidate_name_videos_by_fold.csv --truth TRUTH.csv --out RESULTS

Beside every model a ``.meta.json`` says what it was fitted on and how.
Per-video feature tables are kept in --cache so a second fit does not rebuild
them.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

WEIGHTINGS = ("boundary", "small", "equal-reach")


# ---------------------------------------------------------------------------------------------------------------------------- inputs
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _flag(value, default=True):
    s = str(value if value is not None else "").strip().lower()
    if s == "":
        return default
    return s in ("1", "true", "yes", "y")


def features_of_one_video(job):
    """Build (or find in the cache) one video's feature table. Returns (video, cache file, frames, error text)."""
    video, pose_file, cache = job
    out = os.path.join(cache, video + ".npz")
    try:
        import numpy as np
        if os.path.exists(out):
            with np.load(out) as z:
                return video, out, int(z["X"].shape[0]), ""
        from mousereach.reach.v8.features import extract_features, feature_columns, load_dlc_h5
        X = extract_features(load_dlc_h5(Path(pose_file)))[list(feature_columns())].to_numpy(dtype="float32")
        tmp = out + ".tmp.npz"
        np.savez(tmp, X=X)
        os.replace(tmp, out)
        return video, out, int(X.shape[0]), ""
    except Exception as e:                                   # one unreadable pose file must not lose the others' work
        return video, out, 0, "%s: %s" % (type(e).__name__, e)


# ---------------------------------------------------------------------------------------------------------------------------- labels and weights
def labels_of(reaches, n_frames):
    """Per-frame arrays for one video: is-reach (0/1), index of the reach (-1 outside), length of the reach (0 outside).
    ``reaches`` is [(start_frame, end_frame), ...], both frames included; an entry that ends before it starts is skipped."""
    import numpy as np
    y = np.zeros(n_frames, np.int8)
    rid = np.full(n_frames, -1, np.int32)
    length = np.zeros(n_frames, np.int32)
    for i, (a, b) in enumerate(reaches):
        a, b = int(a), int(b)
        if b < a:
            continue
        a, b = max(0, a), min(n_frames - 1, b)
        y[a:b + 1] = 1
        rid[a:b + 1] = i
        length[a:b + 1] = b - a + 1
    return y, rid, length


def near_a_boundary(rid, buffer=1):
    """True on the frames either side of every change of reach index, widened by ``buffer`` frames each way."""
    import numpy as np
    n = len(rid)
    change = np.zeros(n, bool)
    if n >= 2:
        bp = rid[1:] != rid[:-1]
        change[1:] |= bp
        change[:-1] |= bp
    out = change.copy()
    for d in range(1, buffer + 1):
        out[d:] |= change[:-d]
        out[:-d] |= change[d:]
    return out


def frame_weights(y, near, length, weighting, boundary_weight, small_frames, small_factor):
    """Per-frame weights over the whole training table (the arrays of all videos, joined)."""
    import numpy as np
    n = len(y)
    n_reach = int(y.sum())
    if n_reach == 0 or n_reach == n:
        raise SystemExit("the training videos hold no reach frames, or nothing else")
    balance = np.where(y == 1, n / (2.0 * n_reach), n / (2.0 * (n - n_reach)))
    if weighting == "boundary":
        w = balance * np.where(near, boundary_weight, 1.0)
    elif weighting == "small":
        small = (length > 0) & (length <= small_frames)
        w = balance * np.where(small, small_factor, np.where(near, boundary_weight, 1.0))
    elif weighting == "equal-reach":
        per = np.where(length > 0, 1.0 / np.maximum(length, 1), 0.0)
        per = per * (n_reach / per.sum())                    # reach frames keep their summed weight
        w = balance * np.where(y == 1, per, 1.0) * np.where(near & (y == 0), boundary_weight, 1.0)
    else:
        raise SystemExit("unknown weighting %r" % weighting)
    return w.astype(np.float32)


def fold_of_videos(videos, folds, seed):
    """Deal the videos into ``folds`` groups: sorted, shuffled with ``seed``, dealt round-robin."""
    import numpy as np
    u = np.array(sorted(videos))
    np.random.RandomState(seed).shuffle(u)
    return {str(v): i % folds for i, v in enumerate(u)}


# ---------------------------------------------------------------------------------------------------------------------------- fitting
def refuse_unsafe_target(path):
    """A candidate never lands in the package's model folder and never replaces a file."""
    import mousereach.reach.v8 as v8
    path = Path(path).resolve()
    shipped = Path(v8.DEFAULT_MODEL_PATH).resolve()
    if path.parent == shipped.parent:
        raise SystemExit("refused: %s is the folder of the model the detector ships with; write the candidate elsewhere" % path.parent)
    if path.name == shipped.name:
        raise SystemExit("refused: a candidate may not carry the shipped model's file name (%s)" % shipped.name)
    if path.exists():
        raise SystemExit("refused: %s exists already; give the candidate a new name" % path)
    if path.suffix != ".joblib":
        raise SystemExit("--out must end in .joblib")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_one(out_path, train, table, a, note):
    """Fit on the videos in ``train`` (names) and write the model and its .meta.json."""
    import joblib
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    import mousereach.reach.v8 as v8
    from mousereach.reach.v8.features import feature_columns
    Xs, ys, nears, lengths = [], [], [], []
    for v in train:
        with np.load(table[v]["cache"]) as z:
            X = z["X"]
        y, rid, length = labels_of(table[v]["reaches"], len(X))
        Xs.append(X)
        ys.append(y)
        nears.append(near_a_boundary(rid, a.boundary_buffer))
        lengths.append(length)
    X = np.concatenate(Xs)
    del Xs
    y, near, length = np.concatenate(ys), np.concatenate(nears), np.concatenate(lengths)
    w = frame_weights(y, near, length, a.weighting, a.boundary_weight, a.small_frames, a.small_factor)
    t0 = time.time()
    model = HistGradientBoostingClassifier(max_iter=a.max_iter, learning_rate=a.learning_rate, max_depth=a.max_depth,
                                           random_state=a.random_state, early_stopping=False)
    model.fit(X, y, sample_weight=w)
    seconds = time.time() - t0
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": list(feature_columns())}, out_path)
    meta = dict(
        what="candidate per-frame reach model; not the model the detector ships with",
        note=note,
        model_file=out_path.name,
        model_sha256=sha256_of(out_path),
        fitted_with_package_version=v8.VERSION,
        fitted_with_package_folder=str(Path(v8.__file__).resolve().parent),
        videos=sorted(train),
        n_videos=len(train),
        n_frames=int(len(y)),
        n_reach_frames=int(y.sum()),
        n_reaches=int(sum(1 for v in train for s, e in table[v]["reaches"] if int(e) >= int(s))),
        n_reach_frames_of_small_reaches=int(((length > 0) & (length <= a.small_frames)).sum()),
        recipe=dict(weighting=a.weighting, boundary_buffer=a.boundary_buffer, boundary_weight=a.boundary_weight,
                    small_frames=a.small_frames, small_factor=a.small_factor, max_iter=a.max_iter,
                    learning_rate=a.learning_rate, max_depth=a.max_depth, random_state=a.random_state, early_stopping=False),
        fit_seconds=round(seconds, 1),
    )
    with open(str(out_path)[:-len(".joblib")] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("fitted %s on %d videos, %d frames, %d reach frames in %.0f s" % (out_path.name, len(train), len(y), int(y.sum()), seconds), flush=True)
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--out", required=True, help="the candidate's file (.joblib); with --folds, <name>_fold<k>.joblib beside it")
    p.add_argument("--cache", help="folder for per-video feature tables (default: <folder of --out>/features)")
    p.add_argument("--weighting", choices=WEIGHTINGS, default="boundary")
    p.add_argument("--boundary-buffer", type=int, default=1)
    p.add_argument("--boundary-weight", type=float, default=0.7)
    p.add_argument("--small-frames", type=int, default=5)
    p.add_argument("--small-factor", type=float, default=5.0)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--folds", type=int, default=0, help="write this many models, each fitted without one group of videos")
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--leave-out", default="", help="comma-separated videos to keep out of the fit")
    p.add_argument("--workers", type=int, default=16, help="processes that build feature tables")
    p.add_argument("--threads", type=int, default=16, help="threads of the fit")
    a = p.parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"                               # feature workers stay single-threaded
    out = Path(a.out)
    stem = str(out)[:-len(".joblib")] if str(out).endswith(".joblib") else str(out)
    targets = [out] if a.folds < 2 else [Path("%s_fold%d.joblib" % (stem, k)) for k in range(a.folds)]
    for t in targets:
        refuse_unsafe_target(t)

    videos = read_csv(a.videos)
    truth = read_csv(a.truth)
    left_out = {v for v in a.leave_out.split(",") if v}
    reaches = {}
    for r in truth:
        reaches.setdefault(r["video"], []).append((int(float(r["start_frame"])), int(float(r["end_frame"]))))
    cache = a.cache or os.path.join(str(out.parent), "features")
    os.makedirs(cache, exist_ok=True)
    table, failed = {}, []
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(videos)))) as ex:
        for f in as_completed([ex.submit(features_of_one_video, (v["video"], v["pose_file"], cache)) for v in videos]):
            video, path, n, err = f.result()
            if err:
                failed.append("%s: %s" % (video, err))
            table[video] = dict(cache=path, n=n, reaches=sorted(reaches.get(video, [])))
    if failed:
        raise SystemExit("feature tables could not be built for:\n  " + "\n  ".join(failed))
    usable = [v["video"] for v in videos if _flag(v.get("exhaustive"), True) and v["video"] not in left_out]
    if not usable:
        raise SystemExit("no video is left to fit on")
    print("feature tables ready for %d videos; %d can be fitted on" % (len(videos), len(usable)), flush=True)

    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    if a.folds < 2:
        fit_one(out, usable, table, a, note="fitted on every listed video whose reaches were all marked")
        return 0
    fold = fold_of_videos([v["video"] for v in videos], a.folds, a.fold_seed)
    for k in range(a.folds):
        fit_one(targets[k], [v for v in usable if fold[v] != k], table, a,
                note="fold %d of %d (seed %d): fitted without the videos of this fold" % (k, a.folds, a.fold_seed))
    by_fold = "%s_videos_by_fold.csv" % stem
    columns = list(videos[0].keys()) + [c for c in ("fold", "model_file") if c not in videos[0]]
    with open(by_fold, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for v in videos:
            w.writerow(dict(v, fold=fold[v["video"]], model_file=str(targets[fold[v["video"]]].resolve())))
    print("wrote %s (each video with the model that did not see it)" % by_fold, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

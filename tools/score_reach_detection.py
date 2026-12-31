"""Score the reach detection of the checked-out code against reaches a person marked, by exact frames.

This is a check script, not a test: it needs pose files and a table of marked reaches, none of which the repository holds.

    python tools/score_reach_detection.py --videos VIDEOS.csv --truth TRUTH.csv --out OUT_DIR
                                          [--workers N] [--set NAME=VALUE ...] [--label TEXT] [--by COLUMN] [--only a,b,c]
    python tools/score_reach_detection.py --compare OUT_DIR_A OUT_DIR_B [--out OUT_DIR]

VIDEOS.csv   one row per video: video (its id), pose_file (the pose .h5 of that video), and optionally exhaustive (1 when every reach of the video is marked, so that a
             detected event with no marked reach is a false one; 0 when absence of a mark proves nothing; default 1). Any further column can be named with --by.
TRUTH.csv    one row per marked reach: video, start_frame, end_frame (both included), and optionally small (1 for the reaches to be reported apart as "small").
             A row whose end frame lies before its start frame has no frames; it stays in every total and counts as missed.
OUT_DIR      events.csv (every detected event and how it pairs), person.csv (every marked reach and how it pairs), per_video.csv, summary.json, summary.txt.
--set        a keyword of mousereach.reach.v8.detect_reaches_v8, e.g. --set min_span=2 --set rescue_enabled=true. With no --set the detection runs exactly as the
             pipeline calls it.
A model_file column in VIDEOS.csv gives a video its own model file instead of the shipped one (for models fitted without that video;
`tools/train_reach_model_candidate.py --folds` writes such a table).

--by         also give the summary per level of that column of VIDEOS.csv (for example a column naming the set a video was left out of).
--compare    no detection is run: the two summaries are laid side by side (B minus A in the last column) and the marked reaches whose status differs are listed.

The detection is run on each pose file by the package's own call (features.load_dlc_h5, then detect_reaches_v8), one video per worker process. Which code ran is
written into the summary: the package folder, its version, the model file and that file's SHA-256.

THE PAIRING RULE (frames only, never ids)
  1. Shared frames of a detected event (first..last frame, both included) and a marked reach (start..end, both included) = the frame numbers in both.
  2. All (event, marked reach) couples of one video sharing at least one frame are listed, most shared frames first (ties: smaller |start offset| + |stop offset|
     first, then the earlier marked reach, then the earlier event).
  3. Going down the list, a couple becomes a pair when neither side is paired yet (one to one).
  Left over: a marked reach sharing frames only with events paired elsewhere is MERGED; a marked reach sharing no frame with any event is MISSED; an event sharing
  frames only with marked reaches paired elsewhere is a SPLIT PIECE; an event sharing no frame with any marked reach has NO MARKED REACH.
  Offsets of a pair: event's first frame minus the reach's start frame, event's last frame minus the reach's end frame (negative = the detection is earlier).

WHAT IS REPORTED (for all marked reaches, and for the small ones)
  start exact, stop exact, both exact, both within 2 frames, missed, merged; events with no marked reach (in all videos, and in the exhaustively marked videos only).
  Shares are of ALL marked reaches: a reach that is missed or merged is not exact.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

P_PAIRED, P_MERGED, P_MISSED = "paired", "merged", "missed"
E_PAIRED, E_SPLIT, E_NONE = "paired", "split piece", "no marked reach"
COUNTS = ("marked_reaches", "paired", "start_exact", "stop_exact", "both_exact", "both_within_2", "missed", "merged")
EVENT_COUNTS = ("events", "events_paired", "events_split_piece", "events_no_marked_reach", "events_no_marked_reach_exhaustive_videos")


# ---------------------------------------------------------------------------------------------------------------------------- pairing
def pair_one_video(P, D):
    """P: (n, 2) marked reaches, D: (m, 2) detected events, first and last frame both included. Returns (person, event) dicts of arrays (the rule: module docstring)."""
    P = np.asarray(P, dtype=np.int64).reshape(-1, 2)
    D = np.asarray(D, dtype=np.int64).reshape(-1, 2)
    n, m = len(P), len(D)
    pp = np.full(n, -1)
    dp = np.full(m, -1)
    pn = np.zeros(n, int)
    dn = np.zeros(m, int)
    if n and m:
        ov = np.minimum(P[:, 1][:, None], D[:, 1][None, :]) - np.maximum(P[:, 0][:, None], D[:, 0][None, :]) + 1
        pos = ov > 0
        pn = pos.sum(1)
        dn = pos.sum(0)
        ii, jj = np.nonzero(pos)
        dist = np.abs(D[jj, 0] - P[ii, 0]) + np.abs(D[jj, 1] - P[ii, 1])
        for k in np.lexsort((jj, ii, dist, -ov[ii, jj])):
            i, j = ii[k], jj[k]
            if pp[i] < 0 and dp[j] < 0:
                pp[i] = j
                dp[j] = i
    pst = np.where(pp >= 0, P_PAIRED, np.where(pn > 0, P_MERGED, P_MISSED))
    dst = np.where(dp >= 0, E_PAIRED, np.where(dn > 0, E_SPLIT, E_NONE))
    so = np.full(n, np.nan)
    eo = np.full(n, np.nan)
    ok = pp >= 0
    if ok.any():
        j = pp[ok]
        so[ok] = D[j, 0] - P[ok, 0]
        eo[ok] = D[j, 1] - P[ok, 1]
    return dict(status=pst, partner=pp, start_offset=so, stop_offset=eo, events_sharing_frames=pn), dict(status=dst, partner=dp, marked_reaches_sharing_frames=dn)


# ---------------------------------------------------------------------------------------------------------------------------- one video
def _code_identity():
    """which reach detection code this process imported"""
    import mousereach
    import mousereach.reach.v8 as v8
    model = Path(v8.DEFAULT_MODEL_PATH)
    return dict(package=str(Path(mousereach.__file__).parent), version=v8.VERSION, model_file=model.name, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())


def run_video(job):
    """detect on one pose file; returns (video, events [[first, last], ...], seconds, error text or '')"""
    video, pose_file, options = job
    t0 = time.time()
    try:
        from mousereach.reach.v8 import detect_reaches_v8
        from mousereach.reach.v8.features import load_dlc_h5
        spans = detect_reaches_v8(load_dlc_h5(Path(pose_file)), **options)
        return video, [[int(a), int(b)] for a, b in spans], time.time() - t0, ""
    except Exception:
        return video, [], time.time() - t0, traceback.format_exc()[-2000:]


# ---------------------------------------------------------------------------------------------------------------------------- tables
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _flag(value, default):
    s = str(value if value is not None else "").strip().lower()
    if s == "":
        return default
    return s in ("1", "true", "yes", "y")


def count_person(rows):
    """the counts of a list of person rows (dicts with status, start_offset, stop_offset)"""
    o = dict.fromkeys(COUNTS, 0)
    o["marked_reaches"] = len(rows)
    for r in rows:
        if r["status"] == P_MISSED:
            o["missed"] += 1
        elif r["status"] == P_MERGED:
            o["merged"] += 1
        else:
            o["paired"] += 1
            so, eo = r["start_offset"], r["stop_offset"]
            o["start_exact"] += so == 0
            o["stop_exact"] += eo == 0
            o["both_exact"] += so == 0 and eo == 0
            o["both_within_2"] += abs(so) <= 2 and abs(eo) <= 2
    return {k: int(v) for k, v in o.items()}


def count_events(rows):
    o = dict.fromkeys(EVENT_COUNTS, 0)
    o["events"] = len(rows)
    for r in rows:
        if r["status"] == E_PAIRED:
            o["events_paired"] += 1
        elif r["status"] == E_SPLIT:
            o["events_split_piece"] += 1
        else:
            o["events_no_marked_reach"] += 1
            o["events_no_marked_reach_exhaustive_videos"] += bool(r["exhaustive"])
    return o


def summarise(person, events):
    return dict(all=count_person(person), small=count_person([r for r in person if r["small"]]), events=count_events(events))


def _pct(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "     -"


def summary_lines(s, title):
    L = [title]
    a, sm, ev = s["all"], s["small"], s["events"]
    L.append("  %-44s %8s %8s   %8s %8s" % ("", "all", "", "small", ""))
    for k in COUNTS:
        L.append("  %-44s %8d %8s   %8d %8s" % (k.replace("_", " "), a[k], "" if k == "marked_reaches" else _pct(a[k], a["marked_reaches"]),
                                               sm[k], "" if k == "marked_reaches" else _pct(sm[k], sm["marked_reaches"])))
    L.append("  %-44s %8d" % ("detected events", ev["events"]))
    L.append("  %-44s %8d" % ("events with no marked reach (all videos)", ev["events_no_marked_reach"]))
    L.append("  %-44s %8d" % ("events with no marked reach (exhaustive)", ev["events_no_marked_reach_exhaustive_videos"]))
    L.append("  %-44s %8d" % ("events that are a split piece", ev["events_split_piece"]))
    return L


# ---------------------------------------------------------------------------------------------------------------------------- run
def parse_options(pairs):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit("--set takes NAME=VALUE, got %r" % p)
        k, v = p.split("=", 1)
        low = v.strip().lower()
        if low in ("true", "false", "none"):
            out[k.strip()] = {"true": True, "false": False, "none": None}[low]
            continue
        try:
            out[k.strip()] = ast.literal_eval(v)
        except Exception:
            out[k.strip()] = v
    return out


def run(a):
    videos = read_csv(a.videos)
    truth = read_csv(a.truth)
    if a.only:
        keep = set(a.only.split(","))
        videos = [v for v in videos if v["video"] in keep]
    ids = [v["video"] for v in videos]
    if len(set(ids)) != len(ids):
        raise SystemExit("VIDEOS.csv names a video twice")
    unknown = sorted({t["video"] for t in truth} - set(ids))
    if unknown and not a.only:
        raise SystemExit("TRUTH.csv has reaches of videos VIDEOS.csv does not name: %s" % ", ".join(unknown[:5]))
    missing = [v["video"] for v in videos if not Path(v["pose_file"]).is_file()]
    if missing:
        raise SystemExit("pose file not found for: %s" % ", ".join(missing[:5]))
    options = parse_options(a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    identity = _code_identity()
    try:
        import mousereach.reach.v8 as v8
        identity["version_stamped_with_these_options"] = v8.active_version(options.get("rescue_enabled")) if hasattr(v8, "active_version") else v8.VERSION
    except Exception:
        pass
    print("code: %s | version %s | model %s" % (identity["package"], identity["version"], identity["model_file"]), flush=True)
    print("options: %s" % (options or "none (as the pipeline calls it)"), flush=True)

    t0 = time.time()
    detected, failed, seconds = {}, {}, {}
    # a model_file column gives a video its own model file (models fitted without that video, for unseen scoring)
    own_model = sum(1 for v in videos if (v.get("model_file") or "").strip())
    if own_model:
        identity["videos_scored_with_their_own_model_file"] = own_model
        names = sorted({Path(v["model_file"].strip()).name for v in videos if (v.get("model_file") or "").strip()})
        identity["shipped_model_file"], identity["shipped_model_sha256"] = identity["model_file"], identity["model_sha256"]
        identity["model_file"] = "%d of %d videos with their own model file (%s)" % (own_model, len(videos), ", ".join(names))
        identity["model_sha256"] = "not one file"
        print("%d of %d videos are scored with the model file VIDEOS.csv names for them" % (own_model, len(videos)), flush=True)
    jobs = [(v["video"], v["pose_file"],
             dict(options, model_path=Path(v["model_file"].strip())) if (v.get("model_file") or "").strip() else options)
            for v in videos]
    workers = max(1, min(a.workers, len(jobs)))
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(run_video, j) for j in jobs]):
            video, spans, sec, err = f.result()
            seconds[video] = sec
            if err:
                failed[video] = err
                print("FAILED %s\n%s" % (video, err), flush=True)
            else:
                detected[video] = spans
    if failed:
        raise SystemExit("%d video(s) failed; nothing is scored" % len(failed))
    print("detection ran on %d videos in %.0f s with %d workers" % (len(jobs), time.time() - t0, workers), flush=True)

    by_video = {}
    for t in truth:
        by_video.setdefault(t["video"], []).append(t)
    person, events, per_video = [], [], []
    for v in videos:
        vid = v["video"]
        exhaustive = _flag(v.get("exhaustive"), True)
        T = sorted(by_video.get(vid, []), key=lambda t: (int(t["start_frame"]), int(t["end_frame"])))
        P = np.array([[int(t["start_frame"]), int(t["end_frame"])] for t in T], dtype=np.int64).reshape(-1, 2)
        D = np.array(sorted(detected[vid]), dtype=np.int64).reshape(-1, 2)
        per, ev = pair_one_video(P, D)
        prow, erow = [], []
        for i, t in enumerate(T):
            j = int(per["partner"][i])
            prow.append(dict(video=vid, start_frame=int(P[i, 0]), end_frame=int(P[i, 1]), small=int(_flag(t.get("small"), False)), status=str(per["status"][i]),
                             event_first_frame=int(D[j, 0]) if j >= 0 else "", event_last_frame=int(D[j, 1]) if j >= 0 else "",
                             start_offset=int(per["start_offset"][i]) if j >= 0 else "", stop_offset=int(per["stop_offset"][i]) if j >= 0 else "",
                             events_sharing_frames=int(per["events_sharing_frames"][i])))
        for j in range(len(D)):
            i = int(ev["partner"][j])
            erow.append(dict(video=vid, first_frame=int(D[j, 0]), last_frame=int(D[j, 1]), status=str(ev["status"][j]), exhaustive=int(exhaustive),
                             reach_start_frame=int(P[i, 0]) if i >= 0 else "", reach_end_frame=int(P[i, 1]) if i >= 0 else "",
                             marked_reaches_sharing_frames=int(ev["marked_reaches_sharing_frames"][j])))
        person += prow
        events += erow
        s = summarise(prow, erow)
        r = dict(video=vid, exhaustive=int(exhaustive), seconds=round(seconds[vid], 1))
        r.update({k: s["all"][k] for k in COUNTS})
        r.update({"small_" + k: s["small"][k] for k in COUNTS})
        r.update(s["events"])
        if a.by:
            r[a.by] = v.get(a.by, "")
        per_video.append(r)

    summary = dict(label=a.label, code=identity, options=options, videos=len(videos), exhaustive_videos=sum(_flag(v.get("exhaustive"), True) for v in videos))
    summary.update(summarise(person, events))
    lines = ["Reach detection scored against the marked reaches%s" % (" - " + a.label if a.label else ""),
             "code %s | version %s (stamped with these options: %s) | model %s sha256 %s" % (identity["package"], identity["version"],
                                                                                           identity.get("version_stamped_with_these_options", identity["version"]),
                                                                                           identity["model_file"], identity["model_sha256"][:16]),
             "options: %s" % (options or "none (as the pipeline calls it)"),
             "videos: %d (%d exhaustively marked)" % (summary["videos"], summary["exhaustive_videos"]), ""]
    lines += summary_lines(summary, "ALL VIDEOS")
    if a.by:
        level_of = {v["video"]: v.get(a.by, "") for v in videos}
        summary["by"] = {}
        for level in sorted(set(level_of.values())):
            s = summarise([r for r in person if level_of[r["video"]] == level], [r for r in events if level_of[r["video"]] == level])
            summary["by"][level] = s
            lines += [""] + summary_lines(s, "%s = %s (%d videos)" % (a.by, level, sum(1 for x in level_of.values() if x == level)))
    write_csv(out / "person.csv", person, ["video", "start_frame", "end_frame", "small", "status", "event_first_frame", "event_last_frame", "start_offset", "stop_offset",
                                           "events_sharing_frames"])
    write_csv(out / "events.csv", events, ["video", "first_frame", "last_frame", "status", "exhaustive", "reach_start_frame", "reach_end_frame",
                                           "marked_reaches_sharing_frames"])
    write_csv(out / "per_video.csv", per_video, list(per_video[0].keys()) if per_video else ["video"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    print("\n".join(lines), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------- compare
def compare(a):
    A, B = Path(a.compare[0]), Path(a.compare[1])
    sa, sb = json.loads((A / "summary.json").read_text(encoding="utf-8")), json.loads((B / "summary.json").read_text(encoding="utf-8"))
    na = sa.get("label") or A.name
    nb = sb.get("label") or B.name
    lines = ["Reach detection, side by side",
             "A = %s: version %s, options %s" % (na, sa["code"].get("version_stamped_with_these_options", sa["code"]["version"]), sa["options"] or "none"),
             "B = %s: version %s, options %s" % (nb, sb["code"].get("version_stamped_with_these_options", sb["code"]["version"]), sb["options"] or "none"),
             "videos: A %d, B %d" % (sa["videos"], sb["videos"]), ""]

    def block(title, xa, xb, keys, total):
        L = ["%-46s %9s %8s  %9s %8s  %7s" % (title, "A", "", "B", "", "B - A")]
        for k in keys:
            pa = "" if (total is None or k == total) else _pct(xa[k], xa[total])
            pb = "" if (total is None or k == total) else _pct(xb[k], xb[total])
            L.append("  %-44s %9d %8s  %9d %8s  %+7d" % (k.replace("_", " "), xa[k], pa, xb[k], pb, xb[k] - xa[k]))
        return L

    lines += block("ALL MARKED REACHES", sa["all"], sb["all"], COUNTS, "marked_reaches") + [""]
    lines += block("SMALL MARKED REACHES", sa["small"], sb["small"], COUNTS, "marked_reaches") + [""]
    lines += block("DETECTED EVENTS", sa["events"], sb["events"], EVENT_COUNTS, None) + [""]
    for level in sorted(set(sa.get("by", {})) & set(sb.get("by", {}))):
        lines += block("ALL MARKED REACHES, %s" % level, sa["by"][level]["all"], sb["by"][level]["all"], COUNTS, "marked_reaches")
        lines += block("DETECTED EVENTS, %s" % level, sa["by"][level]["events"], sb["by"][level]["events"], EVENT_COUNTS, None) + [""]

    key = lambda r: (r["video"], r["start_frame"], r["end_frame"])
    pa = {key(r): r for r in read_csv(A / "person.csv")}
    pb = {key(r): r for r in read_csv(B / "person.csv")}
    same_truth = set(pa) == set(pb)
    changed = []
    if same_truth:
        for k in sorted(pa, key=lambda k: (k[0], int(k[1]), int(k[2]))):
            ra, rb = pa[k], pb[k]
            if (ra["status"], ra["start_offset"], ra["stop_offset"]) != (rb["status"], rb["start_offset"], rb["stop_offset"]):
                changed.append(dict(video=k[0], start_frame=k[1], end_frame=k[2], small=ra["small"], A_status=ra["status"], A_start_offset=ra["start_offset"],
                                    A_stop_offset=ra["stop_offset"], B_status=rb["status"], B_start_offset=rb["start_offset"], B_stop_offset=rb["stop_offset"]))
        moves = {}
        for c in changed:
            def cls(st, so, eo):
                return st if st != P_PAIRED else ("paired, both exact" if (so, eo) == ("0", "0") else "paired, not exact")
            m = (cls(c["A_status"], c["A_start_offset"], c["A_stop_offset"]), cls(c["B_status"], c["B_start_offset"], c["B_stop_offset"]))
            moves[m] = moves.get(m, 0) + 1
        lines.append("MARKED REACHES WHOSE RESULT DIFFERS: %d" % len(changed))
        for (x, y), n in sorted(moves.items(), key=lambda kv: -kv[1]):
            lines.append("  %-22s -> %-22s %6d" % (x, y, n))
    else:
        lines.append("The two runs were scored on different marked reaches; the per-reach comparison is left out.")
    ea = {(r["video"], r["first_frame"], r["last_frame"]) for r in read_csv(A / "events.csv")}
    eb = {(r["video"], r["first_frame"], r["last_frame"]) for r in read_csv(B / "events.csv")}
    lines += ["", "DETECTED EVENTS: in both %d, only in A %d, only in B %d" % (len(ea & eb), len(ea - eb), len(eb - ea)),
              "The two event lists are %s." % ("IDENTICAL" if ea == eb else "different")]
    print("\n".join(lines), flush=True)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "side_by_side.txt").write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
        if same_truth:
            write_csv(out / "marked_reaches_that_differ.csv", changed, ["video", "start_frame", "end_frame", "small", "A_status", "A_start_offset", "A_stop_offset",
                                                                        "B_status", "B_start_offset", "B_stop_offset"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="See the top of this file for the tables it reads, the pairing rule and what is reported.")
    ap.add_argument("--videos", help="CSV: video, pose_file[, exhaustive][, any column for --by]")
    ap.add_argument("--truth", help="CSV: video, start_frame, end_frame[, small]")
    ap.add_argument("--out", help="folder the result tables are written to")
    ap.add_argument("--workers", type=int, default=32, help="videos run at once (default 32)")
    ap.add_argument("--set", action="append", metavar="NAME=VALUE", help="a keyword of detect_reaches_v8; may be given several times")
    ap.add_argument("--label", default="", help="a name for this run, written into the summary")
    ap.add_argument("--by", default="", help="a column of VIDEOS.csv to break the summary down by")
    ap.add_argument("--only", default="", help="comma-separated video ids: run only these")
    ap.add_argument("--compare", nargs=2, metavar=("OUT_DIR_A", "OUT_DIR_B"), help="lay two finished runs side by side; no detection is run")
    a = ap.parse_args(argv)
    if a.compare:
        return compare(a)
    if not (a.videos and a.truth and a.out):
        ap.error("--videos, --truth and --out are needed (or --compare A B)")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())

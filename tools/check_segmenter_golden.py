"""Golden check of the tray-chain segmenter (mousereach.segmentation.v3): run segment_video on a folder of videos and report, per video, whether its result is
identical to a stored reference result.

This is a check script, not a test: it needs videos, their pose files and reference results, none of which the repository holds.

    python tools/check_segmenter_golden.py --videos VIDEO_DIR --reference REFERENCE_DIR [--out OUT_DIR] [--work-root DIR]
                                           [--ids a,b,c | @file] [--shard I/N] [--manifest CSV] [--priority idle] [--redo] [--compare-only]

VIDEO_DIR       holds <id>.mp4 and, beside it, the pose file <id>DLC*.h5 of each video (the file stem is the video id). --manifest CSV (columns video,video_file,pose_file) names the
                two files of each video where they do not sit together.
REFERENCE_DIR   holds one <id>.json per video: {"boundaries": [[index, frame, pellet, decided, rule], ...], "closing": [index, frame] | null, "n_decided": n,
                "fewer_presentations": bool} and, to compare the proof route too, "pellets": [{"number", "decided", "start", "end", "proof", "step"}, ...]. A field a reference
                file lacks is not compared. The videos are the reference files' ids, or --ids.
OUT_DIR         the result of every video is written there in the same format (default: nothing is written, the verdicts are only printed). With --compare-only no video is run: the
                results already in OUT_DIR are compared with REFERENCE_DIR.
--shard I/N     only the videos whose position in the sorted id list is I modulo N (run N copies of the script for N lanes)
--work-root     where the segmenter keeps its scratch tables while it runs (default: the system temp folder); each video gets a fresh folder, removed after a successful run

Each video is reported as one of
    identical            every compared field is equal
    proof route only     every boundary frame, pellet number and decided / left-to-a-person status is equal; only how a pellet was proven (the proof route, the step) differs
    rule only            the same, and the rule (the check) that placed some cut differs as well
    different            a boundary frame, a pellet number, a decided status, a closing cut or the fewer-presentations flag differs (the differences are listed)
    failed               the segmenter raised an error
The exit status is 0 only when every video is identical.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path


def result_record(res, seconds):
    """a SegmentResult as the plain record written to the out folder and compared with the reference"""
    return dict(video=res.video_id, n_frames=res.n_frames, seconds=round(seconds, 1), n_boundaries=len(res.boundaries), n_decided=res.n_decided_pellets,
                fewer_presentations=res.fewer_presentations,
                closing=None if res.closing_boundary is None else [res.closing_boundary.index, res.closing_boundary.frame],
                boundaries=[[b.index, b.frame, b.pellet, b.decided, b.rule] for b in res.boundaries],
                pellets=[dict(number=p.number, decided=p.decided, start=p.start, end=p.end, proof=p.proof, step=p.step) for p in res.pellets])


def compare(rec, ref):
    """(category, differences): category is 'identical', 'proof route only', 'rule only' or 'different'. Only the fields the reference has are compared."""
    hard, soft, rules = [], [], []
    if "boundaries" in ref:
        mine = {(b[0], b[1]): b for b in rec["boundaries"]}
        theirs = {(b[0], b[1]): b for b in ref["boundaries"]}
        for k in sorted(set(theirs) - set(mine)):
            hard.append("boundary %d at frame %d is in the reference only" % k)
        for k in sorted(set(mine) - set(theirs)):
            hard.append("boundary %d at frame %d is in the result only" % k)
        for k in sorted(set(mine) & set(theirs)):
            a, b = mine[k], theirs[k]
            if a[2] != b[2]:
                hard.append("boundary %d at frame %d starts pellet %s, the reference says %s" % (k + (a[2], b[2])))
            if bool(a[3]) != bool(b[3]):
                hard.append("boundary %d at frame %d: decided %s, the reference says %s" % (k + (a[3], b[3])))
            if a[4] != b[4]:
                rules.append("boundary %d at frame %d: placed by %r, the reference says %r" % (k + (a[4], b[4])))
    for key in ("closing", "n_decided", "fewer_presentations"):
        if key in ref and rec.get(key) != ref[key]:
            hard.append("%s: %r, the reference says %r" % (key, rec.get(key), ref[key]))
    if "pellets" in ref:
        mine = {p["number"]: p for p in rec["pellets"] if p["decided"]}
        theirs = {p["number"]: p for p in ref["pellets"] if p.get("decided", True)}
        for n in sorted(set(theirs) - set(mine)):
            hard.append("pellet %d is decided in the reference only" % n)
        for n in sorted(set(mine) - set(theirs)):
            hard.append("pellet %d is decided in the result only" % n)
        for n in sorted(set(mine) & set(theirs)):
            a, b = mine[n], theirs[n]
            if (a["start"], a["end"]) != (b["start"], b["end"]):
                hard.append("pellet %d spans %s-%s, the reference says %s-%s" % (n, a["start"], a["end"], b["start"], b["end"]))
            for f in ("proof", "step"):
                if f in b and a[f] != b[f]:
                    soft.append("pellet %d: %s is %r, the reference says %r" % (n, f, a[f], b[f]))
    if hard:
        return "different", hard + rules + soft
    if rules:
        return "rule only", rules + soft
    if soft:
        return "proof route only", soft
    return "identical", []


def find_files(video_dir, manifest, vid):
    if vid in manifest:
        return manifest[vid]
    d = Path(video_dir)
    mp4 = d / (vid + ".mp4")
    poses = sorted(d.glob(vid + "DLC*.h5"))
    if not mp4.is_file() or len(poses) != 1:
        raise FileNotFoundError("need %s and exactly one %sDLC*.h5 in %s (found %d pose files)" % (mp4.name, vid, d, len(poses)))
    return str(mp4), str(poses[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--videos", help="folder with the videos and their pose files")
    ap.add_argument("--reference", required=True, help="folder with one <id>.json reference result per video")
    ap.add_argument("--out", default="", help="folder the results are written to")
    ap.add_argument("--work-root", default="", help="folder for the segmenter's scratch tables (default: system temp)")
    ap.add_argument("--ids", default="", help="comma-separated video ids, or @file with one id per line (default: every reference file)")
    ap.add_argument("--shard", default="", help="I/N: only every N-th video, starting at I")
    ap.add_argument("--manifest", default="", help="csv with columns video,video_file,pose_file")
    ap.add_argument("--priority", default="unchanged", choices=["unchanged", "idle"])
    ap.add_argument("--redo", action="store_true", help="run again videos whose result is already in --out")
    ap.add_argument("--compare-only", action="store_true", help="do not run anything: compare the results in --out with the reference")
    a = ap.parse_args(argv)
    ref_dir, out_dir = Path(a.reference), (Path(a.out) if a.out else None)
    if a.compare_only and out_dir is None:
        ap.error("--compare-only needs --out")
    if not a.compare_only and not a.videos:
        ap.error("--videos is required unless --compare-only")
    if a.ids.startswith("@"):
        ids = Path(a.ids[1:]).read_text(encoding="utf-8").split()
    elif a.ids:
        ids = a.ids.split(",")
    else:
        ids = sorted(p.stem for p in ref_dir.glob("*.json"))
    ids = sorted(ids)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        ids = [v for k, v in enumerate(ids) if k % n == i]
    manifest = {}
    if a.manifest:
        with open(a.manifest, encoding="utf-8") as fh:
            manifest = {r["video"]: (r["video_file"], r["pose_file"]) for r in csv.DictReader(fh)}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"identical": 0, "proof route only": 0, "rule only": 0, "different": 0, "failed": 0}
    seg = None
    for vid in ids:
        out_file = out_dir / (vid + ".json") if out_dir else None
        t0 = time.time()
        rec = None
        try:
            ref = json.loads((ref_dir / (vid + ".json")).read_text(encoding="utf-8"))
            if out_file is not None and out_file.exists() and (a.compare_only or not a.redo):
                rec = json.loads(out_file.read_text(encoding="utf-8"))
            elif a.compare_only:
                raise FileNotFoundError("no result for %s in %s" % (vid, out_dir))
            else:
                if seg is None:
                    from mousereach.segmentation import v3 as seg
                video, pose = find_files(a.videos, manifest, vid)
                import tempfile
                work = tempfile.mkdtemp(prefix="golden_", dir=a.work_root or None)
                res = seg.segment_video(video, pose, work_dir=work, config=seg.Config(priority=a.priority))
                rec = result_record(res, time.time() - t0)
                import shutil
                shutil.rmtree(work, ignore_errors=True)
                if out_file is not None:
                    out_file.write_text(json.dumps(rec), encoding="utf-8")
            cat, diffs = compare(rec, ref)
        except Exception:
            cat, diffs = "failed", [traceback.format_exc().strip().splitlines()[-1]]
        counts[cat] += 1
        print("%s %s %.0f s" % (vid, cat.upper(), (rec or {}).get("seconds", time.time() - t0)), flush=True)
        for d in diffs[:20]:
            print("    " + d, flush=True)
    print("videos %d: identical %d, proof route only %d, rule only %d, different %d, failed %d" % (
        len(ids), counts["identical"], counts["proof route only"], counts["rule only"], counts["different"], counts["failed"]), flush=True)
    return 0 if counts["identical"] == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())

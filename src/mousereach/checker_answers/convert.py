"""Turn checker answers written the OLD way into triage answers saved as "decided by the checkers".

THE OLD WAY put the answer into the video's outcomes file (a ``checkers`` block, stage ``checkers:...``) and its assignments file. THE FORM NOW is the
one a person's triage answer has: a record in the video's review (triage_answers.save_answers), under the name "decided by the checkers", with the
algorithm files holding the algorithms' own calls.

PER SEGMENT (convert_video)
    The answer is read from the block; the algorithm files' earlier state is rebuilt from what the block kept (``before``); the answer is saved by the
    triage window's save against that state; only when it is saved are the files put back (their replaced versions are kept first, in
    ``_archived/outcomes_before_checker_conversion_<time>``). So each segment ends as:
      * converted: saved as a triage answer, the files holding the algorithms' call again;
      * already: it stands as the checkers' triage answer and the files hold no old block;
      * set aside, with the reason (a person's word is on it, the cuts changed, the named reach is gone, it was opened again): nothing changed.
    A second run changes nothing.

FILED VIDEOS are converted where they are filed. Their results files still say "checkers" until the results step runs again: the server watcher's
version scan does that by itself (it finds the review changed); they are listed as needing it.

Videos are looked for in Processing, the triage and re-segmentation queues and the filed folders (added_steps/lot.py: _places).

ASCII-only text.
"""
from __future__ import annotations

import copy
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

from mousereach.review import triage_answers as ta

from . import BLOCK_KEY, FILE_KEY, STAGE_PREFIX
from .apply import DECIDED_BY, _KEPT_FIELDS, _KEPT_REACH_FIELDS

logger = logging.getLogger(__name__)

ARCHIVE_KIND = "outcomes_before_checker_conversion"
FILED = "filed"
WHY_REOPENED = "it was opened again since the checkers decided it"
WHY_NO_RECORD = "its block does not record what the files said before"


def old_form_segments(outcomes_doc) -> List[dict]:
    return [s for s in (outcomes_doc or {}).get("segments") or []
            if isinstance(s, dict) and isinstance(s.get(BLOCK_KEY), dict) and str(s.get("stage") or "").startswith(STAGE_PREFIX)]


def _restore_segment(out_doc: dict, asg_doc: dict, n: int) -> None:
    """Put segment ``n`` of the two documents back as the block's ``before`` says it was."""
    seg = next(s for s in out_doc["segments"] if s.get("segment_num") == n)
    before = seg[BLOCK_KEY]["before"]
    for k in _KEPT_FIELDS:
        seg.pop(k, None)
    seg.pop(BLOCK_KEY)
    seg.update({k: v for k, v in before.items() if k != "reaches"})
    old = {(r.get("start_frame"), r.get("end_frame")): r for r in before.get("reaches") or []}
    for r in asg_doc.get("reaches") or []:
        if r.get("segment_num") != n or r.get("before_first_cut"):
            continue
        was = old.get((r.get("start_frame"), r.get("end_frame")))
        if was is None:
            continue
        for k in _KEPT_REACH_FIELDS:
            r.pop(k, None)
        r.pop(BLOCK_KEY, None)
        r.update(was)


def _keep(files: List[Path], seg_path: Path) -> str:
    from mousereach.review.hand_cuts import archive_dir_for
    dest = archive_dir_for(seg_path, kind=ARCHIVE_KIND) / seg_path.name.replace("_segments.json", "")
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)
        if (dest / f.name).stat().st_size != f.stat().st_size:
            raise OSError("the copy of %s is not the same size" % f.name)
    return str(dest)


def _convert_folder(video_id: str, folder: Path, dry_run: bool, rec: dict) -> None:
    """One place the video's files are in; adds to ``rec``."""
    from mousereach.pipeline.fsutil import write_json_atomic
    algo = ta.load_algo_files(folder, video_id)
    blocks = old_form_segments(algo["outcomes"])
    if not blocks:
        return
    restored = copy.deepcopy(algo)
    answers, asked = [], {}
    for s in blocks:
        n = int(s["segment_num"])
        block = s[BLOCK_KEY]
        if s.get("flagged_for_review") or s.get("outcome") == "triaged":
            rec["set_aside"].append({"segment_num": n, "why": WHY_REOPENED, "reason": "it is flagged for a person now; the old block is left"})
            continue
        frames = block.get("segment_frames")
        if not isinstance(block.get("before"), dict) or not frames:
            rec["set_aside"].append({"segment_num": n, "why": WHY_NO_RECORD, "reason": WHY_NO_RECORD})
            continue
        _restore_segment(restored["outcomes"], restored["assignments"], n)
        reach = block.get("reach")
        asked[n] = True
        answers.append({"segment_num": n, "frames": (int(frames[0]), int(frames[1]) - 1), "outcome": s.get("outcome"),
                        "reach": tuple(reach) if reach else None})
    if not answers:
        return
    res = ta.save_answers(video_id, folder, answers, answerer=DECIDED_BY, dry_run=dry_run, algo=restored)
    if res["could_not_run"]:
        rec["could_not_run"] = res["could_not_run"]
        return
    rec["set_aside"] += [{"segment_num": x["segment_num"], "why": x["why"], "reason": x["reason"]} for x in res["set_aside"]]
    done = sorted(x["segment_num"] for x in res["saved"] + res["unchanged"])
    rec["converted"] += [n for n in done if n not in rec["converted"]]
    rec["problems"] += res["problems"] + (["the shared review index was not updated (%s)" % res["index_error"]] if res["index_error"] else [])
    if dry_run or not done:
        return
    seg_path = folder / ("%s_segments.json" % video_id)
    out_path = folder / ("%s_pellet_outcomes.json" % video_id)
    asg_path = folder / ("%s_reach_assignments.json" % video_id)
    out_doc, asg_doc = copy.deepcopy(algo["outcomes"]), copy.deepcopy(algo["assignments"])
    for n in done:
        _restore_segment(out_doc, asg_doc, n)
    if not old_form_segments(out_doc):
        out_doc.pop(FILE_KEY, None)
        asg_doc.pop(FILE_KEY, None)
    rec["kept_in"].append(_keep([out_path, asg_path], seg_path))
    write_json_atomic(out_path, out_doc, indent=2)
    write_json_atomic(asg_path, asg_doc, indent=2)


def convert_video(video_id: str, dry_run: bool = False, places=None) -> Dict:
    """``{"video", "converted": [segment numbers], "already": [...], "set_aside": [{segment_num, why, reason}], "could_not_run": cause or None,
    "needs_results_rerun": bool, "kept_in": [...], "problems": [...], "where": [...]}``. ``dry_run`` judges and writes nothing. ``places``:
    ``[(where, folder)]``, default every place the video can be. Never raises."""
    from mousereach.added_steps.lot import _places
    from .lot import saved_segments
    rec = {"video": video_id, "converted": [], "already": [], "set_aside": [], "could_not_run": None, "needs_results_rerun": False,
           "kept_in": [], "problems": [], "where": []}
    try:
        for where, folder in (places if places is not None else _places(video_id)):
            folder = Path(folder)
            if not (folder / ("%s_pellet_outcomes.json" % video_id)).is_file():
                continue
            rec["where"].append(where)
            before = len(rec["converted"])
            old = {int(s["segment_num"]) for s in old_form_segments(ta.load_algo_files(folder, video_id)["outcomes"])}
            rec["already"] += [x["segment_num"] for x in saved_segments(video_id, folder)
                               if x["segment_num"] not in old and x["segment_num"] not in rec["already"] + rec["converted"]]
            _convert_folder(video_id, folder, dry_run, rec)
            if where == FILED and len(rec["converted"]) > before:
                rec["needs_results_rerun"] = True
            if rec["could_not_run"]:
                break
    except Exception as e:
        logger.exception("%s: converting checker answers", video_id)
        rec["could_not_run"] = str(e)
    return rec


def find_videos() -> List[str]:
    """Every video with a file written the old way, wherever its files are."""
    from mousereach.config import Paths
    from mousereach.pipeline.analyzed_tree import iter_files
    pattern = "*_pellet_outcomes.json"
    roots = []
    if getattr(Paths, "PROCESSING", None):
        roots += sorted(Path(Paths.PROCESSING).glob(pattern))
    for q in (getattr(Paths, "TRIAGE_REVIEW", None), getattr(Paths, "DEEP_REVIEW", None)):
        if q and Path(q).is_dir():
            roots += sorted(Path(q).glob("*/" + pattern))
    filed = getattr(Paths, "ANALYZED_OUTPUT", None)
    if filed and Path(filed).is_dir():
        roots += sorted(iter_files(filed, pattern))
    found = set()
    for p in roots:
        try:
            text = p.read_text(encoding="utf-8-sig")
            if '"%s' % STAGE_PREFIX not in text:
                continue
            if old_form_segments(json.loads(text)):
                found.add(p.name[:-len("_pellet_outcomes.json")])
        except (OSError, ValueError) as e:
            logger.warning("%s could not be read (%s)", p, e)
    return sorted(found)


def convert(video_ids, dry_run: bool = False, progress: Optional[Callable[[str], None]] = None) -> Dict:
    """Convert the named videos. ``{"records", "lines"}``; ``lines`` is the report a person reads."""
    say = "would be converted" if dry_run else "converted"
    lines, records = [], []
    for v in video_ids:
        r = convert_video(v, dry_run=dry_run)
        records.append(r)
        if r["could_not_run"]:
            lines.append("%s: COULD NOT RUN: %s" % (v, r["could_not_run"]))
        elif not (r["converted"] or r["set_aside"] or r["already"]):
            lines.append("%s: nothing decided by the checkers found%s" % (v, "" if r["where"] else " (no files of it found)"))
        for n in r["converted"]:
            lines.append("%s segment %s: %s" % (v, n, say))
        for n in r["already"]:
            lines.append("%s segment %s: already in that form" % (v, n))
        for x in r["set_aside"]:
            lines.append("%s segment %s: SET ASIDE: %s" % (v, x["segment_num"], x["reason"]))
        lines += ["%s: [!] %s" % (v, p) for p in r["problems"]]
        if progress:
            progress("%s done" % v)
    rerun = [r["video"] for r in records if r["needs_results_rerun"]]
    lines.append("%s%d video(s): %d segment(s) %s, %d already, %d set aside, %d video(s) could not run"
                 % ("PREVIEW, nothing written. " if dry_run else "", len(records), sum(len(r["converted"]) for r in records), say,
                    sum(len(r["already"]) for r in records), sum(len(r["set_aside"]) for r in records),
                    sum(1 for r in records if r["could_not_run"])))
    if rerun:
        lines.append("filed video(s) whose results step %s run again (the server watcher's version scan does it by itself; until then their "
                     "results files still say \"checkers\"): %d" % ("would have to" if dry_run else "has to", len(rerun)))
        lines += ["    %s" % v for v in rerun]
    return {"records": records, "lines": lines}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="mousereach-convert-checker-answers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Turn checker answers written the OLD way (a 'checkers' block in a video's outcomes and assignments files) into triage\n"
            "answers saved exactly as a person's are, under the name \"decided by the checkers\".\n\n"
            "Changes, per segment converted: the video's review file, its lasting copy and the shared review index get the answer; the\n"
            "outcomes and assignments files get the algorithms' own earlier call back (the replaced files are kept in _archived).\n"
            "Leaves alone: segments a person answered or marked, segments that no longer fit (set aside, with the reason), videos\n"
            "with nothing written the old way. No video file is touched. Running it twice changes nothing the second time.\n\n"
            "FILED videos are converted where they are filed; their results files follow when the results step runs again, which\n"
            "the server watcher's version scan does by itself. They are listed at the end."),
        epilog=("examples:\n"
                "  mousereach-convert-checker-answers --list videos.txt --dry-run\n"
                "  mousereach-convert-checker-answers 20200101_ABC01_P1 20200101_ABC02_P1\n"
                "  mousereach-convert-checker-answers --all --dry-run"))
    ap.add_argument("videos", nargs="*", help="video names")
    ap.add_argument("--list", dest="list_file", help="a text file with one video name per line")
    ap.add_argument("--all", action="store_true",
                    help="every video with a file written the old way, in Processing, the review queues and the filed folders")
    ap.add_argument("--dry-run", action="store_true", help="only say what would happen; write nothing")
    args = ap.parse_args(argv)
    from mousereach.watcher.rerun_from_segmentation import read_list_file
    ids = list(args.videos)
    if args.list_file:
        ids += [i for i in read_list_file(args.list_file) if i not in ids]
    if args.all:
        ids += [i for i in find_videos() if i not in ids]
    if not ids:
        print("[NOT DONE] no video to convert: give video names, --list FILE or --all")
        return 1
    res = convert(ids, dry_run=args.dry_run)
    print("\n".join(res["lines"]).encode("ascii", "replace").decode("ascii"))
    return 1 if any(r["could_not_run"] for r in res["records"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())

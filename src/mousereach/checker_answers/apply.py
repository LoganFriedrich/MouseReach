"""Write the checkers' answers into a video's own outcome and reach-assignment files, as DECIDED BY CHECKERS -- and say why each other row is not.

WHAT IS WRITTEN, AND ONLY THIS (write_answers)
    For a segment with an answer (answers.row_refusal: a case of a passed batch on which the checkers of its stage agreed) that passes every rule below:
      * outcomes file, that segment: ``outcome`` = the answer ("displaced" is written as displaced_sa, as the added steps write it),
        ``flagged_for_review`` false, the flag reason removed, ``stage`` = ``checkers:<stage>``, and a ``checkers`` block: ``decided_by`` (the words "decided by the
        checkers"), ``stage`` ("three agreed" / "two stronger agreed"), ``batch`` and ``item``, ``answers_file`` and ``answers_sha256``, ``outcome_said``
        (the checkers' word), ``reach`` and its label, ``segment_frames`` (as the checkers saw them), ``before`` (the previous call: everything the
        segment and its reaches said before), ``written_at`` and ``writer_version``;
      * assignments file, that segment's reaches: the named reach ``causal_<outcome>`` / ``is_causal``, every other reach of the segment "miss", each
        marked ``checkers``; for untouched every reach of the segment is a miss.
    The interaction frame is kept only when it lies inside the named reach, else it is empty: the checkers name a reach, not a frame, and an invented
    frame would be read downstream as a fact (the added steps do the same).
    Both files carry ``checker_answers: true`` once a segment was written. The outcomes file carries ``checker_answers_run``: this writer's version,
    when it ran, the answers file(s) and their sha256, the segments written, and every row NOT WRITTEN with its reason.
    NO algorithm version is raised: these are not calls of the outcome detector or the assignment.

THE RULES (plan), each with its reason. A row is written only when all hold:
    1. the row is an answer at all (answers.row_refusal): never a control, a row of a batch that failed a test pellet, or a "cannot tell";
    2. the video was not cut again on the way (the take-back's from-segmentation entry): the answers were given on the earlier segments;
    3. its frames are EXACTLY a segment of the video's files: a cut at ``seg_start``, the next cut at ``seg_end``, and the reaches file's segment
       stored with the same two numbers (the file the checkers' batches were built from). WHY exactly: an answer is about the footage between two
       cuts; on other cuts it is an answer about another stretch;
    4. a touched outcome names EXACTLY ONE detected reach of that segment (same first and last frame, in the reaches file and in the assignments
       file); untouched names none. WHY: the batches also show reaches that start just before the segment, which belong to the pellet before;
    5. the segment is still open by the tool's own rule (review/triage_status.triage_status: the one definition the gate, the return scan and the
       triage windows share). A segment a person answered since, or the pipeline decided since, is not open and is never written;
    6. no person's word is on it: no mark saved in the files (human_verified / human_corrected / triage_cleared), no open "are you sure?", and no
       answer, recheck or note of a person in any copy of the video's review on any of its frames (also one a re-cut could not place);
    7. the segment is not too short to be a presentation, and the video's cuts are not in doubt (a question about the cuts).

    A BENCH / HAND-SCORE QUESTION IS WRITTEN LIKE ANY OTHER (a segment open because the hand-scored sheet disagrees with the algorithm). The lab's rule:
    the checkers looked at the footage, the sheet is a look at the tray after the run, so the checkers' agreed answer settles the question and the
    pellet leaves the person's queue. The sheet is not changed and neither is the score kept with the video (``hand_scores``); the question that was
    open is kept under ``before`` (its flag reason), and the block says ``hand_score_question``: true. The hand-score check then leaves a segment the
    checkers decided alone, as it leaves a person's answer (watcher/hand_scores.check): otherwise it would ask the same question again.

    AN ANSWER THAT NO LONGER FITS IS SET ASIDE BY ITSELF (misfits: MISFIT_WHYS): no segment has exactly its frames (a boundary was added or moved
    since the checkers looked), its reach is not exactly one detected reach of the segment, or the table holds two different answers for those
    frames. It is recorded as NOT WRITTEN with the reason, that segment stays open for a person, and the video's other answers are written. WHY: an
    answer whose two cuts and reach are still in the files is about the same footage, whatever happened to another segment. Rules 5 to 7 likewise
    hold back their own segment only: a person answering one pellet says nothing about the others.

    NOTHING IS WRITTEN FOR THE WHOLE VIDEO when what is wrong is the video's: it was cut again on the way (rule 2), its cuts are in doubt (rule 7),
    or its own files disagree with each other -- the reaches file stores a segment as other frames than the cuts give it, or the outcomes file has no
    record of it. Then segment numbers cannot be trusted to mean the same footage from one file to the next. A table whose answers are for other
    cuts altogether (or another video) has no answer that fits, so none is written.

    A video open in a review window (a claim), a copy of its review that cannot be read, or a file that cannot be read is COULD NOT RUN: nothing is
    judged, nothing written, the cause recorded (``checker_answers_could_not_run``), and the lot report asks for it to be sent again.

THE FILES REPLACED ARE KEPT FIRST (review/hand_cuts.archive_dir_for, ``outcomes_before_checker_answers_<time>``, the folder the added steps and the
segmentation fixer use); when the copy cannot be kept nothing is written.

ASCII-only text.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import (BLOCK_KEY, COULD_NOT_RUN_KEY, FILE_KEY, RUN_KEY, STAGE_PREFIX, STARTS_AT_SEGMENTATION, STARTS_AT_STEPS, WRITER_VERSION)
from . import answers as A

logger = logging.getLogger(__name__)

ARCHIVE_KIND = "outcomes_before_checker_answers"
DECIDED_BY = "decided by the checkers"
_KEPT_FIELDS = ("outcome", "stage", "flagged_for_review", "flag_reason", "interaction_frame", "outcome_known_frame", "added_steps")
_KEPT_REACH_FIELDS = ("reach_id", "start_frame", "end_frame", "label", "is_causal", "segment_outcome", "segment_ifr", "triage_reason", "added_steps")
_PERSON_FLAGS = ("human_verified", "human_corrected", "triage_cleared")

# Why a segment is NOT WRITTEN (short fixed words the lot report counts by; the rules above say why each exists).
WHY_RECUT = "the video was cut again, the answers were given on the earlier segments"
WHY_FRAMES = "its frames are not exactly a segment of the video's files"
WHY_REACH = "the named reach is not exactly one detected reach of the segment"
WHY_TWO_ANSWERS = "the answers file holds two different answers for it"
WHY_FILES = "the video's own files disagree about its segments"
# The reasons that say ONE answer no longer fits its segment: it is set aside and the segment stays open for a person.
MISFIT_WHYS = (WHY_FRAMES, WHY_REACH, WHY_TWO_ANSWERS)
WHY_NOT_OPEN = "the segment is no longer open"
WHY_PERSON = "a person answered or marked it"
WHY_RECHECK = "a person's \"are you sure?\" on it is still open"
WHY_SHORT = "the segment is too short to be a presentation"
WHY_CUTS = "the video's cuts are in doubt"


class CouldNotRun(Exception):
    """Nothing could be judged for the video (a file or review copy that cannot be read, a review window at work on it)."""


def _read(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise CouldNotRun("%s cannot be read (%s)" % (Path(path).name, e))
    if not isinstance(doc, dict):
        raise CouldNotRun("%s is not a record" % Path(path).name)
    return doc


def _paths(folder: Path, video_id: str) -> Tuple[Path, Path, Path, Path]:
    return (folder / ("%s_segments.json" % video_id), folder / ("%s_pellet_outcomes.json" % video_id),
            folder / ("%s_reach_assignments.json" % video_id), folder / ("%s_reaches.json" % video_id))


def _bounds(seg_doc: dict) -> List[int]:
    return [int(b) if not isinstance(b, dict) else int(b.get("frame", 0)) for b in (seg_doc.get("boundaries") or [])]


def _claim_holder(folder: Path, video_id: str) -> Optional[str]:
    """Who has the video open in a review window, None when nobody: the claim of its queue bundle (review/review_claims; the claim is named by the
    video, so it is found from the queue folders as well as from the bundle itself)."""
    from mousereach.review import review_claims
    places = [folder] if folder.name == video_id else []
    try:
        from mousereach.config import Paths
        for q in (getattr(Paths, "TRIAGE_REVIEW", None), getattr(Paths, "DEEP_REVIEW", None)):
            if q and (Path(q) / video_id) not in places:
                places.append(Path(q) / video_id)
    except Exception:
        pass
    for bundle in places:
        try:
            held = review_claims.holder(bundle)
        except Exception as e:
            raise CouldNotRun("whether a review window has it open cannot be told (%s)" % e)
        if held:
            return held
    return None


def _persons_words(folder: Path, video_id: str, bounds: List[int]) -> Tuple[Dict[int, str], set]:
    """({segment number: what a person left on its frames}, {segment numbers with an open "are you sure?"}) from EVERY copy of the video's review
    (the folder's, the queue bundles', the filed folder's, the durable one). A record counts for each segment its frames touch; one without frames
    counts for the segment it numbers. Boundary records are about the cuts and are not counted. Raises CouldNotRun when a copy cannot be read: what
    a person said in it cannot be told, so nothing may be written over it."""
    from mousereach.review.causal_review_io import (review_copies, review_dirs, is_answered, open_recheck, note_only, _span_of)
    try:
        copies = review_copies(video_id, review_dirs(video_id, folder), strict=True)
    except Exception as e:
        raise CouldNotRun("a copy of its review cannot be read (%s)" % e)
    n_seg = max(0, len(bounds) - 1)
    said: Dict[int, str] = {}
    asked = set()
    for doc in copies:
        if not isinstance(doc, dict):
            continue
        for rec in list(doc.get("segments") or []) + list(doc.get("unmatched_answers") or []):
            if not isinstance(rec, dict) or (rec.get("answers") or {}).get("is_boundary"):
                continue
            recheck = open_recheck(rec)
            if recheck:
                what = "an open \"are you sure?\""
            elif note_only(rec):
                what = "a person's note"
            elif is_answered(rec) and isinstance(rec.get("human"), dict):
                what = "a person's answer"
            else:
                continue
            span = _span_of(rec)
            if span is None:
                hit = {int(rec["segment_num"])} if isinstance(rec.get("segment_num"), int) else set()
            else:
                hit = {n for n in range(1, n_seg + 1) if bounds[n - 1] <= span[1] and span[0] <= bounds[n] - 1}
            for n in hit:
                if recheck:
                    asked.add(n)
                said.setdefault(n, "%s on frames %s" % (what, ("%d-%d" % span) if span else "of pellet %s" % rec.get("segment_num")))
    return said, asked


def _segment_reaches(asg_doc: dict, n: int) -> List[dict]:
    return [r for r in (asg_doc.get("reaches") or []) if isinstance(r, dict) and r.get("segment_num") == n and not r.get("before_first_cut")]


def _choose(rows: List[dict]):
    """One segment's rows of the table -> (the answer row or None, [(row, why, sentence)] for the rows that are no answer, a misfit sentence or None
    when two answers differ)."""
    good, bad = [], []
    for r in rows:
        no = A.row_refusal(r)
        if no is None:
            good.append(r)
        else:
            bad.append((r, no[0], no[1]))
    if not good:
        return None, bad, None
    calls = {(r["outcome"], r.get("reach_start"), r.get("reach_end")) for r in good}
    if len(calls) > 1:
        return None, bad, ("batches %s give different answers for it (%s)"
                           % (", ".join(sorted({r.get("batch") or "?" for r in good})),
                              "; ".join("%s%s" % (o, (" reach %s-%s" % (a, b)) if a is not None else "") for o, a, b in sorted(calls, key=str))))
    return good[0], bad, None


def _entry(row: dict, why: str, reason: str, segment_num=None) -> dict:
    return {"segment_num": segment_num, "seg_start": row.get("seg_start"), "seg_end": row.get("seg_end"), "batch": row.get("batch"),
            "item": row.get("item"), "why": why, "reason": reason}


def plan(folder, video_id: str, rows: List[dict], starts_at: str = STARTS_AT_STEPS) -> dict:
    """What write_answers would do with ``rows`` (this video's rows of the answers table) on the files in ``folder``, without writing anything:
    ``{"n_rows", "could_not_run": cause or None, "write": [{"segment_num", "outcome", "reach", "row"}], "not_written": [{"segment_num", "seg_start",
    "seg_end", "batch", "item", "why", "reason"}]}``. The module text lists the rules. Used by the writer, by the take-back's preview and by the lot
    report, so all three say the same."""
    folder = Path(folder)
    out = {"n_rows": len(rows), "could_not_run": None, "write": [], "not_written": []}
    by_seg: Dict[tuple, List[dict]] = {}
    for r in rows:
        if r.get("video") not in (None, "", video_id):
            continue
        by_seg.setdefault((r.get("seg_start"), r.get("seg_end")), []).append(r)
    chosen: List[dict] = []
    for key in sorted(by_seg, key=lambda k: (k[0] is None, k[0] or 0, k[1] or 0)):
        row, bad, differ = _choose(by_seg[key])
        if differ:
            out["not_written"].append(_entry(by_seg[key][0], WHY_TWO_ANSWERS, differ))
        elif row is None:
            r, why, sentence = bad[-1]              # the latest row of the table for it (a second try comes after the first)
            out["not_written"].append(_entry(r, why, sentence))
        else:
            chosen.append(row)
    if not chosen:
        return out
    if starts_at == STARTS_AT_SEGMENTATION:
        out["not_written"] += [_entry(r, WHY_RECUT, "the video was cut again before this step, and the answer was given on the segment as it was cut "
                                                    "before (frames %s-%s)" % (r.get("seg_start"), r.get("seg_end"))) for r in chosen]
        return out
    try:
        seg_path, out_path, asg_path, reach_path = _paths(folder, video_id)
        seg_doc, out_doc, asg_doc, reach_doc = _read(seg_path), _read(out_path), _read(asg_path), _read(reach_path)
        held = _claim_holder(folder, video_id)
        if held:
            raise CouldNotRun("it is open in a review window (%s)" % held)
        from mousereach.review.triage_status import triage_status, held_for_segmentation
        problems: list = []
        st = triage_status(folder, video_id, problems=problems)
        if problems:
            raise CouldNotRun("an input of its triage status could not be read (%s)" % "; ".join(str(p) for p in problems))
        bounds = _bounds(seg_doc)
        said, asked = _persons_words(folder, video_id, bounds)
        cuts_in_doubt = None
        if held_for_segmentation(folder, video_id, st):
            cuts_in_doubt = "its segmentation failed and waits for a person"
        elif getattr(st, "seg_pending_reseg", False):
            cuts_in_doubt = "a person said a segment is another pellet, so it waits for re-segmentation"
        elif getattr(st, "reach_outside", None):
            cuts_in_doubt = "a person's answer names a reach outside its pellet on these cuts"
    except CouldNotRun as e:
        out["could_not_run"] = str(e)
        return out
    out_segs = {int(s["segment_num"]): s for s in (out_doc.get("segments") or []) if isinstance(s, dict) and s.get("segment_num") is not None}
    reach_segs = {int(s["segment_num"]): s for s in (reach_doc.get("segments") or []) if isinstance(s, dict) and s.get("segment_num") is not None}
    fits: List[tuple] = []
    broken: List[dict] = []          # the video's own files disagree: nothing is written for it
    for r in chosen:
        sf, ef = r["seg_start"], r["seg_end"]
        hits = [i + 1 for i, b in enumerate(bounds[:-1]) if b == sf]
        if len(hits) != 1:
            out["not_written"].append(_entry(r, WHY_FRAMES, "no segment of the video's files starts at frame %s (its cuts are not the ones the checkers saw)" % sf))
            continue
        n = hits[0]
        if bounds[n] != ef:
            out["not_written"].append(_entry(r, WHY_FRAMES, "the segment starting at frame %s ends at the cut %s in the video's files, the answer was given on "
                                                 "%s-%s" % (sf, bounds[n], sf, ef), n))
            continue
        rs = reach_segs.get(n)
        if rs is None or (rs.get("start_frame"), rs.get("end_frame")) != (sf, ef):
            broken.append(_entry(r, WHY_FRAMES, "the reaches file stores segment %d as %s-%s, the answer was given on %s-%s"
                                 % (n, (rs or {}).get("start_frame"), (rs or {}).get("end_frame"), sf, ef), n))
            continue
        if n not in out_segs:
            broken.append(_entry(r, WHY_FRAMES, "the outcomes file has no record of segment %d" % n, n))
            continue
        reach = None
        if r["outcome"] != "untouched":
            want = (r["reach_start"], r["reach_end"])
            in_file = [x for x in (rs.get("reaches") or []) if isinstance(x, dict) and (x.get("start_frame"), x.get("end_frame")) == want]
            in_asg = [x for x in _segment_reaches(asg_doc, n) if (x.get("start_frame"), x.get("end_frame")) == want]
            if len(in_file) != 1 or len(in_asg) != 1:
                out["not_written"].append(_entry(r, WHY_REACH, "the reach the checkers named (%s, frames %d-%d) is not exactly one detected reach of segment %d "
                                                    "(found %d in the reaches file, %d in the assignments file)"
                                      % (r.get("reach") or "?", want[0], want[1], n, len(in_file), len(in_asg)), n))
                continue
            reach = [int(want[0]), int(want[1])]
        fits.append((n, r, reach))
    if broken:
        first = broken[0]
        out["not_written"] += broken
        out["not_written"] += [_entry(r, WHY_FILES, "nothing is written for a video whose own files disagree about its segments (the answer on "
                                                    "frames %s-%s: %s)" % (first["seg_start"], first["seg_end"], first["reason"]), n)
                               for n, r, _reach in fits]
        return out
    from mousereach.review.triage_answers import is_bench_mismatch
    open_now = {int(n) for n in st.unresolved}
    for n, r, reach in fits:
        seg = out_segs[n]
        marked = [k for k in _PERSON_FLAGS if seg.get(k)] + sorted({k for x in _segment_reaches(asg_doc, n) for k in _PERSON_FLAGS if x.get(k)})
        if cuts_in_doubt:
            out["not_written"].append(_entry(r, WHY_CUTS, cuts_in_doubt, n))
        elif n in asked:
            out["not_written"].append(_entry(r, WHY_RECHECK, "a person asked \"are you sure?\" about it and nobody has answered that yet", n))
        elif marked:
            out["not_written"].append(_entry(r, WHY_PERSON, "a person's check is saved on it in the files (%s)" % ", ".join(sorted(set(marked))), n))
        elif n in said:
            out["not_written"].append(_entry(r, WHY_PERSON, "the video's review holds %s" % said[n], n))
        elif n in (getattr(st, "too_short", None) or {}):
            out["not_written"].append(_entry(r, WHY_SHORT, "segment %d is too short to be a pellet presentation (a question about the cuts)" % n, n))
        elif n not in open_now:
            out["not_written"].append(_entry(r, WHY_NOT_OPEN, "segment %d is no longer open by the tool's rule (a person or ground truth answered it, "
                                                              "or the pipeline decided it since)" % n, n))
        else:
            out["write"].append({"segment_num": n, "outcome": A.OUTCOME_WRITTEN[r["outcome"]], "reach": reach, "row": r,
                                 "hand_score_question": bool(is_bench_mismatch(seg.get("flag_reason")) or r.get("bench_held"))})
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the record of a run
def marker_taken(folder, video_id: str, marker: dict) -> bool:
    """True when this outcomes file already took this marker (its ``checker_answers_run`` names the marker's request time). A new outcomes file (the
    outcome step ran again) has no such record, so the marker is taken again -- and the frames rule decides."""
    try:
        doc = json.loads((Path(folder) / ("%s_pellet_outcomes.json" % video_id)).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    run = doc.get(RUN_KEY) if isinstance(doc, dict) else None
    stamp = (marker or {}).get("requested_at")
    return isinstance(run, dict) and bool(stamp) and run.get("marker_requested_at") == stamp


def _write_keeping_time(path: Path, doc: dict) -> None:
    """Replace ``path`` and give it back its modified time: a note about a run is not a change of the algorithms' output, and a later step must still
    be able to tell that the output is the one a stored run read (added_steps/precomputed.lookup)."""
    from mousereach.pipeline.fsutil import write_json_atomic
    st = path.stat()
    write_json_atomic(path, doc, indent=2)
    os.utime(path, (st.st_atime, st.st_mtime))


def note_could_not_run(folder, video_id: str, cause: str) -> None:
    """Record in the outcomes file that the checker answers COULD NOT be written for this video, and why. Nothing else changes. Never raises."""
    try:
        out_path = _paths(Path(folder), video_id)[1]
        doc = json.loads(out_path.read_text(encoding="utf-8-sig"))
        if not isinstance(doc, dict):
            return
        doc[COULD_NOT_RUN_KEY] = {"at": datetime.now().isoformat(timespec="seconds"), "writer_version": WRITER_VERSION, "cause": cause}
        _write_keeping_time(out_path, doc)
    except Exception as e:
        logger.warning("%s: could not record in the outcomes file that the checker answers could not be written (%s)", video_id, e)


def write_answers(folder, video_id: str, marker: dict, archive_dir=None) -> dict:
    """Write the answers the take-back's ``marker`` carries (its ``answers``: this video's rows of the table) into the video's files in ``folder``,
    by the rules of plan. Returns ``{"n_rows", "could_not_run", "written": [{"segment_num", "outcome", "reach", "batch", "stage"}], "not_written":
    [...], "kept_in"}``. Raises when a file cannot be kept or written (the caller records it as could not run); the outcomes file is the record:
    reapply_reaches finishes an interrupted write of the assignments file."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.added_steps.apply import _keep_copies
    folder = Path(folder)
    rows = [r for r in (marker.get("answers") or []) if isinstance(r, dict)]
    p = plan(folder, video_id, rows, starts_at=marker.get("starts_at") or STARTS_AT_STEPS)
    summary = {"n_rows": p["n_rows"], "could_not_run": p["could_not_run"], "written": [], "not_written": p["not_written"], "kept_in": None}
    if p["could_not_run"]:
        note_could_not_run(folder, video_id, p["could_not_run"])
        return summary
    seg_path, out_path, asg_path, _reach_path = _paths(folder, video_id)
    out_doc, asg_doc = _read(out_path), _read(asg_path)
    now = datetime.now().isoformat(timespec="seconds")
    if p["write"]:
        if archive_dir is None:
            from mousereach.review.hand_cuts import archive_dir_for
            archive_dir = archive_dir_for(seg_path, kind=ARCHIVE_KIND)
        summary["kept_in"] = str(_keep_copies([out_path, asg_path], seg_path, archive_dir))
    segs = {int(s["segment_num"]): s for s in (out_doc.get("segments") or []) if isinstance(s, dict) and s.get("segment_num") is not None}
    for w in p["write"]:
        n, row, reach = w["segment_num"], w["row"], w["reach"]
        seg = segs[n]
        before = {k: seg.get(k) for k in _KEPT_FIELDS if k in seg}
        before["reaches"] = [{k: x.get(k) for k in _KEPT_REACH_FIELDS if k in x} for x in _segment_reaches(asg_doc, n)]
        seg["outcome"] = w["outcome"]
        seg["flagged_for_review"] = False
        seg.pop("flag_reason", None)
        seg.pop("added_steps", None)                # kept under ``before``: the segment has one decider
        seg["stage"] = STAGE_PREFIX + str(row["stage"]).replace(" ", "_")
        ifr = seg.get("interaction_frame")
        if reach is None or ifr is None or not (reach[0] <= int(ifr) <= reach[1]):
            seg["interaction_frame"] = None
        seg[BLOCK_KEY] = {"decided_by": DECIDED_BY, "stage": row["stage"], "batch": row.get("batch"), "item": row.get("item"),
                          "answers_file": row.get("file"), "answers_sha256": row.get("sha256"), "outcome_said": row["outcome"],
                          "reach": reach, "reach_label": (row.get("reach") or None) if reach else None,
                          "segment_frames": [row["seg_start"], row["seg_end"]], "before": before, "written_at": now,
                          "writer_version": WRITER_VERSION}
        if w.get("hand_score_question"):
            seg[BLOCK_KEY]["hand_score_question"] = True    # it was open because the hand-scored sheet disagrees; the sheet is not changed
        summary["written"].append({"segment_num": n, "outcome": w["outcome"], "reach": reach, "batch": row.get("batch"), "stage": row["stage"]})
    files = marker.get("answers_files")
    if not files:
        files = sorted({(r.get("file"), r.get("sha256")) for r in rows if r.get("file")}, key=str)
        files = [{"path": f, "sha256": s} for f, s in files]
    out_doc[RUN_KEY] = {"writer": "mousereach.checker_answers", "writer_version": WRITER_VERSION, "ran_at": now,
                        "marker_requested_at": marker.get("requested_at"),
                        "starts_at": marker.get("starts_at") or STARTS_AT_STEPS, "answers_files": files, "rows": p["n_rows"],
                        "written": len(summary["written"]), "segments_written": [x["segment_num"] for x in summary["written"]],
                        "not_written": p["not_written"], "kept_in": summary["kept_in"]}
    out_doc.pop(COULD_NOT_RUN_KEY, None)
    if summary["written"]:
        out_doc[FILE_KEY] = True
        write_json_atomic(out_path, out_doc, indent=2)
        reapply_reaches(folder, video_id)
    else:
        _write_keeping_time(out_path, out_doc)      # nothing decided: the algorithms' output is what it was
    return summary


def reapply_reaches(folder, video_id: str) -> int:
    """Put the checkers' reach decisions, as the outcomes file records them, on the assignments file. Returns the number of segments set (0 and no
    write when the outcomes file carries no such decision or the assignments file already agrees). Called after every pass of the assignment step (which
    writes the file anew from the outcomes file and would otherwise name its own reach, or none, for a pellet the checkers decided)."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.added_steps.apply import _set_reaches, STEPS_KEY
    folder = Path(folder)
    _seg_path, out_path, asg_path, _reach_path = _paths(folder, video_id)
    if not out_path.is_file() or not asg_path.is_file():
        return 0
    try:
        out_doc = _read(out_path)
    except CouldNotRun:
        return 0
    decided = [s for s in (out_doc.get("segments") or [])
               if isinstance(s, dict) and isinstance(s.get(BLOCK_KEY), dict) and str(s.get("stage") or "").startswith(STAGE_PREFIX)]
    if not decided:
        return 0
    asg_doc = _read(asg_path)
    before = json.dumps(asg_doc, sort_keys=True)
    n = 0
    for seg in decided:
        if _set_reaches(asg_doc, int(seg["segment_num"]), seg.get("outcome"), seg[BLOCK_KEY].get("reach"), key=BLOCK_KEY, drop=(STEPS_KEY,)):
            n += 1
        else:
            logger.warning("%s: segment %s: the reach %s the checkers named is no longer one of its reaches; the assignment step's own call stands",
                           video_id, seg.get("segment_num"), seg[BLOCK_KEY].get("reach"))
    if n:
        asg_doc[FILE_KEY] = True
    if json.dumps(asg_doc, sort_keys=True) == before:
        return 0                                    # the assignments file already agrees: nothing to put back
    write_json_atomic(asg_path, asg_doc, indent=2)
    return n

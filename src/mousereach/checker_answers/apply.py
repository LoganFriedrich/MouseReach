"""The checkers' answers for one video, saved as triage answers under the name "decided by the checkers".

HOW (save_rows)
    The rows of the answers table that are answers (answers.row_refusal: a case of a passed batch on which the checkers of its stage agreed) are
    handed to review.triage_answers.save_answers, the triage window's own save: the video's review file, its lasting copy, the corpus index and the
    call on every reach of each segment are written exactly as for a person's answer, so the answer counts downstream as one and survives re-runs.
    Only the name differs (triage_answers.CHECKER_LABEL), shown in ``reviewed_by``. No algorithm file is changed.

    Each segment is saved or NOT WRITTEN by itself (save_answers says the reasons): its frames or reach do not fit the files, a person's word is on
    it, the video's cuts are in doubt, it is not open. An earlier answer of the checkers is replaced; a person's never.

    AN ANSWER THAT NO LONGER FITS IS SET ASIDE BY ITSELF (MISFIT_WHYS): that segment stays open for a person, the video's other answers are saved.
    NOTHING IS SAVED FOR THE WHOLE VIDEO when its own files disagree with each other (the reaches file stores a segment as other frames than the
    cuts give it, or the outcomes file has no record of it): a segment number cannot then be trusted to mean the same footage from file to file.

FILES WRITTEN THE OLD WAY carry the answer in their outcomes and assignments files (a ``checkers`` block, outcome_source "checkers"); every reader
still understands them, reapply_reaches keeps their reaches through a later assignment pass, and convert.py turns them into the form above.

ASCII-only text.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from mousereach.review import triage_answers as ta

from . import BLOCK_KEY, FILE_KEY, STAGE_PREFIX
from . import answers as A

logger = logging.getLogger(__name__)

DECIDED_BY = ta.CHECKER_LABEL
_KEPT_FIELDS = ("outcome", "stage", "flagged_for_review", "flag_reason", "interaction_frame", "outcome_known_frame", "added_steps")
_KEPT_REACH_FIELDS = ("reach_id", "start_frame", "end_frame", "label", "is_causal", "segment_outcome", "segment_ifr", "triage_reason", "added_steps")

# Why a segment is NOT WRITTEN (short fixed words the lot report counts by).
WHY_FRAMES, WHY_REACH, WHY_TWO_ANSWERS = ta.WHY_FRAMES, ta.WHY_REACH, ta.WHY_TWO_ANSWERS
WHY_PERSON, WHY_RECHECK, WHY_SHORT = ta.WHY_PERSON, ta.WHY_RECHECK, ta.WHY_SHORT
WHY_CUTS, WHY_NOT_OPEN, WHY_ANSWER = ta.WHY_CUTS, ta.WHY_NOT_OPEN, ta.WHY_ANSWER
WHY_FILES = "the video's own files disagree about its segments"
# The reasons that say ONE answer no longer fits its segment: it is set aside and the segment stays open for a person.
MISFIT_WHYS = (WHY_FRAMES, WHY_REACH, WHY_TWO_ANSWERS)


class CouldNotRun(Exception):
    """A file that cannot be read."""


def _read(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise CouldNotRun("%s cannot be read (%s)" % (Path(path).name, e))
    if not isinstance(doc, dict):
        raise CouldNotRun("%s is not a record" % Path(path).name)
    return doc


def _paths(folder: Path, video_id: str):
    return (folder / ("%s_segments.json" % video_id), folder / ("%s_pellet_outcomes.json" % video_id),
            folder / ("%s_reach_assignments.json" % video_id), folder / ("%s_reaches.json" % video_id))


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


def _files_disagree(folder: Path, video_id: str, chosen: Dict[tuple, dict]) -> List[dict]:
    """The NOT WRITTEN entries for every answer of a video whose own files disagree about an answered segment; empty when they agree (or a file
    cannot be read, which save_answers reports)."""
    try:
        seg_path, out_path, _asg_path, reach_path = _paths(folder, video_id)
        bounds = [int(b) for b in _read(seg_path).get("boundaries") or []]
        outs = {int(s["segment_num"]) for s in _read(out_path).get("segments") or [] if s.get("segment_num") is not None}
        reaches = {int(s["segment_num"]): s for s in _read(reach_path).get("segments") or [] if s.get("segment_num") is not None}
    except (CouldNotRun, TypeError, ValueError, AttributeError):
        return []
    broken, fits = [], []
    for (sf, last), row in chosen.items():
        ef = last + 1
        n = next((i + 1 for i in range(len(bounds) - 1) if (bounds[i], bounds[i + 1]) == (sf, ef)), None)
        if n is None:
            continue
        rs = reaches.get(n)
        if rs is None or (rs.get("start_frame"), rs.get("end_frame")) != (sf, ef):
            broken.append(_entry(row, WHY_FRAMES, "the reaches file stores segment %d as %s-%s, the answer was given on %s-%s"
                                 % (n, (rs or {}).get("start_frame"), (rs or {}).get("end_frame"), sf, ef), n))
        elif n not in outs:
            broken.append(_entry(row, WHY_FRAMES, "the outcomes file has no record of segment %d" % n, n))
        else:
            fits.append((n, row))
    if not broken:
        return []
    first = broken[0]
    return broken + [_entry(r, WHY_FILES, "nothing is written for a video whose own files disagree about its segments (the answer on frames "
                                          "%s-%s: %s)" % (first["seg_start"], first["seg_end"], first["reason"]), n) for n, r in fits]


def save_rows(folder, video_id: str, rows: List[dict], dry_run: bool = False) -> dict:
    """Save this video's rows of the answers table as triage answers in ``folder`` (``dry_run``: say what would be, write nothing). Returns
    ``{"n_rows", "could_not_run": cause or None, "write": [{"segment_num", "outcome", "reach", "row"}], "unchanged": [the same], "not_written":
    [{"segment_num", "seg_start", "seg_end", "batch", "item", "why", "reason"}], "path", "problems", "index_error"}``. "write" is what was saved (or
    would be); "unchanged" already stands as the checkers' answer. Used by the take-back, its preview and the lot report, so all three say the
    same."""
    by_seg: Dict[tuple, List[dict]] = {}
    mine = [r for r in rows if r.get("video") in (None, "", video_id)]
    for r in mine:
        by_seg.setdefault((r.get("seg_start"), r.get("seg_end")), []).append(r)
    out = {"n_rows": len(rows), "could_not_run": None, "write": [], "unchanged": [], "not_written": [], "path": None, "problems": [],
           "index_error": None}
    answers, chosen = [], {}
    for key in sorted(by_seg, key=lambda k: (k[0] is None, k[0] or 0, k[1] or 0)):
        row, bad, differ = _choose(by_seg[key])
        if differ:
            out["not_written"].append(_entry(by_seg[key][0], WHY_TWO_ANSWERS, differ))
        elif row is None:
            r, why, sentence = bad[-1]              # the latest row of the table for it (a second try comes after the first)
            out["not_written"].append(_entry(r, why, sentence))
        else:
            frames = (int(row["seg_start"]), int(row["seg_end"]) - 1)      # the table's end is the next cut
            chosen[frames] = row
            reach = None if row["outcome"] == "untouched" else (int(row["reach_start"]), int(row["reach_end"]))
            answers.append({"frames": frames, "outcome": A.OUTCOME_WRITTEN[row["outcome"]], "reach": reach})
    if not answers:
        return out
    broken = _files_disagree(Path(folder), video_id, chosen)
    if broken:
        out["not_written"] += broken
        return out
    res = ta.save_answers(video_id, folder, answers, answerer=DECIDED_BY, dry_run=dry_run)
    out.update(could_not_run=res["could_not_run"], path=res["path"], problems=res["problems"], index_error=res["index_error"])
    if res["could_not_run"]:
        return out
    for here, there in (("write", "saved"), ("unchanged", "unchanged")):
        out[here] = [{"segment_num": x["segment_num"], "outcome": x["outcome"], "reach": x["reach"], "row": chosen[tuple(x["frames"])]}
                     for x in res[there]]
    for x in res["set_aside"]:
        out["not_written"].append(_entry(chosen[tuple(x["frames"])], x["why"], x["reason"], x["segment_num"]))
    return out


def reapply_reaches(folder, video_id: str) -> int:
    """FILES WRITTEN THE OLD WAY ONLY (a ``checkers`` block in the outcomes file, until convert.py has converted them): put the reach
    decisions, as the outcomes file records them, on the assignments file. Returns the number of segments set (0 and no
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

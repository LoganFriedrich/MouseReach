"""Answers of the checkers, saved as triage answers under the name "decided by the checkers".

WHAT A CHECKER ANSWER IS
    Open triage segments are shown, in batches with hidden test pellets (controls), to independent checkers that see pictures and nothing else. A
    segment counts as answered when all three checkers gave the same outcome and the same causal reach and the batch passed every test pellet (stage
    "three agreed"); or, at a second stage, when two stronger checkers agreed and that batch passed (stage "two stronger agreed"). The scoring is done
    outside this package; its result is a table of answers (``answers_all.csv``; answers.py says which columns are read).

WHAT THIS PACKAGE DOES
    It saves those answers by the triage window's own save (review.triage_answers.save_answers): they count exactly as a person's triage answers do,
    and are told from them by the name alone (``reviewed_by``). A person's answer is never written over (apply.py).

WHERE IT RUNS
    A person orders it: ``mousereach-rerun-from-segmentation --checker-answers`` saves the answers in the queue bundle and takes the video back
    (watcher/rerun_from_segmentation.py). A run marker an earlier version left beside a video in Processing is still honoured (run_step_status).

FILES WRITTEN THE OLD WAY (a ``checkers`` block in the outcomes file, outcome_source "checkers") stay understood by every reader until converted
    (convert.py, ``mousereach-convert-checker-answers``).

ASCII-only text (it is printed on Windows consoles).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from mousereach.pipeline.fsutil import CHECKER_ANSWERS_MARKER_SUFFIX as MARKER_SUFFIX      # "_run_checker_answers.json": one definition

logger = logging.getLogger(__name__)

# The version of this package's writing (not of an algorithm). 2: answers are saved as triage answers.
WRITER_VERSION = "2.0.0"

# The source name every reader uses for a segment written the old way (outcome_source, causal_reach_source, reach_outcome_source).
SOURCE = "checkers"
# The keys the old way left: the block on a decided segment (and the flag on its reaches), the file-level flag, the record of a run, the record of
# a run that could not be made.
BLOCK_KEY = "checkers"
FILE_KEY = "checker_answers"
RUN_KEY = "checker_answers_run"
COULD_NOT_RUN_KEY = "checker_answers_could_not_run"
STAGE_PREFIX = "checkers:"

# The two stages at which a checker answer counts (the lab's rule; see the module text).
STAGE_THREE = "three agreed"
STAGE_TWO = "two stronger agreed"
STAGES = (STAGE_THREE, STAGE_TWO)

# Where a taken-back video starts (the take-back's words, watcher/rerun_from_segmentation.py: ENTRY_STEPS / ENTRY_SEGMENTATION).
STARTS_AT_STEPS = "added steps"
STARTS_AT_SEGMENTATION = "segmentation"


def decided_by_checkers(seg) -> bool:
    """True when this outcomes-file segment is one the checkers decided and nothing has reopened: it carries the block, its stage is the writer's,
    and it is neither flagged for a person nor "triaged". THE one definition every downstream reader asks (files written the old way: the source "checkers")."""
    return (isinstance(seg, dict) and isinstance(seg.get(BLOCK_KEY), dict) and str(seg.get("stage") or "").startswith(STAGE_PREFIX)
            and not seg.get("flagged_for_review") and seg.get("outcome") != "triaged")


def marker_path(folder, video_id: str) -> Path:
    return Path(folder) / ("%s%s" % (video_id, MARKER_SUFFIX))


def ordered_for(folder, video_id: str) -> bool:
    """True when a person's take-back ordered checker answers for this video (its marker lies beside the video's files)."""
    return marker_path(folder, video_id).is_file()


def read_marker(folder, video_id: str) -> Optional[dict]:
    """The take-back's marker as a record, None when there is none. Raises ValueError when it is there but cannot be read as a record."""
    p = marker_path(folder, video_id)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError("the checker answers' run marker %s cannot be read (%s)" % (p.name, e))
    if not isinstance(doc, dict):
        raise ValueError("the checker answers' run marker %s is not a record" % p.name)
    return doc


def run_step_status(folder, video_id: str) -> dict:
    """The pipeline step, called by the orchestrator after reach assignment. Returns ``{"said": one sentence for the log or None, "could_not_run":
    the cause or None, "written": n, "not_written": {reason: n}}``. Never raises and never fails the video.

      * a run marker (left by an earlier version's take-back): its rows are saved as triage answers (apply.save_rows);
      * the reaches the checkers named in a file written the old way are put back on the assignments file (apply.reapply_reaches)."""
    from . import apply
    folder = Path(folder)
    out = {"said": None, "could_not_run": None, "written": 0, "not_written": {}}
    try:
        n = 0
        if (folder / ("%s_pellet_outcomes.json" % video_id)).is_file() and (folder / ("%s_reach_assignments.json" % video_id)).is_file():
            n = apply.reapply_reaches(folder, video_id)
        if n:
            out["said"] = "checker answers: the causal reach of %d segment(s) the checkers decided earlier put back on the assignments file" % n
        marker = read_marker(folder, video_id)
        if marker is None:
            return out
        res = apply.save_rows(folder, video_id, [r for r in (marker.get("answers") or []) if isinstance(r, dict)])
        if res["could_not_run"]:
            out.update(could_not_run=res["could_not_run"],
                       said="checker answers COULD NOT BE WRITTEN, the video goes on as without them (%s)" % res["could_not_run"])
            return out
        for x in res["not_written"]:
            out["not_written"][x["why"]] = out["not_written"].get(x["why"], 0) + 1
        out["written"] = len(res["write"])
        out["said"] = ("checker answers: %d row(s) for this video, %d segment(s) saved as decided by the checkers, %d already saved, %d NOT WRITTEN%s"
                       % (res["n_rows"], out["written"], len(res["unchanged"]), len(res["not_written"]),
                          (" (%s)" % "; ".join("%d x %s" % (n, why) for why, n in sorted(out["not_written"].items()))) if out["not_written"] else ""))
        return out
    except Exception as e:
        logger.exception("%s: checker answers", video_id)
        cause = "an error in the step: %s" % e
        out.update(could_not_run=cause, said="checker answers COULD NOT BE WRITTEN, the video goes on as without them (%s)" % cause)
        return out

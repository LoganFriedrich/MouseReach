"""Answers of the checkers, written into a waiting triage video's own outcome and reach-assignment files as DECIDED BY CHECKERS.

WHAT A CHECKER ANSWER IS
    Open triage segments are shown, in batches with hidden test pellets (controls), to independent checkers that see pictures and nothing else. A
    segment counts as answered when all three checkers gave the same outcome and the same causal reach and the batch passed every test pellet (stage
    "three agreed"); or, at a second stage, when two stronger checkers agreed and that batch passed (stage "two stronger agreed"). The scoring is done
    outside this package; its result is a table of answers (``answers_all.csv``; answers.py says which columns are read).

WHAT THIS PACKAGE DOES
    It writes those answers into the video's files so the segment leaves the person's queue:
      * NOT as a person's answer and NOT as a review record (an answered review record reads downstream as ``human_review`` whoever wrote it);
      * NOT as a call of the outcome or assignment algorithm either: no algorithm version is raised, and the segment carries a ``checkers`` block that
        names the stage, the batch, the answers file and its sha256, the call the algorithms had made before, the date and this writer's version;
      * downstream the segment reads with its own source: ``outcome_source`` "checkers", ``causal_reach_source`` "checkers", ``human_corrected`` false
        (review/truth_resolver.py, kinematics/core/feature_extractor.py, kinematics/analysis/reach_export.py). A person's answer or ground truth on the
        same segment outranks it, as it outranks every call no person made.

WHERE IT RUNS
    Only for a video a person's take-back ordered (watcher/rerun_from_segmentation.py, ``--checker-answers``): the take-back leaves a run marker
    beside the video (``<video>_run_checker_answers.json``, pipeline/fsutil.py: RUN_MARKER_SUFFIXES) that carries the video's rows of the answers
    file. The watcher calls run_step_status after reach assignment and before the added outcome and reach steps, the manifest, the checks and the gate
    (watcher/orchestrator.py: _checker_answers). The marker belongs to the run and never leaves Processing with the video's files. A marker is applied
    once per outcomes file; a later pass of the assignment step, which writes the assignments file anew, gets the named reaches put back
    (apply.reapply_reaches), with or without a marker.

    A video that is cut again on its way (the take-back's from-segmentation entry) gets NO answer: the answers were given on the earlier segments.

WHAT IS NEVER WRITTEN (apply.py lists every rule and its reason; each refusal is recorded per segment as NOT WRITTEN: reason)
    A control row, a row of a batch that failed a test pellet, a "cannot tell"; a segment that is no longer open by the tool's own rule
    (review/triage_status); a segment a person answered, marked or asks "are you sure?" about; an answer that no longer fits its segment (frames that
    are not exactly a segment's, a reach that is not exactly one detected reach of the segment) -- that one is set aside and the video's other answers
    are written; and anything for a video that was cut again, whose cuts are in doubt, or whose own files disagree about its segments.

A BENCH / HAND-SCORE QUESTION IS WRITTEN (a segment open because the hand-scored sheet disagrees with the algorithm): the checkers' agreed answer
    settles it, the sheet and the score kept with the video are not changed, and the hand-score check does not ask again about a segment the checkers
    decided (watcher/hand_scores.check).

ASCII-only text (it is printed on Windows consoles).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from mousereach.pipeline.fsutil import CHECKER_ANSWERS_MARKER_SUFFIX as MARKER_SUFFIX      # "_run_checker_answers.json": one definition

logger = logging.getLogger(__name__)

# The version of this WRITER (not of an algorithm: the outcome detector's and the assignment's versions are never raised by it). Raise it when what
# is written, or when it is written, changes.
WRITER_VERSION = "1.0.0"

# The source name every reader uses for a segment decided here (outcome_source, causal_reach_source, reach_outcome_source).
SOURCE = "checkers"
# The keys this writer leaves: the block on a decided segment (and the flag on its reaches), the file-level flag, the record of a run, the record of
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
    and it is neither flagged for a person nor "triaged". THE one definition every downstream reader asks (the source "checkers")."""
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
    the cause or None, "written": n, "not_written": {reason: n}}``. Never raises and never fails the video: when the answers cannot be written the
    files stay as the earlier steps wrote them (but for the recorded cause) and the video goes on to the checks.

      * no marker: only the reaches the checkers named earlier are put back on the assignments file (apply.reapply_reaches);
      * a marker this outcomes file already took (``checker_answers_run.marker_requested_at``): the same;
      * a marker not yet taken: its rows are written by the rules of apply.py, and the outcomes file records what was written and why each other
        row was NOT WRITTEN."""
    from . import apply
    folder = Path(folder)
    out = {"said": None, "could_not_run": None, "written": 0, "not_written": {}}
    try:
        if not (folder / ("%s_pellet_outcomes.json" % video_id)).is_file() or not (folder / ("%s_reach_assignments.json" % video_id)).is_file():
            if ordered_for(folder, video_id):
                out.update(could_not_run="the video has no outcomes or no assignments file",
                           said="checker answers COULD NOT BE WRITTEN (the video has no outcomes or no assignments file); the video goes on")
            return out
        marker = read_marker(folder, video_id)
        if marker is None or apply.marker_taken(folder, video_id, marker):
            n = apply.reapply_reaches(folder, video_id)
            if n:
                out["said"] = "checker answers: the causal reach of %d segment(s) the checkers decided earlier put back on the assignments file" % n
            return out
        summary = apply.write_answers(folder, video_id, marker)
        if summary["could_not_run"]:
            out.update(could_not_run=summary["could_not_run"],
                       said="checker answers COULD NOT BE WRITTEN, the video goes on as without them (%s)" % summary["could_not_run"])
            return out
        for x in summary["not_written"]:
            out["not_written"][x["why"]] = out["not_written"].get(x["why"], 0) + 1
        out["written"] = len(summary["written"])
        out["said"] = ("checker answers (writer %s): %d row(s) for this video, %d segment(s) written as decided by checkers, %d NOT WRITTEN%s"
                       % (WRITER_VERSION, summary["n_rows"], out["written"], len(summary["not_written"]),
                          (" (%s)" % "; ".join("%d x %s" % (n, why) for why, n in sorted(out["not_written"].items()))) if out["not_written"] else ""))
        return out
    except Exception as e:
        logger.exception("%s: checker answers", video_id)
        cause = "an error in the step: %s" % e
        try:
            apply.note_could_not_run(folder, video_id, cause)
        except Exception:
            pass
        out.update(could_not_run=cause, said="checker answers COULD NOT BE WRITTEN, the video goes on as without them (%s)" % cause)
        return out

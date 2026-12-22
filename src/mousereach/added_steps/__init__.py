"""The added steps of the pellet outcome algorithm and the causal reach assignment algorithm: a frozen chain of checks that decides pellets the two
algorithms' earlier steps send to a person.



WHERE THEY RUN
    In normal processing, for every video with outcomes, after reach assignment and before the processing manifest, the quality check, the hand-score check
    and the review gate (watcher/orchestrator.py: _added_steps). They are the last steps of the two algorithms: the outcome steps of the chain belong to the
    pellet outcome algorithm, its reach steps to the causal reach assignment algorithm, and the versions of both are raised with them.

    They run ONCE PER OUTCOMES FILE. When they have run, the outcomes file says so (``added_steps_run``); a later pass that reuses that file -- a return from
    triage, a retry, a restored hold -- does not call the chain again and only puts the reaches they named back on the assignments file (below). A new
    outcomes file (the outcome step ran again) is a new turn. A video with no pellet open for a person (review/triage_status: the tool's one rule) is not
    given to the chain at all.

WHAT THEY WRITE
    Algorithm output in the video's own files: the pellet's outcome in ``_pellet_outcomes.json`` (no longer "triaged" / flagged) and its causal reach in
    ``_reach_assignments.json``, each decided pellet naming which algorithm's step decided the outcome and which named the reach (apply.py). Never a review
    record, never a person's answer: an answered record reads downstream as human_review whoever wrote it. A pellet a person answered is not open and is
    never written; a pellet the chain is unsure of stays exactly as the earlier steps left it, for a person. The files replaced are kept first.

THEY NEVER SEND A VIDEO ON WITHOUT HAVING RUN
    The chain is not in this package: it lies where the lab keeps it and is called by path (runner.py), every file of its hash list verified before each
    run. When it cannot run -- the drive not there, a hash that differs, a stage that fails, the time limit -- nothing is written, the cause is
    recorded, and the watcher HOLDS the video where it is and tries the steps again on a timer (orchestrator._hold_for_added_steps: listed for a person,
    counted in the node's status report, never counted as a failure of the video). The video does not go on to a person without them: a failure of the
    machinery is not a judgement about the video. Two causes no later try changes are not held: a machine whose settings name no chain, and a video the
    chain holds in its own cache; such a video goes on to the checks exactly as it would without these steps.

A LATER PASS OF THE ASSIGNMENT STEP KEEPS THE REACHES THEY NAMED
    A video back from triage resumes at reach assignment, which writes the assignments file again from the outcomes file. The decisions are recorded in the
    outcomes file (the pellet's ``added_steps`` block names the reach), so they are put back after every pass of the assignment step (apply.reapply_reaches).

THE SWITCH. The lab setting ``added_steps.run_in_normal_processing`` (default: on) turns them off for normal processing without a new install.

VIDEOS ALREADY WAITING IN TRIAGE do not move by themselves; a person sends them through with the take-back (watcher/rerun_from_segmentation.py,
``--added-steps``). The take-back leaves a run marker beside the video (``<video>_run_added_steps.json``, pipeline/fsutil.py: RUN_MARKER_SUFFIXES), and a
video with that marker passes the steps whatever the switch says. The marker belongs to the run and never leaves Processing with the video's files.

ASCII-only text (it is printed on Windows consoles).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from mousereach.pipeline.fsutil import ADDED_STEPS_MARKER_SUFFIX as MARKER_SUFFIX      # "_run_added_steps.json": one definition

logger = logging.getLogger(__name__)

# The key a file these steps wrote carries, and the name of the frozen chain that decided.
STEPS_KEY = "added_steps"
RUN_KEY = "added_steps_run"
COULD_NOT_RUN_KEY = "added_steps_could_not_run"
CHAIN_NAME = "best_v6_p15_prod3"


def settings() -> dict:
    """The ``added_steps`` section of the settings (the person's, else the lab's); {} when there is none."""
    try:
        from mousereach.config import lab_setting
        s = lab_setting("added_steps", {})
    except Exception as e:
        logger.warning("the added outcome / reach steps' settings could not be read (%s); they are not set up", e)
        return {}
    return s if isinstance(s, dict) else {}


def ordered_for(folder, video_id: str) -> bool:
    """True when a person's take-back ordered this video through the added steps (its marker lies beside the video's files)."""
    return (Path(folder) / ("%s%s" % (video_id, MARKER_SUFFIX))).is_file()


def calls_from(folder, video_id: str) -> Optional[str]:
    """The folder of stored calls the take-back named for this video (its marker's ``calls_from``), or None."""
    try:
        doc = json.loads((Path(folder) / ("%s%s" % (video_id, MARKER_SUFFIX))).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (doc.get("calls_from") or None) if isinstance(doc, dict) else None


def enabled_for(folder, video_id: str, cfg: dict) -> bool:
    """Do the added steps run for this video? Yes when a person ordered it (the marker), else as the switch says (default: on)."""
    return ordered_for(folder, video_id) or cfg.get("run_in_normal_processing", True) is not False


def already_ran(folder, video_id: str) -> bool:
    """True when the video's outcomes file says the added steps had their turn on it (``added_steps_run``). A file that is missing or cannot be read has
    not been through them -- and gives them nothing to work on."""
    try:
        doc = json.loads((Path(folder) / ("%s_pellet_outcomes.json" % video_id)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and isinstance(doc.get(RUN_KEY), dict)


def open_pellets(folder, video_id: str) -> int:
    """How many pellets of the video the tool's own rule calls open for a person."""
    from mousereach.review.triage_status import triage_status
    return len(triage_status(Path(folder), video_id).unresolved)


def run_step(folder, video_id: str, cfg: Optional[dict] = None, run_chain=None) -> Optional[str]:
    """run_step_status's sentence alone (None when there was nothing to do or say)."""
    return run_step_status(folder, video_id, cfg=cfg, run_chain=run_chain)["said"]


def run_step_status(folder, video_id: str, cfg: Optional[dict] = None, run_chain=None) -> dict:
    """The pipeline step, called by the orchestrator after reach assignment. Returns ``{"said": one sentence for the log or None, "could_not_run": the
    cause or None, "decided": n, "not_sure": {rule: n}, "open_pellets": n or None, "wait": bool}``. Never raises, and never fails the video: steps that
    cannot run leave the files as the earlier steps wrote them (but for the recorded cause).

    ``open_pellets`` is how many pellets were open for a person when the steps were asked (None: not counted, or it could not be counted). ``wait`` is
    True when the video has open pellets and the steps could not run because the machinery failed, so a later try can pass: the watcher then holds the video and tries again
    (orchestrator._hold_for_added_steps) instead of sending it to a person without them. It is False for the two causes no later try changes: the
    settings name no chain (runner.NotSetUp) and the chain holds the video in its own cache (runner.NamedInChainLists); the video then goes on as before.

    TWO KINDS OF "NO CALL", NEVER MIXED. NOT SURE: the chain judged the pellet and a rule held it back -- recorded per pellet with the rule
    (``added_steps_run.left_with_a_person``), the video is done. COULD NOT RUN: nothing was judged -- the cause is recorded
    (``added_steps_could_not_run``), the video is NOT done: no decision, no raised version, and the steps are tried again at its next pass.

      * switched off in the settings and not ordered by a person's take-back: nothing;
      * the outcomes file says the steps ran on it: only the reaches they named are put back on the assignments file (apply.reapply_reaches);
      * no pellet is open for a person: the chain is not called (the outcomes file is noted, so it is not asked again);
      * the take-back named a folder of stored calls and they are the calls for the video's present files (precomputed.lookup): those are written;
      * else the chain is called (runner.run_chain) and its sure calls are written (apply.write_decisions).

    ``run_chain`` is the test seam for the chain call."""
    from . import apply
    folder = Path(folder)
    out = {"said": None, "could_not_run": None, "decided": 0, "not_sure": {}, "open_pellets": None, "wait": False}

    def _could_not(cause, pellets=None, record=True, wait=True):
        if record:
            apply.note_could_not_run(folder, video_id, cause, pellets)
        out.update(could_not_run=cause, wait=bool(wait) and bool(out["open_pellets"]),
                   said="added outcome / reach steps COULD NOT RUN (%s)" % cause)
        return out

    try:
        if not (folder / ("%s_pellet_outcomes.json" % video_id)).is_file() or not (folder / ("%s_reach_assignments.json" % video_id)).is_file():
            return out
        if already_ran(folder, video_id):
            n = apply.reapply_reaches(folder, video_id)
            if n:
                out["said"] = "added outcome / reach steps: the causal reach of %d pellet(s) they decided earlier put back on the assignments file" % n
            return out
        from . import runner
        cfg = settings() if cfg is None else cfg
        if not enabled_for(folder, video_id, cfg):
            return out
        n_open = out["open_pellets"] = open_pellets(folder, video_id)
        if n_open == 0:
            apply.note_run(folder, video_id, {"calls": {"source": "none needed"}, "open_pellets": 0, "decided": 0, "left_with_a_person": []})
            return out
        result, how = None, "the chain run on the video"
        stored = calls_from(folder, video_id)
        if stored:
            from . import precomputed
            result, why_not = precomputed.lookup(stored, folder, video_id)
            if result is not None:
                result["chain_sha256"] = runner.hash_label(cfg)
                how = "stored calls of batch %s" % result["calls"]["batch"]
            else:
                how = "the chain run on the video; its stored calls were not used: %s" % why_not
        if result is None:
            try:
                result = (run_chain or runner.run_chain)(folder, video_id, cfg)
            except (runner.NotSetUp, runner.NamedInChainLists) as e:
                return _could_not(str(e), wait=False)       # not a fault of the machinery: no later try changes it
            except runner.StepsUnavailable as e:
                return _could_not(str(e))
        summary = apply.write_decisions(folder, video_id, result)
        if summary["could_not_run"]:
            return _could_not("; ".join(sorted({x["reason"] for x in summary["could_not_run"]})), record=False)
        for x in summary["left"]:
            rule = str(x.get("reason") or "").split(" (")[0]
            out["not_sure"][rule] = out["not_sure"].get(rule, 0) + 1
        out["decided"] = len(summary["decided"])
        out["said"] = ("added outcome / reach steps (%s; %s): %d open pellet(s), %d decided, %d not sure and left with a person"
                       % (CHAIN_NAME, how, summary["n_open"], len(summary["decided"]), len(summary["left"])))
        return out
    except Exception as e:
        logger.exception("%s: added outcome / reach steps", video_id)
        return _could_not("an error in the step: %s" % e)

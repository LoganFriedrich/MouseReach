"""
Role-aware orchestrators for the MouseReach watcher.

Two machines, two roles:

  DLCOrchestrator (mode="dlc_pc")
      GPU node with NAS access.  Scans NAS for collages -> crop -> DLC -> stage
      video+h5 to NAS Processing/Posed/ folder for the processing server.

  ProcessingOrchestrator (mode="processing_server")
      Processing server.  Watches Processing/Posed/ -> intake to local Processing/
      -> segmentation -> reach detection -> outcome detection -> archive to NAS.

Both share a BaseOrchestrator that provides the polling loop, priority animal
system, DB tracking, and graceful shutdown.
"""

import bisect
import json
import os
import shutil
import re
import time
import random
import socket
import functools
import logging
import threading

# Ensure CUDA paths, cuDNN, and TF_USE_LEGACY_KERAS are set for GPU use
from mousereach.gpu import setup_gpu_env
setup_gpu_env()
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime, timedelta

from mousereach import shared_drive
from mousereach.watcher import claim_marker, node_status, pose_first
from mousereach.watcher.cycle_timer import CycleTimer
from mousereach.watcher.db import INTAKE_COPY_FAILED, INTAKE_MISS_REASON, WatcherDB, last_filed_at
from mousereach.watcher.state import WatcherStateManager
from mousereach.watcher.watcher import FileWatcher
from mousereach.watcher.router import TrayRouter
from mousereach.watcher.transfer import safe_copy, safe_move
from mousereach.pipeline.fsutil import entries_starting_with, glob_in_folder, is_file_of_video
from mousereach.watcher import single_claim
from mousereach.watcher.locate import (
    resolve_pose_input, locate_pose_file, locate_video_file, node_search_dirs,
    held_or_filed_on_share,
)
from mousereach.pipeline.manifest import select_pose_file
from mousereach.watcher.restart_from_recrop import (  # noqa: E402
    POSE_UNUSABLE as RESTART_POSE_UNUSABLE, OUTPUT_MISSING as RESTART_OUTPUT_MISSING)
# The quality-triage verdict for a video that was started over from a new cut
# of its recording (ProcessingOrchestrator._restart_from_recrop) or listed red
# instead: the run stops; never given to the review gate.
QC_RESTARTED = "restarted_from_recrop"
from mousereach.watcher.work_priority import load_lab_policy, LAB_PRIORITY_HINT
from mousereach.config import (
    DEFAULT_DRAIN_SECONDS, drain_seconds_from,
    DEFAULT_PIPELINE_LANES, pipeline_lanes_from,
    AUTO_PIPELINE_LANES, DEFAULT_RESOURCE_SHARE,
    Paths, WatcherConfig, require_processing_root, parse_tray_type,
    get_video_id, AnimalID, is_outcome_free_tray
)

logger = logging.getLogger(__name__)


def segmentation_could_not_run(error, dlc_path, seg_result=None) -> bool:
    """True when segmentation never executed, as opposed to executing and failing.

    ``seg_result`` is what batch.process_single returned. It says which of the two
    happened as a FACT (``error_kind``): 'infrastructure' (the step broke: video or
    pose unreadable, a fitted file or library missing, the worker killed or out of
    time) is True; 'to_a_person' (the segmenter ran and left boundaries to a
    person, or found fewer presentations than a full tray) is False -- that is the
    question the deep-review queue exists for. Only a result that does not say
    (an older caller, a custom segmenter) falls through to the checks below.

    These are different things and must not share a destination. The deep-review
    queue means "an algorithm's judgment about this animal's behaviour needs a
    human eye" -- a scientific queue. An unreadable input is not a judgment.
    Routing it there spends the lab's scarcest resource on a file-handle error
    and, worse, buries the real work: many such bundles can hide the few
    genuine review items sitting in the same folder.

    A real seg failure (over-long recording, uniform-fallback boundaries) still
    goes to deep review, because a human genuinely has to re-segment it.

    Decided on a fact first -- can the input actually be read? -- and only then
    on the error text, so this does not rest on matching library messages.
    """
    kind = (seg_result or {}).get('error_kind')
    if kind == 'infrastructure':
        return True
    if kind == 'to_a_person':
        return False
    try:
        if dlc_path is None or not Path(dlc_path).is_file():
            return True
        with open(dlc_path, 'rb') as fh:
            fh.read(1)
    except OSError:
        return True
    return bool(re.search(r"Errno \d+|Permission denied|No such file|cannot access|is a directory",
                          str(error), re.IGNORECASE))


class _PoseAborted(Exception):
    """A pose was stopped part-way on purpose (a recording program started).

    Its own type so the DLC handler can tell it apart from a failed pose: an
    aborted pose goes back to the queue and costs the video nothing, a failed
    one is marked failed and spends a retry."""


class _CropAborted(Exception):
    """A crop was stopped part-way on purpose (a recording program started).

    Same idea as _PoseAborted, for the other long step: the half-made single
    videos are deleted and the collage goes back to waiting, without being
    marked failed. Cropping again costs minutes of an idle machine; a recording
    that drops frames cannot be filmed again."""


# =============================================================================
# BASE ORCHESTRATOR
# =============================================================================

def archived_pose_candidates(video_id: str, declared, archive_dir) -> list:
    """Pose files for an archived video, looked for where they live first.

    A video's pose sits in its results folder (Analyzed/<project>/<cohort>)
    or in the same cohort folder of a per-model tree
    (Analyzed/<project>/DLC Model <N>/<cohort>) -- both computable from the
    video id. Only when no pose from the declared model is there is the whole
    archive walked, exactly as before. WHY: the walk took from tens of seconds
    to minutes, for every re-run -- a re-run whose own work takes seconds.
    Never enters Analyzed/Archive/: superseded
    poses keep their names there (see iter_files).
    """
    from mousereach.archive.core import get_archive_destination
    from mousereach.pipeline.analyzed_tree import iter_files
    from mousereach.watcher import repose
    pattern = f"{video_id}DLC*.h5"
    near = []
    try:
        results = Path(get_archive_destination(video_id))
        near = sorted(glob_in_folder(results, pattern))
        for model_dir in sorted(results.parent.glob("DLC Model *")):
            near += sorted(glob_in_folder(model_dir / results.name, pattern))
    except Exception:
        near = []
    if near and (not declared or any(repose.scorer_of(f) == declared for f in near)):
        return near
    return list(iter_files(archive_dir, pattern))


def with_session_flag(features: dict, video_id: str) -> dict:
    """``features`` with a ``session_flag`` key: the record a person made with
    the review window's Flag Session button for this video's mouse+day
    session (who flagged it, when, why -- causal_review_io.flag_session), or
    None when the session is not flagged.

    WHY: "flags are there so we could in
    theory find them". A flag holds nothing and changes nothing -- no video is
    held, moved, left out or treated differently because of it. It is only
    recorded where a reader of the results finds it: in every features file of
    the session, which the database integrator pulls, so it can carry the
    flag as a marker column. Read fresh from the review root's
    flagged_sessions.json each time (a review window in another process may
    have written it since). Never raises: a flag file that cannot be read
    stamps None and logs why (the next kinematics run stamps it again)."""
    record = None
    try:
        from mousereach.review.causal_review_io import (load_flagged_sessions,
                                                        session_key)
        root = getattr(Paths, "REVIEW_ROOT", None)
        if root:
            record = load_flagged_sessions(root, use_cache=False).get(
                session_key(video_id))
    except Exception as e:
        logger.warning(f"{video_id}: could not read the flagged sessions ({e}); "
                       f"its features say no flag")
    out = dict(features)
    out["session_flag"] = record
    return out


def filed_rerun_reuses_analysis(reprocess_start_stage, archived_at,
                                recomputed_stages) -> bool:
    """Whether this run is a re-run of a FILED video that recomputed none of
    the four algorithms -- segmentation, reach detection, outcome detection,
    reach assignment -- because only a later calculation (kinematics) changed.

    True only when all three hold:
      * the run is a re-run of a version-outdated video (reprocess_start_stage
        is set -- _reprocess_video sets it for an 'outdated' row, which the
        version scan makes from an 'archived' one, and a retry or a restart of
        that run reads it back from the row, kept_rerun_start_stage);
      * the video has been filed before (db.last_filed_at: filed now, or filed before this re-run);
      * none of the four algorithms ran in this run (``recomputed_stages`` is
        empty: every output was reused).

    What such a run does NOT do (_run_pipeline): it re-runs no algorithm, no
    quality triage (pipeline.triage.triage_video) and no hand-score comparison
    (_hand_score_precheck). WHY: only the calculations that changed are
    recalculated, without re-running the four algorithm steps or triage.
    Those checks judge outputs that were not recomputed, and re-running them
    is how filed videos came back to a queue when only the kinematic extractor
    changed.

    Nor the review gate ('triage has nothing to do
    with kinematics'): a kinematics recalculation never holds the video and
    never asks a person anything; a segment no person answered stays as it
    was filed. If the kinematics cannot be made without changing what was
    filed, the re-run is given up and the filed results stand
    (_extract_features_and_finish).

    Everything else is a full run with every check:
      * a new video (no reprocess_start_stage);
      * a video coming back from a review queue -- it resumes just after the
        step that sent it (watcher/resume_point.py), always with every check,
        and the return clears the row's re-run scope so none is read back;
      * a video held for its hand scores and picked again (no start stage);
      * a filed video whose re-run recomputed any algorithm (a new segmenter,
        reach or outcome detector, a pose change, or a reused output that was
        missing and had to be made): what the checks judge is new.
    """
    return bool(reprocess_start_stage) and bool(archived_at) and not recomputed_stages


def kept_rerun_start_stage(row, held_for_hand_scores: bool = False):
    """Where a run that was handed no start stage starts, read from the
    video's row: 'kinematics' for a filed video whose kinematics-only re-run
    is still owed, else None (every stage runs, with every check).

    WHY: the start stage of a re-run must not travel only inside the work item
    _reprocess_video builds. When that run fails (the kinematics step itself,
    say) the failed-video retry picked the bare row an hour later, and a
    watcher restart picked the 'processing' row the same way -- both with no
    start stage, so a filed video whose only change was a later calculation
    was re-run through all four algorithms, the quality triage and the
    hand-score comparison (exactly what filed_rerun_reuses_analysis exists to
    prevent). The row's reprocess_scope survives a retry and a restart, so
    it is the record read here.

    'kinematics' ONLY, and only when all of these hold:
      * the row's reprocess_scope is 'kinematics' (written by the version scan
        when the scan marks the video 'outdated');
      * the video has been filed before (db.last_filed_at: filed now, or filed before this re-run);
      * this watcher does not hold it for its hand scores (such a video ran
        every check already and is picked again only to be compared again).
    A scope of 'segmentation', 'reach' or 'outcome' is not carried over: such
    a run recomputes an algorithm and every check runs on it anyway, so
    starting it from segmentation changes only the work done, not what is
    checked. The scope is cleared when the video is filed, when a review
    returns it, when the gate finds its outputs out of step
    (DECISION_STALE), and whenever the row enters a state outside its re-run
    (db.REPROCESS_SCOPE_STATES: triage, deep review, a quality hold,
    'unresolvable' ...) -- so a kept scope can never skip the checks for a run
    whose inputs a person or a re-cut has just changed, nor be read back by a
    later, unrelated run."""
    if not row or held_for_hand_scores:
        return None
    if (row.get('reprocess_scope') or '') != 'kinematics':
        return None
    return 'kinematics' if last_filed_at(row) else None


def _first_step_due(point: str, seg: bool, reach: bool, outcome: bool, assignment: bool,
                    tray_has_outcomes: bool = True) -> str:
    """The first step, at or after ``point``, that a pipeline run still has to
    compute (its flags say which); 'checks' when only the checks are left."""
    due = [("segmentation", seg), ("reach", reach),
           ("outcome", outcome and tray_has_outcomes),
           ("assignment", assignment and tray_has_outcomes)]
    names = [n for n, _ in due]
    if point in names:
        for name, needed in due[names.index(point):]:
            if needed:
                return name
    return "checks"


def scope_for_recomputed(recomputed_stages) -> str:
    """The re-run scope a filed video's row is narrowed to once a run has
    recomputed ``recomputed_stages`` (names as _run_pipeline records them):
    the earliest of them, with reach assignment counted at 'outcome' (it has
    no start stage of its own). Never 'kinematics', so kept_rerun_start_stage
    never reads it back as a kinematics-only re-run."""
    order = ['segmentation', 'reach', 'outcome']
    named = [('outcome' if s == 'assignment' else s) for s in (recomputed_stages or [])]
    named = [s for s in named if s in order]
    return min(named, key=order.index) if named else 'segmentation'


def queue_folder_holds_this_run(queue_folder, processing_dir, video_id) -> bool:
    """Is the queue folder named after this video where THIS run's results
    went, or a leftover from an earlier round?

    Every route moves a video's results out of Processing together, its
    processing manifest among them (review_routing.move_video_bundle). So:

      * this run's manifest is no longer in ``processing_dir`` -- the results
        went to the queue (what the bench-disagreement router does while this
        watcher runs): True;
      * it is still here -- the folder holds this run only if its routing
        record, written after this run, lists the manifest as a file it failed
        to move (a route that went partly wrong): True; otherwise False.

    WHY: the archive step must not adopt the queue's state for ANY folder of
    that name. A return can fail to
    delete a video the review tool still held open, leaving a lone .mp4 in
    the triage folder; the clean re-run that followed (the reviewer's answers
    applied) was then not archived but forced to 'triage', and the return scan
    read the husk as a failed segmentation and sent the video -- the bare .mp4
    -- to deep review, where a person had to clear it a second time.
    Anything that cannot be read answers True: the earlier, cautious behaviour.
    """
    import json
    from datetime import datetime
    manifest_name = f"{video_id}_processing_manifest.json"
    try:
        run_time = (Path(processing_dir) / manifest_name).stat().st_mtime
    except (OSError, TypeError):       # gone (the results moved) or unreadable
        return True
    record = Path(queue_folder) / f"{video_id}_routing.json"
    if not record.exists():
        return False
    try:
        r = json.loads(record.read_text(encoding="utf-8"))
        routed = datetime.fromisoformat(r["routed_at"]).timestamp()
        # Each entry is a dict ({"name", "error", "source"}); the oldest
        # records hold bare names. WHY read "name": the str() of a dict is
        # not a file name, so this check never matched a dict entry.
        failed = [str(f.get("name") or "") if isinstance(f, dict) else Path(str(f)).name
                  for f in r.get("failed_files") or []]
    except Exception:
        return True
    return routed >= run_time and manifest_name in failed


# The start of the reason a video gets when it cannot be filed because it has
# no kinematics. Read by people (mousereach-watch-status, the dashboard) and by
# the tests; keep it plain words.
NO_KINEMATICS_REASON = "not filed: no kinematics"


class RoutedToReview(str):
    """What _make_features returns when the kinematics step sent the video to
    a review queue instead of writing features (a person's earlier answer a
    re-cut could not place by its frames must be asked:
    feature_extractor.RecutVoidedAnswers).
    A reason like any other, so a caller that only checks "no features" still
    never files the video; the two pipeline callers check for it and hold the
    video in the queue instead of marking it failed."""


class _NeverRaised(Exception):
    """Stands in for an exception class whose module could not be imported."""
# What a video's row says when its features file still holds a pellet nobody
# decided (refuse_filing_with_undecided_pellet says why).
UNDECIDED_PELLET_REASON = "not filed: a pellet is still undecided in its kinematics"
# The archive step's refusal of a features file in which a reach's extended
# measures failed (refuse_filing_with_failed_measures).
FAILED_MEASURES_REASON = "not filed: a reach's measures could not be computed"

# How long a video held because its hand-score check could not run waits
# before it is checked again even though the scores file has not changed.
# WHY a timer as well as the scores-file stamp: the stamp is taken before the
# check, so a check that fails on a passing fault (the storage drive dropping
# for a moment while the scores file is read) is kept with the normal stamp of
# an unchanged scores file. The fault clears, nothing about the file changes,
# and the video stayed held -- in red, with an error that was no longer true --
# until the next import rewrote the scores file, up to a day later.
HAND_SCORE_ERROR_RETRY_S = 600


def filed_this_run(video_id, processing_started_at, dest=None):
    """The filed folder when it already holds THIS run's results, else None.

    "This run" is told by the features file: every run writes a fresh
    ``<stem>_features.json`` after the row entered 'processing' (the stamp in
    ``processing_started_at``), and filing keeps a file's modified time. So a
    filed features file at least as new as that stamp, with the video beside
    it, was filed by this run -- by an attempt that moved the files and then
    did not get to record it (a crash, or a move that stopped part-way).

    WHY: without this, a run whose files were already filed was marked
    'failed' ("No files found in Processing/") and the next attempt after a
    part-way move refused for want of a features file that was already filed.
    Anything that cannot be read answers None -- "not shown to be filed" --
    so the cautious path (refuse, or mark failed for a person) is taken.
    """
    from datetime import datetime
    try:
        started = datetime.fromisoformat(str(processing_started_at)).timestamp()
    except (TypeError, ValueError):
        return None
    try:
        if dest is None:
            from mousereach.archive.core import get_archive_destination
            dest = get_archive_destination(video_id)
        dest = Path(dest)
        feats = (dest / f"{video_id}_features.json").stat().st_mtime
        if not (dest / f"{video_id}.mp4").is_file():
            return None
    except Exception:
        return None
    # 2 s: the coarsest modified-time step of the file systems involved.
    return dest if feats >= started - 2 else None


def _filed_by_this_run(db, video_id):
    """filed_this_run for the run the watcher row describes (its
    ``processing_started_at``). None when the row cannot be read."""
    try:
        started = (db.get_video(video_id) or {}).get('processing_started_at')
    except Exception:
        started = None
    return filed_this_run(video_id, started)


def _has_files_of(directory, video_id) -> bool:
    """Whether ``directory`` holds any file named for ``video_id``. Never
    raises (an unreadable folder counts as holding nothing)."""
    from mousereach.pipeline.fsutil import files_of_video
    try:
        return bool(files_of_video(directory, video_id))
    except (OSError, TypeError):
        return False


# The two last checks on a features file live in archive/core.py so that
# every filing path asks them (the watcher here, the mousereach-archive
# command, bring-current); imported under their old names.
from mousereach.archive.core import (  # noqa: E402
    undecided_pellets_in_features, reaches_with_failed_measures)


def refuse_filing_with_undecided_pellet(db, video_id, results_dir) -> bool:
    """True (and the row marked failed, nothing moved) when the video's
    features file still holds a pellet whose outcome nobody decided.

    WHY: filing means done for good, and an undecided pellet is an open
    question. The review gate holds a video with an open pellet in triage, so
    one should never reach this step -- but the gate and the kinematics read
    the answers separately, and when they disagreed (the gate found ground
    truth beside the video that the kinematics did not) the gate passed the
    video and the kinematics wrote the algorithm's "triaged" into the filed
    results. This check is the last word on the filed file itself, whatever
    the reason two readers disagreed. The row is marked failed with the
    pellets named: the failed-video retry runs the video again (through the
    gate), and if it is still refused after the last retry it stays failed,
    listed by mousereach-watch-status, for a person. A re-run of an already
    filed video that is refused leaves the filed copy as it was."""
    folder = Path(results_dir) if results_dir else None
    if folder is None:
        return False
    open_segs = undecided_pellets_in_features(folder / f"{video_id}_features.json", video_id)
    if not open_segs:
        return False
    names = ", ".join(str(n) for n in open_segs)
    message = (f"{UNDECIDED_PELLET_REASON} (pellet(s) {names} in {video_id}_features.json "
               f"have no decided outcome; the review gate passed the video, so the "
               f"gate and the kinematics read different answers -- the archive step "
               f"does not file an open question)")
    db.mark_failed(video_id, message)
    db.log_step(video_id, 'archive', 'failed', message=message)
    logger.error(f"{video_id}: {message} -- held as failed, not filed")
    return True


def refuse_filing_with_failed_measures(db, video_id, results_dir) -> bool:
    """True (and the row marked failed, nothing moved) when the video's
    features file holds a reach whose extended measures could not be computed.

    WHY: such a reach would be filed with all its extended values missing.
    The extractor no longer writes a features file with one
    (feature_extractor.KinematicsProblem), so this is the archive step's own
    last check on a file made by an older extractor or reaching 'processed'
    another way. Retried and listed like the other refusals here."""
    folder = Path(results_dir) if results_dir else None
    if folder is None:
        return False
    bad = reaches_with_failed_measures(folder / f"{video_id}_features.json")
    if not bad:
        return False
    names = ", ".join(f"pellet {s} reach {r}" for s, r in bad)
    message = (f"{FAILED_MEASURES_REASON} ({names} in {video_id}_features.json carry "
               f"_extended_features_error; the archive step does not file missing measures)")
    db.mark_failed(video_id, message)
    db.log_step(video_id, 'archive', 'failed', message=message)
    logger.error(f"{video_id}: {message} -- held as failed, not filed")
    return True


def filed_manifest_is_this_runs(video_id, results_dir) -> bool:
    """True when the filed folder holds a ``<stem>_processing_manifest.json``
    that belongs to the run whose ``<stem>_features.json`` sits in
    ``results_dir``: it is not older than that features file.

    WHY that test: _make_features writes the features file and THEN stamps
    the kinematic version onto the manifest (record_kinematic_version), and
    filing keeps modified times, so this run's manifest is never older than
    its features file. The previous generation's manifest was written before
    this run began, so it is older. An unreadable time counts as not this
    run's (the cautious side: the video is held, not filed)."""
    from mousereach.archive.core import get_archive_destination, _MTIME_SLACK_S
    folder = Path(results_dir)
    try:
        filed = Path(get_archive_destination(video_id)) / f"{video_id}_processing_manifest.json"
        m_mtime = filed.stat().st_mtime
        f_mtime = (folder / f"{video_id}_features.json").stat().st_mtime
    except Exception:
        return False
    return m_mtime >= f_mtime - _MTIME_SLACK_S


def refuse_filing_without_features(db, video_id, results_dir) -> bool:
    """The archive step's own check that a video has its kinematics: True
    (and the row marked failed, nothing moved) when ``results_dir`` holds the
    video's files but no ``<stem>_features.json``, a features file older than
    this run (stale_features_reason), or a features file that still holds an
    undecided pellet (refuse_filing_with_undecided_pellet) or a reach whose
    measures failed (refuse_filing_with_failed_measures).

    WHY a second check after _make_features: 'processed' means "file it", and
    a row can reach 'processed' by other ways than a fresh run (a person
    resetting it, startup reclaim of an interrupted filing). Filing means done
    for good, so the step that files checks for itself.

    Not refused: a run whose features file is already filed (an earlier
    attempt moved part of the files -- filed_this_run), and a folder with
    nothing of the video in it (the archive step reports that itself).
    """
    folder = Path(results_dir) if results_dir else None
    if folder is None:
        return False
    if (folder / f"{video_id}_features.json").is_file():
        # An undecided pellet in the file about to be filed is asked first:
        # it names the open pellets, which is what a person has to act on,
        # whatever else is wrong with the run.
        if refuse_filing_with_undecided_pellet(db, video_id, folder):
            return True
        # Present is not enough: a re-run copies the filed generation down,
        # the old features file included, so "there is one" can mean an
        # earlier run's kinematics beside this run's outputs. It must be at
        # least as new as the stage outputs beside it and as the start of
        # this run (stale_features_reason).
        from mousereach.archive.core import stale_features_reason
        try:
            started = (db.get_video(video_id) or {}).get('processing_started_at')
        except Exception:
            started = None
        why = stale_features_reason(video_id, folder, started)
        if why is None:
            manifest = f"{video_id}_processing_manifest.json"
            have_manifest = (folder / manifest).is_file()
            if not have_manifest:
                # A manifest already in the FILED folder counts only when it
                # is this run's: not older than the features file about to be
                # filed (filed_manifest_is_this_runs). WHY the test: the filed
                # folder normally holds the PREVIOUS generation's manifest,
                # and a run whose own manifest was never written (a row put
                # to 'processed' some other way than _make_features) would
                # otherwise pass on it -- new outputs filed beside old
                # provenance, and the version scan reading the old versions.
                # The case it is kept for: an older filing step that moved the
                # manifest before the features file and stopped in between.
                have_manifest = filed_manifest_is_this_runs(video_id, folder)
            if have_manifest:
                return refuse_filing_with_failed_measures(db, video_id, folder)
            why = f"no {manifest} (the provenance of this run)"
        message = (f"{NO_KINEMATICS_REASON} ({why}; the archive step does not "
                   f"file a video whose kinematics were not made by this run)")
        db.mark_failed(video_id, message)
        db.log_step(video_id, 'archive', 'failed', message=message)
        logger.error(f"{video_id}: {message} -- held as failed, not filed")
        return True
    if not _has_files_of(folder, video_id):
        return False
    if _filed_by_this_run(db, video_id) is not None:
        return False
    message = (f"{NO_KINEMATICS_REASON} (no {video_id}_features.json in "
               f"{folder}; the archive step does not file a video without it)")
    db.mark_failed(video_id, message)
    db.log_step(video_id, 'archive', 'failed', message=message)
    logger.error(f"{video_id}: {message} -- held as failed, not filed")
    return True


def _reprocess_copy_set(source_dirs, pose_dir, video_id):
    """The files a reprocess stages locally, with the pose tree contributing
    ONLY pose artifacts.

    WHY: the pose tree can hold scattered analysis jsons from runs whose pose
    path pointed into it (pre-b742b58), and set-ordered copies let such an
    ALGO segments.json clobber the results dir's HUMAN one -- which
    re-segmented away a reviewer's hand-set cuts. Results jsons
    come from the results dir alone; the filter is skipped when the pose dir
    is the ONLY source (then its jsons are all we have).
    """
    out = []
    dirs = [Path(d) for d in source_dirs]
    filter_pose = len(dirs) > 1
    for d in dirs:
        # The NAME first, then the listing's own file flag. A cohort folder in
        # Analyzed holds tens of thousands of files, and Path.is_file() on every
        # entry was one network stat each: minutes of a re-run whose own work
        # takes seconds. DirEntry.is_file() costs no extra round trip
        # on Windows, and it is asked only of this video's few files. And the
        # folder is asked only for names that start with the video's id
        # (fsutil.entries_starting_with): the file server filters, the whole
        # folder is not read.
        for e in entries_starting_with(d, video_id):
            if not is_file_of_video(e.name, video_id) or not e.is_file():
                continue
            f = Path(e.path)
            if not f.stem.startswith(video_id):
                continue
            if filter_pose and d == Path(pose_dir) and "DLC" not in f.name:
                continue
            out.append(f)
    # The video itself, when no folder above supplied it. WHY: a
    # video re-posed while held in a review queue (mousereach-repose-videos)
    # has no filed results folder holding its mp4 -- its video sits beside the
    # newly staged pose in the posed folder and, parked, in the re-pose
    # queue. The filter above keeps only DLC files from the pose folder, so
    # the re-run ran without a video and the triage bundle it routed had none
    # for the reviewer to open. A video never clobbers anything, so taking it
    # from the pose folder (then the parked copy) is safe.
    name = f"{video_id}.mp4"
    if not any(f.name == name for f in out):
        candidates = [Path(pose_dir) / name]
        queue = getattr(Paths, "REPOSE_QUEUE", None)
        if queue:
            candidates.append(Path(queue) / "_parked" / video_id / name)
        for c in candidates:
            try:
                if c.is_file():
                    out.append(c)
                    break
            except OSError:
                continue
    return out


# Why a drain ended when nothing was left to do; also what the log says then.
REASON_NONE_READY = "no item was ready"


class BaseOrchestrator:
    """
    Shared infrastructure for all watcher orchestrator roles.

    Provides:
    - Polling loop (run, run_once)
    - Priority animal system
    - DB tracking and logging
    - Graceful shutdown
    """

    # Whether this role can actually re-run an archived video. Only the
    # processing role has a handler for the 'outdated' state; the DLC role's work
    # loop never selects it. Marking videos outdated on a node that cannot act on
    # them is not harmless bookkeeping -- the state syncs to the shared database, other
    # nodes adopt it in recovery, and the video ends up queued on a machine that
    # has no file for it. So the scan is gated on being able to finish the job.
    handles_reprocessing = False

    # How long to wait before trying to archive a video again, per consecutive
    # failure. Caps at an hour: long enough that a stuck video costs nothing,
    # short enough that fixing whatever blocked it takes effect the same session.
    _ARCHIVE_BACKOFF_SECONDS = (60, 300, 900, 3600)

    def _write_session_only_features(self, video_id: str, processing_dir: Path,
                                     dlc_path: Path) -> bool:
        """Write an Easy or Flat video's features file: its reaches and the
        session's attention, no kinematics or outcomes (FeatureExtractor.
        extract_session_only). True when written; a failure is logged as a
        failed step and the video still finishes -- the database then simply
        has no rows for it, as before this existed."""
        reach_path = Path(processing_dir) / f"{video_id}_reaches.json"
        if not reach_path.exists():
            return False
        self.db.log_step(video_id, 'feature_extraction', 'started')
        t0 = time.time()
        try:
            from mousereach.kinematics.core.feature_extractor import FeatureExtractor
            from mousereach.pipeline.manifest import record_kinematic_version
            extractor = FeatureExtractor()
            features = extractor.extract_session_only(dlc_path, reach_path)
            # Atomic (fsutil.write_json_atomic), as every other output this
            # module writes: written in place, a crash or a full disk part-way
            # left a truncated features file in Processing.
            from mousereach.pipeline.fsutil import write_json_atomic
            write_json_atomic(Path(processing_dir) / f"{video_id}_features.json",
                              with_session_flag(features.to_dict(), video_id), indent=2)
            if record_kinematic_version(video_id, processing_dir, extractor.VERSION,
                                            review_path=None) is False:
                # See _make_features: no provenance stamp, no filing.
                raise RuntimeError("the kinematic version could not be stamped "
                                   "on the provenance manifest")
            self.db.log_step(video_id, 'feature_extraction', 'completed',
                             message="session only (Easy/Flat): reaches and attention",
                             duration=time.time() - t0)
            logger.info(f"Session file written: {video_id} (Easy/Flat: reaches and attention)")
            return True
        except Exception as e:
            self.db.log_step(video_id, 'feature_extraction', 'failed', message=str(e),
                             duration=time.time() - t0)
            logger.warning(f"Session file failed for {video_id}: {e}")
            return False

    def _make_features(self, video_id: str, processing_dir: Path, dlc_path,
                       skip_outcomes: bool,
                       keep_filed_decisions: bool = False) -> Optional[str]:
        """Write the video's ``<stem>_features.json``: kinematics for a Pillar
        tray, the session file for Easy and Flat. Returns None when it was
        written, else the reason it was not (words for a person).

        Both roles call this (the processing server's _extract_features_and_finish
        and a GPU node's _run_local_pipeline), so the rule below is one rule.
        WHY it returns a reason instead of carrying on: filing means done for
        good, and the features file is what the database takes from the filed
        folder. A video whose kinematics failed, or whose reaches or outcomes
        file was missing so kinematics never ran, does not go on to 'processed'
        and get filed with no features file; the caller holds it instead
        (_hold_without_kinematics).

        ``keep_filed_decisions``: this run is a kinematics-only re-run of a
        filed video (filed_rerun_reuses_analysis). The extractor is handed the
        filed features file: every person's answer that applies now is
        applied, and every outcome and causal reach no person decides stays as
        filed (filed_decisions.settle_against_filed). It is never refused for
        a difference from the filed results (a person's
        answer is always applied; only an ALGORITHM never re-decides a filed
        video)."""
        processing_dir = Path(processing_dir)
        # Provenance is part of filing: a video is not filed without the
        # manifest of THIS run. One that could not be written was set aside
        # (_set_aside_stale_manifest), and a video filed without it is neither
        # current nor outdated to the version scan -- invisible to it.
        if not (processing_dir / f"{video_id}_processing_manifest.json").is_file():
            why = ("no provenance manifest of this run (it could not be written; "
                   "see the log); not filed without one")
            self.db.log_step(video_id, 'feature_extraction', 'failed', message=why)
            return why
        if skip_outcomes:
            if self._write_session_only_features(video_id, processing_dir, dlc_path):
                return None
            if not (processing_dir / f"{video_id}_reaches.json").exists():
                return "no reaches file, so the session file could not be written"
            return "the session file could not be written (see the log)"

        reach_path = processing_dir / f"{video_id}_reaches.json"
        outcome_path = processing_dir / f"{video_id}_pellet_outcomes.json"
        missing = [p.name for p in (reach_path, outcome_path) if not p.exists()]
        if missing:
            why = "missing " + ", ".join(missing)
            self.db.log_step(video_id, 'feature_extraction', 'failed', message=why)
            return why

        self.db.log_step(video_id, 'feature_extraction', 'started')
        step_start = time.time()
        try:
            from mousereach.kinematics.core.feature_extractor import RecutVoidedAnswers
        except Exception:
            # The import below fails the same way and is reported there.
            RecutVoidedAnswers = _NeverRaised
        try:
            from mousereach.kinematics.core.feature_extractor import FeatureExtractor
            from mousereach.review.causal_review_io import resolve_review_path
            extractor = FeatureExtractor()
            # Apply the reviewer's resolution if one exists (reprocess-after-
            # review path). Safe: None when unreviewed -> raw algo outcome.
            review_path = resolve_review_path(video_id, processing_dir)
            if review_path is not None:
                logger.info(f"Applying human review corrections: {review_path.name}")
            # Raises KinematicsProblem when a person's answers could not be
            # applied or a reach's measures failed: no features file is
            # written, and the except below returns the reason, so the video
            # is held (_hold_without_kinematics) instead of filed.
            keep = {}
            if keep_filed_decisions:
                keep = self._filed_decisions_to_keep(video_id)
            features = extractor.extract(dlc_path, reach_path, outcome_path,
                                         review_path=review_path, **keep)
            # Written to a temporary file and swapped in
            # (fsutil.write_json_atomic). WHY: written in place, a crash, a
            # full disk or a value that cannot be written as JSON left a
            # truncated features file in Processing -- or emptied the
            # previous one -- instead of the old file or the new one whole.
            from mousereach.pipeline.fsutil import write_json_atomic
            write_json_atomic(processing_dir / f"{video_id}_features.json",
                              with_session_flag(features.to_dict(), video_id), indent=2)

            # The manifest was composed before this ran, so it still says
            # kinematics never happened. Stamp the truth -- including WHICH
            # review was applied (content identity; the staleness scanner
            # reads it back).
            # And which ground-truth file the extractor actually applied, by
            # content (None: it applied none), so a file saved or changed after
            # filing re-runs these kinematics until they are made with it
            # (manifest.ground_truth_applied says why). The file the extractor
            # READ, not the one beside the run: the two differ whenever the
            # extractor's lookup missed the file beside the run, and stamping
            # the latter would certify ground truth that was never applied.
            from mousereach.pipeline.manifest import (
                record_kinematic_version, NOT_RESOLVED)
            # The review counts as applied only when the extractor says it
            # read every copy of it (FeatureExtractor.review_applied).
            if record_kinematic_version(video_id, processing_dir, extractor.VERSION,
                                        review_path=(review_path if getattr(
                                            extractor, "review_applied", False) else None),
                                        ground_truth_path=getattr(
                                            extractor, "applied_ground_truth", NOT_RESOLVED)) is False:
                # A filed manifest saying kinematics never ran is read by the
                # version scan as "unrecorded" and re-runs the video from
                # segmentation with every check. Held here instead, and tried
                # again (_hold_without_kinematics).
                raise RuntimeError("the kinematic version could not be stamped "
                                   "on the provenance manifest")

            feat_duration = time.time() - step_start
            # What a filed video's kinematics-only re-run wrote differently from
            # the filed results (a person's answer applied, or a filed decision
            # kept), in the processing log where a person can find it.
            _diff = list(getattr(extractor, "changes_from_filed", None) or [])
            self.db.log_step(video_id, 'feature_extraction', 'completed',
                             message=(f"segments={features.n_segments}"
                                      + (("; differs from the filed results: "
                                          + "; ".join(_diff))[:2000] if _diff else "")),
                             duration=feat_duration)
            logger.info(f"Feature extraction complete: {video_id} ({feat_duration:.1f}s)")
            # No database push here: a database integrator pulls features
            # files from the Analyzed tree (the tool stands alone).
            return None
        except RecutVoidedAnswers as voided:
            # A person's answers that stand after a re-cut but cannot be
            # applied (kept aside), on pellets nobody has answered on the new
            # cuts: asked again in triage, exactly as the
            # review gate routes them -- never filed with the algorithm's call,
            # never held as failed to be retried into the same refusal.
            self.db.log_step(video_id, 'feature_extraction', 'failed', message=str(voided),
                             duration=time.time() - step_start)
            if keep_filed_decisions:
                # A kinematics recalculation of a filed video never asks a
                # person anything: the reason goes
                # back, and the caller lets the filed results stand.
                return f"feature extraction refused ({voided})"
            from mousereach.watcher.review_gate import (AlreadyInQueueError,
                                                        route_recut_voided_to_triage)
            try:
                route_recut_voided_to_triage(
                    video_id, processing_dir, voided.segments, db=self.db,
                    mp4_path=processing_dir / f"{video_id}.mp4")
            except AlreadyInQueueError as refused:
                self._note_route_refused(video_id, refused, analysed=True)
            except Exception as e:
                # Not routed: held as failed (the caller), never filed.
                return f"feature extraction refused ({voided}); routing to triage failed: {e}"
            return RoutedToReview(str(voided))
        except Exception as e:
            self.db.log_step(video_id, 'feature_extraction', 'failed', message=str(e),
                             duration=time.time() - step_start)
            logger.warning(f"Feature extraction failed for {video_id}: {e}")
            return f"feature extraction failed: {e}"

    @staticmethod
    def _filed_decisions_to_keep(video_id: str) -> dict:
        """The extractor arguments that make a kinematics-only re-run keep the
        filed decisions no person's answer changes: the filed features file
        (filed_decisions.settle_against_filed). Empty when the video has no
        filed features file now (its filed results were moved aside, e.g. by
        a re-pose): then there is nothing filed to keep."""
        from mousereach.archive.core import get_archive_destination
        from mousereach.kinematics.core.filed_decisions import owed_human_layers
        filed_dir = Path(get_archive_destination(video_id))
        filed = filed_dir / f"{video_id}_features.json"
        if not filed.is_file():
            logger.warning(f"{video_id}: kinematics-only re-run, but no filed features "
                           f"file in {filed_dir}; nothing filed to keep")
            return {}
        # Read for the log line only: every person's answer is applied, newer
        # than the filed run or not (filed_decisions.settle_against_filed).
        newer = owed_human_layers(video_id, filed_dir)
        logger.info(f"{video_id}: kinematics-only re-run: every person's answer is "
                    f"applied, everything else stays as filed (answers newer than the "
                    f"filed run: {', '.join(sorted(newer)) or 'none'})")
        return {"keep_filed": filed}

    def _apply_answers_before_filing(self, video_id: str, folder) -> bool:
        """The archive step's last check before it files: is every person's
        answer for this video IN the features file about to be filed
        (kinematics/core/answers_applied.py)? True: file it. When one is
        missing, the features file is made again here, with the answer
        applied, and checked again -- filing never completes while an answer
        is missing, and nobody is asked anything. False (the row says why)
        only when the features file could not be made again, or still lacks
        the answer after that; the video is not filed then.

        WHY here: answers
        can arrive between the kinematics step and filing, a ground-truth file
        can sit where the kinematics step did not look, and a run can have
        applied an answer to the wrong pellet under an older rule. The
        kinematics step's own lookups cannot vouch for any of that; a check of
        the file that is about to be filed can."""
        try:
            row = self.db.get_video(video_id) or {}
        except Exception:
            row = {}
        # A kinematics-only re-run of a filed video is made, and checked, by
        # the re-cut rule the video was filed by (answers_applied: rule).
        keep = bool(last_filed_at(row)) and (row.get('reprocess_scope') == 'kinematics')
        rule = "filed" if keep else "current"
        try:
            from mousereach.kinematics.core.answers_applied import unapplied_answers
            missing = unapplied_answers(video_id, folder, rule=rule)
        except Exception as e:
            missing = [f"the check could not run ({e})"]
        if not missing:
            return True
        logger.warning(f"{video_id}: not filed yet: the features file lacks a person's "
                       f"answer ({'; '.join(missing)[:500]}) -- making it again with "
                       f"the answer applied")
        self.db.log_step(video_id, 'archive', 'started',
                         message=("a person's answer is not in the features file; "
                                  "applying it before filing: " + "; ".join(missing))[:2000])
        from mousereach.watcher.locate import resolve_pose_input
        pose = resolve_pose_input(None, video_id, folder)
        if pose is None:
            why = "no pose file beside the results, so the answer could not be applied"
        else:
            why = self._make_features(video_id, Path(folder), pose, False,
                                      keep_filed_decisions=keep)
            if isinstance(why, RoutedToReview):
                return False        # a new run's voided answer, asked again in triage
            if not why:
                try:
                    from mousereach.kinematics.core.answers_applied import unapplied_answers
                    still = unapplied_answers(video_id, folder, rule=rule)
                except Exception as e:
                    still = [f"the check could not run ({e})"]
                if not still:
                    logger.info(f"{video_id}: the person's answer is applied; filing")
                    return True
                why = "still not in the features file after making it again: " + "; ".join(still)
        self._hold_without_kinematics(
            video_id, f"a person's answer could not be applied before filing ({why})")
        return False

    def _hold_without_kinematics(self, video_id: str, why: str) -> None:
        """Mark a video failed because it has no features file, so it is not
        filed. Its files stay in Processing; on the processing server the
        failed-video retry (_failed_retry_due) runs it again later, and after
        the last retry it stays failed, listed by mousereach-watch-status with
        this reason, for a person."""
        message = f"{NO_KINEMATICS_REASON} ({why})"
        self.db.mark_failed(video_id, message)
        self.db.log_step(video_id, 'pipeline', 'failed', message=message)
        logger.error(f"{video_id}: {message} -- held as failed, not filed")

    def _hold_for_failed_assignment(self, video_id: str, processing_dir: Path,
                                    why: str) -> None:
        """Reach assignment (which reach caused each touched pellet) did not
        run: hold the video for a person at this step.

        The assignment file is replaced by one that names no causal reach and
        says why (review_gate.ASSIGNMENT_FAILED_KEY). Every reader then sees
        each touched pellet without a causal reach -- the gate holds the video
        in TRIAGE with a reason saying the reach assignment could not run, the
        triage review tool asks a person for the causal reach of exactly those
        pellets, and the return scan releases the video once they are answered.
        A pellet nobody touched needs no causal reach and is not asked about.
        WHY: a failed assignment writing no file would silently switch
        off the gate's "touched pellet with no credited reach" hold, so the
        video could be filed with no causal reach anywhere. An earlier
        generation's file is replaced too: it describes outcomes this run
        recomputed."""
        from mousereach.watcher.review_gate import ASSIGNMENT_FAILED_KEY
        self.db.log_step(video_id, 'assignment', 'failed', message=why)
        out = Path(processing_dir) / f"{video_id}_reach_assignments.json"
        doc = {
            "video_id": video_id,
            "reaches": [],
            ASSIGNMENT_FAILED_KEY: why,
            "note": ("Reach assignment could not run on this video, so no reach "
                     "is credited here; a person chooses the causal reach of "
                     "each touched pellet in triage."),
        }
        try:
            with open(out, 'w') as f:
                json.dump(doc, f, indent=2)
        except OSError as e:
            # Without the file the gate cannot see the problem: fail the video
            # rather than let it pass with no causal reach.
            self.db.mark_failed(video_id, f"reach assignment failed ({why}) and its "
                                          f"placeholder could not be written ({e})")
            raise
        logger.warning(f"Assignment (algo-4) failed for {video_id}: {why} -- every "
                       f"touched pellet goes to a person in triage")

    def _run_quality_triage(self, video_id: str, processing_dir: Path, dlc_path,
                            triage_video) -> str:
        """Run the unified quality triage (pipeline.triage.triage_video) and
        return the verdict the review gate is given.

        It FAILS CLOSED. When triage_video raises, the verdict is
        review_gate.QC_TRIAGE_FAILED, which the gate treats like a failed
        quality check: the video is held in the deep-review queue for a person,
        with the routed reason saying the quality triage could not run.
        WHY: the verdict must not stay 'auto_approved' when triage raises, or a
        crash in the checks would let the video through the gate unchecked and be
        filed. (Easy and Flat trays are never held -- the gate's rule -- so for
        them this changes nothing.)

        Any ``<stem>_triage.json`` from an earlier run is removed first, so a
        crash can never leave an old verdict sitting beside new outputs.

        The verdict is stamped into the three stage files by replacing each in
        one step (fsutil.write_json_atomic), never by rewriting it in place.
        WHY: opening a stage output for writing empties it first, so a crash
        mid-stamp left a cut-off segmentation, reach or outcome file -- the
        video's actual results. Temporary files a crash left from an earlier
        stamp are removed first; this step is the only writer of these files
        while it runs."""
        from mousereach.pipeline.fsutil import remove_leftover_temps, write_json_atomic
        from mousereach.watcher.review_gate import QC_TRIAGE_FAILED
        processing_dir = Path(processing_dir)
        stage_suffixes = ['_segments.json', '_reaches.json', '_pellet_outcomes.json']
        for suffix in stage_suffixes:
            remove_leftover_temps(processing_dir / f"{video_id}{suffix}")
        old = processing_dir / f"{video_id}_triage.json"
        try:
            old.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"{video_id}: could not remove the earlier {old.name} "
                           f"({e}); it is replaced if this triage runs")
        try:
            triage_result = triage_video(
                video_id=video_id,
                processing_dir=processing_dir,
                h5_path=dlc_path,
            )
            for suffix in stage_suffixes:
                json_path = processing_dir / f"{video_id}{suffix}"
                if json_path.exists():
                    try:
                        with open(json_path) as f:
                            data = json.load(f)
                        data['validation_status'] = triage_result.verdict
                        data['triage_reason'] = (
                            '; '.join(f.description for f in triage_result.flags if f.severity == 'critical')
                            if triage_result.verdict == 'needs_review'
                            else 'Unified triage: all checks passed'
                        )
                        write_json_atomic(json_path, data, indent=2)
                    except Exception as err:
                        logger.warning('%s: could not write the triage verdict into %s: %s', video_id, json_path, err)
            triage_result.save(processing_dir / f"{video_id}_triage.json")
            from mousereach.pipeline.pose_check import POSE_UNUSABLE
            pose_flags = [f.description for f in triage_result.flags
                          if f.category == POSE_UNUSABLE]
            if pose_flags and not self._new_pose_requestable(video_id, dlc_path):
                # Not a case the round trip may re-pose (_new_pose_requestable):
                # a video not filed is started completely over from a new cut
                # of its recording (restart_from_recrop), never held for a person -- no review fixes a pose.
                if self._restart_from_recrop(
                        video_id, f"{RESTART_POSE_UNUSABLE}: {'; '.join(pose_flags)}"):
                    return QC_RESTARTED
                # A filed video's own-model pose: the verdict stands as
                # before, so the gate holds the video for a person.
                logger.warning(f"Triage: {video_id} -> the pose is unusable "
                               f"({'; '.join(pose_flags)}); no new pose can be "
                               f"requested by the watcher for it, so it is held "
                               f"as before")
                pose_flags = []
            if pose_flags:
                from mousereach.watcher.review_gate import QC_POSE_UNUSABLE
                self._pose_unusable_reason = getattr(self, "_pose_unusable_reason", {})
                self._pose_unusable_reason[video_id] = "; ".join(pose_flags)
                logger.warning(f"Triage: {video_id} -> the pose is unusable "
                               f"({'; '.join(pose_flags)}); not a review question")
                return QC_POSE_UNUSABLE
            # A step output missing or unreadable: no person can supply it,
            # so the video is started completely over. A boundary count or an uncertain
            # outcome is NOT this: a person answers those, and they hold the
            # video in review as before.
            from mousereach.watcher.restart_from_recrop import is_output_missing_finding
            missing = [f.description for f in triage_result.flags
                       if f.severity == 'critical' and is_output_missing_finding(f.description)]
            if missing and self._restart_from_recrop(
                    video_id, f"{RESTART_OUTPUT_MISSING}: {'; '.join(missing)}"):
                return QC_RESTARTED
            logger.info(
                f"Triage: {video_id} -> {triage_result.verdict} "
                f"({triage_result.n_critical} critical, {triage_result.n_warnings} warnings)"
            )
            return triage_result.verdict
        except Exception as e:
            self.db.log_step(video_id, 'triage', 'failed', message=str(e))
            logger.error(f"Unified triage failed for {video_id}: {e} -- the review "
                         f"gate holds the video for a person")
            return QC_TRIAGE_FAILED

    def _note_archive_failure(self, video_id: str) -> int:
        """Record a failed archive attempt and return the delay before the next."""
        if not hasattr(self, "_archive_backoff"):
            self._archive_backoff = {}
        n, _ = self._archive_backoff.get(video_id, (0, 0.0))
        n += 1
        delay = self._ARCHIVE_BACKOFF_SECONDS[
            min(n - 1, len(self._ARCHIVE_BACKOFF_SECONDS) - 1)]
        self._archive_backoff[video_id] = (n, time.time() + delay)
        return delay

    def _clear_archive_backoff(self, video_id: str) -> None:
        """Forget a video's failure history once it archives."""
        getattr(self, "_archive_backoff", {}).pop(video_id, None)

    # How long a video whose route into a review queue was refused waits
    # before the pipeline runs it again (_note_route_refused).
    ROUTE_REFUSED_WAIT_S = 1800

    def _note_route_refused(self, video_id: str, err, analysed: bool = False) -> None:
        """A route into a review queue was refused before anything moved
        (review_gate.AlreadyInQueueError): another program held the video's
        claim, a queue folder of the video could not be cleared (it is
        deleted when a current copy is verified, otherwise kept in place and
        listed; a file in it may be open in a review window), or the queue already holds the video's
        live bundle. The video stays 'processing' with its files where they
        are, and is run again after ROUTE_REFUSED_WAIT_S.

        WHY not mark_failed: these are passing conditions of the shared
        folders, not a result about the video. mark_failed counts towards
        max_retries, so a review window left open over a weekend would use up
        the video's retries and leave it failed for good. The refusal itself
        is listed for a person in the attention panel (review_routing.
        note_folder_in_the_way) and recorded in the video's processing log.
        WHY wait: running the pipeline again at once could only meet the same
        refusal, and would take the pipeline step every cycle.

        ``analysed`` True: the refusal came after every analysis stage had
        run (at the review gate, or the hand-score check after it). The next
        run then reuses those stage outputs (_reuse_after_refusal) and only
        repeats the checks and the route. WHY: a refusal because the queue
        holds the video's live bundle lasts until that bundle's review is
        finished and it returns (or a leftover folder kept for a person is
        deleted from the Review Queues tab);
        re-segmenting every half hour for that long re-did the same work
        each time. A refusal of the route after a FAILED segmentation is not
        ``analysed``: the next run must segment again to route again.
        The list is in memory: after a watcher restart the video simply runs
        in full once (as a video held for its hand scores does)."""
        if not hasattr(self, "_route_refusals"):
            self._route_refusals = {}
        if not hasattr(self, "_refused_after_analysis"):
            self._refused_after_analysis = set()
        if analysed:
            self._refused_after_analysis.add(video_id)
        else:
            self._refused_after_analysis.discard(video_id)
        self._route_refusals[video_id] = time.time() + self.ROUTE_REFUSED_WAIT_S
        logger.warning(f"{video_id}: not routed to a review queue ({err}); left in "
                       f"Processing, run again in "
                       f"{self.ROUTE_REFUSED_WAIT_S // 60} minutes")
        try:
            self.db.log_step(video_id, 'review_gate', 'refused', message=str(err))
        except Exception as e:
            logger.debug(f"{video_id}: could not log the refused route: {e}")

    POSE_UNUSABLE_PREFIX = "pose unusable"
    # (restart_from_recrop.POSE_UNUSABLE is the same words, on purpose: a
    # restarted video's mark_reason starts "restart from re-crop: pose
    # unusable: ...", never with this prefix, so the pose-attention list,
    # which reads this prefix, does not list it as waiting for a pose.)

    def _pose_check_before_segmentation(self, video_id: str, pose_path,
                                        row: Optional[dict] = None) -> bool:
        """The one 'is this pose usable?' test (pipeline/pose_check.py), run
        before segmentation on every tray and every run. True: go on. False:
        the pose is unusable and the video was sent for a new pose
        (_pose_is_unusable); the caller stops this run. An unusable pose the
        watcher may not send for a new pose by itself goes on as before (see
        _pose_is_unusable). A pose that cannot even be opened is left to the
        existing 'could not run' handling."""
        from mousereach.pipeline.pose_check import check_pose
        usable, why = check_pose(pose_path, video_id)
        if usable is False:
            return self._pose_is_unusable(video_id, why, pose_path) != 'needs_pose'
        if usable and str((row or {}).get('mark_reason') or '').startswith(
                self.POSE_UNUSABLE_PREFIX):
            # A new pose arrived and is usable: the video no longer waits.
            try:
                self.db.set_fields(video_id, mark_reason=None)
            except Exception as e:
                logger.debug(f"{video_id}: could not clear its pose note: {e}")
            self._write_pose_attention()
        return True

    def _new_pose_requestable(self, video_id: str, pose_path) -> bool:
        """True when the watcher may send this video for a new pose by itself:
        the video is filed (its video is in Analyzed) AND the unusable pose is
        not from the declared (current) model. The existing re-pose round trip
        (watcher/repose.py) then asks a GPU node for a pose from the declared
        model -- a different file -- and adopts it when it arrives. Never
        raises (False on any doubt).

        Every other case is left exactly as it
        was (the video goes on and is held where it fails, as before):
          * a filed video whose unusable pose IS the current model's own: the
            round trip would find this same pose in the archive and never
            write a request, and a new pose from the same model may be the
            same pose;
          * a video not filed yet: there is no way built for a GPU node to
            reach its video for a new pose;
          * how many unusable poses before a video is listed red.
        WHY left as before and not failed or listed: what should happen then
        is for the lab to decide; deciding it here would be guessing."""
        try:
            from mousereach.watcher import repose
            row = self.db.get_video(video_id) or {}
            if not (last_filed_at(row) and repose.archived_video(video_id) is not None):
                return False
            declared = repose.declared_scorer()
            scorer = repose.scorer_of(Path(pose_path)) if pose_path else ""
            return bool(declared and scorer and scorer != declared)
        except Exception as e:
            logger.debug(f"{video_id}: could not tell whether a new pose can be "
                         f"requested: {e}")
            return False

    def _restart_from_recrop(self, video_id: str, error: str) -> bool:
        """Start ``video_id`` completely over from a new cut of its
        multi-animal recording (watcher/restart_from_recrop.py: the rule,
        what is deleted and what never is, and the three red listings).
        True when the video was handled -- restarted, or listed red -- and the
        current run must stop. False only for a FILED video (filed is final:
        it is never started over automatically) or when this machine has no
        shared folders to do it with; the caller then goes on as before.
        Never raises."""
        from mousereach.watcher import restart_from_recrop as rr
        try:
            row = self.db.get_video(video_id) or {}
        except Exception as e:
            logger.warning(f"{video_id}: could not read its row ({e}); not restarted")
            return False
        nas = getattr(Paths, "NAS_ROOT", None)
        proc_dir = getattr(self, "processing_dir", None)
        release = getattr(self, "_release_claim", None)
        # Only the processing server restarts (it holds the posed claim and
        # runs the re-posed video afterwards); elsewhere: as before.
        if last_filed_at(row) or not nas or not proc_dir or release is None:
            return False
        try:
            p = rr.plan(video_id, error, nas_root=nas, db=self.db)
        except Exception as e:
            logger.error(f"{video_id}: could not plan its restart ({e}); not restarted")
            return False
        if p["decision"] != "restart":
            self._restart_listed_red(video_id, p["says"], error)
            return True
        try:
            from mousereach.watcher import repose
            qdir = repose.repose_queue_dir()
            if not qdir:
                logger.warning(f"{video_id}: no shared re-pose queue configured; not restarted")
                return False
            staging = getattr(self, "staging_dir", None)
            deleted = []
            for f in rr.machine_files(video_id, [proc_dir, staging]):
                try:
                    f.unlink()
                    deleted.append(f.name)
                except OSError as e:
                    logger.warning(f"{video_id}: could not delete {f} ({e})")
            try:
                release(video_id)
            except Exception:
                pass
            try:
                mp4 = rr.cut_single(p["collage"], video_id, Path(proc_dir))
            except rr.RecordingUnreadable as e:
                says = (f"{video_id}: {rr.RECORDING_PROBLEM_PREFIX} -- its multi-animal "
                        f"recording {p['collage'].name} cannot be read ({e}). A new cut "
                        f"cannot fix this; the recording needs a person.")
                rr.append_history(nas, video_id, error, "recording_problem")
                self._restart_listed_red(video_id, says, error)
                return True
            parked = Path(qdir) / "_parked" / video_id
            parked.mkdir(parents=True, exist_ok=True)
            if not safe_copy(mp4, parked / mp4.name, verify=True):
                raise OSError(f"could not copy the new cut to {parked}")
            declared = repose.declared_scorer()
            repose.write_json_atomic(repose.queue_path(video_id, qdir), {
                "video_id": video_id, "declared_scorer": declared,
                "video_rel": repose._relative_to_root(parked / mp4.name),
                "video_path": str(parked / mp4.name),
                "requested_by": self.hostname,
                "requested_at": datetime.now().isoformat(),
                "reason": f"{rr.RESTART_PREFIX}: {error}"})
            rr.append_history(nas, video_id, error, "restarted")
            note = f"{rr.RESTART_PREFIX}: {error}"
            self.db.set_fields(video_id, reprocess_scope='full', mark_reason=note,
                               dlc_output_path='')
            self.db.force_state(video_id, 'outdated', reason=f"{note}; cut again from "
                                f"{p['collage'].name}, a new pose is requested")
            self.db.log_step(video_id, 'restart', 'started',
                             message=f"{note}; deleted {len(deleted)} machine file(s): "
                                     f"{', '.join(sorted(deleted))}")
            logger.warning(f"{video_id}: {note} -- deleted {len(deleted)} machine "
                           f"file(s), cut again from {p['collage'].name}, pose requested "
                           f"(restart {p['same_error_run'] + 1} with this error)")
            return True
        except Exception as e:
            logger.error(f"{video_id}: restart from a new cut failed ({e}); listed for a person")
            self._restart_listed_red(video_id, f"{video_id}: the restart from a new cut "
                                     f"failed ({e}); see the watcher log", error)
            return True

    def _restart_listed_red(self, video_id: str, says: str, error: str) -> None:
        """List ``video_id`` red (<NAS>/attention/<host>_restart_stopped.json)
        and mark it failed with no retries left, so the failed-video retry
        does not run it into the same stop again. Never raises."""
        from mousereach.watcher import restart_from_recrop as rr
        from mousereach.watcher.attention import note_video
        try:
            note_video(Paths.NAS_ROOT, self.hostname, rr.ATTENTION_KIND, video_id, says)
        except Exception as e:
            logger.warning(f"{video_id}: could not list it for a person ({e})")
        try:
            self.db.mark_failed(video_id, says)
            self.db.set_fields(video_id, error_count=int(
                getattr(getattr(self, "config", None), "max_retries", 3) or 3))
        except Exception as e:
            logger.warning(f"{video_id}: could not mark it failed ({e})")
        logger.error(says)

    def _pose_is_unusable(self, video_id: str, why: str, pose_path=None) -> str:
        """The video's pose cannot be used by the steps (pipeline/pose_check.py
        says what that means). ``pose_path``: the pose that was judged.
        Returns what was done:

          * 'needs_pose': a case the watcher may send for a new pose by itself
            (_new_pose_requestable: filed, and the pose is not the current
            model's). It is marked for a new pose -- state 'outdated' with
            reprocess_scope 'full' -- never sent to a review queue (nothing a
            person does in the review window fixes a pose); the reason goes
            into its row (mark_reason 'pose unusable: ...') and it is listed
            as waiting for a pose (grey) in this machine's attention file
            <NAS root>/attention/<host>_waiting_for_pose.json;
          * 'as_before': any other case. Only the finding is recorded (the
            processing log); the video goes on exactly as it did before this
            check existed (_new_pose_requestable says why)."""
        try:
            self.db.log_step(video_id, 'pose_check', 'failed', message=why)
        except Exception as e:
            logger.debug(f"{video_id}: could not log the pose check: {e}")
        if not self._new_pose_requestable(video_id, pose_path):
            if self._restart_from_recrop(video_id, f"{RESTART_POSE_UNUSABLE}: {why}"):
                return 'needs_pose'     # started over (or listed red); this run stops
            logger.warning(f"{video_id}: the pose is unusable ({why}); the watcher may "
                           f"not request a new pose for it by itself, so it goes on "
                           f"as before")
            return 'as_before'
        note = f"{self.POSE_UNUSABLE_PREFIX}: {why}"
        try:
            self.db.set_fields(video_id, reprocess_scope='full', mark_reason=note)
            self.db.force_state(video_id, 'outdated',
                                reason=f"{note}; a new pose is requested")
        except Exception as e:
            logger.warning(f"{video_id}: could not mark it for a new pose ({e}); it "
                           f"goes on as before")
            return 'as_before'
        logger.warning(f"{video_id}: {note} -- not sent to a review queue; marked "
                       f"for a new pose from the current model")
        self._write_pose_attention()
        return 'needs_pose'

    def _write_pose_attention(self) -> None:
        """Rewrite <NAS root>/attention/<host>_waiting_for_pose.json from the
        database: every 'outdated' row whose note says its pose is unusable
        (a re-pose request for it is published and its new pose is adopted by
        itself -- grey, nothing to do). Never raises."""
        try:
            if not Paths.NAS_ROOT:
                return
            from mousereach.watcher.review_routing import attention_dir
            d = attention_dir()
            if d is None:
                return
            items = []
            for v in self.db.get_videos_in_state('outdated'):
                reason = str(v.get('mark_reason') or '')
                if not reason.startswith(self.POSE_UNUSABLE_PREFIX):
                    continue
                vid = v['video_id']
                items.append({
                    "kind": "waiting_for_pose",
                    "needs_person": False,
                    "video_id": vid,
                    "says": (f"{vid}: {reason}. It is not sent to a review queue (no "
                             f"review fixes a pose); a pose from the current model is "
                             f"requested from the GPU PCs and used when it arrives -- "
                             f"nothing to do."),
                })
            target = d / f"{self.hostname}_waiting_for_pose.json"
            if not items and not target.exists():
                return
            from mousereach.pipeline.fsutil import write_json_atomic
            d.mkdir(parents=True, exist_ok=True)
            write_json_atomic(target, {"written_by": self.hostname, "items": items},
                              indent=1)
        except Exception as e:
            logger.warning(f"Could not write the waiting-for-pose list: {e}")

    def _route_refused_waiting(self, video_id: str) -> bool:
        """True while a video whose route was refused waits to run again."""
        until = getattr(self, "_route_refusals", {}).get(video_id)
        return until is not None and time.time() < until

    def _held_for_refused_route(self, video_id: str) -> bool:
        """True for a video left in 'processing' because its route into a
        review queue was refused (_note_route_refused), from the refusal until
        the pipeline next starts on it (_forget_route_refusal) -- including
        once its wait is over and it is due again.

        WHY its own question, like _held_for_hand_scores: such a video is
        analysed already and only waits for the queue folder to be dealt
        with. A refusal can last a weekend (a file in an old queue folder
        held open by a review window) or until the queue's live bundle of the
        video is reviewed and returns, or a person deletes a leftover folder
        listed under 'Folders left for a person' in the Review Queues tab. Counted against
        max_local_pending, two such videos with the default limit stopped all
        intake on this machine for as long as they waited."""
        return video_id in getattr(self, "_route_refusals", {})

    def _forget_route_refusal(self, video_id: str) -> bool:
        """The pipeline starts on the video again: it is work, not a wait.
        If the route is refused once more, _note_route_refused records it
        again. Returns True when the refusal came after every analysis stage
        had run, so this run may reuse their outputs (_note_route_refused)."""
        getattr(self, "_route_refusals", {}).pop(video_id, None)
        analysed = getattr(self, "_refused_after_analysis", set())
        was = video_id in analysed
        analysed.discard(video_id)
        return was

    # How long a failed video waits before it is run again the first time. An
    # hour: long enough for whatever locked a file or dropped a share to
    # clear, short enough that a video is not held past the day it was
    # recorded. Each later try waits twice as long as the one before, at most
    # db.RETRY_WAIT_CAP_S (db.retry_wait_seconds says why). Not a setting.
    RETRY_FAILED_AFTER_S = 3600

    def _failed_wait_over(self, row: dict, now: Optional[datetime] = None) -> bool:
        """True when a failed row's wait before its next automatic try is
        over: last_error_at is at least db.retry_wait_seconds(error_count)
        ago. A row with no last_error_at has nothing to wait for. Raises on
        a time it cannot read (the callers treat that as "not due")."""
        from mousereach.watcher.db import retry_wait_seconds
        last = row.get('last_error_at')
        if not last:
            return True
        when = datetime.fromisoformat(str(last))
        wait = retry_wait_seconds(row.get('error_count'), self.RETRY_FAILED_AFTER_S)
        return ((now or datetime.now()) - when).total_seconds() >= wait

    def _already_failed(self, video_id: str) -> bool:
        """True when this row is already recorded failed.

        A handler that marks a video failed and then re-raises would have it
        marked a SECOND time by the dispatch guard, and mark_failed increments
        error_count -- so two real attempts spent a budget of three, and the
        re-pose consumer held a request as 'failed too often' one attempt
        early. The retry budget has to count attempts, not calls.
        """
        try:
            row = self.db.get_video(video_id)
        except Exception:
            return False
        return bool(row) and row.get("state") == "failed"

    def _archive_backoff_active(self, video_id: str) -> bool:
        """True while this video is waiting out a previous archive failure."""
        if not hasattr(self, "_archive_backoff"):
            self._archive_backoff = {}
            return False
        entry = self._archive_backoff.get(video_id)
        return bool(entry) and time.time() < entry[1]

    def _waiting_for_hand_scores(self, video_id: str) -> bool:
        """True while this video is held for its hand scores and neither the
        scores file nor its manifest has changed since it was checked
        (hand_scores.scores_pair_stamp) -- and, for a check that could not
        run, its retry time has not come: running it again could only give the
        same answer, and an analysed video in 'processing' would otherwise be
        picked by the pipeline step every cycle (watcher/hand_scores.py)."""
        w = getattr(self, "_score_waits", {}).get(video_id)
        if not w:
            return False
        # A check that could not run is tried again every
        # HAND_SCORE_ERROR_RETRY_S even with no change (that constant says why).
        if w.get("error") and time.time() >= w.get("retry_at", 0):
            return False
        from mousereach.watcher import hand_scores
        return w.get("stamp") == hand_scores.scores_pair_stamp()

    def _held_for_hand_scores(self, video_id: str) -> bool:
        """True for a video this watcher holds for its hand scores (waiting
        for the sheet's import, or a check that could not run), whether or not
        the scores file has changed since.

        WHY its own question: such a video is analysed already and sits in
        'processing' only to wait. It must not count against
        max_local_pending, the limit on videos taken in for analysis -- a
        night's waiting videos would otherwise fill the limit and stop all
        intake until the next sheet import."""
        return video_id in getattr(self, "_score_waits", {})

    def _write_score_attention(self) -> None:
        """Rewrite this machine's list of videos waiting for hand scores.

        Written whenever hand scores are configured, and ALSO when the
        settings cannot be read, a video is held, or this machine's list
        already exists (to empty it): the held videos' red
        "check could not run" items are the only place a person sees that an
        unreadable settings file is holding them. Never raises (it is called
        from the precheck's own error handling)."""
        from mousereach.watcher import hand_scores
        if not Paths.NAS_ROOT:
            return
        waits = getattr(self, "_score_waits", {})
        try:
            configured = bool(hand_scores.settings().get("path"))
        except Exception:
            configured = True           # unreadable: say so, never go quiet
        # Also when a list is already there: the last hold of a lab with no
        # scores file configured (held only while its settings could not be
        # read) must clear its red item, not leave it on the dashboard.
        try:
            listed = (Path(Paths.NAS_ROOT) / "attention"
                      / f"{self.hostname}_hand_scores.json").exists()
        except OSError:
            listed = True
        if configured or waits or listed:
            hand_scores.write_attention(Paths.NAS_ROOT, self.hostname, waits)

    def _hand_score_precheck(self, video_id: str, folder: Path) -> bool:
        """Compare an analysed video with its session's hand scores, after
        the quality check and BEFORE the review gate (watcher/hand_scores.py
        says why and what each answer means). True: go on to the gate.
        False: hold the video where it is -- in 'processing', its files in
        ``folder`` -- and stop this run before the gate.

        WHY here and not before filing: checked at
        filing, a video with a triage question went to the queue, was
        answered, came back, and only then met the hand score; a
        disagreement then sent it to the queue a second time. Checked before
        the gate, every question about a video reaches a person in ONE visit.
        Not inside review_gate.evaluate_gate: that is pure (no reading of
        outside files) and is also used by the batch tools.

        - A pellet disagrees: it is flagged "bench disagreement: ..." and the
          run goes on to the gate, which sends the video to triage once,
          with every open question. A reason the pipeline had already
          flagged the pellet for is kept after it, "(also: ...)".
        - No hand scores yet in a required project: held, listed (grey) in
          the attention file, logged once as a 'hand_score_check' step, and
          not picked again until the scores file or its manifest changes.
          Once the cohort's sheet has been imported after the video entered
          processing with still no scores, the scores are MISSING: still
          held, now listed in red as a defect for a person (the sheet row or
          its matching to the video must be fixed), never filed uncompared.
        - The check cannot run: held, listed in red as needing a person. A
          video never goes past this point unchecked because a check failed.
        Every time the sheet was read, its scores are kept in the outcomes
        file (hand_scores.record) for the review window."""
        from mousereach.watcher import hand_scores
        if not hasattr(self, "_score_waits"):
            self._score_waits = {}
        prev = self._score_waits.get(video_id) or {}
        # Taken BEFORE the check: a scores file or manifest replaced while it
        # runs gives a new stamp, so the video is checked again (both files,
        # hand_scores.scores_pair_stamp says why).
        stamp = hand_scores.scores_pair_stamp()
        try:
            try:
                v = hand_scores.check(video_id, folder)
            except hand_scores.PelletNumbersUnknown as e:
                return self._route_pellet_numbers_unknown(video_id, folder, e, prev)
            if v.status == hand_scores.WAITING:
                row = self.db.get_video(video_id) or {}
                # The ready time MUST be a column this program writes itself
                # (datetime.now().isoformat(): local time, no zone), the same
                # clock as the scores file's import times. Never created_at or
                # any other column SQLite fills with CURRENT_TIMESTAMP: that is
                # UTC, also with no zone, and two zone-less times in different
                # zones compare wrong by the UTC offset without any error.
                # processing_started_at, not
                # processing_completed_at: a held video is never 'processed'.
                # The first wait's time is kept, so a re-run of the pipeline
                # cannot move it later.
                ready = (prev.get("ready_since") or row.get("processing_started_at")
                         or datetime.now().isoformat())
                # Held either way: a required project's sessions are all
                # scored by hand before their videos enter the pipeline, so a
                # video is never filed without the comparison. Until the
                # cohort's sheet has been imported after the video was ready,
                # it only WAITS (grey). After that import, scores that are
                # still not there are MISSING -- the sheet row is absent or
                # misnamed, or the import did not match it to this video: a
                # defect for a person to fix, listed in red. WHY not "never
                # scored, so file it": that could not be told from a row the
                # import failed to match, and the video was then filed
                # uncompared and never compared again.
                missing = hand_scores.scores_never_came(v, ready)
                # Missing because NO sheet exists for the cohort (never
                # imported, and an import of every sheet found none by that
                # name) is a different defect from a sheet without the row,
                # and has a different fix: telling a person to correct a row
                # in a sheet that does not exist sends them looking for
                # nothing, and the hold never clears.
                no_sheet = bool(missing) and hand_scores.no_sheet_for_cohort(v)
                if missing and no_sheet and not prev.get("no_sheet"):
                    logger.warning(f"Holding {video_id} before triage and kinematics: no "
                                   f"tracking sheet was found for cohort {v.cohort_id} in "
                                   f"an import of every sheet, so its hand scores cannot "
                                   f"be found; a person must add the cohort's sheet, or "
                                   f"correct the cohort name in the sheet's or the video's "
                                   f"name")
                    self.db.log_step(
                        video_id, 'hand_score_check', 'missing',
                        message=(f"held: no tracking sheet found for cohort "
                                 f"{v.cohort_id}, so no hand scores for this session"))
                elif missing and not no_sheet and (not prev.get("missing")
                                                   or prev.get("no_sheet")):
                    logger.warning(f"Holding {video_id} before triage and kinematics: the "
                                   f"{v.cohort_id} sheet was imported after it was ready "
                                   f"and has no hand scores for this session -- the scores "
                                   f"are missing or not matched to this video; a person must "
                                   f"fix the sheet's row for this session")
                    self.db.log_step(
                        video_id, 'hand_score_check', 'missing',
                        message=(f"held: the {v.cohort_id} sheet was imported after the "
                                 f"video was ready and has no hand scores for this session"))
                elif not missing and "cohort_id" not in prev:
                    logger.info(f"Holding {video_id} before triage and kinematics: "
                                f"{v.reason} -- waiting for the next import of the "
                                f"{v.cohort_id} sheet")
                    self.db.log_step(
                        video_id, 'hand_score_check', 'waiting',
                        message=(f"analysed; held before triage and kinematics until "
                                 f"the {v.cohort_id} sheet's next import"))
                self._score_waits[video_id] = {"stamp": stamp, "cohort_id": v.cohort_id,
                                               "ready_since": ready,
                                               "last_import": v.last_import,
                                               "missing": bool(missing),
                                               "no_sheet": no_sheet}
                self._write_score_attention()
                return False
            # No label-mismatch hold ("just
            # trust what is written down"): hand_scores.check() compares a
            # video with its OWN row only and never returns LABEL_MISMATCH.
            # The flags in the outcomes file are always those of THIS
            # comparison: a bench flag left from an earlier one (a row since
            # corrected, or the wrong tray's row) is taken back first
            # (hand_scores.clear_bench_flags says why).
            if v.status in (hand_scores.AGREES, hand_scores.DISAGREES,
                            hand_scores.SUSPENDED, hand_scores.SHEET_ERROR):
                hand_scores.clear_bench_flags(
                    folder, video_id,
                    keep=set(v.disagreements) | self._answered_or_all(video_id, folder))
            if v.status == hand_scores.SHEET_ERROR:
                # A person decided the sheet is wrong here: kept as it is,
                # recorded with the video (hand_scores.record), and the
                # disagreement is not asked in triage.
                logger.info(f"{video_id}: {v.reason}")
                self.db.log_step(video_id, 'hand_score_check', 'sheet_error',
                                 message=v.reason[:500])
            if v.status == hand_scores.SUSPENDED:
                logger.info(f"{video_id}: {v.reason} -- not compared with its hand scores")
            if v.status == hand_scores.DISAGREES:
                # Flagged only; the gate then sends the video to triage once,
                # with every open question (flag_disagreements says how an
                # earlier reason is kept).
                hand_scores.flag_disagreements(folder, video_id, v)
                logger.info(f"{video_id}: {v.reason} -- flagged for triage")
            hand_scores.record(folder, video_id, v,
                               stamp[0] if isinstance(stamp, tuple) else None)
        except Exception as e:
            if not prev.get("error"):
                logger.warning(f"Holding {video_id} before triage and kinematics: the "
                               f"hand-score check could not run ({e}); trying again when "
                               f"the scores file changes")
            self._score_waits[video_id] = {"stamp": stamp, "error": str(e),
                                           "ready_since": prev.get("ready_since"),
                                           "retry_at": time.time() + HAND_SCORE_ERROR_RETRY_S}
            self._write_score_attention()
            return False
        if self._score_waits.pop(video_id, None) is not None:
            self._write_score_attention()
        return True

    def _route_pellet_numbers_unknown(self, video_id: str, folder: Path, err,
                                      prev: dict) -> bool:
        """The hand-score check found that a person said a segment is another
        pellet and the current cuts still number it otherwise
        (hand_scores.PelletNumbersUnknown). Send the video to manual
        segmentation -- the re-segmentation queue -- with that reason, and stop
        this run (returns False, like a hold).

        WHY route and not hold: a problem goes to the review queue of the step
        that has it, and this one is in the cuts. Held here in Processing, the
        video waited for the next scores file, where no review tool could
        reach it and nothing could change the answer. In the queue the
        segmentation fixer lists it (its cuts were not set since it arrived),
        a person sets or confirms them, and the video re-runs from there.

        A route that is REFUSED before anything moves (review_gate.
        AlreadyInQueueError: the queue holds the video's live bundle, another
        program holds its claim, an old queue folder cannot be cleared) is
        a refused route like any other (_note_route_refused): the video stays
        in Processing, is logged as 'review_gate refused' and runs again in
        ROUTE_REFUSED_WAIT_S. WHY caught here: left to the precheck's own
        error handling it was listed as "the hand-score check could not run"
        -- the wrong reason -- and not tried again until the scores file
        changed."""
        from mousereach.watcher.review_gate import AlreadyInQueueError, route_deep_review
        reason = "segmentation: %s" % err
        mp4 = Path(folder) / f"{video_id}.mp4"
        try:
            route_deep_review(video_id, folder, reason, db=self.db,
                              extra_sources=[mp4] if mp4.is_file() else None)
        except AlreadyInQueueError as refused:
            # After the analysis: the next run reuses its outputs.
            self._note_route_refused(video_id, refused, analysed=True)
            if self._score_waits.pop(video_id, None) is not None or prev:
                self._write_score_attention()
            return False
        self.db.log_step(video_id, 'hand_score_check', 'routed', message=reason)
        logger.info(f"{video_id}: pellet numbers in doubt -- sent to manual "
                    f"segmentation ({err})")
        if not hasattr(self, "_routed_at_precheck"):
            self._routed_at_precheck = set()
        self._routed_at_precheck.add(video_id)
        if self._score_waits.pop(video_id, None) is not None or prev:
            self._write_score_attention()
        return False

    @staticmethod
    def _answered_or_all(video_id: str, folder) -> set:
        """The segments a person answered (route_cli.answered_segments_of), or
        {"all"} when that cannot be read -- so a bench flag on a pellet a
        person may have answered is never taken back on a guess
        (hand_scores.clear_bench_flags says why answered flags stay)."""
        try:
            from mousereach.watcher.route_cli import answered_segments_of
            return set(answered_segments_of(video_id, folder))
        except Exception:
            return {"all"}

    def __init__(self, config: WatcherConfig, db: WatcherDB):
        self.config = config
        self.db = db
        self.router = TrayRouter()
        self.hostname = socket.gethostname()

        # Create state manager and file watcher
        self.state = WatcherStateManager(db, config)
        # The processing role brings a failed video back to intake from the
        # posed folder (ProcessingOrchestrator._failed_intake_due); no other
        # role has that rule, so the scan leaves failed rows alone there.
        self.state.failed_intake_due = getattr(self, '_failed_intake_due', None)
        self.file_watcher = FileWatcher(config, self.state)

        # Working directory for temporary operations
        self.working_dir = require_processing_root() / "watcher_working"
        self.working_dir.mkdir(parents=True, exist_ok=True)

        # No video is marked failed or unresolvable while the shared drive is
        # away (_refuse_failure_during_outage says why).
        db.failure_guard = self._refuse_failure_during_outage

        logger.info(f"{self.__class__.__name__} initialized on {self.hostname}")
        logger.info(f"Working directory: {self.working_dir}")

        # One guard for the life of the watcher, so its grace timer carries
        # across polls (watcher/recording_guard.py). Said once at startup, so
        # a person reading the log knows why this node may sit idle.
        guard = self._get_recording_guard()
        if guard.enabled and guard.whole_window:
            # Whole-window mode: the clock alone decides, so the program list
            # is not mentioned -- naming it would suggest an open recorder
            # still matters.
            from mousereach.watcher.recording_guard import format_days, format_hours
            if guard.hours is None and guard.days is None:
                logger.info("watcher.pause_during_recording_hours is on but no "
                            "recording_hours/recording_days are set, so it never pauses.")
            else:
                logger.info("No work during recording hours (%s, %s), whatever "
                            "programs are open; full work outside them.",
                            format_days(guard.days) if guard.days else "every day",
                            format_hours(guard.hours) if guard.hours else "all day")
        elif guard.enabled:
            # _ascii: the names are typed by a person, and one non-ASCII
            # character would crash this line on a Windows console.
            from mousereach.watcher.recording_guard import _ascii
            logger.info(
                "Pauses while any of these programs run: %s (work resumes %d s "
                "after the last one closes).",
                _ascii(", ".join(guard.names)), guard.grace_seconds)
            if guard.hours is not None or guard.days is not None:
                from mousereach.watcher.recording_guard import format_days, format_hours
                logger.info("...only when recording can happen (%s, %s); outside "
                            "that an open program does not pause this watcher.",
                            format_days(guard.days) if guard.days else "every day",
                            format_hours(guard.hours) if guard.hours else "any hour")

    # =========================================================================
    # MAIN LOOP
    # =========================================================================

    def _get_recording_guard(self):
        """This watcher's RecordingGuard, built from its config on first use.

        Built lazily as well as in __init__ because tests (and a few tools)
        make an orchestrator without its constructor; with no configured
        programs the guard never pauses, which is today's behaviour exactly.
        """
        guard = getattr(self, '_recording_guard', None)
        if guard is None:
            from mousereach.watcher.recording_guard import RecordingGuard
            config = getattr(self, 'config', None)
            guard = self._recording_guard = RecordingGuard(
                getattr(config, 'pause_while_running', None) or [],
                grace_seconds=getattr(config, 'pause_resume_grace_seconds', 120),
                recording_hours=getattr(config, 'recording_hours', None),
                recording_days=getattr(config, 'recording_days', None),
                whole_window=getattr(config, 'pause_during_recording_hours', False))
        return guard

    def _is_paused(self) -> bool:
        """True while this watcher must not start new work.

        Two causes, one answer (recording_guard.pause_reason): a person
        paused it by hand (watcher_paused.flag), or a configured recording
        program is running or closed too recently. WHY recording pauses the
        watcher: dropped frames in a recording cannot be filmed again, and a
        pose can always be run later.

        The reason is kept on self._pause_reason for status and logging.
        Exactly ONE log line on entering a pause and ONE on leaving it, never
        one per poll -- a line every 30 seconds for an eight-hour recording
        day buries everything else in the log.
        """
        from mousereach.watcher.recording_guard import pause_reason, _ascii
        self._refresh_recording_settings()
        guard = self._get_recording_guard()
        try:
            root = require_processing_root()
        except Exception:
            root = None
        try:
            reason = pause_reason(root, guard=guard)
        except Exception as e:
            # pause_reason is written not to raise. If it does anyway, fail
            # SAFE only when recording programs are configured (recording
            # must win); otherwise keep the old behaviour, which was to work.
            reason = (_ascii(f"cannot check whether to pause: {type(e).__name__}: {e}")
                      if guard.enabled else None)
        if not reason:
            reason = self._blocked_reason()

        previous = getattr(self, '_pause_reason', None)
        self._pause_reason = reason
        kind, previous_kind = self._pause_kind(reason), self._pause_kind(previous)
        # On-screen messages for the person at a recording machine. This runs
        # between work items, so reaching here paused for a recording means
        # nothing of ours is running any more -- which is exactly what "safe to
        # record" claims. Each is said once per recording episode.
        try:
            if kind == 'recording':
                self._record_notices().safe_to_record()
            elif not reason:
                self._record_notices().back_to_work()
        except Exception as e:
            logger.debug(f"could not update the recording messages: {e}")
        if reason and not previous:
            logger.info("Watcher PAUSED: %s. No new work starts; %s.",
                        reason, self._pause_hint(kind))
        elif reason and kind != previous_kind:
            # Still paused, for a different reason. WHY log it: the last line
            # would otherwise go on telling a person to press Resume after
            # they did, while an open recording program is what holds it now.
            logger.info("Watcher still PAUSED, now because: %s. %s.",
                        reason, self._pause_hint(kind).capitalize())
        elif previous and not reason:
            logger.info("Watcher RESUMED: no longer paused (was: %s).", previous)
        return bool(reason)

    @staticmethod
    def _pause_kind(reason: Optional[str]) -> Optional[str]:
        """'hand', 'unchecked' or 'recording' (a program open, or closed too
        recently). Only a change of KIND is logged; the countdown text in a
        grace-period reason changes every poll and must not be."""
        from mousereach.watcher.recording_guard import HAND_PAUSE_REASON
        if not reason:
            return None
        if reason == HAND_PAUSE_REASON:
            return 'hand'
        if reason.startswith('cannot check'):
            return 'unchecked'
        if reason.startswith('not ready'):
            return 'not_ready'
        return 'recording'

    @staticmethod
    def _pause_hint(kind: Optional[str]) -> str:
        if kind == 'hand':
            return "run 'mousereach-watch-toggle --resume' or press Resume to continue"
        if kind == 'unchecked':
            return ("it stays paused until the check works, because recording "
                    "must win")
        if kind == 'not_ready':
            return ("work starts on its own once what is missing is there "
                    "(mousereach-watch-status --ready lists it)")
        return "work resumes on its own once the recording program has been closed"

    def _blocked_reason(self) -> Optional[str]:
        """Why this role may start no work for a cause of its own, or None.
        Nothing on the base role; the processing role asks whether the machine
        is ready for pipeline work (watcher/readiness.py)."""
        return None

    def _refresh_recording_settings(self) -> None:
        """Follow edits to the two recording settings without a restart.

        WHY: the Watcher Control panel, mousereach-watch-recorders and the
        status commands all read the settings FILE. A watcher that kept the
        list it started with would pose on top of a recording while every
        screen said PAUSED (a program added after start), or sit paused while
        every screen said it was working (a program removed). So when the file
        this watcher's config came from has changed, the two keys are read
        again and the guard follows them. Only these two: every other setting
        still applies at the next start, as the panel says.

        Cheap: one stat of a local file. A file that cannot be read or parsed
        right now (for example caught mid-save) changes nothing and is tried
        again on the next check. Never raises.
        """
        config = getattr(self, 'config', None)
        source = getattr(config, 'source_file', None)
        if not source:
            return
        try:
            mtime = Path(source).stat().st_mtime
        except OSError:
            return
        seen = getattr(self, '_settings_mtime', None)
        if seen is None:
            seen = getattr(config, 'source_mtime', None)
        if mtime == seen:
            return
        from mousereach.watcher.recording_guard import _ascii, _match_key, clean_names
        try:
            data = json.loads(Path(source).read_text(encoding='utf-8-sig') or '{}')
            section = data.get('watcher') or {}
            if not isinstance(section, dict):
                raise ValueError("the 'watcher' section is not an object")
            fresh = WatcherConfig(section)
        except Exception as e:
            if getattr(self, '_settings_bad_mtime', None) != mtime:
                self._settings_bad_mtime = mtime
                logger.warning(_ascii(
                    f"Could not re-read the recording-program settings from {source} "
                    f"({e}); keeping the ones in use."))
            return
        self._settings_mtime = mtime

        names = list(fresh.pause_while_running)
        grace = fresh.pause_resume_grace_seconds
        hours = fresh.recording_hours
        days = fresh.recording_days
        whole = bool(getattr(fresh, 'pause_during_recording_hours', False))
        old_names = list(getattr(config, 'pause_while_running', None) or [])
        old_grace = getattr(config, 'pause_resume_grace_seconds', 120)
        old_hours = getattr(config, 'recording_hours', None)
        old_days = getattr(config, 'recording_days', None)
        old_whole = bool(getattr(config, 'pause_during_recording_hours', False))
        if (names == old_names and grace == old_grace
                and hours == old_hours and days == old_days and whole == old_whole):
            return
        config.pause_while_running = names
        config.pause_resume_grace_seconds = grace
        config.recording_hours = hours
        config.recording_days = days
        config.pause_during_recording_hours = whole

        old_guard = getattr(self, '_recording_guard', None)
        same_programs = (old_guard is not None and
                         [_match_key(n) for n in old_guard.names] ==
                         [_match_key(n) for n in clean_names(names)])
        if same_programs:
            # Only the grace, hours or days changed: keep the guard, and with
            # it the timer.
            from mousereach.watcher.recording_guard import parse_days, parse_hours
            old_guard.grace_seconds = max(0, int(grace))
            old_guard.hours = parse_hours(hours)
            old_guard.days = parse_days(days)
            old_guard._hours_text = hours if old_guard.hours is not None else None
            old_guard._days_text = days if old_guard.days is not None else None
            old_guard.whole_window = whole
        else:
            self._recording_guard = None
            self._get_recording_guard().inherit_history(old_guard)
        if whole:
            logger.info(_ascii(
                f"Recording settings changed: no work at all during the recording "
                f"window ({days or 'every day'}, {hours or 'any hour'}), whether or not "
                f"a program is open; full work outside it."))
        elif names:
            logger.info(_ascii(
                f"Recording-program settings changed: now pauses while any of "
                f"these run: {', '.join(names)} (work resumes {grace} s after the "
                f"last one closes)"
                + (f", only when recording can happen ({days or 'every day'}, "
                   f"{hours or 'any hour'})." if (hours or days) else ".")))
        else:
            logger.info("Recording-program settings changed: no programs listed; "
                        "this watcher no longer pauses for one.")

    def _recording_abort_reason(self) -> Optional[str]:
        """Why a pose running now must stop, or None: the recording guard as
        it stands this moment, following any edit to the program list.

        WHY not the hand pause too: pressing Pause means "start nothing new",
        and a pose already half done is kept. Only an open recording program
        stops one part-way, because only a recording cannot be redone."""
        self._refresh_recording_settings()
        reason = self._get_recording_guard().reason()
        if reason:
            # Said on this machine's screen, once, while the work is being
            # stopped: the operator is standing there waiting for the GPU.
            self._record_notices().stopping()
        return reason

    def _record_notices(self):
        """This node's on-screen messages about recording (watcher/record_notice.py).

        Built on first use from the config, and only ever says anything when
        recording programs are configured -- a node that never records has
        nobody standing at it waiting for the GPU."""
        notices = getattr(self, '_notices', None)
        if notices is None:
            from mousereach.watcher.record_notice import RecordNotices
            config = getattr(self, 'config', None)
            enabled = (bool(getattr(config, 'pause_while_running', None))
                       and bool(getattr(config, 'notify_safe_to_record', True)))
            notices = self._notices = RecordNotices(enabled=enabled)
        return notices

    def _while_paused(self) -> None:
        """Upkeep that must continue while the watcher is paused. Nothing on
        the base role; the GPU role keeps its re-pose claims alive here."""
        return None

    def _stop_requested(self) -> bool:
        """True when something has asked this watcher to finish and exit.

        A file rather than a signal, because the only universally deliverable
        stop on Windows is a hard kill. psutil's terminate() is an alias for
        kill() there, and a watcher started detached (as the Restart button
        starts it) has no console, so a Ctrl+C event cannot reach it either.
        Killing a watcher mid-pose throws away a 14-minute GPU run and can
        strand the video outright.

        The loop checks this between work items, so the item in flight always
        finishes first. The long scans of a cycle (the version scan, the
        posed-folder intake, the review return) are handed this function and
        check it between their own items -- between videos, between bundles --
        never inside one, so a stop is seen within the time one item takes,
        not at the end of a scan that can last an hour after a start.
        """
        try:
            return (require_processing_root() / "watcher_stop.flag").exists()
        except Exception:
            return False

    # --- States a node sets WHILE it is working on something -----------------
    # Nothing selects these as work. If the process dies here the row stops
    # moving and no later run ever picks it up: the video is stranded, and
    # stranded silently, because the queue looks busy rather than broken.
    #
    # Reclaiming them is unambiguous rather than a guess about a live run: a
    # named global mutex (watcher/cli.py) means exactly one watcher runs per
    # machine and a second one exits, so anything still sitting in one of
    # these AT STARTUP was left behind by a process that is already gone.
    #
    # 'processing' is deliberately absent. Both roles already select it, so an
    # interrupted pipeline run is picked up again on its own. It is NOT resumed
    # where it stopped: it starts over from segmentation (a person's cuts are
    # kept, segmentation/core/batch.py), with every check -- except a video a
    # review queue returned, which starts again at its resume point (the
    # row's resume_stage, watcher/resume_point.py) with every check, and a
    # filed video's kinematics-only re-run, which reads its start stage back
    # from the row (kept_rerun_start_stage) and runs only the gate and
    # kinematics.
    _ORPHANED_VIDEO_STATES = {
        # left behind in -> put back to
        'archiving': 'processed',        # re-files the finished video
    }
    _ORPHANED_COLLAGE_STATES: dict = {}

    def _reclaim_orphaned_work(self) -> dict:
        """Put anything a dead process left mid-flight back in the queue.

        Runs once at startup, before this node takes on anything new. Never
        raises: a node must still start even if reclaiming fails.
        """
        from mousereach.watcher.db import VIDEO_TRANSITIONS, COLLAGE_TRANSITIONS
        reclaimed = {}
        why = ("left mid-run by a watcher that stopped before it finished; "
               "returned to the queue at startup")

        for state, back_to in self._ORPHANED_VIDEO_STATES.items():
            try:
                rows = self.db.get_videos_in_state(state)
            except Exception as e:
                logger.debug(f"could not list '{state}' videos to reclaim: {e}")
                continue
            for row in rows:
                video_id = row['video_id']
                try:
                    if back_to in VIDEO_TRANSITIONS.get(state, []):
                        self.db.update_state(video_id, back_to)
                    else:
                        self.db.force_state(video_id, back_to, reason=why)
                    self.db.log_step(video_id, 'reclaim', 'completed',
                                     message=f"{state} -> {back_to}: {why}")
                    reclaimed[state] = reclaimed.get(state, 0) + 1
                    logger.warning("Reclaimed %s: was left in '%s', back to '%s'",
                                   video_id, state, back_to)
                except Exception as e:
                    logger.error(f"Could not reclaim {video_id} from '{state}': {e}")

        for state, back_to in self._ORPHANED_COLLAGE_STATES.items():
            try:
                rows = self.db.get_collages_in_state(state)
            except Exception as e:
                logger.debug(f"could not list '{state}' collages to reclaim: {e}")
                continue
            for row in rows:
                name = row.get('filename') or row.get('collage_id')
                try:
                    if back_to in COLLAGE_TRANSITIONS.get(state, []):
                        self.db.update_collage_state(name, back_to)
                    else:
                        # No 'reason' parameter on this one, unlike the video
                        # equivalent: anything extra is written as a column.
                        self.db.force_collage_state(name, back_to)
                    reclaimed[state] = reclaimed.get(state, 0) + 1
                    logger.warning("Reclaimed collage %s: was left in '%s', "
                                   "back to '%s'", name, state, back_to)
                except Exception as e:
                    logger.error(f"Could not reclaim collage {name}: {e}")

        if reclaimed:
            logger.warning(
                "Startup reclaim: %s. These were interrupted by a stop or a "
                "crash and would otherwise have sat untouched.",
                ", ".join(f"{n} from '{s}'" for s, n in sorted(reclaimed.items())))
        return reclaimed

    # A row in one of these states is a video this node has no work left on.
    # Each node type names its own (see DLCOrchestrator, ProcessingOrchestrator);
    # empty means the startup set-aside does nothing.
    _FINISHED_STATES: tuple = ()

    def _set_aside_finished_copies(self) -> int:
        """Move local copies of videos that are already finished out of this
        node's queues, at startup. Returns how many videos were set aside.

        WHY: copies of videos finished long ago --
        their results in Analyzed -- sat in a node's own pose queue and
        processing folder for good: never picked (their rows are finished),
        never removed, on GPU nodes and on the processing server alike. A copy
        moves only when BOTH this node's row says the video is
        finished (in this node type's _FINISHED_STATES) AND
        its processing manifest is in Analyzed where the video belongs. It is
        moved, with every file of that video in the folder, to
        <processing_root>/_finished_elsewhere/<date>/<folder>/ -- set aside,
        never deleted. Never raises.
        """
        moved = 0
        try:
            from datetime import date as _date
            from mousereach.archive.core import get_archive_destination
            root = Paths.PROCESSING_ROOT
            if not root:
                return 0
            dest_root = Path(root) / "_finished_elsewhere" / _date.today().isoformat()
            for folder in (Paths.DLC_QUEUE, Paths.PROCESSING):
                if not folder or not Path(folder).is_dir():
                    continue
                names = [e.name for e in os.scandir(folder) if e.is_file()]
                for mp4 in [n for n in names if n.lower().endswith(".mp4")]:
                    stem = mp4[:-4]
                    try:
                        row = self.db.get_video(stem)
                        if not row or row.get("state") not in self._FINISHED_STATES:
                            continue
                        manifest = (Path(get_archive_destination(stem))
                                    / f"{stem}_processing_manifest.json")
                        if not manifest.is_file():
                            continue
                        target = dest_root / Path(folder).name
                        target.mkdir(parents=True, exist_ok=True)
                        for n in names:
                            if n == mp4 or n.startswith(stem + "DLC") or n.startswith(stem + "_"):
                                shutil.move(str(Path(folder) / n), str(target / n))
                        moved += 1
                    except Exception as e:
                        logger.debug(f"Could not set aside {stem}: {e}")
            if moved:
                logger.info(f"Startup: set aside {moved} local copies of videos already "
                            f"finished (results in Analyzed) -> {dest_root}")
        except Exception as e:
            logger.warning(f"Could not check for local copies of finished videos: {e}")
        return moved

    def _report_node_status(self, state: str, reason=None) -> None:
        """Say on the shared drive what this node is doing, so silence means something.

        WHY: a paused node and a dead node are indistinguishable from any other
        machine -- both simply stop appearing in the shared record -- and a node
        pauses whenever a recording program is open, which is routinely left open
        after the recording is finished. So a quiet machine is usually correct and
        occasionally a dead watcher, and nobody could tell which (see node_status).

        Never raises and never blocks work: a status report that can stop the thing
        it reports on is worse than no status report.
        """
        try:
            nas_root = Paths.NAS_ROOT
            if not nas_root:
                return
            # With a time limit: on a drive that does not answer, this write
            # would hang the loop like any other shared-drive call.
            shared_drive.call_bounded(
                node_status.write, nas_root, state, reason, hostname=self.hostname,
                extra=self._work_report(), timeout=shared_drive.STATUS_WRITE_TIMEOUT_S,
                what="node status report")
        except Exception as e:
            logger.debug(f"could not write node status: {e}")

    # A main-loop turn that raised waits LOOP_ERROR_WAIT_S before the next
    # turn, twice as long after each further one in a row, at most
    # LOOP_ERROR_WAIT_CAP_S. WHY: the loop waited 5 s after every error and
    # went on reporting "working", so a fault that repeated every turn (a
    # dozen or more an hour) looked like a healthy node and filled the log.
    LOOP_ERROR_WAIT_S = 5.0
    LOOP_ERROR_WAIT_CAP_S = 300.0

    def _note_loop_error(self, e: Exception) -> None:
        """Count a main-loop turn that raised, log it, and put the run of
        errors in the node's status report (``loop_errors``: how many in a
        row, the last error, since when), which mousereach-watch-status
        shows. Never raises."""
        try:
            prev = getattr(self, '_loop_errors', None) or {}
            n = int(prev.get('in_a_row') or 0) + 1
            self._loop_errors = {
                'in_a_row': n,
                'last': f"{type(e).__name__}: {e}"[:300],
                'since': prev.get('since') or datetime.now().isoformat(timespec='seconds'),
            }
            logger.error(f"Error in main loop ({n} in a row; next turn in "
                         f"{self._loop_error_wait_s():.0f} s): {e}", exc_info=True)
            self._report_node_status(
                node_status.WORKING,
                f"the main loop failed {n} time(s) in a row: {self._loop_errors['last']}")
        except Exception:
            pass

    def _loop_error_wait_s(self) -> float:
        n = int((getattr(self, '_loop_errors', None) or {}).get('in_a_row') or 1)
        return float(min(self.LOOP_ERROR_WAIT_S * (2 ** min(max(n, 1) - 1, 16)),
                         self.LOOP_ERROR_WAIT_CAP_S))

    def _work_report(self) -> dict:
        """What this node is doing and has done, for its status report.

        WHY: "working" was written every loop turn
        with nothing else, so a node churning on nothing looked exactly like a
        productive one, and a node deep in a 14-minute pose looked like one
        whose report had gone stale. ``doing`` is the item in hand and since
        when (written as it starts), ``last_done`` the last one finished, and
        ``done_last_hour`` how many finished in the past hour.
        """
        now = time.monotonic()
        done = [t for t in getattr(self, "_done_times", []) if now - t <= 3600]
        self._done_times = done
        report = {"doing": getattr(self, "_doing", None),
                  "last_done": getattr(self, "_last_done", None),
                  "done_last_hour": len(done)}
        gate = getattr(self, "pose_first", None)
        if gate is not None:
            report = gate.merged_report(self.pose_first_side, report)
        # How many of this machine's videos are stopped (failed /
        # unresolvable). WHY on the shared drive: a graphics-card PC's
        # stopped videos were visible only from a terminal on that PC; the
        # processing server's dashboard reads every node's report
        # (node_status.stopped_lines). Counted at most every few minutes --
        # this runs every loop turn -- and left out when it cannot be read,
        # so a reader says "not reported", never 0.
        stopped = BaseOrchestrator._stopped_counts(self)
        if stopped is not None:
            report["stopped"] = stopped
        # A run of main-loop errors (_note_loop_error), while it lasts.
        loop_errors = getattr(self, "_loop_errors", None)
        if loop_errors:
            report[node_status.LOOP_ERRORS_KEY] = dict(loop_errors)
        # The last recording-send pass (recording_outbox), kept on self so every
        # status write carries it, not only the one right after the pass.
        outbox = getattr(self, "_outbox_report", None)
        if outbox is not None:
            from mousereach.watcher.recording_outbox import STATUS_KEY
            report[STATUS_KEY] = outbox
        return report

    _STOPPED_COUNT_EVERY_S = 300.0

    def _stopped_counts(self):
        """{"failed": n, "unresolvable": m} for the status report, re-counted
        at most every _STOPPED_COUNT_EVERY_S (watcher/stopped.counts); None
        when it cannot be read. Never raises."""
        now = time.monotonic()
        cached = getattr(self, "_stopped_cache", None)
        every = getattr(self, "_STOPPED_COUNT_EVERY_S", 300.0)
        if cached is not None and now - cached[0] < every:
            return cached[1]
        try:
            from mousereach.watcher.stopped import counts
            db = getattr(self, "db", None)
            value = counts(db) if db is not None else None
        except Exception as e:
            logger.debug(f"could not count stopped videos: {e}")
            value = None
        self._stopped_cache = (now, value)
        return value

    # Seconds between two looks at the recording folder. A look is a listing
    # of a local folder; the sending in one look is bounded by
    # watcher.recording_outbox_cycle_seconds (see _maybe_send_recordings).
    _OUTBOX_MIN_INTERVAL_S = 60.0

    def _maybe_send_recordings(self) -> None:
        """Send named recordings to the shared intake (watcher.recording_outbox).

        Runs only on a watcher whose config names a recording folder, and only
        outside recording time; mousereach.watcher.recording_outbox has every
        rule. Never raises: a send that fails is reported and tried again, and
        must never stop the watcher's other work.
        """
        config = getattr(self, 'config', None)
        if config is None or not getattr(config, 'recording_outbox', None):
            self._outbox_report = None
            return
        now = time.monotonic()
        last = getattr(self, '_last_outbox_mono', None)
        if last is not None and now - last < self._OUTBOX_MIN_INTERVAL_S:
            return
        self._last_outbox_mono = now
        try:
            from mousereach.watcher import recording_outbox as ro
            settings = ro.OutboxSettings.from_config(config)
            sender = getattr(self, '_outbox_sender', None)
            if sender is None:
                try:
                    state_path = require_processing_root() / ro.STATE_FILE_NAME
                except Exception:
                    state_path = None
                try:
                    log_path = config.get_log_dir() / ro.TRANSFER_LOG_NAME
                except Exception:
                    log_path = None
                # One row of the shared claim table, asked only for a name
                # that cannot be found by name (recording_outbox._send_one).
                # No coordinator is "no answer", never "no row".
                def claim_lookup(name, _self=self):
                    coordinator = getattr(_self, 'coordinator', None)
                    if coordinator is None:
                        raise RuntimeError("this watcher has no shared claim table")
                    return coordinator.get_collage_claim(name)
                sender = self._outbox_sender = ro.RecordingSender(
                    settings, Paths.NAS_ROOT, state_path=state_path,
                    transfer_log=log_path, should_stop=self._stop_requested,
                    claim_lookup=claim_lookup)
            # Fresh settings every pass, so edited recording hours apply at once.
            sender.settings = settings
            # One SLICE, not a whole pass: this runs at the start of every
            # cycle, before the cycle's work item, so a long pass here holds
            # up posing. A PC with many recordings to clear would spend
            # 30-45 minutes here every cycle (the hand-started pass's limit,
            # recording_outbox_pass_minutes) and pose one video per cycle
            # instead of about four an hour. The next slice carries on where this
            # one stopped (recording_outbox.RecordingSender._in_turn).
            report = sender.run_pass(budget_seconds=settings.cycle_seconds)
            self._outbox_report = report
            if report.get("held"):
                held = ro.held_lines(report)
                if held != getattr(self, '_outbox_last_held', None):
                    logger.warning("Recordings HELD on this PC (a person must look): %s",
                                   "; ".join(held))
                self._outbox_last_held = held
        except Exception as e:
            logger.warning(f"Sending recordings failed this pass: {e}")
            self._outbox_report = {"held": [{"name": "(sender)", "reason": str(e)}],
                                   "outbox": str(getattr(config, 'recording_outbox', ''))}

    def _start_picked_item(self, work: dict) -> None:
        """What a picked item needs written to its row at the moment it starts,
        not when it is picked (the stop flag and the pause are asked between
        the two). Nothing here; ProcessingOrchestrator starts a failed
        video's retry. Called once per item; a second call does nothing."""

    def _begin_work(self, work: dict) -> None:
        """Mark an item as in hand and say so on the shared drive before it starts."""
        self._doing = {"type": work.get("type"), "id": work.get("id"),
                       "since": datetime.now().isoformat(timespec="seconds")}
        self._report_node_status(node_status.WORKING)

    def _end_work(self, work: dict, accomplished) -> None:
        """Clear the item in hand; count it when it got anywhere."""
        self._doing = None
        if accomplished is not False:
            self._done_times = list(getattr(self, "_done_times", [])) + [time.monotonic()]
            self._last_done = {"type": work.get("type"), "id": work.get("id"),
                               "at": datetime.now().isoformat(timespec="seconds")}

    # =========================================================================
    # SHARED DRIVE OUTAGES: a pause, never an error (mousereach/shared_drive.py)
    # =========================================================================

    def _share_monitor(self):
        """This watcher's ShareMonitor, or None when no shared drive is set."""
        mon = getattr(self, '_shared_drive_monitor', None)
        root = Paths.NAS_ROOT
        if mon is None or mon.nas_root != root:
            if not root:
                return None
            mon = self._shared_drive_monitor = shared_drive.ShareMonitor(root)
        return mon

    def _share_available(self, max_age: float = 0.0) -> bool:
        """True when the shared drive answers (or none is configured)."""
        mon = self._share_monitor()
        return True if mon is None else mon.check(max_age=max_age)

    def _refuse_failure_during_outage(self, item_id: str, message) -> Optional[str]:
        """WatcherDB.failure_guard: why a failed/unresolvable mark must not be
        written now, or None.

        WHY: an outage makes handlers fail all over -- a copy, a listing, a
        claim -- and a failed mark spends the video's retries and says the
        VIDEO went wrong; an unresolvable mark says "no file for it" when the
        folders searched could not be read. Decided by whether the drive
        answers (a fact, checked now; an answer at most 30 s old); a share-down
        Windows error code in the message is enough on its own.
        """
        if shared_drive.message_names_share_down(message):
            reason = "the error is the shared drive being unavailable"
        elif not self._share_available(max_age=30.0):
            reason = "the shared drive is unavailable"
        else:
            return None
        self._failure_refused = True
        return reason

    def _outage_error(self, e) -> bool:
        """Is this error the shared drive being away? Its own code says so, or
        the drive does not answer right now."""
        if shared_drive.is_share_down_error(e):
            return True
        return Paths.NAS_ROOT is not None and not self._share_available(max_age=30.0)

    def _put_back_after_outage(self, work: dict, error=None) -> None:
        """Leave a work item as a stopped watcher would leave it, so it is done
        again once the drive answers. The same put-backs startup recovery uses
        (_ORPHANED_VIDEO_STATES / _ORPHANED_COLLAGE_STATES: a pose in hand goes
        back to the pose queue, a crop to 'stable', a filing to 'processed');
        any other state is already one the work loop picks up again. Nothing is
        marked failed and no retry is spent. Never raises."""
        item = work.get('id')
        why = (shared_drive.describe_error(error) if error is not None
               else "a failure mark was refused")
        state = back = None
        try:
            if work.get('type') == 'collage':
                state = (self.db.get_collage(item) or {}).get('state')
                back = self._ORPHANED_COLLAGE_STATES.get(state)
                if back:
                    self.db.force_collage_state(item, back)
            else:
                state = (self.db.get_video(item) or {}).get('state')
                back = self._ORPHANED_VIDEO_STATES.get(state)
                if back:
                    self.db.force_state(item, back, reason="shared drive unavailable; "
                                        "put back to be done again when it answers")
            logger.warning(f"{work.get('type')} {item}: interrupted by the shared drive "
                           f"being unavailable ({why}); left as '{back or state}', not "
                           f"failed -- done again when the drive answers.")
        except Exception as e:
            logger.error(f"{item}: interrupted by a shared-drive outage, and could not be "
                         f"put back ({type(e).__name__}: {e}); startup recovery will.")

    def _dispatch_guarded(self, work: dict):
        """_dispatch_work, with a shared-drive outage turned into a put-back
        instead of a failure. Returns False (no progress) for an outage."""
        self._failure_refused = False
        try:
            ok = self._dispatch_work(work)
        except Exception as e:
            if self._outage_error(e):
                self._put_back_after_outage(work, e)
                return False
            raise
        if getattr(self, '_failure_refused', False):
            self._put_back_after_outage(work)
            return False
        return ok

    def _start_stop_watchdog(self):
        """The thread that honours the stop flag while the loop is stuck on a
        dead drive (shared_drive.StopWatchdog). None when no drive is set."""
        if not Paths.NAS_ROOT:
            return None
        root = Paths.NAS_ROOT

        def share_ok():
            state, _ = shared_drive.probe(root, key="stop watchdog")
            return state == shared_drive.OK

        dog = shared_drive.StopWatchdog(
            stop_requested=self._stop_requested,
            last_progress=lambda: getattr(self, '_loop_turn_at', None),
            posing_since=lambda: getattr(self, '_posing_since', None),
            share_ok=share_ok)
        dog.start()
        return dog

    def run(self, shutdown_event: threading.Event):
        """Main orchestrator loop: scan + process in a single thread."""
        logger.info(f"{self.__class__.__name__} starting main loop")
        self._loop_turn_at = time.monotonic()
        watchdog = self._start_stop_watchdog()

        # Before taking anything new on, put back whatever a previous run was
        # holding when it stopped. Without this an interrupted pose or archive
        # sits in a state nothing selects, for good.
        try:
            self._reclaim_orphaned_work()
        except Exception as e:
            logger.error(f"Startup reclaim failed (continuing): {e}")
        try:
            cleared = self.db.clear_errors_on_archived()
            if cleared:
                logger.info(f"Startup: cleared the leftover error message of {cleared} "
                            f"finished (archived) video(s); their history stays in the "
                            f"processing log")
        except Exception as e:
            logger.debug(f"Startup: could not clear old errors on archived rows ({e})")
        # What the loop will do between scans, said once so a deploy can be
        # checked from the log (see _drain_ready_work).
        try:
            drain = self._drain_budget_seconds()
            logger.info("Drain: up to %d s of ready work between scans" % int(drain)
                        if drain > 0 else "Drain: off")
        except Exception as e:
            logger.debug(f"could not say the drain setting: {e}")
        # The list of filed videos whose re-run failed, rewritten from the rows
        # (processing role only; ProcessingOrchestrator._write_failed_rerun_attention).
        writer = getattr(self, '_write_failed_rerun_attention', None)
        if writer is not None:
            writer()

        while not shutdown_event.is_set():
            turn_failed = False
            turn_reached_pick = False
            try:
                # Asked to stop. Checked here, between work items, so whatever
                # is in flight has already finished -- a pose is many minutes of
                # GPU and must never be thrown away just to shut down.
                if self._stop_requested():
                    logger.info("Stop requested (watcher_stop.flag); finishing "
                                "here and exiting.")
                    break
                self._loop_turn_at = time.monotonic()

                # The recording program's frame size (watcher/recording_size.py).
                # Before the share and pause checks: it must run while paused.
                from mousereach.watcher import recording_size
                recording_size.periodic_settings_check(self)

                # The shared drive is away: no shared-drive work this turn at
                # all -- no scan, no claim, no pick, no pause upkeep (which
                # touches the drive too). Claims and local files stay as they
                # are; the stop flag above is still read every turn.
                if not self._share_available():
                    mon = self._share_monitor()
                    # Not when the drive answers but the pipeline folder is
                    # gone: writing the report would create the folder anew.
                    if mon is None or mon.last_state != shared_drive.MISSING:
                        self._report_node_status(node_status.WAITING_FOR_SHARE,
                                                 mon.reason() if mon else None)
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)
                    continue

                # Paused by hand, or a recording program is running. _is_paused
                # logs once on entering and once on leaving, not every poll.
                if self._is_paused():
                    self._report_node_status(node_status.PAUSED,
                                             getattr(self, '_pause_reason', None))
                    self._while_paused()
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)
                    continue
                self._report_node_status(node_status.WORKING)

                # Every phase of the cycle is timed (cycle_timer explains why:
                # a node once spent ~95% of its time in scans nobody measured).
                self._cycle = CycleTimer()

                # Named recordings off this PC, before anything else: a pose can
                # wait, a recording left on the PC is never analyzed. Does
                # nothing unless watcher.recording_outbox is set, and never
                # during recording time.
                with self._cycle.step("send recordings"):
                    self._maybe_send_recordings()
                if getattr(self, "_outbox_report", None) is not None:
                    self._report_node_status(node_status.WORKING)

                # Periodically pick up freshly-saved reviews / version staleness.
                with self._cycle.step("version and review scan"):
                    self._maybe_review_reprocess_scan()

                # Phase A: Scan for new work
                with self._cycle.step("scan"):
                    self._scan_phase()
                # The drain's time budget runs from here (see
                # _drain_ready_work): from the END of the scan, so a slow scan
                # does not eat the time the items are given.
                scan_ended_at = time.monotonic()

                # The scans above end early when a stop is asked for (they look
                # at the flag between their items). Then no new item is
                # started either: it would run to its end before the flag was
                # looked at again, and a stop that was asked for while the
                # first scan after a start was running (about an hour) would
                # wait for that too.
                if self._stop_requested():
                    logger.info("Stop requested (watcher_stop.flag); not starting "
                                "anything new, finishing here and exiting.")
                    break

                # Phase B: Process the highest-priority work item
                with self._cycle.step("pick"):
                    work = self._get_next_work_item()
                turn_reached_pick = True

                if work is None:
                    self._cycle.log_if_slow()
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)
                    continue

                # Ask again right before starting the item. WHY: the scan above
                # can take many minutes on a shared drive, and a recording that
                # started during it must stop new work BEFORE it begins -- the
                # check at the top of the loop is already stale. The item is
                # not touched, so it stays in its state and is picked up again
                # once the pause clears.
                if self._is_paused():
                    self._while_paused()
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)
                    continue

                # And the stop flag again, for the same reason: picking the
                # item can take long too (it asks the shared drive), and a
                # stop asked for meanwhile must not start it. The item is not
                # touched, so it stays in its state for the next start.
                if self._stop_requested():
                    logger.info("Stop requested (watcher_stop.flag); not starting the "
                                "item just picked, finishing here and exiting.")
                    break

                # Dispatch work to appropriate handler. A dispatch that
                # accomplished nothing must NOT count as progress: without
                # this sleep, one row that fails in milliseconds spins the
                # loop at full speed and every cycle-cheap assumption
                # elsewhere collapses (a stuck priority-1 row + a
                # cycle-counted scan gate = back-to-back long scans all
                # night, and almost nothing processed).
                accomplished = self._run_work_item(work)
                self._cycle.log_if_slow()
                if accomplished is False:
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)
                    continue

                # More ready work: keep going without the scan phase in
                # between (the processing role only; no other role has a
                # budget). An item that failed ends it, and the loop backs
                # off exactly as for the first item.
                if self._drain_ready_work(shutdown_event, scan_ended_at, work) is False:
                    shutdown_event.wait(timeout=self.config.poll_interval_seconds)

            except Exception as e:
                turn_failed = True
                self._note_loop_error(e)
                shutdown_event.wait(timeout=self._loop_error_wait_s())
            finally:
                # A turn that got through the scans and the pick without an
                # error ends a run of errors. A turn cut short before that (a
                # stop, a pause, the shared drive away) ran none of the code
                # that failed, so it says nothing and the count stays.
                if (turn_reached_pick and not turn_failed
                        and getattr(self, '_loop_errors', None)):
                    logger.info("Main loop: a turn ended without an error again, after "
                                f"{self._loop_errors['in_a_row']} that failed in a row")
                    self._loop_errors = None

        if watchdog is not None:
            watchdog.halt()
        self._report_node_status(node_status.STOPPING, "shutting down")
        self.shutdown()
        logger.info(f"{self.__class__.__name__} stopped")

    def _run_work_item(self, work: dict):
        """Do one picked work item: mark it in hand, dispatch it, mark it done.
        Returns what _dispatch_guarded returns. The one code path for an item,
        used by the first item after a scan and by every item of a drain.

        A dispatch that accomplished nothing returns False and must NOT count
        as progress: the caller waits (poll_interval_seconds) on False.
        Without that wait, one row that fails in milliseconds spins the loop
        at full speed and every cycle-cheap assumption elsewhere collapses (a
        stuck priority-1 row + a cycle-counted scan gate = back-to-back long
        scans all night, and almost nothing processed)."""
        self._start_picked_item(work)
        self._begin_work(work)
        accomplished = False          # stays False if the dispatch raises
        try:
            with self._cycle.step("work"):
                accomplished = self._dispatch_guarded(work)
        finally:
            self._end_work(work, accomplished)
            self._tell_pose_first(work, accomplished)
        return accomplished

    def _tell_pose_first(self, work: dict, accomplished) -> None:
        gate = self.pose_first
        if gate is None:
            return
        if self.pose_first_side != pose_first.POSING:
            if work.get('type') in ('intake', 'reprocess') and accomplished is not False:
                gate.taken()
            return
        unchanged = False
        if accomplished is False:
            try:
                get = (self.db.get_collage if work.get('type') == 'collage'
                       else self.db.get_video)
                row = get(work.get('id')) or {}
                unchanged = row.get('state') == (work.get('data') or {}).get('state')
            except Exception as e:
                logger.debug(f"could not re-read {work.get('id')}: {e}")
        gate.pose_ran(work, accomplished, unchanged)

    def _drain_budget_seconds(self) -> float:
        """How long, after a scan, the loop may keep working through ready
        items before it scans again. 0 = one item per scan: the loop as it was.

        0 here, for every role that does not override it: the graphics-card
        role (DLCOrchestrator) keeps one item per cycle, because one of its
        items is a pose of many minutes and its scan must come round between
        poses (its claims, its recording-pause upkeep, its hand-offs).
        ProcessingOrchestrator overrides it with watcher.drain_seconds."""
        return 0.0

    def _drain_ready_work(self, shutdown_event: threading.Event,
                          scan_ended_at: float, first_work: Optional[dict] = None):
        """After the first item of a cycle, work through the items that are
        ready, one after another, WITHOUT the scan phase in between.

        WHY: the scan phase (re-pose adoption, posed discovery, the review
        return, claims) costs ten seconds to minutes, and it ran before every
        single item; measured on the processing node it was 62% of the time
        while the items' own steps were under 5%. The scan exists to find NEW
        work; between two scans the items already known are ready to be done.

        Each item goes through the same path as the first one of the cycle
        (_get_next_work_item -> _run_work_item): same pick order and priority,
        same handler, same guards. Before EVERY pick the loop asks what the
        top of its cycle asks (stop flag, shared drive, pause), and ends the
        drain on any of them; the top of the loop then does what it always
        did about it (exit, wait, report the pause).

        The drain ends when:
          * no item is ready (the next cycle scans, then waits as before);
          * ``_drain_budget_seconds`` have passed since the scan ended -- so a
            scan happens at least that often while there is work, and exactly
            as often as before when there is none. An item that is running
            when the budget runs out is finished, never cut off;
          * the stop flag, the pause or an unavailable shared drive is seen;
          * the pick is an item this cycle has already done (same type, same
            id): its handler returned without moving the row on, and it would
            be run again and again. The loop used to meet it again only after a
            scan, once per cycle, and still does: the drain ends and the scan
            comes round;
          * an item accomplishes nothing: returns False, which the loop
            answers with its poll-interval wait (the value returned here).

        An exception from an item leaves through the loop's own handler, like
        the first item's. Returns False to ask the caller for the back-off,
        True otherwise."""
        budget = self._drain_budget_seconds()
        if budget <= 0:
            return True
        began = time.monotonic()
        done = 0
        picking_s = working_s = 0.0
        seen = set()
        if first_work is not None:
            seen.add((first_work.get('type'), first_work.get('id')))
        why = REASON_NONE_READY
        backoff = False
        try:
            while True:
                if shutdown_event.is_set():
                    why = "the watcher is shutting down"
                    break
                if time.monotonic() - scan_ended_at >= budget:
                    why = "the time budget (%d s) was used up" % int(budget)
                    break
                # The watchdog (shared_drive.StopWatchdog) reads this as "the
                # loop is still coming round".
                self._loop_turn_at = time.monotonic()
                if self._stop_requested():
                    why = "a stop was requested"
                    break
                if not self._share_available():
                    why = "the shared drive is unavailable"
                    break
                if self._is_paused():
                    why = "the watcher is paused"
                    break
                t = time.monotonic()
                work = self._get_next_work_item()
                picking_s += time.monotonic() - t
                if work is None:
                    break
                key = (work.get('type'), work.get('id'))
                if key in seen:
                    why = "a row already run was picked again (%s %s)" % key
                    break
                seen.add(key)
                # Asked again right before the item starts, as the loop does:
                # picking can take long on a shared drive.
                if self._is_paused():
                    why = "the watcher is paused"
                    break
                if self._stop_requested():
                    why = "a stop was requested"
                    break
                t = time.monotonic()
                why = "an item raised an exception"      # stands if it leaves by one
                try:
                    accomplished = self._run_work_item(work)
                finally:
                    working_s += time.monotonic() - t
                    done += 1
                why = REASON_NONE_READY
                if accomplished is False:
                    why = "an item returned False (it accomplished nothing)"
                    backoff = True
                    break
        finally:
            self._loop_turn_at = time.monotonic()
            # One line per drain that did something or ended for a reason other
            # than "nothing left", with its own timing (the cycle's timing line
            # is written after the first item, before the drain starts).
            if done or why != REASON_NONE_READY:
                logger.info("Drain: %d more item(s) in %.1f s without a scan between "
                            "(items %.1f s, picking %.1f s); ended because %s.",
                            done, time.monotonic() - began, working_s, picking_s, why)
        return False if backoff else True

    def run_once(self):
        """Run one full cycle: scan + process all pending items, then exit."""
        logger.info(f"{self.__class__.__name__} running once")

        # The same two gates as the main loop. WHY: the GUI "Run Once" button
        # and 'mousereach-watch --once' must not ignore both, or a person could
        # start a pose on top of a recording, or on a watcher they had just
        # asked to stop, with one click.
        if self._run_once_blocked("before starting"):
            return

        self._reclaim_for_a_person_started_run()

        # What only a pass a person started does before its scan, and after
        # its work (the review return on the processing program; nothing on a
        # posing program). The automatic loop (run) calls neither.
        self._person_pass_begins()

        self._maybe_review_reprocess_scan(force=True)
        self._scan_phase()

        processed, stopped = self._run_once_drain(0)
        processed = self._person_pass_after_drain(processed, stopped)

        logger.info(f"Run-once complete: processed {processed} items")

    def _run_once_drain(self, processed: int):
        """Work through everything pending for run_once. Returns (items
        processed so far, True when a stop or pause ended it early)."""
        while True:
            work = self._get_next_work_item()
            if work is None:
                return processed, False
            # Asked before EVERY item: run-once drains everything pending,
            # which can take hours, and a recording may start part-way.
            if self._run_once_blocked(f"after {processed} item(s)"):
                return processed, True
            self._start_picked_item(work)
            if self._dispatch_guarded(work) is not False:
                processed += 1

    def _person_pass_begins(self) -> None:
        """Hook: what a pass a person started does before its scan. Nothing
        here (a posing program has no review return);
        ProcessingOrchestrator overrides it."""

    def _person_pass_after_drain(self, processed: int, stopped: bool) -> int:
        """Hook: what a pass a person started does after its work is done.
        Returns the items processed. Nothing here; ProcessingOrchestrator
        overrides it."""
        return processed

    def pass_summary_line(self) -> Optional[str]:
        """One plain line about the last pass a person started, for the Run
        Pipeline tab and the command line, or None when there is nothing to
        say (a posing program; no pass yet). ProcessingOrchestrator
        overrides it."""
        return None

    # Whether the caller of run_once really holds this machine's one-watcher
    # lock (watcher/singleton.py). Set by whoever took the lock, right after
    # building the orchestrator: mousereach-watch --once, the Run Once / "Run
    # the pipeline now" button. False until then -- never assumed.
    watcher_lock_held = False

    def _reclaim_for_a_person_started_run(self) -> None:
        """Put back what an interrupted run left mid-step, at the start of a
        run a person started (run_once; "Run chosen videos" calls
        _reclaim_orphaned_work itself, watcher/run_one.py).

        WHY: the put-back (_reclaim_orphaned_work) ran only when the automatic
        watcher started. On a machine where nobody starts it, a window closed
        part-way through filing left the video in 'archiving' -- a state
        nothing selects -- and no press of any button ever moved it again.

        WHY only with the lock held: the put-back is a fact, not a guess, only
        because the one-watcher lock proves that no other process is working
        on the row. A caller that could not take the lock (it is unavailable
        on this system, or the call failed) cannot tell a row left behind
        from one another process is filing at this moment -- and on a posing
        machine the put-back first stops a pose it takes for a leftover -- so
        nothing is put back and the log says so. Never raises, as at a
        watcher start: the run goes on even if the put-back fails."""
        if not self.watcher_lock_held:
            logger.info("Run-once: the one-watcher lock is not held by this run, so work "
                        "an earlier run left mid-step is not put back by it.")
            return
        try:
            self._reclaim_orphaned_work()
        except Exception as e:
            logger.error(f"Run-once: putting back interrupted work failed (continuing): {e}")

    def _run_once_blocked(self, when: str) -> bool:
        """True (and one log line saying why) when run_once must not start
        work: a stop was requested, or the watcher is paused."""
        # Which of the three fired is kept (_run_once_block) so a caller that
        # tells a person why nothing ran can name it (run_once_block_says).
        # WHY: this returned a bare True, and "Run chosen videos" reported
        # every block as "paused or a stop is requested (watcher_stop.flag)"
        # -- for a shared drive that was away, a file that does not exist.
        self._run_once_block = None
        if self._stop_requested():
            logger.info("Run-once stopped %s: stop requested (watcher_stop.flag).", when)
            self._run_once_block = ("stop", None)
            return True
        if not self._share_available():
            logger.info("Run-once stopped %s: the shared drive is unavailable. Nothing "
                        "was started; run it again once the drive answers.", when)
            mon = self._share_monitor()
            self._run_once_block = ("share", mon.reason() if mon is not None else None)
            return True
        if self._is_paused():
            logger.info("Run-once stopped %s: watcher is paused (%s). Nothing "
                        "was started.", when, getattr(self, '_pause_reason', None))
            self._run_once_block = ("pause", getattr(self, '_pause_reason', None))
            return True
        return False

    _run_once_block = None

    def run_once_block_says(self) -> Optional[str]:
        """Why the last _run_once_blocked check said no, in words for a
        person, with what ends it -- or None when it did not. ASCII only."""
        kind, detail = self._run_once_block or (None, None)
        if kind == "stop":
            return ("a stop was requested: the file watcher_stop.flag is in this machine's "
                    "processing folder. It is left by a stop or an update; delete it when "
                    "that is finished, then run again")
        if kind == "pause" and (detail or "").startswith("not ready"):
            return (f"this machine is {detail}. mousereach-watch-status --ready lists "
                    f"every input; run again once it is there")
        if kind == "share":
            return ("the shared pipeline drive is not answering"
                    + (f" ({detail})" if detail else "")
                    + ". Run again once the drive is back")
        if kind == "pause":
            return ("the watcher is paused" + (f" ({detail})" if detail else "")
                    + ". Run again when the pause is over (a pause by hand is lifted "
                      "with Resume on the Watcher Control tab)")
        return None

    def _maybe_review_reprocess_scan(self, force: bool = False):
        """Periodically scan this node's archived videos for freshly-saved reviews
        (and tool-version staleness) and mark them 'outdated', so a RUNNING watcher
        applies reviews automatically -- no manual 'mousereach-version-check' step.
        Runs at startup then on an interval; fully guarded so it can never break
        the main loop."""
        if not self.handles_reprocessing:
            if not getattr(self, '_logged_no_reprocess_role', False):
                self._logged_no_reprocess_role = True
                logger.info(
                    "%s does not reprocess archived videos -- skipping the version "
                    "and review scan. The processing node does this work.",
                    self.__class__.__name__)
            return

        interval = getattr(self.config, 'reprocess_scan_interval_seconds', 1800)
        if not force and (time.monotonic()
                          - getattr(self, '_last_reprocess_scan', 0.0)) < interval:
            return
        try:
            from mousereach.config import Paths
            nas_root = Paths.NAS_ROOT
            if not nas_root:
                return
            from mousereach.watcher.reprocessor import (
                ReprocessingScanner, local_cache_path)
            # One PERSISTENT scanner instance (shared with any subclass that
            # made its own): its manifest mtime-cache is what turns the
            # steady-state scan from a long run of NAS reads into stats.
            if getattr(self, '_reprocess_scanner', None) is None:
                self._reprocess_scanner = ReprocessingScanner(
                    self.db, nas_root, cache_path=local_cache_path())
            summary = self._reprocess_scanner.scan(mark_outdated=True,
                                                   adopt_orphans=self.adopts_orphans,
                                                   full_only=not self.reprocesses_partial,
                                                   should_stop=self._stop_requested)
            if summary.get('stopped'):
                # Part of the archive was looked at: nothing below (the list of
                # videos with no manifest, the re-pose requests) may be worked
                # out from a part.
                logger.info("Reprocess scan: stopped (stop requested) after %d archived "
                            "video(s)", summary.get('scanned', 0))
                return
            self._write_no_manifest_attention(summary)
            n_out = summary.get('outdated', 0)
            if n_out:
                logger.info(
                    f"Reprocess scan: {n_out} archived videos marked outdated "
                    f"({summary.get('review_triggered', 0)} from new reviews) "
                    f"-- watcher will reprocess them")
            # The videos that need a NEW pose cannot be re-run here without a
            # GPU; ask for one over shared storage (once per scan, so the
            # cost is one pass per half hour, not per poll).
            self._publish_repose_requests()
            # Drop videos filed again since from the failed re-runs list
            # (the processing role keeps one; a pose-only node has none).
            writer = getattr(self, '_write_failed_rerun_attention', None)
            if writer is not None:
                writer()
        except Exception as e:
            logger.warning(f"Reprocess scan skipped: {e}")
        finally:
            # Stamp AFTER the pass: a scan that runs longer than its interval
            # must still leave a full idle gap before the next one, or the
            # node scans continuously and processes nothing.
            self._last_reprocess_scan = time.monotonic()

    def _write_no_manifest_attention(self, summary: dict) -> None:
        """Rewrite this machine's list of filed videos with no processing
        manifest (attention/<host>_filed_without_manifest.json) from a version
        scan's summary. Defined here on the base class, not on the processing
        role only, because every role that runs the version scan calls it --
        a pose node with also_process on runs the scan too, and a missing
        method there would abort the scan before it asks for re-poses. It is
        rewritten so a video that has since been given a manifest
        leaves the list. Left alone when the scan could not list the archive
        (summary 'no_manifest_listed' False): then every filed video looks
        manifest-less and the list would be a guess. Never raises."""
        try:
            if not summary.get('no_manifest_listed') or not Paths.NAS_ROOT:
                return
            from mousereach.watcher.attention import write_list
            from mousereach.watcher.reprocessor import (
                NO_MANIFEST_KIND, no_manifest_attention_items)
            write_list(Paths.NAS_ROOT, self.hostname, NO_MANIFEST_KIND,
                       no_manifest_attention_items(summary.get('no_manifest_videos') or []))
        except Exception as e:
            logger.warning(f"could not rewrite the filed-without-manifest list: {e}")

    # Whether the version scan on this node may register disk-archived videos
    # that have no row here. True for the processing role, whose ledger is
    # meant to cover the whole archive; False for a GPU node that also
    # processes, which scans only what it archived itself.
    adopts_orphans = True
    # Whether this node can drain an 'outdated' row whose scope is narrower
    # than 'full' (re-run from segmentation/reach/outcome/kinematics against
    # an existing pose). The processing role can; a GPU node that also
    # processes has no such handler yet, so its scan marks only the rows
    # that need a NEW pose -- the ones its own GPU can do something about.
    reprocesses_partial = True
    # Whether this role may read Processing/Posed (Paths.DLC_STAGING) when it
    # reasons about re-pose requests. True only for the processing role, whose
    # intake that folder is. A GPU node that also processes runs the same
    # publish pass, and must not narrow its rows or close its requests on the
    # strength of a pose that is on its way into the processing server
    # (watcher/locate.py docstring).
    reads_pose_staging = True

    def _publish_repose_requests(self) -> None:
        """Ask a GPU node, over shared storage, for a new pose for every row
        parked 'outdated' with scope 'full' (watcher/repose.py). Runs right
        after each version scan; a row whose new pose is already staged or
        archived, or whose request is already out, costs one lookup."""
        from mousereach.watcher import repose
        try:
            rows = [v for v in self.db.get_videos_in_state('outdated')
                    if (v.get('reprocess_scope') or '') == 'full']
        except Exception as e:
            logger.debug(f"could not list outdated rows for re-pose requests: {e}")
            return
        # No GPU pose is asked for a publication-locked video: its re-run
        # would be refused anyway (_reprocess_video).
        from mousereach.watcher.db import crystallized_refusal
        rows = [v for v in rows
                if not crystallized_refusal(self.db, v['video_id'], "re-posed")]
        # Runs with an empty list too: the pass also withdraws requests whose
        # row has since healed and returns claims nobody heartbeats.
        latched = getattr(self, '_repose_latched', None)
        if latched is None:
            latched = self._repose_latched = set()
        # False = do not read staging at all (see reads_pose_staging).
        staging = Paths.DLC_STAGING if self.reads_pose_staging else False
        try:
            repose.publish_pending(self.db, rows, hostname=self.hostname,
                                   staging_dir=staging, latched=latched)
        except Exception as e:
            logger.warning(f"Re-pose request pass failed (non-fatal): {e}")

    # =========================================================================
    # ABSTRACT METHODS (subclasses must implement)
    # =========================================================================

    def _scan_phase(self):
        """Discover new work. Called once per cycle."""
        raise NotImplementedError

    # Set on the two halves of a single machine's automatic watcher
    # (watcher/pose_first.py): the shared order-of-work record and which half
    # this is. None everywhere else.
    pose_first = None
    pose_first_side = None

    def _get_next_work_item(self):
        """Return the next work dict, or None when there is nothing to do.

        TWO PASSES, and why:

        Some work is worth doing but must never take a machine that could be
        doing something else -- on this pipeline, the Easy and Flat tray
        sessions, where the divot is level with the scoring area, a displaced
        pellet can be retried, and a per-pellet outcome is not a meaningful
        unit. Those sessions are wanted for session-level measures, and wanted
        LAST.

        A preference INSIDE one bucket cannot express that: the buckets are a
        fixed order (finish, then take in, then run, then re-run), so a
        deferred video sitting in an earlier bucket would still beat a
        preferred one in a later bucket. So the bucket sequence runs twice.
        The first pass may not ADMIT deferred work onto this node; only if
        every bucket comes back empty -- the definition of an idle node --
        does the second pass allow it.

        ADMIT, NOT EVERYTHING. Only the buckets that bring NEW work onto this
        node are held back (see the ADMIT/DRAIN split in each role's
        _select_work_item). The buckets that finish work already sitting on
        this node's disk always run, on both passes. Two reasons, both
        observed:

          * A gated intake bucket is visited BEFORE the pipeline bucket that
            drains it, so an idle node would copy a whole cap's worth of
            deferred videos onto local disk before analysing one of them.
            With intake gated and the pipeline ungated, one deferred video is
            taken in, and the next cycle finishes it before another is taken.

          * Gating the drain buckets strands data. A deferred video already on
            local disk would never be analysed while any other work exists
            anywhere, it would hold a slot against max_local_pending forever,
            and that throttles intake of the work we actually wanted first.
            A node with a backlog is never idle, so "later" means "never".

        "Do not take on new low-priority work" is the policy. "Refuse to
        finish low-priority work already on your disk" never was.

        Cost: one extra sweep of the work queries on an otherwise idle cycle.
        Nothing is picked twice -- the first pass returned None.
        """
        work = self._select_work_item(admit_deferred=False)
        if work is None:
            work = self._select_work_item(admit_deferred=True)
        if self.pose_first is not None:
            if self.pose_first_side == pose_first.POSING:
                self.pose_first.pose_picked(work)
            else:
                self.pose_first.pipeline_picked(work)
        return work

    def _select_work_item(self, admit_deferred: bool = True):
        """One pass over this role's work buckets. Return a work dict or None.

        admit_deferred=False means "do not take deferred work ONTO this node
        on this pass". It applies only to the buckets that admit new work;
        the buckets that drain work already here ignore it. Subclasses
        implement this; _get_next_work_item above calls it, so no role can
        forget the second pass.
        """
        raise NotImplementedError

    def _dispatch_work(self, work: dict):
        """Route work to handler."""
        raise NotImplementedError

    def dry_run(self):
        """Scan without processing. Show what would be done."""
        raise NotImplementedError

    # =========================================================================
    # PRIORITY ANIMAL
    # =========================================================================

    def _get_priority_animal(self) -> Optional[str]:
        """
        Read priority animal from file, if set.

        The priority animal file is written by 'mousereach-watch-prioritize'
        and causes the watcher to prefer that animal's videos in all work queues.

        Returns:
            Animal ID string (e.g. "CNT0107") or None
        """
        # The one reading of the file (watcher/priority_animal.py), shared with
        # the command and the Run Pipeline tab that set it. As before, an
        # unconfigured processing root raises; an unreadable file reads as none.
        from mousereach.watcher.priority_animal import current_priority
        return (current_priority(require_processing_root()) or {}).get('animal_id')

    def _matches_priority(self, item: dict, priority_animal: str,
                          animal_field: str) -> bool:
        """Check if a work item belongs to the priority animal."""
        animal_value = item.get(animal_field) or ''
        if ',' in animal_value:
            return priority_animal in animal_value.split(',')
        return animal_value == priority_animal

    # How often a running watcher re-resolves the lab's order.
    PRIORITY_REREAD_S = 60

    @property
    def work_priority(self):
        """The lab's ordering policy, re-resolved at most once a minute.

        The shared priority_order.json on the pipeline drive first, then this
        machine's own watcher.work_priority, then the shipped default -- one
        order for the whole lab, so the processing side and the human review
        tools cannot disagree about what matters.

        Re-resolved while running, not once per process, so an edit -- including a Save in the priority panel,
        which says machines pick it up within a minute -- reached a watcher
        only when it was restarted. The order is logged at the first resolve
        and again whenever it changes, not every minute.

        Read lazily rather than in __init__ so that an unreadable or malformed
        setting cannot stop a node from starting: the policy falls back to the
        shipped default and complains in the log. See watcher/work_priority.py
        for why this is a preference with a default and not a location with a
        hard stop.
        """
        policy = getattr(self, "_work_priority", None)
        now = time.monotonic()
        if (policy is None
                or now - getattr(self, "_work_priority_at", 0.0) >= self.PRIORITY_REREAD_S):
            fresh = load_lab_policy(getattr(self.config, "work_priority", None))
            self._work_priority_at = now
            if (policy is None or fresh.describe() != policy.describe()
                    or fresh.complaints != policy.complaints):
                for complaint in fresh.complaints:
                    logger.warning("%s. To fix: %s", complaint, LAB_PRIORITY_HINT)
                for line in fresh.describe():
                    logger.info("Work priority%s -- %s",
                                "" if policy is None else " (changed)", line)
            self._work_priority = policy = fresh
        return policy

    def _pick_from_pool(self, items: list, priority_animal: Optional[str],
                        animal_field: str, is_collage: bool = False,
                        allow_deferred: bool = True,
                        randomize: bool = True):
        """
        Pick one work item out of a bucket, or None if this pass can take none.

        THIS CAN RETURN None ON A NON-EMPTY BUCKET, which the old contract
        ("None only when items is empty") did not: a bucket holding nothing but
        deferred work yields nothing when allow_deferred is False. Every call
        site must test the result -- picking blind would crash the work loop on
        pick['video_id'] every cycle.

        Order of operations, fixed here so it is stated once instead of
        emerging from five call sites:

          1. PRIORITY ANIMAL narrowing. mousereach-watch-prioritize is a person
             saying "this animal, now". It is explicit, temporary and manual,
             and it outranks both standing policies below, the deferral
             included: if the only work for the requested animal is an Easy
             video, the operator gets that video, and a log line says why. The
             alternative is a button that silently does nothing for a rehab
             animal, which is the kind of silent failure this pipeline is not
             allowed to have.
          2. DEFERRAL, when the caller passes allow_deferred=False. Only the
             buckets that ADMIT new work onto this node do that; see the
             ADMIT/DRAIN split in each role's _select_work_item.
          3. CONFIGURED ORDER. The first tier with any candidate wins; the
             choice is made among that tier only. Items in no tier are last,
             so no configuration can make work unreachable.
          4. Tie-break: random within the tier -- several nodes share these
             pools, so random spreads them -- or the database's own order,
             created_at DESC (newest first), where the caller asks for it.

        Args:
            items: All items in this work bucket
            priority_animal: Animal ID to prefer, or None
            animal_field: DB field containing animal ID(s)
            is_collage: True if items are collages (filename-based tray check)
            allow_deferred: False to hide the policy's deferred work this pass
            randomize: False to keep the database's own order within a tier

        Returns:
            Selected item dict, or None
        """
        if not items:
            return None

        policy = self.work_priority

        # 1. Priority animal -- an explicit human override.
        forced_by_operator = False
        if priority_animal:
            preferred = [i for i in items if self._matches_priority(i, priority_animal, animal_field)]
            if preferred:
                items = preferred  # Only pick from preferred
                forced_by_operator = True

        # 2. Deferral (admitting buckets, first pass only).
        if not allow_deferred:
            if forced_by_operator:
                deferred = [i for i in items
                            if policy.is_deferred(i, is_collage=is_collage)]
                if deferred and not getattr(self, "_logged_priority_over_idle", False):
                    # Latched for the life of the process, so it cannot fire
                    # twice in one cycle even though this runs on both passes.
                    self._logged_priority_over_idle = True
                    logger.info(
                        "Priority animal %s: %d item(s) that would normally wait for "
                        "an idle node are being taken on now because the priority "
                        "animal was set by hand (%s). Clear it to restore the normal "
                        "order.",
                        priority_animal, len(deferred),
                        ", ".join(str(i.get("video_id") or i.get("filename"))
                                  for i in deferred[:5]))
            else:
                items = [i for i in items
                         if not policy.is_deferred(i, is_collage=is_collage)]
                if not items:
                    return None

        # 3. Configured order: first tier with a candidate wins.
        tiered = [(policy.tier(i, is_collage=is_collage), i) for i in items]
        best = min(tier for tier, _ in tiered)
        candidates = [i for tier, i in tiered if tier == best]

        # 4. Tie-break.
        return random.choice(candidates) if randomize else candidates[0]

    # =========================================================================
    # UTILITIES
    # =========================================================================

    def _get_associated_files(self, directory: Path, video_id: str) -> list:
        """Get all files associated with a video (mp4, h5, csv, etc.).

        A file still being written under a temporary name (staging writes
        <name>.part and renames when complete) is not one of them.

        The name is tested BEFORE asking whether the entry is a file, and the
        listing's own entry answers that (no extra round trip on Windows).
        WHY: intake runs this on the posed-video folder, which holds every
        posed video waiting for analysis with its pose files -- thousands of
        entries -- and asking the share "is this a file?" for every
        one of them before looking at the name costs minutes per video, of an
        intake whose copying takes seconds."""
        files = []
        try:
            # Only names that start with the video's id are asked of the
            # folder (fsutil.entries_starting_with): the posed folder holds
            # every posed video, and reading all of it for one video cost
            # more than the filing it belongs to.
            for entry in entries_starting_with(directory, video_id):
                name = entry.name
                # is_file_of_video: the shared rule -- not another
                # video whose stem begins with this one (_P1 / _P10).
                if (is_file_of_video(name, video_id)
                        and entry.is_file()):
                    files.append(Path(entry.path))
        except FileNotFoundError:
            return []
        return files

    def _set_aside_stale_manifest(self, directory: Path, video_id: str, error) -> None:
        """A run could not write its processing manifest: move the one already
        on disk out of the video's file set, so it cannot pass for this run.

        WHY: a manifest left over from an earlier run (a returned review bundle
        keeps its <stem>_processing_manifest.json) would otherwise be stamped
        by record_kinematic_version and archived as the provenance of outputs
        it does not describe -- and reconcile would read the video as current.
        With no manifest of this run the video is not filed: _make_features
        holds it as failed ("no provenance manifest of this run") and the
        failed-video retry runs it again.
        Moved into a _stale_manifests/ subfolder (never deleted): archiving
        takes only the stem's files at the top of the folder.
        """
        logger.error(f"Manifest creation failed for {video_id}: {error}")
        old = Path(directory) / f"{video_id}_processing_manifest.json"
        if not old.is_file():
            return
        try:
            aside = Path(directory) / "_stale_manifests"
            aside.mkdir(parents=True, exist_ok=True)
            dest = aside / f"{video_id}_processing_manifest.{datetime.now():%Y%m%d_%H%M%S}.json"
            old.replace(dest)
            logger.error(f"{video_id}: set the previous run's processing manifest "
                         f"aside ({dest}); this run has none, so it will read as "
                         f"not current until it is re-run")
        except OSError as e:
            logger.error(f"{video_id}: could not set the stale processing manifest "
                         f"aside ({e}); it may be archived as this run's provenance")

    def shutdown(self):
        """Graceful shutdown."""
        logger.info(f"{self.__class__.__name__} shutting down gracefully")
        try:
            if self.working_dir.exists():
                for file_path in self.working_dir.iterdir():
                    if file_path.is_file():
                        file_path.unlink()
                        logger.debug(f"Cleaned up: {file_path.name}")
        except Exception as e:
            logger.warning(f"Cleanup failed: {e}")


# =============================================================================
# DLC ORCHESTRATOR (GPU node)
# =============================================================================

class DLCOrchestrator(BaseOrchestrator):
    """
    GPU-node (DLC) orchestrator.

    Processes one collage at a time:
    - Scans NAS for new collages
    - Crops to singles
    - Runs DLC inference on each single
    - Stages video+h5 back to NAS for the processing PC
    """

    # A GPU node scans only what it archived itself, and marks only the rows
    # that need a new pose (see BaseOrchestrator).
    adopts_orphans = False
    reprocesses_partial = False
    reads_pose_staging = False

    # How often a node whose coordination database failed tries it again.
    # WHY retry at all: a node that started while the share was still coming up
    # would crop nothing until someone restarted it, silently.
    # Minutes, not seconds: each try opens a database over the share.
    _COORDINATOR_RETRY_S = 300
    # While claims stay unavailable the WARNING repeats this often, so the
    # condition is never one line long gone from view.
    _CLAIMS_UNAVAILABLE_REWARN_S = 3600
    # A collage another host is cropping right now is asked about again after
    # this long. WHY not park it for good: the holder may fail and release, or
    # go stale, and only a node that asks again can then crop it. WHY not every
    # poll: each lost claim is a round trip to the share and a no-progress
    # dispatch. A crop takes minutes to an hour or two.
    _CLAIM_RECHECK_S = 1800

    # This role is the only one that poses and the only one that crops, so it
    # is the only one that can leave a video in 'dlc_running' or a collage in
    # 'cropping'. Reclaiming a pose is what stops a stopped watcher from
    # stranding one: 'dlc_running' -> 'dlc_queued' is a legal transition, and
    # the transition table's own note calls it "re-queue on interrupt".
    #
    # These stay OFF the base class on purpose. The processing role has no
    # GPU and never selects 'dlc_queued', so reclaiming a pose there would
    # swap one dead end for another.
    _ORPHANED_VIDEO_STATES = {
        'archiving': 'processed',
        'dlc_running': 'dlc_queued',
    }
    _ORPHANED_COLLAGE_STATES = {
        'cropping': 'stable',
    }

    def _reclaim_orphaned_work(self) -> dict:
        """Stop any pose a dead watcher left running, THEN requeue its video.

        WHY first: with recording programs configured a pose runs in a child
        process (dlc/core/interruptible.py). On Windows that child dies with
        the watcher, but where it could not be tied to it, it can outlive a
        watcher that was closed or crashed. Requeuing its video while it still
        runs would start a second pose of the same video, into the same files,
        on the same GPU. Only done when programs are configured, because only
        then can such a child exist -- and listing processes is slow on a
        busy machine.
        """
        if getattr(getattr(self, 'config', None), 'pause_while_running', None):
            try:
                from mousereach.dlc.core.interruptible import kill_orphaned_workers
                kill_orphaned_workers()
            except Exception as e:
                logger.warning(f"Could not check for poses left running by an "
                               f"earlier watcher: {e}")
        reclaimed = super()._reclaim_orphaned_work()
        self._set_aside_finished_copies()
        self._put_missing_on_shared_record()
        self._seed_unsynced_collage_claims()
        return reclaimed

    # A row in one of these states is a video this node has no work left on.
    _FINISHED_STATES = ("archived", "outdated", "crystallized")

    def __init__(self, config: WatcherConfig, db: WatcherDB):
        super().__init__(config, db)

        # A GPU node that also processes IS the processing role for what it
        # archives: it runs the version scan over its own rows and publishes
        # re-pose requests it then consumes itself next poll. That is how a
        # lab with one GPU PC and a shared drive keeps its archive current.
        # (Rows it marks with a narrower scope are held and named; this role
        # has no post-DLC reprocess handler yet.)
        # NOT beside a processing server: that machine's version scan covers
        # the whole archive, and a second one would publish re-pose requests
        # beside its own.
        self.handles_reprocessing = False
        if config.also_process:
            from mousereach.watcher.db_location import reprocessing_authority
            self.handles_reprocessing, why = reprocessing_authority(config)
            if not self.handles_reprocessing:
                logger.info("Version scan off on this PC: %s", why)

        # Staging directory on NAS for processing PC to pick up
        self.staging_dir = Paths.DLC_STAGING
        if self.staging_dir:
            self.staging_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Staging directory: {self.staging_dir}")

        # --- Cross-PC coordination via the shared watcher_central.db ---
        # WHY the failure is RECORDED and not just left as coordinator=None:
        # None meaning "crop without a claim" would let a node whose share
        # blinked at startup crop every collage other nodes were also
        # cropping. The collage handler refuses to crop without a working
        # coordinator (see _hold_collage_claim) and says why, once, using the
        # reason kept here. Restore and recovery are separate steps on purpose:
        # neither is needed for a claim, so neither may switch claims off.
        self.coordinator = None
        self._coordinator_init_error = None
        try:
            from mousereach.watcher.coordination import (
                PipelineCoordinator, restore_db, backup_db
            )
            self._backup_db = backup_db
            self._restore_db = restore_db
        except Exception as e:
            PipelineCoordinator = None
            self._coordinator_init_error = f"{type(e).__name__}: {e}"

        if PipelineCoordinator is not None:
            # Quick-restore watcher.db from NAS backup if local is empty
            try:
                nas_root = Paths.NAS_ROOT
                if nas_root:
                    restore_db(db.db_path, nas_root, self.hostname)
            except Exception as e:
                logger.warning(f"watcher.db restore from the shared drive skipped: {e}")

            try:
                coordinator = PipelineCoordinator()
                coordinator.ensure_tables()
                self.coordinator = coordinator
            except Exception as e:
                self._coordinator_init_error = f"{type(e).__name__}: {e}"

        if self.coordinator is not None:
            try:
                self.coordinator.recover_local_db(db, self.hostname)
                logger.info("Startup recovery from the coordination database complete")
            except Exception as e:
                logger.warning(f"Cross-node recovery skipped: {e}")
        else:
            self._coordinator_last_attempt = time.monotonic()
            self._coordinator_unavailable_since = datetime.now().isoformat(timespec='seconds')
            logger.warning(
                "Collage coordination database unavailable (%s). Posing and "
                "staging continue, but this node crops no collage until the "
                "database answers; it is tried again every %d minutes.",
                self._coordinator_init_error, self._COORDINATOR_RETRY_S // 60)

        # Scan local DLC_Queue for orphaned files not in DB
        self._recover_local_dlc_queue()

    # =========================================================================
    # COORDINATION HELPERS
    # =========================================================================

    def _sync_to_connectome(self, video_id, state, **kwargs):
        """Write this video's state to the shared record (watcher_central.db).

        A failure no longer just disappears: the latest state of each video
        whose write failed is kept and retried at the start of every scan
        (_retry_failed_shared_writes), and at startup any video this node has
        that the shared record lacks entirely is put on record
        (_put_missing_on_shared_record). WHY: the writes failed whenever the
        shared database was locked, nothing retried them, and the record fell
        behind for good -- a GPU PC found a collage whose 8 singles all existed
        but only 3 were on record a day after the 10-21 lock failures. Other
        nodes read that record before cutting a collage, so a missing child is
        a collage another node may cut and pose a second time.

        With NO coordinator (the shared database did not answer at startup and
        has not been reached since) the write is QUEUED, not dropped. WHY:
        returning before queuing would lose every
        state change between a failed startup connect and the reconnect
        for good -- a hand-off and the next pose start went unrecorded.
        The reconnect (_retry_coordinator) then lands the queue
        at the next scan and reconciles this host's rows from the local
        database (_put_missing_on_shared_record), which is the durable copy.
        """
        pending = self._failed_shared_writes()
        if not self.coordinator:
            pending[video_id] = (state, dict(kwargs), datetime.now().isoformat())
            logger.debug(f"Shared record unavailable; {video_id} -> {state} queued "
                         f"({len(pending)} write(s) wait for the reconnect)")
            return
        try:
            self.coordinator.sync_video_state(video_id, self.hostname, state, **kwargs)
            pending.pop(video_id, None)       # a newer write supersedes a failed one
        except Exception as e:
            pending[video_id] = (state, dict(kwargs), datetime.now().isoformat())
            logger.debug(f"Shared-record write failed for {video_id} ({e}); "
                         f"retried at the next scan")

    def _failed_shared_writes(self) -> dict:
        """{video_id: (state, kwargs, attempted_at)} of writes still to retry."""
        pending = getattr(self, '_pending_shared_writes', None)
        if pending is None:
            pending = self._pending_shared_writes = {}
        return pending

    def _retry_failed_shared_writes(self) -> int:
        """Retry the failed shared-record writes, oldest first; stop at the first
        failure (the record is still unavailable). Returns how many landed.
        A retry never replaces a row updated since the original attempt."""
        pending = self._failed_shared_writes()
        if not pending or not self.coordinator:
            return 0
        landed = 0
        for video_id, (state, kwargs, attempted_at) in sorted(
                pending.items(), key=lambda kv: kv[1][2]):
            try:
                self.coordinator.sync_video_state_unless_newer(
                    video_id, self.hostname, state, attempted_at, **kwargs)
            except Exception as e:
                logger.debug(f"Shared record still unavailable ({e}); "
                             f"{len(pending)} write(s) wait for the next scan")
                break
            pending.pop(video_id, None)
            landed += 1
        if landed:
            logger.info(f"Shared record: {landed} earlier failed write(s) landed"
                        + (f", {len(pending)} still waiting" if pending else ""))
        return landed

    # States this node writes to the shared record as a video moves through it.
    _SHARED_RECORD_STATES = ('validated', 'dlc_queued', 'dlc_running', 'dlc_complete',
                             'processed', 'archived')

    # A fill the shared record interrupted is resumed by a later scan, at most
    # this often (see _finish_shared_record_fill).
    _SHARED_FILL_RETRY_S = 600

    def _put_missing_on_shared_record(self) -> int:
        """Bring the shared record up to date with this node's local database
        (see _sync_to_connectome for why): put on record every video this node
        has that the record lacks entirely, and correct every row of THIS host
        whose state is behind the local one. Rows another host owns are never
        touched. Runs at startup and after every reconnect; if the record is
        unavailable, or unavailable part-way, the fill is marked unfinished and
        a later scan resumes it (_finish_shared_record_fill) -- not waiting
        for the next restart, which would leave a node hundreds of videos off. Written in batches (insert_video_states_if_absent): one
        row per connection opened the shared file hundreds of times in seconds.
        Never raises; returns how many rows were added or corrected.

        WHY rows that are behind are corrected too:
        a write that fails just before the watcher stops is lost with the
        process, and the old fill only added rows that were missing entirely,
        so a video whose row existed stayed wrong for good -- a video posed and
        handed off at 10:59 was still on record as "posing" an hour later. The
        local database is the durable copy; the record is brought to it with
        sync_video_state_unless_newer, so a row updated since (by this host's
        later write or another host's) is left alone."""
        if not getattr(self, 'coordinator', None):
            # Could not run at all: remember to, so the reconnect's next scan
            # runs it (not return 0 and forget).
            self._shared_fill_pending = True
            return 0
        self._shared_fill_attempted = time.monotonic()
        try:
            on_record = self.coordinator.get_all_video_states()
        except Exception as e:
            self._shared_fill_pending = True
            logger.warning(f"Could not read the shared record to fill in missing "
                           f"videos ({e}); a later scan tries again")
            return 0
        missing, behind = [], []
        for state in self._SHARED_RECORD_STATES:
            try:
                rows = self.db.get_videos_in_state(state)
            except Exception as err:
                logger.warning("Could not read this node's %s videos, so the shared record was not brought up to date for them: %s", state, err)
                continue
            for row in rows:
                local = {
                    'video_id': row['video_id'], 'hostname': self.hostname,
                    'state': state,
                    'updated_at': row.get('updated_at') or datetime.now().isoformat(),
                    'collage_id': row.get('collage_id'),
                    'source_path': row.get('current_path') or row.get('source_path'),
                }
                shared = on_record.get(row['video_id'])
                if shared is None:
                    missing.append(local)
                elif (shared.get('hostname') == self.hostname
                        and shared.get('state') != state):
                    behind.append(local)
        if not missing and not behind:
            self._shared_fill_pending = False
            return 0
        added = corrected = 0
        try:
            if missing:
                added = self.coordinator.insert_video_states_if_absent(missing)
            for local in behind:
                if self.coordinator.sync_video_state_unless_newer(
                        local['video_id'], self.hostname, local['state'],
                        local['updated_at'], collage_id=local['collage_id'],
                        source_path=local['source_path']):
                    corrected += 1
        except Exception as e:
            self._shared_fill_pending = True
            logger.warning(f"The shared record became unavailable while filling in "
                           f"{len(missing)} missing and {len(behind)} out-of-date "
                           f"video(s) ({e}); what was written stays, and a later scan "
                           f"finishes the rest")
            return added + corrected
        self._shared_fill_pending = False
        logger.info(f"Shared record brought up to date from this node's database: "
                    f"{added} video(s) put on record that it lacked, {corrected} of "
                    f"{len(behind)} out-of-date row(s) of this host corrected "
                    f"(earlier writes had failed)")
        return added + corrected

    def _finish_shared_record_fill(self) -> int:
        """Resume a fill the shared record interrupted, at most once every
        _SHARED_FILL_RETRY_S. Returns how many were added this time."""
        if not getattr(self, '_shared_fill_pending', False):
            return 0
        last = getattr(self, '_shared_fill_attempted', 0.0)
        if time.monotonic() - last < self._SHARED_FILL_RETRY_S:
            return 0
        return self._put_missing_on_shared_record()

    def _backup_local_db(self):
        """Best-effort backup of local watcher.db to NAS."""
        try:
            nas_root = Paths.NAS_ROOT
            if nas_root and hasattr(self, '_backup_db'):
                self._backup_db(self.db.db_path, nas_root, self.hostname)
        except Exception as e:
            logger.debug(f"DB backup failed (non-fatal): {e}")

    # =========================================================================
    # FINISHED OR HELD: never pose (or crop for) a video that needs no pose
    # =========================================================================

    def _already_done_or_held(self, video_id: str) -> Optional[Tuple[str, str]]:
        """Is this video finished, or held for a person? ``(state, reason)`` if
        so, None if it genuinely still needs a pose. The rule lives in
        locate.held_or_filed_on_share (the processing server's posed-folder
        scan asks it too); its docstring says why the shared drive, not this
        node's database, is asked. Never raises."""
        return held_or_filed_on_share(video_id)

    def _record_finished_child(self, video_id: str, verdict: Tuple[str, str],
                               collage_filename: str, metadata: dict) -> bool:
        """Record a collage child that needs no pose in the state the shared
        drive says it is in. True if this node's row was set.

        A child whose row here has already moved past discovery is left
        alone: that row is this node's own history of the video (in flight,
        archived, held) and is at least as informative. Only a row that is
        new, 'validated', 'failed' or 'unresolvable' is corrected.

        No file path is recorded (NO_FILE_HERE, as cross-node recovery does for
        finished videos): the crop in the working folder is deleted with the
        rest, and nothing reads a finished row's path.
        """
        state, reason = verdict
        row = self.db.get_video(video_id)
        if row is None:
            self.db.register_video(
                video_id=video_id,
                source_path=getattr(self.db, 'NO_FILE_HERE', '(no file on this node)'),
                collage_id=collage_filename,
                **{k: v for k, v in metadata.items() if v is not None})
            prior = 'discovered'
        else:
            prior = row.get('state')
        if prior not in ('discovered', 'validated', 'failed', 'unresolvable'):
            logger.info(f"{video_id}: {reason}; its row here is already '{prior}', "
                        f"left as it is")
            return False
        self.db.force_state(
            video_id, state,
            reason=f"{reason}; recorded instead of queuing it for DLC from "
                   f"collage {collage_filename}")
        self.db.log_step(video_id, 'crop', 'skipped', message=reason)
        logger.info(f"{video_id}: {reason}; recorded as '{state}', not queued for DLC")
        return True

    @staticmethod
    def _child_metadata(video_id: str, animal_id: str, position, collage_data: dict) -> dict:
        """The columns a cropped child is registered with, from its names."""
        parsed_animal = AnimalID.parse(animal_id) if animal_id else {}
        tray_info = parse_tray_type(f"{video_id}.mp4")
        return {
            'date': collage_data.get('date'),
            'animal_id': animal_id,
            'experiment': parsed_animal.get('experiment'),
            'cohort': parsed_animal.get('cohort'),
            'subject': parsed_animal.get('subject'),
            'tray_type': tray_info.get('tray_type'),
            'tray_position': position,
        }

    # =========================================================================
    # COLLAGE CLAIMS: fail closed
    # =========================================================================

    def _warn_collage_claims_unavailable(self) -> None:
        """Say that this node crops nothing, and why -- once, then again every
        _CLAIMS_UNAVAILABLE_REWARN_S for as long as it lasts."""
        now = time.monotonic()
        last = getattr(self, '_claims_unavailable_warned_at', None)
        if last is not None and now - last < self._CLAIMS_UNAVAILABLE_REWARN_S:
            return
        self._claims_unavailable_warned_at = now
        since = getattr(self, '_coordinator_unavailable_since', None)
        logger.warning(
            "Collage claims are unavailable on this node%s (%s). No collage is "
            "cropped here until the central database (watcher_central.db on the "
            "shared drive) answers; it is tried again every %d minutes. WHY: "
            "without a claim, every GPU node sharing the intake folder can crop "
            "the same collage and pose its children twice.",
            f" since {since}" if since else "",
            getattr(self, '_coordinator_init_error', None)
            or "the coordination database did not start",
            self._COORDINATOR_RETRY_S // 60)

    def _retry_coordinator(self) -> bool:
        """True when a coordinator is available, trying to build one again if
        the constructor's attempt failed and _COORDINATOR_RETRY_S has passed.

        Only a RECORDED startup failure is retried: a node built without the
        constructor, or one whose coordinator was switched off on purpose, is
        left as it is. Cross-node recovery is NOT run here -- it rewrites rows
        at startup, before work begins, and must not run under live work; it
        runs at the next restart.
        """
        if getattr(self, 'coordinator', None) is not None:
            return True
        if getattr(self, '_coordinator_init_error', None) is None:
            return False
        now = time.monotonic()
        last = getattr(self, '_coordinator_last_attempt', None)
        if last is not None and now - last < self._COORDINATOR_RETRY_S:
            return False
        self._coordinator_last_attempt = now
        try:
            from mousereach.watcher.coordination import PipelineCoordinator
            coordinator = PipelineCoordinator()
            coordinator.ensure_tables()
        except Exception as e:
            self._coordinator_init_error = f"{type(e).__name__}: {e}"
            logger.debug(f"coordination database still unavailable: {e}")
            return False
        since = getattr(self, '_coordinator_unavailable_since', None)
        self.coordinator = coordinator
        self._coordinator_init_error = None
        self._coordinator_unavailable_since = None
        # Look again for 'cropped' marks owed to the shared claim table: any
        # crop finished while it was unreachable (_seed_unsynced_collage_claims).
        self._unsynced_claims_seeded = False
        self._claims_unavailable_warned_at = None
        # Everything this node did while the record was unreachable is in its
        # local database and in the queue of failed writes; the next scan
        # lands the queue and reconciles this host's rows
        # (_put_missing_on_shared_record), without waiting out the fill's
        # usual cadence.
        self._shared_fill_pending = True
        self._shared_fill_attempted = 0.0
        logger.info(
            "Collage coordination database is available again%s; this node crops "
            "collages again and brings its rows on the shared record up to date at "
            "the next scan. Cross-node recovery runs at the next watcher restart.",
            f" (unavailable since {since})" if since else "")
        return True

    def _claim_backoff_active(self, collage_filename: str) -> bool:
        """True while this node waits before asking about a collage another
        host was cropping (see _park_collage_claimed_elsewhere)."""
        until = getattr(self, '_claim_backoff', {}).get(collage_filename)
        return until is not None and time.monotonic() < until

    def _hold_collage_claim(self, collage_filename: str) -> bool:
        """True only when THIS node holds the shared claim on the collage.

        Fails closed on every path. The claim is the only thing stopping
        several GPU nodes from cropping one collage and each posing its
        children (~14 GPU-minutes a child, then duplicate processing and
        archiving downstream); skipping a poll costs nothing, because the
        collage is still in the intake folder next poll.

          * no coordinator (it failed to start): try it again when the retry
            interval has passed (_retry_coordinator); otherwise do not crop,
            with a WARNING repeated while it lasts.
          * the claim call raised (share or database trouble): do not crop;
            one WARNING per collage per outage (a successful check on that
            collage re-arms it); the row stays 'stable', so the next poll
            tries again.
          * another host holds the claim: see _park_collage_claimed_elsewhere.
        """
        if not self._retry_coordinator():
            self._warn_collage_claims_unavailable()
            return False
        coordinator = self.coordinator
        warned = getattr(self, '_claim_error_warned', None)
        if warned is None:
            warned = self._claim_error_warned = set()
        try:
            held = coordinator.try_claim_collage(collage_filename, self.hostname)
        except Exception as e:
            if collage_filename not in warned:
                warned.add(collage_filename)
                logger.warning(
                    f"Collage {collage_filename}: could not check the shared claim "
                    f"({type(e).__name__}: {e}); not cropping it this poll. It "
                    f"stays queued and is tried again next poll.")
            return False
        # The check worked: a later outage must warn again for this collage.
        warned.discard(collage_filename)
        if not held:
            self._park_collage_claimed_elsewhere(collage_filename)
            return False
        getattr(self, '_claim_backoff', {}).pop(collage_filename, None)
        self._note_stuck_collage_claim(collage_filename, None)
        return True

    def _park_collage_claimed_elsewhere(self, collage_filename: str) -> None:
        """Another node holds the claim: stop this node re-picking the collage.

        WHY park rather than just return: the row stayed 'stable', so the loop
        picked the same collage again on the very next pass, lost the claim
        again, and copied the whole local watcher.db to the share after each
        attempt.

        Two cases, told apart by the shared claim row:

          * the crop there FINISHED ('cropped'/'archived'): this node's row is
            set to 'cropped' for good, with the holder named in the collage's
            processing log (step 'claim', status 'skipped'). That is the truth
            -- the collage has been cropped, just not here.
          * the claim is live, stale-but-refused, or could not be read: the row
            stays 'stable' and this node does not ask about it again for
            _CLAIM_RECHECK_S. WHY not 'cropped': a claim can still be released
            after a failed crop, or taken over once stale, and a node that had
            parked the collage for good would never crop it then -- with two or
            three GPU nodes, that was every node that had looked (G2's "blocked
            forever", just moved).
        """
        claim = None
        try:
            claim = self.coordinator.get_collage_claim(collage_filename)
        except Exception as e:
            logger.debug(f"could not read who holds {collage_filename}: {e}")
        claim = claim or {}
        holder = claim.get('hostname') or "another node"
        state = claim.get('state')
        if state in ('cropped', 'archived'):
            self._note_stuck_collage_claim(collage_filename, None)
            reason = (f"already cropped by {holder} (shared claim is '{state}'); "
                      f"not cropped again here")
            try:
                self.db.force_collage_state(collage_filename, 'cropped')
                self.db.log_step(collage_filename, 'claim', 'skipped', message=reason)
            except Exception as e:
                logger.warning(f"Collage {collage_filename}: {reason}, but its row here "
                               f"could not be recorded ({e})")
                return
            logger.info(f"Collage {collage_filename}: {reason}; recorded here as 'cropped'")
            return

        # A 'cropping' claim of another node that is older than
        # COLLAGE_CLAIM_STALE_S and was still not taken over: the takeover
        # refused it because children of the collage are on record
        # (coordination.try_claim_collage). It waits for its holder for ever,
        # so it is listed for a person; any other claim is not (or no longer).
        stuck = (state == 'cropping' and claim.get('hostname')
                 and claim.get('hostname') != self.hostname
                 and self._claim_is_stale(claim))
        self._note_stuck_collage_claim(collage_filename, claim if stuck else None)

        backoff = getattr(self, '_claim_backoff', None)
        if backoff is None:
            backoff = self._claim_backoff = {}
        backoff[collage_filename] = time.monotonic() + self._CLAIM_RECHECK_S
        reason = (f"claimed by {holder} (shared claim is '{state or 'unknown'}', "
                  f"claimed at {claim.get('claimed_at') or '?'}); left to that node, "
                  f"asked about again in {self._CLAIM_RECHECK_S // 60} minutes")
        logged = getattr(self, '_claim_parked_logged', None)
        if logged is None:
            logged = self._claim_parked_logged = set()
        if collage_filename not in logged:
            logged.add(collage_filename)
            try:
                self.db.log_step(collage_filename, 'claim', 'skipped', message=reason)
            except Exception as e:
                logger.debug(f"could not log the claim skip for {collage_filename}: {e}")
        logger.info(f"Collage {collage_filename}: {reason}")

    @staticmethod
    def _claim_is_stale(claim: dict) -> bool:
        """True when a 'cropping' claim is older than COLLAGE_CLAIM_STALE_S (or
        its time cannot be read). The same test the claim takeover uses."""
        from mousereach.watcher.coordination import (COLLAGE_CLAIM_STALE_S,
                                                     _parse_claimed_at)
        when = _parse_claimed_at(claim.get('claimed_at'))
        if when is None:
            return True
        return when < datetime.now() - timedelta(seconds=COLLAGE_CLAIM_STALE_S)

    def _list_parked_collages(self) -> None:
        """List, for a person, every collage this node gave up on: failed, out
        of retries, and still in the intake folder (state.py records them as
        parked_collages on every scan). Never raises.

        WHY: a collage sitting 'failed' with only a DEBUG line would never have its
        sessions cut and no screen would say so. It is an item
        in ``<NAS root>/attention/<host>_collages.json`` (kind
        collage_crop_parked, needs_person true), which the Pipeline Dashboard
        shows in its red panel with the last error.

        Before listing, the shared claim is asked about each one (one row
        each):
          * another node FINISHED it ('cropped'/'archived'): it is not this
            node's problem any more. The row here is set 'cropped' for good
            and the processing log says who cropped it; not listed.
          * another node is cropping it now (a 'cropping' claim that is not
            stale): left to that node; not listed.
          * anything else (no claim, a stale claim, this node's own claim, or
            the claim could not be read): listed.
        The list file is rewritten only when its contents change, and once at
        the first scan so a list left by an earlier run is brought up to date.
        """
        try:
            parked = dict(getattr(getattr(self, 'state', None), 'parked_collages', None) or {})
            coordinator = getattr(self, 'coordinator', None)
            items = []
            for name in sorted(parked):
                claim = None
                if coordinator is not None:
                    try:
                        claim = coordinator.get_collage_claim(name)
                    except Exception as e:
                        logger.debug(f"could not read the claim on {name}: {e}")
                claim = claim or {}
                holder = claim.get('hostname')
                if claim.get('state') in ('cropped', 'archived'):
                    reason = (f"out of retries here, but already cropped by "
                              f"{holder or 'another node'} (shared claim is "
                              f"'{claim.get('state')}'); recorded here as 'cropped'")
                    try:
                        self.db.force_collage_state(name, 'cropped')
                        self.db.log_step(name, 'claim', 'skipped', message=reason)
                        logger.info(f"Collage {name}: {reason}")
                    except Exception as e:
                        logger.warning(f"Collage {name}: {reason}, but the row here "
                                       f"could not be recorded ({e})")
                    continue
                if (claim.get('state') == 'cropping' and holder
                        and holder != self.hostname and not self._claim_is_stale(claim)):
                    continue
                items.append({
                    "kind": "collage_crop_parked",
                    "needs_person": True,
                    "collage": name,
                    "video_id": None,
                    "cohort_id": None,
                    "says": (
                        "Collage %s could not be cropped and has used up its "
                        "retries (watcher.max_retries); it stays in the intake "
                        "folder and none of its sessions are cut. Last error: %s. "
                        "Fix the cause, then on that machine press 'Retry a "
                        "collage...' in Watcher Control and pick it (or run "
                        "mousereach-watch-reprocess --collage %s): only this "
                        "collage gets its retries back and is tried again at "
                        "the next scan; no restart."
                        % (name, parked[name], name)),
                })
            if (items != getattr(self, '_parked_collages_listed', None)
                    and Paths.NAS_ROOT):
                from mousereach.watcher.attention import write_list
                if write_list(Paths.NAS_ROOT, self.hostname, "collages", items):
                    self._parked_collages_listed = items
        except Exception as e:
            logger.warning(f"Could not list the collages that ran out of retries: {e}")

    def _note_stuck_collage_claim(self, collage_filename: str, claim) -> None:
        """Remember (``claim`` a row) or forget (``claim`` None) a stuck crop
        claim of another node, and rewrite the list if that changed it.
        Never raises."""
        try:
            stuck = getattr(self, '_stuck_collage_claims', None)
            if stuck is None:
                stuck = self._stuck_collage_claims = {}
            if claim is None:
                if stuck.pop(collage_filename, None) is None:
                    return
            else:
                entry = {'holder': claim.get('hostname'),
                         'claimed_at': claim.get('claimed_at')}
                if stuck.get(collage_filename) == entry:
                    return
                stuck[collage_filename] = entry
            self._list_stuck_collage_claims()
        except Exception as e:
            logger.warning(f"Could not note the crop claim on {collage_filename}: {e}")

    def _list_stuck_collage_claims(self) -> None:
        """Rewrite ``<NAS root>/attention/<host>_collage_claims.json``: every
        collage whose crop claim another node has held in 'cropping' for more
        than COLLAGE_CLAIM_STALE_S and that this node may not take over
        because children of it are on record. Never raises.

        WHY: such a collage waits for its holder for ever. If the holder never
        runs again, nothing crops the rest of it, and the only trace was a log
        WARNING on each node that asked. Now it is an item (kind
        collage_claim_stuck, needs_person true) in the dashboard's red panel.
        Every node that asks lists the same collage; the dashboard shows it
        once (attention.without_repeats).

        Only collages whose row here is still 'stable' (still waiting to be
        cropped by this node) are listed: one that was cropped, or failed,
        here has left the question. Called on every scan and whenever the list
        changes; the file is written when its contents change and once at the
        first call, so a list left by an earlier run is emptied.
        """
        try:
            stuck = getattr(self, '_stuck_collage_claims', None)
            if stuck is None:
                stuck = self._stuck_collage_claims = {}
            for name in list(stuck):
                try:
                    row = self.db.get_collage(name) or {}
                except Exception:
                    continue
                if row.get('state') != 'stable':
                    stuck.pop(name, None)
            items = [{
                "kind": "collage_claim_stuck",
                "needs_person": True,
                "collage": name,
                "video_id": None,
                "cohort_id": None,
                "holder": e['holder'],
                "claimed_at": e['claimed_at'],
                "says": (
                    "Collage %s: %s has held its crop claim since %s without "
                    "finishing, and some of its videos are already on record, so "
                    "no other machine crops it (that would pose them twice). "
                    "Start the watcher on %s: it crops the collage again, records "
                    "it as cropped, or lists it as one it could not crop. If %s "
                    "will not run again, a person decides "
                    "what is left to crop; no button releases the claim yet."
                    % (name, e['holder'], e['claimed_at'] or '?', e['holder'],
                       e['holder'])),
            } for name, e in sorted(stuck.items())]
            if (items != getattr(self, '_stuck_claims_listed', None)
                    and Paths.NAS_ROOT):
                from mousereach.watcher.attention import write_list
                if write_list(Paths.NAS_ROOT, self.hostname, "collage_claims", items):
                    self._stuck_claims_listed = items
        except Exception as e:
            logger.warning(f"Could not list the stuck crop claims: {e}")

    def _note_unsynced_collage_claim(self, collage_filename: str, singles_created: int,
                                     error) -> None:
        """Remember a 'cropped' that did not reach the shared claim table, so
        it is sent again (_retry_unsynced_collage_claims). WHY it matters now:
        a claim left in 'cropping' blocks other nodes only; since claims
        can be taken over after COLLAGE_CLAIM_STALE_S, a lost 'cropped' is how
        a finished collage gets cropped again a day later."""
        pending = getattr(self, '_unsynced_collage_claims', None)
        if pending is None:
            pending = self._unsynced_collage_claims = {}
        pending[collage_filename] = singles_created
        logger.warning(
            f"Collage {collage_filename}: cropped here, but the shared claim could not "
            f"be marked 'cropped' ({type(error).__name__}: {error}). It is sent again "
            f"each poll until it lands; until then other nodes see an unfinished claim.")

    def _seed_unsynced_collage_claims(self) -> None:
        """Find the 'cropped' marks this node owes the shared claim table from
        the two records themselves, and queue them for
        _retry_unsynced_collage_claims. Never raises.

        WHY: the list of unsent marks lives in memory, so a watcher restart
        (or crash) before a mark landed forgot it. The shared claim then stayed
        'cropping' under this node's name although the collage was cropped
        here, and a day later another node could take it over and crop it
        again (or, with its children on record, it waited for ever). Both
        facts survive a restart: this node's 'cropping' rows in the shared
        table, and the local row saying 'cropped'. One read of the shared
        table finds them all.

        Runs at startup (after the shared-record fill), after every reconnect
        to the shared database, and before the first resend otherwise. A run
        that cannot read the shared table is tried again at the next resend.
        """
        coordinator = getattr(self, 'coordinator', None)
        if coordinator is None:
            return
        try:
            rows = coordinator.get_all_collage_states() or {}
        except Exception as e:
            logger.debug(f"could not read the shared collage claims to resend "
                         f"'cropped' marks: {e}")
            return
        pending = getattr(self, '_unsynced_collage_claims', None)
        if pending is None:
            pending = self._unsynced_collage_claims = {}
        found = 0
        for name, row in rows.items():
            if (row or {}).get('hostname') != self.hostname or row.get('state') != 'cropping':
                continue
            try:
                local = self.db.get_collage(name) or {}
            except Exception as e:
                logger.debug(f"could not read collage {name} here: {e}")
                continue
            if local.get('state') in ('cropped', 'archived') and name not in pending:
                pending[name] = int(local.get('videos_created') or 0)
                found += 1
        self._unsynced_claims_seeded = True
        if found:
            logger.warning(
                f"{found} collage(s) were cropped here but their shared claim still "
                f"says 'cropping' (a mark lost at an earlier stop); sending 'cropped' "
                f"again")

    def _retry_unsynced_collage_claims(self) -> None:
        """Send again every 'cropped' that did not reach the shared table,
        after finding the ones an earlier run of the watcher left unsent
        (_seed_unsynced_collage_claims). Called on every scan and before a
        collage is picked."""
        if not getattr(self, '_unsynced_claims_seeded', False):
            self._seed_unsynced_collage_claims()
        pending = getattr(self, '_unsynced_collage_claims', None)
        if not pending or getattr(self, 'coordinator', None) is None:
            return
        for name, created in list(pending.items()):
            try:
                changed = self.coordinator.update_collage_state(
                    name, 'cropped', only_if_held_by=self.hostname,
                    singles_created=created)
            except Exception as e:
                logger.debug(f"collage {name}: 'cropped' still not synced ({e})")
                continue
            pending.pop(name, None)
            if changed is False:
                self._warn_claim_lost_while_cropping(name)
            else:
                logger.info(f"Collage {name}: shared claim marked 'cropped' (retried)")

    def _warn_claim_lost_while_cropping(self, collage_filename: str) -> None:
        logger.warning(
            f"Collage {collage_filename}: cropped here, but the shared claim is no "
            f"longer held by this node, so it was not marked 'cropped'. Another node "
            f"took the claim over and may crop it too; a person should check that its "
            f"child videos are not posed twice.")

    def _collage_children_in_flight_here(self, collage_filename: str) -> list:
        """Video ids of this collage's children that THIS node is carrying
        (queued, posing, posed, staged, processing ...). Rows recorded with no
        file here (finished or held children, _record_finished_child) and rows
        that never got a file (discovered, validated, failed) do not count.
        Raises on database errors."""
        conn = self.db._get_connection()
        try:
            rows = conn.execute(
                "SELECT video_id FROM videos WHERE collage_id = ? "
                "AND state NOT IN ('discovered', 'validated', 'quarantined', "
                "'failed', 'unresolvable') AND COALESCE(source_path, '') != ?",
                (collage_filename, getattr(self.db, 'NO_FILE_HERE',
                                           '(no file on this node)'))).fetchall()
        finally:
            conn.close()
        return [r[0] for r in rows]

    def _split_gone_singles(self, rows):
        """Return the 'validated' rows whose video is still where the adopt
        handler takes it from; set the others aside as gone, as the handler
        would (unresolvable, single_claim.LEFT_FOLDER_REASON -- re-driven if the
        file comes back). Never raises.

        The places are exactly the handler's: this node's own claim folder,
        its local Processing and DLC queue, the top of the shared singles
        folder (one listing each), and the row's recorded path where it is not
        in the processing server's intake. When a place cannot be listed,
        nothing is set aside: every row is offered, as before.
        """
        if not rows:
            return rows
        names = set()
        try:
            door = Paths.SINGLE_ANIMAL_OUTPUT
            if not door or not Path(door).is_dir():
                return rows             # no shared folder to judge by: offer all
            places = [Paths.PROCESSING, Paths.DLC_QUEUE, door,
                      single_claim.host_dir(getattr(self, 'hostname', None))]
            listed_dirs = set()
            for d in places:
                if not d or not Path(d).is_dir():
                    continue
                with os.scandir(d) as it:
                    names.update(e.name for e in it if e.is_file())
                listed_dirs.add(os.path.normcase(os.path.abspath(str(d))))
        except OSError as e:
            logger.debug(f"could not list where singles are taken from ({e}); "
                         f"offering every validated row")
            return rows
        from mousereach.watcher.locate import is_in_staging
        keep, gone = [], []
        for v in rows:
            if f"{v['video_id']}.mp4" in names:
                keep.append(v)
                continue
            raw = v.get('current_path')
            # A recorded path inside a folder just listed is answered by the
            # listing (its name was not there), so it costs no request to the
            # share. Typical case: the row points into the shared singles
            # folder and another node took the video -- one stat per such row,
            # every pick, was the per-item cost on a slow link.
            # (tests/test_split_gone_singles_no_per_row_request.py)
            if raw and os.path.normcase(os.path.dirname(os.path.abspath(raw))) in listed_dirs:
                (keep if os.path.basename(raw) in names else gone).append(v)
                continue
            try:
                if raw and not is_in_staging(Path(raw)) and Path(raw).is_file():
                    keep.append(v)
                    continue
            except OSError:
                keep.append(v)          # cannot tell: leave it to the handler
                continue
            gone.append(v)
        if gone:
            try:
                held = single_claim.inflight_ids()
            except Exception:
                held = {}
            for v in gone:
                holder = held.get(v['video_id'])
                where = (f"{holder} took it for pose (it is in "
                         f"{single_claim.INFLIGHT_DIR}/{holder})"
                         if holder and holder != self.hostname
                         else "the file is no longer there")
                try:
                    self.db.mark_unresolvable(
                        v['video_id'], f"{single_claim.LEFT_FOLDER_REASON}: {where}")
                except Exception as e:
                    logger.debug(f"could not set aside {v['video_id']} ({e})")
            logger.info(f"{len(gone)} shared video(s) already taken by another node "
                        f"or gone; set aside without using a work slot")
        return keep

    def _adopt_single_for_dlc(self, work: dict):
        """Bring a video someone left in the shared singles folder onto this
        node and queue it for pose.

        Copying rather than posing it where it lies is the whole point:
        DeepLabCut writes its output beside its input, and the input is on the
        shared drive. Posing in place would scatter pose files across a folder
        every machine reads.

        CLAIM FIRST (watcher/single_claim.py). Several GPU nodes poll the same
        folder, and each would copy and pose every video it saw without a claim. The video is
        renamed into ``.inflight/<this host>/`` before it is copied; a node
        whose rename finds nothing lost the race and leaves the video to the
        winner, recording nothing against it. The claimed file stays there
        until this node has handed the video on, and is then removed as a
        duplicate (_retire_claimed_single). Order of checks: finished or held
        first (no claim for a video that needs no pose), then the claim, then
        the copy.
        """
        video_id = work['id']
        data = work['data']

        # NEVER pose a video that is already finished. Before this state was
        # worked at all, the shared singles folder was full of videos that had
        # long since been analysed and filed, and being ignored was the only
        # thing keeping them quiet. Now that the state is live, a node whose
        # database does not know them -- a new GPU machine, or a rebuilt
        # database -- would queue every one of them for pose: on a large
        # archive, hundreds of GPU-hours of redoing finished work.
        #
        # The archive is the authority on what is finished, so ask it, and
        # record the truth instead of burning a card on it. A video held in a
        # review queue is not posed again either (_already_done_or_held).
        verdict = self._already_done_or_held(video_id)
        if verdict:
            state, why = verdict
            try:
                self.db.force_state(
                    video_id, state,
                    reason=f"{why}; recorded as such rather than posed again")
                self.db.log_step(video_id, 'adopt', 'skipped', message=why)
            except Exception as e:
                logger.warning(f"{video_id}: {why}, but the row could not be "
                               f"corrected ({e})")
            logger.info(f"{video_id}: {why}; not posing it again")
            return True

        dlc_queue = Paths.DLC_QUEUE
        if not dlc_queue:
            # Nothing can be posed here. A copy this node holds in its claim
            # folder (a video it cut from a collage, published there as its
            # claim) goes back to the top of the singles folder at once, for
            # any node with a queue. The row is parked with
            # single_claim.NO_DLC_QUEUE_REASON, which the singles intake takes
            # again once this node has a queue (state.discover_new_singles).
            # WHY: such a child was parked with nothing that ever took it
            # again, while its collage was recorded 'cropped' -- if no other
            # node took it, its session was never posed.
            self.db.mark_unresolvable(
                video_id, f"{single_claim.NO_DLC_QUEUE_REASON}; the video waits in "
                          f"the shared singles folder for any node that has one, and "
                          f"is taken again here once this node has one")
            self._release_claim_given_up(video_id, single_claim.NO_DLC_QUEUE_REASON)
            return False

        # A copy already in THIS node's claim folder is this node's own claim:
        # the watcher stopped between claiming and queuing. Carry on from it
        # instead of claiming again (a second claim would find nothing).
        mine = single_claim.claimed_path(video_id, self.hostname)
        try:
            held_here = mine is not None and mine.is_file()
        except OSError:
            held_here = False
        if held_here:
            src = mine
        else:
            # search_staging=False: Processing/Posed is the processing server's
            # intake. Adopting from it would copy another node's hand-off into
            # this node's queue and pose the same video twice (watcher/locate.py).
            src = locate_video_file(video_id, raw=data.get('current_path'),
                                    extra_dirs=[Paths.SINGLE_ANIMAL_OUTPUT],
                                    search_archive=False, search_staging=False)
            holder = single_claim.claim_holder(src) if src is not None else None
            if holder is not None and holder != self.hostname:
                src = None              # another node's claimed copy is never ours
        if src is None:
            # Gone from the folder. Say who has it when a node's claim shows it;
            # the reason's fixed start lets the intake scan validate the row
            # again if the video comes back (state.discover_new_singles).
            try:
                holder = single_claim.inflight_ids().get(video_id)
            except Exception:
                holder = None
            if holder and holder != self.hostname:
                where = (f"{holder} took it for pose (it is in "
                         f"{single_claim.INFLIGHT_DIR}/{holder})")
            else:
                where = "the file is no longer there"
            self.db.mark_unresolvable(
                video_id, f"{single_claim.LEFT_FOLDER_REASON}: {where}")
            return False

        claimed_here = held_here
        if single_claim.in_front_door(src):
            # A same-named video another node ALREADY holds in .inflight: this
            # file is a second copy (normally the batch was copied in again
            # while the first copy was out). Claiming it would pose the video
            # twice, and both poses would then land in Processing/Posed under
            # one name. Left where it is for a person; recorded with a reason
            # the intake scan never re-drives.
            # Only when the file really is still here: a node whose view is a
            # moment old sees the path of a video another node has just
            # claimed, and that is a lost race, not a second copy.
            try:
                other = single_claim.inflight_ids().get(video_id)
                if other and not Path(src).is_file():
                    other = None
            except Exception:
                other = None
            if other and other != self.hostname:
                self.db.mark_unresolvable(
                    video_id, f"{single_claim.DUPLICATE_OF_CLAIM_REASON}: {other} "
                              f"is posing it (it is in {single_claim.INFLIGHT_DIR}/"
                              f"{other}); remove the second copy at {src}")
                logger.warning(f"{video_id}: {src} is a second copy of a video {other} "
                               f"already holds for pose; not taken. A person should "
                               f"delete this second copy (the first is being posed).")
                return False
            claimed = single_claim.claim_single(src, self.hostname)
            if claimed is None:
                try:
                    still_there = Path(src).is_file()
                except OSError:
                    still_there = False
                if still_there:
                    # Refused while the file is still here: a program has it
                    # open, or this account may not rename in the folder. Park
                    # the row for a while so the collages behind it are not
                    # starved (_single_claim_backoff_active).
                    self._note_single_claim_refused(video_id, src)
                else:
                    # Lost the race. Nothing destructive is recorded: the row
                    # stays 'validated', and the next pass records who has it.
                    self._note_single_claim_lost(video_id)
                return False
            self._clear_single_claim_refused(video_id)
            src = claimed
            claimed_here = True

        dest = Path(dlc_queue) / f"{video_id}.mp4"
        try:
            Path(dlc_queue).mkdir(parents=True, exist_ok=True)
            same = dest.is_file() and dest.stat().st_size == Path(src).stat().st_size
        except OSError:
            same = False
        if not same and not safe_copy(Path(src), dest, verify=True):
            # Give the video back so another node can take it; a claim this
            # node cannot use must not keep it from everyone. The row is
            # 'failed' with a reason starting single_claim.COPY_FAILED_REASON:
            # the singles intake offers it again an hour later while it has
            # retries left (state._copy_failed_retry_due) -- to this node or
            # any other. WHY not at once: a full local disk would otherwise
            # copy a whole video every couple of minutes.
            released = claimed_here and single_claim.release_single(src)
            back = (Path(src).parent.parent.parent / Path(src).name) if released else src
            self.db.mark_failed(
                video_id, f"{single_claim.COPY_FAILED_REASON}: could not copy {back}"
                          + ("; put back in the shared singles folder, where any GPU "
                             "node can take it. Offered again after an hour while it "
                             "has retries left; if it keeps failing, fix the cause, "
                             f"then run mousereach-watch-reprocess {video_id}"
                             if released else ""))
            return False
        self.db.update_state(video_id, 'dlc_queued',
                             current_path=str(dest), source_path=str(dest))
        held_note = (f"; the shared copy is held in {Path(src).parent} until this "
                     f"node hands the video on" if claimed_here else "")
        self.db.log_step(video_id, 'adopt', 'completed',
                         message=f"taken from the shared singles folder into "
                                 f"{dlc_queue}{held_note}")
        if claimed_here:
            logger.info(f"{video_id}: taken from the shared singles folder (held in "
                        f"{Path(src).parent} until handed on); adopted onto this "
                        f"node and queued for DLC")
        else:
            logger.info(f"{video_id}: left in the shared singles folder; adopted "
                        f"onto this node and queued for DLC")
        return True

    def _note_single_claim_lost(self, video_id: str) -> None:
        """Say once per video that its claim was not taken. WHY once: the row
        stays 'validated' and is offered again next poll, and a still-copying
        file can refuse the claim for many polls in a row."""
        logged = getattr(self, '_single_claim_lost_logged', None)
        if logged is None:
            logged = self._single_claim_lost_logged = set()
        if video_id in logged:
            return
        logged.add(video_id)
        logger.info(f"{video_id}: not taken from the shared singles folder -- another "
                    f"node claimed it first, or it is still in use (being copied "
                    f"in). Nothing is recorded against it here; it is left to "
                    f"whoever has it.")

    # A refused claim (the file is still in the folder but cannot be renamed)
    # parks the row this long before it is offered again, and after a refusal
    # has lasted _SINGLE_REFUSED_WARN_S it is reported once as a WARNING.
    # WHY a backoff: 'validated' rows are picked before collages, so a single a
    # media player keeps open would otherwise be picked every poll and no
    # collage would ever be cropped on this node. WHY a WARNING only later: a
    # file still being copied in refuses for a minute or two, which is normal.
    _SINGLE_REFUSED_BACKOFF_S = 120
    _SINGLE_REFUSED_WARN_S = 600

    def _single_claim_backoff_active(self, video_id: str) -> bool:
        entry = getattr(self, '_single_claim_refused', {}).get(video_id)
        return entry is not None and time.monotonic() < entry[0]

    def _clear_single_claim_refused(self, video_id: str) -> None:
        getattr(self, '_single_claim_refused', {}).pop(video_id, None)

    def _note_single_claim_refused(self, video_id: str, src) -> None:
        """Park a single whose claim was refused, and say so: INFO the first
        time, one WARNING once the refusal has lasted _SINGLE_REFUSED_WARN_S
        (naming the file and the usual causes)."""
        refused = getattr(self, '_single_claim_refused', None)
        if refused is None:
            refused = self._single_claim_refused = {}
        now = time.monotonic()
        _, first, warned = refused.get(video_id, (0.0, now, False))
        if video_id not in refused:
            logger.info(f"{video_id}: could not be taken from the shared singles folder "
                        f"yet (normally it is still being copied in); tried again in "
                        f"{self._SINGLE_REFUSED_BACKOFF_S // 60} min")
        if not warned and now - first >= self._SINGLE_REFUSED_WARN_S:
            warned = True
            logger.warning(
                f"{video_id}: {src} has refused to be taken for "
                f"{(now - first) / 60:.0f} min. Usually a program has it open (a "
                f"video player, or a copy that stalled), or this computer's account "
                f"may read the folder but not rename files in it. Close the program "
                f"or fix the folder permissions; it is tried again every "
                f"{self._SINGLE_REFUSED_BACKOFF_S // 60} min meanwhile.")
        refused[video_id] = (now + self._SINGLE_REFUSED_BACKOFF_S, first, warned)

    # After this many pose failures in a row, stop taking NEW singles from the
    # shared folder for _POSE_FAILURE_PAUSE_S. WHY: a node whose DeepLabCut is
    # broken (a driver or DLL error) would otherwise claim every single dropped
    # on the share and fail each one in turn, taking them from healthy nodes.
    _POSE_FAILURE_BRAKE = 3
    _POSE_FAILURE_PAUSE_S = 1800

    def _note_pose_result(self, ok: bool) -> None:
        if ok:
            self._pose_failure_streak = 0
            return
        streak = getattr(self, '_pose_failure_streak', 0) + 1
        self._pose_failure_streak = streak
        if streak >= self._POSE_FAILURE_BRAKE:
            self._singles_paused_until = time.monotonic() + self._POSE_FAILURE_PAUSE_S
            logger.warning(
                f"{streak} pose runs in a row have failed on this node. It takes no new "
                f"videos from the shared singles folder for "
                f"{self._POSE_FAILURE_PAUSE_S // 60} min, so other GPU nodes can pose "
                f"them. Check this node's DeepLabCut setup (see the failures above).")

    def _singles_braked(self) -> bool:
        until = getattr(self, '_singles_paused_until', None)
        return until is not None and time.monotonic() < until

    # How often the singles claim area is swept for claims nobody has touched
    # for single_claim.STALE_S. WHY minutes, not every poll: the sweep lists
    # every node's claim folder on the share, and a claim only counts as stale
    # after a day, so a few minutes' delay costs nothing.
    _SINGLE_RECLAIM_S = 300

    def _single_claim_upkeep(self, force: bool = False, sweep: bool = True) -> None:
        """Touch this node's claimed singles, and (``sweep``) every
        _SINGLE_RECLAIM_S hand back any node's claim left untouched for a day.
        Never raises.

        Called from every scan (forced, with the sweep) and from the paused
        loop (heartbeat only). WHY the heartbeat while paused: a long
        recording day skips the scan, and a claim without a heartbeat for a
        day is handed back -- another node would then pose a video this node
        has already copied. WHY no sweep while paused: a paused node takes no
        new work, so handing videos back only helps nodes that are running,
        and those sweep for themselves. The heartbeat is rate-limited to one
        per poll interval unless forced (it lists a folder on the share). It
        runs before the sweep, so a node back from a long stop refreshes its
        own claims before it could count them stale.
        """
        now = time.monotonic()
        interval = float(getattr(getattr(self, 'config', None),
                                 'poll_interval_seconds', 30) or 30)
        last = getattr(self, '_last_single_heartbeat', None)
        if force or last is None or now - last >= interval:
            self._last_single_heartbeat = now
            try:
                keep = self._claims_to_keep_alive()
                single_claim.heartbeat_claims(self.hostname, only=keep)
                if keep is not None:
                    self._give_back_abandoned(keep)
            except Exception as e:
                logger.warning(f"Heartbeat of claimed singles failed (non-fatal): {e}")
        if not sweep:
            return
        last_sweep = getattr(self, '_last_single_reclaim', None)
        if last_sweep is None or now - last_sweep >= self._SINGLE_RECLAIM_S:
            self._last_single_reclaim = now
            try:
                single_claim.reclaim_stale()
            except Exception as e:
                logger.warning(f"Sweep for stale single claims failed (non-fatal): {e}")

    # Row states whose claimed single this node keeps alive. Working states:
    # the node is still posing or processing the video from its local copy.
    # Handed-on states: the video has moved on but its claimed copy could not
    # be confirmed against the next copy and was kept; returning it to the
    # folder could have it posed again before the server has filed it.
    _CLAIM_KEEPALIVE_STATES = frozenset({
        'validated', 'dlc_queued', 'dlc_running', 'dlc_complete', 'processing',
        'processed', 'archiving', 'archived', 'triage', 'deep_review',
    })

    def _claims_to_keep_alive(self):
        """Video ids of this host's claims that the heartbeat refreshes, or
        None (refresh all) when this node's database cannot be read.

        A claim whose row is failed, unresolvable, quarantined or missing is
        NOT refreshed: this node has given up on that video (or never knew
        it), and refreshing the claim would hold the only shared copy from
        every other node for as long as this node runs. It is given back at
        once (_give_back_abandoned). WHY None on a database error: a database
        hiccup must never hand back videos this node is posing.
        """
        claims = single_claim.host_claims(self.hostname)
        if not claims:
            return set()
        keep = set()
        for vid, path in claims.items():
            try:
                row = self.db.get_video(vid)
            except Exception:
                return None
            state = row.get('state') if row else None
            if state in self._CLAIM_KEEPALIVE_STATES:
                keep.add(vid)
        return keep

    def _give_back_abandoned(self, keep) -> int:
        """Give back at once every claim of this node's that is not in ``keep``
        (its row is failed, unresolvable, quarantined or missing). Returns how
        many went back. WHY at once: such a claim left to go stale
        would hold the video from every other node for a day; a node that
        has stopped working a video has nothing to wait for."""
        given = 0
        for vid, path in single_claim.host_claims(self.hostname).items():
            if vid in keep:
                continue
            try:
                state = (self.db.get_video(vid) or {}).get('state')
            except Exception:
                return given
            if state in self._CLAIM_KEEPALIVE_STATES:
                continue              # changed since keep was computed
            if single_claim.release_single(path):
                given += 1
                logger.warning(
                    f"{vid}: this node no longer works it (its row is "
                    f"{state or 'missing'}); its claimed copy went back to the "
                    f"shared singles folder for another node to take")
        return given

    def _release_claim_given_up(self, video_id: str, why: str) -> bool:
        """Give a claimed single back to the folder at once when this node
        stops working it (pose failed, or no local file any more). Never
        raises. WHY at once rather than waiting for it to go stale: another
        GPU node can pose it now, instead of a day later."""
        try:
            claimed = single_claim.claimed_path(video_id, self.hostname)
            if claimed is None or not claimed.is_file():
                return False
            if single_claim.release_single(claimed):
                logger.warning(f"{video_id}: {why}; its claimed copy went back to the "
                               f"shared singles folder for another node to take")
                return True
        except Exception as e:
            logger.warning(f"{video_id}: could not release its claimed copy ({e})")
        return False

    def _publish_cropped_single(self, output_path, video_id: str):
        """Put a freshly cut single on the SHARED drive, already claimed by this node.

        WHY THIS EXISTS
        ---------------
        Cropping must not publish only the FACT that a single exists -- the row was
        synced to the shared table -- while the file itself went straight to this
        node's LOCAL queue. No other machine could see it, so no other machine could
        ever help with it or take it over. If the cropping node then stalled, its
        poses waited for that one machine and nothing else could be done about them:
        videos sat that way for a week on a node that was alive
        but not progressing, and every other GPU was idle.

        That is the one place the design was asymmetric. Singles arriving through the
        shared front door are claimed by rename and returned automatically if their
        holder goes quiet; collage claims have a stale takeover; re-pose requests
        travel over shared storage precisely because local queues are invisible. Only
        the crop path skipped all of it.

        WHY DIRECTLY INTO THIS NODE'S CLAIM FOLDER, not the front door
        --------------------------------------------------------------
        Writing to the front door and then claiming it leaves a window in which
        another node can rename the file away and pose a video this node is already
        posing. A node's own claim folder is written by nobody else, so putting it
        there IS the claim, with no race to lose. Everything downstream then works
        unchanged: 'dlc_queued' is already a keep-alive state, so the heartbeat holds
        the claim while this node works; if this node dies the heartbeat stops and
        reclaim_stale returns the video to the front door for anyone; and when the
        video is handed on, _retire_claimed_single removes this copy as it always has.

        COST: one extra write of each single to the share (the local copy is still
        made from the local file). That is the trade -- bandwidth for recoverability.

        Never raises and never blocks the crop: a single that cannot be published is
        still processed locally exactly as before, which is the old behaviour and no
        worse than it.
        """
        try:
            hdir = single_claim.host_dir(self.hostname)
            if hdir is None:
                return None          # no shared singles folder configured here
            dest = hdir / Path(output_path).name
            try:
                if dest.is_file():
                    return dest      # already published (a re-claimed collage)
            except OSError:
                pass
            hdir.mkdir(parents=True, exist_ok=True)
            if safe_copy(output_path, dest, verify=True):
                logger.debug(f"{video_id}: published to the share as a claim of this node")
                return dest
            logger.warning(f"{video_id}: could not publish to the share; it stays local "
                           f"to this node, which no other node can take over")
        except Exception as e:
            logger.warning(f"{video_id}: could not publish to the share ({e}); it stays "
                           f"local to this node")
        return None

    def _hand_out_instead_of_keeping(self, output_path, video_id: str,
                                     collage_filename: str) -> bool:
        """Put a freshly cut video into the shared singles folder, unclaimed,
        instead of keeping it in this node's queue. True when it went there.

        WHY: a node that kept every video of every recording it cut -- eight
        at a time -- and posed them one by one would leave the other GPU nodes with
        nothing to do; a recording pause would hold them all. So a node keeps
        single_claim.KEEP_AHEAD (the next one and one ready behind it) and puts
        the rest where any node, itself included, takes them the ordinary way
        (claim by rename, then pose). Its own row is parked with
        single_claim.SHARED_REASON, which the intake re-drives once the file is
        in the folder and stable -- so if no other node takes it, this one
        does.

        False (keep it, as before) when the queue is not yet full, or when it
        could not be put in the shared folder: keeping it is the old behaviour
        and no worse than it. Never raises.
        """
        try:
            queued = len(self.db.get_videos_in_state('dlc_queued'))
        except Exception:
            return False
        if queued < single_claim.KEEP_AHEAD:
            return False
        try:
            published = single_claim.publish_to_front_door(output_path)
        except Exception as e:
            logger.warning(f"{video_id}: could not put it in the shared singles folder "
                           f"({e}); keeping it here")
            return False
        if published is None:
            return False
        self.db.mark_unresolvable(
            video_id, f"{single_claim.SHARED_REASON}: cut here, not kept "
                      f"({published})")
        self._sync_to_connectome(video_id, 'validated', collage_id=collage_filename,
                                 source_path=str(published))
        return True

    def _give_back_unstarted(self) -> int:
        """Give back every claimed single this node has queued but not started.
        Returns how many went back. Never raises.

        Called whenever the node is paused. WHY: a node pauses for the whole of
        a recording day, and the videos it had claimed would wait for it
        while the other GPU nodes had nothing to do. A video that is posing
        when the pause starts finishes and is not given back; only ones still
        waiting in 'dlc_queued' go.

        For each: the claimed copy goes back to the shared folder
        (single_claim.release_single, never overwriting); this node's local
        queue copy is removed once the shared copy is confirmed the same size
        -- WHY removed: a node re-adopts whatever it finds in its local queue
        when it starts (_recover_local_dlc_queue), and would pose the video
        while another node does too; the shared copy is the one that matters --
        and the row is parked with single_claim.SHARED_REASON so the intake
        re-drives it here if no other node has taken it by then.
        """
        try:
            claims = single_claim.host_claims(self.hostname)
        except Exception:
            return 0
        given = 0
        for vid, claimed in claims.items():
            try:
                row = self.db.get_video(vid)
            except Exception:
                return given          # a database hiccup never hands back work
            if not row or row.get('state') != 'dlc_queued':
                continue
            local = Path(row.get('current_path') or '')
            if not single_claim.release_single(claimed):
                continue
            back = claimed.parent.parent.parent / claimed.name
            self._remove_local_queue_copy(vid, local, back)
            try:
                self.db.mark_unresolvable(
                    vid, f"{single_claim.SHARED_REASON}: given back when this node "
                         f"paused ({back})")
            except Exception as e:
                logger.warning(f"{vid}: given back, but its row could not be updated ({e})")
            self._sync_to_connectome(vid, 'validated', source_path=str(back))
            given += 1
        if given:
            logger.info(f"Paused: gave back {given} video(s) not yet started to the shared "
                        f"singles folder for any node to take")
        return given

    def _remove_local_queue_copy(self, video_id: str, local: Path, shared: Path) -> None:
        """Remove this node's local queue copy of a video it gave back, once the
        shared copy is confirmed the same size. Only a file inside this node's
        DLC queue is ever removed. Never raises."""
        try:
            queue = Paths.DLC_QUEUE
            if not queue or not local.name or Path(local).parent.resolve() != Path(queue).resolve():
                return
            if not local.is_file():
                return
            if not shared.is_file() or shared.stat().st_size != local.stat().st_size:
                logger.warning(f"{video_id}: kept the local queue copy {local}; the shared "
                               f"copy could not be confirmed the same size")
                return
            local.unlink()
        except Exception as e:
            logger.warning(f"{video_id}: could not remove the local queue copy {local} ({e})")

    def _retire_claimed_single(self, video_id: str, handed_on,
                               verified: bool = False) -> bool:
        """Remove this node's claimed copy of a single once the video has
        moved on. True when removed.

        The claimed copy (``<Single_Animal>/.inflight/<host>/<stem>.mp4``) is
        the file this node took from the shared singles folder. It is kept
        until the video reaches its next stage because until then it may be
        the only copy on the share -- this node's queue is on its own disk.
        It is removed only when that next copy is confirmed: ``handed_on``
        exists with the same size, or, when it has already been taken onward
        (the processing server can take a staged video in within seconds),
        ``verified`` says the step that wrote it checked its copy. Otherwise
        it is kept with a WARNING naming it, and the heartbeat keeps it
        claimed so no other node poses it again.

        Never raises: it runs after the work itself has succeeded.
        """
        claimed = None
        try:
            claimed = single_claim.claimed_path(video_id, self.hostname)
            if claimed is None or not claimed.is_file():
                return False
            basis = None
            if handed_on is not None and Path(handed_on).is_file():
                if Path(handed_on).stat().st_size == claimed.stat().st_size:
                    basis = f"its copy at {handed_on} is complete"
            elif verified:
                basis = "the step that handed it on verified its copy"
            if basis is None:
                logger.warning(
                    f"{video_id}: this node's claimed copy {claimed} is KEPT: the "
                    f"video's next copy could not be confirmed ({handed_on}). "
                    f"Nothing is removed without that; delete it by hand once the "
                    f"video is safely on.")
                return False
            claimed.unlink()
        except FileNotFoundError:
            return False
        except Exception as e:
            logger.warning(f"{video_id}: could not remove this node's claimed copy "
                           f"{claimed} ({type(e).__name__}: {e}); it stays claimed "
                           f"and can be deleted by hand once the video is safely on")
            return False
        logger.info(f"{video_id}: removed this node's claimed copy from the shared "
                    f"singles folder ({claimed}); {basis}")
        try:
            self.db.log_step(video_id, 'single_claim', 'completed',
                             message=f"removed claimed shared copy {claimed}; {basis}")
        except Exception:
            pass
        return True

    def _retire_claim_after_hold(self, video_id: str) -> bool:
        """A video routed to a review queue took its mp4 into the bundle
        (``<queue>/<stem>/<stem>.mp4``, watcher/review_routing.py): retire the
        claimed copy against that. Without a bundle mp4 the copy is kept.
        An mp4 in a leftover kept for a person (review_routing.
        is_queue_bundle) is not the hold's copy and is never used."""
        from mousereach.watcher.review_routing import is_queue_bundle
        for qroot in (getattr(Paths, 'TRIAGE_REVIEW', None),
                      getattr(Paths, 'DEEP_REVIEW', None)):
            if not qroot:
                continue
            candidate = Path(qroot) / video_id / f"{video_id}.mp4"
            try:
                if is_queue_bundle(candidate.parent) and candidate.is_file():
                    return self._retire_claimed_single(video_id, candidate)
            except OSError:
                continue
        return self._retire_claimed_single(video_id, None)

    def _adopt_untracked_queue_files(self) -> int:
        """Pick up anything dropped straight into this node's DLC queue.

        The startup sweep below does the same thing plus retry handling, but
        only at startup: a file dropped while the watcher was running sat
        there until somebody restarted it. This runs every cycle and only
        touches files the database has never heard of, so it cannot disturb
        anything already in flight.

        DeepLabCut's own by-products are skipped rather than quarantined --
        a '..._labeled.mp4' beside a pose is output, not an unprocessed video,
        and treating it as a misnamed one would file it as a problem.
        """
        dlc_queue = Paths.DLC_QUEUE
        if not dlc_queue or not Path(dlc_queue).exists():
            return 0
        adopted = 0
        for mp4 in Path(dlc_queue).glob("*.mp4"):
            if "DLC" in mp4.stem:
                continue                       # a labeled/overlay by-product
            video_id = get_video_id(mp4.name)
            if not video_id:
                continue
            try:
                if self.db.get_video(video_id) is not None:
                    continue                   # already tracked
            except Exception:
                continue
            h5s = list(Path(dlc_queue).glob(f"{video_id}DLC*.h5"))
            state = 'dlc_complete' if h5s else 'dlc_queued'
            try:
                self.db.register_video(video_id=video_id, source_path=str(mp4),
                                       current_path=str(mp4))
                self.db.force_state(
                    video_id, state,
                    reason="found in this node's DLC queue with no database row",
                    current_path=str(mp4),
                    dlc_output_path=str(h5s[0]) if h5s else None)
                adopted += 1
                logger.info(f"{video_id}: dropped into the DLC queue; picked up as "
                            f"'{state}'")
            except Exception as e:
                logger.warning(f"could not pick up {mp4.name}: {e}")
        return adopted

    def _recover_local_dlc_queue(self):
        """Scan DLC_Queue for orphaned MP4s not in local DB.

        Infers state from sibling files:
          - MP4 only -> dlc_queued
          - MP4 + *DLC*.h5 -> dlc_complete
          - MP4 + h5 + pipeline JSONs -> processed
        """
        dlc_queue = Paths.DLC_QUEUE
        if not dlc_queue or not dlc_queue.exists():
            return

        recovered = 0
        for mp4 in dlc_queue.glob("*.mp4"):
            video_id = get_video_id(mp4.name)
            if not video_id:
                continue

            try:
                existing = self.db.get_video(video_id)
            except Exception:
                existing = None

            if existing is not None:
                # 'unresolvable' means a previous pass could find no file for
                # this video here. The file is here now, so the reason is gone:
                # put it back in the pipeline. Without this the terminal state
                # would be a one-way door and a video that arrived late would sit
                # in the database forever with its file on disk beside it.
                # Neither an 'unresolvable' nor a 'failed' row is put back to
                # work from its DLC-queue copy while the video is also in a
                # shared place and this node holds no claim on it
                # (_queue_copy_elsewhere): a restart would pose such
                # a copy while another node posed the shared one.
                #
                # A 'failed' row is looked at only while it has retries left
                # (error_count < watcher.max_retries), the same limit the
                # retry below keeps. WHY: re-labelling a failed row
                # 'unresolvable' takes it off the failed list; the singles
                # intake then sets a re-driven reason back to 'validated', so a
                # video that had used up its retries was posed again once per
                # restart, with no limit. Past the limit the row stays 'failed'
                # for a person (mousereach-watch-reprocess).
                max_retries = getattr(self.config, 'max_retries', 3)
                if max_retries is None:
                    max_retries = 3
                retries_left = int(existing.get('error_count') or 0) < int(max_retries)
                if existing.get('state') == 'failed' and not retries_left:
                    logger.info(f"{video_id}: failed with no retries left "
                                f"({existing.get('error_count')} of {max_retries}); its "
                                f"DLC_Queue copy is not worked and the row stays 'failed' "
                                f"for a person (mousereach-watch-reprocess)")
                    continue
                elsewhere = (self._drop_superseded_queue_copy(
                                 video_id, mp4, existing.get('mark_reason'))
                             if existing.get('state') in ('unresolvable', 'failed')
                             else None)
                if elsewhere:
                    if (existing.get('error_message') or '') != elsewhere:
                        self.db.mark_unresolvable(video_id, elsewhere)
                    logger.info(f"{video_id}: its DLC_Queue copy is not worked: "
                                f"{elsewhere}")
                elif existing.get('state') == 'unresolvable':
                    self.db.force_state(
                        video_id, 'dlc_queued',
                        reason="file has since appeared in DLC_Queue",
                        current_path=str(mp4), source_path=str(mp4),
                        error_message=None)
                    logger.info(f"{video_id}: file found in DLC_Queue; requeued")
                elif (existing.get('state') == 'outdated'
                      and (existing.get('reprocess_scope') or '') == 'full'):
                    # A re-pose that was queued here and then regressed to
                    # 'outdated' (a restart mid-run, before the dlc_queued
                    # sync landed). Its video is here and no pose from the
                    # declared model is beside it: queue it again.
                    from mousereach.watcher import repose
                    declared = repose.declared_scorer()
                    if declared and not [h for h in dlc_queue.glob(f"{video_id}DLC*.h5")
                                         if repose.scorer_of(h) == declared]:
                        repose.clear_stale_poses(dlc_queue, video_id, declared)
                        reason = (existing.get('mark_reason')
                                  or f"{repose.REASON_PREFIX} resumed after restart")
                        self.db.force_state(
                            video_id, 'dlc_queued',
                            reason="video is in DLC_Queue with no declared-model pose; "
                                   "re-pose resumed after restart",
                            current_path=str(mp4), source_path=str(mp4),
                            dlc_output_path=None, error_message=None,
                            mark_reason=reason)
                        logger.info(f"{video_id}: re-pose resumed from DLC_Queue")
                elif (existing.get('state') == 'failed'
                      and int(existing.get('error_count') or 0)
                          < getattr(self.config, 'max_retries', 3)):
                    # A pose or staging failure leaves this node's files where
                    # they were (staging copies everything before it deletes
                    # anything), so the video can simply be run again. This
                    # role's work loop has no 'failed' bucket, so without this
                    # nothing here would ever retry it: the video would sit
                    # failed with its files beside it, and a re-pose request
                    # for it would stay claimed until it went stale a day
                    # later. A restart is the retry.
                    from mousereach.watcher import repose
                    declared = repose.declared_scorer()
                    has_pose = bool(declared) and any(
                        repose.scorer_of(h) == declared
                        for h in dlc_queue.glob(f"{video_id}DLC*.h5"))
                    # A video that would have to be posed again keeps the
                    # wait after its failure across a restart.
                    if not has_pose and not self._failed_wait_over(existing):
                        continue
                    self.db.force_state(
                        video_id, 'dlc_complete' if has_pose else 'dlc_queued',
                        reason=f"retrying after a failure on this node "
                               f"(attempt {int(existing.get('error_count') or 0) + 1} "
                               f"of {getattr(self.config, 'max_retries', 3)}); "
                               f"its files are still in DLC_Queue",
                        current_path=str(mp4), source_path=str(mp4),
                        error_message=None)
                    logger.info(f"{video_id}: retrying after failure "
                                f"({'pose present' if has_pose else 'needs pose'})")
                continue  # Already tracked

            # Determine state from sibling files
            h5_files = list(dlc_queue.glob(f"{video_id}DLC*.h5"))
            json_files = list(dlc_queue.glob(f"{video_id}_*.json"))
            has_pipeline = any(
                f.name.endswith(('_segments.json', '_reaches.json', '_pellet_outcomes.json'))
                for f in json_files
            )

            if h5_files and has_pipeline:
                target_state = 'processed'
            elif h5_files:
                target_state = 'dlc_complete'
            else:
                target_state = 'dlc_queued'

            try:
                self.db.register_video(
                    video_id=video_id,
                    source_path=str(mp4),
                    current_path=str(mp4),
                )
                if target_state != 'discovered':
                    self.db.force_state(
                        video_id, target_state,
                        reason="recovered from files on this node's disk that "
                               "had no database row")
                recovered += 1
                logger.debug(f"Recovered orphan {video_id} as {target_state}")
            except Exception as e:
                logger.debug(f"Could not recover orphan {video_id}: {e}")

        if recovered > 0:
            logger.info(f"Recovered {recovered} orphaned videos from DLC_Queue")

    # =========================================================================
    # SCAN PHASE
    # =========================================================================

    def _scan_phase(self):
        """Scan NAS for new collages/singles and check for DLC completions."""
        # Phase 0: keep this node's claims on shared singles alive and hand back
        # claims a dead node left (watcher/single_claim.py). First, because the
        # scan below can take many minutes on a shared drive.
        self._single_claim_upkeep(force=True)
        # Shared-record writes that failed since the last scan (see
        # _sync_to_connectome), and a startup fill the record interrupted.
        # Before the scan, so other nodes see them sooner. The reconnect is
        # tried here first, not only when a collage
        # comes up for selection, or a node that started mid-pose with the
        # record unreachable would stay disconnected until that pose ended.
        self._retry_coordinator()
        self._retry_failed_shared_writes()
        self._finish_shared_record_fill()

        # Phase A: Scan for new files and check stability
        scan_result = self.file_watcher.scan()
        if scan_result.new_collages or scan_result.new_singles or scan_result.stable_ready:
            logger.info(
                f"Scan: {scan_result.new_collages} new collages, "
                f"{scan_result.new_singles} new singles, "
                f"{scan_result.stable_ready} now stable"
            )

        # Collages that used up their retries: listed for a person
        # (_list_parked_collages), not left with a DEBUG line.
        self._list_parked_collages()
        self._list_stuck_collage_claims()
        # 'cropped' marks still owed to the shared claim table, on every scan:
        # until now they were resent only when a collage came up for
        # selection, which a node with no collage left to crop never reached.
        self._retry_unsynced_collage_claims()

        # Phase B: Check for DLC completions (h5 files appearing)
        self._scan_for_dlc_completions()

        # Phase B2: Pick up anything dropped straight into this node's queue.
        # The startup sweep catches these too, but only at startup -- a file
        # dropped while the watcher was running sat there until a restart.
        try:
            self._adopt_untracked_queue_files()
        except Exception as e:
            logger.warning(f"Could not check the DLC queue for dropped files: {e}")

        # Phase C: Pull re-pose requests from shared storage. A node that runs
        # the version scan asks for new poses by writing one small file per
        # video into Processing/Repose_Queue; this GPU node copies the archived
        # video into its own DLC_Queue and queues it. Pull, not push: no node
        # needs to know another exists (watcher/repose.py).
        try:
            from mousereach.watcher import repose
            latched = getattr(self, '_repose_latched', None)
            if latched is None:
                latched = self._repose_latched = set()
            self._repose_heartbeat(force=True)
            # Asked again here, not only at the top of the loop. WHY: taking a
            # request copies a whole archived video over the network onto
            # this PC's disk, and the scan before this point can take many
            # minutes on a shared drive. A recording that started meanwhile
            # must not share the disk with that copy. The heartbeat above
            # still ran, so claims this node already holds stay alive.
            if self._is_paused():
                return
            retry_after = getattr(self, '_repose_retry_after', None)
            if retry_after is None:
                retry_after = self._repose_retry_after = {}
            dlc_cfg = self.config.dlc_config_path
            summary = repose.consume_requests(
                self.db, dlc_queue=Paths.DLC_QUEUE, hostname=self.hostname,
                batch=getattr(self.config, 'repose_batch', 2),
                max_retries=getattr(self.config, 'max_retries', 3),
                can_pose=bool(dlc_cfg and Path(dlc_cfg).exists()),
                on_queued=lambda vid, mp4: self._sync_to_connectome(
                    vid, 'dlc_queued', source_path=str(mp4)),
                latched=latched, retry_after=retry_after)
            if summary.get('queued') or summary.get('completed'):
                logger.info(f"Re-pose requests: queued {summary['queued']} video(s) "
                            f"for DLC on this node, {summary['completed']} already posed")
        except Exception as e:
            logger.warning(f"Re-pose request scan failed (non-fatal): {e}")

    def _repose_heartbeat(self, force: bool = False) -> None:
        """Touch this node's claimed re-pose requests so the publisher knows
        the node is alive (repose.heartbeat). Never raises.

        Called from every scan, and from the paused branch of the main loop.
        WHY while paused: the scan is skipped while paused, and a claim with
        no heartbeat for repose.STALE_S (a day) is handed back to the queue --
        so a long recording day would give away work this node already copied
        and queued, and another GPU node would pose it a second time.

        Rate-limited to one call per poll interval unless ``force`` (the scan
        forces it, as it always has): the paused loop wakes every poll, and
        the heartbeat lists a folder on the shared drive.
        """
        interval = float(getattr(self.config, 'poll_interval_seconds', 30) or 30)
        now = time.monotonic()
        last = getattr(self, '_last_repose_heartbeat', None)
        if not force and last is not None and now - last < interval:
            return
        self._last_repose_heartbeat = now
        try:
            from mousereach.watcher import repose
            repose.heartbeat(self.db, hostname=self.hostname)
        except Exception as e:
            logger.warning(f"Re-pose heartbeat failed (non-fatal): {e}")

    def _while_paused(self) -> None:
        """Keep claimed re-pose requests and the singles this node has started
        alive while paused (see _repose_heartbeat and _single_claim_upkeep),
        and give back every single it has not started (_give_back_unstarted)."""
        self._repose_heartbeat()
        self._give_back_unstarted()
        self._single_claim_upkeep(sweep=False)

    # =========================================================================
    # WORK QUEUE
    # =========================================================================

    def _requeue_due_pose_failures(self) -> None:
        """Offer a failed pose (or hand-off) again once its wait is over.

        The record is the video row itself: error_count and last_error_at,
        written by mark_failed, so it survives a restart. The wait is
        db.retry_wait_seconds (doubles with each failure, capped) and
        watcher.max_retries ends it. Until then the row stays 'failed', which
        no work bucket selects, so it never counts as work waiting. A failed
        copy from the shared folder has its own retry (state.py). Never
        raises."""
        try:
            limit = int(getattr(self.config, 'max_retries', 3) or 3)
            rows = self.db.get_videos_in_state('failed')
        except Exception as e:
            logger.debug(f"could not look for failed poses: {e}")
            return
        for row in rows:
            vid = row.get('video_id')
            try:
                if (not row.get('last_error_at')
                        or int(row.get('error_count') or 0) >= limit
                        or not self._failed_wait_over(row)
                        or (row.get('error_message') or '').startswith(
                            single_claim.COPY_FAILED_REASON)):
                    continue
                queued = Path(Paths.DLC_QUEUE) / f"{vid}.mp4" if Paths.DLC_QUEUE else None
                door = single_claim.front_door()
                if (queued is not None and queued.is_file()
                        and not self._queue_copy_elsewhere(vid, row.get('mark_reason'))):
                    from mousereach.watcher import repose
                    declared = repose.declared_scorer()
                    posed = bool(declared) and any(
                        repose.scorer_of(h) == declared
                        for h in queued.parent.glob(f"{vid}DLC*.h5"))
                    state, path = ('dlc_complete' if posed else 'dlc_queued'), queued
                elif door is not None and (door / f"{vid}.mp4").is_file():
                    state, path = 'validated', door / f"{vid}.mp4"
                else:
                    continue        # no copy this node may work
                self.db.force_state(
                    vid, state, current_path=str(path), error_message=None,
                    reason=f"retrying after a failure (attempt "
                           f"{int(row.get('error_count') or 0) + 1} of {limit})")
                logger.info(f"{vid}: its wait after a failure is over; offered again")
            except Exception as e:
                logger.warning(f"{vid}: could not offer it again ({e})")

    def _select_work_item(self, admit_deferred: bool = True):
        """
        One pass over this node's work buckets -- priority animal first,
        then the configured order, random within the winning tier.

        Called twice per cycle by BaseOrchestrator._get_next_work_item: once
        with admit_deferred=False, and only if that finds nothing at all, once
        with it True. Every pick below is tested for None, because a bucket
        can be non-empty and still yield nothing on the first pass.

        ADMIT / DRAIN. Only the buckets that bring NEW work onto this node
        honour admit_deferred:

          ADMIT (gated):    single_dlc (2), collage (3)
          DRAIN (ungated):  archive_local (1a), local_pipeline (1b, 1c),
                            stage_to_nas (1c)

        The drain buckets finish work whose files are already on this node's
        disk. Holding them back does not save the GPU for anything -- the
        collage and DLC-queue buckets below are where a deferred session would
        actually consume it -- and it does strand results: a node with a
        backlog is never idle, so a deferred archive or stage never happens
        at all. They are still ORDERED by the policy: inside each bucket the
        preferred tier is picked first.

        Priority:
        1. Stage DLC-complete videos to NAS (finish what's done)
        2. Run DLC on a queued single
        3. Crop next collage (only when nothing in-flight)
        """
        priority_animal = self._get_priority_animal()
        self._requeue_due_pose_failures()

        # Priority 1a: Archive locally processed videos (also_process mode)
        # DRAIN: the result exists; filing it is a file move, not analysis.
        if self.config.also_process:
            processed = [v for v in self.db.get_videos_in_state('processed')
                         if not self._archive_backoff_active(v['video_id'])]
            pick = self._pick_from_pool(processed, priority_animal, 'animal_id',
                                        randomize=False)
            if pick is not None:
                return {
                    'type': 'archive_local',
                    'id': pick['video_id'],
                    'data': pick
                }

        # Priority 1b: Run local pipeline on DLC-complete videos (also_process mode)
        # DRAIN: the video and its pose are already here, already occupying
        # this node's disk. Finishing it is what frees the node.
        if self.config.also_process:
            # A video held for its hand scores is skipped until the scores
            # file changes (_waiting_for_hand_scores): running it again could
            # only hold it again.
            processing = [v for v in self.db.get_videos_in_state('processing')
                          if not self._waiting_for_hand_scores(v['video_id'])
                          and not self._route_refused_waiting(v['video_id'])]
            pick = self._pick_from_pool(processing, priority_animal, 'animal_id')
            if pick is not None:
                return {
                    'type': 'local_pipeline',
                    'id': pick['video_id'],
                    'data': pick
                }

        # Priority 1c: Videos with DLC complete - stage to NAS or run local pipeline
        # DRAIN either way. Handing the pose to the processing server is a file
        # move, and the server applies its own admit rule when it decides what
        # to RUN -- holding a finished pose on this node's disk buys nothing and
        # hides the work from every other node. Running the pipeline on it here
        # is finishing a video this node already has.
        # For staging, prefer priority animal but no randomization (stage ASAP).
        videos = self.db.get_videos_in_state('dlc_complete')
        # Rows already KNOWN to have no file here never get a work slot. WHY:
        # cross-node recovery learns about videos another machine holds, and
        # registers them with the NO_FILE_HERE placeholder. Each such row was
        # still selected, and the handler then spent the whole poll interval
        # discovering there was no file -- one row per poll, so six of them cost
        # six polls (minutes, measured on a GPU node).
        # The retirement itself is right and is left alone; only the cost of
        # rediscovering a fact already written in the row is removed. A row with
        # NO recorded path is NOT skipped: locate_video_file may still find its
        # file, which is how a node picks up work that really is here.
        from mousereach.watcher.db import WatcherDB as _WatcherDB
        _no_file_here = getattr(self.db, 'NO_FILE_HERE', _WatcherDB.NO_FILE_HERE)
        videos = [v for v in videos
                  if (v.get('current_path') or v.get('source_path')) != _no_file_here]
        stage = 'local_pipeline' if self.config.also_process else 'stage_to_nas'
        pick = self._pick_from_pool(videos, priority_animal, 'animal_id',
                                    randomize=False)
        if pick is not None:
            return {
                'type': stage,
                'id': pick['video_id'],
                'data': pick
            }

        # Priority 2: Videos queued for DLC (preferred tier first, random within tier)
        # ADMIT: running DLC is the expensive GPU analysis this node exists for.
        # Starting one on a deferred session is exactly the thing that must wait
        # until there is nothing else. Nothing strands: a queued video holds no
        # slot against a cap, and the next pass takes it the moment the node is
        # idle.
        videos = self.db.get_videos_in_state('dlc_queued')
        pick = self._pick_from_pool(videos, priority_animal, 'animal_id',
                                    allow_deferred=admit_deferred)
        if pick is not None:
            return {
                'type': 'single_dlc',
                'id': pick['video_id'],
                'data': pick
            }

        # Priority 2b: A video somebody left in the shared singles folder.
        # ADMIT: adopting one brings a new file onto this node and creates new
        # GPU work, so it waits behind the videos already queued.
        #
        # discover_new_singles records these as 'validated', and a
        # state no job list selects is one where the file is noticed,
        # written into the database, and then ignored for good. Somebody
        # dropping a video where the folder layout says videos go is the most
        # ordinary thing a person can do, and it has to work.
        #
        # Two filters (both kept in memory): a single whose claim was just
        # refused waits out its backoff so the collages below still get cropped
        # (_note_single_claim_refused), and none are taken at all while this
        # node's recent poses keep failing (_note_pose_result).
        #
        # Deliberately NOT a third filter: whether the row's recorded path
        # exists. The staging bucket above skips rows whose path is the
        # NO_FILE_HERE placeholder, and extending that to a real path test here
        # would be wrong. A validated row's recorded path is often ANOTHER
        # node's local path, copied from the shared record as a breadcrumb,
        # while the file itself sits in the shared singles folder ready to be
        # adopted -- so an unresolvable path is not evidence of an unadoptable
        # video, and only locate_video_file (which searches that folder) can
        # tell them apart. The handler already calls it.
        # The cost of leaving this unfiltered is bounded and self-clearing:
        # every path through _adopt_single_for_dlc takes the row OUT of
        # 'validated' -- a finished or held video is recorded as such and costs
        # no poll at all (the handler returns True), a vanished file is marked
        # unresolvable, a second copy of another node's claim likewise. So a
        # raced row costs one poll, once, not a poll per cycle for ever.
        # (tests/test_adopt_single_offers_rows_with_stale_paths.py)
        #
        # One poll per raced row stopped being small once nodes shared what they
        # cut: every node registers every shared video, and each
        # video another node takes first cost every other node one whole work
        # cycle -- many in a row on one node while hundreds of recordings
        # waited to be cut. So the rows are first checked against a LISTING of
        # the places the handler takes a video from (_split_gone_singles: the
        # same places locate_video_file searches, plus this node's own claim
        # folder), and the ones whose file is in none of them are set aside in
        # one pass, exactly as the handler would have, without a work slot.
        if self._singles_braked():
            videos = []
        else:
            videos = [v for v in self.db.get_videos_in_state('validated')
                      if not self._single_claim_backoff_active(v['video_id'])]
            videos = self._split_gone_singles(videos)
        pick = self._pick_from_pool(videos, priority_animal, 'animal_id',
                                    allow_deferred=admit_deferred)
        if pick is not None:
            return {
                'type': 'adopt_single',
                'id': pick['video_id'],
                'data': pick
            }

        # Priority 3: Crop next collage (Pillar first, random within tier)
        # Not offered at all when the coordination database failed to start:
        # the handler would refuse every one (no claim, no crop), and picking
        # a collage only to refuse it costs a copy of watcher.db to the share
        # each poll. Keyed on the RECORDED failure, so a node built without
        # the constructor keeps its ordinary selection.
        # The retry (_retry_coordinator) is rate-limited, so a node whose
        # database is still down pays one attempt every few minutes, not one
        # per poll.
        if (getattr(self, '_coordinator_init_error', None) is not None
                and not self._retry_coordinator()):
            self._warn_collage_claims_unavailable()
            return None
        self._retry_unsynced_collage_claims()
        # A collage another host is cropping is skipped until its recheck time
        # (_park_collage_claimed_elsewhere), so the loop moves on to others.
        collages = [c for c in self.db.get_collages_in_state('stable')
                    if not self._claim_backoff_active(c.get('filename'))]
        # ADMIT: cropping a collage creates new local files and new DLC work.
        pick = self._pick_from_pool(collages, priority_animal, 'animal_ids',
                                    is_collage=True,
                                    allow_deferred=admit_deferred)
        if pick is not None:
            return {
                'type': 'collage',
                'id': pick['filename'],
                'data': pick
            }

        return None

    # =========================================================================
    # DISPATCH
    # =========================================================================

    def _dispatch_work(self, work: dict):
        """Route work to appropriate handler."""
        work_type = work['type']
        work_id = work['id']

        try:
            ok = None
            if work_type == 'collage':
                ok = self._process_collage(work)
            elif work_type == 'adopt_single':
                ok = self._adopt_single_for_dlc(work)
            elif work_type == 'single_dlc':
                # While a pose runs, the stop watchdog leaves the process alone
                # (shared_drive.StopWatchdog): it is local GPU work that ends.
                self._posing_since = time.monotonic()
                try:
                    ok = self._process_single_dlc(work)
                finally:
                    self._posing_since = None
            elif work_type == 'stage_to_nas':
                ok = self._stage_to_nas(work)
            elif work_type == 'local_pipeline':
                ok = self._run_local_pipeline(work)
            elif work_type == 'archive_local':
                ok = self._archive_locally_processed(work)
            else:
                # A row producing unrecognised work would be re-selected
                # forever; fail it so the loop cannot spin on it.
                logger.warning(f"Unknown work type: {work_type} -- marking {work_id} failed")
                self.db.mark_failed(work_id, f"unknown work type: {work_type}")
                return False

            # Backup local DB to NAS after each successful work item
            self._backup_local_db()
            # A handler that explicitly declined (returned False) did no
            # work; the main loop must sleep, not spin (legacy handlers
            # returning None count as progress).
            return ok is not False

        except Exception as e:
            if self._outage_error(e):
                raise              # _dispatch_guarded puts it back; not a failure
            error_msg = f"{work_type} failed: {str(e)}"
            logger.error(f"Work item {work_id} failed: {e}", exc_info=True)

            if work_type == 'collage':
                self._fail_collage_after_dispatch_error(work_id, error_msg)
            elif not self._already_failed(work_id):
                self.db.mark_failed(work_id, error_msg)
            return False

    def _fail_collage_after_dispatch_error(self, collage_filename: str,
                                           error_msg: str) -> None:
        """Record a collage error that escaped its handler. Never raises.

        WHY not simply write 'failed': only a collage that got as far as
        'cropping' may become 'failed' (db.COLLAGE_TRANSITIONS). An error
        BEFORE the crop started -- while the claim was checked or the children
        were looked up -- leaves the row 'stable', and 'stable' -> 'failed' is
        refused with a ValueError. That ValueError would leave this handler
        for the main loop, the row would stay 'stable' and the same collage be
        picked again at once, every poll. So:

          * 'cropping': record 'failed' with the error, as before; the intake
            scan retries it up to max_retries (state.py).
          * already 'failed' (the crop's own handler wrote it): nothing more.
          * anything else ('stable'): write no state, log the error, and do not
            pick the collage again for _CLAIM_RECHECK_S (the same wait used for
            a collage another node is cropping), so a passing error is retried
            and a lasting one does not spin the loop.
        """
        try:
            state = (self.db.get_collage(collage_filename) or {}).get('state')
        except Exception as e:
            state = None
            logger.debug(f"could not read collage {collage_filename}'s state: {e}")
        try:
            if state == 'cropping':
                self.db.update_collage_state(collage_filename, 'failed',
                                             validation_error=error_msg)
                return
            if state == 'failed':
                return
        except Exception as e:
            logger.error(f"Collage {collage_filename}: {error_msg}; and it could not be "
                         f"recorded as failed ({type(e).__name__}: {e})")
        backoff = getattr(self, '_claim_backoff', None)
        if backoff is None:
            backoff = self._claim_backoff = {}
        backoff[collage_filename] = time.monotonic() + self._CLAIM_RECHECK_S
        logger.error(
            f"Collage {collage_filename}: {error_msg} (before its crop started; row "
            f"left '{state or 'unknown'}'). Tried again in "
            f"{self._CLAIM_RECHECK_S // 60} minutes.")

    # =========================================================================
    # DRY RUN
    # =========================================================================

    def dry_run(self):
        """Print the read-only preview (watcher/preview.py). WHY not a scan:
        the real scans register files and move
        videos between states -- a dry run that changes things."""
        from mousereach.watcher.preview import preview
        for line in preview(self.config, getattr(self.db, "db_path", None)):
            print(line)

    # =========================================================================
    # DLC COMPLETION SCANNING
    # =========================================================================

    def _scan_for_dlc_completions(self) -> int:
        """
        Scan for h5 files matching videos in dlc_queued or dlc_running state.

        DLC outputs h5 files to DLC_Queue (same dir as input video).
        This detects them and advances state to dlc_complete.
        """
        dlc_queue_dir = Paths.DLC_QUEUE
        if not dlc_queue_dir or not dlc_queue_dir.exists():
            return 0

        count = 0
        from mousereach.watcher import repose
        declared = repose.declared_scorer()

        for state in ('dlc_queued', 'dlc_running'):
            videos = self.db.get_videos_in_state(state)
            for video in videos:
                video_id = video['video_id']
                h5_files = list(dlc_queue_dir.glob(f"{video_id}DLC*.h5"))
                if not h5_files:
                    continue
                # A video queued to be RE-posed is only complete when a pose
                # from the declared model exists. An older pose beside it (a
                # leftover from an interrupted stage) must not count as done,
                # or the old pose would be staged as the "new" one.
                declared_hits = ([h for h in h5_files if repose.scorer_of(h) == declared]
                                 if declared else h5_files)
                if declared_hits:
                    dlc_path = select_pose_file(declared_hits, expected_scorer=declared or None)
                elif (video.get('mark_reason') or '').startswith(repose.REASON_PREFIX):
                    continue                    # still waiting for the new pose
                else:
                    dlc_path = select_pose_file(h5_files)
                if dlc_path:
                    logger.info(f"DLC completion detected: {video_id} -> {dlc_path.name}")

                    if state == 'dlc_queued':
                        self.db.update_state(video_id, 'dlc_running')
                    self.db.update_state(
                        video_id, 'dlc_complete',
                        dlc_output_path=str(dlc_path),
                        current_path=str(dlc_queue_dir / f"{video_id}.mp4")
                    )
                    self.db.log_step(video_id, 'dlc', 'completed', message=dlc_path.name)
                    count += 1

        return count

    # =========================================================================
    # COLLAGE PROCESSING
    # =========================================================================

    def _expected_children(self, collage_filename: str) -> list:
        """The collage's non-blank children, from its filename alone:
        ``[{position, animal_id, offspring_stem}]``. [] when the name cannot be
        parsed (the crop then decides, exactly as before).

        The cropper names each child ``{date}_{animal_id}_{last}.mp4`` from the
        collage name, so a child's id is known BEFORE cropping -- which is what
        lets a collage whose children are all finished be skipped without
        spending a crop on it.
        """
        try:
            from mousereach.video_prep.core.collage_provenance import expected_offspring
            return [c for c in expected_offspring(collage_filename)
                    if not c.get('blank') and c.get('offspring_stem')]
        except Exception as e:
            logger.debug(f"could not derive the children of {collage_filename}: {e}")
            return []

    def _record_collage_needs_no_crop(self, collage_filename: str, collage_data: dict,
                                      children: list, verdicts: dict) -> bool:
        """Every child is finished or held: record that instead of cropping.

        Each child row is set to its real state, the collage is marked
        'cropped' here with the reason in its processing log, and the shared
        claim this node holds is marked 'cropped' too, so no other node crops
        it either. Returns True: the collage has been dealt with and its row
        has left 'stable', so the loop cannot pick it again.
        """
        recorded = 0
        for child in children:
            stem = child['offspring_stem']
            try:
                if self._record_finished_child(
                        stem, verdicts[stem], collage_filename,
                        self._child_metadata(stem, child.get('animal_id', ''),
                                             child.get('position'), collage_data)):
                    recorded += 1
            except Exception as e:
                logger.warning(f"{stem}: {verdicts[stem][1]}, but its row could not "
                               f"be recorded ({e})")
        reason = (f"not cropped: all {len(children)} expected child video(s) are "
                  f"already analysed or held for review "
                  f"({recorded} row(s) corrected on this node)")
        self.db.force_collage_state(collage_filename, 'cropped',
                                    videos_created=0, videos_skipped=len(children))
        self.db.log_step(collage_filename, 'crop', 'skipped', message=reason)
        logger.info(f"Collage {collage_filename}: {reason}")
        try:
            if self.coordinator.update_collage_state(
                    collage_filename, 'cropped', only_if_held_by=self.hostname,
                    singles_created=0) is False:
                self._warn_claim_lost_while_cropping(collage_filename)
        except Exception as e:
            self._note_unsynced_collage_claim(collage_filename, 0, e)
        return True

    def _set_aside_if_recording_issue(self, collage_filename: str, collage_data: dict) -> bool:
        """True when the collage is a recording issue and has been dealt with:
        set aside (or already set aside by another machine or a person), its
        row here 'recording_issue', the shared claim marked 'recording_issue'
        so no machine takes it over. False: crop it as usual.

        A check that could not run (no ffmpeg, the share did not answer) is
        False with a WARNING: the crop then runs and fails, or not, on its own
        -- an outage is never taken for a failed recording."""
        from mousereach.watcher import recording_issue as ri
        nas = getattr(Paths, 'NAS_ROOT', None)
        folder = ri.problematic_dir(nas) if nas else None
        source = Path(collage_data.get('source_path') or '')
        reason = None
        if folder is not None and ri.reason_path(folder, collage_filename).exists():
            data = ri.read_marks(nas).get(collage_filename) or {}
            reason = data.get('reason') or 'set aside as a recording issue'
            ri.finish_interrupted_moves(source.parent if source.name else None, nas,
                                        {collage_filename: data})
        else:
            verdict = ri.assess(source, ri.CheckSettings.from_config(self.config))
            if verdict.outcome == 'cannot_check':
                logger.warning(f"Collage {collage_filename}: the recording check could not "
                               f"run ({verdict.reason}); cutting as usual")
                return False
            if not verdict.is_issue:
                return False
            reason = verdict.reason
            if folder is None:
                logger.warning(f"Collage {collage_filename}: {reason}; but nas_root is not "
                               f"set, so it cannot be set aside -- not cut this poll")
                return True
            try:
                ri.set_aside(source, reason, ri._flagged_by_machine(),
                             verdict.measurements, nas)
            except Exception as e:
                # Not moved (e.g. a different file of the same name is already
                # set aside). Never cut. The row goes to 'failed' with the
                # reason, NOT to 'recording_issue': with no reason file beside
                # it, the next scan would read that as a person's release and
                # loop. 'failed' retries up to watcher.max_retries and then the
                # collage is listed for a person (_list_parked_collages).
                why = f"{reason}; it could not be set aside ({e}). Not cut."
                logger.warning(f"Collage {collage_filename}: {why}")
                try:
                    self.coordinator.release_collage_claim(collage_filename, self.hostname)
                except Exception:
                    pass
                try:
                    self.db.force_collage_state(collage_filename, 'failed',
                                                validation_error=why[:500])
                except Exception as e2:
                    logger.warning(f"Collage {collage_filename}: could not record "
                                   f"the failure ({e2})")
                return True
        ri.mark_row(self.db, collage_filename, reason)
        try:
            self.coordinator.update_collage_state(
                collage_filename, ri.STATE, only_if_held_by=self.hostname)
        except Exception as e:
            logger.debug(f"could not mark the shared claim on {collage_filename}: {e}")
        return True

    def _process_collage(self, work: dict):
        """Copy collage from NAS to local, crop into singles, queue for DLC.

        Returns False whenever this node did nothing with the collage (no
        claim, claim lost, claim check failed) so the main loop sleeps instead
        of re-picking it at full speed; True when the collage was cropped or
        recorded as needing no crop. A failed crop raises, after the shared
        claim is released so another attempt is possible.
        """
        from mousereach.video_prep.core.cropper import crop_collage

        collage_filename = work['id']
        collage_data = work['data']

        logger.info(f"Processing collage: {collage_filename}")

        # Cross-PC dedup: hold the shared claim before anything else. Fails
        # closed -- see _hold_collage_claim.
        if not self._hold_collage_claim(collage_filename):
            return False

        # A failed recording (empty, a fraction of a second, unreadable) is
        # never cut: it is set aside as a recording issue instead
        # (watcher/recording_issue.py). Checked under the claim, so exactly one
        # machine moves it.
        if self._set_aside_if_recording_issue(collage_filename, collage_data):
            return True

        # A recording of the wrong frame size would be cut in the wrong places:
        # not cut, not moved (watcher/recording_size.py).
        from mousereach.watcher import recording_size
        held = recording_size.intake_check(self, collage_filename, collage_data)
        if held is not None:
            return held

        # A collage whose children are ALL finished or held needs no crop.
        # Asked before cropping because the children's ids follow from the
        # collage name; a node with a fresh or partial database would otherwise
        # re-crop and re-pose finished work (see _already_done_or_held).
        children = self._expected_children(collage_filename)
        if children:
            verdicts = {c['offspring_stem']: self._already_done_or_held(c['offspring_stem'])
                        for c in children}
            if all(verdicts.values()):
                return self._record_collage_needs_no_crop(
                    collage_filename, collage_data, children, verdicts)

        self.db.update_collage_state(collage_filename, 'cropping')
        self.db.log_step(collage_filename, 'crop', 'started')

        start_time = time.time()
        # Before the try: a failed crop's cleanup reads it to decide whether
        # the shared claim may be released (_release_claim_after_failed_crop).
        videos_created = 0

        try:
            # Source path on NAS (D:)
            source_path = Path(collage_data['source_path'])
            if not source_path.exists():
                raise FileNotFoundError(f"Collage not found: {source_path}")

            # Copy collage to local working dir
            local_collage = self.working_dir / source_path.name
            logger.info(f"Copying collage to working dir: {source_path} -> {local_collage}")

            if not safe_copy(source_path, local_collage, verify=True):
                raise IOError(f"Failed to copy collage to working directory")

            # Crop collage to singles. Two ways to run it, exactly as the pose
            # has: with no recording programs configured, in this process as
            # before; with programs configured, in a child process this node can
            # stop part-way (video_prep/core/crop_interruptible.py), asking the
            # recording guard every couple of seconds. WHY: ffmpeg runs once per
            # animal for minutes, and an operator who opened the recording
            # program should not have to wait for that.
            logger.info(f"Cropping collage: {collage_filename}")
            if getattr(self.config, 'pause_while_running', None):
                from mousereach.video_prep.core.crop_interruptible import (
                    run_crop_collage_interruptible)
                crop_outcome = run_crop_collage_interruptible(
                    input_path=local_collage,
                    output_dir=self.working_dir,
                    should_abort=self._recording_abort_reason,
                )
                if crop_outcome.get('status') == 'aborted':
                    raise _CropAborted(crop_outcome.get('abort_reason') or 'stopped part-way')
                if crop_outcome.get('status') != 'success':
                    raise RuntimeError(f"crop failed: {crop_outcome.get('error')}")
                crop_results = crop_outcome.get('results') or []
            else:
                crop_results = crop_collage(
                    input_path=local_collage,
                    output_dir=self.working_dir,
                    verbose=False
                )

            # Register each cropped single and move to DLC_Queue
            videos_created = 0
            videos_skipped = 0
            # Cut children that reached neither the share nor this node's DLC
            # queue (see below): they fail the collage like a slot ffmpeg
            # could not cut.
            unplaced = []

            for result in crop_results:
                if result['status'] == 'skipped':
                    videos_skipped += 1
                    logger.debug(f"Skipped position {result['position']}: {result.get('animal_id', '?')} (blank)")
                    continue

                if result['status'] != 'success':
                    logger.warning(f"Crop failed for position {result['position']}: {result.get('error')}")
                    continue

                output_path = Path(result['output_path'])
                video_id = get_video_id(output_path.name)

                animal_id = result.get('animal_id', '')
                metadata = self._child_metadata(video_id, animal_id,
                                                result.get('position'), collage_data)

                # A child that is finished, or held for a person, is never
                # queued for DLC: its row is recorded in its real state instead
                # (see _already_done_or_held). Checked again here, per child,
                # because the collage as a whole still needed cropping.
                verdict = self._already_done_or_held(video_id)
                if verdict:
                    self._record_finished_child(video_id, verdict, collage_filename,
                                                metadata)
                    videos_skipped += 1
                    continue

                # Register video in DB
                self.db.register_video(
                    video_id=video_id,
                    source_path=str(output_path),
                    collage_id=collage_filename,
                    current_path=str(output_path),
                    **metadata
                )

                # A collage can be re-claimed after its children have already been
                # cropped and run -- e.g. the collage file is still sitting in the
                # intake folder from a previous pass. Those children are finished
                # work. Re-validating one raises on the transition (archived ->
                # validated is not permitted), and PERMITTING that transition would
                # be worse than the crash: it would silently reset finished videos
                # and re-queue them for DLC. So leave any child that has already
                # moved past discovery alone. 'failed' is the one prior state worth
                # re-driving, and failed -> validated is already a legal retry.
                # 'validated' MUST be re-driven, not skipped. It means the child was
                # cropped and registered but the DLC_Queue copy never succeeded --
                # and the cleanup below deletes the working-dir crop regardless, so
                # a 'validated' child has no file anywhere. Re-cropping is the only
                # way to recover it. 
                prior_state = (self.db.get_video(video_id) or {}).get('state')
                if prior_state and prior_state not in ('discovered', 'validated', 'failed'):
                    videos_skipped += 1
                    logger.info(
                        f"Skipping {video_id}: already at '{prior_state}' "
                        f"(collage re-claimed; child already processed)")
                    continue

                self.db.update_state(video_id, 'validated', current_path=str(output_path))

                # Keep only what this node is about to start; the rest of the
                # recording goes into the shared singles folder for any node
                # (see _hand_out_instead_of_keeping).
                if self._hand_out_instead_of_keeping(output_path, video_id,
                                                     collage_filename):
                    videos_created += 1
                    continue

                # Put the ARTEFACT where another node could take it over, not just
                # the fact that it exists (see _publish_cropped_single).
                published = self._publish_cropped_single(output_path, video_id)
                queued = False

                # Move single to DLC_Queue on local drive. Copied from the LOCAL
                # working file, not from the shared copy just made: this node
                # already has the bytes, and reading them back over the network
                # would pay the cost twice.
                if Paths.DLC_QUEUE:
                    Paths.DLC_QUEUE.mkdir(parents=True, exist_ok=True)
                    dlc_queue_path = Paths.DLC_QUEUE / output_path.name
                    if safe_copy(output_path, dlc_queue_path, verify=True):
                        self.db.update_state(video_id, 'dlc_queued', current_path=str(dlc_queue_path))
                        # Put the child on record in the shared table now, not
                        # at its first pose. WHY: a claim left in 'cropping'
                        # is refused for takeover while its collage has
                        # children on record (coordination.try_claim_collage);
                        # a child first synced at 'dlc_running' was invisible
                        # for as long as it waited in this node's queue.
                        self._sync_to_connectome(video_id, 'dlc_queued',
                                                 collage_id=collage_filename,
                                                 source_path=str(dlc_queue_path))
                        logger.info(f"Created and queued: {video_id}")
                        videos_created += 1
                        queued = True
                    else:
                        logger.error(f"Failed to copy {video_id} to DLC_Queue")
                else:
                    logger.error("DLC_QUEUE path not configured")

                # Neither copy exists: the working file is the ONLY copy of
                # this cut, and the cleanup below deletes the working files.
                # WHY it fails the collage: recording it 'cropped'
                # anyway (here and on the shared claim) would mean no node ever cuts
                # this child again and its session is lost. Counted as a
                # failed slot, the collage is retried like a slot ffmpeg could
                # not cut; the retry re-drives this 'validated' child. Its
                # working file is kept (not deleted with the others) until a
                # later attempt places a copy. A child that reached the share
                # but not the queue is placed: the share copy is claimed by
                # this node and is adopted from there.
                if published is None and not queued:
                    unplaced.append({
                        'position': result.get('position'),
                        'animal_id': animal_id,
                        'output_path': str(output_path),
                        'status': 'failed',
                        'error': (f"{video_id} was cut, but copied neither to the "
                                  f"shared drive nor into this node's DLC queue"),
                    })

            # A slot ffmpeg could not cut is a collage NOT cropped. WHY: it was
            # recorded 'cropped' anyway ("0 singles" when every slot failed), so
            # nothing ever retried it -- whole sessions were never cut.
            # Clean the working copies here (the failure
            # path below does not), then fail the collage the usual way: it is
            # retried while its file is still in the intake (state.py, up to
            # max_retries), the singles already cut are skipped on the retry, and
            # the shared claim is kept while this node carries any of them.
            failed_slots = [r for r in crop_results if r.get('status') == 'failed']
            failed_slots += unplaced
            if failed_slots:
                keep = {Path(u['output_path']) for u in unplaced}
                local_collage.unlink(missing_ok=True)
                for result in crop_results:
                    if (result['status'] == 'success'
                            and Path(result['output_path']) not in keep):
                        Path(result['output_path']).unlink(missing_ok=True)
                raise RuntimeError(
                    "%d slot(s) could not be cut or placed (%s); the %d placed this time "
                    "are queued "
                    "and the collage will be retried" % (
                        len(failed_slots),
                        "; ".join("position %s %s: %s" % (r.get('position'),
                                                          r.get('animal_id', '?'),
                                                          r.get('error'))
                                  for r in failed_slots),
                        videos_created))

            # Update collage state
            duration = time.time() - start_time
            self.db.update_collage_state(
                collage_filename,
                'cropped',
                videos_created=videos_created,
                videos_skipped=videos_skipped
            )
            self.db.log_step(
                collage_filename,
                'crop',
                'completed',
                message=f"Created {videos_created} singles, skipped {videos_skipped}",
                duration=duration
            )

            logger.info(f"Collage cropped: {collage_filename} ({videos_created} singles, {videos_skipped} skipped)")

            # Sync collage completion to the shared coordination database. Not
            # best-effort any more: a claim left in 'cropping' can be taken over
            # after a day, so a lost 'cropped' is retried until it lands, and a
            # claim that turns out to be held by another host is said out loud.
            if self.coordinator:
                try:
                    if self.coordinator.update_collage_state(
                            collage_filename, 'cropped', only_if_held_by=self.hostname,
                            singles_created=videos_created) is False:
                        self._warn_claim_lost_while_cropping(collage_filename)
                except Exception as e:
                    self._note_unsynced_collage_claim(collage_filename, videos_created, e)

            # Cleanup working directory
            local_collage.unlink(missing_ok=True)
            for result in crop_results:
                if result['status'] == 'success':
                    Path(result['output_path']).unlink(missing_ok=True)

        except _CropAborted as stopped:
            # Caught BEFORE the generic handler: stopping for a recording is not
            # a failure of this collage. Its half-made singles are already
            # deleted; the local copy of the collage goes too, and the collage
            # waits to be cropped again. The shared claim is KEPT (this node
            # comes back to it, and nothing of it exists anywhere else).
            duration = time.time() - start_time
            local = locals().get('local_collage')
            if local is not None:
                Path(local).unlink(missing_ok=True)
            try:
                # force_: 'cropping' may only go to 'cropped' or 'failed', and
                # this is neither -- the collage is simply waiting again.
                self.db.force_collage_state(collage_filename, 'stable')
                self.db.log_step(collage_filename, 'crop', 'aborted',
                                 message=str(stopped), duration=duration)
            except Exception as e:
                logger.error(f"Collage {collage_filename}: crop was stopped ({stopped}) "
                             f"but the row could not be put back to waiting "
                             f"({type(e).__name__}: {e}); the next watcher start "
                             f"recovers it")
            logger.info(f"Collage {collage_filename}: crop stopped after {duration:.0f} s "
                        f"because {stopped}; partial singles removed, waiting to be "
                        f"cropped again (not counted as a failure)")
            return False

        except Exception as e:
            duration = time.time() - start_time
            try:
                self.db.update_collage_state(collage_filename, 'failed', validation_error=str(e))
                self.db.log_step(collage_filename, 'crop', 'failed', message=str(e), duration=duration)
            finally:
                self._release_claim_after_failed_crop(collage_filename, videos_created)
            raise
        return True

    def _release_claim_after_failed_crop(self, collage_filename: str,
                                         videos_created: int) -> None:
        """Give the shared claim back after this node's crop failed.

        WHY: a claim that outlives a failed crop forever would let the one node
        that cannot crop a collage stop every other node from trying.
        Released only when this node carries no child of the collage: none
        queued by this attempt, and none left in flight here by an earlier one
        (_collage_children_in_flight_here). Once a child is on this node it
        will be posed here, and letting another node re-crop the collage would
        pose that child a second time. Such a claim is KEPT: this node retries
        its own failed collage (discover_new_collages re-validates it), and no
        other node takes the claim over while those children are on record in
        the shared table (coordination.try_claim_collage). Never raises: the
        crop's own error is the one to report.
        """
        coordinator = getattr(self, 'coordinator', None)
        if coordinator is None:
            return
        try:
            carried = self._collage_children_in_flight_here(collage_filename)
        except Exception as e:
            logger.warning(f"Collage {collage_filename}: crop failed and this node's "
                           f"children of it could not be counted ({e}); keeping the "
                           f"shared claim")
            return
        if videos_created or carried:
            logger.warning(
                f"Collage {collage_filename}: crop failed while this node carries "
                f"{max(videos_created, len(carried))} child video(s) of it; keeping "
                f"the shared claim so no other node crops and poses them again. This "
                f"node retries the collage; if it cannot, a person decides.")
            return
        try:
            coordinator.release_collage_claim(collage_filename, self.hostname)
        except Exception as e:
            logger.warning(f"Collage {collage_filename}: crop failed and the shared "
                           f"claim could not be released ({type(e).__name__}: {e}); "
                           f"other nodes can take it over once it goes stale")

    # =========================================================================
    # DLC INFERENCE
    # =========================================================================

    def _not_held_for_pose(self, path) -> Optional[str]:
        """None when ``path`` is a copy this node may pose -- in its own DLC
        queue, or in its own claim folder -- else the reason it may not
        (words for a person). See _process_single_dlc for why."""
        def _same_dir(a, b) -> bool:
            try:
                return (os.path.normcase(os.path.abspath(str(a)))
                        == os.path.normcase(os.path.abspath(str(b))))
            except (TypeError, ValueError):
                return False
        try:
            parent = Path(path).parent
        except TypeError:
            return f"not posed: no usable path ({path!r})"
        if Paths.DLC_QUEUE and _same_dir(parent, Paths.DLC_QUEUE):
            return None
        if single_claim.claim_holder(path) == self.hostname:
            return None
        if single_claim.in_front_door(path):
            return (f"not posed in place: the copy found is unclaimed in the shared "
                    f"singles folder ({path}); left for the intake to claim it")
        holder = single_claim.claim_holder(path)
        if holder:
            return (f"not posed: the copy found ({path}) is claimed by {holder}, "
                    f"not this node")
        return (f"not posed: the copy found ({path}) is outside this node's DLC "
                f"queue and its own claim folder")

    def _queue_copy_elsewhere(self, video_id: str, mark_reason: str = None):
        """None when this node may work its DLC-queue copy of ``video_id``;
        otherwise why not (words for a person; the shared-folder case starts
        with single_claim.SHARED_REASON so the singles intake re-drives it).

        The rule is "a node either holds the claim or holds no copy it
        works": a DLC-queue copy is worked when this node holds the video's
        claim (``.inflight/<this host>/``), when a re-pose was requested
        (``mark_reason``; the request is its claim), or when the video is in
        no shared place at all (a video this node cut and could not publish,
        or one a person dropped straight into the queue). It is NOT worked
        when the video is also
          * at the top of the shared singles folder (given back, for any node),
          * in another node's claim folder (that node is posing it), or
          * in the posed folder (already handed on for the processing server)
            -- the video AND a pose of it. A bare video there is a hand-off
            that stopped half way (the video is copied first): the pose is
            still only in this node's queue and the server never takes in a
            video without one, so the node must finish the hand-off, not
            park the row.
        WHY: a node that gave a claim back but kept its queue copy (the
        give-back could not confirm the shared copy; a failed pose or
        hand-off) would pose that copy again -- at its next start, or when
        a hand retry queued it -- while another node posed the shared one.

        Never raises: a share that cannot be read counts as "not there", so
        a node cut off from the share keeps working its own queue as before.

        Returns ``(reason, path of the copy found)`` -- the path is what
        _drop_superseded_queue_copy compares the local copy against -- or None.
        """
        from mousereach.watcher import repose
        if (mark_reason or '').startswith(repose.REASON_PREFIX):
            return None
        try:
            mine = single_claim.claimed_path(video_id, self.hostname)
            if mine is not None and mine.is_file():
                return None
        except OSError:
            pass
        try:
            door = single_claim.front_door()
            shared = door / f"{video_id}.mp4" if door else None
            if shared is not None and shared.is_file():
                return (f"{single_claim.SHARED_REASON}: this node holds no claim on its "
                        f"DLC-queue copy, and the video is back in the shared singles "
                        f"folder ({shared}); not posed from the queue copy", shared)
        except OSError:
            pass
        try:
            holder = single_claim.inflight_ids().get(video_id)
        except Exception:
            holder = None
        if holder and holder != self.hostname:
            try:
                theirs = single_claim.claimed_path(video_id, holder)
            except Exception:
                theirs = None
            return (f"not posed: {holder} holds it for pose (it is in "
                    f"{single_claim.INFLIGHT_DIR}/{holder}), and this node holds no "
                    f"claim on its DLC-queue copy", theirs)
        try:
            staging = getattr(self, 'staging_dir', None) or Paths.DLC_STAGING
            posed = Path(staging) / f"{video_id}.mp4" if staging else None
            if (posed is not None and posed.is_file()
                    and glob_in_folder(staging, f"{video_id}DLC*.h5")):
                return (f"not posed: it is already in the posed folder ({posed}) for "
                        f"the processing server, and this node holds no claim on its "
                        f"DLC-queue copy", posed)
        except OSError:
            pass
        return None

    def _drop_superseded_queue_copy(self, video_id: str, local: Path,
                                    mark_reason: str = None) -> Optional[str]:
        """When this node's DLC-queue copy of ``video_id`` is not worked because
        the video is elsewhere (_queue_copy_elsewhere), delete the queue copy
        once that other copy is confirmed the same size
        (_remove_local_queue_copy). Returns the reason it is not worked, or
        None when it may be worked.

        WHY delete: a queue copy whose video is confirmed elsewhere is a
        machine leftover -- the copy that counts is the shared, claimed or
        posed one -- and a leftover is not kept or set aside once a current
        copy is confirmed. Kept, it only waited for a person to delete it by
        hand and could be posed again later. A copy whose twin could NOT be
        confirmed the same size is left where it is (logged), because it may
        then be the only good copy."""
        found = self._queue_copy_elsewhere(video_id, mark_reason)
        if not found:
            return None
        reason, other = found
        if other is not None:
            self._remove_local_queue_copy(video_id, Path(local), Path(other))
            if not Path(local).exists():
                logger.info(f"{video_id}: deleted its DLC_Queue copy {local}; the "
                            f"current copy is {other}")
        return reason

    def _process_single_dlc(self, work: dict):
        """Run DLC inference on a single video.

        Returns True when a pose was produced, False when nothing was run
        (refused, no file here, node not configured) so the main loop sleeps
        instead of re-picking the row at full speed. A failed run raises.
        """
        from mousereach.dlc.core import run_dlc_batch, resolve_dlc_shuffle
        from mousereach.watcher import repose

        video_id = work['id']
        video_data = work['data']

        # Last line of defence against posing finished or held work: rows can
        # reach 'dlc_queued' without passing the crop or adopt checks (queued
        # before those checks existed, or found in DLC_Queue at startup).
        #
        # A RE-POSE REQUEST is the exception for exactly the states the re-pose
        # consumer re-drives (repose.REDRIVE_STATES: an archived video, or one
        # in deep review whose fix needs a new pose) -- posing an already
        # finished video again is what the request asks for. A triage hold
        # stays refused, as the consumer refuses it.
        verdict = self._already_done_or_held(video_id)
        if verdict:
            state, why = verdict
            requested = (video_data.get('mark_reason') or '').startswith(repose.REASON_PREFIX)
            if requested and state in repose.REDRIVE_STATES:
                logger.info(f"{video_id}: {why}, but a re-pose was requested; posing it")
            else:
                self.db.force_state(video_id, state,
                                    reason=f"{why}; not posed again")
                self.db.log_step(video_id, 'dlc', 'skipped', message=why)
                local = (Path(Paths.DLC_QUEUE) / f"{video_id}.mp4") if Paths.DLC_QUEUE else None
                if local is not None and local.is_file():
                    # Not deleted automatically: the finished or held copy lives
                    # elsewhere, but a hold is judged from a queue folder (or its
                    # .incoming twin) holding at least one bundle file
                    # (locate._holds_a_bundle) -- not from a check that the
                    # bundle holds this same video, complete. An empty folder is
                    # residue, not a hold, and never gets this far. A crop is
                    # deleted only on a verified copy elsewhere, so it is kept
                    # and named, for a person to delete to free the space.
                    logger.warning(f"{video_id}: {why}; not posing it. Its copy "
                                   f"{local} is not needed for that and is NOT "
                                   f"removed automatically; delete it by hand to "
                                   f"free the space.")
                else:
                    logger.info(f"{video_id}: {why}; not posing it")
                return False

        # Same pathless-row hazard as _stage_to_nas, and the same reason for
        # search_archive=False: DLC writes its .h5 beside its input, so resolving
        # to the archived copy would drop new pose files into the archive.
        # search_staging=False for the same reason one folder over: a video in
        # Processing/Posed is the processing server's intake, and posing it
        # there would write a pose into the shared hand-off folder.
        current_path = locate_video_file(
            video_id, raw=video_data.get('current_path'),
            extra_dirs=[Paths.DLC_QUEUE], search_archive=False,
            search_staging=False)

        if current_path is None:
            self.db.mark_unresolvable(
                video_id,
                "queued for DLC but no video file for it on this node "
                "(recorded path: %r)" % (video_data.get('current_path'),))
            self._release_claim_given_up(video_id, "no local copy left to pose")
            return False

        # Pose only a file this node holds: its own DLC queue, or its own
        # claim folder (<Single_Animal>/.inflight/<this host>/). WHY: the
        # search above also looks at the top of the shared singles folder, and
        # DLC writes its pose beside its input -- so a 'dlc_queued' row with no
        # queue copy (cross-node recovery, a hand retry) was posed IN PLACE in
        # the shared folder, unclaimed, where another node could take and pose
        # the same video. A copy found anywhere else is not posed here.
        refusal = self._not_held_for_pose(current_path)
        if refusal:
            if single_claim.in_front_door(current_path):
                # Back to the shared folder's intake, which claims it properly
                # (claim, copy into this node's queue) -- REDRIVE_REASONS.
                self.db.mark_unresolvable(
                    video_id, f"{single_claim.SHARED_REASON}: {refusal}")
            else:
                self.db.mark_unresolvable(video_id, refusal)
            logger.warning(f"{video_id}: {refusal}")
            return False

        # A copy in this node's own DLC queue is posed only while this node
        # holds the video (_queue_copy_elsewhere says why).
        if (Paths.DLC_QUEUE and current_path.parent is not None
                and os.path.normcase(os.path.abspath(str(current_path.parent)))
                == os.path.normcase(os.path.abspath(str(Paths.DLC_QUEUE)))):
            elsewhere = self._drop_superseded_queue_copy(
                video_id, current_path, video_data.get('mark_reason'))
            if elsewhere:
                self.db.mark_unresolvable(video_id, elsewhere)
                self.db.log_step(video_id, 'dlc', 'skipped', message=elsewhere)
                logger.warning(f"{video_id}: {elsewhere}")
                return False

        logger.info(f"Running DLC on {video_id}")

        # Resolve the model up front. An unresolvable shuffle is a problem with
        # this NODE's configuration, not with this video, so it must not consume
        # the video's retry budget -- leave it queued, exactly as an unset
        # dlc_config_path does below.
        try:
            shuffle, _ = resolve_dlc_shuffle()
        except ValueError as e:
            logger.error(
                f"{e}\n"
                f"{video_id} stays in dlc_queued -- no video is marked failed for "
                f"a node configuration problem. DLC is stopped on this node until "
                f"this is fixed."
            )
            return False

        if not self.config.dlc_config_path:
            logger.warning(
                f"DLC config not configured - {video_id} stays in dlc_queued. "
                "Run 'mousereach-setup' to set DLC model path."
            )
            return False

        dlc_config = Path(self.config.dlc_config_path)
        if not dlc_config.exists():
            if dlc_config.is_dir():
                dlc_config = dlc_config / "config.yaml"
            if not dlc_config.exists():
                logger.error(f"DLC config not found: {self.config.dlc_config_path}")
                return False

        if not current_path.exists():
            logger.error(f"Video file not found: {current_path}")
            self.db.mark_failed(video_id, f"Video file not found: {current_path}")
            return False

        self.db.update_state(video_id, 'dlc_running')
        self.db.log_step(video_id, 'dlc', 'started', message=f"GPU {self.config.dlc_gpu_device}")
        # Tell the shared record this node is working on it, so a restart's
        # cross-node recovery does not "advance" the row back to an older
        # 'archived' verdict from before a re-pose.
        self._sync_to_connectome(video_id, 'dlc_running',
                                 source_path=str(current_path))

        start_time = time.time()

        # Two ways to run the pose. With no recording programs configured,
        # exactly as before: in this process. With programs configured, in a
        # child process this node can stop part-way (dlc/core/interruptible.py),
        # asking the recording guard every few seconds. WHY not always the
        # child: in-process is the long-proven path, and a node that never
        # records has nothing to stop for.
        pause_names = getattr(self.config, 'pause_while_running', None) or []

        try:
            # DLC outputs to same directory as input (DLC_Queue)
            dlc_output_dir = current_path.parent
            dlc_output_dir.mkdir(parents=True, exist_ok=True)

            if pause_names:
                from mousereach.dlc.core.interruptible import run_dlc_single_interruptible
                result = run_dlc_single_interruptible(
                    video_path=current_path,
                    config_path=dlc_config,
                    output_dir=dlc_output_dir,
                    gpu=self.config.dlc_gpu_device,
                    shuffle=shuffle,
                    should_abort=self._recording_abort_reason,
                )
                if result and result.get('status') == 'aborted':
                    raise _PoseAborted(result.get('abort_reason') or 'stopped part-way')
                results = [result] if result else []
            else:
                results = run_dlc_batch(
                    video_paths=[current_path],
                    config_path=dlc_config,
                    output_dir=dlc_output_dir,
                    gpu=self.config.dlc_gpu_device,
                    save_as_csv=True,
                    shuffle=shuffle
                )

            duration = time.time() - start_time

            if results and results[0].get('status') == 'success':
                from mousereach.watcher import repose
                declared = repose.declared_scorer()
                chosen_h5 = select_pose_file(
                    dlc_output_dir.glob(f"{video_id}DLC*.h5"),
                    expected_scorer=declared or None)
                dlc_output = str(chosen_h5) if chosen_h5 else None
                # A video re-posed on REQUEST must come back from the declared
                # model; a node whose DLC project produces another scorer
                # would stage a pose nobody adopts, and be asked again a day
                # later, forever. Say so once instead.
                if ((video_data.get('mark_reason') or '').startswith(repose.REASON_PREFIX)
                        and declared and chosen_h5 is not None
                        and repose.scorer_of(chosen_h5) != declared):
                    raise RuntimeError(
                        f"this node's DLC model produced {repose.scorer_of(chosen_h5)} "
                        f"but the declared model is {declared}; check dlc_config_path "
                        f"/ dlc_shuffle on this node")

                self.db.update_state(
                    video_id, 'dlc_complete',
                    dlc_output_path=dlc_output,
                    current_path=str(current_path)
                )
                self.db.log_step(
                    video_id, 'dlc', 'completed',
                    message=f"GPU {self.config.dlc_gpu_device}",
                    duration=duration
                )
                logger.info(f"DLC completed for {video_id} ({duration:.1f}s)")
                self._note_pose_result(True)
                self._sync_to_connectome(video_id, 'dlc_complete',
                                         dlc_completed_at=datetime.now().isoformat())
            else:
                error_msg = results[0].get('error', 'Unknown DLC error') if results else 'No results'
                raise RuntimeError(f"DLC failed: {error_msg}")

        except _PoseAborted as stopped:
            # Caught BEFORE the generic handler: stopping for a recording is
            # not a failure of this video and must not spend its retries.
            return self._requeue_aborted_pose(video_id, current_path, str(stopped),
                                              time.time() - start_time)

        except Exception as e:
            duration = time.time() - start_time
            self.db.mark_failed(video_id, str(e))
            self.db.log_step(video_id, 'dlc', 'failed', message=str(e), duration=duration)
            # A failed pose gives a claimed single back to the folder at once,
            # and counts towards the brake on taking new singles. The GPU role
            # never retries a 'failed' row by itself, so holding the claim
            # would keep the video from every healthy node.
            self._release_claim_given_up(video_id, f"pose failed here ({e})")
            self._note_pose_result(False)
            # If a re-pose was requested over shared storage, leave the
            # requester a note there: its own row just says "waiting".
            try:
                from mousereach.watcher import repose
                repose.note_failure(video_id, self.hostname, str(e))
            except Exception as err:
                logger.warning('%s: could not leave the re-pose requester a failure note: %s', video_id, err)
                pass
            raise
        return True

    def _requeue_aborted_pose(self, video_id: str, current_path: Path,
                              reason: str, duration: float) -> bool:
        """Put a pose that was stopped for a recording back in the queue.

        The row goes back to 'dlc_queued' with its file where it was, the
        audit trail says 'aborted' and why, and the shared record is told it is
        queued again. NOT marked failed and error_count NOT touched: the video
        did nothing wrong, and a busy recording week would otherwise use up its
        retries and park it as failed. The partial pose files were already
        removed by the interruptible runner.

        Always returns False (no pose was produced), so the main loop sleeps
        instead of re-picking the row at once -- and on its next pass finds the
        watcher paused.
        """
        from mousereach.watcher.db import VIDEO_TRANSITIONS
        why = f"pose stopped part-way ({reason}); back in the DLC queue, not a failure"
        try:
            row = self.db.get_video(video_id) or {}
            if 'dlc_queued' in VIDEO_TRANSITIONS.get(row.get('state'), []):
                self.db.update_state(video_id, 'dlc_queued', current_path=str(current_path))
            else:
                self.db.force_state(video_id, 'dlc_queued', reason=why,
                                    current_path=str(current_path))
            self.db.log_step(video_id, 'dlc', 'aborted', message=reason, duration=duration)
        except Exception as e:
            # Left in 'dlc_running', which the next watcher start reclaims to
            # 'dlc_queued' (_ORPHANED_VIDEO_STATES) -- still never 'failed'.
            logger.error(f"{video_id}: pose was stopped ({reason}) but the row could "
                         f"not be put back in the queue ({type(e).__name__}: {e}); "
                         f"restarting the watcher returns it to the queue")
            return False
        self._sync_to_connectome(video_id, 'dlc_queued', source_path=str(current_path))
        logger.info(f"{video_id}: pose stopped after {duration:.0f} s because {reason}; "
                    f"partial output removed, back in the DLC queue (not counted as "
                    f"a failure)")
        return False

    # =========================================================================
    # LOCAL PIPELINE (also_process mode)
    # =========================================================================

    def _run_local_pipeline(self, work: dict):
        """Run seg/reach/outcomes locally after DLC, then archive directly.

        When also_process=True, GPU nodes run the full pipeline locally instead
        of staging to NAS for the processing server. Reuses the same pipeline
        functions as ProcessingOrchestrator._run_pipeline().

        Returns False when nothing was run (no pose or video here, a file could
        not be staged locally, segmentation could not start), True once the
        pipeline ran -- whether the video then went to review or to 'processed'.
        """
        from mousereach.segmentation.core.batch import process_single as seg_single
        from mousereach.reach.core.batch import process_single as reach_single
        from mousereach.outcomes.core.batch import process_single as outcome_single
        from mousereach.assignment.run import assign_reaches_for_video
        from mousereach.pipeline.manifest import create_processing_manifest
        from mousereach.pipeline.triage import triage_video
        from mousereach.watcher.review_gate import (run_gate, route_deep_review,
                                                    DECISION_CLEAN, AlreadyInQueueError)

        video_id = work['id']
        video_data = work['data']
        # Running again: work, not a wait. True when a route refused after the
        # analysis left this video's stage outputs to reuse (_note_route_refused).
        reuse_after_refusal = self._forget_route_refusal(video_id)

        # dlc_output_path has bitten this pipeline twice, in opposite directions:
        # Path(None) raised and failed nearly every video on a GPU node, and the
        # `or ''` fix for it made Path('') -> Path('.'), which exists, so the
        # missing-pose guard would stop firing and videos would be routed to human
        # review with "[Errno 13] Permission denied: '.'". locate_pose_file
        # (through resolve_pose_input) returns a real file or None and never a
        # placeholder path.
        #
        # search_staging=False: a recorded pose path inside Processing/Posed is
        # ignored. That folder is the processing server's intake; running this
        # node's pipeline on a pose found there would process a hand-off the
        # server is taking in at the same time. search_archive=False keeps the
        # old scope (the archive was never searched here).
        dlc_path = locate_pose_file(
            video_id, raw=video_data.get('dlc_output_path'),
            extra_dirs=[Paths.DLC_QUEUE], search_archive=False,
            search_staging=False)
        if dlc_path is None:
            self.db.mark_failed(video_id, f"DLC h5 not found for {video_id}")
            return False

        # Stage outputs land BESIDE the pose file, and this function must not
        # make the pose's own folder the working directory -- or any video
        # whose pose resolves into the archive's model tree would scatter its
        # results there while the review bundle is assembled from stale
        # copies in Processing (a corrected video's
        # PERFECT re-detection sat in the pose tree while the queue showed old
        # data with reaches outside their segments). Same
        # defect as _run_pipeline's, same cure: stage the pose locally,
        # always, and work in the local processing dir.
        processing_dir = Path(Paths.PROCESSING)
        processing_dir.mkdir(parents=True, exist_ok=True)
        if Path(dlc_path).parent != processing_dir:
            local = processing_dir / Path(dlc_path).name
            if not local.exists():
                from mousereach.watcher.transfer import safe_copy
                if not safe_copy(Path(dlc_path), local, verify=True):
                    self.db.mark_failed(
                        video_id, f"could not stage pose locally from {dlc_path}")
                    return False
            dlc_path = local
        # The video must sit beside the pose too: the review gate opens it
        # from here, a deep-review bundle is built from here, and the archive
        # step files from here. Without this copy the gate saw no video and
        # the archive filed a bundle with no results.
        # search_staging=False, as for the pose above: never Processing/Posed.
        local_mp4 = processing_dir / f"{video_id}.mp4"
        if not local_mp4.exists():
            src_mp4 = locate_video_file(
                video_id, raw=video_data.get('current_path'),
                extra_dirs=[Paths.DLC_QUEUE, Path(dlc_path).parent],
                search_archive=False, search_staging=False)
            if src_mp4 is None:
                self.db.mark_failed(
                    video_id, "video file not found on this node for the local "
                              "pipeline (recorded path: %r)" % (video_data.get('current_path'),))
                return False
            if Path(src_mp4) != local_mp4:
                from mousereach.watcher.transfer import safe_copy
                if not safe_copy(Path(src_mp4), local_mp4, verify=True):
                    self.db.mark_failed(
                        video_id, f"could not stage video locally from {src_mp4}")
                    return False
        logger.info(f"Running local pipeline on {video_id} (also_process mode)")
        if not self._pose_check_before_segmentation(video_id, dlc_path, video_data):
            return True             # sent for a new pose (_pose_is_unusable)

        # A video held for its hand scores (_hand_score_precheck) is analysed
        # already; when the scores file changes it is picked again only to be
        # checked again, so the stage outputs it has are reused, not redone.
        # After a watcher restart the list of held videos is empty and the
        # video simply runs in full once.
        resume = ((self._held_for_hand_scores(video_id) or reuse_after_refusal)
                  and all((processing_dir / f"{video_id}{sfx}").exists()
                          for sfx in ("_segments.json", "_reaches.json")))
        # Already 'processing' (a held video picked again): leave the row as
        # it is -- update_state would re-stamp processing_started_at, which is
        # the time the hand-score wait is measured from.
        if (video_data.get('state') or '') != 'processing':
            self.db.update_state(video_id, 'processing')
        self.db.log_step(video_id, 'local_pipeline', 'started')
        pipeline_start = time.time()

        try:
            # Step 1: Segmentation
            self.db.log_step(video_id, 'segmentation', 'started')
            step_start = time.time()
            if resume:
                logger.info(f"Reusing analysis outputs for {video_id} (held for hand "
                            f"scores, or its route was refused after the analysis)")
                seg_result = {'success': True, 'status': 'reused', 'n_boundaries': 0}
            else:
                seg_result = seg_single(dlc_path)
            seg_duration = time.time() - step_start

            if seg_result.get('success', False):
                self.db.log_step(video_id, 'segmentation', 'completed',
                                message=f"boundaries={seg_result.get('n_boundaries', 0)}",
                                duration=seg_duration)
                logger.info(f"Segmentation complete: {video_id} ({seg_duration:.1f}s)")
            else:
                error = seg_result.get('error', 'segmentation failed')
                self.db.log_step(video_id, 'segmentation', 'failed', message=error, duration=seg_duration)
                # Segmentation that COULD NOT RUN is an infrastructure failure, not
                # something to put in front of a reviewer -- see
                # segmentation_could_not_run().
                if segmentation_could_not_run(error, dlc_path, seg_result):
                    logger.error(
                        f"Segmentation could not run for {video_id} ({error}). "
                        f"Marking failed -- not routing to human review."
                    )
                    self.db.mark_failed(video_id, f"Segmentation could not run: {error}")
                    return False
                # A real seg failure -> DEEP review, not a dead 'failed'. Move the
                # whole bundle out of Processing so a human re-segments it.
                try:
                    route_deep_review(
                        video_id, processing_dir,
                        f"segmentation_failed: {error}", db=self.db,
                        extra_sources=[processing_dir / f"{video_id}.mp4"],
                    )
                except AlreadyInQueueError as refused:
                    self._note_route_refused(video_id, refused)
                    return True
                except Exception as route_err:
                    logger.warning(f"Deep-review routing failed for {video_id}: {route_err}")
                    self.db.mark_failed(video_id, f"Segmentation failed: {error}")
                    return False
                # The bundle carries the video now; a shared copy this node
                # claimed for it is a duplicate (kept if that is unconfirmed).
                self._retire_claim_after_hold(video_id)
                return True

            # Step 2: Reach Detection
            seg_path = processing_dir / f"{video_id}_segments.json"
            if not seg_path.exists():
                self.db.mark_failed(video_id, "Segments file not created")
                return False

            self.db.log_step(video_id, 'reach_detection', 'started')
            step_start = time.time()
            reach_result = ({'total_reaches': 0} if resume
                            else reach_single(dlc_path, seg_path))
            reach_duration = time.time() - step_start
            self.db.log_step(video_id, 'reach_detection', 'completed',
                            message=f"reaches={reach_result.get('total_reaches', 0)}",
                            duration=reach_duration)
            logger.info(f"Reach detection complete: {video_id} ({reach_duration:.1f}s)")

            # Step 3: Outcome Detection (skip for E/F trays)
            tray_info = parse_tray_type(f"{video_id}.mp4")
            tray_type = tray_info.get('tray_type', 'P')
            skip_outcomes = tray_type in ('E', 'F')

            resume_outcomes = resume and (
                processing_dir / f"{video_id}_pellet_outcomes.json").exists()
            if not skip_outcomes:
                reach_path = processing_dir / f"{video_id}_reaches.json"
                self.db.log_step(video_id, 'outcome_detection', 'started')
                step_start = time.time()
                outcome_result = ({'n_segments': 0} if resume_outcomes
                                  else outcome_single(dlc_path, seg_path, reach_path))
                outcome_duration = time.time() - step_start
                self.db.log_step(video_id, 'outcome_detection', 'completed',
                                message=f"segments={outcome_result.get('n_segments', 0)}",
                                duration=outcome_duration)
                logger.info(f"Outcome detection complete: {video_id} ({outcome_duration:.1f}s)")

            # Step 3.5: Reach Assignment (algo-4) -- causal-reach attribution.
            # Runs before the gate (a touched segment with no committed causal
            # reach counts as triaged).
            if not skip_outcomes and not (
                    resume_outcomes
                    and (processing_dir / f"{video_id}_reach_assignments.json").exists()):
                try:
                    if assign_reaches_for_video(processing_dir, video_id, dlc_path) is None:
                        self._hold_for_failed_assignment(
                            video_id, processing_dir, "its inputs could not be read")
                except Exception as e:
                    # A failure holds the video for a person at this step
                    # (_hold_for_failed_assignment says how).
                    self._hold_for_failed_assignment(video_id, processing_dir, str(e))

            # Generate provenance manifest (travels with the bundle if held)
            pipeline_duration = time.time() - pipeline_start
            try:
                step_timestamps = {
                    'pipeline_started_at': datetime.fromtimestamp(pipeline_start).isoformat(),
                    'pipeline_completed_at': datetime.now().isoformat(),
                }
                create_processing_manifest(
                    video_id=video_id,
                    processing_dir=processing_dir,
                    dlc_path=dlc_path,
                    step_timestamps=step_timestamps,
                )
            except Exception as e:
                self._set_aside_stale_manifest(processing_dir, video_id, e)

            # Unified QC triage -- fails closed (_run_quality_triage)
            qc_verdict = self._run_quality_triage(video_id, processing_dir,
                                                  dlc_path, triage_video)
            from mousereach.watcher.review_gate import QC_POSE_UNUSABLE
            if qc_verdict == QC_POSE_UNUSABLE:
                self._pose_is_unusable(
                    video_id, getattr(self, "_pose_unusable_reason", {}).pop(
                        video_id, "the quality check could not use the pose"),
                    dlc_path)
                return True     # sent for a new pose, not to a queue

            # Hand scores, before the gate (_hand_score_precheck): a
            # disagreeing pellet is flagged so the gate sends it to triage
            # with every other open question; a session whose scores have not
            # come is held here, in Processing, until they do.
            if not self._hand_score_precheck(video_id, processing_dir):
                if self._held_for_refused_route(video_id):
                    return True         # route refused, logged (_note_route_refused)
                if video_id in getattr(self, "_routed_at_precheck", ()):
                    # Sent to manual segmentation: the bundle took the mp4.
                    self._retire_claim_after_hold(video_id)
                    return True
                logger.info(f"Local pipeline held for hand scores: {video_id}")
                return True

            # GATE: nothing reaches kinematics / the central database until it is CLEAN.
            # seg soft-fail / QC-critical -> DEEP_REVIEW; unresolved triage ->
            # TRIAGE. A held video's whole bundle is MOVED out of Processing; STOP.
            try:
                decision = run_gate(
                    video_id, processing_dir, self.db,
                    qc_verdict=qc_verdict,
                    mp4_path=processing_dir / f"{video_id}.mp4",
                )
            except AlreadyInQueueError as refused:
                # Held, not failed: nothing moved (_note_route_refused).
                self._note_route_refused(video_id, refused, analysed=True)
                return True
            if decision != DECISION_CLEAN:
                logger.info(f"Local pipeline held: {video_id} -> {decision} "
                            f"(no kinematics until cleared)")
                self._retire_claim_after_hold(video_id)
                return True

            # Step 4: Feature Extraction (CLEAN videos ONLY); Easy and Flat get
            # the session file. No features file -> held as failed, not filed
            # (_make_features; the same step the processing server runs).
            why = self._make_features(video_id, processing_dir, dlc_path, skip_outcomes)
            if isinstance(why, RoutedToReview):
                self._retire_claim_after_hold(video_id)
                return True
            if why:
                self._hold_without_kinematics(video_id, why)
                return True

            self.db.update_state(video_id, 'processed')
            self.db.log_step(video_id, 'local_pipeline', 'completed',
                            message=f"All steps complete ({pipeline_duration:.1f}s total)",
                            duration=pipeline_duration)
            logger.info(f"Local pipeline complete: {video_id} ({pipeline_duration:.1f}s)")
            self._sync_to_connectome(video_id, 'processed',
                                     processed_at=datetime.now().isoformat())

        except Exception as e:
            pipeline_duration = time.time() - pipeline_start
            self.db.log_step(video_id, 'local_pipeline', 'failed', message=str(e), duration=pipeline_duration)
            self.db.mark_failed(video_id, f"Local pipeline error: {e}")
            raise
        return True

    def _archive_locally_processed(self, work: dict):
        """Archive a locally processed video directly to NAS.

        In also_process mode, results go straight to Analyzed/{project}/{cohort}/ on NAS,
        skipping the Processing/Posed staging step entirely.
        """
        from mousereach.archive.core import archive_video

        video_id = work['id']
        # No hand-score check here: it runs before the gate
        # (_hand_score_precheck), so a 'processed' video has passed it.
        local_results = Path(Paths.PROCESSING) if Paths.PROCESSING else Paths.DLC_QUEUE
        if refuse_filing_without_features(self.db, video_id, local_results):
            self._clear_archive_backoff(video_id)
            return False
        if not self._apply_answers_before_filing(video_id, local_results):
            self._clear_archive_backoff(video_id)
            return False
        logger.info(f"Archiving locally processed {video_id} to NAS")
        self.db.update_state(video_id, 'archiving')
        self.db.log_step(video_id, 'archive', 'started')
        start_time = time.time()

        try:
            dlc_queue = Paths.DLC_QUEUE
            # The local pipeline works in the local Processing folder (it
            # stages the pose and the video there, see _run_local_pipeline),
            # so that is where the results are. Archiving from DLC_Queue --
            # which holds only the mp4 and the raw pose -- filed a video
            # with no manifest, segments, reaches or outcomes.
            source_dir = Path(Paths.PROCESSING) if Paths.PROCESSING else dlc_queue
            result = archive_video(
                video_id,
                dry_run=False,
                verbose=False,
                skip_ready_check=True,
                source_dir=source_dir,
            )
            duration = time.time() - start_time

            if (not result.get('success')
                    and result.get('error') == "No files found in Processing/"):
                # Nothing left here: if this run's results are in the filed
                # folder, an earlier attempt filed them without recording it
                # (filed_this_run). Recorded as filed, not failed.
                filed = _filed_by_this_run(self.db, video_id)
                if filed is not None:
                    logger.warning(
                        f"{video_id}: nothing left in Processing, and this run's "
                        f"results are already filed in {filed}; recorded as "
                        f"archived now")
                    result = {'success': True, 'files_moved': [],
                              'destination': str(filed)}

            if result.get('success'):
                self._clear_archive_backoff(video_id)
                # The row has said 'archiving' since before the move (written
                # above), so this is the one write that completes it.
                # Filed: a re-run scope it carried is spent (kept_rerun_start_stage).
                self.db.update_state(video_id, 'archived', reprocess_scope=None,
                                     resume_stage=None, held_at_step=None)
                self.db.log_step(video_id, 'archive', 'completed',
                                message=f"Archived {len(result.get('files_moved', []))} files",
                                duration=duration)
                logger.info(f"Archived {video_id} to NAS ({duration:.1f}s)")
                self._sync_to_connectome(video_id, 'archived',
                                         staged_at=datetime.now().isoformat())

                # Export to central DB on NAS for cross-node provenance
                self.db.export_to_central_db(video_id)

                # If this was a re-pose request, the round trip closed here:
                # the new pose and results went straight to the archive, so
                # the request must not stay outstanding (watcher/repose.py).
                try:
                    from mousereach.watcher import repose
                    if repose.close_request(video_id, consumed_by=self.hostname):
                        logger.info(f"{video_id}: re-pose request closed (archived here)")
                except Exception as e:
                    logger.debug(f"{video_id}: could not close re-pose request ({e})")

                # Clean up the local working copies: the results in Processing
                # and the raw inputs in DLC_Queue.
                for d in (source_dir, dlc_queue):
                    if not d or not Path(d).exists():
                        continue
                    for f in self._get_associated_files(Path(d), video_id):
                        try:
                            f.unlink()
                        except Exception as err:
                            logger.warning('Could not remove %s after archiving: %s', f, err)
                            pass
                # The archive holds the video now. A shared copy this node
                # claimed for it is removed only against the archived mp4 (the
                # move is not size-checked, so no 'verified' shortcut here).
                archived_in = result.get('destination')
                self._retire_claimed_single(
                    video_id,
                    Path(archived_in) / f"{video_id}.mp4" if archived_in else None)
                return True
            else:
                error = result.get('error', 'archive failed')
                if error == "No files found in Processing/":
                    # Terminal, not retriable, and nothing of this run filed
                    # -- see _archive_to_nas for why.
                    self.db.mark_failed(video_id, error)
                    self.db.log_step(video_id, 'archive', 'failed',
                                     message=error, duration=duration)
                    logger.error(
                        f"Archive impossible for {video_id}: {error} -- marked "
                        f"failed (nothing on disk to archive)")
                    return False
                delay = self._note_archive_failure(video_id)
                self._archiving_failed_keep_files(video_id)
                self.db.log_step(video_id, 'archive', 'failed', message=error, duration=duration)
                logger.warning(f"Archive failed for {video_id}: {error} "
                               f"(retrying in {delay // 60}m)")
                return False

        except Exception as e:
            duration = time.time() - start_time
            # Back off (see _archive_to_nas): a cheap repeating exception must
            # not re-select every cycle with no delay.
            self._note_archive_failure(video_id)
            self._archiving_failed_keep_files(video_id)
            self.db.log_step(video_id, 'archive', 'failed', message=str(e), duration=duration)
            logger.error(f"Archive error for {video_id}: {e}")
            return False

    def _archiving_failed_keep_files(self, video_id: str) -> None:
        """Put the row back to 'processed' after a failed archive attempt that
        left the files here. WHY: 'archiving' is written before the move, and
        only 'processed' rows are picked for filing -- a row left 'archiving'
        would wait for the next watcher restart instead of its backoff."""
        try:
            self.db.update_state(video_id, 'processed')
        except Exception as err:
            logger.error(f"{video_id}: could not put the row back to 'processed' "
                         f"after a failed archive ({err}); restarting the "
                         f"watcher does it")

    def _stage_files(self, video_id: str, files: list) -> list:
        """Move this video's files into NAS staging so the other side can
        never take in a half-staged set. Three rules:

          * COPY everything first, each under a temporary name (<name>.part);
            a copy straight to the final name was visible, and could be
            claimed, from its first byte;
          * only when every copy verified, RENAME them into place, the pose
            (.h5) strictly last -- a staged .h5 is what the processing node's
            discovery keys on, so when it appears everything else is there;
          * only then DELETE the local originals.

        Any failure before the deletes leaves the originals intact and no
        final-named file behind: the temporaries are removed and IOError is
        raised, so the row is marked failed rather than 'archived' with a
        pose path that points at nothing. Returns the staged names.
        """
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(files, key=lambda f: (f.suffix.lower() == '.h5', f.name))
        parts = []
        try:
            for file_path in ordered:
                dest = self.staging_dir / file_path.name
                part = dest.with_name(dest.name + '.part')
                if not safe_copy(file_path, part, verify=True):
                    raise IOError(f"could not copy {file_path.name} to staging")
                parts.append((file_path, part, dest))
            for file_path, part, dest in parts:
                try:
                    part.replace(dest)
                except OSError as e:
                    raise IOError(f"could not finalise {dest.name} in staging: {e}")
        except Exception:
            for _, part, _ in parts:
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        staged = []
        for file_path, _, dest in parts:
            try:
                file_path.unlink()
            except OSError as e:
                logger.warning(f"{video_id}: staged {dest.name} but could not remove the "
                               f"local copy ({e}); it will be cleaned up later")
            staged.append(dest.name)
            logger.debug(f"Staged: {dest.name}")
        return staged

    # =========================================================================
    # NAS STAGING
    # =========================================================================

    def _stage_to_nas(self, work: dict):
        """
        Move DLC-complete video + h5 from local storage to NAS staging
        (Processing/Posed).

        The processing PC picks these up from the NAS staging folder.
        """
        video_id = work['id']
        video_data = work['data']

        if not self.staging_dir:
            logger.error("DLC_STAGING path not configured (NAS drive not set)")
            self.db.mark_failed(video_id, "DLC_STAGING path not configured")
            return False

        logger.info(f"Staging {video_id} to NAS: {self.staging_dir}")

        # A row can reach here with no path at all. Cross-node recovery adopts
        # another machine's state out of the shared database, which carries no file
        # paths, so this node can be told "20250101_CNT0101_P1 is dlc_complete"
        # about a video it has never held. Path(None) then raises TypeError, the
        # video is marked failed, and the next cycle picks it up again.
        #
        # search_archive is off deliberately: the loop below MOVES what it finds.
        # A hit in the archive is the finished copy of this video, and moving it
        # into the staging folder would empty the archive to feed a queue.
        #
        # search_staging is off too, and that is a decision about what counts
        # as "already staged". This handler WRITES into staging, so a file found
        # there says nothing about THIS node: the same stem can be another
        # node's hand-off, or the processing server's intake mid-copy. A video
        # must not be force-marked 'archived' here on the strength of such a
        # file. Only this node's own copies are found, and staging is looked
        # at in exactly one case: finishing this node's own interrupted stage
        # (_resume_interrupted_stage), where the proof is a pose this node
        # stages itself.
        current_path = locate_video_file(
            video_id, raw=video_data.get('current_path'),
            extra_dirs=[Paths.DLC_QUEUE], search_archive=False,
            search_staging=False)

        if current_path is None:
            staged_mp4 = self.staging_dir / f"{video_id}.mp4"
            try:
                staged_already = staged_mp4.is_file()
            except OSError:
                staged_already = False
            if staged_already:
                return self._resume_interrupted_stage(video_id, staged_mp4)
            self.db.mark_unresolvable(
                video_id,
                "nothing to stage: no video file for it on this node "
                "(recorded path: %r)" % (video_data.get('current_path'),))
            self.db.log_step(video_id, 'stage_to_nas', 'skipped',
                             message="no file on this node")
            self._release_claim_given_up(video_id, "no local copy left to stage")
            return False

        # Hand on only a copy this node holds -- the pose step's rule
        # (_not_held_for_pose): its own DLC queue or its own claim folder.
        # WHY: the search above also looks at the top of the shared singles
        # folder, and the loop below MOVES every file of the video it finds
        # into Posed. A 'dlc_complete' row with no local copy (cross-node
        # recovery, a video another node gave back) must not move that shared,
        # unposed file into Posed and delete it from the singles folder.
        # Nothing is moved and the row says where the copy was.
        refusal = self._not_held_for_pose(current_path)
        if refusal:
            refusal = refusal.replace("not posed", "not staged", 1)
            if single_claim.in_front_door(current_path):
                # Back to the singles intake, which claims it properly.
                self.db.mark_unresolvable(
                    video_id, f"{single_claim.SHARED_REASON}: {refusal}")
            else:
                self.db.mark_unresolvable(video_id, refusal)
            self.db.log_step(video_id, 'stage_to_nas', 'skipped', message=refusal)
            logger.warning(f"{video_id}: {refusal}")
            return False

        self.db.log_step(video_id, 'stage_to_nas', 'started')
        start_time = time.time()

        try:
            # Find all files for this video (mp4, h5, csv)
            source_dir = current_path.parent
            all_files = self._get_associated_files(source_dir, video_id)

            if not all_files:
                # Same reasoning as the intake path: nothing to stage is a fact
                # about this node, not a verdict about the data.
                self.db.mark_unresolvable(
                    video_id,
                    "no files for it in %s when staging looked" % source_dir)
                self.db.log_step(video_id, 'stage_to_nas', 'skipped',
                                 message="files not all present yet")
                self._release_claim_given_up(video_id, "no files left to stage")
                return False

            staged_files = self._stage_files(video_id, all_files)

            duration = time.time() - start_time

            # Mark as archived (done on this machine). Record the STAGED pose
            # path too, or
            # dlc_output_path keeps pointing at the local DLC_Queue file the
            # move above just removed -- an archived row on a GPU node would
            # name a pose file that no longer exists, and any
            # reader that trusts the recorded path (rather than globbing the
            # folder) concluded those videos had no pose. The pose recorded is
            # one THIS call staged, never whatever else sits in staging.
            staged_h5 = self._own_staged_pose(staged_files)
            if staged_h5 is None:
                raise IOError("stage_to_nas incomplete: no pose file staged")
            self.db.update_state(
                video_id, 'archived',
                current_path=str(self.staging_dir / current_path.name),
                dlc_output_path=str(staged_h5),
            )
            self.db.log_step(
                video_id, 'stage_to_nas', 'completed',
                message=f"Staged {len(staged_files)} files to NAS",
                duration=duration
            )

            logger.info(f"Staged {video_id} to NAS ({len(staged_files)} files, {duration:.1f}s)")
            self._sync_to_connectome(video_id, 'archived',
                                     staged_at=datetime.now().isoformat(),
                                     nas_path=str(self.staging_dir))

        except Exception as e:
            duration = time.time() - start_time
            self.db.mark_failed(video_id, str(e))
            self.db.log_step(video_id, 'stage_to_nas', 'failed', message=str(e), duration=duration)
            raise
        # Staged: the processing server has the video. A shared copy this node
        # claimed for it is a duplicate now. _stage_files size-checked every
        # copy it made, which stands in when the server has already taken the
        # staged mp4 in.
        self._retire_claimed_single(video_id, self.staging_dir / f"{video_id}.mp4",
                                    verified=f"{video_id}.mp4" in staged_files)
        return True

    def _own_staged_pose(self, staged_names) -> Optional[Path]:
        """The pose among the files THIS call just staged, or None.

        WHY only those: globbing staging for any pose of this stem could pick
        one another node (or an earlier run) left there, and recording it
        would say this node handed over a pose it did not. When this call
        staged more than one pose, the declared model's wins, as elsewhere.
        """
        from mousereach.watcher import repose
        poses = [self.staging_dir / name for name in staged_names
                 if name.endswith('.h5') and 'DLC' in name]
        return select_pose_file(poses, expected_scorer=repose.declared_scorer() or None)

    def _resume_interrupted_stage(self, video_id: str, staged_mp4: Path):
        """The video is already in staging and has no copy left on this node:
        finish this node's own interrupted stage, or say it cannot.

        _stage_files renames the pose into place LAST and deletes the local
        originals only after every rename, so a stage cut short leaves the
        mp4 in staging with this node's pose still in its DLC_Queue. That is
        the case this finishes: stage whatever is still local, and count the
        video done only on a pose THIS call staged (_own_staged_pose).

        WHY not on anything else in staging: a same-named mp4 or pose there
        can be another node's hand-off or the processing server's intake, and
        is no evidence this node posed or staged the video. With nothing of
        its own left to stage the row is recorded 'unresolvable' -- never
        'archived' -- and the files in staging are left untouched for the
        processing server. WHY not 'failed': nothing went wrong with the video
        (this node may even have staged it fully and been stopped before
        recording it); it simply has no file here. 'failed' is a retry state
        that reads as a verdict on the data, and the ERROR it raised filled the
        failed count with videos already safely with the server.
        """
        leftovers = (self._get_associated_files(Path(Paths.DLC_QUEUE), video_id)
                     if Paths.DLC_QUEUE else [])
        if not leftovers:
            reason = ("already in NAS staging (Processing/Posed) and no file for it on "
                      "this node; left for the processing server")
            self.db.mark_unresolvable(video_id, reason)
            self.db.log_step(video_id, 'stage_to_nas', 'skipped', message=reason)
            logger.info(f"{video_id}: {reason}")
            # The video is with the processing server already; a claimed copy
            # of it is a duplicate if the staged mp4 matches it. Kept (and left
            # to go stale) otherwise.
            self._retire_claimed_single(video_id, staged_mp4)
            return False
        self.db.log_step(video_id, 'stage_to_nas', 'started', message="resuming")
        start_time = time.time()
        try:
            staged = self._stage_files(video_id, leftovers) if leftovers else []
            staged_h5 = self._own_staged_pose(staged)
            if staged_h5 is None:
                raise IOError(
                    "the video is already in NAS staging but this node has no pose "
                    "of its own left to stage; a pose already in staging is not "
                    "evidence that this node staged it")
            logger.info(f"{video_id}: finished an interrupted stage to NAS "
                        f"({len(staged)} file(s)); marking archived")
            self.db.force_state(video_id, 'archived',
                                reason="finished this node's interrupted stage to NAS staging",
                                current_path=str(staged_mp4),
                                dlc_output_path=str(staged_h5))
            self.db.log_step(video_id, 'stage_to_nas', 'completed',
                             message=f"resumed ({len(staged)} file(s) staged)",
                             duration=time.time() - start_time)
        except Exception as e:
            self.db.mark_failed(video_id, str(e))
            self.db.log_step(video_id, 'stage_to_nas', 'failed', message=str(e),
                             duration=time.time() - start_time)
            raise
        self._retire_claimed_single(video_id, staged_mp4)
        return True


# =============================================================================
# PROCESSING ORCHESTRATOR (Processing Server)
# =============================================================================

def _minutes(seconds: float) -> str:
    """A duration in words for the log, to the minute: "4 min", "1 h 05 min"."""
    m = max(0, int(seconds // 60))
    return "%d min" % m if m < 60 else "%d h %02d min" % (m // 60, m % 60)


class ProcessingOrchestrator(BaseOrchestrator):
    """
    Processing server orchestrator.

    Watches the NAS Processing/Posed/ staging folder for new DLC outputs,
    copies them to the local Processing/ folder, and runs the full
    analysis pipeline (segmentation -> reach detection -> outcomes).

    After processing, auto-approved videos are archived to NAS.
    """

    handles_reprocessing = True

    # WHY not 'outdated' here (unlike a GPU node): the server re-runs an
    # outdated video by copying its archived files down into Processing
    # while the row still says 'outdated', and only then marks it
    # 'processing' (_reprocess_video) -- those copies are work in hand.
    _FINISHED_STATES = ("archived", "crystallized")

    def _reclaim_orphaned_work(self) -> dict:
        reclaimed = super()._reclaim_orphaned_work()
        self._export_missed_to_central()
        # The videos held for their hand scores, rebuilt from this machine's
        # attention list (_restore_score_waits). Each is checked once more at
        # the first pick, reusing the analysis it has when that is current.
        self._score_waits = self._restore_score_waits()
        self._write_score_attention()
        # Copies left in Processing after the video was filed into Analyzed.
        self._set_aside_finished_copies()
        return reclaimed

    # ------------------------------------------------------------------
    # THE REVIEW RETURN IN A PASS A PERSON STARTED (run_once only).
    #
    # The return scan was built for a watcher that runs all day, and three of
    # its limits are right for that loop and wrong for a person who presses
    # "Run the pipeline now" and waits for the result:
    #
    #   * a bounded number of returns per queue per scan (review_return.
    #     MAX_RETURNS_PER_SCAN), so a long queue never starves the work loop.
    #     A pass scanned ONCE, so a person who had finished more reviews than
    #     one scan returns got some back and no word about the others until
    #     they pressed again;
    #   * a return refused once is not tried again for an hour in the same
    #     open window (review_return.RETURN_RETRY_S). A person who had just
    #     removed what was in the way pressed Run and nothing happened;
    #   * the scan is due 120 s after the last one, and the stamp starts at
    #     0.0 -- so on a machine whose monotonic clock reads under two
    #     minutes, the first scan of a pass was never due.
    #
    # So a pass a person started: forgets the waits, scans the queues itself
    # before its scan phase (always, whatever the clock reads), and after its
    # work is done scans and works again until a scan acts on nothing. The cap
    # still applies to every single scan -- returning stays interleaved with
    # running. It then leaves one line saying how many videos were taken back
    # and how many reviews are not finished, for the Run Pipeline tab.
    #
    # The automatic loop (BaseOrchestrator.run and _scan_phase) calls none of
    # this: its cap, its waits and its two-minute clock are unchanged.
    # ------------------------------------------------------------------
    _pass_taken_back = 0
    _pass_line = None

    def _person_pass_begins(self) -> None:
        self._pass_taken_back = 0
        self._pass_line = None
        try:
            from mousereach.watcher.review_return import forget_return_backoffs
            forgotten = forget_return_backoffs()
            if forgotten:
                logger.info(f"Run-once: {forgotten} refused return(s) are tried again "
                            f"now (their wait is for the automatic watcher's scans)")
        except Exception as e:
            logger.debug(f"Run-once: could not forget the return waits: {e}")
        # How many scans the repeat may take: enough for every bundle now in
        # the queues at the cap per scan, plus two. WHY a bound at all: a
        # video the gate sends straight back to a queue in a state the scan
        # returns again would otherwise keep the pass going for ever.
        try:
            # Counted at the returns every scan is allowed whatever they take
            # (RETURNS_ALWAYS_PER_SCAN): a scan whose time budget runs out
            # stops there, so the bound must not assume more per scan.
            from mousereach.watcher.review_return import RETURNS_ALWAYS_PER_SCAN
            waiting = self._live_review_bundles()
            self._pass_scans_left = waiting // max(1, RETURNS_ALWAYS_PER_SCAN) + 2
        except Exception:
            self._pass_scans_left = 2
        self._person_pass_return_scan()

    def _person_pass_return_scan(self) -> int:
        """One return scan for a pass a person started; the number of bundles
        it acted on (taken back, moved to re-segmentation, or sent back to
        the posed folder). Stamps the scan clock, so the scan phase that
        follows does not scan the queues a second time."""
        if not self.processing_dir:
            return 0
        summary = {}
        try:
            from mousereach.watcher.review_return import (
                review_status_cache_path, scan_review_queues)
            summary = scan_review_queues(self.db, self.processing_dir,
                                         cache_path=review_status_cache_path(),
                                         should_stop=self._stop_requested) or {}
        except Exception as e:
            logger.warning(f"Review-return scan failed: {e}")
        finally:
            self._last_review_return_mono = time.monotonic()
        taken = int(summary.get("triage_returned", 0)) + int(summary.get("deep_returned", 0))
        self._pass_taken_back += taken
        released = int(summary.get("qc_released", 0))
        if released:
            # A lifted quality hold goes back to the posed folder; register
            # it now (the scan phase's own discovery) so this pass runs it.
            try:
                self.state.discover_dlc_staged(self.staging_dir)
            except Exception as e:
                logger.warning(f"Could not register the released video(s): {e}")
        return taken + int(summary.get("diverted_to_deep", 0)) + released

    def _person_pass_after_drain(self, processed: int, stopped: bool) -> int:
        while not stopped and getattr(self, "_pass_scans_left", 0) > 0:
            self._pass_scans_left -= 1
            # Asked before every round, as before every item.
            if self._run_once_blocked("before another review-return scan"):
                stopped = True
                break
            if not self._person_pass_return_scan():
                break
            processed, stopped = self._run_once_drain(processed)
        not_finished = self._live_review_bundles()
        self._pass_line = (
            f"Review: {self._pass_taken_back} video(s) taken back from review, "
            f"{not_finished} not finished (still in the review queues; open them "
            f"from the Review Queues tab)."
            + (" The pass was stopped before it was done; press again to go on."
               if stopped else ""))
        logger.info(self._pass_line)
        return processed

    def _live_review_bundles(self) -> int:
        """How many videos have a live bundle in a review queue now (a video
        in both queues counts once; a leftover kept for a person is not a
        bundle). 0 when the queues cannot be read."""
        from mousereach.watcher.review_routing import is_queue_bundle
        names = set()
        for root in (getattr(Paths, "TRIAGE_REVIEW", None),
                     getattr(Paths, "DEEP_REVIEW", None)):
            if not root:
                continue
            try:
                for d in Path(root).iterdir():
                    if not d.name.startswith(".") and is_queue_bundle(d):
                        names.add(d.name)
            except OSError:
                continue
        return len(names)

    def pass_summary_line(self) -> Optional[str]:
        return self._pass_line

    def _restore_score_waits(self) -> dict:
        """The hand-score holds this machine had before it stopped, rebuilt
        from its attention list (<NAS root>/attention/<host>_hand_scores.json,
        which the precheck rewrites on every change). Never raises; {} when
        the list cannot be read.

        WHY: the list of held videos lived only in memory. After every
        restart each held video was run through segmentation, reach and
        outcome detection again, in full, only to be held again -- a night of
        held videos cost hours of analysis per restart.

        Restored: only items that are a WAIT or MISSING scores (not a check
        that could not run: that is simply checked again in full), and only
        when the video's row is still 'processing' with the same
        processing_started_at the hold was measured from -- anything else
        means the video moved on or was restarted since, and it runs as a
        fresh pick. A restored entry carries ``restored`` and a stamp that
        matches no scores file, so the video is picked once and checked
        again; that run reuses its outputs only while they are current
        (_restored_hold_start)."""
        out = {}
        nas = getattr(Paths, "NAS_ROOT", None)
        if not nas:
            return out
        try:
            path = Path(nas) / "attention" / f"{self.hostname}_hand_scores.json"
            if not path.is_file():
                return out
            items = json.loads(path.read_text(encoding="utf-8")).get("items") or []
        except Exception as e:
            logger.warning(f"Could not read the hand-score holds kept before the restart "
                           f"({e}); held videos are analysed again in full")
            return out
        for item in items:
            kind = item.get("kind")
            vid, ready = item.get("video_id"), item.get("ready_since")
            if (kind not in ("hand_scores_waiting", "hand_scores_missing", "label_mismatch")
                    or not vid or not ready):
                continue
            try:
                row = self.db.get_video(vid) or {}
            except Exception:
                continue
            if row.get("state") != "processing" or row.get("processing_started_at") != ready:
                continue
            out[vid] = {"stamp": "restored", "restored": True,
                        "cohort_id": item.get("cohort_id"), "ready_since": ready,
                        "last_import": item.get("last_import"),
                        "missing": kind == "hand_scores_missing",
                        "no_sheet": bool(item.get("no_sheet"))}
            # A "label_mismatch" item is a hold written before that hold was
            # retired: restored as a plain hold, checked again
            # once like every restored hold, and then goes on as named.
        if out:
            logger.info(f"Restored {len(out)} video(s) held for their hand scores before "
                        f"the restart; each is checked again once")
        return out

    # At most this many videos are re-sent per pass, so a backlog drains over
    # several passes instead of holding up the work loop on a slow share.
    _SHARED_RECORD_BATCH = 50

    def _export_missed_to_central(self) -> int:
        """Send the shared record every archived video whose row from THIS
        machine is missing or older than the local row. Runs at start and
        every 30 minutes (see __init__), at most _SHARED_RECORD_BATCH videos
        per pass.

        WHY: a video's record goes to watcher_central.db right after it is
        archived, and a failed export (a locked, busy or unreachable share) is
        only a warning -- archived videos from share outages were missing
        from the shared record for good. This check first ran only at start and only looked for a
        video with no row at all, from any machine. But a video posed on a GPU
        PC already has that machine's row, so a failed export from here was
        never sent again: the comparison is with this machine's own rows, and
        an older one is re-sent too. Only the processing server does this:
        here 'archived' means filed into Analyzed; on a pose-only node it
        means "handed off". Never raises; says how many it sent.
        """
        import sqlite3
        try:
            nas = getattr(Paths, "NAS_ROOT", None)
            if not nas:
                return 0
            central = Path(nas) / "watcher_central.db"
            if not central.exists():
                return 0
            con = sqlite3.connect("file:%s?mode=ro" % central.as_posix(), uri=True, timeout=30)
            try:
                have = dict(con.execute(
                    "SELECT video_id, updated_at FROM videos WHERE source_machine = ?",
                    (self.db._hostname,)))
            finally:
                con.close()
            missing = [v["video_id"] for v in self.db.get_videos_in_state("archived")
                       if v["video_id"] not in have
                       or (v.get("updated_at") or "") > (have[v["video_id"]] or "")]
            batch = missing[:self._SHARED_RECORD_BATCH]
            for video_id in batch:
                self.db.export_to_central_db(video_id, central)
            if batch:
                logger.info("Sent %d archived video(s) to the shared record, whose row from "
                            "this machine was missing or out of date (an earlier export had "
                            "failed): %s%s%s",
                            len(batch), ", ".join(batch[:5]),
                            "" if len(batch) <= 5 else " and %d more" % (len(batch) - 5),
                            "" if len(missing) <= len(batch)
                            else "; %d more at the next check" % (len(missing) - len(batch)))
            return len(batch)
        except Exception as e:
            logger.warning("Could not check the shared record for missed exports (%s); "
                           "will check again in 30 minutes", e)
            return 0

    def __init__(self, config: WatcherConfig, db: WatcherDB):
        super().__init__(config, db)

        # Where the GPU nodes stage completed files on NAS
        self.staging_dir = Paths.DLC_STAGING
        if self.staging_dir:
            logger.info(f"Watching staging directory: {self.staging_dir}")
        else:
            logger.warning("DLC_STAGING not configured -- no intake possible")

        # Local processing directory
        self.processing_dir = Paths.PROCESSING
        if self.processing_dir:
            self.processing_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Processing directory: {self.processing_dir}")

        # One machine of a lab scans and asks for re-poses: not this one when
        # it is the processing half of a single-machine PC beside a server.
        from mousereach.watcher.db_location import reprocessing_authority
        self.handles_reprocessing, why = reprocessing_authority(
            config, mode="processing_server")
        if not self.handles_reprocessing:
            logger.info("Version scan off on this machine: %s", why)

        # Reprocessing scanner instance (the heavy version-compliance scan
        # itself is scheduled by BaseOrchestrator._maybe_review_reprocess_scan
        # -- ONE scheduler, wall-clock, stamped after completion. _scan_phase
        # must not fire a second, cycle-counted copy of the same scan; two
        # schedulers mean double NAS load, and cycle counts made the cadence
        # depend on an assumption about loop speed that nothing enforces.
        # Back-to-back scans were once "fixed" by raising the cycle count, and
        # recurred anyway -- a stuck priority-1 row failed in milliseconds
        # every cycle, cycles became free, and the counter fired the long
        # scan back-to-back all night (most of the night scanning, almost
        # nothing processed). Seconds cannot be raced.
        self._reprocess_scanner = None
        # The review-return scan is a cheap listdir over two queue folders and
        # is how human-cleared work re-enters the pipeline: often, on its own
        # wall clock.
        self._review_return_min_s = 120
        # Collage retirement does two full pipeline-tree scans; rare on
        # purpose. (Its old expression -- every 6th reprocess scan -- had
        # already silently drifted from ~30 min to ~3 h when the scan cadence
        # changed; 3 h is the deployed behaviour and is kept,
        # now stated explicitly.)
        self._retire_min_s = 3 * 3600
        self._last_review_return_mono = 0.0
        # The first retirement pass runs one interval after start, not at it.
        # WHY: it reads every processing manifest in Analyzed (many minutes
        # with a busy share), the work loop waits for it, and a
        # restart is exactly when a backlog is waiting. Retiring a finished
        # recording is housekeeping; nothing waits on it.
        self._last_retire_mono = time.monotonic()
        # Re-sending the shared-record exports that failed
        # (_export_missed_to_central) runs at start and then every 30 minutes:
        # a busy share loses an export at any hour, not only before a restart.
        self._shared_record_min_s = 30 * 60
        self._last_shared_record_mono = time.monotonic()

        if Paths.NAS_ROOT:
            try:
                from mousereach.watcher.reprocessor import (
                    ReprocessingScanner, local_cache_path)
                self._reprocess_scanner = ReprocessingScanner(
                    db, Paths.NAS_ROOT, cache_path=local_cache_path())
                logger.info("Reprocessing scanner enabled")
            except Exception as e:
                logger.warning(f"Reprocessing scanner not available: {e}")

    def _drain_budget_seconds(self) -> float:
        """watcher.drain_seconds: how long, after a scan, this node works
        through the items that are ready before it scans again (default 300;
        0 = one item per scan, the loop as it was). The processing role only:
        the base class says 0, and the graphics-card role keeps it.

        What a scan finds is therefore found up to this long later, and
        nothing else about it changes: the review return (itself paced to
        every 120 s of wall clock), newly posed videos, claims, the version
        scan. The order work is picked in is re-resolved at every pick, so a
        changed priority takes effect within the budget too."""
        # The same reading as the config's (cap, refusals); it warned when the
        # file was read, so not again at every cycle.
        return drain_seconds_from(
            getattr(self.config, 'drain_seconds', DEFAULT_DRAIN_SECONDS), warn=False)

    # =========================================================================
    # PIPELINE LANES (watcher.pipeline_lanes; the design is in watcher/lanes.py)
    #
    # With 1 lane (the default) nothing here does anything: the drain is
    # BaseOrchestrator._drain_ready_work, every item runs in this process, and
    # _held_by_lanes is always empty, so every pick is what it always was.
    # With N > 1, the 'pipeline' and 'archive' items -- the first of a cycle
    # and every one of its drain -- run in up to N lane processes at once;
    # this process keeps the pick, the scan, intake and the re-runs of filed
    # videos, and the in-memory notes the pick reads.
    # =========================================================================

    # True only in a lane's own process (lanes.LaneWorkerOrchestrator).
    _is_lane_worker = False

    def _blocked_reason(self) -> Optional[str]:
        """No pipeline work while a required input is missing, rather than
        analysing videos without it (watcher/readiness.py)."""
        if self._is_lane_worker or getattr(self, 'config', None) is None:
            return None
        gate = getattr(self, '_readiness', None)
        if gate is None:
            from mousereach.watcher.readiness import ReadinessGate
            gate = self._readiness = ReadinessGate(
                self.config, getattr(self, 'hostname', None) or socket.gethostname())
        return gate.reason()

    def _pipeline_lanes(self) -> int:
        """The size of the lanes: a fixed watcher.pipeline_lanes, or with
        "auto" the ceiling this machine's resource share allows. 1 when the
        config says nothing, and 1 for good after a lane could not even start
        (_lane_event says why)."""
        if getattr(self, '_lanes_off_because', None):
            return 1
        lanes = pipeline_lanes_from(
            getattr(getattr(self, 'config', None), 'pipeline_lanes', DEFAULT_PIPELINE_LANES),
            warn=False)
        if lanes != AUTO_PIPELINE_LANES:
            return lanes
        controller = self._lane_controller()
        return controller.ceiling if controller is not None else 1

    def _lane_controller(self):
        """The controller of "auto" lanes (watcher/lanes.py), built on first
        use; None when the machine's load cannot be read (then 1 lane)."""
        controller = getattr(self, '_lane_controller_', None)
        if controller is None:
            from mousereach.watcher import lanes
            try:
                controller = lanes.LaneController(
                    getattr(self.config, 'resource_share', DEFAULT_RESOURCE_SHARE))
            except Exception as e:
                self._lanes_off_because = "the machine's load cannot be read: %s" % e
                logger.warning("Pipeline lanes: %s; one video at a time", self._lanes_off_because)
                return None
            self._lane_controller_ = controller
            logger.info("Pipeline lanes (auto): %d now, at most %d (%s)",
                        controller.lanes, controller.ceiling, controller.reason)
            self._note_lane_status()
        return controller

    def _lanes_allowed(self) -> int:
        """How many lanes may be running after the next start: the fixed
        number, or what the controller says of the load now."""
        size = self._pipeline_lanes()
        if size <= 1 or getattr(self.config, 'pipeline_lanes', None) != AUTO_PIPELINE_LANES:
            return size
        controller = self._lane_controller()
        said = controller.check()
        if said:
            logger.info("Pipeline lanes: %s", said)
            if "memory is short" in said and getattr(self, '_lane_pool_', None) is not None:
                self._lane_pool_.trim(controller.lanes)
            self._note_lane_status()
        return controller.lanes

    def _lane_status(self) -> Optional[dict]:
        """{"mode", "now", "ceiling", "share", "processors", "reason"} of the
        lanes of this watcher, or None before there is anything to say."""
        controller = getattr(self, '_lane_controller_', None)
        if controller is None:
            return None
        return {"mode": "auto", "now": controller.lanes, "ceiling": controller.ceiling,
                "share": controller.share, "processors": controller.processors,
                "reason": controller.reason}

    def _note_lane_status(self) -> None:
        """Keep the lane count where the setup window reads it
        (watcher/resource_share.py). Never raises."""
        try:
            from mousereach.watcher import resource_share
            resource_share.write_status(self._lane_status())
        except Exception as e:
            logger.debug(f"could not note the lane count: {e}")

    def _work_report(self) -> dict:
        report = super()._work_report()
        lanes = self._lane_status()
        if lanes:
            report["lanes"] = lanes
        return report

    def _held_by_lanes(self) -> set:
        """Videos no pick may offer now: those a lane holds, and those whose
        lane died under them in this drain (_lane_event). Empty with 1 lane."""
        pool = getattr(self, '_lane_pool_', None)
        held = set(getattr(self, '_lane_skip', None) or ())
        if pool is not None:
            held |= pool.held_ids()
        return held

    def _lane_pool(self):
        """The lanes, started on first use and kept for the watcher's life."""
        pool = getattr(self, '_lane_pool_', None)
        if pool is None:
            from mousereach.watcher import lanes
            n = self._pipeline_lanes()
            pool = lanes.LanePool(n, {
                "paths": lanes.paths_snapshot(),
                "config": self.config,
                "db_path": str(self.db.db_path),
                "log_level": logging.getLogger().getEffectiveLevel(),
                # Tests only: run in each lane before it starts (their guards).
                "worker_setup": getattr(self, '_lane_worker_setup', None),
                "after_item": getattr(self, '_lane_after_item', None),
            })
            self._lane_pool_ = pool
            logger.info("Pipeline lanes: up to %d video(s) at once through the pipeline "
                        "and filing, each in its own process", n)
        return pool

    def _lane_submit(self, pool, work: dict) -> bool:
        """Hand ``work`` to a free lane with the video's notes (lanes.py).
        False when no lane process could be started for it: the item was not
        started (it is picked again), and lanes are switched off."""
        from mousereach.watcher import lanes
        self._begin_work(work)
        try:
            pool.submit(work, lanes.video_state_of(self, work['id']))
            return True
        except Exception as e:
            self._lanes_off_because = str(e)
            logger.error("A pipeline lane could not be started for %s %s (%s); lanes are "
                         "OFF until the watcher is restarted, every item runs here, one "
                         "at a time. The item was not started.",
                         work.get('type'), work.get('id'), e)
            self._end_work(work, False)
            return False

    def _lane_event(self, event: dict) -> dict:
        """Take over what a lane reports. Returns {'work', 'accomplished',
        'error', 'seconds', 'counted'}; 'counted' False for an event that was
        not an item's end (a lane that could not start)."""
        from mousereach.watcher import lanes
        kind = event.get("kind")
        task = event.get("task") or {}
        work = task.get("work") or {}
        vid = work.get("id")
        out = {"work": work, "accomplished": False, "error": None,
               "seconds": float(event.get("seconds") or 0.0), "counted": True}
        if kind == "done":
            # A finished item clears the video's lane deaths: "twice" means
            # twice in a row, not twice in the watcher's whole life.
            (getattr(self, '_lane_crashes', None) or {}).pop(vid, None)
            before = (getattr(self, '_score_waits', None) or {}).get(vid)
            lanes.put_video_state(self, vid, event.get("state") or {})
            after = self._score_waits.get(vid)
            dirty = set(event.get("dirty") or ())
            # The attention lists have one writer: this process (lanes.py).
            if "score" in dirty or before != after:
                self._write_score_attention()
            if "pose" in dirty:
                self._write_pose_attention()
            if "failed_reruns" in dirty:
                self._write_failed_rerun_attention()
            out["accomplished"] = event.get("accomplished")
            out["error"] = event.get("error")
            if out["error"]:
                logger.error("%s %s raised an exception in pipeline lane %s: %s",
                             work.get('type'), vid, event.get("lane"), out["error"])
        elif kind == "crashed":
            out["error"] = "lane process ended (exit code %s)" % event.get("exitcode")
            self._lane_crashed(work, event)
        elif kind == "start_failed":
            # The lane could not set itself up: nothing of the video was
            # touched (the item never started). Lanes are switched off for
            # the rest of this watcher's life -- the items then run in this
            # process, one at a time, as with 1 lane -- and said loudly.
            self._lanes_off_because = (event.get("error") or "?").strip().splitlines()[0]
            logger.error("Pipeline lane %s could not start, so lanes are OFF until the "
                         "watcher is restarted; every item runs here, one at a time. "
                         "%s%s", event.get("lane"),
                         "The item it was given was not started and is picked again. "
                         if vid else "", event.get("error"))
            out["counted"] = False
        self._end_work(work, out["accomplished"] if kind == "done" else False)
        pool = getattr(self, '_lane_pool_', None)
        busy = pool.busy() if pool is not None else []
        if busy:
            w = busy[0].task["work"]
            self._doing = {"type": w.get("type"), "id": w.get("id"),
                           "since": datetime.now().isoformat(timespec="seconds")}
        return out

    def _lane_crashed(self, work: dict, event: dict) -> None:
        """A lane process ended while it held ``work``: put the video back as
        startup recovery would, and leave it out of the rest of this drain; a
        second death on the same video marks it failed (lanes.py says why).
        Never raises."""
        vid = work.get("id")
        crashes = getattr(self, '_lane_crashes', None)
        if crashes is None:
            crashes = self._lane_crashes = {}
        # A lane the drain ended because it was still busy long after a stop
        # (lanes.STOP_WAIT_S) is not the video's fault: put back, not counted.
        after_stop = bool(event.get("after_stop"))
        if not after_stop:
            crashes[vid] = crashes.get(vid, 0) + 1
        try:
            row = self.db.get_video(vid) or {}
        except Exception:
            row = {}
        state = row.get("state")
        back = self._ORPHANED_VIDEO_STATES.get(state)
        if after_stop:
            logger.error("Pipeline lane %s was ended after the stop (process %s) while "
                         "doing %s %s; the video is left as '%s' to be done again.",
                         event.get("lane"), event.get("pid"), work.get("type"), vid,
                         back or state)
        else:
            logger.error("Pipeline lane %s ended unexpectedly (exit code %s, process %s) "
                         "while doing %s %s; the video is left as '%s'%s.",
                         event.get("lane"), event.get("exitcode"), event.get("pid"),
                         work.get("type"), vid, back or state,
                         "" if crashes[vid] < 2 else
                         " and, as this is the second time, marked failed (the "
                         "failed-video retry takes it again after its wait)")
        try:
            if back:
                self.db.force_state(vid, back, reason="a pipeline lane's process ended "
                                    "while working on it; put back to be done again")
            if not after_stop and crashes.get(vid, 0) >= 2 and back == 'processed':
                # A filing in hand: never 'failed' (the failed-video retry
                # runs the ANALYSIS again on a video half filed). It waits
                # out the filing back-off instead, as a refused filing does.
                self._note_archive_failure(vid)
            elif not after_stop and crashes.get(vid, 0) >= 2:
                self.db.mark_failed(vid, "a pipeline lane's process ended twice while "
                                         "working on this video (see the watcher log)")
        except Exception as e:
            logger.error(f"{vid}: could not put it back after its lane ended ({e}); "
                         f"startup recovery will")
        skip = getattr(self, '_lane_skip', None)
        if skip is None:
            skip = self._lane_skip = set()
        skip.add(vid)

    def _run_work_item(self, work: dict):
        """BaseOrchestrator._run_work_item, unchanged with 1 lane. With more,
        a 'pipeline' or 'archive' item (the first of a cycle) runs in a lane
        and this waits for it; any other item runs here as before, and the
        outcome detector's open video is closed afterwards
        (lanes.release_open_video says why)."""
        from mousereach.watcher import lanes
        self._start_picked_item(work)
        if (self._pipeline_lanes() > 1 and not self._is_lane_worker
                and work.get('type') in lanes.LANE_WORK_TYPES):
            try:
                pool = self._lane_pool()
            except Exception as e:
                self._lanes_off_because = str(e)
                logger.error("Pipeline lanes could not be started (%s); lanes are OFF "
                             "until the watcher is restarted, every item runs here", e)
                pool = None
            if pool is not None:
                accomplished = False
                started = time.monotonic()
                try:
                    if not self._lane_submit(pool, work):
                        return False
                    while pool.busy():
                        for ev in pool.poll(lanes.POLL_S):
                            res = self._lane_event(ev)
                            if res["work"].get("id") == work.get("id"):
                                accomplished = (res["accomplished"] if res["counted"]
                                                and not res["error"] else False)
                finally:
                    # Timed for the cycle's summary line without a line of its
                    # own: the lane already logs "Cycle step work took ..." for
                    # a slow item, as the loop did.
                    cycle = getattr(self, '_cycle', None)
                    if cycle is not None:
                        cycle.steps.append(("work", time.monotonic() - started))
                return accomplished
        accomplished = super()._run_work_item(work)
        if self._pipeline_lanes() > 1 and not self._is_lane_worker:
            lanes.release_open_video()
        return accomplished

    def _drain_ready_work(self, shutdown_event: threading.Event,
                          scan_ended_at: float, first_work: Optional[dict] = None):
        """With 1 lane: BaseOrchestrator._drain_ready_work, exactly. With
        more: _drain_in_lanes."""
        if self._pipeline_lanes() <= 1 or self._is_lane_worker:
            return super()._drain_ready_work(shutdown_event, scan_ended_at, first_work)
        return self._drain_in_lanes(shutdown_event, scan_ended_at, first_work)

    def _drain_in_lanes(self, shutdown_event: threading.Event,
                        scan_ended_at: float, first_work: Optional[dict] = None):
        """The drain with N lanes. The same rules as
        BaseOrchestrator._drain_ready_work, item for item:

          * before EVERY pick: the shutdown, the budget, the stop flag, the
            shared drive, the pause; any of them ends the picking;
          * the pick is _get_next_work_item, the same order and priority,
            minus the videos the lanes hold (_held_by_lanes);
          * a pick of an item this cycle already did ends the picking;
          * an item that accomplishes nothing (False), or raises, ends the
            picking and asks the loop for its back-off;
          * right before an item starts: the pause and the stop flag again.

        A 'pipeline' or 'archive' item goes to a free lane; any other item
        (intake, a re-run of a filed video) runs here, as before, while the
        lanes go on. When the picking has ended the drain WAITS for every
        lane to finish its item -- an item in hand is finished, never cut off,
        exactly as before -- so the scan that follows never runs beside a
        lane. A lane that dies takes only its own video with it (_lane_crashed).

        Returns False to ask the caller for the back-off, True otherwise."""
        from mousereach.watcher import lanes
        budget = self._drain_budget_seconds()
        if budget <= 0:
            return True
        try:
            pool = self._lane_pool()
        except Exception as e:
            self._lanes_off_because = str(e)
            logger.error("Pipeline lanes could not be started (%s); lanes are OFF until "
                         "the watcher is restarted, every item runs here", e)
            return super()._drain_ready_work(shutdown_event, scan_ended_at, first_work)
        began = time.monotonic()
        done = 0
        crashed = 0
        most = 0
        picking_s = working_s = 0.0
        seen = set()
        if first_work is not None:
            seen.add((first_work.get('type'), first_work.get('id')))
        why = REASON_NONE_READY
        backoff = False
        picking = True
        stop_at = None              # when the drain first saw a stop

        def take(events):
            nonlocal done, crashed, working_s, backoff, why, picking
            for ev in events:
                res = self._lane_event(ev)
                if not res["counted"]:
                    if picking:
                        why = "the pipeline lanes could not start"
                        picking = False
                    continue
                done += 1
                working_s += res["seconds"]
                # Progress: the stop watchdog reads this as "the loop is
                # still coming round". Only a finished item counts while the
                # drain waits, so a lane hung on a dead drive still lets the
                # watchdog end the watcher after a stop (shared_drive.StopWatchdog).
                self._loop_turn_at = time.monotonic()
                if ev.get("kind") == "crashed":
                    crashed += 1
                    continue
                if res["error"]:
                    if picking or not backoff:
                        why = "an item raised an exception"
                    backoff, picking = True, False
                elif res["accomplished"] is False:
                    if picking or not backoff:
                        why = "an item returned False (it accomplished nothing)"
                    backoff, picking = True, False

        try:
            while True:
                take(pool.poll(0.0))
                if picking:
                    stop_why = None
                    if shutdown_event.is_set():
                        stop_why = "the watcher is shutting down"
                    elif time.monotonic() - scan_ended_at >= budget:
                        stop_why = "the time budget (%d s) was used up" % int(budget)
                    else:
                        self._loop_turn_at = time.monotonic()
                        if self._stop_requested():
                            stop_why = "a stop was requested"
                        elif not self._share_available():
                            stop_why = "the shared drive is unavailable"
                        elif self._is_paused():
                            stop_why = "the watcher is paused"
                        elif self._pipeline_lanes() <= 1:
                            stop_why = "the pipeline lanes could not start"
                    if stop_why:
                        why, picking = stop_why, False
                if not picking:
                    if not pool.busy():
                        break
                    # After a stop the lanes' items are waited for, but not for
                    # ever (lanes.STOP_WAIT_S says why): a lane still busy then
                    # is ended and its video put back (_lane_crashed).
                    if stop_at is None and (shutdown_event.is_set()
                                            or self._stop_requested()):
                        stop_at = time.monotonic()
                    if stop_at is not None and \
                            time.monotonic() - stop_at >= lanes.STOP_WAIT_S:
                        ended = pool.end_after_stop()
                        if ended:
                            logger.warning(
                                "Pipeline lane(s) %s still busy %d s after the stop; "
                                "ended, their videos are put back to be done again",
                                ", ".join(str(n) for n in ended), int(lanes.STOP_WAIT_S))
                    take(pool.poll(lanes.POLL_S))
                    continue
                if not pool.free_lanes() or len(pool.busy()) >= self._lanes_allowed():
                    take(pool.poll(lanes.POLL_S))
                    continue
                t = time.monotonic()
                work = self._get_next_work_item()
                picking_s += time.monotonic() - t
                if work is None:
                    if pool.busy():
                        # A lane finishing can make work ready (a video it
                        # analysed is now 'processed' and is filed next).
                        take(pool.poll(lanes.POLL_S))
                        continue
                    why = REASON_NONE_READY
                    break
                key = (work.get('type'), work.get('id'))
                if key in seen:
                    why, picking = "a row already run was picked again (%s %s)" % key, False
                    continue
                seen.add(key)
                if self._is_paused():
                    why, picking = "the watcher is paused", False
                    continue
                if self._stop_requested():
                    why, picking = "a stop was requested", False
                    continue
                if work.get('type') in lanes.LANE_WORK_TYPES:
                    try:
                        self._start_picked_item(work)
                    except Exception as e:
                        logger.error(f"Could not start {work.get('type')} "
                                     f"{work.get('id')}: {e}", exc_info=True)
                        why, backoff, picking = "an item raised an exception", True, False
                        continue
                    if not self._lane_submit(pool, work):
                        why, picking = "the pipeline lanes could not start", False
                        continue
                    most = max(most, len(pool.busy()))
                    continue
                # Intake or a filed video's re-run: here, as before.
                t = time.monotonic()
                try:
                    accomplished = self._run_work_item(work)
                except Exception as e:
                    logger.error(f"Error in {work.get('type')} {work.get('id')}: {e}",
                                 exc_info=True)
                    why, backoff, picking = "an item raised an exception", True, False
                    continue
                finally:
                    working_s += time.monotonic() - t
                    done += 1
                if accomplished is False:
                    why = "an item returned False (it accomplished nothing)"
                    backoff, picking = True, False
        finally:
            self._lane_skip = set()
            self._loop_turn_at = time.monotonic()
            if done or why != REASON_NONE_READY:
                logger.info("Drain: %d more item(s) in %.1f s without a scan between "
                            "(items %.1f s, picking %.1f s); ended because %s. "
                            "Lanes: %d, at most %d at once%s.",
                            done, time.monotonic() - began, working_s, picking_s, why,
                            pool.size, most,
                            "" if not crashed else ", %d lane(s) ended unexpectedly" % crashed)
        return False if backoff else True

    def shutdown(self):
        """Stop the lanes (each finishes its item first), then as before."""
        pool = getattr(self, '_lane_pool_', None)
        if pool is not None:
            try:
                pool.shutdown()
            except Exception as e:
                logger.warning(f"Could not stop the pipeline lanes cleanly: {e}")
            self._lane_pool_ = None
        super().shutdown()

    # =========================================================================
    # SCAN PHASE
    # =========================================================================

    # How long a video must sit in the posed-video folder with no pose beside
    # it before it counts as misfiled rather than mid-handover. Staging copies
    # the video first and renames the pose into place LAST, so a video that
    # has only just arrived legitimately has no pose yet -- without this, the
    # rescue below would pull a video out from under a staging in progress.
    _MISFILED_SETTLE_S = 30 * 60

    def _rescue_misfiled_singles(self) -> int:
        """Move a video left in the posed-video folder back to the front door.

        Processing/Posed is where POSED videos are handed over, and the
        scan that reads it keys on pose files. A bare mp4 dropped there was
        therefore invisible twice over: no pose to find it by, and no database
        row to notice it was missing. It belongs in Unanalyzed/Single_Animal,
        which is where a video that still needs posing goes, and the ordinary
        path takes it from there.

        Deliberately narrow, because this folder is a live handover point.
        Only a video this database has never heard of, with no pose beside it,
        nothing half-written alongside, and settled long enough that it cannot
        be a handover in progress.

        The folder is listed ONCE per pass and every check below looks names
        up in that one listing. WHY: this runs on every cycle, and listing
        the whole folder again for each video in it would cost (once for a pose
        file, once for a half-written file). The folder sits on a shared
        drive and holds every posed video waiting to be analysed with its
        pose files; with a large backlog waiting that was over a thousand
        listings per cycle, about half of a cycle whose actual work took
        seconds (measured with cycle_timer).
        """
        staging = self.staging_dir
        front_door = Paths.SINGLE_ANIMAL_OUTPUT
        if not staging or not front_door or not Path(staging).exists():
            return 0
        try:
            with os.scandir(staging) as entries:
                names = [e.name for e in entries if e.is_file()]
        except OSError as e:
            logger.debug(f"could not read the staging folder: {e}")
            return 0
        candidates = [Path(staging) / n for n in names if n.endswith(".mp4")]
        # A pose file is <video_id>DLC...h5, so the text before its first
        # "DLC" is the id of the video it belongs to (a video id never
        # contains "DLC"; names that do are skipped below as by-products).
        posed_ids = {n[:n.index("DLC")] for n in names
                     if n.endswith(".h5") and "DLC" in n}
        partial = [n for n in names if n.endswith(".part")]
        # Videos a GPU node has already claimed out of the singles folder
        # (watcher/single_claim.py). Moving a same-named video to the front
        # door would have it taken and posed a second time.
        try:
            claimed = single_claim.inflight_ids()
        except Exception:
            claimed = {}
        moved = 0
        now = time.time()
        for mp4 in candidates:
            if "DLC" in mp4.stem:
                continue                      # a labeled/overlay by-product
            video_id = get_video_id(mp4.name)
            if not video_id:
                continue
            if video_id in posed_ids:
                continue                      # posed: an ordinary handover
            if any(n.startswith(video_id) for n in partial):
                continue                      # still being written
            try:
                if now - mp4.stat().st_mtime < self._MISFILED_SETTLE_S:
                    continue                  # may be a handover in progress
            except OSError:
                continue
            try:
                if self.db.get_video(video_id) is not None:
                    continue                  # known already, not a stray drop
            except Exception:
                continue
            if video_id in claimed:
                continue                      # a GPU node already holds this video
            # Only ever the TOP of the singles folder, never its claim area
            # (.inflight/<host>/): a file put there would read as a claim no
            # node made, so no node would ever pose it.
            dest = Path(front_door) / mp4.name
            if dest.exists():
                continue
            try:
                Path(front_door).mkdir(parents=True, exist_ok=True)
                if safe_move(mp4, dest):
                    moved += 1
                    logger.warning(
                        "%s sat in the posed-video folder with no pose beside "
                        "it. Moved to %s, where a video that still needs "
                        "posing goes.", video_id, front_door)
            except Exception as e:
                logger.warning(f"could not move {mp4.name} to the front door: {e}")
        return moved

    # How often the parked re-pose folders are looked at, and how many are
    # checked per look. WHY so few: each check reads two video files in full
    # (their SHA-256 must match before a copy is deleted), and this runs in
    # the work loop; a backlog clears over hours instead of stalling one pass.
    _PARKED_CLEAR_INTERVAL_S = 3600.0
    _PARKED_CLEAR_PER_PASS = 5
    _PARKED_KEPT_RECHECK_S = 24 * 3600.0

    def _maybe_clear_finished_parked(self) -> None:
        """Delete re-pose leftovers whose round trip has ended
        (repose_videos.clear_parked says when; a person's work and anything
        unverified are kept). WHY here: nothing else ever removed a parked
        folder, and mousereach-repose-videos refused a later re-pose of the
        same video while one existed. A folder kept for a reason is looked at
        again a day later (its round trip may end by then). Never raises."""
        now = time.monotonic()
        last = getattr(self, "_parked_clear_last", None)
        if last is not None and now - last < self._PARKED_CLEAR_INTERVAL_S:
            return
        self._parked_clear_last = now
        kept = getattr(self, "_parked_kept", None)
        if kept is None:
            kept = self._parked_kept = {}
        try:
            from mousereach.watcher import repose_videos
            skip = {v for v, t in kept.items() if now - t < self._PARKED_KEPT_RECHECK_S}
            for r in repose_videos.clear_finished(
                    self.db, dry_run=False, limit=self._PARKED_CLEAR_PER_PASS, skip=skip):
                if r["status"] == "cleared":
                    kept.pop(r["video_id"], None)
                    logger.info(f"{r['video_id']}: parked re-pose copy deleted ({r['why']})")
                else:
                    kept[r["video_id"]] = now
                    logger.debug(f"{r['video_id']}: parked re-pose copy kept ({r['why']})")
        except Exception as e:
            logger.warning(f"Could not check the parked re-pose folders: {e}")

    def _scan_phase(self):
        """Discover new DLC outputs in the staging directory."""
        if not self.staging_dir:
            return

        cycle = getattr(self, "_cycle", None) or CycleTimer()

        # A stop that is asked for while this scan runs ends it between its
        # steps (and, inside the long ones, between their items): the steps
        # below add up to about an hour in the first cycle after a start, and
        # the flag used to be looked at only when all of them were done.
        # Whatever a step did not get to, the next start does.
        # Make the posed claims match what this node holds (see the method)
        with cycle.step("scan/posed claims"):
            self._sweep_posed_claims()
        if self._stop_requested():
            return

        # A video this node already knows about, parked 'outdated' because it
        # needed a NEW pose, is invisible to discover_dlc_staged (which only
        # registers unknown ids). When a GPU node re-poses it and stages the
        # result here, adopt it: the row stays 'outdated' but its scope
        # narrows to 'segmentation' and points at the staged pose, and the
        # outdated handler (_reprocess_video) re-runs it with the archived
        # results copied down beside it (watcher/repose.py -- the return leg
        # of the re-pose round trip).
        try:
            from mousereach.watcher import repose
            with cycle.step("scan/re-pose adoption"):
                adopted = repose.adopt_staged_reposes(self.db, self.staging_dir)
            if adopted:
                logger.info(f"Adopted {len(adopted)} re-posed video(s) from staging: "
                            f"{', '.join(adopted[:5])}"
                            f"{'' if len(adopted) <= 5 else ' ...'}")
        except Exception as e:
            logger.warning(f"Re-pose adoption scan failed (non-fatal): {e}")
        with cycle.step("scan/parked re-pose leftovers"):
            self._maybe_clear_finished_parked()
        if self._stop_requested():
            return
        # Where every collage rests on the shared drive, written as ONE file the
        # recording PCs read instead of walking the share themselves
        # (watcher/collage_index.py says why). At most every 10 minutes, and
        # only on the processing server: no other machine may walk the share.
        if getattr(getattr(self, "config", None), "mode", None) == "processing_server":
            with cycle.step("scan/collage index"):
                try:
                    from mousereach.watcher import collage_index
                    if getattr(self, "_collage_index", None) is None:
                        self._collage_index = collage_index.Rebuilder()
                    self._collage_index.maybe_write(Paths.NAS_ROOT)
                except Exception as e:
                    logger.warning(f"Collage index not rewritten this cycle: {e}")
        # Filed videos that were never compared with their hand scores: compared
        # once their scores arrive, and listed for a person -- on its own
        # thread, only after the scores file changes (filed_hand_scores.py).
        try:
            from mousereach.watcher.filed_hand_scores import Rechecker, verdict_cache_path
            if getattr(self, "_filed_score_rechecker", None) is None:
                self._filed_score_rechecker = Rechecker()
            self._filed_score_rechecker.maybe_start(
                Paths.NAS_ROOT, self.hostname, Paths.ANALYZED_OUTPUT,
                cache_path=verdict_cache_path(), should_stop=self._stop_requested)
        except Exception as e:
            logger.debug(f"filed hand-score recheck not started: {e}")

        # A video someone put in the posed-video folder without a pose is
        # invisible to the scan below, which finds videos BY their pose file.
        # Send it back to the front door rather than leave it sitting.
        try:
            with cycle.step("scan/misfiled singles"):
                self._rescue_misfiled_singles()
        except Exception as e:
            logger.warning(f"Could not check staging for misfiled videos: {e}")

        if self._stop_requested():
            return
        with cycle.step("scan/posed discovery"):
            newly_found = self.state.discover_dlc_staged(
                self.staging_dir, should_stop=self._stop_requested)
        if newly_found:
            logger.info(f"Discovered {len(newly_found)} new DLC outputs in staging")
        if self._stop_requested():
            return

        # The heavy version-compliance scan is NOT fired here -- see __init__:
        # BaseOrchestrator._maybe_review_reprocess_scan is its one scheduler.

        # Periodic review-return scan: re-inject human-cleared held videos
        # (triage fully resolved / deep-review flag cleared) back into Processing
        # so the pipeline re-runs them and the gate re-checks. Wall-clock,
        # stamped after the pass (see __init__ for why never cycle counts).
        # Taking a finished review back is new pipeline work: on a single
        # machine it waits while there is something to pose, and takes no more
        # than the batch has room for (watcher/pose_first.py).
        if (self.processing_dir and
                time.monotonic() - self._last_review_return_mono
                >= self._review_return_min_s
                and self._may_take_new_work()):
            # Which bundles this scan looks at: the ones that changed, and a
            # share of the rest, each in full at least every
            # watcher.review_return_sweep_seconds (review_return_pace.py says
            # why and how a change is seen). The scan itself is the one it
            # always was.
            try:
                from mousereach.watcher.review_return import review_status_cache_path
                batch = {}
                if self.pose_first is not None:
                    from mousereach.watcher.review_return import scan_review_queues
                    batch["scan"] = functools.partial(scan_review_queues,
                                                      limit=self.pose_first.room())
                with cycle.step("scan/review return"):
                    back = self._return_pace().run(self.db, self.processing_dir,
                                                   cache_path=review_status_cache_path(),
                                                   **batch,
                                                   should_stop=self._stop_requested)
                if self.pose_first is not None:
                    self.pose_first.taken(int((back or {}).get("triage_returned", 0))
                                          + int((back or {}).get("deep_returned", 0)))
            except Exception as e:
                logger.warning(f"Review-return scan failed: {e}")
            finally:
                self._last_review_return_mono = time.monotonic()
            if self._stop_requested():
                return

        # Periodic re-send of shared-record exports that failed (see __init__).
        if (time.monotonic() - self._last_shared_record_mono
                >= self._shared_record_min_s):
            try:
                with cycle.step("scan/shared record"):
                    self._export_missed_to_central()
            finally:
                self._last_shared_record_mono = time.monotonic()

        # Periodic collage retirement: move any collage whose offspring have ALL
        # made it through the pipeline (version-current + review-clean) to ultimate
        # storage (Analyzed/Multi-Animal, backup-synced). Slow cadence, and on
        # its own thread (background_retire.py says why it is safe there): a
        # pass reads the whole pipeline tree and took up to half an hour, all
        # of it time the loop did no work. The next is due one interval after
        # the last one ENDED, as before.
        runner = self._retire_runner()
        if (not runner.running()
                and time.monotonic() - self._last_retire_mono >= self._retire_min_s):
            with cycle.step("scan/collage retirement"):
                runner.start(self._retire_completed_collages,
                             should_stop=self._stop_requested,
                             on_done=self._retire_done)

        # One line about the steps that run on their own pace, so a step that
        # did not run in this scan is never silent: when it last ran and when
        # it runs next (debug: the scan comes round every poll when idle).
        logger.debug(self._pace_line())

    def _retire_completed_collages(self, should_stop=None, move_lock=None):
        """Retire fully-complete collages to ultimate storage. Best-effort; only
        acts on collages every one of whose single-animal offspring is in the final
        Analyzed output, processed with the currently-shipped versions, and with no
        review pending. Never raises out. ``should_stop`` and ``move_lock`` go to
        retire_completed_collages (the watcher runs this on its own thread:
        background_retire.RetireRunner)."""
        try:
            from mousereach.config import Paths
            from mousereach.video_prep.core.collage_provenance import (
                retire_completed_collages, build_downstream_index, build_complete_stems)
            downstream = build_downstream_index()
            if should_stop is not None and should_stop():
                logger.info("Collage retirement: stopped (stop requested) before any move")
                return
            complete = build_complete_stems()
            summ = retire_completed_collages(
                Paths.MULTI_ANIMAL_SOURCE, downstream,
                complete_stems=complete, dry_run=False,
                should_stop=should_stop, move_lock=move_lock)
            if summ.get("retired"):
                logger.info(
                    f"Collage retirement: moved {summ['retired']} fully-complete "
                    f"collage(s) to {summ['dest']} (mirrored by the backup watcher)")
            if summ.get("stopped"):
                logger.info("Collage retirement: stopped (stop requested) between two "
                            "collages; the rest wait for the next pass")
        except Exception as e:
            logger.warning(f"Collage retirement scan failed: {e}")

    def _retire_runner(self):
        runner = getattr(self, "_retire_runner_", None)
        if runner is None:
            from mousereach.watcher.background_retire import RetireRunner
            runner = self._retire_runner_ = RetireRunner()
        return runner

    def _retire_done(self) -> None:
        # Stamped when a pass ENDS, as when it ran on the loop: the next is due
        # one whole interval later.
        self._last_retire_mono = time.monotonic()

    def _return_pace(self):
        """The review return's pacer (review_return_pace.ReturnPacer), made on
        first use with watcher.review_return_sweep_seconds."""
        pacer = getattr(self, "_return_pacer_", None)
        if pacer is None:
            from mousereach.watcher.review_return_pace import ReturnPacer
            from mousereach.config import DEFAULT_REVIEW_RETURN_SWEEP_SECONDS
            pacer = self._return_pacer_ = ReturnPacer(getattr(
                getattr(self, "config", None), "review_return_sweep_seconds",
                DEFAULT_REVIEW_RETURN_SWEEP_SECONDS))
        return pacer

    def _pace_line(self) -> str:
        """"Scan pace: ..." -- for each step of the scan that runs on its own
        pace, when it last ran and when it is next due (ASCII). Never raises."""
        def ago(t):
            return "never" if t is None else _minutes(time.monotonic() - t) + " ago"

        def due(t, every):
            if t is None:
                return "next scan"
            left = every - (time.monotonic() - t)
            return "next scan" if left <= 0 else "in " + _minutes(left)

        parts = []
        try:
            t = getattr(self, "_posed_claim_swept", None)
            parts.append("posed claims ran %s, next %s"
                         % (ago(t), due(t, self._POSED_CLAIM_SWEEP_S)))
            if self.handles_reprocessing:
                t = getattr(self, "_last_reprocess_scan", None) or None
                every = getattr(self.config, 'reprocess_scan_interval_seconds', 1800)
                parts.append("version scan ran %s, next %s" % (ago(t), due(t, every)))
            t = self._last_shared_record_mono
            parts.append("shared record re-send ran %s, next %s"
                         % (ago(t), due(t, self._shared_record_min_s)))
            t = getattr(self, "_parked_clear_last", None)
            parts.append("parked re-pose check ran %s, next %s"
                         % (ago(t), due(t, self._PARKED_CLEAR_INTERVAL_S)))
            runner = self._retire_runner()
            if runner.running():
                parts.append("collage retirement running on its own thread for %s"
                             % _minutes(time.monotonic() - runner.started_at))
            else:
                t = self._last_retire_mono
                parts.append("collage retirement last ended %s, next %s"
                             % (ago(t), due(t, self._retire_min_s)))
            t = self._last_review_return_mono
            parts.append("review return ran %s, next %s; last one: %s"
                         % (ago(t or None), due(t or None, self._review_return_min_s),
                            self._return_pace().says()))
        except Exception as e:
            parts.append("(could not say more: %s)" % e)
        return "Scan pace: " + "; ".join(parts)

    # =========================================================================
    # WORK QUEUE
    # =========================================================================

    def _select_work_item(self, admit_deferred: bool = True):
        """
        One pass over the processing server's work buckets.

        Called twice per cycle by BaseOrchestrator._get_next_work_item: once
        with admit_deferred=False, and only if that finds nothing at all, once
        with it True. Every pick below is tested for None, because a bucket can
        be non-empty and still yield nothing on the first pass.

        ADMIT / DRAIN. Only the buckets that bring NEW work onto this node
        honour admit_deferred:

          ADMIT (gated):    intake (2), reprocess (4)
          DRAIN (ungated):  archive (1), pipeline (3)

        The drain buckets finish videos whose files are already on this
        server's disk and already counted against max_local_pending. Gating
        them was tried and is wrong twice over. It strands data -- a node with
        a backlog is never idle, so a deferred video in 'processing' is never
        analysed and never archived, and it holds a slot against the cap
        forever, which then throttles intake of the work we wanted first. And
        because intake is visited BEFORE pipeline, gating only intake without
        also ungating pipeline would let an idle node copy a whole cap's worth
        of deferred videos in before analysing one. With intake gated and
        pipeline ungated, one deferred video is admitted, the next cycle
        finishes it, and the pool never fills with work that cannot leave it.

        The drain buckets are still ORDERED by the policy: inside each one the
        preferred tier is picked first.

        Priority:
        1. Archive: Processed videos -> archive to NAS (finish what's done)
        2. Intake: DLC-complete videos on NAS -> copy to local Processing/
        3. Pipeline: Videos in Processing/ that need seg/reach/outcomes
        4. Reprocess: videos the staleness scanner marked outdated
        """
        priority_animal = self._get_priority_animal()
        # A video a pipeline lane holds is in no pool below: no two lanes ever
        # hold one video (lanes.py). Empty, so every pool is as it always was,
        # when the drain runs one item at a time (watcher.pipeline_lanes 1).
        held = self._held_by_lanes()

        # Priority 1: Archive - move processed videos to NAS, before taking on
        # new work. WHY: archive below pipeline, with intake keeping
        # the pipeline pool topped up, would pile completed results up locally and
        # never reach the NAS (or the database that pulls from it) until the
        # staged supply ran dry -- days, during a backlog. Archiving is quick
        # file moves; doing it first keeps results flowing without measurably
        # starving the pipeline. Same finish-what's-done ordering the DLC-node
        # orchestrator has always used.
        #
        # DRAIN, so never gated: filing a finished video is not analysis. The
        # result has already been produced; refusing to file it strands it on
        # local disk, holds a row in a working state, and keeps the result off
        # the NAS and out of every downstream pull. Ordering still applies --
        # the preferred tier is filed first.
        videos = [v for v in self.db.get_videos_in_state('processed')
                  if not self._archive_backoff_active(v['video_id'])
                  and v['video_id'] not in held]
        pick = self._pick_from_pool(videos, priority_animal, 'animal_id',
                                    randomize=False)
        if pick is not None:
            return {
                'type': 'archive',
                'id': pick['video_id'],
                'data': pick
            }

        # Priority 1b: Retry -- a video that FAILED on this node, later.
        # DRAIN, so never gated: its files are already on this disk. WHY it
        # sits BEFORE intake: intake refills the local pool to its cap every
        # cycle and the pipeline bucket drains it, so a bucket placed after
        # them is reached only in a cycle where both come back empty -- which
        # does happen between intakes (the first two retries ran within six
        # minutes of the restart, from that position), but depends on the
        # supply, not on the video's own wait being over. A due retry is rare
        # (one per video per hour, three at most) and costs intake one cycle.
        # WHY this bucket exists (an algorithm crash: fail it, then do it again
        # another time): a crash in segmentation, reach or
        # outcome detection marked the video 'failed' and nothing ever looked
        # at that state again, so a transient fault -- e.g. "[WinError 5]
        # Access is denied" on a temp file the step had just written -- held a video for ever until a
        # person ran mousereach-watch-reprocess. A failed video is retried
        # once its wait is over and while it has retries left
        # (_failed_retry_due); after that it stays failed and is listed by
        # mousereach-watch-status, where a person can see it.
        failed = [v for v in self.db.get_videos_in_state('failed')
                  if v['video_id'] not in held]
        # A filed video's re-run that has failed for good goes back to
        # 'archived' (_restore_filed_after_failed_rerun says why).
        for v in [v for v in failed if self._filed_rerun_gave_up(v)]:
            self._restore_filed_after_failed_rerun(
                v['video_id'], f"gave up after {int(v.get('error_count') or 0)} "
                               f"attempt(s); last error: {v.get('error_message') or '?'}")
            failed = [f for f in failed if f['video_id'] != v['video_id']]
        due = [v for v in failed if self._failed_retry_due(v)]
        if due:
            pick = self._pick_from_pool(due, priority_animal, 'animal_id')
            if pick is not None:
                vid = pick['video_id']
                attempt = int(pick.get('error_count') or 0) + 1
                note = (f"retrying after a failure (attempt {attempt} of "
                        f"{self._max_retries()}); last error: "
                        f"{pick.get('error_message') or '?'}")
                # The row stays 'failed' until the item really starts
                # (_start_picked_item). WHY: the stop flag and the pause are
                # asked once more AFTER the pick, and an item not started
                # then must stay as it was; set to 'processing' here, a
                # retry picked just before a stop held an intake slot until
                # the next start.
                return {
                    'type': 'pipeline',
                    'id': vid,
                    'data': dict(pick, state='processing'),
                    'retry_note': note,
                }

        # Priority 2: Intake - videos discovered in staging, not yet copied locally
        # ADMIT: this is the door that puts a new video on this node's disk and
        # spends a slot of max_local_pending. It is the one that must wait.
        # A video another node holds (see _claim_video) is left out until it is
        # asked about again, so the next one in the work order is taken in.
        videos = [v for v in self.db.get_videos_in_state('dlc_complete')
                  if not self._held_elsewhere_active(v['video_id'])
                  and v['video_id'] not in held]
        if videos and self._may_take_new_work():
            # The limit counts only what intake itself put here
            # (_counts_against_intake says which rows those are).
            processing_count = sum(
                1 for v in self.db.get_videos_in_state('processing')
                if self._counts_against_intake(v))
            if processing_count >= self.config.max_local_pending:
                # The normal state, not a fault: the node holds only what it is
                # about to start (config.max_local_pending), so the pipeline runs
                # next. Logged at DEBUG -- a WARNING telling a
                # person to act would fire every cycle with a small buffer.
                if not admit_deferred:
                    logger.debug(
                        f"{processing_count} video(s) already waiting here for the "
                        f"pipeline (limit {self.config.max_local_pending}); taking "
                        f"in no more until one is done")
            else:
                pick = self._pick_from_pool(videos, priority_animal, 'animal_id',
                                            allow_deferred=admit_deferred,
                                            randomize=False)
                if pick is not None:
                    return {
                        'type': 'intake',
                        'id': pick['video_id'],
                        'data': pick
                    }

        # Priority 3: Pipeline - run seg/reach/outcomes on locally staged videos
        # DRAIN, so never gated. The video is already on this disk and already
        # counted against the cap; finishing it is what frees the slot. This is
        # also what makes a deadlock guard unnecessary: a local pool full of
        # deferred videos drains itself on the very first pass, so intake can
        # never be blocked by work that has no way out.
        # A video held for its hand scores is skipped until the scores file
        # changes (_waiting_for_hand_scores): running it again could only hold
        # it again, and it would take the pipeline step every cycle.
        videos = [v for v in self.db.get_videos_in_state('processing')
                  if not self._waiting_for_hand_scores(v['video_id'])
                  and not self._route_refused_waiting(v['video_id'])
                  and v['video_id'] not in held]
        if videos:
            pick = self._pick_from_pool(videos, priority_animal, 'animal_id')
            if pick is not None:
                return {
                    'type': 'pipeline',
                    'id': pick['video_id'],
                    'data': pick
                }

        # Priority 4: Reprocess outdated videos
        outdated = [v for v in self.db.get_videos_in_state('outdated')
                    if v['video_id'] not in held]
        if outdated:
            # 'full' means the video needs a genuinely NEW pose, which this node
            # cannot make -- it has no CUDA. It must not be pushed into
            # 'dlc_queued' here, which goes nowhere useful: this node's work
            # loop never selects dlc_queued, a GPU node's DLC_Queue is a LOCAL
            # folder it cannot see, and the only thing that crossed machines was
            # the state itself, through the shared database -- where cross-node
            # recovery turned it into a pathless row on the GPU node that
            # crashed on Path(None) and came back every cycle.
            #
            # So the row stays 'outdated' here and the ASK travels over shared
            # storage instead: one request file per video in the Repose_Queue
            # folder, which any GPU node's watcher pulls from (watcher/repose.py).
            # When the new pose comes back through Processing/Posed,
            # _scan_phase adopts it: the row's scope narrows to 'segmentation'
            # and it drains through the 'actionable' branch below.
            # The scanner has already been taught not to call a video DLC-stale
            # when the declared pose is sitting in the archive, so this pool is
            # small, and nothing in it blocks the videos that CAN be re-run here.
            needs_pose = [v for v in outdated
                          if (v.get('reprocess_scope') or '') == 'full']
            # A re-run that could not start waits its hour before the next
            # try (_rerun_could_not_start).
            actionable = [v for v in outdated
                          if (v.get('reprocess_scope') or '') != 'full'
                          and self._rerun_start_wait_over(v)]

            if needs_pose and not getattr(self, '_logged_repose_hold', False):
                self._logged_repose_hold = True
                logger.info(
                    "%d outdated video(s) need a new DLC pose and wait here for one: "
                    "%s%s. Re-pose requests for them are published to the shared "
                    "Repose_Queue after each version scan; a GPU node's watcher "
                    "picks them up, and the new pose is adopted from staging.",
                    len(needs_pose),
                    ', '.join(v['video_id'] for v in needs_pose[:5]),
                    '' if len(needs_pose) <= 5 else ' and %d more' % (len(needs_pose) - 5))

            if (actionable and self._may_take_new_work()
                    and self._archive_reachable()):
                # post_dlc: re-run seg/reach/outcomes from existing DLC output
                # ADMIT: reprocessing pulls a finished video back onto this
                # node and re-opens work that was already done. It waits.
                pick = self._pick_from_pool(actionable, priority_animal, 'animal_id',
                                            allow_deferred=admit_deferred)
                if pick is not None:
                    return {
                        'type': 'reprocess',
                        'id': pick['video_id'],
                        'data': pick
                    }

        return None

    def _may_take_new_work(self) -> bool:
        """False on a single machine while there is something to pose, or
        until the posing half has looked again after a batch
        (watcher/pose_first.py). True everywhere else."""
        return self.pose_first is None or self.pose_first.room() > 0

    def _start_picked_item(self, work: dict) -> None:
        """A failed video's retry (picked with a 'retry_note') becomes
        'processing' now, as it starts, with a 'retry' row in the processing
        log; the note is taken off the item, so a second call does nothing.
        Any other item: nothing. Raises what the database write raises."""
        note = work.pop('retry_note', None)
        if not note:
            return
        vid = work['id']
        self.db.update_state(vid, 'processing')
        self.db.log_step(vid, 'retry', 'started', message=note)
        logger.info(f"{vid}: {note}")

    def _counts_against_intake(self, row: dict) -> bool:
        """Whether a 'processing' row uses up a slot of watcher.max_local_pending.

        The limit is intake's own: how many newly posed videos intake may copy
        here ahead of the pipeline. So it counts the videos intake brought in
        and that wait for the pipeline, and nothing else:

          * a video held for its hand scores (_held_for_hand_scores) or whose
            route into a review queue was refused (_held_for_refused_route) is
            analysed already and waits for something other than the pipeline;
          * a video taken back from a review queue or ordered re-run from a
            step (its row has a resume_stage: review_return and
            mousereach-rerun-from-segmentation write one) came in through the
            review return or a person's command, not through intake;
          * a re-run of a filed video (its row has a reprocess_scope) came in
            through the re-run step, not through intake.

        WHY: these rows filled the two slots as completely as new recordings
        would, so a batch of ordered re-runs or finished reviews held every
        new recording back at the gate until the batch was done, whatever the
        lab's priority order said (the order ranks only rows already in the
        pipeline pool). Left out of the count, new recordings are taken in
        beside them and the priority order decides which runs first. On a
        node with none of these rows the count is exactly what it was."""
        vid = row['video_id']
        if self._held_for_hand_scores(vid) or self._held_for_refused_route(vid):
            return False
        if row.get('resume_stage') or row.get('reprocess_scope'):
            return False
        return True

    def _max_retries(self) -> int:
        return int(getattr(self.config, 'max_retries', 3) or 3)

    def _failed_retry_due(self, row: dict, now: Optional[datetime] = None) -> bool:
        """Whether a 'failed' row should be run again now.

        True when all of these hold:
          * it has a retry left: error_count < watcher.max_retries (3 by default;
            mark_failed counts one per attempt, see _already_failed);
          * its wait is over (_failed_wait_over: RETRY_FAILED_AFTER_S after
            the first failure, growing after each later one);
          * its files are still here: the video and a pose this node can run
            (_runnable_here), so the retry is a real run and not a second
            failure for "DLC h5 not found".
        A failed row whose files are NOT here is taken in again from the
        posed folder instead (_failed_intake_due).

        Never raises: a row this cannot judge is not retried.
        """
        try:
            if int(row.get('error_count') or 0) >= self._max_retries():
                return False
            if not self._failed_wait_over(row, now):
                return False
            return self._runnable_here(row)
        except Exception:
            return False

    def _runnable_here(self, row: dict) -> bool:
        """The video and a pose this node can run are in its processing
        folder. Never raises."""
        try:
            vid = row['video_id']
            pdir = self.processing_dir
            if not pdir or not (Path(pdir) / f"{vid}.mp4").is_file():
                return False
            return resolve_pose_input(row.get('dlc_output_path'), vid, pdir) is not None
        except Exception:
            return False

    def _failed_intake_due(self, row: dict) -> bool:
        """Whether a 'failed' row should go back to intake ('dlc_complete')
        now. Asked by the posed-folder scan (state.discover_dlc_staged) only
        for a failed row whose video and pose ARE in the posed folder.

        True when all of these hold:
          * it has a retry left and its wait is over (as _failed_retry_due);
          * its files are NOT runnable here (_runnable_here): otherwise the
            failed-video retry runs it from the files it has;
          * it is a video's first pass: never filed (db.last_filed_at), not a
            filed video's re-run (reprocess_scope), not a return from review
            or an ordered re-run (resume_stage), not analysed already
            (processing_completed_at). WHY: those rows can carry a person's
            work in the processing folder or a run that is not intake's to
            restart; a fresh intake would start them over from the posed copy.
            Nor a row that was routed to a review queue in this round
            (held_at_step);
          * the shared drive does not say it is held or filed
            (locate.held_or_filed_on_share): no bundle of it in a review
            queue (or being routed into one), no filed manifest. WHY: a route
            into a queue that failed after its files had moved leaves the row
            'failed' with nothing here, and the posed copy stays while a
            video is held; taking it in again would analyse it a second time
            beside the bundle a person may be working in. The same question
            the scan asks before it registers a posed video it has no row for.

        WHY: a video that failed for a machine reason before or while it was
        taken in (its pose missing here, an error during intake) has no files
        on this disk, so the failed-video retry never picks it up and it stayed
        'failed' for good, although its posed copy was there the whole time.
        Never raises: a row this cannot judge stays as it is."""
        try:
            if row.get('state') != 'failed':
                return False
            if int(row.get('error_count') or 0) >= self._max_retries():
                return False
            if not self._failed_wait_over(row):
                return False
            if (last_filed_at(row) or row.get('reprocess_scope')
                    or row.get('resume_stage') or row.get('processing_completed_at')
                    or row.get('held_at_step')):
                return False
            if self._runnable_here(row):
                return False
            from mousereach.watcher.locate import held_or_filed_on_share
            verdict = held_or_filed_on_share(row['video_id'])
            if verdict:
                told = self.__dict__.setdefault('_failed_intake_held_told', set())
                if row['video_id'] not in told:      # once per run, not per scan
                    told.add(row['video_id'])
                    logger.info(f"{row['video_id']}: failed with no files here, but "
                                f"{verdict[1]}; not taken in again")
                return False
            return True
        except Exception:
            return False

    def _is_filed_rerun(self, row) -> bool:
        """A row whose current run is a re-run of a video whose FILED results
        still stand: it has been filed (db.last_filed_at) AND this video's filed
        features and processing manifest are in its filed folder now
        (_filed_results_present).

        WHY both, and why not the row's re-run scope: "has been filed" is
        db.last_filed_at (archived_at, or previously_filed_at once the row
        has left the filed state for this re-run), so on its own it means
        "was filed once", not "its filed results are in Analyzed now" -- mousereach-repose-videos moves the
        filed pose and every output computed from it into Analyzed/Archive/
        before the re-run, and such a video put back to 'archived' would read
        as filed with nothing filed. The scope is not a reliable sign either:
        a review return clears it, and a stale-outputs gate clears it, yet
        either run is still a re-run of a video whose filed results stand.
        Filed results on disk are the one fact that decides it."""
        if not row or not last_filed_at(row):
            return False
        return self._filed_results_present(row['video_id'])

    @staticmethod
    def _filed_results_present(video_id: str) -> bool:
        """True when this video's _features.json and _processing_manifest.json
        are both in its filed folder (archive.core.get_archive_destination).
        False when either is missing or the folder cannot be read -- a doubt
        never reads as filed. Never raises."""
        try:
            from mousereach.archive.core import get_archive_destination
            d = Path(get_archive_destination(video_id))
            return ((d / f"{video_id}_features.json").is_file()
                    and (d / f"{video_id}_processing_manifest.json").is_file())
        except Exception as e:
            logger.warning(f"{video_id}: could not check its filed results ({e}); "
                           f"treated as not filed")
            return False

    def _filed_rerun_gave_up(self, row) -> bool:
        """A failed re-run of a video whose filed results stand
        (_is_filed_rerun), with no retry left, or whose working files are
        gone so a retry could not run (it would wait for ever). The share is
        read only for such a row, and a row found not filed -- or holding a
        file a person made that has no other copy (_unfiled_person_files:
        cuts set by hand, ground truth, a deep-review clear marker, a
        review's answers) -- is remembered at its error count, so the same
        failed row is not re-read on every cycle. A row kept 'failed' for
        such a file gets one sentence added to its error_message naming the
        file, so a person reading the row sees why it was not put back to
        'archived'.

        "Working files gone" means ALL of: no video in the processing folder,
        the row's current_path is not a file, and its dlc_output_path is not
        a file. WHY all three: a review return runs a video whose mp4 or pose
        stayed where it was (outside the bundle), so a missing local mp4 alone
        does not mean the run's files are gone -- one passing failure of such
        a run would have put the video back to 'archived' at once and parked
        the answers the person had just given."""
        if not row or not last_filed_at(row):
            return False
        try:
            out = int(row.get('error_count') or 0) >= self._max_retries()
            if not out:
                out = not self._working_files_findable(row)
            if not out:
                return False
            seen = getattr(self, '_not_filed_seen', None)
            if seen is None:
                seen = self._not_filed_seen = {}
            count = int(row.get('error_count') or 0)
            if seen.get(row['video_id']) == count:
                return False
            if not self._is_filed_rerun(row):
                seen[row['video_id']] = count
                return False
            kept = self._unfiled_person_files(row['video_id'])
            if not kept:
                return True
            seen[row['video_id']] = count
            self._note_person_files_kept(row, kept)
            return False
        except Exception:
            return False

    def _working_files_findable(self, row) -> bool:
        """Whether anything a retry could run on is still where the row or
        the processing folder says: the video in the processing folder, or
        the row's current_path, or its dlc_output_path. Never raises."""
        try:
            pdir = self.processing_dir
            if pdir and (Path(pdir) / f"{row['video_id']}.mp4").is_file():
                return True
            for key in ('current_path', 'dlc_output_path'):
                raw = row.get(key)
                if raw and Path(raw).is_file():
                    return True
        except Exception:
            pass
        return False

    def _unfiled_cuts_of_a_person(self, video_id: str) -> Optional[Path]:
        """The segments file in the processing folder when it holds a PERSON'S
        cuts (made or confirmed by a person: cuts_taken_as_made) that are not the cuts in the video's
        filed folder; else None. Never raises (a doubt about a file that
        says 'human' counts as not filed).

        WHY: a person's re-cut, made in deep review, exists in one place
        only until the video is filed again -- the processing folder (the
        review file has a durable copy, the cuts have none). Putting the row
        back to 'archived' sets the working files aside, and a later re-run
        copies the OLD cuts down from the filed folder, so the re-cut would
        silently never be applied. A failed run that carries one therefore
        stays 'failed', with its files where they are, for a person."""
        try:
            pdir = self.processing_dir
            if not pdir:
                return None
            local = Path(pdir) / f"{video_id}_segments.json"
            if not local.is_file():
                return None
            doc = json.loads(local.read_text(encoding="utf-8"))
            from mousereach.review.causal_review_io import cuts_taken_as_made
            if not isinstance(doc, dict) or not cuts_taken_as_made(doc):
                return None
        except Exception:
            return None
        try:
            from mousereach.archive.core import get_archive_destination
            filed = Path(get_archive_destination(video_id)) / local.name
            if filed.is_file() and json.loads(filed.read_text(encoding="utf-8")) == doc:
                return None
        except Exception:
            pass
        return local

    @staticmethod
    def _same_content(a: Path, b: Path) -> bool:
        """Whether two files hold the same thing: the same bytes, or the same
        JSON document. False when either cannot be read."""
        try:
            raw_a, raw_b = Path(a).read_bytes(), Path(b).read_bytes()
            if raw_a == raw_b:
                return True
            return json.loads(raw_a.decode("utf-8")) == json.loads(raw_b.decode("utf-8"))
        except Exception:
            return False

    def _unfiled_person_files(self, video_id: str) -> list:
        """The files in the processing folder that a PERSON made for this
        video and that have no identical copy where a later re-run would
        find it; [] when there is none. Never raises: a file this cannot
        judge counts as having no other copy.

        Made by a person (the list a review queue uses to tell that a person
        touched a bundle, review_return._PERSON_FILE_SUFFIXES, plus cuts):
          * <video>_segments.json holding a person's cuts
            (_unfiled_cuts_of_a_person);
          * ground truth -- any of the video's files with 'ground_truth' in
            its name;
          * the deep-review clear marker, <video>_deep_review_cleared.json;
          * a review's answers, <video>_causal_review.json.
        "An identical copy" is the same-named file in the video's filed
        folder with the same content or, for a review's answers, the copy in
        the durable review store with the same content.

        WHY: each of these reaches the processing folder from a review
        queue, and until the video is filed again that can be its only copy
        -- ground truth and the clear marker have no second store at all,
        and a review's durable copy is missing when no durable store is
        configured or the copy failed (review_return._ensure_durable_review
        only logs that). Putting a failed re-run's row back to 'archived'
        moves every '<video>_*' file into a folder named for finished videos,
        which operators clear, and a later re-run copies down from the filed
        folder only -- so the person's work would silently never be applied
        and could then be deleted. A failed run that carries one stays
        'failed', with its files where they are, for a person."""
        out = []
        cuts = self._unfiled_cuts_of_a_person(video_id)
        if cuts is not None:
            out.append(cuts)
        try:
            from mousereach.watcher.review_return import _PERSON_FILE_SUFFIXES
            folder = Path(self.processing_dir)
            names = [n for n in self._working_file_names(video_id)
                     if n.endswith(_PERSON_FILE_SUFFIXES) or "ground_truth" in n]
        except Exception:
            return out
        if not names:
            return out
        try:
            from mousereach.archive.core import get_archive_destination
            filed = Path(get_archive_destination(video_id))
        except Exception:
            filed = None
        for name in names:
            local = folder / name
            copies = [] if filed is None else [filed / name]
            if name == f"{video_id}_causal_review.json":
                try:
                    from mousereach.review.causal_review_io import durable_review_path
                    durable = durable_review_path(video_id)
                    if durable is not None:
                        copies.append(Path(durable))
                except Exception:
                    pass
            if not any(self._same_content(local, c) for c in copies):
                out.append(local)
        return out

    @staticmethod
    def _person_files_kept_note(kept) -> str:
        """The sentence put on a row that stays 'failed' because of
        _unfiled_person_files."""
        return ("left as failed, files in place: "
                + ", ".join(sorted(p.name for p in kept))
                + " in the processing folder was made by a person and has no "
                  "other copy")

    def _note_person_files_kept(self, row, kept) -> None:
        """Say on the row, once, why a failed re-run of a filed video was not
        put back to 'archived' (_filed_rerun_gave_up). Never raises."""
        try:
            message = row.get('error_message') or ''
            if "left as failed, files in place" in message:
                return
            note = self._person_files_kept_note(kept)
            self.db.set_fields(row['video_id'],
                               error_message=f"{message} -- {note}" if message else note)
            logger.error(f"{row['video_id']}: its re-run failed for good; {note}")
        except Exception as e:
            logger.warning(f"{row.get('video_id')}: could not note why it stays "
                           f"failed ({e})")

    def _restore_filed_after_failed_rerun(self, video_id: str, why: str) -> None:
        """A re-run of a filed video failed for good -- out of retries, or it
        could not start on its last try (_rerun_could_not_start): put the row
        back to 'archived', not 'failed'. Never raises.

        WHY: filed means done. The filed results in Analyzed are untouched by a
        re-run that failed -- they are still what the database pulls -- but the
        row said 'failed', every status view showed the video as failed, and
        the version scan (which walks only 'archived' rows) never looked at it
        again, so no later declaration change or review could bring it current.

        What is done:
          * the row goes back to 'archived', with the filing time it had (db.last_filed_at: when it
            was filed), with error_message
            "<FAILED_RERUN_PREFIX>: <why>" -- kept across restarts
            (clear_errors_on_archived), cleared when the video is filed again;
          * error_count back to 0, so the next re-run offered has its retries
            (the history is in processing_log);
          * the fingerprint of what the re-run was attempted against
            (reprocessor.failed_rerun_stamp: the declared versions, its saved
            review, its filed ground truth) in pipeline_versions_hash, so the
            version scan does not offer the same failing re-run again until
            one of them changes;
          * a 'reprocess' step logged 'failed' with the reason;
          * the working copies in this machine's processing folder are set
            aside (moved, never deleted) into
            <processing_root>/_finished_elsewhere/<date>/<folder>/, the same
            place the startup clean-up moves copies of finished videos, or a
            "<video>_again_<time>" sub-folder of it when the video was set
            aside there earlier the same day (_set_aside_destination); the
            error_message ends with that folder, so a person reading the row
            or the list below knows where the failed run's files went;
          * the list <NAS root>/attention/<host>_failed_reruns.json names the
            video for a person (watcher/attention.py).
        NOT done when the processing folder holds a file a person made that
        has no identical copy in the filed folder or the durable review
        store (_unfiled_person_files: cuts set by hand, ground truth, a
        deep-review clear marker, a review's answers): that row is marked
        'failed' and its files stay where they are -- 'archived' would set
        the only copy aside and let a later re-run go without it.
        The version scan offers the re-run again only when the declared
        versions change, or a review or ground truth is saved, since the
        failure (ReprocessingScanner.scan, 'failed_rerun_waiting'); a person
        can press Re-run at any time.

        Only for a video that has been filed (db.last_filed_at set) whose filed
        features and manifest are still in its filed folder (_is_filed_rerun)
        -- whichever run it was: the version scan's, a person's Re-run, a
        review return, or a run a stale-outputs gate sent back. Any other row
        is marked 'failed' with ``why``, as before: a video never filed, or
        one whose filed results mousereach-repose-videos has moved into
        Analyzed/Archive/, must never read as filed.

        A review return's answers are not lost by this. When the return's
        copy to the durable store (review_return._ensure_durable_review) is
        there and identical, the set-aside below moves only a duplicate, and
        the fingerprint includes that review, so a person's later change to
        it offers the re-run again. When that copy is missing or differs --
        no durable store configured, or the copy failed, which the return
        only logs -- the review in the processing folder is the only one and
        the row stays 'failed' with it in place (the NOT done case above)."""
        from mousereach.watcher.db import FAILED_RERUN_PREFIX
        try:
            row = self.db.get_video(video_id) or {}
        except Exception as e:
            row = {}
            logger.warning(f"{video_id}: could not read its row ({e})")
        kept = self._unfiled_person_files(video_id)
        if kept:
            # Only reached from a run that could not start (the gave-up check
            # leaves such a row 'failed' by itself and never calls this).
            try:
                self.db.mark_failed(
                    video_id, f"{why} -- {self._person_files_kept_note(kept)}")
            except Exception as e:
                logger.error(f"{video_id}: could not mark it failed ({e})")
            return
        if not self._is_filed_rerun(row):
            # Never filed (db.last_filed_at unset): a first pass that failed and had
            # Re-run pressed, or an 'unresolvable' row narrowed to 'outdated'.
            # Or filed once, but its filed results are no longer in its filed
            # folder (mousereach-repose-videos moved them into
            # Analyzed/Archive/). Either way nothing filed stands for it, so
            # 'archived' would read as "passed every check" for a video whose
            # checked results are not there. It fails as before, for a person.
            try:
                self.db.mark_failed(video_id, why)
            except Exception as e:
                logger.error(f"{video_id}: could not mark it failed ({e})")
            return
        try:
            from mousereach.watcher.reprocessor import failed_rerun_stamp_for
            stamp = failed_rerun_stamp_for(video_id)
        except Exception:
            stamp = None
        try:
            message = f"{FAILED_RERUN_PREFIX}: {why}"
            # Chosen before the row is written so the message names the
            # folder the files really go to (a second set-aside the same day
            # gets its own sub-folder, _set_aside_destination).
            aside = self._set_aside_destination(video_id)
            if aside is not None and self._working_file_names(video_id):
                message += f" (the failed run's working files were moved to {aside})"
            self.db.force_state(
                video_id, 'archived',
                reason="re-run of a filed video failed; its filed results stand",
                archived_at=last_filed_at(row),
                error_message=message, error_count=0,
                last_error_at=self.db._now(),
                pipeline_versions_hash=stamp,
                # A review return's resume point belongs to the run that
                # failed; the next re-run is started afresh by the scan or a
                # person, never from it.
                resume_stage=None, held_at_step=None)
            self.db.log_step(video_id, 'reprocess', 'failed', message=message)
            logger.error(f"{video_id}: {message} -- back to 'archived', filed results "
                         f"unchanged; listed for a person")
        except Exception as e:
            logger.error(f"{video_id}: could not put the row back to 'archived' after "
                         f"its re-run failed ({e}); it stays as it was")
            return
        self._set_aside_working_copies(video_id, target=aside)
        self._write_failed_rerun_attention()

    def _rerun_not_started_attempts(self, row) -> int:
        """How many tries in a row this 'outdated' row's re-run could not
        start: the N of "(attempt N)" in its RERUN_NOT_STARTED_PREFIX message,
        0 when the message is anything else. Kept in the message, not in
        error_count, because error_count is the pipeline's own retry count and
        a copy-down that never started the pipeline must not use those up."""
        from mousereach.watcher.db import RERUN_NOT_STARTED_PREFIX
        msg = (row or {}).get('error_message') or ''
        if not msg.startswith(RERUN_NOT_STARTED_PREFIX):
            return 0
        m = re.match(r"\s*\(attempt (\d+)\)", msg[len(RERUN_NOT_STARTED_PREFIX):])
        return int(m.group(1)) if m else 1

    def _rerun_start_wait_over(self, row, now: Optional[datetime] = None) -> bool:
        """Whether an 'outdated' row may be picked for its re-run now: always,
        unless its last try could not start, in which case it waits
        RETRY_FAILED_AFTER_S after that try (the same hour a failed video
        waits), so a lock that has not cleared is not hit again every cycle.
        Never raises: a row this cannot judge is picked."""
        try:
            if not self._rerun_not_started_attempts(row):
                return True
            last = row.get('last_error_at')
            if not last:
                return True
            when = datetime.fromisoformat(str(last))
            return ((now or datetime.now()) - when).total_seconds() >= self.RETRY_FAILED_AFTER_S
        except Exception:
            return True

    def _rerun_could_not_start(self, video_id: str, why: str,
                               copied_down=()) -> None:
        """A re-run (an 'outdated' row) could not start: its files could not
        be copied down, or no processing folder is configured. Never raises.

        The files THIS try copied down (``copied_down``: their names in the
        processing folder) are set aside first (_set_aside_working_copies:
        moved, never deleted). WHY: a partial working set left there was
        picked up by a retry and run on files that never all arrived.
        WHY only those, and never a file that was already in the processing
        folder: for a video that was never filed -- a failed first pass with
        Re-run pressed -- the processing folder holds the ONLY copies of its
        video, its pose, a person's cuts and its review file, and the row's
        paths point at them. Moving them aside left the next try with "no
        pose and no video found" for files that were sitting in a folder
        named for finished videos. A file that was copied down has its
        original where it came from, so moving the copy loses nothing. The
        message on the row names the folder the copies went to.

        Then the try is counted. While fewer than watcher.max_retries tries
        have failed in a row, the row STAYS 'outdated' -- it still owes its
        re-run -- with error_message "<RERUN_NOT_STARTED_PREFIX> (attempt N):
        <why>" and last_error_at now, and the work loop picks it again once
        RETRY_FAILED_AFTER_S has passed (_rerun_start_wait_over). WHY not at
        once to 'archived': a copy that fails is usually a file locked for a
        moment, and an 'archived' row carrying the failed-re-run fingerprint is
        not offered again until the declared versions change or a review or
        ground truth is saved -- one passing lock would have parked an owed
        re-run indefinitely. The count is kept in the message, not in
        error_count (the pipeline's own retries); a re-run that starts clears
        it.

        After the last try the re-run counts as failed for good:
        _restore_filed_after_failed_rerun puts a filed video back to 'archived'
        (fingerprinted and listed for a person) and marks any other row
        'failed' -- a never-filed video, or a filed one whose processing
        folder holds a person's file with no other copy
        (_unfiled_person_files) -- with the files it had before the re-run
        still in the processing folder."""
        from mousereach.watcher.db import RERUN_NOT_STARTED_PREFIX
        aside = self._set_aside_working_copies(video_id, only=set(copied_down or ()))
        if aside is not None:
            why = f"{why} (the files copied down for this try were moved to {aside})"
        try:
            row = self.db.get_video(video_id) or {}
        except Exception as e:
            row = {}
            logger.warning(f"{video_id}: could not read its row ({e})")
        attempt = self._rerun_not_started_attempts(row) + 1
        if attempt < self._max_retries():
            message = f"{RERUN_NOT_STARTED_PREFIX} (attempt {attempt}): {why}"
            try:
                self.db.set_fields(video_id, error_message=message,
                                   last_error_at=self.db._now())
                self.db.log_step(video_id, 'reprocess', 'failed', message=message)
                logger.warning(f"{video_id}: {message} -- tried again in "
                               f"{self.RETRY_FAILED_AFTER_S // 60} min")
                return
            except Exception as e:
                logger.error(f"{video_id}: could not record that its re-run could not "
                             f"start ({e})")
        self._restore_filed_after_failed_rerun(
            video_id, f"could not start after {attempt} attempt(s): {why}")

    def _set_aside_folder(self) -> Optional[Path]:
        """Where _set_aside_working_copies moves files today:
        <processing_root>/_finished_elsewhere/<date>/<folder>/. None when no
        processing folder or root is configured."""
        from datetime import date as _date
        folder = self.processing_dir
        root = Paths.PROCESSING_ROOT
        if not folder or not root:
            return None
        return (Path(root) / "_finished_elsewhere" / _date.today().isoformat()
                / Path(folder).name)

    def _working_file_names(self, video_id: str) -> list:
        """The names of this video's files in the processing folder (its
        video, its pose files, its '<video>_*' outputs). Never raises."""
        try:
            folder = self.processing_dir
            if not folder or not Path(folder).is_dir():
                return []
            return sorted(
                e.name for e in os.scandir(folder)
                if e.is_file() and (e.name == f"{video_id}.mp4"
                                    or e.name.startswith(video_id + "DLC")
                                    or e.name.startswith(video_id + "_")))
        except Exception:
            return []

    def _set_aside_destination(self, video_id: str, only=None) -> Optional[Path]:
        """The folder _set_aside_working_copies will move this video's files
        into: _set_aside_folder() when none of the files to move already has
        a namesake there, else a new sub-folder of it,
        "<video>_again_<HHMMSS_microseconds>". None when no processing folder
        or root is configured. Never raises.

        WHY a sub-folder and never the same name: the dated folder is per
        day, and a video can be set aside twice in one day (a copy-down that
        failed on two tries, then the run that failed for good). Moving the
        second set onto the first replaced the first set's files of the same
        name, so the files a person might need to look at from the earlier
        try were gone. Each set-aside keeps its own files."""
        try:
            base = self._set_aside_folder()
            if base is None:
                return None
            names = [n for n in self._working_file_names(video_id)
                     if only is None or n in only]
            if not any((base / n).exists() for n in names):
                return base
            while True:
                sub = base / f"{video_id}_again_{datetime.now():%H%M%S_%f}"
                if not sub.exists():
                    return sub
        except Exception as e:
            logger.warning(f"{video_id}: could not choose where to set its files aside ({e})")
            return None

    def _set_aside_working_copies(self, video_id: str, only=None,
                                  target: Optional[Path] = None) -> Optional[Path]:
        """Move this video's files out of the local processing folder into
        ``target`` (default _set_aside_destination(); never delete). With
        ``only`` (a set of file names), just those of its files. A file whose
        namesake is already in the target is left where it is, with a
        warning -- a set-aside never replaces a file set aside earlier.
        Returns the folder when at least one file moved, else None. Never
        raises."""
        moved = 0
        try:
            if target is None:
                target = self._set_aside_destination(video_id, only=only)
            if target is None:
                return None
            folder = self.processing_dir
            for n in self._working_file_names(video_id):
                if only is not None and n not in only:
                    continue
                if (target / n).exists():
                    logger.warning(f"{video_id}: {n} not set aside -- {target} already "
                                   f"holds a file of that name; left in the processing folder")
                    continue
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(Path(folder) / n), str(target / n))
                moved += 1
            if moved:
                logger.info(f"{video_id}: set aside {moved} working file(s) -> {target}")
        except Exception as e:
            logger.warning(f"{video_id}: could not set aside its working files ({e})")
        return target if moved else None

    def _write_failed_rerun_attention(self) -> None:
        """Rewrite this machine's list of filed videos whose re-run failed
        (watcher/attention.py), from the rows: 'archived' rows whose
        error_message starts with FAILED_RERUN_PREFIX. Never raises."""
        try:
            from mousereach.watcher.db import FAILED_RERUN_PREFIX
            from mousereach.watcher.attention import write_failed_reruns
            if not Paths.NAS_ROOT:
                return
            rows = [r for r in self.db.get_videos_in_state('archived')
                    if (r.get('error_message') or '').startswith(FAILED_RERUN_PREFIX)]
            write_failed_reruns(Paths.NAS_ROOT, self.hostname, rows)
        except Exception as e:
            logger.debug(f"could not rewrite the failed re-runs list: {e}")

    # =========================================================================
    # DISPATCH
    # =========================================================================

    def _dispatch_work(self, work: dict):
        """Route work to appropriate handler."""
        work_type = work['type']
        work_id = work['id']

        try:
            ok = None
            if work_type == 'intake':
                ok = self._intake_from_staging(work)
            elif work_type == 'pipeline':
                ok = self._run_pipeline(work)
            elif work_type == 'archive':
                ok = self._archive_to_nas(work)
            elif work_type == 'reprocess':
                ok = self._reprocess_video(work)
            else:
                # A row producing unrecognised work would be re-selected
                # forever; fail it so the loop cannot spin on it.
                logger.warning(f"Unknown work type: {work_type} -- marking {work_id} failed")
                self.db.mark_failed(work_id, f"unknown work type: {work_type}")
                return False
            # A handler that explicitly declined (returned False) did no
            # work; the main loop must sleep, not spin (legacy handlers
            # returning None count as progress).
            return ok is not False

        except Exception as e:
            if self._outage_error(e):
                raise              # _dispatch_guarded puts it back; not a failure
            error_msg = f"{work_type} failed: {str(e)}"
            logger.error(f"Work item {work_id} failed: {e}", exc_info=True)
            if not self._already_failed(work_id):
                self.db.mark_failed(work_id, error_msg)
            return False

    # =========================================================================
    # REPROCESS: Re-run pipeline on outdated archived videos
    # =========================================================================

    def _archive_reachable(self) -> bool:
        """Whether the Analyzed archive can be seen right now. Logged once when
        it goes and once when it is back, not every cycle.

        WHY: re-running an outdated video starts from its archived results. When
        the shared drive dropped, the re-run step marked each
        outdated video FAILED, about one a second -- infrastructure
        failures recorded as if they were the videos' fault, the class of error
        a failed state must never mean. With the archive out of reach, nothing
        is offered for re-running; the videos keep their state and the work
        resumes when the archive is back.
        """
        root = Paths.ANALYZED_OUTPUT
        try:
            ok = bool(root) and Path(root).is_dir()
        except OSError:
            ok = False
        was = getattr(self, "_archive_was_reachable", True)
        if ok != was:
            if ok:
                logger.info("Archive reachable again (%s); re-running outdated videos resumes", root)
            else:
                logger.warning("Archive not reachable (%s); outdated videos wait, nothing is "
                               "marked failed", root or "not configured")
            self._archive_was_reachable = ok
        return ok

    def _no_pose_for_reprocess(self, video_id: str) -> str:
        """An outdated video has no pose anywhere this node looks. Decide what
        that means instead of failing the video; returns what was done.

          * its review bundle, pose inside, sits in a review queue: the video
            is held for a person, so take that queue's state (a leftover kept
            for a person is not a bundle -- review_routing.is_queue_bundle);
          * its video is in Analyzed: it needs a NEW pose -- mark it so
            (reprocess_scope 'full'); the version scan then asks the GPU nodes
            for one over the shared Repose_Queue (watcher/repose.py), and the
            pose that comes back is adopted from staging;
          * neither: nothing here can produce a pose, so the video is marked
            failed, saying plainly that its video is missing too.

        WHY: this must not mark the video failed outright. When a
        bench-disagreement router has moved videos' bundles -- pose
        included -- into triage while their rows still said 'archived'; the
        version scan saw empty results, marked them outdated, and this step
        failed them. A missing pose is a pose to make or a file to follow, not
        a scientific outcome.
        """
        # Deep review first: it supersedes triage (review_routing.py).
        from mousereach.watcher.review_routing import is_queue_bundle
        for qdir, qstate in ((Paths.DEEP_REVIEW, 'deep_review'),
                             (Paths.TRIAGE_REVIEW, 'triage')):
            try:
                held = (bool(qdir) and is_queue_bundle(Path(qdir) / video_id)
                        and any((Path(qdir) / video_id).glob(f"{video_id}DLC*.h5")))
            except OSError:
                held = False
            if held:
                self.db.force_state(
                    video_id, qstate,
                    reason=f"re-run found no pose outside its review bundle, which "
                           f"is in the {qstate} queue with its pose: held for a person")
                logger.warning(f"{video_id}: re-run found its pose only in its "
                               f"{qstate} bundle; state set to '{qstate}'")
                return qstate
        from mousereach.watcher import repose
        if repose.archived_video(video_id) is not None:
            self.db.set_fields(video_id, reprocess_scope='full')
            self.db.log_step(video_id, 'reprocess', 'skipped',
                             message="no pose found; a new pose will be requested "
                                     "from the GPU nodes")
            logger.warning(f"{video_id}: no pose found anywhere for its re-run; marked "
                           f"as needing a new pose -- the next version scan asks a "
                           f"GPU node for one")
            return 'needs_pose'
        self.db.mark_failed(
            video_id, "re-run impossible: no pose and no video found (Analyzed, "
                      "staging and the review queues were searched)")
        return 'failed'

    def _reprocess_video(self, work: dict):
        """Re-run seg/reach/outcomes on an outdated archived video.

        The video's archived files are still on NAS. We copy the DLC h5
        and video to local Processing/, re-run the pipeline, and re-archive.
        """
        video_id = work['id']
        video_data = work['data']

        # A publication lock -- this machine's row, or the lock record beside
        # the filed results written from any machine (pipeline/
        # publication_lock.py) -- means the filed results must stay as they
        # are: the re-run is not started and the row goes back to 'archived'
        # (a lock that cannot be checked counts as a lock). WHY here: rows
        # are marked 'outdated' by several writers (the version scan, the
        # dashboard's Re-run, the re-pose path); this is where every one of
        # them would start to replace the filed results.
        from mousereach.watcher.db import crystallized_refusal
        locked = crystallized_refusal(self.db, video_id, "re-run")
        if locked:
            logger.warning(f"{locked} Its 'outdated' mark is dropped.")
            try:
                self.db.update_state(video_id, 'archived', reprocess_scope=None,
                                     mark_reason=None)
            except Exception as e:
                logger.warning(f"{video_id}: could not put the locked row back to "
                               f"'archived' ({e}); it is not re-run either way")
            return

        logger.info(f"Reprocessing outdated video {video_id} (post-DLC)")

        # Find archived files on NAS
        archive_dir = Paths.ANALYZED_OUTPUT if Paths.ANALYZED_OUTPUT else None
        if not self._archive_reachable():
            # Declined, not failed: an unreachable archive is the drive's
            # problem, not the video's (see _archive_reachable).
            return

        # Which pose to re-run against. A pose the row already points at --
        # a freshly staged one from the declared model, adopted by the
        # re-pose round trip (watcher/repose.py) -- wins over anything in the
        # archive, then a declared-model pose in staging, and only then the
        # archive search.
        from mousereach.watcher import repose
        declared = repose.declared_scorer()
        h5_files = []
        recorded = video_data.get('dlc_output_path')
        if recorded and Path(recorded).is_file() and (
                not declared or repose.scorer_of(Path(recorded)) == declared):
            h5_files = [Path(recorded)]
        if not h5_files and self.staging_dir:
            staged = repose.declared_poses_in(self.staging_dir, declared).get(video_id)
            if staged is not None:
                h5_files = [staged]
        if not h5_files:
            h5_files = archived_pose_candidates(video_id, declared, archive_dir)
        if not h5_files:
            self._no_pose_for_reprocess(video_id)
            return

        source_h5 = select_pose_file(h5_files, expected_scorer=declared or None)

        # The pose file lives in its OWN per-model tree
        # (Analyzed/<project>/DLC Model 4/<cohort>), not beside the video's results
        # (Analyzed/<project>/<cohort>). Copying from the pose file's parent
        # therefore brought over three files and nothing else, with two
        # consequences that both looked like correct behaviour:
        #
        #   - no _segments.json arrived, so the stage-reuse checks further down
        #     ("only re-run from the earliest stale stage") could never find
        #     prior output. Every reprocess silently restarted from
        #     segmentation, recutting boundaries and re-deciding outcomes even
        #     when the only thing out of date was kinematics.
        #   - no mp4 arrived, so a video the review gate held was moved into the
        #     review queue with no video in it for the reviewer to open.
        #
        # get_archive_destination computes the results folder directly from the
        # video id, so this also avoids a second full-tree walk.
        from mousereach.archive.core import get_archive_destination
        source_dirs = {source_h5.parent}
        try:
            results_dir = get_archive_destination(video_id)
            if results_dir and Path(results_dir).is_dir():
                source_dirs.add(Path(results_dir))
        except Exception as e:
            logger.warning("%s: could not resolve the results folder (%s); "
                           "reprocessing from the pose folder alone", video_id, e)
        source_dir = source_h5.parent

        # Copy needed files to local Processing/
        if not self.processing_dir:
            # Cannot start: a configuration fault, not the video's. A filed
            # video is never left 'failed' (_restore_filed_after_failed_rerun).
            self._rerun_could_not_start(
                video_id, "PROCESSING path not configured")
            return

        self.processing_dir.mkdir(parents=True, exist_ok=True)

        # Copy DLC h5 and video
        all_files = _reprocess_copy_set(source_dirs, source_h5.parent, video_id)
        copy_failures = []
        # The files this try brought down from somewhere else. A source that
        # already IS the file in the processing folder (a never-filed video's
        # own working files) is not one of them: _rerun_could_not_start says
        # why the difference matters.
        copied_down = []
        for src_file in all_files:
            dest = self.processing_dir / src_file.name
            try:
                in_place = dest.exists() and Path(src_file).samefile(dest)
            except OSError:
                in_place = False
            if not safe_copy(src_file, dest, verify=True):
                copy_failures.append(src_file.name)
            elif not in_place:
                copied_down.append(dest.name)
        if copy_failures:
            # A partial working set must not reach the pipeline: a stale local
            # twin of a file that failed to copy would be silently reused by
            # the stage-reuse checks (a locked _reaches.json nearly caused
            # exactly that). Fail loudly instead; safe_copy has
            # already absorbed transient locks with retries.
            # Cannot start: the files this try copied down are set aside (a
            # file that was already in the processing folder stays) and the
            # copy-down is tried again later (_rerun_could_not_start). Marked
            # 'failed', the retry would run the pipeline on exactly the
            # partial set this guard is here to stop.
            self._rerun_could_not_start(
                video_id,
                "copying it down failed for: %s" % ", ".join(sorted(copy_failures)),
                copied_down=copied_down)
            return

        # Transition to processing state. Name the model explicitly: the copy
        # set above brings the previous generation's pose down beside the new
        # one, and select_pose_file's default is a cached reading of the
        # declaration -- on a daemon started before the model changed, that
        # cache chose the OLD pose and every re-run re-staled the video.
        local_h5 = select_pose_file(
            self.processing_dir.glob(f"{video_id}DLC*.h5"),
            expected_scorer=declared or None)
        # It started: a "could not start" message from an earlier try is over.
        from mousereach.watcher.db import RERUN_NOT_STARTED_PREFIX
        started = {}
        if (video_data.get('error_message') or '').startswith(RERUN_NOT_STARTED_PREFIX):
            started['error_message'] = None
        self.db.force_state(
            video_id, 'processing',
            reason="re-run: archived results copied down to bring it current",
            **started,
            dlc_output_path=str(local_h5) if local_h5 else '',
            current_path=str(self.processing_dir / f"{video_id}.mp4"),
            # Not a review return: a resume point left from an earlier round
            # must not decide where a retry of THIS run starts.
            resume_stage=None,
        )

        # Run the standard pipeline (seg/reach/outcomes) -- dependency-aware:
        # start from the earliest stale stage and reuse the current upstream outputs.
        start_stage = work.get('data', {}).get('reprocess_scope', 'segmentation')
        reprocess_work = {
            'type': 'pipeline',
            'id': video_id,
            'data': {
                'video_id': video_id,
                'dlc_output_path': str(local_h5) if local_h5 else '',
                'current_path': str(self.processing_dir / f"{video_id}.mp4"),
                'reprocess_start_stage': start_stage,
            }
        }
        self._run_pipeline(reprocess_work)

    # =========================================================================
    # DRY RUN
    # =========================================================================

    def dry_run(self):
        """Print the read-only preview (watcher/preview.py). WHY not a scan:
        the real scans register files and move
        videos between states -- a dry run that changes things."""
        from mousereach.watcher.preview import preview
        for line in preview(self.config, getattr(self.db, "db_path", None)):
            print(line)

    # =========================================================================
    # MULTI-NODE CLAIMING
    # =========================================================================

    # A posed video is claimed with a marker in Processing/Posed/.claims/,
    # created exclusively (watcher/claim_marker.py): when several nodes race
    # for one video, exactly one create succeeds. WHY: a marker
    # written, re-read after half a second and trusted leaves a window
    # in which two nodes can both believe they won, and one deleted after
    # 24 hours whatever its holder was doing lets a video one node had held for
    # a day, waiting in review, could be taken in by another. Same primitive
    # as the review queues' claims (review_return._claim_return).
    #
    # The holder keeps its claim for as long as the video's files are in the
    # posed folder: through analysis, review and failure alike, since the
    # posed copy stays there until the video is archived (intake copies and
    # leaves it). It lets go after archiving has removed that copy, or, at
    # its periodic sweep, once the files have gone some other way or the
    # video is waiting again; the same sweep claims any video it holds that
    # has no claim (_sweep_posed_claims). Another node's claim is broken only
    # when that node has stopped writing its status report
    # (claim_marker.GONE_AFTER_S, by the file server's clock).

    # How long a video held by another node stays out of this node's intake
    # choices before it is asked about again. WHY: the claim is only checked
    # when the video is picked, so without this a held video at the top of
    # the work order is picked, refused and picked again on every loop, and
    # nothing below it is ever taken in.
    _HELD_ELSEWHERE_RECHECK_S = 600
    # How often the posed claims are swept (_sweep_posed_claims). Each sweep
    # lists the claim folder and the posed folder once.
    _POSED_CLAIM_SWEEP_S = 600

    def _posed_claim_dir(self) -> Optional[Path]:
        return (self.staging_dir / ".claims") if self.staging_dir else None

    def _claim_video(self, video_id: str) -> bool:
        """Claim a posed video for this node. True when this node holds it.

        True also when this node already held it (a node that stopped between
        claiming and finishing must not lock itself out). False when another
        node holds it and is still running, or when no claim could be made
        (the claim folder cannot be created or written): acting without a
        claim is the double work the claim exists to stop, so the video waits.
        """
        claim_dir = self._posed_claim_dir()
        if claim_dir is None:
            return True   # no shared posed folder configured: nobody to share with
        if claim_marker.take(claim_dir, video_id, self.hostname):
            logger.debug(f"Claimed {video_id} for {self.hostname}")
            return True
        # Held by another node. If that node has stopped running, its claim is
        # broken and this node may take the video.
        status_dir = node_status.status_dir(Paths.NAS_ROOT)
        if video_id in claim_marker.sweep_gone(claim_dir, self.hostname, status_dir,
                                               holders=self._claim_holders()):
            return claim_marker.take(claim_dir, video_id, self.hostname)
        return False

    def _claim_holders(self) -> dict:
        """Who holds each posed claim, as last read, for claim_marker.sweep_gone
        (its ``holders``): a marker is read again only when its modified time
        or size changed. WHY: every sweep read every marker over the share --
        thousands of files, one per video waiting in review -- and that was
        most of the posed-claims step, a minute and more each time on a busy
        share, to learn holders that had not changed. Memory only."""
        holders = getattr(self, "_claim_holders_", None)
        if holders is None:
            holders = self._claim_holders_ = {}
        return holders

    def _release_claim(self, video_id: str):
        """Let go of this node's claim on a posed video. Another node's claim
        is never removed here."""
        claim_dir = self._posed_claim_dir()
        if claim_dir is not None:
            claim_marker.release(claim_dir, video_id, self.hostname)

    def _held_elsewhere_active(self, video_id: str) -> bool:
        until = getattr(self, "_held_elsewhere", {}).get(video_id)
        return until is not None and time.monotonic() < until

    def _note_held_elsewhere(self, video_id: str) -> None:
        if not hasattr(self, "_held_elsewhere"):
            self._held_elsewhere = {}
        self._held_elsewhere[video_id] = time.monotonic() + self._HELD_ELSEWHERE_RECHECK_S

    # The states in which this node has a posed video in hand: it took the
    # video in and has not given it back. While a video is in one of these its
    # posed copy is not waiting work -- it is this node's live copy or the
    # leftover of a filed video. 'dlc_complete' is waiting work, claimed only
    # by the intake that takes it; any other state is not this node's to hold.
    # 'triage' and 'deep_review' are NOT here: a video in a review queue is
    # claimed by no machine, so whichever one takes the finished review back
    # can run it. Intake does not take such a video in while its bundle is in
    # a queue (_held_in_review_queue_instead).
    _POSED_HELD_STATES = frozenset({
        'processing', 'processed', 'archiving', 'archived',
        'failed', 'outdated', 'crystallized'})

    def _sweep_posed_claims(self):
        """Make the posed claims match what this node holds, at most every
        _POSED_CLAIM_SWEEP_S. Returns ``(claimed, released)``.

        * Another node's claim is broken once that node has stopped writing
          its status report -- never for its age.
        * A video in the posed folder that this node has in hand (its row is
          in _POSED_HELD_STATES) is claimed if it is not claimed already.
          WHY: a marker deleted after 24 hours would leave
          most posed copies of videos in review with none, and to any node
          taking in posed videos they would look like waiting work.
        * This node lets go of its claim on a video that has left the posed
          folder (nothing remains for anyone to take) and on one that is
          waiting again (a lifted hold is put back as 'dlc_complete' for a
          fresh run, which any node may take).

        Only claims that may need letting go are read; a marker that already
        exists for a held video is not re-read, so a sweep reads few files.
        """
        claim_dir = self._posed_claim_dir()
        if claim_dir is None:
            return (0, 0)
        now = time.monotonic()
        last = getattr(self, "_posed_claim_swept", None)
        if last is not None and now - last < self._POSED_CLAIM_SWEEP_S:
            return (0, 0)
        self._posed_claim_swept = now

        status_dir = node_status.status_dir(Paths.NAS_ROOT)
        if claim_dir.is_dir():
            claim_marker.sweep_gone(claim_dir, self.hostname, status_dir,
                                    holders=self._claim_holders())

        suffix = ".claimed"
        try:
            keys = set()
            if claim_dir.is_dir():
                with os.scandir(claim_dir) as entries:
                    keys = {e.name[:-len(suffix)] for e in entries
                            if e.name.endswith(suffix)}
            # Names only: the posed folder holds thousands of entries, and
            # asking the share about each one is what made intake slow before
            # (_get_associated_files). Its subfolders start with a dot and can
            # never match a video id.
            with os.scandir(self.staging_dir) as entries:
                names = sorted(e.name for e in entries)
        except OSError as e:
            logger.debug(f"posed claim sweep skipped: {e}")
            return (0, 0)

        here = [n[:-4] for n in names if n.endswith(".mp4")]
        states = {vid: row[0] for vid, row in self.db.states_of(here).items()}

        # The first sweep after a start takes a claim for every posed video that
        # waits in a review queue (thousands): a stop is looked for between
        # two claims, never inside one. What is not reached is reached by the
        # sweep after the next start.
        claimed = 0
        for vid in here:
            if self._stop_requested():
                break
            if vid not in keys and states.get(vid) in self._POSED_HELD_STATES:
                if claim_marker.take(claim_dir, vid, self.hostname):
                    claimed += 1

        released = 0
        for key in keys:
            if self._stop_requested():
                break
            # Any file whose name starts with the video id is one of its
            # files (the video, its poses, their side files).
            i = bisect.bisect_left(names, key)
            gone = not (i < len(names) and names[i].startswith(key))
            waiting = not gone and key in states and \
                states[key] not in self._POSED_HELD_STATES
            if not (gone or waiting):
                continue
            if claim_marker.holds(claim_dir, key, self.hostname) and \
                    claim_marker.release(claim_dir, key, self.hostname):
                released += 1
        if claimed:
            logger.info(f"Claimed {claimed} posed video(s) this node has in hand "
                        f"(in review, failed or filed) that had no claim")
        if released:
            logger.info(f"Let go of {released} posed claim(s): the video has left "
                        f"the posed folder or is waiting again")
        return (claimed, released)

    # =========================================================================
    # INTAKE: Copy from NAS staging to local Processing/
    # =========================================================================

    def _held_in_review_queue_instead(self, video_id: str) -> bool:
        """For a 'dlc_complete' row about to be taken in: when the shared drive
        says the video's bundle is in a review queue (or being routed into
        one), record the row in that queue's state and take nothing in. True
        when the row was recorded so. Never raises (a doubt takes the video
        in, as before).

        WHY: the posed-folder scan asks this only for a video with NO row
        (state._held_or_filed_instead). A video that HAS a row reached
        'dlc_complete' without being asked -- a person's reset
        (mousereach-watch-reprocess --from-step dlc_complete), an intake parked
        for a missing file and brought back by the scan -- and was then
        analyzed again and routed at the queue folder that already held a
        person's bundle. A video is in one place at a time, and a bundle in a
        queue is that place.

        WHY only the queues and not "already filed": for a video that has a
        row, every writer of 'dlc_complete' on this server is either a request
        for a fresh run -- a lifted quality hold sent back to the posed folder
        (review_return._release_to_posed), or a person's reset -- or the
        continuation of a first intake that the posed-folder scan already
        asked about; a filed video's ordinary re-run comes through
        'outdated', never through here. Recording such a row 'archived' would silently drop the run
        that was asked for. A queue folder left for a person (it holds the
        left-over note) is not a hold (review_routing.is_queue_bundle), so the
        leftover of a lifted hold does not bounce the video back."""
        try:
            verdict = held_or_filed_on_share(video_id)
        except Exception as e:
            logger.debug(f"{video_id}: could not ask the review queues ({e})")
            return False
        if not verdict or verdict[0] not in ('triage', 'deep_review'):
            return False
        state, why = verdict
        try:
            self.db.force_state(
                video_id, state,
                reason=f"waiting in the posed folder for intake, but {why}; "
                       f"recorded as such rather than taken in")
            self.db.log_step(video_id, 'intake', 'skipped', message=why)
        except Exception as e:
            logger.warning(f"{video_id}: {why}, but the row could not be recorded "
                           f"so ({e}); not taken in this pass")
            self._note_held_elsewhere(video_id)
            return True
        logger.info(f"{video_id}: waiting for intake, but {why}; recorded as "
                    f"'{state}', not taken in")
        return True

    def _intake_from_staging(self, work: dict):
        """Copy DLC-complete video+h5 from NAS staging to local Processing/."""
        video_id = work['id']
        video_data = work['data']

        if not self.processing_dir:
            logger.error("PROCESSING path not configured")
            self.db.mark_failed(video_id, "PROCESSING path not configured")
            return

        # A video whose bundle sits in a review queue is held for a person:
        # record that instead of taking it in (_held_in_review_queue_instead).
        if self._held_in_review_queue_instead(video_id):
            return True

        # Multi-node claiming: ensure no other node is processing this video.
        # Declined, not done: returning False tells the loop no work happened
        # (returning None counts as progress, so a held video
        # would be re-picked at once, over and over), and the video stays out of
        # this node's picks for a while so the next one down gets taken in.
        if not self._claim_video(video_id):
            logger.debug(f"Skipping {video_id} - claimed by another node")
            self._note_held_elsewhere(video_id)
            return False

        logger.info(f"Intake {video_id} from staging to Processing/")

        self.db.log_step(video_id, 'intake', 'started')
        start_time = time.time()

        try:
            # Find all files in staging directory.
            #
            # Path(current_path or '').parent is not used, because for a
            # pathless row it is Path('.').parent -- the current working directory.
            # It exists, so the fallback below would never fire, and intake would go
            # looking for the video among whatever files happen to sit in the
            # directory the watcher was started from.
            staged = locate_video_file(
                video_id, raw=video_data.get('current_path'),
                extra_dirs=[self.staging_dir], search_archive=False)
            source_dir = staged.parent if staged is not None else self.staging_dir

            all_files = self._get_associated_files(source_dir, video_id)
            if not all_files:
                # NOT a failure. 'failed' is a scientific verdict about an animal's
                # data; a file this node cannot see is an infrastructure fact, and
                # conflating them burns the video's retry and parks it for good.
                # This is a real and ordinary race: a node stages a video's pose
                # files while another node is already looking for them, so the set
                # is briefly incomplete. Marked unresolvable, it costs no retry and
                # the intake scan drives it again once the files are all there.
                # (A video once sat 'failed' for days after a race of about one
                # minute, with its files present the whole time.)
                #
                # The reason starts with db.INTAKE_MISS_REASON: the posed-folder
                # scan (state.discover_dlc_staged) puts exactly such a row back
                # to 'dlc_complete' once the video and its pose are there. The
                # posed claim is let go at once, so another node may take it.
                self.db.mark_unresolvable(
                    video_id, f"{INTAKE_MISS_REASON} ({source_dir})")
                self.db.log_step(video_id, 'intake', 'skipped',
                                 message="files not all present yet")
                self._release_claim(video_id)
                return False

            self.processing_dir.mkdir(parents=True, exist_ok=True)

            # Copy files to local Processing/
            copied_files = []
            not_copied = []
            for file_path in all_files:
                dest_path = self.processing_dir / file_path.name
                if safe_copy(file_path, dest_path, verify=True):
                    copied_files.append(file_path.name)
                    logger.debug(f"Copied: {file_path.name}")
                else:
                    not_copied.append(file_path.name)
                    logger.warning(f"Failed to copy: {file_path.name}")

            # All or nothing -- including the case where NO file copied (a
            # full disk fails every copy): there is then nothing to remove,
            # and the row is parked and counted exactly as for one failed
            # file. (That case does not raise, which the handler below would turn
            # into 'failed' on the first attempt.) WHY all or nothing: a run
            # that went on without one of its files
            # -- the video most of all -- analysed the video with the outcome
            # detector's video checks silently off, routed review bundles a
            # person could not open, and after filing the clean-up deleted the
            # posed copy, so the video was in no place but its recording. The
            # copies made here are removed (the posed originals are untouched).
            # A copy that failed is an infrastructure fact (the share, a lock),
            # not a verdict on the video, so the row is NOT marked failed at
            # first: it is parked the way an intake that found the posed files
            # incomplete is (INTAKE_MISS_REASON), the posed claim is let go,
            # and the posed-folder scan puts it back in line for intake -- but
            # only after a wait (state.COPY_RETRY_WAIT_S), and each attempt is
            # counted (error_count, last_error_at). WHY the wait and the count:
            # the files ARE all in the posed folder, so without them every
            # pass would copy the whole video over the share and delete it
            # again, for ever (a full disk does not fix itself). After
            # watcher.max_retries attempts the row is marked 'failed' with what
            # to do: mousereach-watch-status lists it for a person, and the
            # failed-video retry does not pick it up (its files are not on
            # this disk), so nothing loops.
            if not_copied:
                for name in copied_files:
                    try:
                        (self.processing_dir / name).unlink()
                    except OSError:
                        pass
                attempt = int((self.db.get_video(video_id) or {}).get('error_count') or 0) + 1
                limit = self._max_retries()
                names = ', '.join(not_copied)
                if attempt >= limit:
                    why = (f"intake {INTAKE_COPY_FAILED} {names} on {attempt} attempt(s), "
                           f"nothing kept; no more automatic tries. Fix the cause "
                           f"(free disk space, the share, a file another program "
                           f"holds open), then run: mousereach-watch-reprocess "
                           f"--from-step dlc_complete {video_id}")
                    self.db.mark_failed(video_id, why)
                    self.db.log_step(video_id, 'intake', 'failed', message=why)
                else:
                    from mousereach.watcher.db import retry_wait_seconds
                    hours = retry_wait_seconds(
                        attempt, WatcherStateManager.COPY_RETRY_WAIT_S) / 3600.0
                    why = (f"{INTAKE_MISS_REASON} ({INTAKE_COPY_FAILED} {names}; "
                           f"intake stopped, nothing kept; attempt {attempt} of "
                           f"{limit}, tried again in about {hours:g} hour(s))")
                    self.db.mark_unresolvable(video_id, why)
                    self.db.set_fields(video_id, error_count=attempt,
                                       last_error_at=self.db._now())
                    self.db.log_step(video_id, 'intake', 'skipped', message=why)
                self._release_claim(video_id)
                logger.warning(f"{video_id}: {why}")
                return False

            duration = time.time() - start_time

            # Find local DLC h5 path. Name the model rather than relying on
            # select_pose_file's cached default: a re-posed video's older
            # pose can still be sitting in this folder from a previous run.
            from mousereach.watcher import repose
            local_h5 = select_pose_file(
                self.processing_dir.glob(f"{video_id}DLC*.h5"),
                expected_scorer=repose.declared_scorer() or None)
            local_mp4 = self.processing_dir / f"{video_id}.mp4"

            # Advance to processing state
            self.db.update_state(
                video_id, 'processing',
                dlc_output_path=str(local_h5) if local_h5 else video_data.get('dlc_output_path'),
                current_path=str(local_mp4)
            )
            self.db.log_step(
                video_id, 'intake', 'completed',
                message=f"Copied {len(copied_files)} files to Processing/",
                duration=duration
            )

            logger.info(f"Intake complete: {video_id} ({len(copied_files)} files, {duration:.1f}s)")

        except Exception as e:
            duration = time.time() - start_time
            self.db.mark_failed(video_id, str(e))
            self.db.log_step(video_id, 'intake', 'failed', message=str(e), duration=duration)
            raise

    # =========================================================================
    # PIPELINE: Run seg -> reach -> outcomes
    # =========================================================================

    def _filed_kinematics_only_run(self, video_id: str, video_data: dict) -> bool:
        """True when this run is a FILED video's kinematics-only re-run: the
        start stage handed in (or, with none, the one kept on the row --
        kept_rerun_start_stage, the same reading _run_pipeline does) is
        'kinematics', the video has been filed, and it is not a review
        return resuming. Never raises (False on any doubt: the run then goes
        on as an ordinary run with every check)."""
        try:
            row = self.db.get_video(video_id) or {}
            start = (video_data or {}).get("reprocess_start_stage")
            if start:
                return start == "kinematics" and bool(last_filed_at(row))
            held = self._held_for_hand_scores(video_id)
            restored = held and bool(
                (getattr(self, "_score_waits", {}).get(video_id) or {}).get("restored"))
            if row.get("resume_stage") and (not held or restored):
                return False            # a review return: every check runs
            return kept_rerun_start_stage(row, held_for_hand_scores=held) == "kinematics"
        except Exception as e:
            logger.debug(f"{video_id}: could not tell whether this is a kinematics-only "
                         f"re-run ({e})")
            return False

    def _filed_kinematics_refusal(self, video_id: str, dlc_path) -> Optional[str]:
        """Why a filed video's kinematics-only re-run cannot be done WITHOUT
        re-running an algorithm or asking for a new pose, or None when it can.

        FILED IS FINAL: the four algorithms are never
        re-run onto a filed video and nothing automatic reopens one; only its
        kinematics may be recalculated. So such a run needs, in the processing
        folder, the filed outputs it measures -- cuts, reaches and (Pillar
        trays) pellet outcomes -- and a usable pose. When one is missing or
        the pose is unusable, the run is not done and the filed results stand
        (the caller puts the row back to 'archived' with this reason,
        _restore_filed_after_failed_rerun); before this rule the missing
        output was recomputed (re-running an algorithm on a filed video) and
        an unusable old-model pose was sent for a new pose."""
        proc = Path(self.processing_dir)
        names = ["segments", "reaches"]
        if parse_tray_type(f"{video_id}.mp4").get("tray_type", "P") not in ("E", "F"):
            names.append("pellet_outcomes")
        missing = [f"{video_id}_{n}.json" for n in names
                   if not (proc / f"{video_id}_{n}.json").is_file()]
        if missing:
            return ("its filed " + ", ".join(missing) + " could not be found, and a "
                    "filed video's algorithms are never re-run to make it")
        try:
            from mousereach.pipeline.pose_check import check_pose
            usable, why = check_pose(dlc_path, video_id)
        except Exception as e:
            usable, why = None, str(e)
        if usable is False:
            return (f"its pose is unusable ({why}); a filed video is never sent for "
                    f"a new pose automatically")
        return None

    def _run_pipeline(self, work: dict):
        """Run segmentation, reach detection, and outcome detection on a video.

        After each step, runs triage to set validation_status in the output JSON.
        After all steps complete, generates a processing manifest with provenance.
        """
        from mousereach.segmentation.core.batch import process_single as seg_single, add_validation_status
        from mousereach.segmentation.core import batch as _seg_batch, engine as _seg_engine
        from mousereach.reach.core.batch import process_single as reach_single
        from mousereach.outcomes.core.batch import process_single as outcome_single
        from mousereach.assignment.run import assign_reaches_for_video
        from mousereach.pipeline.manifest import create_processing_manifest
        from mousereach.pipeline.triage import triage_video
        from mousereach.watcher.review_gate import (run_gate, route_deep_review,
                                                    DECISION_CLEAN, AlreadyInQueueError)

        video_id = work['id']
        video_data = work['data']
        # Running again: work, not a wait. True when a route refused after the
        # analysis left this video's stage outputs to reuse (_note_route_refused).
        reuse_after_refusal = self._forget_route_refusal(video_id)

        # dlc_output_path has bitten this pipeline twice, in opposite directions:
        # Path(None) raised and failed nearly every video on a GPU node, and the
        # `or ''` fix for it made Path('') -> Path('.'), which exists, so the
        # missing-pose guard would stop firing and videos would be routed to human
        # review with "[Errno 13] Permission denied: '.'". resolve_pose_input
        # returns a real file or None and never a placeholder path.
        dlc_path = resolve_pose_input(
            video_data.get('dlc_output_path'), video_id, self.processing_dir
        )
        if dlc_path is None:
            self.db.mark_failed(video_id, f"DLC h5 not found for {video_id}")
            return

        # Stage outputs land BESIDE the pose file, so a pose outside the local
        # processing dir scatters results into whatever tree holds it --
        # restored videos wrote into the archive's model folder exactly this
        # way and archived thin bundles (the staleness net caught them). Stage the pose locally first, always.
        if Path(dlc_path).parent != Path(self.processing_dir):
            local = Path(self.processing_dir) / Path(dlc_path).name
            if not local.exists():
                from mousereach.watcher.transfer import safe_copy
                if not safe_copy(Path(dlc_path), local, verify=True):
                    self.db.mark_failed(
                        video_id, f"could not stage pose locally from {dlc_path}")
                    return
            dlc_path = local

        logger.info(f"Running pipeline on {video_id}")
        # A filed video's kinematics-only re-run never recomputes an algorithm
        # and is never sent for a new pose (filed is final):
        # anything it would need for that ends the re-run and the filed
        # results stand (_filed_kinematics_refusal says what is checked).
        if self._filed_kinematics_only_run(video_id, video_data):
            why = self._filed_kinematics_refusal(video_id, dlc_path)
            if why:
                logger.warning(f"{video_id}: kinematics-only re-run of a filed video "
                               f"not done -- {why}; its filed results stand")
                self._restore_filed_after_failed_rerun(
                    video_id, f"kinematics-only re-run not done: {why}")
                return
        # The pose must be usable before any step runs on it; a pose that is
        # not goes for a new pose, never to a review queue.
        elif not self._pose_check_before_segmentation(video_id, dlc_path, video_data):
            return
        pipeline_start = time.time()

        # Dependency-aware reprocessing: reuse a stage's existing output when it is
        # current AND upstream of the earliest stale stage. Fresh videos have no
        # reprocess_start_stage -> index 0 -> every stage runs.
        # A run handed no start stage (the failed-video retry, a restart, the
        # pipeline bucket) reads it from the row instead: a filed video's
        # kinematics-only re-run keeps that scope through a retry or a restart
        # (kept_rerun_start_stage says when and why).
        #
        # A video a review queue returned resumes just after the step that sent
        # it (row's resume_stage, written by the return); every later step
        # runs, the quality triage and the hand-score comparison included
        # (watcher/resume_point.py: the rule, and the version and pose test an
        # earlier step's output must pass to be reused). _resumed holds where
        # such a run really starts; it is None for every other run.
        _start_stage = video_data.get("reprocess_start_stage")
        _resumed = None
        if not _start_stage:
            try:
                _row = self.db.get_video(video_id) or {}
            except Exception as e:
                logger.warning(f"{video_id}: could not read its row ({e}); "
                               f"running every stage")
                _row = {}
            _held = self._held_for_hand_scores(video_id)
            # A hold restored after a restart whose row still carries the
            # review return's resume_stage resumes through _resume_point,
            # exactly as before holds were restored. WHY: such a video carries
            # a person's answers, and _restored_hold_start re-cuts on any
            # segmenter version the running code does not make -- a re-cut,
            # after which an answer whose pellet is no longer the same
            # presentation is asked again. _resume_point keeps the cuts while
            # they pass the declared-version test.
            _restored_hold = _held and bool(
                (self._score_waits.get(video_id) or {}).get("restored"))
            if _row.get('resume_stage') and (not _held or _restored_hold):
                _resumed = self._resume_point(video_id, _row['resume_stage'], dlc_path)
            else:
                try:
                    _start_stage = kept_rerun_start_stage(_row, held_for_hand_scores=_held)
                except Exception as e:
                    logger.warning(f"{video_id}: could not read the row's re-run "
                                   f"scope ({e}); running every stage")
                    _start_stage = None
                if _start_stage:
                    logger.info(f"{video_id}: filed video's '{_start_stage}' re-run "
                                f"resumed from its row (retry or restart)")
        # 'checks' (a resumed run after every algorithm step) reuses what
        # 'kinematics' reuses; the difference is that a resumed run always runs
        # every check (see _reuses_analysis below).
        _STAGE_IDX = {"segmentation": 0, "reach": 1, "outcome": 2, "assignment": 3,
                      "kinematics": 4, "checks": 4}
        _start_idx = _STAGE_IDX.get(_resumed or _start_stage, 0)
        _seg_out = self.processing_dir / f"{video_id}_segments.json"
        _reach_out = self.processing_dir / f"{video_id}_reaches.json"
        _outcome_out = self.processing_dir / f"{video_id}_pellet_outcomes.json"
        # A step whose input was remade runs again: new cuts are never left
        # under reaches, outcomes or assignments made on other cuts (a missing
        # segments file is cut by the segmenter in use, which need not be the
        # one that made the outputs after it).
        _run_seg = _start_idx <= 0 or not _seg_out.exists()
        _run_reach = _run_seg or _start_idx <= 1 or not _reach_out.exists()
        _run_outcome = _run_reach or _start_idx <= 2 or not _outcome_out.exists()
        # Reach assignment is its own step: a run resumed AT it (a triage
        # return of a video held at assignment) recomputes it even though the
        # outcomes are reused.
        _run_assign = _run_outcome or _start_idx <= _STAGE_IDX["assignment"]
        # A video held for its hand scores (_hand_score_precheck) is analysed
        # already; it is picked again only because the scores file changed,
        # to be checked again -- so every stage output it has is reused.
        # A hold RESTORED after a watcher restart (_restore_score_waits) was
        # analysed by an earlier process, possibly by older code: its outputs
        # are reused only up to the first one that is not current
        # (_restored_hold_start); from there every step runs again.
        # The same for a video whose route was refused after the analysis
        # (_note_route_refused): it is picked again only to try the route
        # again, so every output it has is reused.
        _held_for_scores = self._held_for_hand_scores(video_id)
        if _held_for_scores or reuse_after_refusal:
            _hold_from = _STAGE_IDX["checks"]       # same process: reuse all it has
            if _resumed is not None:
                _hold_from = _STAGE_IDX[_resumed]   # a review return's own resume point
            elif _held_for_scores and (self._score_waits.get(video_id) or {}).get("restored"):
                _hold_from = _STAGE_IDX[self._restored_hold_start(video_id, dlc_path)]
            _run_seg = _hold_from <= 0 or not _seg_out.exists()
            _run_reach = _run_seg or _hold_from <= 1 or not _reach_out.exists()
            _run_outcome = _run_reach or _hold_from <= 2 or not _outcome_out.exists()
            # Its assignments too, unless an earlier output was remade.
            _run_assign = _run_outcome or _hold_from <= _STAGE_IDX["assignment"]
        # Which stages this run actually recomputes -- filled in below as each
        # one runs. Read by filed_rerun_reuses_analysis before the checks.
        _recomputed = []

        # THE RECORDING WINDOW. A recording machine does no work while it
        # records, so the same function that stops a crop or a pose part-way
        # (_recording_abort_reason) is asked between the steps here. A step in
        # hand finishes; the next is not started.
        def _stops_for_recording(point) -> bool:
            why = self._recording_abort_reason()
            if not why:
                return False
            self._leave_for_later(
                video_id, why, dlc_path, pipeline_start, _recomputed,
                _first_step_due(point, _run_seg, _run_reach, _run_outcome, _run_assign,
                                tray_has_outcomes=not is_outcome_free_tray(video_id)),
                kinematics_only=(_start_stage == 'kinematics' and not _recomputed))
            return True

        # A kept 'kinematics' scope is read back on the next pick
        # (kept_rerun_start_stage). Once this run recomputes any algorithm
        # output, that output exists on disk and a later pick would REUSE it
        # -- and, reading 'kinematics', skip the quality triage and the
        # hand-score comparison for an output no check ever judged (a watcher
        # restart while the video waits for its hand scores, or a failure
        # between the recompute and the checks). So the scope is narrowed,
        # BEFORE the stage runs, to that stage: the row still records a filed
        # video's re-run, but never again as a kinematics-only one.
        def _recompute(stage):
            if _start_stage == 'kinematics' and not _recomputed:
                narrowed = scope_for_recomputed([stage])
                try:
                    self.db.set_fields(video_id, reprocess_scope=narrowed)
                except Exception as e:
                    logger.warning(f"{video_id}: could not narrow the kept re-run "
                                   f"scope to '{narrowed}' ({e})")
            _recomputed.append(stage)

        if _stops_for_recording('segmentation'):
            return False
        # --- Step 1: Segmentation ---
        # The segmenter reads the video as well as the pose
        # (segmentation/core/engine.py): a Pillar tray's video is beside the
        # pose before the step starts, fetched as the outcome step fetches it;
        # a video this node has not got is 'unresolvable' (a file that is not
        # here), never a step that failed or a question for a person. Only
        # where a setting names the previous segmenter, which reads the pose
        # alone, is nothing fetched here.
        if _run_seg and not is_outcome_free_tray(video_id) and _seg_engine.uses_tray_chain(
                _seg_batch.algorithm_for(self.processing_dir, video_id)):
            why = self._video_beside_pose(video_id, video_data.get('current_path'), step='segmentation')
            if why:
                self._park_for_missing_video(video_id, why, 'segmentation')
                return
        self.db.log_step(video_id, 'segmentation', 'started')
        step_start = time.time()

        try:
            if _run_seg:
                _recompute('segmentation')
                seg_result = seg_single(dlc_path)
            else:
                logger.info(f"Reusing segmentation for {video_id} (dependency-aware reprocess)")
                seg_result = {'success': True, 'status': 'reused', 'n_boundaries': 0}
            seg_duration = time.time() - step_start

            if seg_result.get('success', False):
                self.db.log_step(
                    video_id, 'segmentation', 'completed',
                    message=f"status={seg_result.get('status')}, boundaries={seg_result.get('n_boundaries', 0)}",
                    duration=seg_duration
                )
                logger.info(f"Segmentation complete: {video_id} ({seg_duration:.1f}s)")
            else:
                error = seg_result.get('error', 'segmentation failed')
                self.db.log_step(video_id, 'segmentation', 'failed', message=error, duration=seg_duration)
                # Segmentation that COULD NOT RUN is an infrastructure failure, not
                # something to put in front of a reviewer -- see
                # segmentation_could_not_run().
                if segmentation_could_not_run(error, dlc_path, seg_result):
                    logger.error(
                        f"Segmentation could not run for {video_id} ({error}). "
                        f"Marking failed -- not routing to human review."
                    )
                    self.db.mark_failed(video_id, f"Segmentation could not run: {error}")
                    return
                # A real seg failure -> DEEP review, not a dead 'failed'. Over-long
                # recordings / uniform-fallback boundaries need manual re-seg with
                # the deep tools; move the whole bundle out of Processing so a
                # human can clear it and re-inject the video.
                try:
                    route_deep_review(
                        video_id, self.processing_dir,
                        f"segmentation_failed: {error}", db=self.db,
                        extra_sources=[self.processing_dir / f"{video_id}.mp4"],
                    )
                except AlreadyInQueueError as refused:
                    self._note_route_refused(video_id, refused)
                    return
                except Exception as route_err:
                    logger.warning(f"Deep-review routing failed for {video_id}: {route_err}")
                    self.db.mark_failed(video_id, f"Segmentation failed: {error}")
                return

        except Exception as e:
            seg_duration = time.time() - step_start
            self.db.log_step(video_id, 'segmentation', 'failed', message=str(e), duration=seg_duration)
            self.db.mark_failed(video_id, f"Segmentation error: {e}")
            raise

        # --- Step 2: Reach Detection ---
        if _stops_for_recording('reach'):
            return False
        seg_path = self.processing_dir / f"{video_id}_segments.json"
        if not seg_path.exists():
            self.db.mark_failed(video_id, "Segments file not created by segmentation")
            return

        self.db.log_step(video_id, 'reach_detection', 'started')
        step_start = time.time()

        try:
            if _run_reach:
                _recompute('reach')
                reach_result = reach_single(dlc_path, seg_path)
            else:
                logger.info(f"Reusing reach detection for {video_id} (dependency-aware reprocess)")
                reach_result = {'total_reaches': 0}
            reach_duration = time.time() - step_start

            self.db.log_step(
                video_id, 'reach_detection', 'completed',
                message=f"reaches={reach_result.get('total_reaches', 0)}",
                duration=reach_duration
            )
            logger.info(f"Reach detection complete: {video_id} ({reach_duration:.1f}s)")

        except Exception as e:
            reach_duration = time.time() - step_start
            self.db.log_step(video_id, 'reach_detection', 'failed', message=str(e), duration=reach_duration)
            self.db.mark_failed(video_id, f"Reach detection error: {e}")
            raise

        # --- Step 3: Outcome Detection (skip for E/F trays) ---
        tray_info = parse_tray_type(f"{video_id}.mp4")
        tray_type = tray_info.get('tray_type', 'P')
        skip_outcomes = tray_type in ('E', 'F')

        if _stops_for_recording('outcome'):
            return False
        if not skip_outcomes and _run_outcome:
            # The cascade's video checks (the CV-artifact gate, Stage 98) run
            # only with the video beside the pose; without it a displaced_sa
            # call is committed unchecked. So a Pillar tray's cascade never
            # runs without its video: it is fetched (copied, never moved) from
            # wherever this node has it, and a video this node does not have
            # at all is 'unresolvable' -- a file that is not here, not a
            # failure of the video (_video_beside_pose).
            why = self._video_beside_pose(video_id, video_data.get('current_path'))
            if why:
                self._park_for_missing_video(video_id, why, 'outcome_detection')
                return

        if not skip_outcomes:
            reach_path = self.processing_dir / f"{video_id}_reaches.json"

            self.db.log_step(video_id, 'outcome_detection', 'started')
            step_start = time.time()

            try:
                if _run_outcome:
                    _recompute('outcome')
                    outcome_result = outcome_single(dlc_path, seg_path, reach_path)
                else:
                    logger.info(f"Reusing outcomes for {video_id} (dependency-aware reprocess)")
                    outcome_result = {'n_segments': 0}
                outcome_duration = time.time() - step_start

                self.db.log_step(
                    video_id, 'outcome_detection', 'completed',
                    message=f"segments={outcome_result.get('n_segments', 0)}",
                    duration=outcome_duration
                )
                logger.info(f"Outcome detection complete: {video_id} ({outcome_duration:.1f}s)")

            except Exception as e:
                outcome_duration = time.time() - step_start
                self.db.log_step(video_id, 'outcome_detection', 'failed', message=str(e), duration=outcome_duration)
                self.db.mark_failed(video_id, f"Outcome detection error: {e}")
                raise
        else:
            logger.info(f"Skipping outcomes for {video_id} (tray type: {tray_type})")

        # --- Step 3.5: Reach Assignment (algo-4) -- causal-reach attribution ---
        # Runs BEFORE the gate: the gate treats a touched segment with no
        # committed causal reach as triaged, so the assignment must exist first.
        if _stops_for_recording('assignment'):
            return False
        if not skip_outcomes:
            self.db.log_step(video_id, 'assignment', 'started')
            step_start = time.time()
            try:
                if (_run_outcome or _run_assign
                        or not (self.processing_dir / f"{video_id}_reach_assignments.json").exists()):
                    _recompute('assignment')
                    if assign_reaches_for_video(self.processing_dir, video_id, dlc_path) is None:
                        raise RuntimeError("its inputs could not be read")
                else:
                    logger.info(f"Reusing assignment for {video_id} (dependency-aware reprocess)")
                self.db.log_step(video_id, 'assignment', 'completed',
                                 duration=time.time() - step_start)
            except Exception as e:
                # A failure holds the video for a person at this step
                # (_hold_for_failed_assignment says how).
                self._hold_for_failed_assignment(video_id, self.processing_dir, str(e))

        # --- Step 3.6: the added steps of the pellet outcome algorithm and the causal
        # reach assignment algorithm (mousereach/added_steps) ---
        # The last steps of the two algorithms: a frozen chain of checks that
        # decides pellets the steps above sent to a person. They run once per
        # outcomes file, only when a pellet is open, and write their calls as
        # algorithm output into the outcome and assignment files; on a pass that
        # reuses an outcomes file they only put the reaches they named back on
        # the assignments file the step above may just have written anew. When
        # they cannot run the video goes on exactly as without them. The
        # manifest, the quality check, the hand-score check and the gate below
        # read the files as they read any other.
        #
        # Just before them: the checkers' answers
        # (mousereach/checker_answers). A run marker left by an earlier order
        # still has its rows saved as triage answers, FIRST, so the added
        # steps see only the pellets still open. Otherwise this only puts the
        # reaches of answers written the old way back on an assignments file
        # written anew.
        if _stops_for_recording('checks'):
            return False
        if not skip_outcomes:
            self._checker_answers(video_id)
            self._added_steps(video_id, video_data.get('current_path'))

        # --- Provenance manifest (travels with the bundle if the video is held) ---
        pipeline_duration = time.time() - pipeline_start
        try:
            step_timestamps = {
                'pipeline_started_at': datetime.fromtimestamp(pipeline_start).isoformat(),
                'pipeline_completed_at': datetime.now().isoformat(),
            }
            manifest = create_processing_manifest(
                video_id=video_id,
                processing_dir=self.processing_dir,
                dlc_path=dlc_path,
                step_timestamps=step_timestamps,
            )
            logger.info(
                f"Manifest created: {video_id} "
                f"(DLC={manifest.get('dlc_model', {}).get('dlc_scorer', '?')})"
            )
        except Exception as e:
            self._set_aside_stale_manifest(self.processing_dir, video_id, e)

        # --- Filed video, only a downstream calculation changed ---
        # filed_rerun_reuses_analysis says when and why (only what changed is
        # recalculated, without re-running the four algorithm steps or
        # triage). Such a run skips the quality triage and the
        # hand-score comparison; the gate still runs and can only ask about a
        # segment no person has answered.
        try:
            _archived_at = last_filed_at(self.db.get_video(video_id) or {})
        except Exception as e:
            # Cannot tell whether it was filed: a full set of checks (the cautious way).
            logger.warning(f"{video_id}: could not read whether it was filed before "
                           f"({e}); running every check")
            _archived_at = None
        # A resumed review return is never a "downstream calculation only"
        # run: a person has just answered, and every later check judges the
        # answers (watcher/resume_point.py).
        _reuses_analysis = (not _resumed) and filed_rerun_reuses_analysis(
            _start_stage, _archived_at, _recomputed)
        if _reuses_analysis:
            logger.info(
                f"{video_id}: filed video, re-run for "
                f"'{_start_stage}' only; the four "
                f"algorithms' outputs reused -- no quality triage, no hand-score "
                f"check, no review gate (a kinematics recalculation never holds)")
            self.db.log_step(
                video_id, 'triage', 'skipped',
                message="filed video re-run for a downstream calculation only; "
                        "no algorithm output was recomputed")
        # The last stop: the checks and kinematics are one stage
        # (resume_point 'checks'), so none is asked between them.
        if _stops_for_recording('checks'):
            return False
        if self._run_checks_before_kinematics(
                video_id, dlc_path, pipeline_duration, triage_video, run_gate,
                DECISION_CLEAN, rerun_triage_and_hand_scores=not _reuses_analysis):
            return  # held: by the hand-score check or by the gate

        self._extract_features_and_finish(video_id, dlc_path, skip_outcomes,
                                          pipeline_duration,
                                          keep_filed_decisions=_reuses_analysis)

    def _leave_for_later(self, video_id: str, why: str, dlc_path, started,
                         recomputed, due: str, kinematics_only: bool) -> None:
        """Leave a video whose pipeline run stopped between two steps (the
        recording window) so that the next run takes it up at ``due``, the
        first step still to be done: the row stays 'processing' and gets
        ``due`` as its resume_stage, which watcher/resume_point.py reads and
        checks as it does for a review return (an earlier output is reused only
        when its version and pose are current). The processing manifest is
        written first when this run made any output: resume_point reuses
        nothing without it.

        Nothing is recorded when nothing is finished, or for a filed video's
        kinematics-only re-run (its kept re-run scope already says it, and a
        resume point would add checks that re-run never does). Never raises for
        the manifest; a row that cannot be written raises, as any write does."""
        if recomputed:
            from mousereach.pipeline.manifest import create_processing_manifest
            try:
                create_processing_manifest(
                    video_id=video_id, processing_dir=self.processing_dir,
                    dlc_path=dlc_path,
                    step_timestamps={
                        'pipeline_started_at': datetime.fromtimestamp(started).isoformat(),
                        'pipeline_completed_at': datetime.now().isoformat()})
            except Exception as e:
                self._set_aside_stale_manifest(self.processing_dir, video_id, e)
        if not kinematics_only and (recomputed or due != 'segmentation'):
            self.db.set_fields(video_id, resume_stage=due)
        msg = f"stopped before '{due}': {why}; goes on from there when work may run"
        logger.info(f"{video_id}: {msg}")
        try:
            self.db.log_step(video_id, 'pipeline', 'stopped', message=msg)
        except Exception:
            pass

    def _checker_answers(self, video_id: str) -> None:
        """The turn of the checkers' answers
        (checker_answers.run_step_status says what is written and when). Never
        raises and never fails or parks the video: answers that cannot be
        written leave the files as the steps before wrote them and say why in
        the log, and the checks and the gate decide as they always do."""
        step_start = time.time()
        try:
            from mousereach import checker_answers
            folder = self.processing_dir
            if checker_answers.ordered_for(folder, video_id):
                self.db.log_step(video_id, 'checker_answers', 'started')
            status = checker_answers.run_step_status(folder, video_id)
            said, could_not = status["said"], status["could_not_run"]
        except Exception as e:
            could_not = str(e)
            said = f"checker answers COULD NOT BE WRITTEN ({e}); the video goes on"
        if said:
            (logger.warning if could_not else logger.info)(f"{video_id}: {said}")
            try:
                self.db.log_step(video_id, 'checker_answers', 'failed' if could_not else 'completed',
                                 message=said, duration=time.time() - step_start)
            except Exception:
                pass

    def _added_steps(self, video_id: str, raw=None) -> None:
        """The turn of the added outcome and reach steps (added_steps.run_step
        says what they do and when). Never raises and never fails or parks the
        video: steps that cannot run leave the files as the steps before them
        wrote them and say why in the log, and the checks and the gate decide
        as they always do."""
        step_start = time.time()
        try:
            from mousereach import added_steps
            folder = self.processing_dir
            if (not added_steps.already_ran(folder, video_id)
                    and added_steps.enabled_for(folder, video_id, added_steps.settings())
                    and added_steps.open_pellets(folder, video_id)):
                # the chain reads the video: beside the pose before it starts
                why = self._video_beside_pose(video_id, raw, step='added outcome and reach')
                if why:
                    logger.warning(f"{video_id}: {why}")
                self.db.log_step(video_id, 'added_steps', 'started')
            status = added_steps.run_step_status(folder, video_id)
            said, could_not = status["said"], status["could_not_run"]
        except Exception as e:
            could_not = str(e)
            said = f"added outcome / reach steps COULD NOT RUN ({e}); the video goes on"
        if said:
            # A could-not-run is a WARNING in the watcher's log and a 'failed' line of the
            # 'added_steps' step in the processing log (what the lot report and the
            # dashboard's step log read); the video itself is never failed by it.
            (logger.warning if could_not else logger.info)(f"{video_id}: {said}")
            try:
                self.db.log_step(video_id, 'added_steps', 'failed' if could_not else 'completed',
                                 message=said, duration=time.time() - step_start)
            except Exception:
                pass

    def _park_for_missing_video(self, video_id: str, why: str, step: str) -> None:
        """A step needs the video and this node has none: the row is
        'unresolvable', not failed. The reason starts with db.INTAKE_MISS_REASON
        so the posed-folder scan brings the row back ('dlc_complete', a fresh
        intake) by itself once the video and its pose are both in the posed
        folder; the posed claim is let go so any node can take it then."""
        reason = f"{INTAKE_MISS_REASON} ({why})"
        self.db.log_step(video_id, step, 'skipped', message=why)
        self.db.mark_unresolvable(video_id, reason)
        try:
            self._release_claim(video_id)
        except Exception as e:
            logger.warning(f"{video_id}: could not let go of the posed claim ({e})")
        logger.warning(f"{video_id}: {why}")

    def _video_beside_pose(self, video_id: str, raw=None, step: str = 'outcome') -> Optional[str]:
        """Put ``<video>.mp4`` in the processing folder beside the pose.
        None when it is there; else why it could not be (words for a person).

        Searched as locate_video_file searches (the recorded path, the posed
        folder, a review bundle, the filed folder); a hit is COPIED, so a
        filed or queued copy is never disturbed."""
        local = Path(self.processing_dir) / f"{video_id}.mp4"
        if local.is_file():
            return None
        try:
            found = locate_video_file(video_id, raw=raw,
                                      extra_dirs=[d for d in (getattr(self, "staging_dir", None),) if d])
        except Exception as e:
            found = None
            logger.warning(f"{video_id}: looking for the video failed ({e})")
        if found is None:
            return (f"no {video_id}.mp4 on this node: the {step} step needs the "
                    f"video for its checks and does not run without it")
        if not safe_copy(Path(found), local, verify=True):
            return f"{found} could not be copied beside the pose"
        logger.info(f"{video_id}: video fetched from {found} for the {step} step")
        return None

    def _resume_point(self, video_id: str, wanted: str, dlc_path) -> str:
        """Where a review return's run really starts: ``wanted`` (the row's
        resume_stage) unless an earlier step's output is missing, out of date
        or made from another pose, then that step
        (resume_point.current_start says how). Logged either way, and as a
        'pipeline' step so the processing log shows it. Never raises; a
        failure starts at segmentation."""
        from mousereach.watcher.resume_point import current_start
        try:
            from mousereach.pipeline.versions import get_current_versions
            from mousereach.watcher import repose
            declared = get_current_versions(Paths.NAS_ROOT) if Paths.NAS_ROOT else {}
            scorer = repose.scorer_of(Path(dlc_path)) if dlc_path else ""
            start, why = current_start(self.processing_dir, video_id, wanted,
                                       declared, scorer)
        except Exception as e:
            start, why = "segmentation", f"could not check its outputs ({e})"
        msg = (f"returned from review: resumes at '{start}'"
               + (f" instead of '{wanted}' -- {why}" if start != wanted else "")
               + "; every later step and check runs")
        logger.info(f"{video_id}: {msg}")
        try:
            self.db.log_step(video_id, 'pipeline', 'resumed', message=msg)
        except Exception:
            pass
        return start

    def _restored_hold_start(self, video_id: str, dlc_path) -> str:
        """Where the run of a hand-score hold restored after a restart
        (_restore_score_waits) starts: 'checks' when every algorithm output
        it has is current, else the first step whose output is not
        (resume_point.restored_hold_start says what "current" means). Logged
        as a 'pipeline' step. Never raises; a failure starts at
        segmentation (nothing is reused)."""
        from mousereach.watcher.resume_point import restored_hold_start
        try:
            from mousereach.pipeline.versions import get_current_versions
            from mousereach.watcher import repose
            declared = get_current_versions(Paths.NAS_ROOT) if Paths.NAS_ROOT else {}
            scorer = repose.scorer_of(Path(dlc_path)) if dlc_path else ""
            start, why = restored_hold_start(self.processing_dir, video_id, declared,
                                             scorer)
        except Exception as e:
            start, why = "segmentation", f"could not check its outputs ({e})"
        msg = (f"held for hand scores before a restart: "
               + ("its analysis is reused; the checks run again" if start == "checks"
                  else f"runs again from '{start}' -- {why}"))
        logger.info(f"{video_id}: {msg}")
        try:
            self.db.log_step(video_id, 'pipeline', 'resumed', message=msg)
        except Exception:
            pass
        return start

    def _run_checks_before_kinematics(self, video_id, dlc_path, pipeline_duration,
                                      triage_video, run_gate, DECISION_CLEAN,
                                      rerun_triage_and_hand_scores=True) -> bool:
        """Quality triage, hand-score comparison and the review gate, in that
        order. True when the video was held (by the hand-score check or the
        gate) and the run must stop before kinematics.

        ``rerun_triage_and_hand_scores`` False (a filed video whose re-run
        recomputed no algorithm, filed_rerun_reuses_analysis): nothing is
        run and nothing holds -- no quality triage, no hand-score comparison,
        no gate (a kinematics recalculation never
        holds or re-asks)."""
        # --- Unified QC triage (DLC coherence / structural / cross-step / outliers) ---
        qc_verdict = 'auto_approved'
        if not rerun_triage_and_hand_scores:
            # A kinematics recalculation of a filed video: no quality triage,
            # no hand-score comparison and NO review gate
            # ('triage has nothing to do with kinematics'; filed is final): it
            # never holds the video and never asks a person anything. A
            # segment no person answered stays as it was filed.
            return False
        # Fails closed: a triage that cannot run holds the video for a person
        # (_run_quality_triage says why).
        qc_verdict = self._run_quality_triage(video_id, self.processing_dir,
                                              dlc_path, triage_video)
        from mousereach.watcher.review_gate import QC_POSE_UNUSABLE
        if qc_verdict == QC_RESTARTED:
            return True         # started over from a new cut (or listed red)
        if qc_verdict == QC_POSE_UNUSABLE:
            self._pose_is_unusable(
                video_id, getattr(self, "_pose_unusable_reason", {}).pop(
                    video_id, "the quality check could not use the pose"),
                dlc_path)
            return True         # held: sent for a new pose, not to a queue

        # --- Hand scores, before the gate (_hand_score_precheck) ---
        # A disagreeing pellet is flagged, so the gate below sends the video to
        # triage once, with every open question. A session whose hand scores
        # have not come is held here -- 'processing', files in place -- and
        # this run stops: no gate, no kinematics, no filing until it goes on.
        if not self._hand_score_precheck(video_id, self.processing_dir):
            if self._held_for_refused_route(video_id):
                return True     # route refused, logged (_note_route_refused)
            if video_id in getattr(self, "_routed_at_precheck", ()):
                return True     # sent to manual segmentation (logged there)
            logger.info(f"Pipeline held for hand scores: {video_id} "
                        f"({pipeline_duration:.1f}s; triage and kinematics wait)")
            return True

        return self._gate_held(video_id, run_gate, DECISION_CLEAN, qc_verdict,
                               pipeline_duration)

    def _gate_held(self, video_id, run_gate, DECISION_CLEAN, qc_verdict,
                   pipeline_duration) -> bool:
        """Run the review gate; True when it held the video (moved to a queue,
        or left in Processing because the route was refused)."""
        from mousereach.watcher.review_gate import AlreadyInQueueError
        # --- GATE: nothing reaches kinematics / the central database until it is CLEAN ---
        # seg soft-fail or QC-critical -> DEEP_REVIEW; any unresolved triaged
        # element -> TRIAGE. A held video's whole bundle is MOVED out of
        # Processing into the queue; STOP here -- no kinematics, no DB sync, no
        # 'processed'. It re-enters via the review -> reprocess path once cleared.
        from mousereach.watcher import review_gate as _rg
        try:
            decision = run_gate(
                video_id, self.processing_dir, self.db,
                qc_verdict=qc_verdict,
                mp4_path=self.processing_dir / f"{video_id}.mp4",
            )
        except AlreadyInQueueError as refused:
            # Held, not failed: nothing moved (_note_route_refused says why).
            self._note_route_refused(video_id, refused, analysed=True)
            return True
        if decision == getattr(_rg, 'DECISION_STALE', None):
            # The outputs are out of step with the cuts (review_gate says how):
            # the next pick must recompute them, so a kept kinematics-only
            # re-run scope, and a review return's resume point, are cleared --
            # read back, either would reuse the same out-of-step outputs and
            # meet STALE again on every pick.
            try:
                self.db.set_fields(video_id, reprocess_scope=None, resume_stage=None)
            except Exception as e:
                logger.warning(f"{video_id}: could not clear the re-run scope "
                               f"after a stale-outputs gate ({e})")
        if decision != DECISION_CLEAN:
            logger.info(f"Pipeline held: {video_id} -> {decision} "
                        f"({pipeline_duration:.1f}s, kinematics deferred until cleared)")
            return True
        return False

    def _extract_features_and_finish(self, video_id, dlc_path, skip_outcomes,
                                     pipeline_duration, keep_filed_decisions=False):
        """Feature extraction (kinematics), then 'processed' so the archive
        step files the video. Reached only by a video the gate passed CLEAN.

        Easy and Flat get the session file instead -- each reach and the
        session's attention, no kinematics or outcomes (FeatureExtractor.
        extract_session_only says why). Either way, no features file means
        no 'processed': the video is held as failed (_make_features says why).
        ``keep_filed_decisions``: a kinematics-only re-run of a filed video,
        which must keep the filed decisions (_make_features says how).
        """
        # --- Step 4/5: Feature Extraction (CLEAN videos ONLY) ---
        why = self._make_features(video_id, self.processing_dir, dlc_path, skip_outcomes,
                                  keep_filed_decisions=keep_filed_decisions)
        if why and keep_filed_decisions:
            # A filed video's kinematics recalculation that could not be made
            # (the filed decisions would change, a person's answer could not
            # be applied, a file was unreadable ...): never held, never sent to
            # a queue, never retried into the same refusal. The filed results
            # stand; the row goes back to 'archived' with the reason, on this
            # machine's failed re-runs list for a person
            # (_restore_filed_after_failed_rerun).
            self._restore_filed_after_failed_rerun(
                video_id, f"kinematics recalculation not made: {why}")
            return
        if isinstance(why, RoutedToReview):
            # Sent to triage (_make_features): held for a person, not failed.
            logger.info(f"Pipeline held: {video_id} -> triage from the kinematics step ({why})")
            return
        if why:
            self._hold_without_kinematics(video_id, why)
            return

        self.db.update_state(video_id, 'processed')
        self.db.log_step(
            video_id, 'pipeline', 'completed',
            message=f"All steps complete ({pipeline_duration:.1f}s total)",
            duration=pipeline_duration
        )
        logger.info(f"Pipeline complete: {video_id} ({pipeline_duration:.1f}s total)")

    # =========================================================================
    # ARCHIVE: Move processed videos to NAS
    # =========================================================================

    def _archive_to_nas(self, work: dict):
        """Archive processed video to NAS and clean up local copy."""
        from mousereach.archive.core import archive_video

        video_id = work['id']

        # Disk truth first: the bench-disagreement router (a mousedb job) moves
        # a video's whole bundle into a review queue while this watcher runs,
        # and by design it cannot write this DB then -- so the state stays
        # 'processed' while the outputs are already in the queue. Archiving the
        # leftovers then entombs a lone mp4 in Analyzed and stamps the video
        # 'archived' (videos then had to be reconciled by hand). If the bundle
        # is in a queue on disk, adopt that as the state and skip the archive --
        # but only if the folder really holds this run (see
        # queue_folder_holds_this_run): a husk from an earlier round is left
        # for the return scan, which files it away once this video is archived.
        # Deep review first: it supersedes triage (review_routing.py).
        for qdir, qstate in ((Paths.DEEP_REVIEW, 'deep_review'),
                             (Paths.TRIAGE_REVIEW, 'triage')):
            if qdir and (qdir / video_id).is_dir():
                if queue_folder_holds_this_run(qdir / video_id,
                                               self.processing_dir, video_id):
                    logger.info(
                        f"Not archiving {video_id}: its bundle is in the {qstate} "
                        f"queue on disk -- reconciling state instead.")
                    self.db.force_state(
                        video_id, qstate,
                        reason=f"bundle found in {qstate} queue on disk at archive time")
                    self._clear_archive_backoff(video_id)
                    return
                logger.warning(
                    f"{video_id}: a folder of this name is in the {qstate} "
                    f"queue, but this run's results are still here and no route "
                    f"of this run went there -- a leftover from an earlier round, "
                    f"not this run's bundle. Archiving this run; the return scan "
                    f"files the leftover away once the video is archived.")
            # A route still running (or interrupted) builds the bundle in
            # <queue>/.incoming/<stem>/ and publishes it with one rename
            # (review_routing.move_video_bundle), so the check above cannot see
            # it yet. Archiving now would file the leftovers while the rest of
            # the bundle is on its way into the queue. Skip this cycle without
            # touching state: the next cycle sees the published bundle (and
            # adopts its state above), or the route failed and the video's
            # files are where they were.
            try:
                from mousereach.watcher.review_routing import INCOMING_DIR_NAME
            except ImportError:
                INCOMING_DIR_NAME = ".incoming"
            if qdir and (qdir / INCOMING_DIR_NAME / video_id).is_dir():
                logger.info(
                    f"Not archiving {video_id} yet: a route into the {qstate} "
                    f"queue is building its bundle ({INCOMING_DIR_NAME}).")
                return

        # No hand-score check here: it runs before the gate
        # (_hand_score_precheck), so a 'processed' video has passed it.

        if refuse_filing_without_features(self.db, video_id, self.processing_dir):
            self._clear_archive_backoff(video_id)
            return False
        # Every person's answer must be in what is filed; one that is not is
        # applied now, before anything moves (_apply_answers_before_filing).
        if not self._apply_answers_before_filing(video_id, self.processing_dir):
            self._clear_archive_backoff(video_id)
            return False

        # Let go of the outcome detector's cached video handle first: it keeps
        # the LAST processed mp4 open until the next video replaces it, and the
        # move below then fails with "being used by another process" until it
        # does (videos cycle through archive backoff this way).
        try:
            from mousereach.outcomes.v6_cascade.cv_artifact_gate import release_cap_cache
            release_cap_cache()
        except Exception:
            pass

        logger.info(f"Archiving {video_id} to NAS")
        # 'archiving' is written BEFORE anything moves, so a run that dies
        # mid-move leaves a row that says so. WHY: writing the state
        # only after the move (processed -> archiving -> archived, back to
        # back) would let a crash between the move and those writes leave the row
        # 'processed' with the files already filed; the next pass would find
        # nothing in Processing and mark a filed video 'failed'. Startup
        # reclaim puts an 'archiving' row back to 'processed', and the
        # "nothing left here" branch below recognises this run's files in the
        # filed folder (filed_this_run) and records 'archived'.
        self.db.update_state(video_id, 'archiving')
        self.db.log_step(video_id, 'archive', 'started')
        start_time = time.time()

        def _back_to_processed():
            # A failed attempt that leaves the files here: the row returns to
            # 'processed' so the archive bucket picks it again after its
            # backoff (only 'processed' rows are selected for filing).
            try:
                self.db.update_state(video_id, 'processed')
            except Exception as err:
                logger.error(f"{video_id}: could not put the row back to "
                             f"'processed' after a failed archive ({err}); "
                             f"restarting the watcher does it")

        def _recorded_as_filed(message, duration):
            # 'archiving' -> 'archived', then the hand-off clean-up. Filed: a
            # re-run scope it carried is spent (kept_rerun_start_stage).
            self.db.update_state(video_id, 'archived', reprocess_scope=None,
                                 resume_stage=None, held_at_step=None)
            self.db.log_step(video_id, 'archive', 'completed',
                             message=message, duration=duration)
            logger.info(f"Archived {video_id} to NAS ({duration:.1f}s)")

            # Export to central DB on NAS for cross-node provenance
            self.db.export_to_central_db(video_id)

            self._clear_archive_backoff(video_id)

            # Remove from staging on NAS (the GPU node's copy)
            # A posed file is deleted only when the same file (name and size)
            # is in the filed folder. WHY: the posed folder can hold the only
            # single-animal copy of a video; a run that went on without one of
            # its files would file without it and then delete the posed
            # copy, leaving the video in no place. A file kept here keeps the
            # claim (below) and the periodic sweep, so it is seen, not lost.
            left_behind = 0
            if self.staging_dir:
                try:
                    from mousereach.archive.core import get_archive_destination
                    filed_dir = get_archive_destination(video_id)
                except Exception:
                    filed_dir = None
                staging_files = self._get_associated_files(self.staging_dir, video_id)
                for f in staging_files:
                    try:
                        twin = Path(filed_dir) / f.name if filed_dir else None
                        if (twin is None or not twin.is_file()
                                or twin.stat().st_size != f.stat().st_size):
                            left_behind += 1
                            logger.warning(f"{video_id}: kept posed {f.name}: no "
                                           f"same-size copy in the filed folder")
                            continue
                        f.unlink()
                        logger.debug(f"Cleaned staging: {f.name}")
                    except Exception:
                        left_behind += 1

            # Release the claim only once the posed copy is gone. WHY
            # after, not before: released first, the copy sits unclaimed
            # in the posed folder, and any node taking in posed videos
            # could claim and analyse a video that is already filed. A
            # file that could not be removed keeps the claim; the periodic
            # sweep lets go once nothing of the video is left there.
            if not left_behind:
                self._release_claim(video_id)
            return True

        try:
            # skip_ready_check: state='processed' already encodes what the
            # readiness gate re-derives from files on disk -- and a retry
            # after a partially-failed attempt MUST skip it, because the
            # outputs it checks for are already at the destination (a
            # stuck-retry loop). The DLC-node archive path has
            # always passed it for the same reason.
            result = archive_video(video_id, dry_run=False, verbose=False,
                                   skip_ready_check=True)
            duration = time.time() - start_time

            if result.get('success'):
                return _recorded_as_filed(
                    f"Archived {len(result.get('files_moved', []))} files to "
                    f"{result.get('destination')}", duration)
            else:
                error = result.get('error', 'archive failed')
                if error == "No files found in Processing/":
                    # Nothing left here. If this run's results are in the
                    # filed folder, an earlier attempt filed them and did not
                    # get to record it: record it now (filed_this_run says
                    # how this run is recognised).
                    filed = _filed_by_this_run(self.db, video_id)
                    if filed is not None:
                        logger.warning(
                            f"{video_id}: nothing left in Processing, and this "
                            f"run's results are already filed in {filed} -- an "
                            f"earlier attempt filed them without recording it; "
                            f"recorded as archived now")
                        return _recorded_as_filed(
                            f"already filed in {filed} by an earlier attempt; "
                            f"recorded now", duration)
                    # Otherwise nothing to archive will appear by waiting:
                    # the files are gone (moved by hand, or never this run's).
                    # Backing off only hid such a row -- re-selected at every
                    # expiry, failing in milliseconds, reading as merely slow.
                    # Terminal and loud; a person resets the row after
                    # restoring files.
                    self.db.mark_failed(video_id, error)
                    self.db.log_step(video_id, 'archive', 'failed',
                                     message=error, duration=duration)
                    logger.error(
                        f"Archive impossible for {video_id}: {error} -- marked "
                        f"failed (nothing on disk to archive, and nothing of "
                        f"this run in the filed folder)")
                    return False
                # Other errors are retriable -- but not on EVERY cycle: a video
                # that cannot be archived usually cannot be archived a second
                # later either, and a loop running at roughly one attempt per
                # second would log huge numbers of failures
                # against a handful of videos and burying everything else in the
                # log. Back off, and say so once per escalation rather than once
                # per attempt.
                delay = self._note_archive_failure(video_id)
                _back_to_processed()
                self.db.log_step(video_id, 'archive', 'failed', message=error, duration=duration)
                logger.warning(
                    f"Archive failed for {video_id}: {error} "
                    f"(retrying in {delay // 60}m)")
                return False

        except Exception as e:
            duration = time.time() - start_time
            # Back off here too: an exception that repeats cheaply would
            # otherwise re-select this row every cycle with no delay at all.
            self._note_archive_failure(video_id)
            _back_to_processed()
            self.db.log_step(video_id, 'archive', 'failed', message=str(e), duration=duration)
            logger.error(f"Archive error for {video_id}: {e}")
            # Not marked failed: back in 'processed' for a retry
            return False


# =============================================================================
# BACKWARD COMPATIBILITY
# =============================================================================

WatcherOrchestrator = DLCOrchestrator

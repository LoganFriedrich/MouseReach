"""Run ONE chosen video through the watcher's own steps, now, by hand.

WHAT THIS IS
------------
The code behind "Run chosen videos..." on the Run Pipeline tab and
mousereach-run-videos. A person picks one video; this drives the processing
machine's watcher
(``orchestrator.ProcessingOrchestrator``) for that one video: take it in from
the posed folder, run the analysis (segmentation, reach detection, outcome
detection, reach assignment), the quality check, the hand-score comparison,
the review gate and the kinematics, and file it. Each of those is the
watcher's own handler (``_dispatch_work``), called exactly as the automatic
watcher calls it; nothing here runs a step itself.

WHY (one implementation, two ways to start it)
----------------------------------------------
Running the pipeline by hand from a window must do what the automatic watcher
does: same steps, same order, same gates and holds, same outputs. The tab used
to run its own older copy of the steps in whatever folder the chosen video sat
in: no hand-score comparison, a quality check that let a video through when it
could not run, a push into a database, and no check of where the video was.
Pointed at a filed video it rewrote the filed results in place (no earlier
generation kept, no watcher record); pointed at a video in a review queue it
rewrote the algorithm outputs under the reviewer. A video now goes the one way
the watcher sends it, or it is not run at all and the person is told why.

WHAT IS REFUSED (nothing is run or moved; the reason is shown)
--------------------------------------------------------------
  * a video inside the filed tree, or whose watcher record says it is filed
    ('archived', 'outdated'): filed means done; a filed video is run again
    with the dashboard's "Re-run video" or the version re-run;
  * a video held in a review queue whose review is NOT finished (a live
    triage or deep-review bundle the watcher's return scan does not take
    back): the refusal gives the scan's own reason and names the Review
    Queues tab. A video whose review IS finished is taken back and run --
    see "A VIDEO IN A REVIEW QUEUE" below;
  * a crystallized (publication-locked) video;
  * a video the watcher on this machine does not know and that is not waiting
    in the posed folder (it has no record to run);
  * a video not yet posed (except on a single machine, which poses it first
    with its posing half's own steps -- see "A SINGLE MACHINE" below),
    quarantined, or with no file on this machine;
  * when this machine is not the processing machine or a single machine
    (``standalone``, whose processing half is the processing server's
    program; a graphics-card PC set to analyse does so through its own
    watcher), when a watcher already runs on it (it does the video by itself;
    "Put first" on the Run Pipeline tab puts the video's animal first), when a
    stop is requested, or when the watcher is paused.

WHAT RUNS, BY THE VIDEO'S WATCHER STATE
---------------------------------------
  'dlc_complete' (posed, waiting)  -> take it in, then analyse, then file
  'processing'   (taken in)        -> analyse, then file
  'processed'    (passed, unfiled) -> file
  'failed' (before the run)        -> given its retries back once, as
                                      mousereach-watch-reprocess does, then
                                      from the step that reset gives it
After each step the record is read again; the run stops when the video is
filed, held (a review queue, or waiting in Processing for its hand scores or
for a queue folder to be cleared), failed, or did not move on. A step that
fails during the run is not retried here: the run reports [FAIL] and the
watcher's own retry rules apply.

EVERY LINE THAT ENDS A RUN NAMES THE NEXT PRESS. A hold, a failure and a
refusal each say what the person does next, in words that are true on a
machine where nobody runs the automatic watcher (review/after_release.py
holds the shared sentences): a held video names the Review Queues tab and the
press that takes it back; a hand-score hold names the press after the scores
are imported; a failure names both presses that run it again; a refusal for a
stop, a pause or a shared drive that is away names the one that fired
(``run_once_block_says``).

The same guards as Run Once: one watcher per machine (the lock is held for
the whole run), no stop request, not paused. The hand-score holds this
machine already has are read first (``_restore_score_waits``), so this run
neither re-analyses a held video in full nor drops the other held videos from
this machine's list.

A VIDEO IN A REVIEW QUEUE: taken back if its review is finished. On a machine
where nobody runs the automatic watcher, a reviewed video came back only
through a whole pass ("Run the pipeline now"), behind everything else waiting
-- on a single machine, hours of posing. This run refused every queued video,
finished or not, promising it would move on with nobody pressing anything,
which without a watcher it never does. Now, for a chosen video with a live
bundle, the run calls the
watcher's own return scan for THAT video only
(``review_return.scan_review_queues(..., only=[video])``): the same
finished-review test, the same claim against a second mover, the same
all-or-nothing move, the same resume point. If the scan took the video back,
its row says 'processing' and the run goes on as for any video. If not, the
bundle is as it was and the run is refused with the scan's reason (pellets
still to answer, cuts not set since it arrived, not released, a return that
was refused) and the tab to finish it on. This module moves no file itself,
so a bundle is never changed under a reviewer by a second set of rules.

THE WATCHER DATABASE IS SETTLED FIRST (``_database_refusal``), before the
posing half poses anything and before a recording is cut. A machine where
nobody starts the automatic watcher has no database file until its first
pass, and this run may be that first thing a person tries. Three reasons are
told apart (watcher/db_location.py): the login cannot NAME the file ->
refused with what to fix in the settings, nothing created; the file is named
but not there yet -> this run MAKES it, at the one place every tool resolves
(``resolve_watcher_db_path``), and only while it really holds the one-watcher
lock (without the lock: refused, "press 'Run the pipeline now' once"); the
file is there but cannot be opened -> refused as a fault on this machine,
the file untouched. WHY the lock: it is what "Run the pipeline now" holds
when it makes the same file, and it rules out making a second, empty file
beside a database a running watcher writes somewhere else.

WHAT AN INTERRUPTED RUN LEFT BEHIND IS PUT BACK FIRST. A run cut off while it
was filing a video leaves it in 'archiving' (while posing: 'dlc_running';
while cutting a recording: 'cropping'), states nothing selects as work. Each
orchestrator this run builds first calls the watcher's own start-up put-back
(``_reclaim_orphaned_work``), exactly as the automatic watcher does when it
starts -- so a machine where nobody starts that watcher is not left with a
video no button moves. Only while the run really holds the one-watcher lock:
the lock is what proves no other process is working on the row. Where the
lock could not be taken (``LockUnavailable``) nothing is put back, and the
refusal says so.

SEVERAL VIDEOS AT ONCE. With more than one lane (--lanes, the box beside the
button, default watcher.pipeline_lanes) the chosen videos share the watcher's
pipeline lanes: "SEVERAL CHOSEN VIDEOS IN PIPELINE LANES" below.

ASCII-only text (it is printed and logged on Windows consoles).
"""
from __future__ import annotations

import copy
import logging
import re
import signal
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, Optional

from mousereach.config import MAX_PIPELINE_LANES
from mousereach.pipeline.fsutil import glob_in_folder

logger = logging.getLogger(__name__)

# Watcher state -> the watcher's work type for it (ProcessingOrchestrator.
# _dispatch_work). Only these states are work a person can start here.
WORK_FOR_STATE = {
    "dlc_complete": "intake",
    "processing": "pipeline",
    "processed": "archive",
}

# The most steps one run takes: intake, pipeline, archive, plus a reset.
_MAX_STEPS = 6

VIDEO_SUFFIXES = (".mp4", ".avi", ".mkv")

# The one-watcher lock this run holds, or None when it holds none (no run in
# progress, or the lock could not be taken and the run went on without it).
# run_one_video and cut_recording set it for the length of the run; the
# put-back of interrupted work reads it (_put_back_interrupted_work).
_run_lock = None

# Said wherever a video is found mid-step and this run did not put it back.
_NOT_PUT_BACK = ("A run that holds this machine's one-watcher lock puts it back by itself "
                 "at its start; this run did not (it could not take that lock, which is "
                 "what proves no other run is working on the video right now, or the "
                 "put-back failed: see the log). Nothing is started on it. Press 'Run the "
                 "pipeline now' on the Run Pipeline tab (mousereach-watch --once), or run "
                 "it here again.")


def _not_set_up_refusal(cfg) -> Optional[str]:
    """Why this login is not set up to run anything, or None.

    WHY before the role check: a login with no settings file at all, or whose
    settings never say what this machine does (``watcher.mode``), is read by
    WatcherConfig as the default role, a pose-only graphics-card PC. The
    refusal then said "this machine's role is 'dlc_pc', not the processing
    machine ... run the video on the processing machine" -- to a person on a
    lab's only PC who had simply not been through Setup. Only a config that
    was loaded from the settings file is judged (one built by a caller names
    its own role)."""
    source = getattr(cfg, "source_file", None)
    if source is None:
        return None
    setup = ("Open the Setup tab (mousereach-setup) and choose what this machine "
             "does -- 'Single machine' for a lab's only MouseReach PC -- then come "
             "back. Nothing was run.")
    if getattr(cfg, "source_mtime", 0) is None:
        return (f"MouseReach is not set up for this login yet (no settings file "
                f"{source}). {setup}")
    try:
        from mousereach.config import _load_config
        named = "mode" in ((_load_config() or {}).get("watcher") or {})
    except Exception:
        named = True                # unreadable settings are refused elsewhere
    if not named:
        return (f"The MouseReach settings of this login ({source}) do not say what "
                f"this machine does. {setup}")
    return None


def _machine_refusal():
    """``(why, cfg, full_cfg, single_machine)``: whether this machine's settings let
    it run a chosen video at all -- set up, and a role that analyses and files --
    with the config the run uses. ``why`` is None when it can. Reads only."""
    from mousereach.config import WatcherConfig
    try:
        cfg = WatcherConfig.load()
    except Exception as e:
        return (f"MouseReach is not set up on this machine ({e}). Use the "
                f"Setup tab (mousereach-setup), then come back."), None, None, False
    why = _not_set_up_refusal(cfg)
    if why:
        return why, cfg, cfg, False
    from mousereach.watcher.standalone import analyses_and_files, STANDALONE, split_config
    single_machine = getattr(cfg, "mode", None) == STANDALONE
    full_cfg = cfg
    if single_machine:
        # A single machine: the run is its processing half, the processing
        # server's own program (watcher/standalone.py) -- after its posing
        # half has posed the video, if it has no pose yet.
        cfg = split_config(cfg)[1]
    if not analyses_and_files(getattr(cfg, "mode", None)):
        return (f"This machine's role is '{getattr(cfg, 'mode', '?')}', not the processing "
                f"machine, and 'Run chosen videos' runs only on the processing machine "
                f"or a single machine (a "
                f"graphics-card PC set to analyse does so through its own watcher). "
                f"Run the video on the processing machine (or press \"Run the pipeline now\" on the Run "
                f"Pipeline tab here for this machine's own work)."), cfg, full_cfg, single_machine
    return None, cfg, full_cfg, single_machine


def preflight_refusal(video, watcher_runs_here: bool = False) -> Optional[str]:
    """Why a run of this video would be refused for a reason that is not about the
    video's own state, or None -- asked WITHOUT running anything, so a caller that
    must move the video first (the re-run from segmentation takes a bundle out of
    its queue) can refuse before it moves anything.

    The same checks run_one_video makes before it opens the video, in the same
    order: the video's place (the filed tree), the settings and the machine's role,
    a watcher already running here, a stop request, the one-watcher lock (taken
    and let go at once), and the watcher database. ``watcher_runs_here``: the
    caller leaves the video for the running watcher, so a running watcher, a stop
    request and the lock are not asked. Never raises; a check that cannot be made
    is a refusal that says so."""
    try:
        why = where_refusal(video)
        if why:
            return why
        why, _cfg, _full, _single = _machine_refusal()
        if why:
            return why
        from mousereach.watcher import singleton
        from mousereach.config import require_processing_root
        if watcher_runs_here:
            from mousereach.watcher import db_location as loc
            db, _reason, says = loc.open_watcher_db_or_say_why()
            return None if db is not None else f"{says} Nothing was done."
        try:
            from mousereach.watcher.health import watcher_running
            import os
            pid = watcher_running()
            if pid and pid != os.getpid():
                return ("A watcher is already running on this machine; it does this video "
                        "by itself. To have it done first, put its animal first on the Run "
                        "Pipeline tab (\"Put first\").")
        except Exception as e:
            logger.debug(f"running-watcher check unavailable: {e}")
        try:
            left = singleton.stop_flag_left(require_processing_root() / "watcher_stop.flag")
        except Exception:
            left = None
        if left:
            return singleton.stop_flag_message(*left)
        lock = None
        try:
            lock = singleton.acquire_watcher_lock()
            if lock is None:
                return ("A watcher is already running on this machine (another "
                        "login or window); it does this video by itself.")
        except singleton.LockUnavailable as e:
            logger.warning(f"Single-instance guard unavailable ({e}); continuing")
            lock = None
        try:
            return _database_refusal(lock)
        finally:
            singleton.release_watcher_lock(lock)
    except Exception as e:
        return f"this machine could not be checked before the run ({e}); nothing was done"


def _blocked_says(orch) -> str:
    """Why ``orch`` just refused to start work (its _run_once_blocked said
    so), in its own words (BaseOrchestrator.run_once_block_says)."""
    try:
        said = orch.run_once_block_says()
    except Exception:
        said = None
    return said or "the watcher is paused or a stop was requested"


def _database_refusal(lock) -> Optional[str]:
    """Why this run has no watcher database to work with, or None when it
    has one -- made here if the settings name it, the file is not there yet
    and ``lock`` (the one-watcher lock) is really held. Asked before anything
    is posed, cut or run (module docstring, "THE WATCHER DATABASE IS SETTLED
    FIRST"). Only called on a role that analyses and files. Never raises.

    The decoy protection is kept (watcher/db_location.py): nothing is made
    for a login that cannot name its database, nothing is made anywhere but
    the resolved path, and a file that exists is never replaced."""
    from mousereach.watcher import db_location as loc
    db, reason, says = loc.open_watcher_db_or_say_why()
    if db is not None:
        return None
    if reason != loc.NO_DB_ABSENT:
        return f"{says} Nothing was started."
    if lock is None:
        return (f"{says} This run did not make it itself: it could not take this "
                f"machine's one-watcher lock, and only a run that holds the lock "
                f"makes the database. Nothing was started.")
    try:
        from mousereach.watcher.db import WatcherDB
        path = Path(loc.resolve_watcher_db_path())
        WatcherDB(path)
        logger.info(f"Made this machine's watcher database at {path} (it was named "
                    f"in the settings and not there yet)")
        return None
    except Exception as e:
        return (f"This machine's watcher database is named in the settings but could "
                f"not be made ({e}). {loc.no_watcher_db_remedy(loc.NO_DB_UNREADABLE)} "
                f"Nothing was started.")


def _put_back_interrupted_work(orch) -> bool:
    """Call ``orch``'s own start-up put-back (_reclaim_orphaned_work) when this
    run holds the one-watcher lock. True when it was called.

    WHY, and why only with the lock: module docstring, "WHAT AN INTERRUPTED
    RUN LEFT BEHIND". Never raises, as at a watcher start: a failed put-back
    is logged and the run goes on (the video then shows its state)."""
    if _run_lock is None:
        logger.info("the one-watcher lock is not held by this run; work an earlier "
                    "run left mid-step is not put back by it")
        return False
    try:
        orch._reclaim_orphaned_work()
    except Exception as e:
        logger.error(f"putting back interrupted work failed (continuing): {e}")
    return True


def video_id_of(video) -> str:
    """The video id of a chosen file (its name without the extension) or of
    an id given as text."""
    p = Path(str(video))
    return p.stem if p.suffix.lower() in VIDEO_SUFFIXES else p.name


def _inside(path, root) -> bool:
    try:
        if not root:
            return False
        p, r = Path(path).resolve(), Path(root).resolve()
        return p == r or r in p.parents
    except Exception:
        return False


def queue_holding(video_id: str) -> Optional[str]:
    """The review queue holding a live bundle of ``video_id`` ('deep review'
    or 'triage', published or still being built in ``.incoming``), or None.
    A leftover kept for a person is not a bundle (review_routing.
    is_queue_bundle)."""
    from mousereach.config import Paths
    from mousereach.watcher.review_routing import is_queue_bundle, INCOMING_DIR_NAME
    for name, root in (("deep review", getattr(Paths, "DEEP_REVIEW", None)),
                       ("triage", getattr(Paths, "TRIAGE_REVIEW", None))):
        if not root:
            continue
        if (is_queue_bundle(Path(root) / video_id)
                or is_queue_bundle(Path(root) / INCOMING_DIR_NAME / video_id)):
            return name
    return None


def _published_in_queue(video_id: str) -> bool:
    """True when ``video_id`` has a live bundle in a review queue's own
    folder (where a reviewer finds it and the return scan looks), not only
    in the queue's build folder (``.incoming``)."""
    from mousereach.config import Paths
    from mousereach.watcher.review_routing import is_queue_bundle
    return any(root and is_queue_bundle(Path(root) / video_id)
               for root in (getattr(Paths, "DEEP_REVIEW", None),
                            getattr(Paths, "TRIAGE_REVIEW", None)))


def where_refusal(video) -> Optional[str]:
    """Why the chosen file's place alone rules the run out, or None.
    Read before anything is opened: the filed tree.

    A video in a review queue is NOT refused here any more (it was, finished
    or not). Whether its review is finished is the return scan's question,
    asked in _drive once the run holds the lock and has its database
    (_take_back_from_review); every check in between -- the machine's role, a
    running watcher, a stop request, the lock -- applies to a queued video
    as to any other."""
    from mousereach.pipeline.analyzed_tree import filed_tree_refusal
    p = Path(str(video))
    video_id = video_id_of(video)
    if p.suffix and filed_tree_refusal(p.parent):
        return (f"{video_id} is filed ({p.parent} is in the filed results). Filed "
                f"means done: its results are not run again here. To run a filed "
                f"video again use \"Re-run video\" on the dashboard, or the "
                f"version re-run (mousereach-version-check --mark).")
    return None


class _ReturnLogCatch(logging.Handler):
    """Keeps what the return scan logs about one video at WARNING or above,
    so a refused return's reason (logged as "Return <video>: ...") can be put
    into the refusal a person reads."""

    def __init__(self, video_id: str):
        super().__init__(level=logging.WARNING)
        self.video_id = video_id
        self.lines = []

    def emit(self, record):
        try:
            msg = record.getMessage()
            if self.video_id in msg:
                self.lines.append(msg)
        except Exception:
            pass


def _take_back_from_review(video_id: str, orch, db) -> Optional[str]:
    """For a chosen video with a live bundle in a review queue: have the
    watcher's own return scan take it back if its review is finished. None
    when it is no longer held (the caller goes on with its row); else why it
    is not run, with the scan's reason. Moves nothing itself (module
    docstring, "A VIDEO IN A REVIEW QUEUE").

    The wait after an earlier refused return is forgotten for this video
    first: a person choosing it is asking for the return to be tried now
    (review_return.forget_return_backoffs)."""
    held = queue_holding(video_id)
    if not held:
        return None
    if not _published_in_queue(video_id):
        # Only in the queue's build folder: a route into the queue is putting
        # it there right now, or stopped part-way. The return scan does not
        # look at build folders, so "its review is not finished" would be
        # untrue -- there is no review to finish yet. Nothing is touched: a
        # route in progress must not be raced, and the files there are the
        # video's only copy.
        return (f"{video_id} is being put into the {held} queue: its files are still "
                f"in that queue's build folder (.incoming), not yet where a reviewer "
                f"finds them. Nothing was run or moved. Run it here again in a few "
                f"minutes. If it is still there after half an hour the route did not "
                f"finish: the watcher log names the folder, and a person has to look "
                f"at it (nothing moves or deletes those files by itself).")
    from mousereach.watcher import review_return
    said: Dict[str, str] = {}
    catch = _ReturnLogCatch(video_id)
    scan_logger = logging.getLogger(review_return.__name__)
    scan_logger.addHandler(catch)
    try:
        review_return.forget_return_backoffs([video_id])
        review_return.scan_review_queues(db, orch.processing_dir,
                                         only=[video_id], said=said)
    except Exception as e:
        logger.warning(f"review-return scan for {video_id} failed: {e}")
        said[video_id] = f"the check of its review could not run ({e})"
    finally:
        scan_logger.removeHandler(catch)
    still = queue_holding(video_id)
    if not still:
        return None
    why = said.get(video_id) or "its review is not finished"
    if "refused" in why and catch.lines:
        why = f"{why} -- {catch.lines[-1]}"
    return (f"{video_id} is held in the {still} queue and was not run: {why}. Finish "
            f"its review from the Review Queues tab, then run it here again (or "
            f"press 'Run the pipeline now', which takes back every finished review).")


def state_refusal(row: dict) -> Optional[str]:
    """Why a video in this watcher state is not run here, or None when the
    state is work this run can start (WORK_FOR_STATE, or 'failed')."""
    video_id = row.get("video_id") or "?"
    state = row.get("state")
    if state in WORK_FOR_STATE or state == "failed":
        return None
    if state in ("archived", "outdated"):
        return (f"{video_id} is filed (watcher state '{state}'). Filed means done: "
                f"it is run again with \"Re-run video\" on the dashboard, or by the "
                f"version re-run.")
    if state == "crystallized":
        return (f"{video_id} is crystallized (locked for a publication); not run. "
                f"Unlock it first with mousereach-uncrystallize if this is intended.")
    if state in ("triage", "deep_review"):
        # Reached when the record says "held" and there is no live bundle for
        # the return scan to take back (_take_back_from_review handles the
        # live ones).
        from mousereach.review.after_release import AFTER_REVIEW
        return (f"{video_id} is held for a person in the {state.replace('_', ' ')} "
                f"queue; review it from the Review Queues tab. {AFTER_REVIEW}")
    if state == "archiving":
        # Reached only when the put-back did not run or did not work: with
        # the lock held, a video left in 'archiving' is back in 'processed'
        # before this is asked. "Is being filed right now" was said here, and
        # was untrue whenever no watcher was running.
        return (f"{video_id} was part-way through being filed when a run stopped, or "
                f"another run is filing it (watcher state 'archiving'). {_NOT_PUT_BACK}")
    if state in ("discovered", "validated", "dlc_queued", "dlc_running"):
        return (f"{video_id} has no pose yet (watcher state '{state}'). The pose is "
                f"made on a graphics-card PC; once its pose is in the posed folder, "
                f"run it here again.")
    if state == "quarantined":
        return (f"{video_id} is quarantined; see the Quarantine tab "
                f"(mousereach-watch-quarantine --list).")
    if state == "unresolvable":
        # Reached only when the posed-folder scan did not put the row back
        # (_drive asks it first): its files are still not all there, or a
        # failed copy is waiting out its hour.
        return (f"{video_id} could not be taken in: the watcher did not find all of "
                f"its files (watcher state 'unresolvable': "
                f"{row.get('error_message') or '?'}). Put its video and its pose file "
                f"into the posed folder and run it here again; it is then taken in. "
                f"(After a copy that failed it is tried again one hour after the last "
                f"attempt.) mousereach-watch-unresolvable --list shows every such "
                f"video and why.")
    return (f"{video_id} is in watcher state '{state}', which is not work "
            f"'Run chosen videos' starts.")


class _VideoLogRelay(logging.Handler):
    """Hands the watcher's log lines about one video to the window's log."""

    def __init__(self, video_id: str, emit: Callable[[str, str], None]):
        super().__init__(level=logging.INFO)
        self.video_id = video_id
        self._emit_to = emit

    def emit(self, record):
        try:
            msg = record.getMessage()
            if self.video_id in msg:
                self._emit_to("watcher", msg)
        except Exception:
            pass


def _take_run_lock():
    """``(why, lock)``: the guards asked once before anything is opened -- no
    watcher running here, no stop request, the one-watcher lock. ``why`` is
    None when the run may go on; ``lock`` is then the lock held, or None where
    this system has no machine-wide lock."""
    from mousereach.config import require_processing_root
    from mousereach.watcher import singleton
    try:
        from mousereach.watcher.health import watcher_running
        import os
        pid = watcher_running()
        if pid and pid != os.getpid():
            return ("A watcher is already running on this machine; it does this video "
                    "by itself. To have it done first, put its animal first on the Run "
                    "Pipeline tab (\"Put first\")."), None
    except Exception as e:
        logger.debug(f"running-watcher check unavailable: {e}")
    try:
        left = singleton.stop_flag_left(require_processing_root() / "watcher_stop.flag")
    except Exception:
        left = None
    if left:
        return singleton.stop_flag_message(*left), None
    try:
        lock = singleton.acquire_watcher_lock()
        if lock is None:
            return ("A watcher is already running on this machine (another "
                    "login or window); it does this video by itself."), None
    except singleton.LockUnavailable as e:
        logger.warning(f"Single-instance guard unavailable ({e}); continuing")
        lock = None
    return None, lock


def _new_result(video_id: str) -> Dict:
    return {"video": video_id, "state_before": None, "state_after": None,
            "stages": [], "refused": None, "held": None, "hold_reason": None,
            "error": None, "done": False}


def _reporters(result: Dict, progress):
    """``(_p, _refuse)`` for one video's summary: say a stage; refuse it."""
    def _p(stage: str, msg: str = "") -> None:
        result["stages"].append({"stage": stage, "msg": msg})
        if progress:
            try:
                progress(stage, msg)
            except Exception:
                pass

    def _refuse(why: str) -> Dict:
        result["refused"] = why
        _p("not run", why)
        return result

    return _p, _refuse


def run_one_video(video, progress: Optional[Callable[[str, str], None]] = None) -> Dict:
    """Run one chosen video through the watcher's own steps (module docstring).

    ``video`` is the chosen file (or its id). ``progress(stage, msg)`` is
    called as the run goes. Returns a summary: ``video``, ``state_before``,
    ``state_after``, ``stages`` (list of {stage, msg}), ``refused`` (why
    nothing was run, or None), ``held`` (None, 'triage', 'deep_review' or
    'processing'), ``hold_reason``, ``error`` and ``done`` (True when the
    video was filed). Never raises."""
    video_id = video_id_of(video)
    result = _new_result(video_id)
    _p, _refuse = _reporters(result, progress)

    try:
        why = where_refusal(video)
        if why:
            return _refuse(why)

        why, cfg, full_cfg, single_machine = _machine_refusal()
        if why:
            return _refuse(why)

        from mousereach.watcher import singleton
        why, lock = _take_run_lock()
        if why:
            return _refuse(why)
        global _run_lock
        _run_lock = lock

        relay = _VideoLogRelay(video_id, _p)
        root_logger = logging.getLogger("mousereach")
        root_logger.addHandler(relay)
        # The launcher configures no logging, so the package's INFO lines
        # (the watcher's own account of each step) would never be made; they
        # are let through for this run only, for the window's log.
        old_level = root_logger.level
        if root_logger.getEffectiveLevel() > logging.INFO:
            root_logger.setLevel(logging.INFO)
        try:
            # Before the posing half runs: is there a watcher database to run
            # the video against (made here if it only needs making)?
            why = _database_refusal(lock)
            if why:
                return _refuse(why)
            # A video in a review queue has its pose already (it was analysed
            # before it was held); the posing half is not asked to look for it.
            if single_machine and not queue_holding(video_id):
                why = _pose_on_this_machine(video_id, full_cfg, _p)
                if why:
                    return _refuse(why)
            return _drive(video_id, video, cfg, result, _p, _refuse)
        finally:
            root_logger.setLevel(old_level)
            root_logger.removeHandler(relay)
            _run_lock = None
            singleton.release_watcher_lock(lock)
    except Exception as e:
        logger.exception("run_one_video failed")
        result["error"] = str(e)
        _p("error", str(e))
        return result


def _drive(video_id, video, cfg, result, _p, _refuse) -> Dict:
    """The run itself, under the watcher lock (run_one_video)."""
    from mousereach.watcher.db_location import open_watcher_db_or_say_why
    from mousereach.watcher.orchestrator import ProcessingOrchestrator

    # The database question was settled before this point (_database_refusal,
    # which makes a named-but-missing file under the lock). Nothing is made
    # HERE: WatcherDB(path) on a missing file would build an empty one with
    # no check of the lock. If it cannot be opened now, say which of the
    # three reasons it is; the posing half may already have run, so this
    # never claims that nothing was done.
    db, _reason, says = open_watcher_db_or_say_why()
    if db is None:
        return _refuse(f"The video was not run: {says}")
    orch = ProcessingOrchestrator(cfg, db)
    if orch._run_once_blocked("before starting"):
        return _refuse(f"The video was not run: {_blocked_says(orch)}.")
    # What an interrupted run left mid-step is put back first (module
    # docstring). The put-back also reads this machine's hand-score holds
    # (ProcessingOrchestrator._reclaim_orphaned_work), so they are read here
    # only when it did not run -- once per run, never twice.
    if not _put_back_interrupted_work(orch):
        orch._score_waits = orch._restore_score_waits()

    if _ready_to_run(video_id, orch, db, result, _p, _refuse) is not None:
        return result

    stalled = None
    for _ in range(_MAX_STEPS if not result["error"] else 0):
        row = db.get_video(video_id) or {}
        state = row.get("state")
        work_type = WORK_FOR_STATE.get(state)
        if work_type is None:
            break                      # filed, held, failed, or not work for this run
        if orch._run_once_blocked(f"before its '{work_type}' step"):
            result["error"] = (f"stopped before its '{work_type}' step: "
                               f"{_blocked_says(orch)}")
            break
        _p(work_type, "running")
        orch._dispatch_work({"type": work_type, "id": video_id, "data": row})
        after = db.get_video(video_id) or {}
        if after.get("state") == state:
            stalled = (work_type, after)
            break                      # held where it is, or did not move on
    return _account(video_id, orch, db, result, _p, stalled)


def _ready_to_run(video_id, orch, db, result, _p, _refuse) -> Optional[Dict]:
    """What one video needs before its steps, always in the process that holds
    the lock: a finished review taken back, the posed folder looked in, the
    refusals of its row, a failed video's retries given back. None when its
    steps may run; else the refused summary."""
    from mousereach.watcher.db import crystallized_refusal
    # In a review queue: taken back by the watcher's own return scan if its
    # review is finished, refused with the scan's reason if not.
    why = _take_back_from_review(video_id, orch, db)
    if why:
        return _refuse(why)

    row = db.get_video(video_id)
    parked = row is not None and row.get("state") == "unresolvable"
    if (row is None or parked) and orch.staging_dir:
        # Waiting in the posed folder but not yet registered: the watcher's
        # own discovery step (the first thing each pass does) registers it.
        # The same scan puts back a video the intake parked because its files
        # were not all there when it looked ('unresolvable'), once they are
        # (state.discover_dlc_staged; it also keeps the hour's wait after a
        # failed copy). WHY asked for a parked row too: this run refused it
        # with "this machine has no file", although the person had just put
        # the files in the posed folder and the watcher's next scan would
        # have taken it.
        staged = Path(orch.staging_dir)
        if (staged / f"{video_id}.mp4").is_file() or glob_in_folder(staged, f"{video_id}DLC*.h5"):
            _p("intake", "looking for it in the posed folder (the watcher's scan)"
               if parked else "registering it from the posed folder (the watcher's scan)")
            orch.state.discover_dlc_staged(orch.staging_dir)
            row = db.get_video(video_id)
    if row is None:
        return _refuse(
            f"The watcher on this machine has no record of {video_id}, and it is not "
            f"waiting in the posed folder ({orch.staging_dir}). Only a video the watcher "
            f"knows can be run here; a posed video goes into the posed folder with its "
            f"pose, where the watcher takes it in.")
    result["state_before"] = row.get("state")
    locked = crystallized_refusal(db, video_id, "run")
    if locked:
        return _refuse(locked)
    why = state_refusal(row)
    if why:
        return _refuse(why)

    # A video that had FAILED before this run is given its retries back once
    # (mousereach-watch-reprocess's reset) -- pressing Run on it is a person
    # asking for it to be run again. A failure DURING this run is never reset
    # here: the run stops and says [FAIL], and the watcher's own retry rules
    # apply from there (resetting it in a loop ran the failing step again and
    # again and wiped its retry count).
    if row.get("state") == "failed":
        if orch._filed_rerun_gave_up(row):
            _p("failed", "a filed video's re-run that has failed for good: put back "
                         "as filed, as the watcher does")
            orch._restore_filed_after_failed_rerun(
                video_id, f"run by hand after it failed for good; last error: "
                          f"{row.get('error_message') or '?'}")
        else:
            new_state = db.reset_failed(video_id, dlc_queue=None,
                                        processing_dir=orch.processing_dir)
            if not new_state:
                result["error"] = (f"it failed before ({row.get('error_message') or '?'}) "
                                   f"and could not be reset")
            else:
                _p("reset", f"failed before ({row.get('error_message') or '?'}); retries "
                            f"given back, starts again at '{new_state}'")
    return None


def _account(video_id, orch, db, result, _p, stalled) -> Dict:
    """Where the video ended up, written into its summary. ``stalled`` is
    ``(work type, row)`` of a step that did not move it on, or None."""
    final = db.get_video(video_id) or {}
    state = final.get("state")
    result["state_after"] = state
    if state == "archived":
        result["done"] = True
        _p("filed", "passed every check and filed")
    elif state in ("triage", "deep_review"):
        result["held"] = state
        result["hold_reason"] = final.get("error_message") or "held for a person"
        _p("held", f"sent to the {state.replace('_', ' ')} queue; review it from the "
                   f"Review Queues tab")
    elif state == "processing":
        result["held"] = "processing"
        wait = (getattr(orch, "_score_waits", {}) or {}).get(video_id)
        if result["error"]:
            # The run was stopped before a step (a stop request, a pause, a
            # shared drive that is away) and the video is still where it was.
            # That is why it is here, so that is what the line says -- not
            # "left in Processing", which hid the reason.
            result["hold_reason"] = result["error"]
        elif wait:
            # "It goes on once they are imported" was said here. Nothing
            # moves it on a machine with no automatic watcher: the check runs
            # again at the next pass, so the press is named.
            from mousereach.review.after_release import RUN_AGAIN
            result["hold_reason"] = ("waiting for its hand scores"
                                     + (f" ({wait.get('error')})" if wait.get("error") else "")
                                     + f". Once they are imported, {RUN_AGAIN} or run it "
                                       f"here again: the check then runs again (the "
                                       f"automatic watcher, when it runs, does that by "
                                       f"itself)")
        elif orch._held_for_refused_route(video_id):
            result["hold_reason"] = ("its review-queue folder is in the way; see "
                                     "'Folders left for a person' on the Review Queues tab, "
                                     "then run it here again")
        else:
            result["hold_reason"] = final.get("error_message") or "left in Processing"
        _p("held", result["hold_reason"])
    elif state == "failed":
        result["error"] = final.get("error_message") or "failed"
        _p("failed", result["error"])
    elif not result["error"]:
        # Stopped without moving on (e.g. the intake found the video claimed
        # by another machine, or filing waits out an earlier failure): say
        # which step and what the record says, never only the state.
        if stalled is not None:
            work_type, after = stalled
            result["error"] = (f"its '{work_type}' step did not move it on (watcher state "
                               f"still '{state}'): {after.get('error_message') or 'see the log above'}")
            _p("stopped", result["error"])
        else:
            _p("stopped", f"watcher state now '{state}'")
    return result


# ---------------------------------------------------------------------------
# A SINGLE MACHINE (watcher.mode "standalone"): the cut and the pose first.
#
# WHY: on a single machine a chosen video may not be posed yet (it waits in
# the shared singles folder or this machine's pose queue), or may be a whole
# multi-animal recording in the intake folder. The processing machine never
# poses, so run_one_video would refuse such a video ("no pose yet; the pose
# is made on a graphics-card PC") -- on a single machine there is no other PC.
# The posing half's OWN handlers do it here (DLCOrchestrator._dispatch_work,
# the same calls its watcher makes): adopt the single, pose it, hand the pose
# on to the posed folder; for a recording, cut it. Then the processing half
# runs as for any posed video. Nothing here runs a step itself.
# ---------------------------------------------------------------------------

# Posing-half state -> its work type (DLCOrchestrator._select_work_item).
POSE_WORK_FOR_STATE = {
    "validated": "adopt_single",
    "dlc_queued": "single_dlc",
    "dlc_complete": "stage_to_nas",
}


def _posing_half(full_cfg):
    """The posing half of a single machine, on its own database."""
    from mousereach.watcher.db import WatcherDB
    from mousereach.watcher.orchestrator import DLCOrchestrator
    from mousereach.watcher.standalone import split_config
    pose_cfg = split_config(full_cfg)[0]
    return DLCOrchestrator(pose_cfg, WatcherDB(Path(pose_cfg.db_path)))


def _pose_on_this_machine(video_id: str, full_cfg, _p,
                          put_back_first: bool = True) -> Optional[str]:
    """Pose ``video_id`` with the posing half if it has no pose yet. None when
    the processing half can go on (posed and handed on now, or the posing half
    has nothing to do for it); else why not (nothing more was run).

    ``put_back_first`` False while a lane is working: the posing half's put-back
    also sets local copies of finished videos aside, and must not look at the
    processing folder while another process is filing from it."""
    try:
        orch = _posing_half(full_cfg)
    except Exception as e:
        return f"the posing half of this machine could not start ({e}); nothing was run."
    db = orch.db
    # A pose an interrupted run left 'dlc_running' is put back first, by the
    # posing half's own start-up put-back, which stops a leftover pose worker
    # before it requeues the video (module docstring).
    put_back = (_put_back_interrupted_work(orch) if put_back_first
                else _run_lock is not None)      # done earlier in this run
    row = db.get_video(video_id)
    if row is None:
        # Not known yet: the posing half's own scan registers new videos in the
        # shared singles folder and in this machine's pose queue.
        _p("pose", "looking for it in the singles folder and the pose queue (the watcher's scan)")
        try:
            orch._scan_phase()
        except Exception as e:
            logger.warning(f"posing-half scan failed: {e}")
        row = db.get_video(video_id)
    if row is None:
        return None                 # nothing to pose here: posed already, or not a single
    for _ in range(len(POSE_WORK_FOR_STATE) + 1):
        row = db.get_video(video_id) or {}
        state = row.get("state")
        work = POSE_WORK_FOR_STATE.get(state)
        if work is None:
            break
        if orch._run_once_blocked(f"before its '{work}' step"):
            return (f"stopped before its '{work}' step: {_blocked_says(orch)}. Nothing "
                    f"more was run.")
        _p("pose", f"{work} (the posing half's own step)")
        orch._dispatch_work({"type": work, "id": video_id, "data": row})
        after = db.get_video(video_id) or {}
        if after.get("state") == state:
            return (f"its '{work}' step did not move it on (state still '{state}'): "
                    f"{after.get('error_message') or 'see the log'}")
    state = (db.get_video(video_id) or {}).get("state")
    if state == "failed":
        return (f"posing failed: {(db.get_video(video_id) or {}).get('error_message') or '?'} "
                f"(this machine needs an NVIDIA graphics card and the DLC model named "
                f"in its settings).")
    if state == "dlc_running":
        # With the lock held the put-back has run, so a video still here is
        # one it could not move. "It is being posed right now" was said here,
        # and was untrue whenever no watcher was running.
        return (f"its record says a pose of it was started and never finished (state "
                f"'dlc_running'). {_NOT_PUT_BACK}" if not put_back else
                f"its record still says a pose of it is running (state 'dlc_running') "
                f"after this run tried to put it back; see the log. Nothing more was run.")
    return None


def is_recording(video) -> bool:
    """True for a file in the intake folder of multi-animal recordings."""
    from mousereach.config import Paths
    p = Path(str(video))
    return bool(p.suffix) and _inside(p.parent, getattr(Paths, "MULTI_ANIMAL_SOURCE", None))


def cut_recording(video, progress: Optional[Callable[[str, str], None]] = None) -> Dict:
    """Cut one chosen multi-animal recording on a single machine, with the
    posing half's own handler. Returns ``{"children": [video ids], "refused":
    why or None}``; the children are then run one by one with run_one_video.
    Never raises."""
    out = {"children": [], "refused": None}

    def _p(stage, msg=""):
        if progress:
            try:
                progress(stage, msg)
            except Exception:
                pass

    name = Path(str(video)).name
    try:
        from mousereach.config import WatcherConfig
        from mousereach.watcher.standalone import STANDALONE
        cfg = WatcherConfig.load()
        if getattr(cfg, "mode", None) != STANDALONE:
            out["refused"] = (f"{name} is a multi-animal recording. Recordings are cut on "
                              f"a graphics-card PC (or a single machine); press 'Run the "
                              f"pipeline now' there.")
            return out
        from mousereach.watcher import singleton
        lock = singleton.acquire_watcher_lock()
        if lock is None:
            out["refused"] = "A watcher is already running on this machine; it cuts the recording by itself."
            return out
        global _run_lock
        _run_lock = lock
        try:
            # Before anything is cut: is there a watcher database for the
            # videos this recording becomes (run_one_video would otherwise
            # refuse each of them after the cut)?
            why = _database_refusal(lock)
            if why:
                out["refused"] = why
                return out
            orch = _posing_half(cfg)
            if orch._run_once_blocked("before cutting"):
                out["refused"] = f"Nothing was cut: {_blocked_says(orch)}."
                return out
            # A recording an interrupted run left 'cropping' is put back to
            # 'stable' first (module docstring), so it is cut below instead of
            # being refused as "not ready".
            _put_back_interrupted_work(orch)
            row = orch.db.get_collage(name)
            if row is None or row.get("state") not in ("stable", "cropped"):
                _p("cut", "registering it (the watcher's scan)")
                orch._scan_phase()
                row = orch.db.get_collage(name)
            if row is None:
                out["refused"] = (f"{name} is not registered as a recording: check that it "
                                  f"is in Unanalyzed/Multi-Animal and named "
                                  f"YYYYMMDD_<animals>_<tray><run>.mp4 (a misnamed file is "
                                  f"moved to Processing/Quarantine).")
                return out
            state = row.get("state")
            if state == "stable":
                _p("cut", "cutting it into single-animal videos (the posing half's own step)")
                orch._dispatch_work({"type": "collage", "id": name, "data": row})
                state = (orch.db.get_collage(name) or {}).get("state")
            if state == "cropping":
                out["refused"] = (f"{name} was part-way through being cut when a run "
                                  f"stopped (state 'cropping') and could not be put back; "
                                  f"see the log. Nothing was cut. Press 'Run the pipeline "
                                  f"now' on the Run Pipeline tab, or run it here again.")
                return out
            if state not in ("cropped", "stable"):
                out["refused"] = (f"{name} is not ready to cut (state '{state}'): a "
                                  f"recording is cut once it has stopped changing for "
                                  f"{getattr(cfg, 'stability_wait_seconds', 60)} s. Run it "
                                  f"again after that.")
                return out
            out["children"] = [c["offspring_stem"] for c in orch._expected_children(name)]
            _p("cut", f"{len(out['children'])} single-animal video(s)")
        finally:
            _run_lock = None
            singleton.release_watcher_lock(lock)
    except Exception as e:
        logger.exception("cut_recording failed")
        out["refused"] = f"could not cut {name}: {e}"
    return out


# ---------------------------------------------------------------------------
# SEVERAL CHOSEN VIDEOS IN PIPELINE LANES (watcher/lanes.py).
#
# WHY: a chosen list ran one video after another while the machine's other
# cores waited. The lanes are the watcher's own (ProcessingOrchestrator._lane_
# pool, _lane_submit, _lane_event: notes, attention lists, a lane that dies or
# cannot start). This process keeps what lanes.py leaves with the watcher: the
# lock, every refusal, the take-back of a finished review, the pose and the
# intake; only 'pipeline' and 'archive' steps of the chosen videos go to a lane.
# Nothing is ever picked from the watcher's queue, so nothing else can run.
# ---------------------------------------------------------------------------

def lanes_setting() -> int:
    """watcher.pipeline_lanes of this machine: what a run of chosen videos
    uses unless told otherwise. 1 when the settings cannot be read, and with
    "auto" (which is the watcher's own control of its drain: a run by hand
    takes more than one only when a number says so)."""
    try:
        from mousereach.config import WatcherConfig, pipeline_lanes_from
        lanes = pipeline_lanes_from(getattr(WatcherConfig.load(), "pipeline_lanes", 1),
                                    warn=False)
        return 1 if lanes == "auto" else lanes
    except Exception:
        return 1


class _LaneLogRelay(logging.Handler):
    """_VideoLogRelay for several videos at once. It sits on the root logger:
    that is where a lane's log records are handed to (lanes.LanePool), as
    well as where this process's own arrive."""

    def __init__(self, reporters: Dict[str, Callable]):
        super().__init__(level=logging.INFO)
        # A whole id: the run number must not match the start of a longer one.
        self._who = [(re.compile(re.escape(vid) + r"(?!\d)"), say)
                     for vid, say in reporters.items()]

    def emit(self, record):
        try:
            msg = record.getMessage()
            for pattern, say in self._who:
                if pattern.search(msg):
                    say("watcher", msg)
        except Exception:
            pass


class _Interrupt:
    """Ctrl+C during a run in lanes: the first one stops new steps and lets the
    ones in hand finish (a lane ignores Ctrl+C, as under the watcher), a second
    one ends them. Only a main thread can take the signal; a window's run is
    on another thread and has no Ctrl+C."""

    def __init__(self):
        self.asked = False
        self._was = None

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            self._was = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *exc):
        if self._was is not None:
            signal.signal(signal.SIGINT, self._was)

    def _handle(self, signum, frame):
        if self.asked:
            raise KeyboardInterrupt
        self.asked = True
        print("Ctrl+C: no new step is started; the steps in hand are finished first. "
              "Ctrl+C again ends them (their videos are put back).", flush=True)


def _run_in_lanes(videos, n_lanes: int, progress) -> list:
    """Run ``videos`` (at least two different ones) with up to ``n_lanes`` of
    them in a pipeline lane at once. One run_one_video summary per video, in
    the order chosen; a video named twice is run once."""
    items, seen = [], set()
    for video in videos:
        video_id = video_id_of(video)
        result = _new_result(video_id)

        def say(stage, msg, video_id=video_id):
            if progress:
                progress(f"{video_id} {stage}", msg)    # several run at once

        _p, _refuse = _reporters(result, say)
        why = where_refusal(video)
        if why:
            _refuse(why)
        elif video_id.lower() in seen:
            _p("chosen", "named more than once; it is run once")
            continue
        else:
            seen.add(video_id.lower())
        items.append({"id": video_id, "video": video, "result": result,
                      "p": _p, "refuse": _refuse, "steps": 0, "state": None})
    todo = [it for it in items if not it["result"]["refused"]]
    results = [it["result"] for it in items]
    if not todo:
        return results

    def refuse_all(why):
        for it in todo:
            it["refuse"](why)
        return results

    global _run_lock
    try:
        why, cfg, full_cfg, single_machine = _machine_refusal()
        if why:
            return refuse_all(why)
        from mousereach.watcher import singleton
        why, lock = _take_run_lock()
        if why:
            return refuse_all(why)
        _run_lock = lock
        # The lanes hand their log records to the root logger's handlers as
        # they are when the lanes start, so the relay goes on first.
        relay = _LaneLogRelay({it["id"]: it["p"] for it in todo})
        root_logger = logging.getLogger()
        package_logger = logging.getLogger("mousereach")
        old_levels = root_logger.level, package_logger.level
        root_logger.addHandler(relay)
        for each in (root_logger, package_logger):
            if each.getEffectiveLevel() > logging.INFO:
                each.setLevel(logging.INFO)
        try:
            why = _database_refusal(lock)
            if why:
                return refuse_all(why)
            _drive_in_lanes(todo, cfg, full_cfg, single_machine, n_lanes)
        finally:
            root_logger.setLevel(old_levels[0])
            package_logger.setLevel(old_levels[1])
            root_logger.removeHandler(relay)
            _run_lock = None
            singleton.release_watcher_lock(lock)
    except Exception as e:
        logger.exception("run of chosen videos in lanes failed")
        for it in todo:
            r = it["result"]
            if not (r["done"] or r["held"] or r["refused"] or r["error"]):
                r["error"] = f"the run stopped ({e})"
                it["p"]("error", r["error"])
    return results


def _drive_in_lanes(todo, cfg, full_cfg, single_machine, n_lanes: int) -> None:
    """The laned run, under the watcher lock (_run_in_lanes)."""
    from mousereach.watcher import lanes, singleton
    from mousereach.watcher.db_location import open_watcher_db_or_say_why
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    from mousereach.config import require_processing_root

    db, _reason, says = open_watcher_db_or_say_why()
    if db is None:
        for it in todo:
            it["refuse"](f"The video was not run: {says}")
        return
    cfg = copy.copy(cfg)
    cfg.pipeline_lanes = min(n_lanes, len(todo))
    orch = ProcessingOrchestrator(cfg, db)
    # A run by hand writes no node status (run_one_video writes none either):
    # it would be left saying "working" after the run had ended.
    orch._report_node_status = lambda *a, **k: None
    if orch._run_once_blocked("before starting"):
        for it in todo:
            it["refuse"](f"The video was not run: {_blocked_says(orch)}.")
        return
    if not _put_back_interrupted_work(orch):
        orch._score_waits = orch._restore_score_waits()

    pool = None
    waiting = deque(todo)        # not looked at yet
    started = deque()            # ready, their next step not yet started
    in_lane: Dict[str, dict] = {}
    stop_at = None

    with _Interrupt() as interrupt:
        def blocked(when):
            if interrupt.asked:
                return "Ctrl+C was pressed"
            return _blocked_says(orch) if orch._run_once_blocked(when) else None

        def lost(it, why):
            """Ended without the usual account: the step itself did not end."""
            state = (db.get_video(it["id"]) or {}).get("state")
            it["result"].update(state_after=state, error=why)
            it["p"]("failed", why)

        def look_at(it):
            """A chosen video's turn: everything before its first step."""
            try:
                left = singleton.stop_flag_left(require_processing_root() / "watcher_stop.flag")
            except Exception:
                left = None
            if left:
                it["refuse"](singleton.stop_flag_message(*left))
                return
            why = blocked("before starting")
            if why:
                it["refuse"](f"The video was not run: {why}.")
                return
            if single_machine and not queue_holding(it["id"]):
                why = _pose_on_this_machine(it["id"], full_cfg, it["p"],
                                            put_back_first=not in_lane)
                if why:
                    it["refuse"](why)
                    return
            if _ready_to_run(it["id"], orch, db, it["result"], it["p"], it["refuse"]) is None:
                started.append(it)

        def end(it, stalled=None):
            _account(it["id"], orch, db, it["result"], it["p"], stalled)

        def step(it):
            """Start the next step of a video, as run_one_video's loop does:
            in a lane if it may run there, else here."""
            row = db.get_video(it["id"]) or {}
            state = row.get("state")
            work_type = WORK_FOR_STATE.get(state)
            if work_type is None or it["steps"] >= _MAX_STEPS or it["result"]["error"]:
                return end(it)
            why = blocked(f"before its '{work_type}' step")
            if why:
                it["result"]["error"] = f"stopped before its '{work_type}' step: {why}"
                return end(it)
            it["steps"] += 1
            it["state"] = state
            it["p"](work_type, "running")
            work = {"type": work_type, "id": it["id"], "data": row}
            if work_type in lanes.LANE_WORK_TYPES and orch._pipeline_lanes() > 1:
                orch._start_picked_item(work)
                if orch._lane_submit(pool, work):
                    in_lane[it["id"]] = it
                    return
            orch._dispatch_work(work)
            moved_on(it, work_type)

        def moved_on(it, work_type):
            after = db.get_video(it["id"]) or {}
            if after.get("state") == it["state"]:
                end(it, (work_type, after))
            else:
                started.appendleft(it)    # finish a video before the next one

        def take(events):
            for event in events:
                res = orch._lane_event(event)
                it = in_lane.pop(res["work"].get("id"), None)
                if it is None:
                    continue
                if not res["counted"]:
                    started.appendleft(it)          # not started: it runs here
                    it["steps"] -= 1
                elif event.get("kind") == "crashed":
                    how = ("was ended because it was still busy long after the stop"
                           if event.get("after_stop") else
                           f"ended unexpectedly (exit code {event.get('exitcode')})")
                    lost(it, f"the pipeline lane doing its '{res['work']['type']}' step "
                             f"{how}; the video was put back to be done again. Run it "
                             f"here again")
                elif res["error"]:
                    lost(it, res["error"].strip().splitlines()[0])
                else:
                    moved_on(it, res["work"]["type"])

        try:
            pool = orch._lane_pool()
            while waiting or started or in_lane:
                if pool.busy():
                    take(pool.poll(0.0))
                free = orch._pipeline_lanes() <= 1 or pool.free_lanes()
                if free and (started or waiting):
                    act, queue = (step, started) if started else (look_at, waiting)
                    it = queue.popleft()
                    try:
                        act(it)
                    except Exception as e:
                        logger.exception("chosen video %s", it["id"])
                        lost(it, str(e))
                    continue
                if not in_lane:
                    continue
                if interrupt.asked or orch._stop_requested():
                    # As the watcher's drain: items in hand are waited for, but
                    # not for ever (lanes.STOP_WAIT_S says why).
                    stop_at = stop_at or time.monotonic()
                    if time.monotonic() - stop_at >= lanes.STOP_WAIT_S:
                        pool.end_after_stop()
                take(pool.poll(lanes.POLL_S))
        finally:
            if pool is not None:
                if pool.busy():          # left only by an error or a second Ctrl+C
                    pool.end_after_stop()
                    while pool.busy():
                        take(pool.poll(lanes.POLL_S))
                pool.shutdown()


def run_chosen_videos(videos, progress: Optional[Callable[[str, str], None]] = None,
                      lanes: Optional[int] = None) -> list:
    """Run each chosen file through the watcher's own steps: a recording in the
    intake folder is cut first (single machine) and each of its videos run;
    every other file goes to run_one_video. Returns one run_one_video summary
    per video (a refused recording gives one summary carrying the refusal).
    The Run Pipeline tab's "Run chosen videos..." calls this.

    ``lanes``: how many videos may be in the pipeline at once (None: the
    watcher.pipeline_lanes setting). With 1, or a single video to run, they
    run one after another in this process."""
    from mousereach.config import pipeline_lanes_from
    n_lanes = lanes_setting() if lanes is None else pipeline_lanes_from(lanes)
    results = []
    if n_lanes > 1:
        # Recordings are cut first, one at a time; their videos join the list.
        chosen = []
        for v in videos:
            if not is_recording(v):
                chosen.append(v)
                continue
            cut = cut_recording(v, progress)
            if cut["refused"]:
                results.append({"video": Path(str(v)).name, "refused": cut["refused"],
                                "stages": [], "held": None, "error": None, "done": False})
            else:
                chosen.extend(cut["children"])
        if len({video_id_of(v).lower() for v in chosen}) > 1:
            return results + _run_in_lanes(chosen, n_lanes, progress)
        videos = chosen
    for v in videos:
        if is_recording(v):
            cut = cut_recording(v, progress)
            if cut["refused"]:
                results.append({"video": Path(str(v)).name, "refused": cut["refused"],
                                "stages": [], "held": None, "error": None, "done": False})
                continue
            for child in cut["children"]:
                results.append(run_one_video(child, progress=progress))
            continue
        results.append(run_one_video(v, progress=progress))
    return results


def main(argv=None) -> int:
    """mousereach-run-videos <file> [<file> ...]: run chosen videos now, through
    the watcher's own steps (run_chosen_videos). The command-line twin of the
    Run Pipeline tab's "Run chosen videos..." button."""
    import argparse
    ap = argparse.ArgumentParser(
        prog="mousereach-run-videos",
        description=("Run chosen videos now, through the watcher's own steps and checks "
                     "(take in, segmentation, reaches, outcomes, causal reach, quality "
                     "check, hand-score comparison when hand scores are set up, review "
                     "gate, kinematics, filing). On a single machine a video with no pose "
                     "yet is posed first, and a multi-animal recording in the intake "
                     "folder is cut first. A video in a review queue whose review is "
                     "finished is taken back and run. Not run (the reason is printed): a "
                     "filed video (filed is final), a video whose review is not finished, "
                     "a crystallized one, or anything while a watcher runs on this "
                     "machine. Only the chosen videos are run: nothing else waiting is "
                     "touched. Everything waiting: mousereach-watch --once."))
    ap.add_argument("videos", nargs="+", help="video files (or video names)")
    ap.add_argument("--lanes", type=_lanes_argument, metavar="N",
                    help=(f"how many of the chosen videos are in the pipeline and filing "
                          f"steps at once, 1 to {MAX_PIPELINE_LANES}, each in its own "
                          f"process (default: the watcher.pipeline_lanes setting, here "
                          f"{lanes_setting()}). 1, or one video: one after another. Taking "
                          f"back reviews, posing and taking in stay one at a time. "
                          f"Ctrl+C: the steps in hand finish, nothing new starts. "
                          f"Example: mousereach-run-videos --lanes 4 A.mp4 B.mp4 C.mp4"))
    args = ap.parse_args(argv)
    bad = 0
    for r in run_chosen_videos(args.videos, lanes=args.lanes,
                               progress=lambda st, msg: print(f"  {st}: {_ascii(msg)}")):
        line = chosen_summary_line(r)
        print(_ascii(line))
        if not (r.get("done") or r.get("held")):
            bad += 1
    return 1 if bad else 0


def _lanes_argument(text: str) -> int:
    """--lanes: a whole number within watcher.pipeline_lanes' own bounds. A
    number typed now is refused rather than read as something else."""
    import argparse
    try:
        n = int(text)
    except ValueError:
        n = 0
    if not 1 <= n <= MAX_PIPELINE_LANES:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a whole number from 1 to {MAX_PIPELINE_LANES}")
    return n


def chosen_summary_line(r: dict) -> str:
    """One line saying what happened to one chosen video (run_one_video's summary)."""
    v = r.get("video") or "?"
    if r.get("refused"):
        return f"[NOT RUN] {v}: {r['refused']}"
    if r.get("done"):
        return f"[OK] {v}: filed"
    if r.get("held"):
        line = f"[HELD] {v}: {r.get('hold_reason') or r['held']}"
        if r["held"] in ("triage", "deep_review"):
            # In a review queue: the tab to review it on, and what takes it
            # back afterwards (true with or without the automatic watcher).
            from mousereach.review.after_release import AFTER_REVIEW
            queue = "re-segmentation" if r["held"] == "deep_review" else "triage"
            line += (f". It is in the {queue} queue: review it from the Review Queues "
                     f"tab. {AFTER_REVIEW}")
        return line
    if r.get("error"):
        if r.get("state_after") not in (None, "failed"):
            # Stopped, not failed (a stop request, a pause or a drive that is
            # away before a step; a step that did not move the video on): the
            # reason already says what ends it. Advice about a failed video's
            # retries would be untrue here.
            return f"[FAIL] {v}: {r['error']}"
        # A failure names both presses that run the video again, and how they
        # differ (the whole pass waits; this button does not).
        return (f"[FAIL] {v}: {r['error']}. To run it again: choose it with 'Run chosen "
                f"videos...' (mousereach-run-videos), which gives a failed video its "
                f"retries back and runs it at once; 'Run the pipeline now' "
                f"(mousereach-watch --once) retries a failed video by itself one hour "
                f"after it failed, up to the retry limit (watcher.max_retries).")
    return f"[?] {v}: now '{r.get('state_after')}'"


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


__all__ = ["run_one_video", "run_chosen_videos", "chosen_summary_line", "cut_recording", "is_recording",
           "where_refusal", "state_refusal", "queue_holding", "lanes_setting",
           "video_id_of", "WORK_FOR_STATE"]

"""Pipeline lanes: several videos through the pipeline at the same time.

WHY THIS EXISTS
---------------
The processing watcher's drain (ProcessingOrchestrator, watcher.drain_seconds)
ran the ready videos one after another in the watcher's own process. On a node
with a backlog that is one video's outcome detection, routing or filing at a
time on a machine with dozens of free cores: measured from the processing
server's log, a drain of 300 s got through 11 to 30 items (about 16 s each).
``watcher.pipeline_lanes`` N (default 1) lets a drain hand up to N of its
'pipeline' and 'archive' items to N worker processes at once.

WHAT A LANE IS
--------------
One worker PROCESS (not a thread), started once with the multiprocessing
"spawn" method and kept for the watcher's life. It runs the very same code the
watcher runs for an item -- ``_run_work_item`` of a ProcessingOrchestrator
(LaneWorkerOrchestrator below) -- on one video at a time, with its own
connection to the watcher's local database. WHY processes: the per-video steps
are mostly Python and numpy on the CPU (outcome detection alone is 12 to 20 s a
video), so threads would wait on each other for the interpreter lock; and the
steps keep module-level state (a cached open video in the outcome detector,
model caches) that was written for one video at a time in a process. In a
process of its own each lane has its own copy of all of it.

WHAT STAYS WITH THE WATCHER (the parent process), and why
---------------------------------------------------------
  * Picking. Only the parent picks, with the same pick order as always, and a
    video that a lane holds is left out of every pick
    (ProcessingOrchestrator._held_by_lanes): no two lanes ever hold one video, and
    the video is in exactly one place.
  * The scan phase, intake, re-runs of filed videos ('reprocess') and the
    review return: unchanged, in the parent, between drains. A drain waits for
    every lane to finish before it ends, so a scan never runs beside a lane.
  * The in-memory notes the pick reads: videos held for their hand scores
    (_score_waits), refused routes (_route_refusals, _refused_after_analysis)
    and filing back-offs (_archive_backoff). Before an item the parent hands
    the lane the video's own entries; afterwards the lane hands back what they
    became, and the parent takes them over (put_video_state).
  * The attention lists those notes are written into: the hand-score list is
    rewritten whole from _score_waits, so a lane writing its own (one video's)
    view would wipe the others' items. A lane only marks the list as changed;
    the parent rewrites it from its full notes (and the waiting-for-pose and
    failed re-run lists, which are rebuilt from the database).
  * The node status report on the shared drive (one writer, the parent).
  * The log file. A lane sends its log records to the parent through a queue
    and the parent's own handlers write them, so the rotating watcher.log has
    one writer.

WHAT LANES SHARE, and how each is kept safe
-------------------------------------------
  * The local watcher database: one connection per lane; each row is one
    video's, and only the lane holding the video writes it.
  * The shared central database and the version index: SQLite with a busy
    timeout; short writes keyed by video.
  * pipeline_index.json: saved under its own lock file, merging only the
    entries the saver changed (mousereach.index.PipelineIndex.save).
  * The local notes pipeline_versions.last_good.json and
    shared_drive_origin.json: replaced in one step (fsutil.write_text_atomic).
  * A video's own files in Processing, the review queues and Analyzed: only
    the lane holding the video touches them.

A LANE THAT DIES
----------------
A lane process that ends while it holds an item (a crash of the interpreter, a
kill) is noticed by the parent within a second or two, logged as an ERROR, and
the video is put back exactly as startup recovery would put it back
(BaseOrchestrator._ORPHANED_VIDEO_STATES: a filing in hand back to
'processed'; a video in 'processing' is picked up again as it is). It is left
out of the rest of that drain; if a lane dies on the same video a second time
the video is marked failed, so the failed-video retry (an hour's wait, at most
watcher.max_retries tries) takes it from there instead of a crash every drain.
The other lanes go on; the dead lane is started again for the next item.

After a stop the drain waits for the lanes' items, but at most STOP_WAIT_S: a
lane still busy then is ended and its video put back the same way (it does not
count as a death of that video), so a hung lane cannot hold a stopped watcher.

A lane also watches its parent: when the watcher process ends (a stop, or the
stop watchdog's exit on a dead drive) the lane ends with it, so no orphaned
lane goes on working on a video the next watcher will put back.

Docs: docs/PIPELINE_AS_BUILT.md, section "pipeline lanes".
"""
from __future__ import annotations

import logging
import logging.handlers
import multiprocessing
import os
import queue as queue_module
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# The work types a lane runs. 'pipeline' (the steps of a video already in the
# local Processing folder, including the failed-video retry) and 'archive'
# (filing a finished video). Every other type -- 'intake' (the gate that
# admits new videos) and 'reprocess' (a filed video copied back down) -- is
# run by the watcher itself, as before.
LANE_WORK_TYPES = ("pipeline", "archive")

# How long the parent waits for a lane's result before it looks again at the
# lanes' health, the stop flag and the clock.
POLL_S = 1.0

# How long shutdown waits for a lane to finish its item and exit before it is
# ended by force. A lane is idle at shutdown (a drain waits for every lane
# before it ends); this only matters for a lane that hangs.
SHUTDOWN_WAIT_S = 30.0

# After a stop (the stop flag, or the watcher shutting down) a drain waits for
# the items the lanes hold -- an item in hand is finished, not cut off -- but
# for at most this long. A lane still busy then is taken to be hung: its
# process is ended and its video put back exactly as after a lane that died
# (or as startup recovery would), without counting towards "died twice". WHY
# a limit: the drain waited with no limit, so one hung lane held a stopped
# watcher for ever. WHY this long: the limit must sit well above the longest
# LIVE item, or a stop cuts real work off part-way -- a filing in the middle
# of its copies to the shared drive, a route in the middle of moving a
# video's files into a review queue (which leaves them in the queue's hidden
# build folder for a person to find). Items measured one at a time in the
# processing watcher's own log: analysis about 20 s (longest 90 s), filing
# about 40 s (one in a hundred over 4 minutes, longest over 6 minutes), and
# lanes running side by side share the drive, so each takes longer. Ten
# minutes is the stop watchdog's own grace (shared_drive.StopWatchdog), the
# time after which the watcher is taken to be stuck rather than busy.
STOP_WAIT_S = 600.0


# ---------------------------------------------------------------------------
# Where the folders are: the parent's, applied in every lane
# ---------------------------------------------------------------------------

def paths_snapshot() -> dict:
    """The parent's view of where everything is: mousereach.config's
    PROCESSING_ROOT and NAS_DRIVE and every upper-case attribute of
    config.Paths. WHY sent to the lane instead of letting it read the settings
    itself: a lane must act on exactly the folders the watcher acts on, even
    if the settings file changed since the watcher started (the watcher reads
    it once, at its start)."""
    from mousereach import config
    snap = {"module": {}, "paths": {}}
    for name in ("PROCESSING_ROOT", "NAS_DRIVE"):
        snap["module"][name] = getattr(config, name, None)
    for name in dir(config.Paths):
        if not name.isupper() or name.startswith("_"):
            continue
        value = getattr(config.Paths, name, None)
        if value is None or isinstance(value, (Path, str, bool, int, float)):
            snap["paths"][name] = value
    return snap


def apply_paths_snapshot(snap: dict) -> None:
    """Make this process's mousereach.config say what the parent's said."""
    from mousereach import config
    for name, value in (snap.get("module") or {}).items():
        setattr(config, name, value)
    for name, value in (snap.get("paths") or {}).items():
        setattr(config.Paths, name, value)


# ---------------------------------------------------------------------------
# The in-memory notes about one video that the pick reads
# ---------------------------------------------------------------------------

def video_state_of(orch, video_id: str) -> dict:
    """The entries ``orch`` keeps about ``video_id`` in the in-memory notes the
    pick reads (module docstring). Plain values, so they cross processes."""
    wait = (getattr(orch, "_score_waits", None) or {}).get(video_id)
    return {
        "score_wait": dict(wait) if wait is not None else None,
        "route_refusal": (getattr(orch, "_route_refusals", None) or {}).get(video_id),
        "refused_after_analysis": video_id in (getattr(orch, "_refused_after_analysis", None)
                                               or set()),
        "archive_backoff": (getattr(orch, "_archive_backoff", None) or {}).get(video_id),
    }


def put_video_state(orch, video_id: str, state: dict) -> None:
    """Make ``orch``'s notes about ``video_id`` say ``state`` (video_state_of):
    an entry that is None is removed, any other is set. Notes about other
    videos are not touched."""
    if not hasattr(orch, "_score_waits") or orch._score_waits is None:
        orch._score_waits = {}
    if not hasattr(orch, "_route_refusals") or orch._route_refusals is None:
        orch._route_refusals = {}
    if not hasattr(orch, "_refused_after_analysis") or orch._refused_after_analysis is None:
        orch._refused_after_analysis = set()
    if not hasattr(orch, "_archive_backoff") or orch._archive_backoff is None:
        orch._archive_backoff = {}
    for attr, key in (("_score_waits", "score_wait"), ("_route_refusals", "route_refusal"),
                      ("_archive_backoff", "archive_backoff")):
        value = state.get(key)
        store = getattr(orch, attr)
        if value is None:
            store.pop(video_id, None)
        else:
            store[video_id] = dict(value) if isinstance(value, dict) else value
    if state.get("refused_after_analysis"):
        orch._refused_after_analysis.add(video_id)
    else:
        orch._refused_after_analysis.discard(video_id)


# ---------------------------------------------------------------------------
# The lane's own orchestrator
# ---------------------------------------------------------------------------

def _worker_class():
    """LaneWorkerOrchestrator, built on first use. WHY not at import: this
    module is imported by orchestrator.py, which it subclasses."""
    global _LaneWorkerOrchestrator
    if _LaneWorkerOrchestrator is not None:
        return _LaneWorkerOrchestrator
    from mousereach.watcher.orchestrator import BaseOrchestrator, ProcessingOrchestrator
    from mousereach.watcher.cycle_timer import CycleTimer

    class LaneWorkerOrchestrator(ProcessingOrchestrator):
        """The processing watcher's item code, in a lane process.

        Everything an item does is ProcessingOrchestrator's own code
        (``_run_work_item`` -> ``_dispatch_guarded`` -> the handler). Only what
        must have one writer is switched off here and left to the parent:
        the node status report and the three attention lists (they are only
        marked as changed, in ``dirty``)."""

        _is_lane_worker = True

        def __init__(self, config, db):
            # BaseOrchestrator.__init__ (router, hostname, state manager,
            # working folder, the shared-drive guard on failure marks), with
            # its start-up lines kept out of the log: the watcher said them.
            olog = logging.getLogger(BaseOrchestrator.__module__)
            was = olog.level
            olog.setLevel(logging.WARNING)
            try:
                BaseOrchestrator.__init__(self, config, db)
            finally:
                olog.setLevel(was)
            # What ProcessingOrchestrator.__init__ sets that an item reads.
            # Not its version scanner: that is the scan phase's, and it loads
            # a large cache file at construction.
            from mousereach.config import Paths
            self.staging_dir = Paths.DLC_STAGING
            self.processing_dir = Paths.PROCESSING
            self._reprocess_scanner = None
            self._review_return_min_s = 120
            self._retire_min_s = 3 * 3600
            self._last_review_return_mono = 0.0
            self._last_retire_mono = time.monotonic()
            self._shared_record_min_s = 30 * 60
            self._last_shared_record_mono = time.monotonic()
            self._score_waits = {}
            self.dirty = set()
            # The person at a recording machine is told by the watcher, once;
            # lanes say nothing on screen.
            from mousereach.watcher.record_notice import RecordNotices
            self._notices = RecordNotices(enabled=False)

        def _pipeline_lanes(self) -> int:
            return 1                      # a lane never hands work on

        def _report_node_status(self, state, reason=None) -> None:
            return None                   # the parent reports for the node

        def _write_score_attention(self) -> None:
            self.dirty.add("score")

        def _write_pose_attention(self) -> None:
            self.dirty.add("pose")

        def _write_failed_rerun_attention(self) -> None:
            self.dirty.add("failed_reruns")

        def run_lane_item(self, work: dict, state: dict) -> dict:
            """Run one item exactly as the watcher's loop runs it; return
            what happened and the video's notes afterwards."""
            vid = work.get("id")
            # Only this video's notes, as the parent knows them.
            self._score_waits = {}
            self._route_refusals = {}
            self._refused_after_analysis = set()
            self._archive_backoff = {}
            put_video_state(self, vid, state or {})
            self.dirty = set()
            self._cycle = CycleTimer()
            started = time.monotonic()
            accomplished, error = False, None
            try:
                # No video is started inside the recording window (the parent
                # asked before handing it over; this is the lane's own look).
                why = self._recording_abort_reason()
                if why:
                    logger.info("%s: not started in the lane: %s", vid, why)
                else:
                    accomplished = self._run_work_item(work)
            except BaseException as e:            # noqa: BLE001 -- reported, not swallowed
                error = "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc())
            finally:
                release_open_video()
            return {"accomplished": accomplished, "error": error,
                    "state": video_state_of(self, vid), "dirty": sorted(self.dirty),
                    "seconds": time.monotonic() - started}

    _LaneWorkerOrchestrator = LaneWorkerOrchestrator
    return LaneWorkerOrchestrator


_LaneWorkerOrchestrator = None


def release_open_video() -> None:
    """Close the outcome detector's cached open video (cv_artifact_gate keeps
    the last video it read open until the next one). WHY after every item
    when lanes are in use: the video may be filed next by a DIFFERENT process,
    and Windows refuses to move a file another process holds open -- the
    filing would fail and wait out its back-off. Closing it changes no result:
    the next video opens its own file anyway. Never raises.

    Only when the detector's module is already loaded: if the item never
    loaded it, no video is open, and importing it here (seconds, with OpenCV)
    would only delay the item's result -- and with it a stop."""
    import sys
    gate = sys.modules.get("mousereach.outcomes.v6_cascade.cv_artifact_gate")
    if gate is None:
        return
    try:
        gate.release_cap_cache()
    except Exception as e:
        logger.warning("Could not close the outcome detector's open video: %s", e)


# ---------------------------------------------------------------------------
# The lane process
# ---------------------------------------------------------------------------

def _end_with_parent() -> None:
    """End this lane at once when the watcher process ends (module
    docstring). A daemon thread waiting on the parent's handle."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def wait():
        try:
            multiprocessing.connection.wait([parent.sentinel])
        except Exception:
            return
        os._exit(3)

    threading.Thread(target=wait, name="end with the watcher", daemon=True).start()


def _lane_main(lane_no: int, task_q, result_q, log_q, init: dict) -> None:
    """A lane's whole life: set up, then one item at a time until told to stop
    (None on its queue)."""
    import multiprocessing.connection  # noqa: F401  (used by _end_with_parent)
    try:
        import signal
        # Ctrl+C in a console reaches every process of it: the watcher decides
        # what stops, and an item in hand is finished, never cut off.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(logging.handlers.QueueHandler(log_q))
    root.setLevel(init.get("log_level", logging.DEBUG))
    _end_with_parent()
    try:
        apply_paths_snapshot(init.get("paths") or {})
        setup = init.get("worker_setup")
        if setup is not None:
            setup()
        from mousereach.watcher.db import WatcherDB
        cls = _worker_class()
        orch = cls(init["config"], WatcherDB(Path(init["db_path"])))
    except BaseException as e:          # noqa: BLE001
        result_q.put({"kind": "start_failed", "lane": lane_no, "pid": os.getpid(),
                      "error": "%s: %s\n%s" % (type(e).__name__, e, traceback.format_exc())})
        return
    after_item = init.get("after_item")
    result_q.put({"kind": "ready", "lane": lane_no, "pid": os.getpid()})
    while True:
        task = task_q.get()
        if task is None:
            break
        work = task["work"]
        out = orch.run_lane_item(work, task.get("state"))
        out.update({"kind": "done", "lane": lane_no, "pid": os.getpid(),
                    "task_id": task["task_id"]})
        if after_item is not None:
            try:
                after_item(work, out)
            except Exception:
                pass
        result_q.put(out)


# ---------------------------------------------------------------------------
# The parent's side
# ---------------------------------------------------------------------------

class _Lane:
    def __init__(self, number: int):
        self.number = number
        self.process = None
        self.tasks = None
        self.task = None              # the task in hand, or None
        self.started_at = None        # monotonic, when the task was handed over
        self.ready = False            # the process has said it is set up
        self.ended_after_stop = False  # ended by LanePool.end_after_stop


class LanePool:
    """N lane processes and the parent's bookkeeping of them.

    ``init`` is what every lane is started with (see _lane_main): the folders
    (paths_snapshot), the watcher config, the database path, the log level,
    and optionally ``worker_setup`` / ``after_item`` (picklable callables run
    in the lane: tests use them to install their guards there).

    Events from ``poll``: dicts with "kind" "done" (a result), "crashed" (a
    lane ended holding a task: "task" is the task, "exitcode" its exit code) or
    "start_failed" (a lane could not set itself up)."""

    def __init__(self, lanes: int, init: dict):
        self.size = max(1, int(lanes))
        self.init = dict(init)
        self._ctx = multiprocessing.get_context("spawn")
        self._results = self._ctx.Queue()
        self._log_q = self._ctx.Queue()
        self._listener = logging.handlers.QueueListener(
            self._log_q, *logging.getLogger().handlers, respect_handler_level=True)
        self._listener.start()
        self._lanes = [_Lane(i + 1) for i in range(self.size)]
        self._next_task = 0
        self._closed = False
        self._pending: List[dict] = []

    # -- lanes ------------------------------------------------------------
    def _start(self, lane: _Lane) -> None:
        lane.tasks = self._ctx.Queue()
        lane.ready = False
        lane.ended_after_stop = False
        process = self._ctx.Process(
            target=_lane_main, args=(lane.number, lane.tasks, self._results,
                                     self._log_q, self.init),
            name="pipeline lane %d" % lane.number, daemon=True)
        # Recorded only once it runs: a process that could not be started is
        # no lane (the caller says so; shutdown must not wait for it).
        lane.process = None
        process.start()
        lane.process = process
        logger.info("Pipeline lane %d started (process %s)", lane.number, process.pid)

    def free_lanes(self) -> List[_Lane]:
        return [lane for lane in self._lanes if lane.task is None]

    def busy(self) -> List[_Lane]:
        return [lane for lane in self._lanes if lane.task is not None]

    def held_ids(self) -> set:
        return {lane.task["work"].get("id") for lane in self.busy()}

    def submit(self, work: dict, state: dict) -> dict:
        """Hand ``work`` to a free lane (started if it is not running).
        Returns the task. Raises RuntimeError when no lane is free."""
        if self._closed:
            raise RuntimeError("the lanes are shut down")
        free = self.free_lanes()
        if not free:
            raise RuntimeError("no free lane")
        lane = free[0]
        if lane.process is None or not lane.process.is_alive():
            self._start(lane)
        self._next_task += 1
        task = {"task_id": self._next_task, "work": work, "state": state}
        lane.task = task
        lane.started_at = time.monotonic()
        lane.tasks.put(task)
        return task

    # -- results ----------------------------------------------------------
    def _take(self, event: dict) -> Optional[dict]:
        """Book one message from a lane; the event to report, or None."""
        kind = event.get("kind")
        lane = self._lanes[event["lane"] - 1]
        if kind == "ready":
            lane.ready = True
            return None
        if kind == "start_failed":
            task, lane.task = lane.task, None
            event["task"] = task
            return event
        if kind == "done":
            if lane.task is not None and lane.task["task_id"] == event.get("task_id"):
                event["task"] = lane.task
                event["seconds_in_lane"] = time.monotonic() - (lane.started_at or time.monotonic())
                lane.task = None
                return event
        return None

    def poll(self, timeout: float = POLL_S) -> List[dict]:
        """Wait up to ``timeout`` for something to happen; return every event
        that has (results first, then lanes that died holding a task)."""
        events = []
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            left = deadline - time.monotonic()
            try:
                msg = self._results.get(timeout=max(0.0, left)) if not events else \
                    self._results.get_nowait()
            except queue_module.Empty:
                break
            ev = self._take(msg)
            if ev is not None:
                events.append(ev)
        for lane in self._lanes:
            if lane.task is None or lane.process is None or lane.process.is_alive():
                continue
            # Ended with a task in hand. Its result may still be in the queue
            # (written just before the end): take what is there first.
            try:
                while True:
                    ev = self._take(self._results.get(timeout=0.5))
                    if ev is not None:
                        events.append(ev)
            except queue_module.Empty:
                pass
            if lane.task is None:
                continue
            if not lane.ready:
                # Ended before it was set up: the lane's fault, not the
                # video's (the item never started).
                events.append({"kind": "start_failed", "lane": lane.number,
                               "task": lane.task, "pid": lane.process.pid,
                               "error": "the lane process ended while starting "
                                        "(exit code %s)" % lane.process.exitcode})
                lane.task = None
                lane.process = None
                continue
            events.append({"kind": "crashed", "lane": lane.number, "task": lane.task,
                           "exitcode": lane.process.exitcode,
                           "pid": lane.process.pid,
                           "after_stop": lane.ended_after_stop})
            lane.task = None
            lane.process = None
            lane.ended_after_stop = False
        return events

    def end_after_stop(self) -> List[int]:
        """End the process of every lane still holding an item (STOP_WAIT_S
        says when and why). Each is then reported by ``poll`` as "crashed"
        with "after_stop" True. Returns the lane numbers ended."""
        ended = []
        for lane in self._lanes:
            if lane.task is None or lane.process is None or not lane.process.is_alive():
                continue
            lane.ended_after_stop = True
            lane.process.terminate()
            lane.process.join(timeout=5)
            ended.append(lane.number)
        return ended

    # -- the end ----------------------------------------------------------
    def shutdown(self, wait_s: float = SHUTDOWN_WAIT_S) -> None:
        """Tell every lane to stop after its item, wait, then end any that
        did not. Idempotent."""
        if self._closed:
            return
        self._closed = True
        for lane in self._lanes:
            if lane.process is not None and lane.process.is_alive():
                try:
                    lane.tasks.put(None)
                except Exception:
                    pass
        deadline = time.monotonic() + wait_s
        for lane in self._lanes:
            if lane.process is None:
                continue
            lane.process.join(timeout=max(0.0, deadline - time.monotonic()))
            if lane.process.is_alive():
                logger.warning("Pipeline lane %d did not stop within %d s; ended by force",
                               lane.number, int(wait_s))
                lane.process.terminate()
                lane.process.join(timeout=5)
        try:
            self._listener.stop()
        except Exception:
            pass

"""The order of work on a single machine that runs on its own: posing first.

Posing needs the graphics card, so it always comes first. The processing half
takes NEW pipeline work (a posed video from Processing/Posed, a finished
review, a re-run of a filed video) only while the posing half says it has
nothing it can take, and at most ``watcher.idle_pipeline_batch`` of them before
the posing half has looked again. Videos already taken in are finished. When
neither half has anything, the machine is idle: said in the log on entering,
then every IDLE_LOG_EVERY_S, and written into its status report.

One PoseFirst is shared by the two halves of StandaloneOrchestrator.run (the
automatic watcher). A single pass (run_once) needs none: it poses first and
analyses afterwards.

ASCII-only log text.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime

logger = logging.getLogger(__name__)

POSING = "posing"
PIPELINE = "processing"
IDLE_LOG_EVERY_S = 1800


class PoseFirst:
    def __init__(self, batch: int, clock=time.monotonic):
        self.batch = max(1, int(batch))
        self._clock = clock
        self._lock = threading.RLock()
        self._pose_free = None      # None until the posing half's first look
        self._looks = 0             # how often the posing half has looked
        self._taken = 0             # new pipeline items in this batch
        self._looks_at_full = 0
        self._declined = set()      # pose items the handler would not start
        self._pose_gone = False
        self._pipeline_empty = False
        self._reports = {}
        self.idle_since = None
        self._idle_said = 0.0

    # -- the posing half ------------------------------------------------
    def pose_picked(self, work) -> None:
        """What the posing half's picker just returned (None: nothing)."""
        with self._lock:
            self._looks += 1
            free = work is None or (work.get("type"), work.get("id")) in self._declined
            self._pose_free = free
            if not free:
                self._taken = 0
            self._update_idle()

    def pose_ran(self, work, accomplished, unchanged: bool) -> None:
        """A pose item ended. One that did nothing and left its row as it was
        (no model set up, claim not checkable) would be picked for ever: it
        stops counting as pose work until it gets somewhere."""
        key = (work.get("type"), work.get("id"))
        with self._lock:
            if accomplished is not False:
                self._declined.discard(key)
            elif unchanged:
                self._declined.add(key)
                self._pose_free = True

    def pose_gone(self) -> None:
        """The posing half's thread ended: do not hold the pipeline for it."""
        with self._lock:
            self._pose_gone = True

    # -- the processing half --------------------------------------------
    def room(self) -> int:
        """How many new pipeline items may be taken now (0: none)."""
        with self._lock:
            if not self._pose_gone and not self._pose_free:
                return 0
            if self._taken >= self.batch:
                if not self._pose_gone and self._looks <= self._looks_at_full:
                    return 0        # batch done: the posing half looks first
                self._taken = 0
            return self.batch - self._taken

    def taken(self, n: int = 1) -> None:
        with self._lock:
            self._taken += n
            if self._taken >= self.batch:
                self._looks_at_full = self._looks

    def pipeline_picked(self, work) -> None:
        with self._lock:
            if work is not None:
                self._pipeline_empty = False
            elif self.room() > 0:
                self._pipeline_empty = True
            self._update_idle()

    # -- idle and status ------------------------------------------------
    def _update_idle(self) -> None:
        if not (self._pose_free and self._pipeline_empty):
            self.idle_since = None
            return
        now = self._clock()
        if self.idle_since is None:
            self.idle_since = datetime.now().isoformat(timespec="seconds")
            logger.info("Idle: nothing to pose and no pipeline work; looking again "
                        "every poll")
        elif now - self._idle_said >= IDLE_LOG_EVERY_S:
            logger.info("Still idle (since %s): nothing to pose and no pipeline work",
                        self.idle_since)
        else:
            return
        self._idle_said = now

    def merged_report(self, side: str, report: dict) -> dict:
        """Both halves write ONE status file for this machine, so each half's
        report carries the other's work too."""
        with self._lock:
            self._reports[side] = dict(report)
            mine = self._reports.get(POSING, {})
            theirs = self._reports.get(PIPELINE, {})
            out = dict(report)
            out["doing"] = mine.get("doing") or theirs.get("doing")
            out["done_last_hour"] = (mine.get("done_last_hour", 0)
                                     + theirs.get("done_last_hour", 0))
            done = [r["last_done"] for r in (mine, theirs) if r.get("last_done")]
            out["last_done"] = max(done, key=lambda d: d.get("at") or "") if done else None
            if self.idle_since and not out["doing"]:
                out["idle_since"] = self.idle_since
            return out

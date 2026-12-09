"""The processing watcher's collage retirement, on a thread of its own.

WHAT IT DOES
------------
Every three hours the processing server moves each multi-animal recording
whose single-animal videos have ALL been filed (current versions, no review
pending) from the intake folder to Analyzed/Multi-Animal
(ProcessingOrchestrator._retire_completed_collages;
video_prep.core.collage_provenance.retire_completed_collages). It never
deletes anything: a retirement is a move on the same drive.

WHY A THREAD
------------
A pass reads the whole pipeline tree over the shared drive (every working
folder and every processing manifest in Analyzed) and was measured at up to
half an hour. It ran inside the watcher's loop, so for that half hour nothing
was processed -- every three hours. Nothing waits on it: a finished recording
that stays in the intake folder a little longer harms nobody.

WHY IT IS SAFE THERE
--------------------
  * It shares nothing with the loop: it reads folders, writes no row of the
    watcher's database, and moves only recordings, which the processing
    server never works on (it does not cut recordings; the graphics-card PCs
    do, and they took recordings out of the folder alongside this pass before
    as now).
  * One pass at a time (RetireRunner.start does nothing while one runs), and
    the next is due one interval after the last one ENDED, as before.
  * A stop is seen between two recordings (``should_stop``), and the process
    never ends in the middle of one: each recording's crop record is written
    and its two files moved while ``move_lock`` is held, and when the
    interpreter exits (atexit) the runner asks the thread to stop and then
    takes that lock -- so the exit waits for at most the recording being
    moved (seconds), never for the reading part of a pass (which can be
    dropped at any point: it changes nothing).

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import atexit
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# The longest an exit waits for the recording being moved.
EXIT_WAIT_S = 120.0


class RetireRunner:
    """Runs one retirement pass at a time on a daemon thread."""

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._halt = threading.Event()
        self.move_lock = threading.Lock()
        self.started_at: Optional[float] = None
        self._atexit = False

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _should_stop(self, outer: Optional[Callable[[], bool]]) -> bool:
        if self._halt.is_set():
            return True
        try:
            return bool(outer()) if outer is not None else False
        except Exception:
            return False

    def start(self, work: Callable, should_stop: Optional[Callable[[], bool]] = None,
              on_done: Optional[Callable[[], None]] = None) -> bool:
        """Start ``work(should_stop=..., move_lock=...)`` on its own thread,
        then ``on_done()``. False (nothing started) while a pass runs or once
        the runner was halted."""
        if self.running() or self._halt.is_set():
            return False
        if not self._atexit:
            atexit.register(self.halt)
            self._atexit = True

        def body():
            try:
                work(should_stop=lambda: self._should_stop(should_stop),
                     move_lock=self.move_lock)
            except Exception as e:          # work never raises; belt and braces
                logger.warning(f"Collage retirement failed: {e}")
            finally:
                if on_done is not None:
                    try:
                        on_done()
                    except Exception:
                        pass

        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=body, name="collage-retirement",
                                        daemon=True)
        self._thread.start()
        logger.info("Collage retirement: started on its own thread")
        return True

    def halt(self, wait_s: float = EXIT_WAIT_S) -> None:
        """Ask the pass to stop, and wait until no recording is half-moved
        (at most ``wait_s``). Holding the lock afterwards keeps any further
        move from starting. Called at exit; harmless when nothing runs."""
        self._halt.set()
        if not self.running():
            return
        if not self.move_lock.acquire(timeout=wait_s):
            logger.warning("Collage retirement: a recording was still being moved after "
                           "%d s at exit", int(wait_s))

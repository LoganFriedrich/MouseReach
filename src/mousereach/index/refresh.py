"""
Bring the saved pipeline index up to date, once, in the background
===================================================================

The pipeline index (``pipeline_index.json``) is the saved list of videos per
stage. A few screens read it for a list of "videos that need review": the
ground-truth tool's video drop-down and the legacy unified review widget. A
folder that changed since the index was written makes that list stale, so the
first screen that needs the list brings the index up to date.

WHY this lives here and not in the launcher: the launcher used to refresh the
index before its window opened, for every session, although only those
screens read it, and refreshing a stale folder scans it over the network. Now
nothing refreshes at launch; the screen that reads the index asks for the
refresh when it opens, and it runs on a thread so the screen is usable at
once (it lists what the saved index holds, and lists again when the refresh
found changes).

An index file that does not exist is not built here: building it is the job of
``mousereach-index-rebuild``, which scans every folder. (The launcher's old
refresh tried to build a missing index with a method the index does not have,
so with no index file it only ever printed "SKIP".)

This module has no Qt.
"""
import threading
from typing import Callable, List, Optional

_lock = threading.Lock()
_started = False
_finished = False
_changed = 0
_waiting: List[Callable[[int], None]] = []


def refresh_if_stale(index=None, log=print) -> int:
    """Re-scan the pipeline folders that changed since the index was saved and
    save it. Returns how many folders were re-scanned (0: nothing changed, or
    there is no index file). Never raises: a failure is logged and counts as
    nothing refreshed."""
    try:
        if index is None:
            from mousereach.index import PipelineIndex
            index = PipelineIndex()
        if not index.index_path.exists():
            return 0
        index.load()
        stale = index.check_stale_folders()
        if not stale:
            log("[Index] pipeline index is up to date")
            return 0
        log("[Index] %d folder(s) changed; updating the pipeline index..." % len(stale))
        for folder in stale:
            index.refresh_folder(folder)
        index.save()
        log("[Index] pipeline index updated")
        return len(stale)
    except Exception as e:
        log("[Index] could not refresh the pipeline index: %s" % e)
        return 0


def refresh_once(on_done: Optional[Callable[[int], None]] = None, index=None, log=print) -> None:
    """Start the refresh on a thread, the first time anything asks (later
    askers wait for the same refresh). ``on_done(n_folders_refreshed)`` is
    called on that thread when it finishes (at once, on the caller's thread,
    if it already has). A caller on the screen's thread hands the result to
    the screen with a Qt signal."""
    global _started
    with _lock:
        if _finished:
            call_now = True
        else:
            call_now = False
            if on_done is not None:
                _waiting.append(on_done)
            if _started:
                return
            _started = True
    if call_now:
        if on_done is not None:
            on_done(0)
        return

    def job():
        global _finished, _changed
        n = refresh_if_stale(index, log)
        with _lock:
            _finished = True
            _changed = n
            callbacks = list(_waiting)
            del _waiting[:]
        for cb in callbacks:
            try:
                cb(n)
            except Exception as e:
                log("[Index] a screen could not use the refreshed index: %s" % e)

    threading.Thread(target=job, daemon=True, name="pipeline-index-refresh").start()


def _reset_for_tests():
    global _started, _finished, _changed
    with _lock:
        _started = _finished = False
        _changed = 0
        del _waiting[:]

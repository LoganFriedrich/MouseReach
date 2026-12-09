"""The pace of the processing watcher's review return: look at what changed.

WHAT THIS IS
------------
The review return (review_return.scan_review_queues) takes finished reviews
back into the pipeline. It ran over EVERY bundle of both review queues on every
scan, about every two minutes of the watcher's loop. With a few thousand
bundles waiting in triage that cost from two to fifteen minutes of every cycle
over the shared drive, measured in the watcher's log, while between two scans
only a handful of bundles change: the ones a person just worked on.

So the watcher's scan now looks at:

  * every bundle that CHANGED since it was last looked at, in either queue --
    found from a few listings taken at the start of the scan (below), not by
    opening each bundle;
  * every bundle the last look said to look at again (a return refused or
    waiting out its back-off, a claim another program held, a bundle that
    changed in the last half hour and so is not yet compared with the hand
    scores, a quality re-check the time budget did not reach --
    review_return's ``report``);
  * and a share of the rest, the ones looked at longest ago, sized so that
    every bundle is looked at in full at least every
    ``watcher.review_return_sweep_seconds`` (default one hour), whatever the
    listings say.

Every bundle it looks at is handled by the same code, in the same order, with
the same limits, as before: review_return.scan_review_queues with ``visit``.
Only WHICH bundles one scan looks at changed. The whole queue is still looked
at when the watcher starts (it has seen nothing yet), when the hand scores
changed (every held bundle is compared with them again), when a listing below
cannot be taken, and on every scan when the setting is 0.

WHAT COUNTS AS A CHANGE
-----------------------
For each bundle, taken from listings, never by opening it:
  * its folder's modified time, from one listing of its queue folder. Every
    save of the review window, a clear, new cuts, a route in or out, a file
    added or removed, is a create, a rename or a delete inside the folder, and
    each of those changes the folder's time -- measured on the lab's share
    over every bundle of both queues: no file was newer than its folder except
    one manifest the pipeline itself had rewritten in place;
  * the folder of the same video in the OTHER queue (the scan reads that copy
    of the review too, and "in deep review" changes what triage does);
  * the video's copy of record of the review (review_records/reviews), from
    one listing of that folder: its size and modified time;
  * its ground-truth file (the in-memory index the scan uses, and the file's
    size and time);
  * its row in this machine's database (state and the time it was last
    written): a video filed or taken back meanwhile.
A file rewritten in place inside a bundle does not change the folder's time;
the sweep looks at that bundle within the hour.

WHY ONLY "DIFFERENT", NEVER "NEWER"
-----------------------------------
Each time above is compared with the time recorded when the bundle was last
looked at, for equality only. Nothing is compared with this machine's clock,
so the share's clock running ahead or behind cannot hide a change. A copy put
back with the very same folder time as the one recorded (a restore that keeps
times) would not be seen as a change; the sweep catches that, as it catches
in-place rewrites. The only comparisons with the clock are the two the return
always made (the half-hour quiet before a hand-score recheck, the grace of an
empty folder), and a bundle waiting on either is looked at again on every
scan until it is past it.

Nothing here is kept on disk: after a start the first scan looks at the whole
queue, with review_return's own on-disk status cache, exactly as before.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from ..config import (DEFAULT_REVIEW_RETURN_SWEEP_SECONDS, Paths,
                      review_return_sweep_seconds_from)

logger = logging.getLogger(__name__)

_UNSET = object()

# Why a scan looked at the whole queue (ReturnPacer.last["whole"]).
WHOLE_FIRST = "first scan since the start"
WHOLE_SETTING = "watcher.review_return_sweep_seconds is 0"
WHOLE_SCORES = "the hand scores changed"
WHOLE_LISTING = "a listing could not be taken"


class _Listing:
    """What one scan's listings say: bundle (as the scan names it) -> what
    counts as a change of it."""

    def __init__(self):
        self.prints: Dict[str, tuple] = {}


# Queue folder (normcase) -> True when a listing of it gives each bundle
# folder's CURRENT modified time (_listing_is_fresh). Asked once per process.
_fresh_listing: Dict[str, bool] = {}

PROBE_PREFIX = ".return-pace-probe-"
PROBE_WAIT_S = 12.0


def _listed_time(parent: Path, name: str) -> Optional[int]:
    with os.scandir(parent) as entries:
        for e in entries:
            if e.name == name:
                return e.stat().st_mtime_ns
    return None


# A probe folder older than this was left by a process that ended between
# making and removing it (a probe lives for seconds).
PROBE_LEFT_AFTER_S = 600.0


def _remove_old_probes(root: Path) -> None:
    """Remove probe folders (PROBE_PREFIX) that a process left in ``root``
    when it ended part-way through a probe -- a watcher killed, a drive that
    went away. Only a folder older than PROBE_LEFT_AFTER_S that holds nothing
    but what a probe makes (a folder "d", empty or with the one file "f") is
    removed: another process's probe in progress is young, and anything else
    is not ours to delete. WHY: nothing else ever removed one, so each such
    exit left a hidden folder in the live queue for good. Never raises."""
    import shutil
    try:
        with os.scandir(root) as entries:
            found = [Path(e.path) for e in entries
                     if e.name.startswith(PROBE_PREFIX) and e.is_dir()]
    except OSError:
        return
    for probe in found:
        try:
            if time.time() - probe.stat().st_mtime < PROBE_LEFT_AFTER_S:
                continue
            inside = sorted(p.name for p in probe.iterdir())
            if inside not in ([], ["d"]):
                continue
            if inside and (not (probe / "d").is_dir()
                           or sorted(p.name for p in (probe / "d").iterdir())
                           not in ([], ["f"])):
                continue
            shutil.rmtree(probe)
            logger.info("Review return: removed %s, a listing probe left by a process "
                        "that ended part-way", probe)
        except OSError as err:
            logger.warning("Review return: could not remove the old listing probe %s (%s)",
                           probe, err)


def _listing_is_fresh(root: Path, wait_s: Optional[float] = None,
                      sleep: Optional[Callable[[float], None]] = None) -> bool:
    """Does a listing of ``root`` give each subfolder's current modified time?

    WHY ASK: on a Windows (NTFS) volume, local or shared from a Windows
    server, the time a listing gives for a subfolder is a copy kept in the
    parent's index, and creating a file inside the subfolder does not update
    that copy -- it is brought up to date only when something opens the
    subfolder itself. A listing there can show a bundle as unchanged for as
    long as nobody opens it. A share served from a Linux NAS (Samba) reads
    the folder's own time for every entry, so its listing is current; on the
    lab's share the listing and the folders' own times agreed for every
    bundle, and a listing costs well under a second where opening every
    bundle costs most of a minute.

    HOW: a probe folder (a dot-folder, which every queue reader skips) is
    made in ``root`` with a folder inside; a plain file is created in that
    inner folder WITHOUT opening it; then ``root/probe`` is listed until the
    inner folder's listed time changes (up to ``wait_s``, for a client that
    caches listings for a few seconds). Changed: the listing is fresh. Not
    changed, or anything fails (a read-only queue, the share not answering):
    not fresh, and every bundle folder is opened for its time instead -- the
    slow way, never the wrong way. The probe is removed afterwards. Asked once
    per process and queue folder; the answer is a property of the file
    server, which a restart re-asks."""
    key = os.path.normcase(str(root))
    if key in _fresh_listing:
        return _fresh_listing[key]
    _remove_old_probes(Path(root))
    wait_s = PROBE_WAIT_S if wait_s is None else wait_s
    sleep = sleep or time.sleep
    probe = Path(root) / f"{PROBE_PREFIX}{os.getpid()}"
    fresh = False
    try:
        inner = probe / "d"
        inner.mkdir(parents=True, exist_ok=True)
        sleep(1.1)                      # a later tick on any file server's clock
        before = _listed_time(probe, "d")
        with open(inner / "f", "wb"):
            pass
        waited = 0.0
        while True:
            now = _listed_time(probe, "d")
            if now is not None and before is not None and now != before:
                fresh = True
                break
            if waited >= wait_s:
                break
            sleep(0.5)
            waited += 0.5
    except OSError as err:
        logger.debug("Review return: listing probe in %s failed (%s)", root, err)
        fresh = False
    finally:
        import shutil
        try:
            shutil.rmtree(probe, ignore_errors=True)
        except Exception:               # never stops the scan
            pass
    _fresh_listing[key] = fresh
    logger.info("Review return: a listing of %s %s; changed bundles are found %s",
                root, "gives each folder's current time" if fresh
                else "can show a folder's old time",
                "from one listing" if fresh else "by opening each bundle folder")
    return fresh


def _folders(root) -> Dict[str, int]:
    """{bundle name: folder modified time (ns)} of one queue folder, with the
    same filter as review_return._bundles (no dot-folders, folders only):
    from ONE listing where that listing is fresh (_listing_is_fresh), else
    from each folder itself. {} when the queue is not configured or does not
    exist. Raises OSError when it exists but cannot be read."""
    if not root:
        return {}
    root = Path(root)
    if not root.exists():
        return {}
    fresh = _listing_is_fresh(root)
    out = {}
    with os.scandir(root) as entries:
        for e in entries:
            if not e.name.startswith(".") and e.is_dir():
                if fresh:
                    out[e.name] = e.stat().st_mtime_ns
                else:
                    try:
                        out[e.name] = os.stat(e.path).st_mtime_ns
                    except FileNotFoundError:
                        continue        # gone since the listing
    return out


def _records() -> Dict[str, tuple]:
    """{video id: (size, modified time ns)} of every copy of record of a
    review (causal_review_io.durable_review_dir), in one listing. {} when
    there is no such folder. Raises OSError when it cannot be listed."""
    from mousereach.review.causal_review_io import durable_review_dir
    d = durable_review_dir()
    if d is None or not Path(d).is_dir():
        return {}
    suffix = "_causal_review.json"
    out = {}
    with os.scandir(d) as entries:
        for e in entries:
            if e.name.endswith(suffix):
                st = e.stat()
                out[e.name[:-len(suffix)]] = (st.st_size, st.st_mtime_ns)
    return out


def take_listing(db) -> _Listing:
    """The listings one scan compares with what it recorded. Raises OSError
    (or what the database raises) when one cannot be taken: the caller then
    looks at the whole queue."""
    from mousereach.watcher import review_return as rr
    triage_root = getattr(Paths, "TRIAGE_REVIEW", None)
    deep_root = getattr(Paths, "DEEP_REVIEW", None)
    triage = _folders(triage_root)
    deep = _folders(deep_root)
    records = _records()
    names = set(triage) | set(deep)
    states = db.states_of(sorted(names)) if (db is not None and names) else {}
    out = _Listing()
    for root, mine, other in ((triage_root, triage, deep), (deep_root, deep, triage)):
        if not root:
            continue
        for name, mtime in mine.items():
            # The bundle is named exactly as review_return._bundles names it.
            out.prints[str(Path(root) / name)] = (
                mtime, other.get(name), records.get(name), states.get(name),
                rr._gt_signature(name))
    return out


class ReturnPacer:
    """Chooses the bundles each review-return scan of the watcher looks at,
    and remembers what each looked like when it was last looked at (the module
    docstring says what and why). One per watcher; in memory only."""

    def __init__(self, sweep_seconds=DEFAULT_REVIEW_RETURN_SWEEP_SECONDS,
                 clock: Callable[[], float] = time.monotonic):
        self.sweep_seconds = review_return_sweep_seconds_from(sweep_seconds, warn=False)
        self._clock = clock
        self._seen: Dict[str, tuple] = {}       # bundle -> what it was when looked at
        self._looked: Dict[str, float] = {}     # bundle -> clock when looked at
        self._scores = _UNSET                   # hand-score stamp at the last scan
        self._last_run: Optional[float] = None
        self.last: dict = {}                    # what the last scan did (status line)

    # ------------------------------------------------------------------
    def _scores_stamp(self):
        """The hand scores' stamp (hand_scores.scores_pair_stamp), or the
        exception text when it cannot be told -- either way something that
        changes when they do."""
        try:
            from mousereach.watcher import hand_scores
            return hand_scores.scores_pair_stamp()
        except Exception as err:            # never stops the scan
            return ("unreadable", str(err))

    def choose(self, listing: Optional[_Listing], now: float):
        """(bundles to look at, or None for the whole queue; why the whole
        queue, or None; counts for the status line)."""
        scores = self._scores_stamp()
        scores_changed = self._scores is not _UNSET and scores != self._scores
        first = self._scores is _UNSET
        self._scores = scores
        if listing is None:
            return None, WHOLE_LISTING, {}
        if first:
            return None, WHOLE_FIRST, {}
        if self.sweep_seconds <= 0:
            return None, WHOLE_SETTING, {}
        if scores_changed:
            return None, WHOLE_SCORES, {}
        changed = {b for b, p in listing.prints.items() if self._seen.get(b) != p}
        rest = sorted((self._looked.get(b, float("-inf")), b)
                      for b in listing.prints if b not in changed)
        # The rest's share: the bundles past the sweep interval, and at least
        # the fraction of the queue that this much time is of the interval --
        # so the cost is spread over the scans, not paid in one.
        since = now - (self._last_run if self._last_run is not None else now)
        share = math.ceil(len(listing.prints) * min(1.0, max(0.0, since) / self.sweep_seconds))
        due = sum(1 for t, _ in rest if now - t >= self.sweep_seconds)
        swept = [b for _, b in rest[:max(share, due)]]
        oldest = (now - rest[0][0]) if rest and rest[0][0] != float("-inf") else None
        return changed | set(swept), None, {"changed": len(changed), "swept": len(swept),
                                            "oldest_look_s": oldest}

    def record(self, listing: Optional[_Listing], report: dict, now: float) -> None:
        """After a scan: what it looked at is remembered as it was listed, so
        it is looked at again once it changes; what it asked to look at again
        is forgotten, so the next scan does."""
        self._last_run = now
        if listing is None:
            self._seen.clear()          # nothing to compare with: all again
            return
        prints = listing.prints
        again = report.get("again") or set()
        for b in report.get("looked_at") or ():
            if b not in prints:
                continue                # appeared after the listing: next scan
            self._looked[b] = now
            if b in again:
                self._seen.pop(b, None)
            else:
                self._seen[b] = prints[b]
        for table in (self._seen, self._looked):
            for gone in [b for b in table if b not in prints]:
                del table[gone]

    # ------------------------------------------------------------------
    def run(self, db, processing_dir, *, cache_path=None, should_stop=None,
            scan=None) -> dict:
        """One review-return scan of the watcher's loop. Returns the scan's
        summary (review_return.scan_review_queues). Raises what the scan
        raises (the caller logs it, as before)."""
        from mousereach.watcher import review_return as rr
        scan = scan or rr.scan_review_queues
        now = self._clock()
        try:
            listing = take_listing(db)
        except Exception as err:
            logger.warning("Review return: the queues could not be listed (%s); this scan "
                           "looks at every bundle", err)
            listing = None
        visit, whole, counts = self.choose(listing, now)
        report: dict = {}
        try:
            summary = scan(db, processing_dir, cache_path=cache_path,
                           should_stop=should_stop, visit=visit, report=report)
        except BaseException:
            # The scan broke off part-way (an error it did not catch: a
            # database or drive error on one bundle). The bundle it was on is
            # in "looked_at" although nothing was decided for it, and it may
            # be a finished review. Everything this scan looked at is looked
            # at again on the next scan -- as the whole pass did two minutes
            # later -- instead of waiting for its files to change or for the
            # sweep, up to an hour.
            looked = set(report.get("looked_at") or ())
            report = {"looked_at": looked, "again": looked}
            raise
        finally:
            self.record(listing, report, now)
            self.last = {
                "whole": whole,
                "listed": len(listing.prints) if listing is not None else None,
                "looked_at": len(report.get("looked_at") or ()),
                "again": len(report.get("again") or ()),
                **counts}
        return summary

    def says(self) -> str:
        """One ASCII line about the last scan, for the watcher's log."""
        last = self.last
        if not last:
            return "review return: not run yet"
        if last.get("whole"):
            return ("review return: whole queue (%s), %d of %s bundle(s) looked at"
                    % (last["whole"], last["looked_at"], last.get("listed")))
        oldest = last.get("oldest_look_s")
        return ("review return: %d changed + %d from the sweep = %d of %d bundle(s) looked "
                "at, %d to look at again next scan; every bundle at least every %d min%s"
                % (last.get("changed", 0), last.get("swept", 0), last["looked_at"],
                   last.get("listed") or 0, last["again"], int(self.sweep_seconds // 60),
                   "" if oldest is None else ", longest unlooked %d min" % int(oldest // 60)))

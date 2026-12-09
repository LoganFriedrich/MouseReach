"""Filed videos that were never compared with their hand scores, compared now.

WHY THIS EXISTS
---------------
For a while a video with no hand scores in a project that requires them was
filed anyway, "never scored by hand", with the comparison skipped
(watcher/hand_scores.py says why that is no longer so: such a video is now
held until its scores arrive). Each of those videos keeps, in its filed
``<video>_pellet_outcomes.json``, the record ``"hand_scores": {"verdict":
"never_scored", ...}``. Missing scores are the pipeline's defect (the sheet
row was absent, misnamed, or not matched to the video), and once a later
sheet import brings them nothing compared them: a pellet the pipeline and the
bench disagree about stayed in the analysis data with no flag.

WHAT IT DOES
------------
After every change of the hand-scores file (the same stamp the hold uses,
hand_scores.scores_pair_stamp), the processing server's watcher looks at
every filed outcomes file in Analyzed (never a superseded generation under
Archive/) whose kept verdict is ``never_scored`` and runs the ordinary check
(hand_scores.check) on it, READ-ONLY. It writes the result to the attention
list ``<NAS root>/attention/<host>_filed_hand_scores.json`` (replaced whole
each time), which the Pipeline Dashboard's red panel and
mousereach-watch-status show:

  * scores arrived and a pellet disagrees -> one item per video, naming each
    pellet ("the hand score says retrieved; the algorithm says displaced_sa");
  * scores arrived and every pellet agrees -> nothing listed;
  * still no scores, and the cohort's sheet has been imported since the video
    was filed -> one item per cohort listing those videos: the sheet rows that
    should match them are absent or misnamed (the same defect a held video is
    listed for, hand_scores.write_attention);
  * still no scores and no import of the cohort since -> nothing yet;
  * the numbering of the cuts is in doubt (hand_scores.PelletNumbersUnknown),
    or the check could not run, or it ran but did not compare the pellets
    (its verdict is label_mismatch, sheet_error or not_checked) -> one item
    per video saying it was not compared, and why (the verdict is named).

WHAT IT NEVER DOES
------------------
It never moves, re-files, re-opens or writes into a filed video: filed means
done, and a filed file whose time changed could look newer than its
features file to the checks that compare them. Whether a filed video found
to disagree is re-opened is not decided; it is listed and left exactly as it
is. Nothing is routed to a review queue.

The walk reads each outcomes file once: what a file says is remembered by
(path, size, modification time), in memory and in a file in the processing
root (``verdict_cache_path``), so a restart of the watcher -- which used to
read every filed outcomes file again, about 16 minutes -- reads only the files
that changed or arrived. What is remembered is what the file says, never a
comparison: the comparison with the hand scores is made afresh on every run
from the files' current verdicts and the current scores. A file that could not
be read is never written to the cache file. It runs on its own thread, so the
watcher's work does not wait for it.

ASCII-only text (Windows consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

LIST_KIND = "filed_hand_scores"           # <host>_filed_hand_scores.json
NEVER_SCORED = "never_scored"
OUTCOMES_SUFFIX = "_pellet_outcomes.json"

# (path, size, mtime_ns) -> (video_id, kept verdict, read_at). Process-wide on
# purpose: the walk is the expensive part and a file's kept verdict changes only
# when the file does. Kept on disk between runs too (_load_verdicts).
_VERDICT_CACHE: Dict[Tuple[str, int, int], Tuple[str, Optional[str], Optional[str]]] = {}

# Keys whose file could not be read. They stay in memory as they always did (the
# file is not read again in this run), but are never written to the cache file:
# a share that failed to answer once must not make a file "say nothing" for good.
_UNREAD: set = set()

VERDICT_CACHE_FORMAT = 2
# A kept verdict is trusted for at most this long after the file was read in
# full (the time is kept in the cache file), less up to a day per file from a
# hash of its path so they do not all expire in one walk. WHY: path, size and
# modified time cannot see a file replaced by different content of the same
# size with its modified time put back; a restart used to heal that.
VERDICT_MAX_AGE_S = 3 * 86400
# key -> when the file was last read in full (this run or the run that wrote
# the cache file)
_READ_AT: Dict[Tuple[str, int, int], float] = {}


def _now() -> float:
    return time.time()


def _fresh(read_at, path: str) -> bool:
    import hashlib
    if isinstance(read_at, bool) or not isinstance(read_at, (int, float)):
        return False
    offset = int(hashlib.sha256(path.encode("utf-8")).hexdigest()[:8], 16) % 86400
    return 0 <= _now() - read_at < VERDICT_MAX_AGE_S - offset
VERDICT_CACHE_FILE = "filed_hand_scores_cache.json"
# While a long walk runs, what it has read so far is written this often, so a
# stop part-way keeps the work already done.
VERDICT_FLUSH_EVERY_S = 60.0
_loaded_from: List[Optional[Path]] = [None]
_flushed_at = [0.0]
_new_since_flush = [0]


def verdict_cache_path() -> Optional[Path]:
    """Where the kept verdicts are written between runs: this machine's own
    processing root, beside the version scan's cache. None when none is
    configured (the cache is then in memory only)."""
    from mousereach.config import Paths
    root = getattr(Paths, "PROCESSING_ROOT", None)
    return Path(root) / VERDICT_CACHE_FILE if root else None


def _kept_stamp() -> str:
    """Stamp of what _kept reads out of a file. A cache written by another
    reading of the files is not used."""
    import hashlib
    import inspect
    h = hashlib.sha256(str(VERDICT_CACHE_FORMAT).encode("ascii"))
    h.update(inspect.getsource(_kept).encode("utf-8"))
    h.update(OUTCOMES_SUFFIX.encode("ascii"))
    return h.hexdigest()


def _load_verdicts(path) -> None:
    """Read the cache file into _VERDICT_CACHE, once per process and path. A
    missing, damaged or foreign file is one log line and nothing kept: the walk
    then reads every file. Never raises."""
    if path is None or _loaded_from[0] == Path(path):
        return
    path = Path(path)
    _loaded_from[0] = path
    try:
        if not path.is_file():
            logger.info("Filed hand-score recheck: no verdict cache at %s yet; the walk "
                        "reads every filed outcomes file", path)
            return
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(doc, dict) or doc.get("format") != VERDICT_CACHE_FORMAT
                or doc.get("code") != _kept_stamp()):
            logger.info("Filed hand-score recheck: verdict cache %s was made by another "
                        "version; the walk reads every filed outcomes file", path)
            return
        loaded, ages, expired = {}, {}, 0
        for p_, size, mtime_ns, vid, verdict, read_at, read_full_at in doc["entries"]:
            if (not isinstance(p_, str) or isinstance(size, bool) or not isinstance(size, int)
                    or isinstance(mtime_ns, bool) or not isinstance(mtime_ns, int)
                    or not isinstance(vid, str)
                    or not (verdict is None or isinstance(verdict, str))
                    or not (read_at is None or isinstance(read_at, str))):
                raise ValueError("an entry is not what was written")
            if not _fresh(read_full_at, p_):
                expired += 1                # too old to be trusted: read in full
                continue
            loaded[(p_, size, mtime_ns)] = (vid, verdict, read_at)
            ages[(p_, size, mtime_ns)] = read_full_at
        _VERDICT_CACHE.update(loaded)
        _READ_AT.update(ages)
        logger.info("Filed hand-score recheck: %d verdicts kept from the last run, %d too "
                    "old to trust (%s)", len(loaded), expired, path)
    except Exception as err:
        logger.warning("Filed hand-score recheck: verdict cache %s not used (%s); the walk "
                       "reads every filed outcomes file", path, err)


def _save_verdicts(path, keep: Optional[set] = None) -> None:
    """Write the cache file, atomically. ``keep``: the keys the walk saw; only
    those are written (a file that changed or left the archive leaves the cache
    file, so it does not grow). None writes every entry (a walk still going).
    Never raises."""
    if path is None:
        return
    try:
        from mousereach.pipeline.fsutil import write_json_atomic
        entries = [[k[0], k[1], k[2], v[0], v[1], v[2], _READ_AT.get(k, _now())]
                   for k, v in _VERDICT_CACHE.items()
                   if k not in _UNREAD and (keep is None or k in keep)]
        write_json_atomic(Path(path), {"format": VERDICT_CACHE_FORMAT,
                                       "code": _kept_stamp(), "entries": entries})
        _flushed_at[0] = time.monotonic()
        _new_since_flush[0] = 0
    except Exception as err:
        _flushed_at[0] = time.monotonic()
        logger.warning("Filed hand-score recheck: could not save the verdict cache %s (%s); "
                       "a restart reads every filed outcomes file", path, err)


def _kept(path: Path, st) -> Tuple[str, Optional[str], Optional[str]]:
    """(video_id, kept verdict, read_at) of one outcomes file."""
    vid = path.name[: -len(OUTCOMES_SUFFIX)]
    key = (str(path), st.st_size, st.st_mtime_ns)
    hit = _VERDICT_CACHE.get(key)
    if hit is not None:
        return hit[0], hit[1], hit[2] if len(hit) > 2 else None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        hs = doc.get("hand_scores") if isinstance(doc, dict) else None
        verdict = hs.get("verdict") if isinstance(hs, dict) else None
        read_at = hs.get("read_at") if isinstance(hs, dict) else None
    except (OSError, ValueError):
        verdict, read_at = None, None
        _UNREAD.add(key)
    _VERDICT_CACHE[key] = (vid, verdict, read_at)
    _READ_AT[key] = _now()
    _new_since_flush[0] += 1
    return vid, verdict, read_at


class ListNotWritten(RuntimeError):
    """The list was left as it was: the walk could not be trusted, or the
    list could not be written. The Rechecker then tries again on its next
    scan (it does not mark the scores-file stamp done)."""


class WalkStopped(ListNotWritten):
    """The watcher was asked to stop while the walk ran. Not a problem: the
    list is left as it was, and the next start goes on from what was read."""


def _walk(analyzed_root, should_stop=None, cache_path=None,
          seen_keys: Optional[set] = None) -> Tuple[Dict[str, dict], int]:
    """(never-scored candidates, number of outcomes files seen at all).

    ``should_stop`` (optional): asked before every file; the walk then raises
    ListNotWritten (a part of the archive says nothing about the rest).
    ``cache_path`` (optional): where the verdicts read so far are written every
    VERDICT_FLUSH_EVERY_S, so a stop part-way keeps them. ``seen_keys`` (an
    optional set) collects the cache key of every file seen."""
    from mousereach.pipeline.analyzed_tree import iter_file_entries
    out: Dict[str, dict] = {}
    seen = 0
    for e in iter_file_entries(analyzed_root, "*" + OUTCOMES_SUFFIX):
        if should_stop is not None and should_stop():
            if cache_path is not None and _new_since_flush[0]:
                _save_verdicts(cache_path)
            raise WalkStopped("a stop was requested; the walk of the filed outcomes "
                              "files was left part-way and the list as it was")
        seen += 1
        p = Path(e.path)
        try:
            st = e.stat()
        except OSError:
            continue
        vid, verdict, read_at = _kept(p, st)
        if seen_keys is not None:
            seen_keys.add((str(p), st.st_size, st.st_mtime_ns))
        if (cache_path is not None and _new_since_flush[0]
                and time.monotonic() - _flushed_at[0] >= VERDICT_FLUSH_EVERY_S):
            _save_verdicts(cache_path)
        if verdict == NEVER_SCORED:
            out[vid] = {"folder": p.parent, "filed_check_at": read_at}
    return out, seen


def never_scored_filed(analyzed_root) -> Dict[str, dict]:
    """``{video_id: {"folder": Path, "filed_check_at": str|None}}`` for every
    filed outcomes file whose kept hand-score verdict is never_scored."""
    return _walk(analyzed_root)[0]


def _suspended() -> set:
    """Sessions the lab's settings exempt from the comparison
    ("suspended_sessions": [{"video_key": ...}, ...]); empty when none."""
    try:
        from mousereach.watcher import hand_scores
        rows = hand_scores.settings().get("suspended_sessions") or []
        return {r.get("video_key") for r in rows if isinstance(r, dict)}
    except Exception:
        return set()


def compare(candidates: Dict[str, dict]) -> List[dict]:
    """Run the ordinary check on each filed never-scored video and return the
    attention items (module docstring says which cases are listed). Reads
    only."""
    from mousereach.watcher import hand_scores
    items: List[dict] = []
    missing_by_cohort: Dict[str, List[str]] = {}
    suspended = _suspended()
    for vid in sorted(candidates):
        if vid in suspended:
            continue
        c = candidates[vid]
        folder = Path(c["folder"])
        try:
            v = hand_scores.check(vid, folder)
        except hand_scores.PelletNumbersUnknown as e:
            items.append(_item(vid, None, (
                "%s was filed before it could be compared with its hand scores, and it "
                "still cannot be: %s. It stays filed and unchanged." % (vid, e))))
            continue
        except Exception as e:
            items.append(_item(vid, None, (
                "%s was filed before it could be compared with its hand scores; the "
                "comparison could not run now (%s). It stays filed and unchanged; it is "
                "tried again after the next change of the hand-scores file." % (vid, e))))
            continue
        if v.status == hand_scores.DISAGREES:
            pellets = "; ".join("pellet %d: %s" % (n, words)
                                for n, words in sorted(v.disagreements.items()))
            items.append(dict(_item(vid, None, (
                "%s was filed before its hand scores arrived; they have arrived and "
                "disagree with the pipeline: %s. It stays filed and unchanged (whether a "
                "filed video is re-opened for this is not decided); the disagreement is "
                "in the analysis data until then." % (vid, pellets))),
                kind="filed_hand_score_disagreement",
                disagreements={str(k): w for k, w in sorted(v.disagreements.items())}))
        elif v.status == hand_scores.WAITING:
            # Missing, not merely late, once the cohort's sheet has been
            # imported after the video was filed (the same judgement as a
            # held video's, hand_scores.scores_never_came).
            if hand_scores.scores_never_came(v, c.get("filed_check_at")):
                missing_by_cohort.setdefault(v.cohort_id or "?", []).append(vid)
        elif v.status not in (hand_scores.AGREES, hand_scores.SUSPENDED):
            # LABEL_MISMATCH, SHEET_ERROR, NOT_CHECKED: the check ran but did
            # not compare the pellets. Say so by name; a silent gap here would
            # read as "compared, agrees".
            items.append(_item(vid, None, (
                "%s was filed before it could be compared with its hand scores, and it "
                "was not compared now (check result: %s; %s). It stays filed and "
                "unchanged." % (vid, v.status, v.reason))))
    for cohort, vids in sorted(missing_by_cohort.items()):
        shown = ", ".join(vids[:20]) + (" ... and %d more" % (len(vids) - 20)
                                        if len(vids) > 20 else "")
        items.append({
            "kind": "filed_hand_scores_missing", "needs_person": True,
            "cohort_id": None if cohort == "?" else cohort, "video_ids": vids,
            "says": ("%d filed video(s) of cohort %s were filed without hand scores, and the "
                     "%s sheet has been imported since without a row for them: %s. Their "
                     "rows are absent from the sheet or do not match the videos' date, "
                     "animal and tray. Fix the sheet; the next import compares them. The "
                     "videos stay filed and unchanged."
                     % (len(vids), cohort, cohort, shown)),
        })
    return items


def _item(vid: str, cohort: Optional[str], says: str) -> dict:
    """One per-video item. ``cohort`` is None for every per-video item here:
    a tool that copies a cohort's red items into a file beside its tracking
    sheet (for the people who fix the sheet) must not get a disagreement
    whose remedy is not decided, or a comparison that could not run. Only
    the missing-scores item, whose remedy IS the sheet, names its cohort."""
    return {"kind": "filed_hand_scores_not_compared", "needs_person": True,
            "video_id": vid, "cohort_id": cohort, "says": says}


def run(nas_root, hostname: str, analyzed_root, cache_path=None,
        should_stop=None) -> List[dict]:
    """Find, compare and write this machine's list. Returns the items.

    ``cache_path`` (optional): the file that keeps the verdicts read from the
    filed outcomes files between runs (verdict_cache_path). ``should_stop``
    (optional): says true when the watcher has been asked to stop; the walk
    ends between two files and the list is left as it was.

    Raises (ListNotWritten, or the walk's own error) whenever the list is NOT
    replaced, so the caller does not count the run as done and tries again
    on its next scan; the list is then left as it was. WHY each refusal:

      * the Analyzed folder is missing or unreadable, or the walk found no
        outcomes file at all: an empty walk of an unreachable share must not
        be read as "nothing to list" -- it would wipe every red item until
        the next change of the scores file;
      * the list could not be written (attention.write_list returned False):
        marking the run done would leave the old list in place until the
        next change of the scores file or restart of the watcher.
    """
    from mousereach.watcher import attention
    root = Path(analyzed_root) if analyzed_root else None
    if root is None or not root.is_dir():
        raise ListNotWritten(f"the Analyzed folder {analyzed_root} cannot be read now; "
                             f"the list was left as it was")
    _load_verdicts(cache_path)
    seen_keys: set = set()
    candidates, seen = _walk(root, should_stop=should_stop, cache_path=cache_path,
                             seen_keys=seen_keys)
    if seen == 0:
        raise ListNotWritten(f"no outcomes file was found under {root} (unreadable "
                             f"share?); the list was left as it was")
    # The walk saw the whole archive: write what it read, and only the files it
    # saw (the file stays the size of the archive, never more).
    if cache_path is not None:
        _save_verdicts(cache_path, keep=seen_keys)
    items = compare(candidates)
    if not attention.write_list(nas_root, hostname, LIST_KIND, items):
        raise ListNotWritten(f"the attention list {hostname}_{LIST_KIND}.json could not "
                             f"be written; it is tried again on the next scan")
    return items


class Rechecker:
    """Runs ``run`` on its own thread whenever the hand-scores stamp has
    changed since the last finished run (``maybe_start``, called from the
    watcher's scan). One run at a time. A run that fails (including one that
    could not trust its walk or write its list, see ``run``) does not mark
    the stamp done, so the next scan tries again."""

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._done_stamp = object()          # matches no stamp: first call runs

    def maybe_start(self, nas_root, hostname: str, analyzed_root, cache_path=None,
                    should_stop=None) -> bool:
        """True when a run was started. Never raises. ``cache_path`` and
        ``should_stop`` are passed to ``run``."""
        try:
            from mousereach.watcher import hand_scores
            if not nas_root or not analyzed_root:
                return False
            if self._thread is not None and self._thread.is_alive():
                return False
            if not hand_scores.settings().get("path"):
                return False
            stamp = hand_scores.scores_pair_stamp()
            if not isinstance(stamp, tuple) or stamp == self._done_stamp:
                return False

            def job():
                try:
                    items = run(nas_root, hostname, analyzed_root,
                                cache_path=cache_path, should_stop=should_stop)
                    self._done_stamp = stamp
                    if items:
                        logger.warning(f"{len(items)} item(s) about filed videos never "
                                       f"compared with their hand scores (attention list "
                                       f"{hostname}_{LIST_KIND}.json)")
                except WalkStopped as e:
                    logger.info(f"Filed hand-score recheck: {e}")
                except Exception as e:
                    logger.warning(f"Could not compare filed never-scored videos with "
                                   f"their hand scores: {e}")
            self._thread = threading.Thread(target=job, daemon=True,
                                            name="filed-hand-scores")
            self._thread.start()
            return True
        except Exception as e:
            logger.debug(f"filed hand-score recheck not started: {e}")
            return False

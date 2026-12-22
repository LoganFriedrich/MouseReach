"""Scan the whole MouseReach_Pipeline tree and report every video by the folder
it physically lives in.

The dashboard's source of truth is the pipeline folders themselves: a video's
stage is simply *where it sits*. This walks every known pipeline folder (across
the shared nas_root side and the local processing_root side), finds every video, and -- when a
video appears in more than one folder -- keeps the copy with the highest
_PRIORITY (a review-queue copy beats a filed one; see _PRIORITY).

It is intentionally coarse + fast-ish: it identifies videos by cheap markers
(media files, ``_reaches.json``, review-bundle dirs, quarantine notes) and does
NOT open each video's JSONs. Per-step / version detail comes from the Version
check and the File Details dialog (the selection-gated button on Pipeline
Overview). The walk of ``Analyzed`` is the slow part (about half a minute on
the share), so the caller runs this on a background thread.

WHY every folder is read as a LISTING (``os.scandir``) and no file is asked for
its own time: on Windows a listing already carries each file's modified time,
while ``Path.stat()`` is one more network round trip per file. Asked per file,
the times of many thousands of videos took most of a scan of several minutes;
read from the listings the whole scan takes well under a minute. The one thing
still asked
per item is a review bundle (is it a leftover kept for a person, and the
folder's own time, which a listing can show stale); those few thousand
questions are asked several at a time (``_BUNDLE_LOOKERS``).

ASCII-only console output (Windows cp1252).
"""
from __future__ import annotations

import fnmatch
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)

_REACHES = "_reaches.json"
# The folder scan's stage for a video a person set aside for good as not usable.
SET_ASIDE_UNUSABLE = "set_aside_unusable"
_QUAR = ".quarantine.json"

# Dedup priority: if a stem shows up in several folders, the highest wins.
# A video sitting in a review queue (or quarantine/failed) is the ACTIONABLE
# state and wins even over 'analyzed' -- e.g. legacy triage bundles were staged
# from Analyzed, so the same stem lives in both; the operator needs to see the
# review-queue membership, not "done".
_PRIORITY = {
    # A person set the video aside for good as not usable
    # (review/filming_problem.py: Review/_Problematic/<video>/ with its
    # <video>_unusable_video.json). That decision is the last word on the
    # video, so it wins over every other copy: its posed copy stays in the
    # posed folder, and without this the dashboard counted a decided video as
    # "Posed, waiting for analysis" for ever.
    SET_ASIDE_UNUSABLE: 130,
    # deep_review above triage: deep review supersedes triage, so a video
    # with a bundle in both queues shows as deep review (review_routing.py).
    "triage": 120, "deep_review": 121,
    "failed": 110,
    "analyzed": 100,
    # Below 'analyzed': a quarantined file whose video is filed under the same
    # name is a stale second copy (the video was read and finished from another
    # copy), not a video that still waits. Above everything earlier, so a
    # quarantined file that is the video's only copy still shows as set aside.
    "quarantined": 95,
    "processing": 50, "dlc_complete": 40,
    # A held video's bundle parked for a new pose (mousereach-repose-videos):
    # its only copy during the round trip. Below the posed folder, so the new
    # pose's arrival shows; below every queue and Analyzed, so a parked copy
    # left over after the round trip never hides the video's new place.
    "parked_for_repose": 35,
    "cropped": 30, "raw_collage": 20,
}

# How many review bundles are looked into at once (network round trips, not
# CPU; the same size the version readers use).
_BUNDLE_LOOKERS = 16

_VALIDATED = {"analyzed"}
_NEEDS_REVIEW = {"triage", "deep_review"}
_BAD = {"failed", "quarantined"}
_DECIDED = {SET_ASIDE_UNUSABLE}

# Which pipeline steps are complete at each stage, so the per-step columns (DLC,
# Seg, Reach, Outcome) are meaningful under the folder scan.
_STEPS_DONE = {
    "raw_collage":  (),
    "cropped":      (),
    "dlc_complete": ("dlc",),
    "processing":   ("dlc",),                             # DLC done, MouseReach in progress
    "parked_for_repose": (),                              # its old pose is set aside; a new one is coming
    "analyzed":     ("dlc", "seg", "reach", "outcome"),
    "triage":       ("dlc", "seg", "reach", "outcome"),   # ran the algos, held on a question
    "deep_review":  ("dlc",),                             # seg failed / escalated -> seg not trusted
    "quarantined":  (),
    "failed":       (),
    SET_ASIDE_UNUSABLE: (),
}


def _bucket(state: str) -> str:
    if state in _VALIDATED:
        return "validated"
    if state in _NEEDS_REVIEW:
        return "needs_review"
    if state in _BAD:
        return "failed"
    if state in _DECIDED:
        return "set_aside"      # decided, nothing left to do: not failed, not in progress
    return "in_progress"


def _listing(folder) -> list:
    """The ``os.DirEntry`` of everything directly in ``folder`` ([] when there
    is no such folder). An entry's ``stat()`` comes with the listing on
    Windows: no round trip per file (module comment)."""
    if not folder or not Path(folder).exists():
        return []
    with os.scandir(str(Path(folder))) as it:
        return list(it)


def _entry_mtime(entry) -> float:
    try:
        return entry.stat().st_mtime
    except OSError:
        return 0.0


def _named(entries, pattern: str):
    """The entries whose name matches ``pattern``, by the platform's case
    rules, as ``Path.glob`` matched them."""
    return [e for e in entries if fnmatch.fnmatch(e.name, pattern)]


def _look_at_bundles(root) -> list:
    """``[(name, path, modified time)]`` for every review bundle in a queue
    folder, in listing order.

    Every subfolder is taken to BE a review bundle (named for its video), so
    tool/OS scratch dirs would otherwise be listed as phantom videos awaiting
    review -- e.g. a stray ".omc/" (agent state) showed up in the dashboard as
    a triage entry. Dot-dirs are never review bundles; skip them. A leftover
    kept for a person (it holds review_routing.LEFT_NOTE) is not a bundle
    either: it is listed in the Review Queues tab, and counting it showed the
    video as held in a queue it is not held in.

    The leftover note and the folder's own time are one round trip each per
    bundle, so they are asked ``_BUNDLE_LOOKERS`` at a time. The time is asked
    of the folder itself, not read from the listing: on a Windows-served
    volume a listing can show a subfolder's time from before its last save.
    """
    from concurrent.futures import ThreadPoolExecutor
    from mousereach.watcher.review_routing import LEFT_NOTE

    folders = [e for e in _listing(root)
               if not e.name.startswith(".") and e.is_dir()]

    def look(e):
        if os.path.isfile(os.path.join(e.path, LEFT_NOTE)):
            return None
        try:
            mt = os.stat(e.path).st_mtime
        except OSError:
            mt = 0.0
        return (e.name, e.path, mt)

    if not folders:
        return []
    with ThreadPoolExecutor(max_workers=_BUNDLE_LOOKERS) as pool:
        return [b for b in pool.map(look, folders) if b is not None]


def _look_at_set_aside(root) -> list:
    """``[(video, reason file path, modified time)]`` for every video a person
    set aside as not usable: a folder ``<video>/`` in ``root`` (the
    _Problematic folder) that holds ``<video>_unusable_video.json``. Any other
    folder there (leftovers kept for a person, a recording set aside as a
    recording issue) is not one. One round trip per folder, asked
    ``_BUNDLE_LOOKERS`` at a time."""
    from concurrent.futures import ThreadPoolExecutor
    from mousereach.review.filming_problem import UNUSABLE_SUFFIX

    folders = [e for e in _listing(root)
               if not e.name.startswith((".", "_")) and e.is_dir()]

    def look(e):
        reason = os.path.join(e.path, e.name + UNUSABLE_SUFFIX)
        try:
            return (e.name, reason, os.stat(reason).st_mtime)
        except OSError:
            return None

    if not folders:
        return []
    with ThreadPoolExecutor(max_workers=_BUNDLE_LOOKERS) as pool:
        return [b for b in pool.map(look, folders) if b is not None]


def scan_pipeline_folders(progress: Optional[Callable[[str], None]] = None) -> Dict[str, Dict]:
    """Return ``{stem: dashboard_dict}`` for every video found across the pipeline
    folders. ``progress(message)`` is called before each phase."""
    from mousereach.config import Paths, WatcherConfig, parse_tray_type

    best: Dict[str, tuple] = {}   # stem -> (priority, state, path, mtime)

    def add(stem: str, state: str, path, mtime: Optional[float] = None):
        """``mtime``: the modified time when the caller has it from a listing;
        None asks the file itself (one round trip: only for the few paths that
        come from no listing)."""
        if not stem:
            return
        pr = _PRIORITY.get(state, 0)
        cur = best.get(stem)
        if cur is None or pr > cur[0]:
            if mtime is None:
                try:
                    mtime = Path(path).stat().st_mtime
                except OSError:
                    mtime = 0.0
            best[stem] = (pr, state, str(path), mtime)

    def _glob_media(folder, state):
        entries = _listing(folder)
        for ext in ("*.mp4", "*.mkv"):
            for e in _named(entries, ext):
                add(Path(e.name).stem, state, e.path, _entry_mtime(e))

    if progress:
        progress("Scanning raw + cropped videos...")
    _glob_media(Paths.MULTI_ANIMAL_SOURCE, "raw_collage")
    _glob_media(Paths.SINGLE_ANIMAL_OUTPUT, "cropped")
    # A single a GPU node has claimed for pose was MOVED into
    # Single_Animal/.inflight/<host>/, which the top-level glob above never
    # sees. It is still a cut video waiting for its pose, so it goes in the
    # same "cropped" row -- otherwise it would vanish from the dashboard for
    # as long as the node holds it. The host is kept for the File Details view.
    claimed: Dict[str, str] = {}
    try:
        from mousereach.census.runner import claimed_singles, single_inflight_dir_name
        claimed = claimed_singles(Paths.SINGLE_ANIMAL_OUTPUT)
        inflight = Path(Paths.SINGLE_ANIMAL_OUTPUT or ".") / single_inflight_dir_name()
        for stem, host in sorted(claimed.items()):
            add(stem, "cropped", inflight / host / f"{stem}.mp4")
    except Exception as e:
        # The scan must still show everything else; say why claims are missing.
        logger.warning("could not read singles claimed for pose: %s", e)
    _glob_media(Paths.DLC_STAGING, "dlc_complete")

    if progress:
        progress("Scanning the working folder...")
    proc = Paths.PROCESSING
    working = _listing(proc)
    for e in _named(working, f"*{_REACHES}"):
        add(e.name[: -len(_REACHES)], "processing", e.path, _entry_mtime(e))
    for e in _named(working, "*.mp4"):
        add(Path(e.name).stem, "processing", e.path, _entry_mtime(e))

    # Bundles parked for a new pose (Repose_Queue/_parked/<video>/). Without
    # this a held video disappeared from the dashboard for the whole round
    # trip: its bundle had left the review queue and no other folder held it.
    try:
        from mousereach.watcher.repose_videos import PARKED
        rq = getattr(Paths, "REPOSE_QUEUE", None)
        pdir = Path(rq) / PARKED if rq else None
        if pdir is not None and pdir.is_dir():
            for d in pdir.iterdir():
                if d.is_dir():
                    add(d.name, "parked_for_repose", d)
    except Exception as e:
        logger.warning("could not read the parked re-pose folder: %s", e)

    failed = Paths.FAILED
    for e in _named(_listing(failed), "*.mp4"):
        add(Path(e.name).stem, "failed", e.path, _entry_mtime(e))

    if progress:
        progress("Scanning the review queues...")
    for root, state in ((Paths.TRIAGE_REVIEW, "triage"), (Paths.DEEP_REVIEW, "deep_review")):
        for name, path, mt in _look_at_bundles(root):
            add(name, state, path, mt)

    # Videos a person set aside for good as not usable (module comment at
    # _PRIORITY). Counted in their own place, never as work that waits.
    try:
        from mousereach.watcher.recording_issue import problematic_dir
        for name, path, mt in _look_at_set_aside(problematic_dir()):
            add(name, SET_ASIDE_UNUSABLE, path, mt)
    except Exception as e:
        logger.warning("could not read the videos set aside as not usable: %s", e)

    try:
        qdir = WatcherConfig.load().get_quarantine_dir()
    except Exception:
        qdir = None
    for e in _named(_listing(qdir), f"*{_QUAR}"):
        add(e.name[: -len(_QUAR)].rsplit(".", 1)[0], "quarantined", e.path, _entry_mtime(e))

    # The big, slow one -- the final-output tree.
    if progress:
        progress("Scanning the final output (Analyzed) -- the big one, about half a minute...")
    analyzed = Paths.ANALYZED_OUTPUT
    if analyzed and Path(analyzed).exists():
        # WHY iter_files and not rglob: superseded outputs sit under
        # Analyzed/Archive/ with their ORIGINAL names, so rglob listed an old
        # generation's _reaches.json as "analyzed" -- and since analyzed
        # outranks processing, a video back in Processing for a reprocess
        # showed as done. iter_file_entries never enters a superseded folder
        # either, and gives each file's time with the listing (module comment).
        from mousereach.pipeline.analyzed_tree import iter_file_entries
        for e in iter_file_entries(analyzed, f"*{_REACHES}"):
            add(e.name[: -len(_REACHES)], "analyzed", e.path, _entry_mtime(e))

    # Roll each collage's offspring state up to the collage: a "raw_collage" that
    # already has its single-animal children downstream has in fact been cropped,
    # even though its file still sits in the Multi-Animal folder. Derive that from
    # the deterministic offspring names so the dashboard stops telling a collage it
    # "needs cropping" when 8/8 children are already in the pipeline. Prefer a saved
    # crop manifest for the offspring SET; read stages live from the scan.
    if progress:
        progress("Rolling collage offspring up to their collages...")
    downstream_index = {s: st for s, (pr, st, p, m) in best.items()}
    crop_rollup: Dict[str, Dict] = {}
    try:
        from mousereach.video_prep.core.collage_provenance import derive_offspring_status
        for stem, (pr, state, path, mt) in best.items():
            if state != "raw_collage":
                continue
            st = derive_offspring_status(stem, downstream_index)
            if st["n_expected"]:
                crop_rollup[stem] = st
    except Exception:
        pass

    if progress:
        progress(f"Building the list ({len(best)} videos)...")
    out: Dict[str, Dict] = {}
    for stem, (pr, state, path, mt) in best.items():
        tray = None
        try:
            tray = parse_tray_type(f"{stem}.mp4").get("tray_type")
        except Exception:
            pass
        ts = {}
        if mt:
            ts["updated"] = datetime.fromtimestamp(mt).isoformat()
        review = state if state in ("triage", "deep_review") else "none"
        steps = _STEPS_DONE.get(state, ())
        roll = crop_rollup.get(stem)
        out[stem] = {
            "locations": [{"stage": state, "path": path}],
            "versions": {},
            "timestamps": ts,
            "ground_truths": [],
            "status": _bucket(state),
            "current_stage": state,
            "metadata": {"state": state, "path": path},
            "dlc_status": "validated" if "dlc" in steps else "pending",
            "seg_status": "validated" if "seg" in steps else "pending",
            "reach_status": "validated" if "reach" in steps else "pending",
            "outcome_status": "validated" if "outcome" in steps else "pending",
            "archive_ready": state == "analyzed",
            "review_status": review,
            "tray_type": tray,
            "tray_supported": (tray not in ("E", "F")) if tray else True,
        }
        if state == "cropped" and stem in claimed:
            out[stem]["metadata"]["claimed_by"] = claimed[stem]
        if roll:
            # crop_state in {cropped, partial, uncropped}; counts for the note.
            out[stem]["crop_state"] = roll["crop_state"]
            out[stem]["offspring_present"] = roll["n_present"]
            out[stem]["offspring_expected"] = roll["n_expected"]
            out[stem]["offspring_complete"] = roll.get("n_complete", 0)
            # all_complete == every offspring reached the final Analyzed output ->
            # the collage is retirement-eligible (move to cold storage + the backup NAS).
            out[stem]["offspring_all_complete"] = roll.get("all_complete", False)
            # A collage whose children are all downstream is done with cropping --
            # don't flag it as needing attention.
            if roll["crop_state"] == "cropped":
                out[stem]["status"] = "in_progress"
    return out

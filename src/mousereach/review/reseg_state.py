"""What the re-segmentation tools know before a person does anything: which
videos wait, in which order, and what is on file for the one opened.

The segmentation fixer (fix_segmentation_widget.py) and the phone
re-segmentation window (phone_reseg/) both ask here, so they list the same
videos in the same order and open each one in the same state. No Qt.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, List, Optional

from . import filming_problem
from .hand_cuts import find_pose_file, is_uncut_bundle, load_unfinished  # noqa: F401

logger = logging.getLogger(__name__)

# How close a proposed boundary has to be to an existing one to count as "the
# same boundary". The segmenter merges candidates within 30 frames, so anything
# inside that is the same tray advance seen twice.
# It only marks proposals: a person may set two cuts this close (the tray can be
# moved twice in a row), so it never refuses a person's cut.
SAME_BOUNDARY_FRAMES = 30

# A stretch between two cuts this many times the video's median, or this small a
# part of it, is flagged as unusual.
LONG_STRETCH = 1.5
SHORT_STRETCH = 0.5


def read_segmentation(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def needs_fixing(seg: dict) -> List[str]:
    """The segmenter's own reasons this video wants a person, if any."""
    return list((seg or {}).get("needs_human") or [])


def stretch_flag(length: float, median: float) -> str:
    """"long", "short" or "ok" for one stretch between cuts."""
    if median > 0 and length > median * LONG_STRETCH:
        return "long"
    if median > 0 and length < median * SHORT_STRETCH:
        return "short"
    return "ok"


def needs_reseg(bundle: Path, seg: Optional[dict] = None) -> bool:
    """True while this video cannot leave the queue until a person sets or
    confirms its cuts (resegmented.needs_recut)."""
    from .resegmented import needs_recut
    return needs_recut(bundle, Path(bundle).name)[0]


def queue_listing(queue_dir: Path, group: Optional[str] = None,
                  needs: Optional[Callable] = None,
                  uncut: Optional[Callable] = None):
    """``(bundle folders in the order to work them, how many of them have no
    candidate timepoint to choose from)``.

    The lab's order decides which videos come first (work_priority). Within one
    tier, most spare candidates first: a video where the segmenter bailed out
    has no candidates at all, so it has to be marked from scratch -- that is the
    slowest work and should not be what a tool opens on."""
    from .queue_groups import in_group
    needs = needs or (lambda b, s: needs_reseg(b, s))
    uncut = uncut or is_uncut_bundle
    queue = []
    for bundle in sorted(Path(queue_dir).iterdir()):
        if not bundle.is_dir():
            continue
        if not in_group(bundle.name, group):
            continue   # another group's video: not listed, left as it is
        sp = bundle / ("%s_segments.json" % bundle.name)
        if not sp.is_file():
            # No segments file: the segmenter could not run on this video
            # and the watcher sent it here to be cut by hand. WHY listed:
            # every way out of the queue needs cuts a person saved here,
            # and a tool that skips such a bundle leaves no tool able to
            # make its first cuts. It is marked from scratch, so last.
            if uncut(bundle) and needs(bundle, {}):
                queue.append((bundle, 0))
            continue
        try:
            seg = read_segmentation(sp)
            if not needs(bundle, seg):
                continue
            cands = seg.get("candidates") or []
            cuts = sorted(int(b) for b in (seg.get("boundaries") or []))
            spare = sum(
                1 for c in cands
                if not any(abs(int(c["frame"]) - b) <= SAME_BOUNDARY_FRAMES
                           for b in cuts))
            queue.append((bundle, spare))
        except Exception as err:
            logger.warning('Left %s out of the re-segmentation queue, because it could not be read: %s', bundle, err)
            continue
    try:
        from mousereach.watcher.work_priority import load_lab_policy
        _policy = load_lab_policy()
        queue.sort(key=lambda t: (_policy.rank({"video_id": t[0].name}), -t[1]))
    except Exception:
        queue.sort(key=lambda t: -t[1])
    n_blind = sum(1 for _, spare in queue if spare == 0)
    return [b for b, _ in queue], n_blind


def still_waiting(bundle: Path, needs: Optional[Callable] = None,
                  uncut: Optional[Callable] = None) -> bool:
    """A list of the queue is made once; since then the video may have been cut
    by someone else and left the queue."""
    needs = needs or (lambda b, s: needs_reseg(b, s))
    uncut = uncut or is_uncut_bundle
    sp = Path(bundle) / ("%s_segments.json" % Path(bundle).name)
    try:
        if sp.is_file():
            return needs(bundle, read_segmentation(sp))
        return Path(bundle).is_dir() and uncut(bundle) and needs(bundle, {})
    except Exception as err:
        logger.warning("Passed over %s: it could not be read (%s)", bundle, err)
        return False


def why_here(bundle: Path, stem: str, seg: dict, uncut: bool, candidates) -> tuple:
    """``(the full account of why the video is in the queue, the one plain line
    shown for it)``."""
    reasons = needs_fixing(seg)
    note = "The segmenter says: " + "; ".join(reasons) if reasons else ""
    # Why it is here and why it cannot leave yet: a video sent back after
    # an earlier hand fix, or sent for a flagged session, looks fine to the
    # segmenter, and the person must still see what is asked of them.
    try:
        from .release_cli import describe_routing_reason
        from .resegmented import resegmented_since_entry
        # For a quality-check hold this includes what the check found.
        sent_for = describe_routing_reason(bundle, stem)
        _, pending = resegmented_since_entry(bundle, stem)
        extra = (("Sent here: %s. " % sent_for) if sent_for else "") + pending
        note = (note + "   |   " + extra) if note else extra
    except Exception as err:
        logger.warning('Could not read why %s is in the queue: %s', stem, err)
    if uncut:
        try:
            from .release_cli import _routing_reason
            sent_for = _routing_reason(bundle, stem)
        except Exception:
            sent_for = ""
        note = ("The segmenter could not run on this video (%s): there are "
                "no cuts yet. Mark every cut by hand from the video, then "
                "save." % (sent_for or "no reason was recorded"))
    elif not candidates and not seg.get("boundary_decisions"):
        note += ("   |   No candidate timepoints for this video: the "
                 "segmenter could not track the enclosure well enough to "
                 "propose any, so its cuts are an even grid that means "
                 "nothing. Mark the cuts by hand from the video.")
    # What the tray-chain segmenter decided and left to a person
    # (resegmented.segmenter_summary): its cuts are proposals below, the
    # doubtful ones marked.
    try:
        from .resegmented import segmenter_summary
        told = segmenter_summary(seg)
    except Exception as err:
        logger.warning("Could not read the segmenter's record of %s: %s", stem, err)
        told = ""
    if told:
        note = (note + "   |   " + told) if note else told
    try:
        from .resegmented import why_here_short
        short = why_here_short(bundle, stem, seg, uncut)
    except Exception as err:
        logger.warning("Could not word why %s is in the queue: %s", stem, err)
        short = "Here because: its cuts need a person to set or confirm them"
    return note, short


def load_state(bundle: Path) -> dict:
    """What is on file for the video of ``bundle`` when a tool opens it: the
    segments file, its cuts and candidates, the filming problem (recorded or
    suggested), cuts a person kept as unfinished, and the calls on cuts that a
    person already made and that still stand."""
    bundle = Path(bundle)
    stem = bundle.name
    seg_path = bundle / ("%s_segments.json" % stem)
    # No segments file (the segmenter could not run): start from no cuts;
    # saving writes the first segments file, all of it the person's.
    uncut = not seg_path.is_file()
    seg = {} if uncut else read_segmentation(seg_path)
    candidates = list(seg.get("candidates") or [])
    # Without the places kept for pellets that were not filmed.
    boundaries = sorted(filming_problem.persons_cuts(seg))
    original = list(boundaries)
    problem = seg.get(filming_problem.KEY) or filming_problem.suggestion(bundle, stem)
    why_full, why_short = why_here(bundle, stem, seg, uncut, candidates)
    # Cuts a person kept as unfinished on an earlier visit.
    draft = load_unfinished(bundle, stem, seg)
    if draft:
        boundaries = sorted(int(b) for b in draft["boundaries"])
        if draft.get("problem"):
            problem = draft["problem"]
    removed_calls: list = []
    # Calls a person already made on these very cuts on this visit (a save
    # that left boundaries unwalked) or that the video was sent back to
    # finish: kept, so only the remaining boundaries are walked
    # (resegmented.carried_calls).
    try:
        from .resegmented import carried_calls
        kept = {} if uncut else carried_calls(bundle, stem, seg)
    except Exception as err:
        logger.warning("Could not read the earlier boundary calls of %s: %s", stem, err)
        kept = {}
    if draft:
        kept = {int(r["frame"]): r for r in draft.get("calls") or []}
        removed_calls = list(draft.get("removed_calls") or [])
    return {"stem": stem, "seg_path": seg_path, "uncut": uncut, "seg": seg,
            "candidates": candidates, "boundaries": boundaries,
            "original_boundaries": original,
            "n_frames": int(seg.get("total_frames") or 0), "problem": problem,
            "why_full": why_full, "why_short": why_short, "draft": draft,
            "calls": {f: r for f, r in kept.items() if f in boundaries},
            "removed_calls": removed_calls}


def find_video_file(bundle: Path, stem: str) -> Optional[Path]:
    """The video of a queued bundle: in the bundle, else where the review
    manifest says, else in the finished-work tree. None when there is none.

    Bundles are staged NOT self-contained: the mp4 normally stays in the
    finished-work tree and the bundle carries only the small JSONs plus a
    manifest naming where the real files are."""
    bundle = Path(bundle)
    mp4 = bundle / ("%s.mp4" % stem)
    if not mp4.is_file():
        try:
            man = json.loads((bundle / ("%s_manifest.json" % stem)).read_text())
            cand = man.get("canonical_video_path")
            if cand and Path(cand).is_file():
                mp4 = Path(cand)
        except Exception:
            pass
    if not mp4.is_file():
        try:
            from mousereach.config import Paths
            root = getattr(Paths, "ANALYZED_OUTPUT", None)
            if root:
                # WHY first_file, not rglob: a superseded copy under
                # Analyzed/Archive/ keeps its name; re-segmenting against it
                # would score cuts on the wrong file.
                from mousereach.pipeline.analyzed_tree import first_file
                hit = first_file(root, "%s.mp4" % stem)
                if hit is not None:
                    mp4 = hit
        except Exception:
            pass
    return mp4 if mp4.is_file() else None

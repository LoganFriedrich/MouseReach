"""Saving a person's segment cuts: the one way every cut editor writes them.

WHY THIS EXISTS
---------------
A video's cuts decide which frames belong to which pellet, so everything after
segmentation (reaches, outcomes, reach assignment, kinematics) is computed on
them. When a PERSON sets the cuts, three things must hold, or the correction is
lost or poisons the data:

1. The cuts are marked as a person's: ``boundary_source: "human"`` with
   ``corrected_at`` (when) and ``corrected_by`` (who). The segmenter keeps a
   file with that mark instead of re-cutting it (segmentation/core/batch.py),
   supersede and re-runs keep it (archive/supersede.is_human_cuts), and
   ``corrected_at`` is when the cuts were set
   (causal_review_io.cuts_set_at). An answer a person gave on the OLD cuts
   then follows its frames, on every video: it stands on the new pellet that
   is the same presentation, and one that cannot be placed is kept and its
   pellet asked again in triage with the earlier answer shown
   (causal_review_io.answer_survives_recut, recut_voided_segments).
2. Everything computed from the old cuts is archived and removed
   (``invalidate_stale_downstream``), so the pipeline recomputes it from the
   new cuts instead of describing frames that no longer belong together.
3. The file is replaced in one step (a temporary file, then ``os.replace``),
   so a crash or a full disk never leaves half a segments file.

The segmentation fixer (review/fix_segmentation_widget.py) has always saved
this way. The per-step boundary review screen ("Step 2b - Review Boundaries",
``mousereach-segment-review``, the Boundaries tab of "Review Tool (Tabbed)")
must not rewrite the segments file in place WITHOUT the mark: the next segmenter
run would replace the person's cuts, answers given on the old cuts would not be
placed by their frames (or asked again), and nothing after segmentation would be
recomputed. Both save through here.

WHERE A CUT EDITOR MAY NOT SAVE (``save_refusal``)
--------------------------------------------------
The boundary screen opens any folder, so it asks first:

* a folder inside the filed tree, or a video locked for a publication
  (crystallized): a filed video has passed every check. The segmentation
  fixer works only on the re-segmentation queue and has no rule for changing a
  filed video's cuts, so nothing is written there (how a filed video's cuts
  should be corrected is an open question for the lab, not something a screen
  may decide);
* a review-queue folder other than the re-segmentation (deep review) queue,
  i.e. triage: a re-cut belongs in deep review (deep review beats triage). The
  review window's "Escalate: bad segmentation -> re-segmentation" sends the
  video there, where its cuts are set;
* a folder that is no longer there (the bundle left its queue while open):
  writing would recreate it holding only these cuts.

Qt-free so every rule here is testable without a window.
ASCII-only console output (Windows consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from . import filming_problem

import logging

logger = logging.getLogger(__name__)

# Outputs computed from a video's cuts. Every one describes the OLD cuts once
# the cuts change.
DOWNSTREAM_SUFFIXES = ("_reaches.json", "_pellet_outcomes.json",
                       "_reach_assignments.json", "_features.json")


# ---------------------------------------------------------------------------
# Every boundary is a person's explicit call ("Force a human to at least look at every single boundary ...
# can't save and can't send the video out of resegmentation until they have
# explicitly accepted that a boundary is already correctly placed or have
# corrected it.")
# ---------------------------------------------------------------------------

# The record, in the saved segments file, of what a person did with each cut.
# One entry per cut, keyed by the cut's FRAME (never by its position in the
# list, which shifts when a cut is moved past another, removed or added --
# the old "guided_walk" record was keyed by position, so a later answer
# overwrote an earlier one and a walk could not be checked):
#   {"frame": <the cut's frame now>, "action": "accepted" | "moved" | "added"
#    | "removed", "shown_frame": <frame the person was shown, for moved and
#    accepted>, "by": <user>, "at": <ISO time>}
BOUNDARY_CALLS_KEY = "boundary_calls"
# The actions that make a cut a person's call. "removed" is a call too, but
# about a cut that is no longer there.
CALLED_ACTIONS = ("accepted", "moved", "added")

# The routing reason that sends a video back to the re-segmentation queue
# because cuts were saved without every boundary being explicitly accepted or
# moved. It names segmentation, so saving the cuts releases the video
# (release_after_hand_cuts); and the calls a person already made on the cuts
# it holds are kept for it (carried_calls), so only the remaining boundaries
# are walked.
RECUT_REMAINING_REASON = ("segmentation: boundaries not all explicitly "
                          "accepted/corrected")


def _cut_list(seg: dict) -> List[int]:
    out = []
    for b in (seg or {}).get("boundaries") or []:
        try:
            out.append(int(b.get("frame", b.get("index", 0))) if isinstance(b, dict) else int(b))
        except (TypeError, ValueError, AttributeError):
            continue
    return sorted(out)


def called_frames(seg: dict) -> set:
    """The cut frames a person explicitly accepted, moved to, or added, by
    the record in ``seg``. ``boundary_calls`` when present; else the older
    position-keyed ``guided_walk`` record read for what survived of it (an
    answer's ``corrected_frame``, else its ``algo_frame`` when confirmed --
    the frame the person was shown, so the shifting position does not matter;
    an answer a later one overwrote is lost, and its cut counts as not
    called), plus every cut that is not one of the algorithm's
    (``algo_boundaries``): the old fixer recorded no walk answer for a cut
    added with the manual controls, but a cut the algorithm never proposed
    can only have been placed by the person; else nothing."""
    seg = seg or {}
    calls = seg.get(BOUNDARY_CALLS_KEY)
    out = set()
    if isinstance(calls, list):
        for c in calls:
            if isinstance(c, dict) and c.get("action") in CALLED_ACTIONS:
                try:
                    out.add(int(c["frame"]))
                except (KeyError, TypeError, ValueError):
                    pass
        return out
    algo = seg.get("algo_boundaries")
    if isinstance(algo, list) and algo:
        algo_set = set(_cut_list({"boundaries": algo}))
        out |= {b for b in _cut_list(seg) if b not in algo_set}
    for r in seg.get("guided_walk") or []:
        if not isinstance(r, dict) or r.get("removed"):
            continue
        try:
            if r.get("corrected_frame") is not None:
                out.add(int(r["corrected_frame"]))
            elif r.get("confirmed"):
                out.add(int(r["algo_frame"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def uncalled_boundaries(seg: dict) -> List[int]:
    """The cut frames of ``seg`` no person explicitly accepted, moved or
    added (called_frames). Empty means every boundary is a person's call."""
    called = called_frames(seg)
    return [b for b in _cut_list(seg) if b not in called]


def uncalled_reason(seg: dict) -> str:
    """Words for a person when ``seg`` has cuts nobody called, '' otherwise."""
    left = uncalled_boundaries(seg)
    if not left:
        return ""
    n = len(_cut_list(seg))
    shown = ", ".join(str(f) for f in left[:10]) + (" ..." if len(left) > 10 else "")
    return ("%d of %d boundaries were saved without being explicitly accepted or "
            "moved (frames %s)" % (len(left), n, shown))


# ---------------------------------------------------------------------------
# Are these a video's finished cuts?
# A full video has 21 boundaries: the last one closes segment 20 as the tray
# moves out. Fewer (or more) is finished only when a filming problem says which
# pellets the video has (filming_problem.py). Every way of saving or releasing
# hand cuts asks here, so an unfinished set is never taken as finished.
# ---------------------------------------------------------------------------

def _full_words(n: int) -> str:
    return ("A full video has %d boundaries: one at the start of each of the 20 segments "
            "and one at the end of segment 20, where the tray moves out to the right. "
            "This one has %d." % (filming_problem.FULL_BOUNDARIES, n))


# In a filming-problem record: [frame the person called, frame the cut was saved
# on] when making room for unfilmed pellets moved it (finished_cuts).
MOVED_KEY = "moved_cut"


def finished_cuts(boundaries, problem: Optional[dict] = None):
    """``(cuts to write, filming-problem record or None)`` when ``boundaries``,
    the cuts a person placed, can be saved as a video's finished cuts; raises
    ``filming_problem.ProblemError`` (the words are for the person) when not.

    ``problem`` is the person's filming-problem answer for THIS video
    (filming_problem.record). One only suggested from elsewhere
    (``from_video``) is not an answer and is ignored. The cuts returned hold
    the placeholders of pellets that were not filmed."""
    cuts = sorted(int(b) for b in boundaries)
    if len(cuts) < 2:
        raise filming_problem.ProblemError("At least two cuts are needed to make a segment.")
    twice = [a for a, b in zip(cuts, cuts[1:]) if a == b]
    if twice:
        raise filming_problem.ProblemError("Two cuts are on frame %d." % twice[0])
    if problem and problem.get("from_video"):
        problem = None
    full = filming_problem.full_count(len(cuts))
    if not (problem or {}).get("pellets"):
        if not full:
            more = len(cuts) - filming_problem.FULL_BOUNDARIES
            raise filming_problem.ProblemError(
                _full_words(len(cuts)) + " "
                + ("Remove the extra %s." % ("one" if more == 1 else more) if more > 0 else
                   "Add the missing ones, or say which segments the video has."))
        return cuts, problem
    plan = filming_problem.plan(cuts, problem["kind"], problem["pellets"])
    # "Started late" and "missing" say nothing about the end of the tray: the
    # pellets after the last cut must still be cut, or named as not there.
    if not full and problem["kind"] in (filming_problem.STARTED_LATE, filming_problem.MISSING):
        rest = set(range(plan.numbers[-1] + 1, filming_problem.PELLETS_PER_TRAY + 1))
        if problem["kind"] == filming_problem.MISSING:
            rest -= set(filming_problem.parse_pellets(str(problem["pellets"])
                                                      .strip("[]")))
        if rest:
            raise filming_problem.ProblemError(
                "With that answer the last boundary closes segment %d, not segment %d. Add "
                "the boundaries up to the end; if the video really stops there, answer "
                "'Only some segments are usable' instead." % (plan.numbers[-1],
                                                              filming_problem.PELLETS_PER_TRAY))
    done = dict(problem, placeholders=plan.placeholders, unusable_pellets=plan.unusable)
    # A late start on frame 0 has its first cut pushed along to make room for
    # the places before it; the save moves the person's call with the cut.
    done.pop(MOVED_KEY, None)
    first = next(b for b in plan.boundaries if b not in plan.placeholders)
    if first != cuts[0]:
        done[MOVED_KEY] = [cuts[0], first]
    return plan.boundaries, done


def incomplete_reason(seg: dict) -> str:
    """Words for a person when a saved segments file does not hold a finished
    set of cuts (its count is not 21 and no filming problem in it says which
    pellets the video has), '' otherwise."""
    if ((seg or {}).get(filming_problem.KEY) or {}).get("pellets"):
        return ""
    n = len(_cut_list(seg))
    if filming_problem.full_count(n):
        return ""
    return ("its saved cuts are not a finished set: %s Nothing says which segments the "
            "video has" % _full_words(n))


# ---------------------------------------------------------------------------
# Unfinished cuts, and a person's note on the video
# ---------------------------------------------------------------------------

# Cuts a person saved as unfinished, to carry on later. WHY a file of its own:
# the segments file is not touched, so no step, release or count can read an
# unfinished set as the video's cuts; only the segmentation fixer reads this.
UNFINISHED_SUFFIX = "_cuts_unfinished.json"


def save_unfinished(bundle, stem: str, seg: dict, cuts, calls, removed_calls,
                    by: str, problem: Optional[dict] = None) -> Path:
    """Keep ``cuts`` and the person's calls on them in the video's queue folder.
    ``seg`` is the segments document they were worked on from. Nothing else of
    the video changes and it stays in the queue."""
    path = Path(bundle) / (stem + UNFINISHED_SUFFIX)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "by": by, "at": datetime.now().isoformat(), "base_boundaries": _cut_list(seg),
        "boundaries": sorted(int(b) for b in cuts), "calls": list(calls),
        "removed_calls": list(removed_calls), "problem": problem}, indent=2))
    os.replace(tmp, path)
    return path


def load_unfinished(bundle, stem: str, seg: dict) -> Optional[dict]:
    """The unfinished cuts kept for this video, or None. None also when the
    segments file's cuts are no longer the ones they were worked on from."""
    try:
        doc = json.loads((Path(bundle) / (stem + UNFINISHED_SUFFIX)).read_text(encoding="utf-8"))
        if doc["base_boundaries"] != _cut_list(seg):
            return None
        return doc
    except (OSError, ValueError, KeyError, TypeError):
        return None


def drop_unfinished(bundle, stem: str) -> None:
    """Forget the unfinished cuts (finished cuts were saved, or thrown away)."""
    try:
        (Path(bundle) / (stem + UNFINISHED_SUFFIX)).unlink()
    except OSError:
        pass


def video_notes(bundle, stem: str) -> List[str]:
    """Every note a person left in any copy of this video's review, oldest
    first: notes on the whole video, and notes on a pellet (named)."""
    from .causal_review_io import UNMATCHED_ANSWERS_KEY, review_copies
    found = {}
    for doc in review_copies(stem, [Path(bundle)]):
        records = list(doc.get("segments") or []) + list(doc.get(UNMATCHED_ANSWERS_KEY) or [])
        for rec in records:
            if not isinstance(rec, dict):
                continue
            number = rec.get("segment_num")
            for e in [rec] + list(rec.get("earlier_notes") or []):
                text = str((e or {}).get("notes") or "").strip()
                if text:
                    words = text if number is None else "Pellet %s: %s" % (number, text)
                    at = str(e.get("reviewed_at") or "")
                    found[words] = max(at, found.get(words, ""))
    return sorted(found, key=found.get)


def add_video_note(bundle, stem: str, text: str, seg: dict) -> None:
    """Keep a person's note on the whole video where reviewer notes live: the
    video's review (bundle copy and lasting copy), as a note that belongs to no
    pellet. It answers nothing, changes no answer and is never dropped by a
    later save or re-cut."""
    text = str(text or "").strip()
    if not text:
        return
    from . import triage_answers as ta
    from .causal_review_io import (UNMATCHED_ANSWERS_KEY, _get_timestamp, _get_username,
                                   load_causal_review, segments_from_segmentation)
    segments = segments_from_segmentation(seg)
    for s in segments:
        s["pellet_num"] = s["segment_num"]
    earlier, _ = load_causal_review(stem, Path(bundle))
    note = {"segment_num": None, "segment_span": None, "human": {"outcome": None},
            "answers": {"reviewed": False}, "notes": text,
            "reviewer": _get_username(), "reviewed_at": _get_timestamp()}
    ta.write_review(video_stem=stem, review_dir=Path(bundle), algo_dir=Path(bundle),
                    segment_list=segments, review_records={}, segments_data=seg or None,
                    unmatched_answers=list((earlier or {}).get(UNMATCHED_ANSWERS_KEY) or []) + [note],
                    in_queue_bundle=True)


# Two cuts this close or closer are nearly always one tray move marked twice.
# The segmentation fixer asks about them; a table save, with nobody to ask,
# refuses the video.
DOUBLED_CUT_FRAMES = 5


# ---------------------------------------------------------------------------
# A person's calls on the boundaries, and the gates of a save
# (the segmentation fixer and the phone re-segmentation window)
# ---------------------------------------------------------------------------

def login_name() -> str:
    """Who a call or a save is recorded as."""
    return os.environ.get("USERNAME", os.environ.get("USER", "unknown"))


def call_record(frame: int, action: str, shown: Optional[int] = None) -> dict:
    """A person's explicit call on the cut now at ``frame``."""
    rec = {"frame": int(frame), "action": action, "by": login_name(),
           "at": datetime.now().isoformat()}
    if shown is not None:
        rec["shown_frame"] = int(shown)
    return rec


def removal_record(frame: int, action: str = "removed") -> dict:
    """The record that a person took the cut at ``frame`` away."""
    return {"frame": int(frame), "action": action, "by": login_name(),
            "at": datetime.now().isoformat()}


def uncalled_cuts(boundaries, calls: dict) -> List[int]:
    """Cut frames nobody has accepted, moved or added yet, in order."""
    return [b for b in sorted(boundaries) if int(b) not in calls]


def calls_to_store(boundaries, calls: dict, removed_calls) -> list:
    """The boundary_calls records a save stores, in the order it stores them."""
    return [calls[f] for f in sorted(calls) if f in boundaries] + list(removed_calls)


def doubled_cuts(boundaries) -> list:
    """Pairs of cuts DOUBLED_CUT_FRAMES apart or less."""
    cuts = sorted(int(b) for b in boundaries)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a <= DOUBLED_CUT_FRAMES]


def must_ask_all_there_is(n_cuts: int, problem: Optional[dict]) -> bool:
    """True when fewer than a full video's cuts are saved and nothing the
    person said yet tells which segments they are."""
    short = not filming_problem.full_count(n_cuts) and n_cuts < filming_problem.FULL_BOUNDARIES
    return short and bool((problem or {}).get("from_video")
                          or not (problem or {}).get("pellets"))


def unfinished_words(stem: str, n_cuts: int) -> tuple:
    """(short line, full account) after cuts were kept as unfinished."""
    said = "Saved as unfinished: %d of %d boundaries." % (n_cuts, filming_problem.FULL_BOUNDARIES)
    return said, ("%s %s is NOT cut yet: it stays in the re-segmentation queue and "
                  "nothing was released. Open it again to carry on." % (said, stem))


def saved_words(stem: str, boundaries, original_boundaries, removed, release_words: str) -> str:
    """What a finished save did, for the person."""
    n_added = len([b for b in boundaries if b not in original_boundaries])
    n_removed = len([b for b in original_boundaries if b not in boundaries])
    saved = ("Saved %d cuts for %s (%d added, %d removed). Original archived."
             % (len(boundaries), stem, n_added, n_removed)
             + ("  %d downstream file(s) computed from the old cuts were "
                "archived and removed; they are computed again when the video "
                "is next run."
                % len(removed) if removed else ""))
    # Whether the video was released (release_after_hand_cuts gates it on the
    # routing reason).
    return saved + release_words


def is_released(bundle, stem: str) -> bool:
    """True when the video carries its clear marker."""
    return (Path(bundle) / ("%s_deep_review_cleared.json" % stem)).exists()


def suggest_to_recording(stem: str, problem: dict) -> None:
    """A problem named at Save is offered when the recording's other videos are
    opened; each has its own cuts, so nothing in them is changed."""
    try:
        filming_problem.apply_to_recording(
            stem, problem, filming_problem.same_recording(stem))
    except Exception as err:
        logger.warning("Not suggested for the recording's other videos: %s", err)


class AnswersNotMarked(RuntimeError):
    """The cuts were saved but the pellets a filming problem makes unusable
    could not be marked; the video is not released."""


class HandCutsNotSaved(RuntimeError):
    """The cuts were not saved; ``stage`` says which step refused
    ('archive' or 'invalidate') and the message says why."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def invalidate_stale_downstream(seg_path, video_stem, archive_dir):
    """Archive-then-remove every output computed from boundaries that are
    about to be replaced.

    A boundary change voids reaches, outcomes, assignments and features --
    they all describe the OLD cuts. Leaving them in place re-circulated
    corrected videos to triage with data for different spans, and risked a
    causal reach attributed to the wrong pellet. Removing them
    also forces every stage to recompute even under a reuse-scoped rerun.

    Raises on failure -- the caller must refuse the save rather than leave a
    half-invalidated video. Returns the list of archived+removed file names.
    """
    removed = []
    for suffix in DOWNSTREAM_SUFFIXES:
        stale = Path(seg_path).parent / (video_stem + suffix)
        if stale.exists():
            # The folder is made here, only when something goes into it, so a
            # save that has nothing to archive leaves no empty archive folder.
            Path(archive_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(stale, Path(archive_dir) / stale.name)
            stale.unlink()
            removed.append(stale.name)
    return removed


def archive_dir_for(seg_path, kind: str = "segmentation_before_human_fix") -> Path:
    """The dated folder a save copies the replaced files into.

    The segmentation fixer's place: ``<Processing>/_archived/
    segmentation_before_human_fix_<time>`` (``kind`` names the first part: a
    re-run from the segmentation step keeps what it replaces under
    ``segmentation_before_rerun_<time>``, in the same place), where ``<Processing>`` is the
    shared Processing folder that holds the review queues. WHY the same
    place for every editor: one place to look for what a person's cuts
    replaced, and no new folder kind in the lab's tree. A machine with no
    review queues configured (steps run by hand) keeps it beside the segments
    file instead. "_archived" folders are never read as live outputs
    (pipeline/analyzed_tree.SUPERSEDED_DIR_NAMES).
    """
    stamp = "%s_%s" % (kind, datetime.now().strftime("%Y%m%d_%H%M%S"))
    root = None
    try:
        from mousereach.config import Paths
        review_root = getattr(Paths, "REVIEW_ROOT", None)
        if review_root:
            root = Path(review_root).parent / "_archived"
    except Exception:
        root = None
    if root is None:
        root = Path(seg_path).parent / "_archived"
    return root / stamp


def _inside(folder: Path, root) -> bool:
    if not root:
        return False
    try:
        f, r = Path(folder).resolve(), Path(root).resolve()
    except Exception:
        return False
    return f == r or r in f.parents


def save_refusal(folder, video_stem: str) -> Optional[str]:
    """Why a person's cuts may NOT be saved into ``folder`` from a cut editor
    that can open any folder, or None when they may (module docstring says
    why each rule exists). The text is shown to the person as it is."""
    folder = Path(folder)
    if not folder.is_dir():
        return ("%s is no longer there (the watcher or another window moved this "
                "video while it was open here). Nothing was saved. Load the video "
                "again from where it is now." % folder)
    from mousereach.pipeline.analyzed_tree import filed_tree_refusal
    if filed_tree_refusal(folder):
        return ("%s is filed: it passed every check and its files are the record "
                "of that run. Its cuts are not changed from this screen. Nothing "
                "was saved." % video_stem)
    from mousereach.pipeline.publication_lock import lock_refusal
    try:
        locked = lock_refusal(video_stem, "saving cuts")
    except Exception as e:
        locked = ("whether %s is locked for a publication could not be checked "
                  "(%s); not saving cuts." % (video_stem, e))
    if locked:
        return locked + " Nothing was saved."
    try:
        from mousereach.config import Paths
        review_root = getattr(Paths, "REVIEW_ROOT", None)
        deep = getattr(Paths, "DEEP_REVIEW", None)
    except Exception:
        review_root = deep = None
    if _inside(folder, review_root) and not _inside(folder, deep):
        return ("%s is in a review queue other than re-segmentation. Cuts are "
                "set in re-segmentation: in the review window press 'Escalate: "
                "bad segmentation -> re-segmentation', then set the cuts there. "
                "Nothing was saved." % video_stem)
    return None


def mark_as_hand_cuts(seg: dict, boundaries, algo_boundaries, corrected_by: str) -> dict:
    """``seg`` with the fields that make its cuts a person's (module docstring,
    point 1). The reason the video was sent for its cuts is answered now
    (``needs_human`` moves to ``needs_human_resolved``): leaving it set would
    send the video straight back on the next pass."""
    seg = dict(seg or {})
    seg["needs_human_resolved"] = list(seg.get("needs_human") or [])
    seg["boundaries"] = [int(b) for b in boundaries]
    seg["algo_boundaries"] = [int(b) for b in algo_boundaries]
    seg["boundary_source"] = "human"
    seg["corrected_by"] = corrected_by
    seg["corrected_at"] = datetime.now().isoformat()
    seg["needs_human"] = []
    # What the tray-chain segmenter recorded about each cut it placed
    # (resegmented.boundary_marks) described ITS cuts; the person's now stand,
    # so the record moves aside, as needs_human does.
    if seg.get("boundary_decisions") is not None:
        seg["boundary_decisions_resolved"] = seg.pop("boundary_decisions")
    return seg


def commit_hand_cuts(seg_path, video_stem: str, seg: dict, archive_dir) -> List[str]:
    """Write ``seg`` (already marked by ``mark_as_hand_cuts``) as the video's
    segments file, in the fixer's order: copy the file it replaces into
    ``archive_dir``, archive and remove everything computed from the old cuts,
    then replace the file in one step.

    Raises HandCutsNotSaved before the segments file is touched when the
    original cannot be archived or the old outputs cannot be removed.
    Returns the names of the outputs archived and removed."""
    seg_path = Path(seg_path)
    try:
        if seg_path.is_file():
            Path(archive_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(seg_path, Path(archive_dir) / seg_path.name)
    except Exception as e:
        raise HandCutsNotSaved("archive", "Refusing to overwrite the original: %s" % e)
    try:
        removed = invalidate_stale_downstream(seg_path, video_stem, archive_dir)
    except Exception as e:
        raise HandCutsNotSaved("invalidate", "The corrected cuts were NOT saved: %s" % e)
    tmp = seg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(seg, indent=2))
    os.replace(tmp, seg_path)
    return removed


# ---------------------------------------------------------------------------
# Ground truth's cuts are a person's cuts
# ---------------------------------------------------------------------------
# WHY: "What a human said is correct and is
# what the algorithms that come after ... should use as the correct result."
# The ground-truth tool (review/ground_truth_widget.py) lets a person set or
# confirm every cut, and saves each one with ``determined: true`` in
# ``<video>_unified_ground_truth.json``. Before this those cuts were used only
# to evaluate the segmenter: the production cuts stayed the algorithm's, so
# reaches, outcomes, reach assignment and kinematics were computed on frames a
# person had said belong to another pellet. A ground-truth file whose cuts are
# ALL determined now sets the video's cuts exactly as the segmentation fixer
# does (mark_as_hand_cuts + commit_hand_cuts): ``boundary_source: "human"``,
# everything computed from the old cuts archived and removed, answers given on
# the old cuts placed by their frames or asked again. A file with any cut nobody
# determined is not a statement about the cuts (the tool seeds its list with
# the algorithm's) and is not applied.
GT_CUTS_SOURCE = "ground_truth"


def ground_truth_cuts(video_stem: str, extra_dirs=()) -> Optional[dict]:
    """The cuts a person determined in the video's ground-truth file, or None.

    Returns ``{"boundaries": [...], "determined_by": "a, b", "determined_at":
    <newest determined_at>, "path": <file>}`` only when the file has at least
    one cut and EVERY cut is determined (older files say ``verified``). The
    file is found as every other step finds it (causal_review_io.find_gt: the
    folders given first, then the configured ground-truth roots). An
    unreadable file returns None and says so in the log; the segmenter's own
    cuts then stand, exactly as before this rule existed."""
    from mousereach.review.causal_review_io import find_gt
    try:
        path = find_gt(video_stem, extra_dirs=tuple(d for d in extra_dirs if d))
    except Exception as e:
        print("[hand_cuts] %s: looking for ground truth failed (%s); its cuts are not "
              "applied" % (video_stem, e))
        return None
    if path is None:
        return None
    try:
        gt = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception as e:
        print("[hand_cuts] %s: ground-truth file %s could not be read (%s); its cuts "
              "are not applied" % (video_stem, Path(path).name, e))
        return None
    raw = ((gt or {}).get("segmentation") or {}).get("boundaries") or []
    if not raw:
        return None
    frames, who, when = [], set(), []
    for b in raw:
        if not isinstance(b, dict):
            return None
        if not b.get("determined", b.get("verified", False)):
            return None
        try:
            frames.append(int(b["frame"]))
        except (KeyError, TypeError, ValueError):
            return None
        by = b.get("determined_by", b.get("verified_by"))
        if by:
            who.add(str(by))
        at = b.get("determined_at", b.get("verified_at"))
        if at:
            when.append(str(at))
    return {
        "boundaries": sorted(frames),
        "determined_by": ", ".join(sorted(who)) or gt.get("last_modified_by")
                         or gt.get("created_by") or "unknown",
        "determined_at": max(when) if when else (gt.get("last_modified_at") or None),
        "path": Path(path),
    }


def _when(value) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def ground_truth_cuts_due(seg: Optional[dict], gt_cuts: Optional[dict]) -> Optional[str]:
    """Why ``gt_cuts`` (ground_truth_cuts) should now be written over the
    segments file ``seg``, or None when they should not.

    * No ground-truth cuts, or the segments file already holds exactly them:
      nothing to do.
    * The segments file holds the SEGMENTER's cuts: the ground truth is a
      person's statement and replaces them.
    * It holds a PERSON's cuts from the segmentation fixer: both are a
      person's word, so the newer one stands -- the ground truth only when its
      newest determination is later than the fixer's save (``corrected_at``).
      WHY not "ground truth always wins": a person who re-cuts a video in the
      fixer after making its ground truth has corrected their earlier cuts.
    * It holds cuts written from an earlier version of the ground-truth file
      (``cuts_source: ground_truth``) and the file has changed since: the
      file's current cuts replace them."""
    if not gt_cuts:
        return None
    seg = seg or {}
    have = [int(b) for b in (seg.get("boundaries") or []) if isinstance(b, (int, float))]
    if have == list(gt_cuts["boundaries"]):
        return None
    if seg.get("boundary_source") != "human":
        return "the ground truth's cuts replace the segmenter's"
    if seg.get("cuts_source") == GT_CUTS_SOURCE:
        return "the ground-truth file's cuts changed since they were applied"
    fixed, gt_at = _when(seg.get("corrected_at")), _when(gt_cuts.get("determined_at"))
    if fixed is None or (gt_at is not None and gt_at > fixed):
        return "the ground truth's cuts are newer than the cuts saved in the segmentation fixer"
    return None


def apply_ground_truth_cuts(seg_path, video_stem: str, extra_dirs=()) -> Optional[str]:
    """Write the ground truth's cuts as the video's cuts when they are due
    (ground_truth_cuts_due), through the fixer's own save. Returns words for
    the log when they were written, else None.

    Never in the filed tree or on a video locked for a publication
    (save_refusal's first rules): a filed video's results are final,
    so this applies to videos processed from now on.
    Easy/Flat trays are never cut (segmentation/core/batch.process_single
    returns before calling this)."""
    seg_path = Path(seg_path)
    gt_cuts = ground_truth_cuts(video_stem, extra_dirs=(seg_path.parent,) + tuple(extra_dirs))
    if not gt_cuts:
        return None
    try:
        seg = json.loads(seg_path.read_text(encoding="utf-8-sig")) if seg_path.is_file() else {}
    except Exception:
        seg = {}
    why = ground_truth_cuts_due(seg, gt_cuts)
    if why is None:
        return None
    from mousereach.pipeline.analyzed_tree import filed_tree_refusal
    if filed_tree_refusal(seg_path.parent):
        print("[hand_cuts] %s: filed; its ground truth's cuts are not applied (a filed "
              "video's results are final)" % video_stem)
        return None
    try:
        from mousereach.pipeline.publication_lock import lock_refusal
        if lock_refusal(video_stem, "applying ground-truth cuts"):
            return None
    except Exception:
        return None
    old = [int(b) for b in (seg.get("boundaries") or []) if isinstance(b, (int, float))]
    new = mark_as_hand_cuts(seg, gt_cuts["boundaries"], old, gt_cuts["determined_by"])
    new["cuts_source"] = GT_CUTS_SOURCE
    new["ground_truth_file"] = gt_cuts["path"].name
    new["ground_truth_determined_at"] = gt_cuts["determined_at"]
    new.setdefault("video_name", video_stem)
    removed = commit_hand_cuts(seg_path, video_stem, new, archive_dir_for(seg_path))
    moved = sum(1 for a, b in zip(old, gt_cuts["boundaries"]) if a != b) + abs(
        len(old) - len(gt_cuts["boundaries"]))
    return ("%s: %s (%d cut(s) differ; determined by %s); %d output(s) of the old cuts "
            "archived and removed" % (video_stem, why, moved, gt_cuts["determined_by"],
                                      len(removed)))


def is_uncut_bundle(bundle: Path) -> bool:
    """A queue folder that is a video sent here with no segments file: a
    Pillar tray (Easy and Flat are never segmented; Clear releases them), with
    a routing record or review manifest saying a route put it here, and not a
    hidden folder or a leftover kept for a person."""
    from mousereach.config import is_outcome_free_tray
    from mousereach.watcher.review_routing import LEFT_NOTE
    bundle = Path(bundle)
    stem = bundle.name
    if stem.startswith(".") or is_outcome_free_tray(stem):
        return False
    if (bundle / LEFT_NOTE).exists():
        return False
    return any((bundle / n).is_file() for n in (
        "%s_routing.json" % stem, "%s_manifest.json" % stem, "manifest.json"))


def find_pose_file(bundle: Path, stem: str, video_dir=None) -> Optional[Path]:
    """The video's DLC pose file: in the bundle, else where the review manifest
    says, else beside the video (``video_dir``). None when there is none."""
    bundle = Path(bundle)
    pose = next(iter(bundle.glob("%sDLC*.h5" % stem)), None)
    if pose is None:
        try:
            man = json.loads((bundle / ("%s_manifest.json" % stem)).read_text())
            cand = man.get("canonical_dlc_h5_path")
            if cand and Path(cand).is_file():
                pose = Path(cand)
        except Exception:
            pass
    if pose is None and video_dir is not None:
        pose = next(iter(Path(video_dir).glob("%sDLC*.h5" % stem)), None)
    return pose


def save_fixer_cuts(seg_path, stem: str, seg: dict, boundaries, original_boundaries,
                    calls, by: str, *, problem: Optional[dict] = None,
                    length: int = 0, cleared_by: Optional[str] = None):
    """The segmentation fixer's Save once every question has been answered:
    mark the cuts as a person's, record what was done with each one, archive and
    remove what was computed from the old cuts, write the segments file, mark
    the pellets a filming problem makes unusable, and release the video when
    saving its cuts answers why it was queued. The fixer and a save from a
    table both save through here.

    ``boundaries`` and ``problem`` are what finished_cuts returned: the cuts to
    write and the filming-problem record (None for a full video). ``calls`` are
    the boundary_calls records (BOUNDARY_CALLS_KEY) in the order they are
    stored; ``length`` the video's frame count,
    used only for a video with no segments file yet; ``cleared_by`` the label
    on the release marker (None: this login).

    Returns ``(removed file names, release words)``. Raises HandCutsNotSaved
    (nothing written) or AnswersNotMarked (cuts written, not released)."""
    seg_path = Path(seg_path)
    bundle = seg_path.parent
    uncut = not seg_path.is_file()
    archive = (seg_path.parents[3] / "_archived"
               / ("segmentation_before_human_fix_%s"
                  % datetime.now().strftime("%Y%m%d_%H%M%S")))
    # The fields every later step reads; boundary_source "human" keeps the
    # segmenter from replacing the cuts on the re-run (module docstring).
    seg = mark_as_hand_cuts(seg, boundaries, original_boundaries, by)
    placed = bool((problem or {}).get("pellets"))
    unusable = list(problem.get("unusable_pellets") or []) if placed else []
    placeholders = list(problem.get("placeholders") or []) if placed else []
    if uncut:
        # The first segments file of a video the segmenter could not cut.
        # fps: the segmenter's own default (it never reads the video's).
        seg.update({"video_name": stem, "total_frames": int(length), "fps": 60.0,
                    "candidates": [],
                    "note": "No segmenter output: every cut set by hand."})
        try:
            from .release_cli import _routing_reason
            why = _routing_reason(bundle, stem)
        except Exception:
            why = ""
        seg["needs_human_resolved"] = [why or "no segments file"]
    # What was done with every cut, keyed by frame: the proof, read by
    # resegmented_since_entry and release_after_hand_cuts, that every boundary
    # was explicitly accepted, moved or added. The older position-keyed
    # "guided_walk" record of an earlier save describes other cuts; the
    # archived copy keeps it.
    seg[BOUNDARY_CALLS_KEY] = list(calls)
    was, now = (problem or {}).get(MOVED_KEY) or (None, None)
    if now is not None:
        seg[BOUNDARY_CALLS_KEY] = [
            dict(c, frame=now, shown_frame=c.get("shown_frame", was))
            if c.get("frame") == was and c.get("action") in CALLED_ACTIONS else c
            for c in calls]
    seg.pop("guided_walk", None)
    seg.pop(filming_problem.KEY, None)
    if problem:
        seg[filming_problem.KEY] = problem
    seg[BOUNDARY_CALLS_KEY] += [
        {"frame": b, "action": "added", "by": problem["by"], "at": problem["at"],
         "note": "keeps the place of a pellet that was not filmed"}
        for b in placeholders]

    removed = commit_hand_cuts(seg_path, stem, seg, archive)
    drop_unfinished(bundle, stem)          # finished cuts replace any unfinished ones

    if unusable:
        # Before the release below: the re-run must find these answers.
        try:
            filming_problem.save_answers(bundle, stem, seg, problem["kind"],
                                         unusable, problem.get("note", ""))
        except Exception as e:
            raise AnswersNotMarked(str(e))
    return removed, release_after_hand_cuts(bundle, stem, cleared_by=cleared_by)


def asked_again_note(bundle: Path, stem: str) -> str:
    """Words for the status line when, after these cuts, earlier answers will
    be asked again in triage after the re-run (review_gate.recut_voided_open,
    the gate's own count): every pellet holding an earlier answer the new cuts
    could not place by its frames (the same rule on every video). Answers the
    new cuts place are applied and not counted. '' when there are none or the
    check cannot run -- the gate makes the same check either way, so the note
    is information only."""
    try:
        from mousereach.watcher.review_gate import recut_voided_open
        n = len(recut_voided_open(stem, bundle))
    except Exception:
        return ""
    if not n:
        return ""
    return ("  %d pellet(s) answered on the old cuts will be asked again in triage "
            "after the re-run." % n)


def release_after_hand_cuts(bundle, stem: str, cleared_by: Optional[str] = None) -> str:
    """Release a re-segmentation bundle whose cuts a person just saved, when
    that answers why it was queued. Returns words for the status line ('' when
    the folder is not a queued bundle).

    Saving hand cuts finishes the work the video was routed here FOR when the
    routing reason names segmentation -- but the clear marker is a blanket
    human-clear token the watcher gate honors, so writing it for a bundle
    routed on other grounds (e.g. a QC hold) would release concerns nobody
    addressed. Gate on the routing reason."""
    try:
        bundle = Path(bundle)
        marker = bundle / f"{stem}_deep_review_cleared.json"
        routing = bundle / f"{stem}_routing.json"
        if not routing.is_file() or marker.exists():
            return ""
        # Every boundary must be a person's explicit call before the video
        # leaves re-segmentation (comment at
        # BOUNDARY_CALLS_KEY). The segmentation fixer refuses such a save; this
        # catches any other cut editor that saved into the queue.
        try:
            seg = json.loads((bundle / f"{stem}_segments.json").read_text(encoding="utf-8"))
        except Exception:
            seg = {}
        left = uncalled_reason(seg)
        if left:
            return ("  NOT released: %s. Open it in the segmentation fixer, accept "
                    "or move each remaining boundary and save." % left)
        short = incomplete_reason(seg)
        if short:
            return ("  NOT released: %s. Open it in the segmentation fixer and "
                    "finish it." % short)
        from .release_cli import _names_segmentation, _routing_reason
        reason_txt = _routing_reason(bundle, stem)
        if not _names_segmentation(reason_txt):
            return ("  NOT auto-released: routed for '%s', which fixing "
                    "cuts does not address -- use Re-segmentation Review's "
                    "tool's Clear when that is resolved."
                    % (reason_txt or "an unrecorded reason"))
        # Create-only, never into a recreated folder
        # (causal_review_io.write_clear_marker_once says why).
        from .causal_review_io import (write_clear_marker_once,
                                       _get_username, _get_timestamp)
        if write_clear_marker_once(marker, {
            "type": "deep_review_cleared",
            "video_stem": stem,
            "cleared_by": cleared_by or _get_username(),
            "cleared_at": _get_timestamp(),
            "reason": "segmentation corrected by hand",
            "gated_on": "boundary_source",
            "routing_reason": reason_txt,
        }):
            # The release only marks it finished; how it gets back is said
            # in the one shared sentence (after_release.py).
            from .after_release import NEXT_STEP
            return ("  Released back to the pipeline. " + NEXT_STEP
                    + asked_again_note(bundle, stem))
        return ("  Not released from here: it has "
                "already left the queue or been released.")
    except Exception as e:
        return "  (release check failed: %s)" % e

"""Bulk release check for deep-review bundles -- a human-invoked CLI.

``mousereach-review-release`` lists every bundle in the deep-review queue with
its review completeness, and (with ``--clear``) writes the release marker for
the complete ones. It exists because completing a review and releasing the
bundle are two separate acts in the review tool, and the second one was being
skipped: bundles sat in the queue with every segment answered and no marker,
so the watcher's return scan never picked them up.

Completeness is judged by ``causal_review_io.is_answered`` -- the one
definition of a person's answer every other check uses -- on the answers whose
frames match each CURRENT segment (``answered_segments``). WHY not
``human.outcome is not None``, the test this used before: the review window
saves a pellet left with no outcome picked with the algorithm's "triaged" in
its outcome and ``reviewed: False``, and a pellet sent back with "are you
sure?" keeps its old outcome under ``reviewed: False``. Both are open
questions; the old test counted both as answered, so a bundle could be
released with a pellet nobody had decided.

A bundle whose every segment is answered is complete whoever cut it. A
hand-corrected segmentation (``boundary_source == "human"`` in the bundle's
segments file) also finishes a bundle that still has open pellets -- WHEN the
video was waiting for its cuts (cuts_answer_the_hold). That gates it: the clear marker is a
blanket human-clear token the watcher gate honors, so releasing a bundle
routed for e.g. a QC hold on the strength of a cut-fix would clear a concern
nobody addressed. Such bundles are listed as held back, with their reason.
They are never released by "release everything finished": only when a person
who has seen the reason chooses them (by name or ``--held`` here, "Release
held videos..." in the window), on the same condition as the review window's
Clear button -- every cut set or confirmed since the video arrived.

This deliberately stays a human-invoked bulk form of the review tool's own
CLEAR button, writing the same marker the button writes. Whether clearing
should happen automatically on full answers is an open design decision; until
that is made, a person runs this.
"""

import argparse
import re
import sys
import json
from pathlib import Path
from typing import List, Optional, Tuple

import logging
logger = logging.getLogger(__name__)


SEGMENTATION_REASON_KEYWORDS = ("segmentation", "mislabel", "re-seg", "reseg")


def _names_segmentation(reason: str) -> bool:
    """Does a routing reason say the bundle is here for a segmentation
    problem? Deliberately keyword-loose: reasons are free text."""
    r = (reason or "").lower()
    return any(k in r for k in SEGMENTATION_REASON_KEYWORDS)


def _routing_record(bundle: Path, stem: str) -> dict:
    """The bundle's routing record ({} if absent or unreadable)."""
    p = Path(bundle) / f"{stem}_routing.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except Exception:
        return {}


def _routing_reason(bundle: Path, stem: str) -> str:
    """The routed_reason recorded when the bundle entered the queue ('' if
    the routing manifest is absent or unreadable)."""
    return str(_routing_record(bundle, stem).get("routed_reason", ""))


QC_HOLD_REASON = "qc_needs_review"

# Reasons (their beginnings) that hold a video for something new cuts do not
# settle.
_OTHER_HOLD_STARTS = (QC_HOLD_REASON, "triage_failed", "staged for review")
_FLAGGED_START = "reviewer flagged session"


def cuts_answer_the_hold(bundle: Path, stem: str) -> bool:
    """True when a person setting this video's cuts is what it was waiting
    for, so saving them releases it.

    Decided by where it is held: a video in the re-segmentation queue (or
    recorded as held at segmentation) waits for its cuts, however the reason
    is worded. Not when the reason is a different kind of hold: the quality
    check, a quality check that could not run, a staged review, a picture that
    froze, or a flagged session whose note is about something other than the
    cuts. A reason that names segmentation counts wherever the bundle is. No
    recorded reason: not known, so it stays held."""
    record = _routing_record(bundle, stem)
    reason = str(record.get("routed_reason", "")).strip().lower()
    if not reason or reason.startswith(_OTHER_HOLD_STARTS):
        return False
    if reason.startswith(_FLAGGED_START) and " -- " in reason:
        note = reason.partition(" -- ")[2]
        return _names_segmentation(note) or bool(re.search(r"boundar|\bcuts?\b", note))
    if _names_segmentation(reason):
        return True
    if "frozen" in reason:
        return False
    if record.get("held_at_step") == "segmentation":
        return True
    try:
        from mousereach.config import Paths
        queue = getattr(Paths, "DEEP_REVIEW", None)
        return bool(queue) and Path(bundle).parent == Path(queue)
    except Exception:
        return False


def qc_hold_findings(bundle: Path, stem: str) -> list:
    """What the automatic quality check found that held this video, in plain
    words: one line per CRITICAL flag in the bundle's ``<stem>_triage.json``
    ("segment 3: ..." or "whole video: ..."). Empty when the file is missing,
    unreadable or holds no critical flag.

    WHY: a quality-check hold is routed with the bare reason
    ``qc_needs_review``, and what the check actually found was only in
    ``_triage.json``, a file no review tool read -- the person was told the
    video was flagged but not what to look at. The routed reason itself is
    left as the bare word on purpose: the return scan matches it exactly to
    re-check and release such holds, and the re-segmentation tool releases a
    video whose reason names segmentation; a flag description in the reason
    could match either by accident."""
    p = Path(bundle) / f"{stem}_triage.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for f in doc.get("flags") or []:
        if not isinstance(f, dict) or f.get("severity") != "critical":
            continue
        where = ("segment %s" % f["segment_num"]
                 if f.get("segment_num") is not None else "whole video")
        out.append("%s: %s" % (where, f.get("description") or f.get("category") or "?"))
    return out


def describe_routing_reason(bundle: Path, stem: str) -> str:
    """The routed reason for showing to a person: for a quality-check hold,
    followed by what the check found (qc_hold_findings), and by why it was in
    a queue before a re-run from segmentation took it back, when one did
    (review_routing.kept_reasons_text: a reviewer's escalation note stays in
    view)."""
    reason = _routing_reason(bundle, stem)
    if reason == QC_HOLD_REASON:
        found = qc_hold_findings(bundle, stem)
        if found:
            reason = "%s (the quality check found: %s)" % (reason, "; ".join(found))
    try:
        from mousereach.watcher.review_routing import kept_reasons_text
        kept = kept_reasons_text(bundle, stem)
    except Exception:
        kept = ""
    if kept:
        reason = ("%s. Earlier: %s" % (reason, kept)) if reason else ("Earlier: %s" % kept)
    return reason


def _boundary_source_human(bundle: Path, stem: str) -> bool:
    """True when a person set this bundle's segment cuts by hand or confirmed them (causal_review_io.cuts_taken_as_made)."""
    p = Path(bundle) / f"{stem}_segments.json"
    try:
        from .causal_review_io import cuts_taken_as_made
        return cuts_taken_as_made(json.loads(p.read_text(encoding="utf-8")))
    except Exception as err:
        logger.warning('Could not read %s, so its boundaries count as not human-made: %s', p, err)
        return False


def _bundle_dirs(queue_root: Optional[Path]) -> List[Path]:
    if not queue_root or not Path(queue_root).exists():
        return []
    return sorted(d for d in Path(queue_root).iterdir()
                  if d.is_dir() and not d.name.startswith("."))


def classify_queue(queue_root: Optional[Path]) -> dict:
    """Classify every bundle in a deep-review queue by how (and whether) it
    can be released. SHARED ENGINE: the napari Review Queues tab's release
    button is the primary interface -- the target user has no computing
    background and nothing may exist CLI-only; the CLI below is the button's
    terminal mirror for power users and scripting. Keys:
      complete        [(stem, answered, total)]   every segment answered, whoever cut it
      fixed_release   [(stem, reason)]            cuts hand-fixed AND it waited for its cuts
      fixed_held      [(stem, reason)]            cuts hand-fixed, routed for something
                                                  else, and pellets still open: the
                                                  review window shows it
      partial_walk    [(stem, a, t, n_asked)]     every TRIAGED segment answered (human judges)
      partial         [(stem, answered, total)]
      unreviewed      [stem]
      already         [stem]                      marker present, awaiting the return scan
      not_resegmented [(stem, why)]               nobody re-segmented it since it arrived:
                                                  it cannot leave (review/resegmented.py)
    """
    from mousereach.config import is_outcome_free_tray
    from mousereach.review.resegmented import resegmented_since_entry
    out = {"complete": [], "fixed_release": [], "fixed_held": [],
           "partial_walk": [], "partial": [], "unreviewed": [], "already": [],
           "not_resegmented": []}
    for bundle in _bundle_dirs(queue_root):
        stem = bundle.name
        if not is_outcome_free_tray(stem):
            ok, why = resegmented_since_entry(bundle, stem)
            if not ok:
                out["not_resegmented"].append((stem, why))
                continue
        if (bundle / f"{stem}_deep_review_cleared.json").is_file():
            out["already"].append(stem)
            continue
        # Every pellet answered is complete WHOEVER cut the video. WHY first:
        # after the hand-cut test, a bundle whose cuts a
        # person had re-set AND whose every pellet a person had answered, but
        # which was sent here for a reason other than segmentation (a quality
        # hold, a flagged session), was "held back" here, while the review
        # window would not open it (nothing left to answer) and the fixer
        # would not list it (already re-cut): no way out at all.
        answered, total = _completeness(bundle, stem)
        if total and answered == total:
            out["complete"].append((stem, answered, total))
            continue
        if _boundary_source_human(bundle, stem):
            reason = _routing_reason(bundle, stem)
            if cuts_answer_the_hold(bundle, stem):
                out["fixed_release"].append((stem, reason))
            else:
                out["fixed_held"].append(
                    (stem, reason or "(no routing reason recorded)"))
            continue
        if answered:
            # Partial by full coverage; maybe complete for every segment that
            # was actually ASKED (a triage-style walk). Listed for a human --
            # never auto-released, because the review file does not record
            # which unanswered segments were skipped vs never shown.
            try:
                from mousereach.review.triage_status import triage_status
                st = triage_status(bundle, stem)
                asked = set(st.triaged)
                from mousereach.review.triage_status import resolved_segments
                seg_doc = _segments_doc(bundle, stem)
                got = resolved_segments(_effective_review(bundle, stem, seg_doc), seg_doc)
                if asked and asked <= got:
                    out["partial_walk"].append((stem, answered, total, len(asked)))
                    continue
            except Exception:
                pass
            out["partial"].append((stem, answered, total))
        else:
            out["unreviewed"].append(stem)
    return out


def _write_marker_once(path: Path, doc: dict) -> bool:
    """Create the clear marker ``path`` holding ``doc``; False (nothing
    written) when its bundle folder is gone or a marker is already there.
    The one marker writer, causal_review_io.write_clear_marker_once, which
    says why it never creates the folder or overwrites a marker."""
    from mousereach.review.causal_review_io import write_clear_marker_once
    return write_clear_marker_once(path, doc)


def release_finished(queue_root: Path, cls: Optional[dict] = None,
                     only=None, held=()):
    """Write the release marker for every releasable bundle (complete +
    fixed_release). Returns (n_released, failures) where failures is a list of
    'stem: error' strings. Partial bundles are never touched.

    ``only``: release the finished ones among these names only (None = all).
    ``held``: held-back videos (fixed_held) a person chose after seeing why
    they were routed. Nothing held back is released unless named here; one
    whose routing reason changed since ``cls``, or that is open in a review
    window (the person there has its Clear button), is left.

    ``cls`` is the list the person confirmed (the Review Queues tab shows it
    before asking). The queue is classified AGAIN here and a bundle is
    released only if it is releasable in BOTH. WHY: the tab's list can be
    minutes old; in that time a bundle can have left the queue, been sent
    back, or had its cuts or answers changed, and releasing on the old list
    would clear a video nobody finished. A bundle that is no longer
    releasable, whose folder is gone, or that already has a marker is
    skipped (not a failure) -- it is simply not released by this press."""
    from mousereach.review.causal_review_io import _get_username, _get_timestamp
    fresh = classify_queue(queue_root)
    if cls is None:
        cls = fresh
    now_complete = {stem for stem, *_ in fresh["complete"]}
    now_fixed = {stem for stem, *_ in fresh["fixed_release"]}
    n, failures = 0, []
    jobs = []
    for stem, a, t in cls["complete"]:
        if stem in now_complete and (only is None or stem in only):
            jobs.append((stem, {"reason": "bulk release: every segment answered",
                                "gated_on": "is_answered"}))
    for stem, r in cls["fixed_release"]:
        if stem in now_fixed and (only is None or stem in only):
            jobs.append((stem, {"reason": "segmentation corrected by hand",
                                "gated_on": "boundary_source",
                                "routing_reason": r}))
    chosen = set(held)
    for stem, r in cls["fixed_held"]:
        # The pair, not the name: a reason the person has not seen is not theirs
        # to have overruled.
        if stem not in chosen or (stem, r) not in fresh["fixed_held"]:
            continue
        try:
            from mousereach.review.review_claims import holder
            open_by = holder(Path(queue_root) / stem)
        except Exception as e:
            failures.append(f"{stem}: whether it is open in a review window cannot be told ({e})")
            continue
        if open_by:
            failures.append(f"{stem}: open in a review window ({open_by}); use its Clear button there")
            continue
        jobs.append((stem, {"reason": "released by a person who chose it, after its cuts were set by hand",
                            "gated_on": "resegmented_since_entry",
                            "routing_reason": r}))
    for stem, extra in jobs:
        doc = {"type": "deep_review_cleared", "video_stem": stem,
               "cleared_by": _get_username(), "cleared_at": _get_timestamp()}
        doc.update(extra)
        try:
            if _write_marker_once(
                    Path(queue_root) / stem / f"{stem}_deep_review_cleared.json", doc):
                n += 1
        except Exception as e:
            failures.append(f"{stem}: {e}")
    return n, failures


def _segments_doc(bundle: Path, stem: str) -> Optional[dict]:
    """The bundle's segments document, or None when absent or unreadable."""
    p = Path(bundle) / f"{stem}_segments.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except Exception as err:
        logger.warning('Could not read %s, so answers count by segment number: %s', p, err)
        return None


def _effective_review(bundle: Path, stem: str, seg_doc: Optional[dict]) -> Optional[dict]:
    """The bundle's review as the review window sees it: every copy (the
    bundle's and the durable one), and for each current segment the newest
    answer or recheck a person gave about its frames
    (causal_review_io.merge_review_copies). WHY: the bundle copy alone can
    lack an answer only the durable copy still holds, or still show an answer
    a later recheck reopened. None when no copy exists."""
    from mousereach.review.causal_review_io import effective_review
    return effective_review(stem, [bundle], seg_doc)


def _completeness(bundle: Path, stem: str) -> Tuple[int, int]:
    """(answered, total) segments for the bundle's review (_effective_review):
    answered by ``is_answered``, matched to the CURRENT segments by frames
    when the bundle has a segments file (total = its segments), else by
    number (total = the bundle copy's records). (0, 0) when the bundle holds
    no readable review file."""
    from mousereach.review.causal_review_io import segments_from_segmentation
    from mousereach.review.triage_status import resolved_segments
    p = bundle / f"{stem}_causal_review.json"
    if not p.is_file():
        return 0, 0
    try:
        own = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return 0, 0
    segs = [r for r in (own.get("segments") or []) if isinstance(r, dict)]
    seg_doc = _segments_doc(bundle, stem)
    doc = _effective_review(bundle, stem, seg_doc) or own
    current = segments_from_segmentation(seg_doc) if seg_doc else []
    if current:
        return len(resolved_segments(doc, seg_doc)), len(current)
    return len(resolved_segments(doc)), len(segs)


def why_not_released(cls: dict, stem: str) -> str:
    """Why a video a person named is not one that can be released, from the
    queue's classification."""
    for s, why in cls["not_resegmented"]:
        if s == stem:
            return why
    if stem in cls["already"]:
        return "it is already released and waits for the next pass"
    for key in ("partial_walk", "partial", "unreviewed"):
        if any((x if isinstance(x, str) else x[0]) == stem for x in cls[key]):
            return ("pellets are still open and its cuts were not set by hand: "
                    "open Re-segmentation Review and use Clear")
    return "it is not in the re-segmentation queue"


def _only_named(cls: dict, names: set) -> dict:
    return {k: [x for x in v if (x if isinstance(x, str) else x[0]) in names]
            for k, v in cls.items()}


# What happens to a released bundle, for the help text and the listing (the
# same fact as after_release.NEXT_STEP, which is printed after a release).
from mousereach.review.after_release import TAKEN_BACK_HOW as NEXT_STEP_FOR_HELP  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="mousereach-review-release",
        description="List the videos in the re-segmentation queue by whether "
                    "they can leave it; --clear releases them by writing "
                    "{stem}_deep_review_cleared.json (nothing else is changed: "
                    "no cuts, answers or routing record). A video never leaves "
                    "unless every cut was set or confirmed since it arrived. "
                    "A HELD BACK video (cuts set by hand, but sent there for "
                    "something else and with pellets open) is released only "
                    "when you name it or add --held: that says, like the review "
                    "window's Clear button, that its reason is dealt with. "
                    "The window form is the Review Queues tab (Release finished "
                    "videos, Release held videos...). " + NEXT_STEP_FOR_HELP,
        epilog="Example: mousereach-review-release   (list, with reasons), then "
               "mousereach-review-release VIDEO1 VIDEO2 --clear")
    ap.add_argument("videos", nargs="*", metavar="VIDEO",
                    help="videos in the queue: list only these; with --clear, "
                         "release only these, held-back ones included")
    ap.add_argument("--clear", action="store_true",
                    help="release every FINISHED video (every segment answered, "
                         "or cuts set by hand and sent there for segmentation), "
                         "or only the named ones. Without this flag, list only.")
    ap.add_argument("--held", action="store_true",
                    help="with --clear, release the HELD BACK videos too (all "
                         "of them, or the named ones). Run without --clear "
                         "first and read their reasons.")
    args = ap.parse_args(argv)

    from mousereach.config import Paths
    from mousereach.review.causal_review_io import (
        _get_username, _get_timestamp, _write_json,
    )

    queue = getattr(Paths, "DEEP_REVIEW", None)
    bundles = _bundle_dirs(queue)
    if not bundles:
        print(f"Re-segmentation queue is empty or missing: {queue}")
        return 0

    cls = classify_queue(queue)
    every = cls
    names = set()
    if args.videos:
        from mousereach.watcher.run_one import video_id_of
        names = {video_id_of(v) for v in args.videos}
        cls = _only_named(cls, names)
    complete, partial = cls["complete"], cls["partial"]
    unreviewed, already = cls["unreviewed"], cls["already"]
    fixed_release, fixed_held = cls["fixed_release"], cls["fixed_held"]
    partial_walk = cls["partial_walk"]
    not_reseg = cls["not_resegmented"]

    print(f"Re-segmentation queue: {len(bundles)} bundle(s)")
    print(f"  complete (every segment answered): {len(complete)}")
    for stem, a, t in complete:
        print(f"    {stem}  {a}/{t}")
    print(f"  segmentation fixed by hand, releasable (routed for "
          f"segmentation): {len(fixed_release)}")
    for stem, r in fixed_release:
        print(f"    {stem}  [{r}]")
    print(f"  segmentation fixed by hand, HELD BACK (routed for something "
          f"a cut-fix does not address; released only when named or with "
          f"--held): {len(fixed_held)}")
    for stem, r in fixed_held:
        why = describe_routing_reason(Path(queue) / stem, stem) or r
        print(f"    {stem}  [{why}]".encode("ascii", "replace").decode("ascii"))
    print(f"  answered for every triaged segment (partial walk -- human "
          f"judgement, use the Clear button): {len(partial_walk)}")
    for stem, a, t, k in partial_walk:
        print(f"    {stem}  {a}/{t} answered, all {k} triaged covered")
    print(f"  partial: {len(partial)}")
    for stem, a, t in partial:
        print(f"    {stem}  {a}/{t}")
    print(f"  no review answers yet: {len(unreviewed)}")
    print(f"  NOT re-segmented since it arrived -- cannot leave until someone "
          f"sets or confirms every cut in the segmentation fixer: {len(not_reseg)}")
    for stem, why in not_reseg:
        print(f"    {stem}")
    if already:
        print(f"  already cleared (marker present, awaiting return scan): "
              f"{len(already)}")

    held = [s for s, _ in fixed_held] if (names or args.held) else []
    if not args.clear:
        if complete or fixed_release:
            print("\nRun again with --clear to release the complete and "
                  "fixed-releasable bundle(s). " + NEXT_STEP_FOR_HELP)
        if fixed_held:
            print("To release held-back video(s) whose reason is dealt with: "
                  "name them with --clear, or add --held.")
        return 0

    releasable = {s for s, *_ in complete + fixed_release} | set(held)
    not_named = sorted(names - releasable)
    for stem in not_named:
        print(f"[NOT RELEASED] {stem}: {why_not_released(every, stem)}"
              .encode("ascii", "replace").decode("ascii"))
    n, failures = release_finished(Path(queue), cls, held=held)
    for f in failures:
        print(f"[FAIL] {f}")
    print(f"\nReleased {n} of {len(releasable)} releasable bundle(s).")
    if n:
        from mousereach.review.after_release import NEXT_STEP
        print(NEXT_STEP)
    skipped = len(releasable) - n - len(failures)
    if skipped:
        print(f"  {skipped} not released: since the list was made they left the "
              f"queue, were released by someone else, or are no longer finished.")
    return 1 if (not_named or (names and n < len(releasable))) else 0


if __name__ == "__main__":
    sys.exit(main())

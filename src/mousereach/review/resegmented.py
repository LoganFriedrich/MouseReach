"""Has a person re-segmented this video since it was sent to deep review?

Deep review is where a video's cuts are fixed. A video may leave it only once
a person has set or confirmed every boundary in the segmentation fixer AFTER
the video last entered the queue: a video that was not re-segmented cannot
leave deep review. Calls made before it entered do not count: a video sent
back to deep review is there because those very cuts were found wrong.
Without this rule a clear marker alone released a video, and an old clear
from an earlier deep review sent an escalated video straight back to triage
on the same cuts.

Where a person's boundary calls are recorded: ``{stem}_segments.json`` saved
by the segmentation fixer, with ``boundary_source == "human"`` and
``corrected_at``. The fixer saves the whole list of cuts the person accepted,
and that file is the one the pipeline cuts the video by on the re-run. A save counts only when EVERY cut in it is
a person's explicit call -- accepted as placed, moved, or added -- by the
``boundary_calls`` record the fixer writes beside the cuts
(hand_cuts.BOUNDARY_CALLS_KEY). The fixer refuses to save otherwise; a save
with boundaries left unwalked keeps the video in the
queue until a person walks the rest.

A ground-truth file is NOT proof of re-segmentation (though it would be, if every
one of its boundaries were determined). WHY: nothing writes ground-truth
boundaries into the segments file, so on the re-run the segmenter cuts the
video again exactly as before and everything after it was computed on the
cuts the person had replaced. Whether ground-truth boundaries should be
written through as hand cuts is an open decision; until it is made, cuts
are set in the fixer.

When the video entered the queue is ``routed_at`` in ``{stem}_routing.json``,
written by every route into a queue. A bundle whose ``routed_at`` cannot be
read is dated by entered_deep_review_at's fallbacks (never "any time ever"),
and one that cannot be dated at all cannot leave until that is put right.

Easy and Flat trays are never segmented and are not
subject to this rule; callers check ``is_outcome_free_tray`` first.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import logging
logger = logging.getLogger(__name__)


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as err:
        logger.warning('Could not read %s, so it counts as absent: %s', path, err)
        return None


def _epoch(text) -> Optional[float]:
    """Seconds since the epoch for an ISO time written by this package
    (``datetime.now().isoformat()``), or None when it cannot be read."""
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except (TypeError, ValueError):
        return None


def _created(path: Path) -> Optional[float]:
    """When ``path`` was created, where the file system records it:
    ``st_birthtime`` where it exists, else ``st_ctime`` on Windows (creation
    time there). Elsewhere ``st_ctime`` is the last metadata change, not the
    creation, so it is not used."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    t = getattr(st, "st_birthtime", None)
    if t is None and os.name == "nt":
        t = st.st_ctime
    return t


def entered_deep_review_at(bundle: Path, stem: str) -> Optional[str]:
    """ISO time the bundle last entered its queue, or None if it cannot be
    told at all.

    ``routed_at`` in ``{stem}_routing.json`` when it can be read. Otherwise
    the LATEST of: the routing record's modified time (it is written when the
    video is routed), the review manifest's ``provenance.staged_at`` (written
    when the bundle is staged), and the bundle folder's creation time.

    WHY a fallback, and why the latest: with no readable ``routed_at`` the
    rule would accept ANY hand cut ever saved -- including the very cuts a
    video was sent back here to have fixed. Each fallback is a time at or
    after the video arrived, so the latest of them is the safe side: a cut
    saved after it is certainly a new one, and at worst a person confirms
    the cuts once more."""
    bundle = Path(bundle)
    routing = bundle / f"{stem}_routing.json"
    doc = _read(routing)
    if doc and _epoch(doc.get("routed_at")) is not None:
        return str(doc["routed_at"])
    times = []
    try:
        times.append(routing.stat().st_mtime)
    except OSError:
        pass
    for name in (f"{stem}_manifest.json", "manifest.json"):
        man = _read(bundle / name)
        if man:
            t = _epoch((man.get("provenance") or {}).get("staged_at"))
            if t is not None:
                times.append(t)
            break
    t = _created(bundle)
    if t is not None:
        times.append(t)
    if not times:
        return None
    return datetime.fromtimestamp(max(times)).isoformat()


def resegmented_since_entry(bundle: Path, stem: str) -> Tuple[bool, str]:
    """(True, how) when a person called every boundary after the video entered
    deep review; (False, why not) otherwise -- the reason is worded for the
    person who has to act on it."""
    bundle = Path(bundle)
    entered = entered_deep_review_at(bundle, stem)
    if entered is None:
        return False, ("not re-segmented: when this video arrived in the queue "
                       "cannot be told (no routing record, review manifest or "
                       "folder date could be read), so no saved cuts can be "
                       "shown to be new. Check that its folder can be read, "
                       "then set or confirm every cut in the segmentation "
                       "fixer and save.")
    entered_t = _epoch(entered)

    def after_entry(when) -> bool:
        t = _epoch(when)
        return t is not None and t >= entered_t

    seg = _read(bundle / f"{stem}_segments.json")
    if seg and seg.get("boundary_source") == "human":
        if after_entry(seg.get("corrected_at")):
            # Saved after it arrived -- but every boundary must be a
            # person's explicit accept or move (hand_cuts.BOUNDARY_CALLS_KEY). A save that left boundaries
            # unwalked does not let the video leave; the fixer lists it
            # again and carries the calls already made (carried_calls).
            from .hand_cuts import incomplete_reason, uncalled_reason
            short = incomplete_reason(seg)
            if short:
                return False, ("not re-segmented: %s. Open it in the segmentation "
                               "fixer and finish it; it leaves the queue after "
                               "that." % short)
            left = uncalled_reason(seg)
            if left:
                return False, ("not re-segmented: %s. Open it in the segmentation "
                               "fixer, accept or move each remaining boundary and "
                               "save; it leaves the queue after that." % left)
            return True, "cuts saved by %s at %s" % (seg.get("corrected_by"),
                                                      seg.get("corrected_at"))
        stale = ("its cuts were last set by hand at %s, before it was sent "
                 "here at %s" % (seg.get("corrected_at"), entered))
    else:
        stale = "nobody has set its cuts by hand"

    return False, ("not re-segmented: %s. Open it in the segmentation fixer, "
                   "set or confirm every cut and save; it leaves the queue "
                   "after that." % stale)


def carried_calls(bundle: Path, stem: str, seg: Optional[dict] = None) -> dict:
    """{cut frame: call record} of the explicit boundary calls the segmentation
    fixer keeps when it opens this bundle, so the person walks only the
    boundaries nobody called yet. Empty when none may be kept.

    Kept only when the cuts on file are a person's AND either they were saved
    after the video entered this queue (an earlier save on this visit that
    left boundaries unwalked) or the video was sent here for exactly that
    reason (hand_cuts.RECUT_REMAINING_REASON). WHY not otherwise: a video sent
    here for any other reason after an earlier hand save is here because those
    cuts were found wrong, so none of their calls stand (module docstring)."""
    from .hand_cuts import BOUNDARY_CALLS_KEY, RECUT_REMAINING_REASON, called_frames
    bundle = Path(bundle)
    if seg is None:
        seg = _read(bundle / f"{stem}_segments.json")
    if not seg or seg.get("boundary_source") != "human":
        return {}
    entered = entered_deep_review_at(bundle, stem)
    saved, came = _epoch(seg.get("corrected_at")), _epoch(entered)
    this_visit = saved is not None and came is not None and saved >= came
    routing = _read(bundle / f"{stem}_routing.json") or {}
    for_remaining = RECUT_REMAINING_REASON in str(routing.get("routed_reason") or "")
    if not (this_visit or for_remaining):
        return {}
    out = {}
    recs = seg.get(BOUNDARY_CALLS_KEY)
    if isinstance(recs, list):
        for r in recs:
            if isinstance(r, dict) and r.get("action") != "removed" and r.get("frame") is not None:
                try:
                    out[int(r["frame"])] = dict(r, carried_from=seg.get("corrected_at"))
                except (TypeError, ValueError):
                    pass
        return out
    for f in called_frames(seg):
        out[int(f)] = {"frame": int(f), "action": "accepted", "shown_frame": int(f),
                       "by": seg.get("corrected_by"), "at": seg.get("corrected_at"),
                       "carried_from": seg.get("corrected_at"),
                       "note": "from the older guided-walk record"}
    return out


def needs_recut(bundle: Path, stem: str) -> Tuple[bool, str]:
    """(True, why) when this re-segmentation bundle can leave only after a
    person sets or confirms its cuts, and nobody has done that since it
    arrived; (False, why not) otherwise.

    WHY one question for the segmentation fixer's list: every way out of the
    queue for a pillar video requires the proof above (the return scan, the
    Clear button, the release button). The fixer must not list only bundles
    that came for a segmentation reason and whose cuts were never set by
    hand. Two kinds of bundle would then have no way out at all: one whose cuts a
    person had set on an EARLIER visit and that was sent back (its old hand
    cuts hid it, yet they no longer count), and one sent for another reason,
    such as a flagged session or a quality hold (no segmentation reason, so
    never listed, yet the proof is still required). The fixer now lists
    exactly the bundles this says need it, so each has a visible next step.

    Easy and Flat trays are never segmented and never need this."""
    from mousereach.config import is_outcome_free_tray
    if is_outcome_free_tray(stem):
        return False, "Easy/Flat tray: not segmented"
    ok, why = resegmented_since_entry(bundle, stem)
    if ok:
        return False, why
    return True, why


# ---------------------------------------------------------------------------
# What the tray-chain segmenter knew about each boundary it placed
# ---------------------------------------------------------------------------
# The segments file of a video the segmenter left to a person holds the cuts it
# placed, and under ``boundary_decisions`` which of them it decided (the number
# on the tray proved the pellet) and which it left to a person, with the reason
# and the rule (segmentation/core/engine.py). The fix-segmentation tool shows
# the placed cuts as proposals a person accepts or moves, as it always has for a
# machine's cuts, and uses the functions below to MARK the doubtful ones. Qt-free,
# so the words can be tested. A file written by an older segmenter has no such
# key: nothing is marked and nothing is said.

def boundary_marks(seg: Optional[dict]) -> dict:
    """``{cut frame: {"decided": bool, "pellet": int or None, "rule": str, "reason": str}}``
    for the cuts the segmenter recorded a decision for (empty for an older file)."""
    out = {}
    for d in (seg or {}).get("boundary_decisions") or []:
        try:
            out[int(d["frame"])] = {"decided": bool(d.get("decided")), "pellet": d.get("pellet"),
                                    "rule": str(d.get("rule") or ""), "reason": str(d.get("reason") or "")}
        except (KeyError, TypeError, ValueError):
            continue
    return out


def doubtful_frames(seg: Optional[dict], boundaries=None) -> list:
    """the cut frames the segmenter left to a person, in order. ``boundaries``
    (the cuts as they stand in the window) limits the answer to cuts still there."""
    marks = boundary_marks(seg)
    keep = None if boundaries is None else {int(b) for b in boundaries}
    return sorted(f for f, m in marks.items() if not m["decided"] and (keep is None or f in keep))


def boundary_note(seg: Optional[dict], frame: int) -> str:
    """Plain words about one cut for the walk: whether the segmenter decided it or
    left it to the person, and why; '' when it recorded nothing about this cut."""
    m = boundary_marks(seg).get(int(frame))
    if m is None:
        return ""
    if m["decided"]:
        return "The segmenter decided this cut: %s." % (m["reason"] or "it is proven by the tray number")
    return ("THE SEGMENTER LEFT THIS CUT TO YOU: %s. It put it here only as a proposal."
            % (m["reason"].replace("left to a person: ", "") or "it could not decide"))


def segmenter_summary(seg: Optional[dict]) -> str:
    """One or two sentences for the top of the window: how many cuts the
    segmenter left to the person, which pellets it left unplaced, and that the
    tray stopped early when it did; '' for a file without the segmenter's record."""
    marks = boundary_marks(seg)
    if not marks:
        return ""
    detail = (seg or {}).get("segmenter_detail") or {}
    parts = []
    n_doubt = sum(1 for m in marks.values() if not m["decided"])
    if n_doubt:
        parts.append("%d of %d cuts are marked: the segmenter left them to you" % (n_doubt, len(marks)))
    else:
        parts.append("the segmenter decided all %d cuts it placed" % len(marks))
    if detail.get("fewer_presentations"):
        parts.append("the tray shows only %s presentations, fewer than a full tray: confirm where the last "
                     "stretch ends and that no later pellet was presented" % (detail.get("pellets_presented") or "?"))
    un = detail.get("unplaced_pellets") or []
    if un:
        parts.append("no cut was placed for pellet(s) %s: add them where they belong"
                     % ", ".join(str(u.get("pellet")) for u in un))
    return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Why a video is in the re-segmentation queue, in one short line
# ---------------------------------------------------------------------------

def why_here_short(bundle, stem: str, seg: Optional[dict] = None, uncut: bool = False) -> str:
    """The one plain line the re-segmentation panel shows under the video's
    name: ``Here because: ...``. Built from facts about the bundle (no segments
    file, the routing reason, what the segmenter flagged), never by trimming
    the long account: no times, no instructions. The full account (what it
    waits for, when it was sent) is the line's tooltip and part of the help.

    The first of these that applies: the segmenter could not run; it ran but
    found no candidate at all and no decision (its cuts are an even grid that
    means nothing, unless a person has set them since); the walk was
    left unfinished (hand_cuts.RECUT_REMAINING_REASON); a quality-check hold;
    the segmenter flagged its own cuts (``needs_human``); the routing reason
    names segmentation; otherwise the one thing true of every video listed
    (resegmented.needs_recut): a person has to set or confirm its cuts."""
    from .hand_cuts import RECUT_REMAINING_REASON
    from .release_cli import QC_HOLD_REASON, _names_segmentation, _routing_reason
    seg = seg or {}
    if uncut:
        why = "the segmenter could not cut this video"
    elif (not seg.get("candidates") and not seg.get("boundary_decisions")
          and seg.get("boundary_source") != "human"):
        why = "the segmenter could not find its cuts"
    else:
        reason = _routing_reason(Path(bundle), stem)
        if RECUT_REMAINING_REASON in reason:
            why = "not every boundary was confirmed by a person"
        elif reason == QC_HOLD_REASON:
            why = "the quality check flagged it"
        elif seg.get("needs_human"):
            why = "the segmenter was not sure of its cuts"
        elif _names_segmentation(reason):
            why = "its cuts were sent for a person to check"
        else:
            why = "its cuts need a person to set or confirm them"
    return "Here because: " + why

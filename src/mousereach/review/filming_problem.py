"""A problem with the filming, recorded as an answer: the amber button of both
review tools, and "this is all the video has" in the re-segmentation tool.

WHY THIS EXISTS
---------------
A recording can start late, end early, skip a pellet or be useless. The review
tools could only move boundaries, so a video like that had no right answer: it
stayed in a queue, or its pellets were numbered wrongly (a late start makes the
second pellet "segment 1", and every later one is compared with the wrong hand
score). A person now says what happened, in both review tools, with one button.

THE FIVE ANSWERS (``CHOICES``)
------------------------------
* ``unusable``      nothing in the video can be used: set aside for good;
* ``started_late``  the first full segment is pellet N;
* ``ended_early``   the last full segment is pellet N;
* ``missing``       these pellets were never filmed;
* ``only``          only these pellets can be used.

HOW A PELLET THAT WAS NOT FILMED IS KEPT
----------------------------------------
Everything after segmentation takes a pellet's number from its place in the
list of cuts. So a pellet that was not filmed KEEPS ITS PLACE as a placeholder
segment (one frame long; before a late start, the frames before the first full
segment), and every later pellet keeps its true number with no other change.
Which cuts are placeholders is recorded in the segments file (``KEY``).

Every pellet that cannot be used gets a person's review answer with the outcome
``no_pellet``: it is not counted as a presented pellet, never asked in triage,
never compared with a hand score. A person's answer already has all of these
properties, so no later step needs a rule of its own.

A WHOLE VIDEO THAT CANNOT BE USED
---------------------------------
Its folder moves from the review queue to ``Processing/Review/_Problematic/
<video>/`` with ``<video>_unusable_video.json`` (what, why, who, when). Nothing
is deleted. ``set_aside_reason`` is what the watchers ask (locate.
held_or_filed_on_share), so no computer takes the video in again. Undo:

    mousereach-recording-issue --undo-video VIDEO

ONE RECORDING, EIGHT VIDEOS
---------------------------
A filming problem belongs to the recording, so to every video cut from it
(``same_recording``). "unusable" can be applied to all of them at once. For the
others each video has its own cuts, so the answer is left beside it as a
suggestion (``PROPOSED_SUFFIX``), shown when the video is opened.

Qt-free. ASCII-only output.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

KEY = "filming_problem"
OUTCOME = "no_pellet"
PELLETS_PER_TRAY = 20
# A boundary at the start of each segment and one at the end of the last.
FULL_BOUNDARIES = PELLETS_PER_TRAY + 1
UNUSABLE_SUFFIX = "_unusable_video.json"
PROPOSED_SUFFIX = "_filming_problem_proposed.json"

UNUSABLE, STARTED_LATE, ENDED_EARLY, MISSING, ONLY = (
    "unusable", "started_late", "ended_early", "missing", "only")

# (kind, what the person reads, what the box beside it asks or "")
CHOICES = (
    (UNUSABLE, "The whole video is unusable. Set it aside for good.", ""),
    (STARTED_LATE, "The recording started late.", "The first full segment is pellet"),
    (ENDED_EARLY, "The recording ended early.", "The last full segment is pellet"),
    (MISSING, "Some segments are missing from the video.", "Missing pellets (e.g. 7 or 7, 9)"),
    (ONLY, "Only some segments are usable.", "Usable pellets (e.g. 5 or 3-9)"),
)


class ProblemError(ValueError):
    """The answer cannot be applied; the message says why, for the person."""


def full_count(n: int) -> bool:
    """True when ``n`` boundaries mark a video filmed in full."""
    return n == FULL_BOUNDARIES


def parse_pellets(text) -> List[int]:
    """'5', '3-9', '1, 4-6' -> sorted pellet numbers. ProblemError otherwise."""
    out = set()
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        ends = [p.strip() for p in part.split("-")]
        if len(ends) > 2 or not all(p.isdigit() for p in ends):
            raise ProblemError("'%s' is not a pellet number. Type numbers like 5 or 3-9." % part)
        a, b = int(ends[0]), int(ends[-1])
        if a > b:
            a, b = b, a
        if a < 1 or b > PELLETS_PER_TRAY:
            raise ProblemError("Pellets are numbered 1 to %d." % PELLETS_PER_TRAY)
        out.update(range(a, b + 1))
    if not out:
        raise ProblemError("Type which pellet, for example 5 or 3-9.")
    return sorted(out)


class Plan(NamedTuple):
    boundaries: List[int]       # the cuts to save, placeholders included
    placeholders: List[int]     # which of them the program placed
    unusable: List[int]         # pellets (= segment numbers) that cannot be used
    numbers: List[int]          # pellet number of each segment between the person's cuts


def plan(boundaries, kind: str, pellets) -> Plan:
    """What answer ``kind`` does to a person's cuts. ``pellets`` is the text or
    list beside the choice. Raises ProblemError when it does not fit them."""
    cuts = sorted(int(b) for b in boundaries)
    m = len(cuts) - 1
    if m < 1:
        raise ProblemError("Set the start and the end of the usable segment first "
                           "(at least two boundaries).")
    given = parse_pellets(pellets) if isinstance(pellets, str) else sorted(int(p) for p in pellets)
    unusable = set()
    if kind == STARTED_LATE:
        if len(given) != 1:
            raise ProblemError("Type one number: the pellet of the first full segment.")
        numbers = list(range(given[0], given[0] + m))
    elif kind == ENDED_EARLY:
        if len(given) != 1:
            raise ProblemError("Type one number: the pellet of the last full segment.")
        if given[0] > m:
            raise ProblemError("The boundaries make only %d segments, so pellet %d is not among "
                               "them. Add the missing boundaries first." % (m, given[0]))
        numbers = list(range(1, m + 1))
        unusable = set(range(given[0] + 1, m + 1))
    elif kind == MISSING:
        numbers, n = [], 1
        while len(numbers) < m:
            if n not in given:
                numbers.append(n)
            n += 1
    elif kind == ONLY:
        if len(given) == m:
            numbers = list(given)       # the boundaries mark just these segments
        elif max(given) <= m:
            numbers = list(range(1, m + 1))
            unusable = set(numbers) - set(given)
        else:
            raise ProblemError("The boundaries make %d segments and you named %d usable pellets, "
                               "up to pellet %d. Set boundaries around just the usable "
                               "segments." % (m, len(given), max(given)))
    else:
        raise ProblemError("Choose what is wrong with the video.")
    if numbers[-1] > PELLETS_PER_TRAY and numbers != list(range(1, m + 1)):
        raise ProblemError("That would make the last segment pellet %d; a tray has %d. Check the "
                           "number, or remove the boundary that is too many."
                           % (numbers[-1], PELLETS_PER_TRAY))
    out, placed, before = [], [], 0
    for i, n in enumerate(numbers):
        start, gap = cuts[i], n - before - 1
        if gap:
            unusable.update(range(before + 1, n))
            if not out:
                # Before a late start: the frames before the first full segment.
                extra = list(range(gap))
                start = max(start, gap)
            else:
                extra = list(range(start - gap, start))
            if (out and extra[0] <= out[-1]) or start >= cuts[i + 1]:
                raise ProblemError("Boundaries %d and %d are too close together to keep a place "
                                   "for the missing pellets." % (out[-1] if out else start,
                                                                 cuts[i + 1]))
            out += extra
            placed += extra
        out.append(start)
        before = n
    out.append(cuts[-1])
    return Plan(out, placed, sorted(unusable), numbers)


def persons_cuts(seg_doc) -> List[int]:
    """The cuts of a segments file without the placeholders: what a person
    placed, and what the re-segmentation tool shows."""
    placed = {int(p) for p in ((seg_doc or {}).get(KEY) or {}).get("placeholders") or []}
    return [int(b) for b in (seg_doc or {}).get("boundaries") or [] if int(b) not in placed]


def record(kind: str, pellets, note: str, by: str, plan_: Optional[Plan] = None) -> dict:
    doc = {"kind": kind, "pellets": str(pellets or ""), "note": str(note or ""), "by": by,
           "at": datetime.now().isoformat(timespec="seconds")}
    if plan_ is not None:
        doc.update(placeholders=list(plan_.placeholders), unusable_pellets=list(plan_.unusable))
    return doc


def words(doc) -> str:
    """The recorded answer in one plain line."""
    kind = (doc or {}).get("kind")
    text = next((t for k, t, _ in CHOICES if k == kind), "")
    ask = next((a for k, _, a in CHOICES if k == kind), "").split(" (")[0]
    if ask and doc.get("pellets"):
        text += " %s %s." % (ask, doc["pellets"])
    if (doc or {}).get("note"):
        text += " Note: %s" % doc["note"]
    return text.strip()


# ------------------------------------------------- "this is all the video has"

def first_guess(m: int, suggested: Optional[dict]) -> str:
    """Which segments ``m`` segments are, to start from: the numbers given for
    another video of the recording when they fit, else counted from 1."""
    text, first = str((suggested or {}).get("pellets") or ""), 1
    try:
        given = parse_pellets(text)
        if (suggested or {}).get("kind") == ONLY and len(given) == m:
            return text
        if suggested.get("kind") == STARTED_LATE and given[0] + m - 1 <= PELLETS_PER_TRAY:
            first = given[0]
    except ProblemError:
        pass
    return str(first) if m == 1 else "%d-%d" % (first, first + m - 1)


def check_first(cuts, n_frames: int) -> List[str]:
    """Where a boundary may have been forgotten instead."""
    cuts = sorted(int(c) for c in cuts)
    gaps = [b - a for a, b in zip(cuts, cuts[1:])]
    if not gaps:
        return []
    usual = sorted(gaps)[len(gaps) // 2]
    look = ["no boundary from frame %d to %d" % (a, b)
            for a, b in zip(cuts, cuts[1:]) if b - a > 1.5 * usual]
    if n_frames - cuts[-1] > 0.75 * usual:
        look.append("the video goes on after the last boundary (frame %d of %d)"
                    % (cuts[-1], n_frames))
    return look


def all_there_is(cuts, text: str, by: str) -> Tuple[dict, List[int]]:
    """``(record, segments the video does not have)`` for the person's answer
    that ``cuts`` mark the segments ``text`` and there are no others.
    ProblemError when the text does not fit the cuts."""
    cuts = sorted(int(c) for c in cuts)
    m = len(cuts) - 1
    given = parse_pellets(text)
    if len(given) != m:
        raise ProblemError("That is %d segment(s), but the boundaries make %d."
                           % (len(given), m))
    plan_ = plan(cuts, ONLY, given)
    # Every pellet of the tray that is not named is not in the video.
    gone = [n for n in range(1, PELLETS_PER_TRAY + 1) if n not in given]
    return record(ONLY, str(text).strip(), "", by, plan_), gone


# ------------------------------------------------- the unusable pellets' answers

def answer_for(seg: dict, kind: str, note: str) -> dict:
    """A person's review record saying this pellet cannot be used."""
    from .causal_review_io import build_segment_record
    n = int(seg["segment_num"])
    return build_segment_record(
        segment_num=n, pellet_num=n, algo_outcome=seg.get("outcome"),
        algo_causal_reach=None, algo_interaction_frame=None, human_outcome=OUTCOME,
        human_causal_reach=None, is_phantom=False, agreed=False,
        answers={"reviewed": True, KEY: kind},
        notes=("Not usable (filming problem). %s" % (note or "")).strip(),
        segment_span={"start": int(seg["start_frame"]), "end": int(seg["end_frame"])})


def save_answers(folder, stem: str, seg_doc: dict, kind: str, pellets, note: str) -> List[int]:
    """Write the ``no_pellet`` answers for ``pellets`` of the video in
    ``folder`` (its other answers are kept: save_causal_review never drops
    one). Returns the pellets answered."""
    from . import triage_answers as ta
    from .causal_review_io import load_causal_review, segments_from_segmentation
    want = {int(p) for p in pellets}
    segs = segments_from_segmentation(seg_doc)
    for s in segs:
        s["pellet_num"] = s["segment_num"]
    records = {s["segment_num"]: answer_for(s, kind, note) for s in segs if s["segment_num"] in want}
    if not records:
        return []
    earlier, _ = load_causal_review(stem, Path(folder))
    ta.write_review(video_stem=stem, review_dir=Path(folder), algo_dir=Path(folder),
                    segment_list=segs, review_records=records, segments_data=seg_doc,
                    unmatched_answers=(earlier or {}).get("unmatched_answers"),
                    in_queue_bundle=True)
    return sorted(records)


# --------------------------------------------------- a whole video set aside

def _problematic() -> Optional[Path]:
    from mousereach.watcher.recording_issue import problematic_dir
    return problematic_dir()


def set_aside_reason(video_id: str, root=None) -> Optional[str]:
    """Why a person set this video aside as unusable, or None."""
    root = Path(root) if root else _problematic()
    if root is None:
        return None
    path = root / video_id / (video_id + UNUSABLE_SUFFIX)
    try:
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return str(doc.get("reason") or doc.get("note") or "no reason given")
    except (OSError, ValueError, AttributeError):
        return "its reason file could not be read"


def set_aside(folder, stem: str, note: str, by: str, db=None, root=None,
              because_of: str = "") -> Path:
    """Move the video's queue folder to _Problematic. Nothing is deleted.
    ProblemError (nothing moved) when it cannot be done."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.watcher.review_gate import (BUSY_MESSAGE, release_bundle_claim,
                                                take_bundle_claim)
    folder, root = Path(folder), Path(root) if root else _problematic()
    if root is None:
        raise ProblemError("The shared pipeline folder is not set up on this computer.")
    if not str(note or "").strip():
        raise ProblemError("Write a short note saying what is wrong with the video.")
    dest = root / stem
    if dest.exists():
        raise ProblemError("%s is already set aside; compare %s with the copy in the queue."
                           % (stem, dest))
    if not take_bundle_claim(stem):
        raise ProblemError(BUSY_MESSAGE)
    try:
        if not folder.is_dir():
            raise ProblemError("%s has already left the queue." % stem)
        reason = folder / (stem + UNUSABLE_SUFFIX)
        doc = {"video_id": stem, "kind": "unusable_video", "reason": note.strip(),
               "decided_by": by, "at": datetime.now().isoformat(timespec="seconds"),
               "moved_from": str(folder),
               "undo": "mousereach-recording-issue --undo-video %s" % stem}
        if because_of:
            doc["same_recording_as"] = because_of
        write_json_atomic(reason, doc, indent=1)
        root.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(folder, dest)      # one step: never half a video in each place
        except OSError as e:
            reason.unlink()
            raise ProblemError("%s could not be moved (is it open in another window?): %s"
                               % (stem, e))
    finally:
        release_bundle_claim(stem)
    _hold_row(db, stem, "set aside by %s as unusable: %s" % (by, note.strip()))
    return dest


def _hold_row(db, stem: str, reason: str) -> None:
    """Keep the watcher's row in a state no step works on ('deep_review', a
    person's hold). WHY not 'unresolvable': that state is taken up again when a
    file of the video turns up, and its posed copy is still on the drive."""
    if db is None:
        return
    try:
        row = db.get_video(stem)
        if row and row.get("state") not in ("deep_review", "crystallized"):
            db.force_state(stem, "deep_review", reason=reason)
    except Exception as e:
        print("[filming_problem] %s: the watcher's record was not updated (%s)" % (stem, e))


def undo(stem: str, root=None) -> Path:
    """Put a set-aside video back into the queue it came from."""
    root = Path(root) if root else _problematic()
    src = root / stem if root else None
    reason = src / (stem + UNUSABLE_SUFFIX) if src else None
    if reason is None or not reason.is_file():
        raise ProblemError("%s is not set aside as unusable." % stem)
    dest = Path(json.loads(reason.read_text(encoding="utf-8")).get("moved_from") or "")
    if dest.name != stem:
        raise ProblemError("The reason file of %s does not say where it came from." % stem)
    if dest.exists():
        raise ProblemError("%s already exists; nothing was moved." % dest)
    kept = src / ("%s_unusable_video_undone_%s.json"
                  % (stem, datetime.now().strftime("%Y%m%dT%H%M%S")))
    os.rename(reason, kept)
    try:
        os.rename(src, dest)
    except OSError:
        os.rename(kept, reason)
        raise
    return dest


# ------------------------------------------------- the other videos of a recording

def same_recording(stem: str, nas_root=None) -> List[str]:
    """The other videos cut from the recording ``stem`` was cut from, by the
    server's list of recordings (collage_index). [] when it is not found."""
    from mousereach.watcher import collage_index
    from mousereach.watcher.recording_issue import expected_sessions
    if nas_root is None:
        from mousereach.config import Paths
        nas_root = Paths.NAS_ROOT
    if not nas_root:
        return []
    parts = stem.split("_")
    if len(parts) < 3:
        return []
    date, tray = parts[0].lower() + "_", "_" + parts[-1].lower()
    try:
        entries = collage_index.read(nas_root).entries or {}
    except Exception:
        return []
    for name, places in entries.items():
        if not name.startswith(date) or not os.path.splitext(name)[0].endswith(tray):
            continue
        real = str((places or [{}])[0].get("path") or name).replace("\\", "/").split("/")[-1]
        sessions = expected_sessions(real)
        if stem in sessions:
            return [s for s in sessions if s != stem]
    return []


def where(stem: str) -> Tuple[str, Optional[Path]]:
    """(plain words, folder) for where a video is: a review queue, set aside,
    or neither (filed, or still being processed)."""
    from mousereach.config import Paths
    for q, text in (("DEEP_REVIEW", "re-segmentation queue"), ("TRIAGE_REVIEW", "triage queue")):
        base = getattr(Paths, q, None)
        if base and (Path(base) / stem).is_dir():
            return text, Path(base) / stem
    root = _problematic()
    if root and (root / stem).is_dir():
        return "set aside", root / stem
    return "not in a review queue", None


def picture(stem: str, frame: int = 0):
    """One frame (RGB) of a video in a review queue; -1 is its last. None when
    it cannot be read. The file is closed again: an open one cannot be moved."""
    _, folder = where(stem)
    if folder is None:
        return None
    try:
        import cv2
        from .bundle_media import resolve_bundle_video
        listed = folder / (stem + "_manifest.json")
        path = resolve_bundle_video(json.loads(listed.read_text(encoding="utf-8"))
                                    if listed.is_file() else None, folder, stem)
        cap = cv2.VideoCapture(str(path))
        try:
            last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
            # The very last frame of a cut-off file often cannot be decoded.
            for f in ([last, last - 5, last - 60] if frame < 0 else [min(int(frame), last)]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f))
                ok, image = cap.read()
                if ok:
                    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    except Exception as e:
        print("[filming_problem] %s: no picture (%s)" % (stem, e))
    return None


def suggest(folder, stem: str, doc: dict, from_stem: str) -> None:
    from mousereach.pipeline.fsutil import write_json_atomic
    write_json_atomic(Path(folder) / (stem + PROPOSED_SUFFIX),
                      dict(doc, from_video=from_stem), indent=1)


def suggestion(folder, stem: str) -> Optional[dict]:
    """The answer given for another video of the same recording, or for this
    one in triage; None when there is none."""
    try:
        doc = json.loads((Path(folder) / (stem + PROPOSED_SUFFIX)).read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) and doc.get("kind") else None
    except (OSError, ValueError):
        return None


def apply_to_recording(stem: str, doc: dict, others: List[str], db=None) -> Dict[str, List[str]]:
    """Carry ``stem``'s answer to the ``others`` of its recording. Returns
    {"done": [...], "suggested": [...], "left": ["<video>: why", ...]}."""
    out: Dict[str, List[str]] = {"done": [], "suggested": [], "left": []}
    for other in others:
        text, folder = where(other)
        if folder is None or text == "set aside":
            out["left"].append("%s: %s" % (other, text))
            continue
        try:
            if doc["kind"] == UNUSABLE:
                from . import review_claims
                if not review_claims.claim(folder):
                    out["left"].append("%s: open in another window" % other)
                    continue
                review_claims.release(folder)
                set_aside(folder, other, doc["note"], doc["by"], db=db, because_of=stem)
                out["done"].append(other)
            else:
                suggest(folder, other, doc, stem)
                out["suggested"].append(other)
        except Exception as e:
            out["left"].append("%s: %s" % (other, e))
    return out

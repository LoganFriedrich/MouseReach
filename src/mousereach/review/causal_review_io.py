"""
Causal Review I/O -- save format and corpus index for the causal review tool.

Three outputs per reviewed video:
  1. DURABLE copy at ``{NAS_ROOT}/review_records/reviews/{video}_causal_review.json``
  2. Working copy ``{video}_causal_review.json`` beside whatever the reviewer
     had open (a triage bundle, a processing dir, the canonical results dir)
  3. Corpus index (append/update) at
     ``{NAS_ROOT}/review_records/causal_review_index.json``

The durable copy exists because the working copy is not durable and was, for a
long time, the only copy. A review is written into a triage bundle; the bundle
is transient -- reprocessing regenerates it, and returning a cleared bundle
MOVES its files onto one node's local disk and removes the bundle. A review only
reached shared storage that survives when its video was archived, so whether a
reviewer's work outlived a reprocess came down to timing: many reviews existed
only on one machine's local disk, and some only inside a triage bundle -- one
reprocess away from gone, and not reconstructable from the index.

So the durable copy is written FIRST and never depends on the bundle's
lifecycle. The working copy may still be written wherever the reviewer is; it
must never be the only one.

The save is idempotent: re-reviewing a (video, segment) pair
overwrites the prior entry in both per-video file and index.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import re
import socket
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_username() -> str:
    return os.environ.get("USERNAME", os.environ.get("USER", "unknown"))


def bundle_manifest_path(bundle_dir, video_stem: Optional[str] = None) -> Path:
    """Path to a review bundle's manifest.

    Honors the project naming convention -- every file associated with an origin
    source carries that video's full title first: ``{stem}_manifest.json`` -- with
    a fallback to the legacy bare ``manifest.json`` for bundles staged before the
    convention. When neither exists, returns the stem-named path (the write
    target)."""
    bundle_dir = Path(bundle_dir)
    stem = video_stem or bundle_dir.name
    named = bundle_dir / f"{stem}_manifest.json"
    if named.exists():
        return named
    legacy = bundle_dir / "manifest.json"
    if legacy.exists():
        return legacy
    return named


def durable_review_dir() -> Optional[Path]:
    """The directory that holds the copy of record for every review.

    Beside the corpus index, on shared storage: the index is already the one
    place every node agrees to look, and a backup of the NAS covers it. Returns
    None only when neither a NAS nor a processing root is configured, in which
    case the caller keeps its working copy and says so.
    """
    base = _default_index_dir()
    return None if base is None else base / "reviews"


def durable_review_path(video_stem: str) -> Optional[Path]:
    """Where this video's copy of record lives, or None if unconfigured."""
    d = durable_review_dir()
    return None if d is None else d / f"{video_stem}_causal_review.json"


def resolve_review_path(video_stem: str, primary_dir=None) -> Optional[Path]:
    """Locate a saved ``{video_stem}_causal_review.json`` across the canonical
    save locations, NEWEST first: an explicit ``primary_dir`` (e.g. a processing
    dir), the routine Pending bundle, and next to the canonical video. Returns the
    Path (which ``load_and_apply_review`` accepts directly) or None.

    The review tool saves the per-video review either in the bundle dir (routine
    manifest mode, Pending/<stem>/) or next to the video -- neither of which is
    the pipeline's processing dir. This resolver lets any (re)processing find and
    auto-apply the reviewer's resolution wherever it was saved. It NEVER raises;
    a missing review yields None and the extractor no-ops.

    The durable store is searched too, and it is the reason a reprocess can no
    longer strand kinematics without the reviewer's answers: the bundle can be
    regenerated, the local processing dir cleared, the video not yet archived,
    and the review is still found."""
    candidates: List[Path] = []
    if primary_dir is not None:
        candidates.append(Path(primary_dir))
    try:
        from mousereach.review.staging import (
            DEFAULT_PENDING_DIR, resolve_canonical_paths, DEFAULT_CONNECTOME_ROOT)
        candidates.append(Path(DEFAULT_PENDING_DIR) / video_stem)
        try:
            candidates.append(Path(
                resolve_canonical_paths(video_stem, DEFAULT_CONNECTOME_ROOT)["mp4"]).parent)
        except Exception:
            pass
    except Exception:
        pass
    try:
        d = durable_review_dir()
        if d is not None:
            candidates.append(d)
    except Exception:
        pass
    found: List[Path] = []
    for d in candidates:
        try:
            p = d / f"{video_stem}_causal_review.json"
            if p.is_file():
                found.append(p)
        except Exception as err:
            logger.warning('Could not look for a review in %s: %s', d, err)
            pass
    if not found:
        return None
    return max(found, key=lambda p: p.stat().st_mtime)


def review_path_index(stems) -> Dict[str, tuple]:
    """``{stem: (path, mtime, size)}``: for every stem, the review
    ``resolve_review_path(stem)`` would return, found from a few folder
    listings instead of several network checks per video.

    Same places, same order, same rule (newest modified time wins; on a tie
    the earlier place): the routine Pending bundle, next to the canonical video
    (only where ``resolve_canonical_paths`` resolves), the durable store.
    WHY: the archive's version scan asks this for every archived video every
    half hour; per video it cost several missed lookups on the share --
    minutes of every scan on a large archive, while the work loop waited. Stems with no review are absent. Never raises; a place that
    cannot be listed contributes nothing, exactly as a failed check does.
    """
    suffix = "_causal_review.json"
    stems = set(stems)
    places: Dict[str, List[tuple]] = {}

    def add(stem, path):
        try:
            st = Path(path).stat()
        except OSError:
            return
        places.setdefault(stem, []).append((Path(path), st.st_mtime, st.st_size))

    try:
        from mousereach.review.staging import (
            DEFAULT_PENDING_DIR, resolve_canonical_paths, DEFAULT_CONNECTOME_ROOT,
            cohort_dir_for_stem)
    except Exception:
        DEFAULT_PENDING_DIR = DEFAULT_CONNECTOME_ROOT = None
    # 1. the routine Pending bundle: <pending>/<stem>/<stem>_causal_review.json
    if DEFAULT_PENDING_DIR:
        try:
            with os.scandir(DEFAULT_PENDING_DIR) as it:
                bundles = {e.name for e in it if e.is_dir()}
        except OSError:
            bundles = set()
        for stem in stems & bundles:
            add(stem, Path(DEFAULT_PENDING_DIR) / stem / f"{stem}{suffix}")
    # 2. beside the canonical video. resolve_canonical_paths needs the video in
    # <analyzed root>/<cohort folder>; a cohort folder that does not exist
    # cannot resolve for any of its stems, so it is checked once per cohort,
    # and the per-stem resolution runs only where the folder exists.
    if DEFAULT_CONNECTOME_ROOT:
        by_cohort: Dict[str, List[str]] = {}
        for stem in stems:
            try:
                by_cohort.setdefault(cohort_dir_for_stem(stem), []).append(stem)
            except Exception:
                continue
        for cohort, members in by_cohort.items():
            try:
                if not (Path(DEFAULT_CONNECTOME_ROOT) / cohort).is_dir():
                    continue
            except OSError:
                continue
            for stem in members:
                try:
                    folder = Path(resolve_canonical_paths(stem, DEFAULT_CONNECTOME_ROOT)["mp4"]).parent
                except Exception:
                    continue
                if (folder / f"{stem}{suffix}").is_file():
                    add(stem, folder / f"{stem}{suffix}")
    # 3. the durable store: one listing.
    try:
        d = durable_review_dir()
    except Exception:
        d = None
    if d is not None:
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name.endswith(suffix):
                        stem = e.name[: -len(suffix)]
                        if stem in stems and e.is_file():
                            st = e.stat()
                            places.setdefault(stem, []).append((Path(e.path), st.st_mtime, st.st_size))
        except OSError:
            pass
    return {stem: max(found, key=lambda f: f[1]) for stem, found in places.items()}


def _get_timestamp() -> str:
    return datetime.now().isoformat()


def _read_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


class ReviewFolderGone(OSError):
    """The folder a review was to be saved into no longer exists: the video's
    queue bundle left the queue (the return scan, or another window's
    release, moved it) while this window had it open. Raised by
    save_causal_review(create_folder=False) after the durable copy was
    written (the message says whether it was), so the person's answers are
    kept and the folder is not recreated as a one-file leftover."""


def write_clear_marker_once(path: Path, doc: dict) -> bool:
    """Create the clear marker ``path`` holding ``doc``; False (nothing
    written) when its bundle folder is gone or a marker is already there.

    The ONE writer of a deep-review clear marker: the Review Queues release
    button (release_cli), the review window's Clear button and its
    clear-on-complete save, and the segmentation fixer's release after a
    save all use it.

    WHY create-only and never make the folder: a writer that creates missing
    folders would let a bundle that had left
    the queue (the return scan, or another window's release, moved it while a
    window had it open) come back as a one-file folder -- a "cleared" video
    with no files, held for ever. And a marker already there (another window
    or machine released it first) is that person's record, not something to
    overwrite."""
    import os
    import tempfile
    text = json.dumps(doc, indent=2, default=str) + "\n"
    folder = Path(path).parent
    if not folder.is_dir():
        return False
    # Write the whole record to a temp file first, then hard-link it to the
    # marker name: os.link fails if the marker exists (create-only) and the
    # marker appears complete or not at all, so a crash cannot leave an empty
    # marker that has lost who cleared the video and when.
    try:
        fd, tmp = tempfile.mkstemp(dir=str(folder), prefix=".marker_", suffix=".tmp")
    except OSError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, str(path))
        except (FileExistsError, FileNotFoundError):
            return False
        return True
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _write_json(path: Path, data: Dict[str, Any], make_folder: bool = True) -> None:
    """Replace ``path`` with ``data`` in one step (fsutil.write_json_atomic).

    Every review copy, clear marker, the corpus index and flagged_sessions.json
    go through here. WHY not ``write_text``: that empties the file before
    writing it, so a crash mid-save left a truncated review, and
    ``review_copies`` skips an unreadable copy -- the next save then had nothing
    to carry forward from it and the person's answers were gone. Now the old
    file stays complete until the new one is swapped in; a write that still
    fails after the retries raises, with the old file unchanged.

    ``make_folder`` False: a missing folder is NOT created (FileNotFoundError
    instead) -- for a copy inside a queue bundle, which must never be
    recreated after the bundle has left the queue (ReviewFolderGone).
    """
    from mousereach.pipeline.fsutil import write_json_atomic
    path = Path(path)
    if make_folder:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.parent.is_dir():
        raise FileNotFoundError(f"the folder {path.parent} does not exist")
    write_json_atomic(path, data, indent=2, default=str, trailing_newline=True)


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def collect_provenance(video_dir: Path, video_stem: str) -> Dict[str, Any]:
    """Read version stamps from the algo JSON files next to the video.

    Pulls ``version`` / ``detector`` from _reaches.json,
    _pellet_outcomes.json, _segments.json, and _reach_assignments.json
    when they exist. Also reads pipeline_versions.json if present.
    """
    prov: Dict[str, Any] = {}

    for suffix, key in [
        ("_segments.json", "segmenter"),
        ("_reaches.json", "reach_detector"),
        ("_pellet_outcomes.json", "outcome_detector"),
        ("_reach_assignments.json", "assignment"),
    ]:
        path = video_dir / f"{video_stem}{suffix}"
        if not path.exists():
            # Try _segmentation.json as alternate
            if suffix == "_segments.json":
                path = video_dir / f"{video_stem}_segmentation.json"
            if not path.exists():
                continue
        try:
            data = _read_json(path)
            entry: Dict[str, Any] = {}
            if "version" in data:
                entry["version"] = data["version"]
            if "detector" in data:
                entry["detector"] = data["detector"]
            if "segmenter_version" in data:
                entry["version"] = data["segmenter_version"]
            prov[key] = entry
        except Exception:
            pass

    # DLC model/scorer from HDF5 column header (best-effort)
    try:
        import pandas as pd
        from mousereach.pipeline.manifest import select_pose_file
        h5_files = list(video_dir.glob(f"{video_stem}*.h5"))
        if h5_files:
            df = pd.read_hdf(select_pose_file(h5_files), stop=0)
            if hasattr(df.columns, "levels"):
                scorer = df.columns.get_level_values(0)[0]
                prov["dlc_scorer"] = scorer
    except Exception:
        pass

    return prov


# ---------------------------------------------------------------------------
# Per-segment review record
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# What a triage answer says about EVERY reach of its segment 
# ---------------------------------------------------------------------------
# "Naming the causal reach of a segment ALSO answers every other reach in that
# segment -- they all missed, whether or not a person watched them. 1 answered
# reach of 50 = 50 known reach outcomes." And "'untouched' / 'no reach
# interacted' => every reach of the segment is a miss." So a saved answer
# records that explicitly, reach by reach, instead of leaving every later step
# to infer it:
#
#   human.reach_calls = [{"reach_id", "start", "end", "call": "causal"|"miss",
#                         "detected": bool, "bounds": "human"|"detected"}, ...]
#
# one entry per reach the reach detector found in the segment's frames (and,
# for a causal reach the detector missed, one more entry with detected False).
# "bounds" says whose frames "start"/"end" are: only the causal reach's are a
# person's (below); a miss's are the detector's, never judged.
#
# "A causal answer always includes the person checking that reach's
# start/end (always shown, even if not asked)":
#
#   human.causal_reach_bounds = {"start": int, "end": int}
#
# the first and last frame of the causal reach as the person confirmed or
# corrected them. Present only when a causal reach is named; an untouched
# segment has no reach whose bounds anyone judged. ``human.causal_reach`` stays
# the reach the person picked (the detector's frames, or the frames typed for
# an undetected reach), so matching it to the reach list is unchanged.
REACH_CALLS_KEY = "reach_calls"
CAUSAL_BOUNDS_KEY = "causal_reach_bounds"
# Outcomes that say no reach moved the pellet: every reach of the segment is a
# miss. "abnormal_exception" is the outcome written when a person marks a
# non-reach event (an ignore window) and names no reach.
NO_REACH_OUTCOMES = ("untouched", "abnormal_exception")


def segment_reach_calls(human_outcome, human_causal_reach, segment_reaches,
                        causal_bounds=None) -> Optional[List[Dict[str, Any]]]:
    """The explicit call on every reach of a segment implied by a person's
    answer (comment at REACH_CALLS_KEY), or None when the answer does not
    settle them: no outcome decided, or a touched outcome with no causal reach
    named. ``segment_reaches``: the detected reaches in the segment's frames,
    each ``{start, end, reach_id}``."""
    if human_outcome in (None, "triaged", "uncertain"):
        return None
    reaches = []
    for r in segment_reaches or []:
        try:
            reaches.append({"reach_id": r.get("reach_id"), "start": int(r["start"]),
                            "end": int(r["end"])})
        except (KeyError, TypeError, ValueError):
            continue
    causal = None
    if human_causal_reach:
        try:
            cs, ce = int(human_causal_reach["start"]), int(human_causal_reach["end"])
        except (KeyError, TypeError, ValueError):
            return None
        rid = human_causal_reach.get("reach_id")
        causal = next((r for r in reaches if rid is not None and r["reach_id"] == rid
                       and r["start"] == cs and r["end"] == ce), None)
        if causal is None:
            causal = typed_reach_match(cs, ce, reaches)
    elif human_outcome not in NO_REACH_OUTCOMES:
        return None
    out = []
    for r in reaches:
        is_causal = causal is not None and r is causal
        e = dict(r, call="causal" if is_causal else "miss", detected=True,
                 bounds="detected")
        if is_causal and causal_bounds:
            e["bounds"] = "human"
            e["start"], e["end"] = int(causal_bounds["start"]), int(causal_bounds["end"])
            e["detected_start"], e["detected_end"] = r["start"], r["end"]
        out.append(e)
    if human_causal_reach and causal is None:
        # A reach the detector missed, named by its typed frames.
        b = causal_bounds or {"start": cs, "end": ce}
        out.append({"reach_id": None, "start": int(b["start"]), "end": int(b["end"]),
                    "call": "causal", "detected": False,
                    "bounds": "human" if causal_bounds else "typed"})
    return out


def build_segment_record(
    segment_num: int,
    pellet_num: Optional[int],
    algo_outcome: Optional[str],
    algo_causal_reach: Optional[Dict[str, int]],
    algo_interaction_frame: Optional[int],
    human_outcome: Optional[str],
    human_causal_reach: Optional[Dict[str, int]],
    is_phantom: bool,
    agreed: bool,
    answers: Dict[str, Any],
    notes: str = "",
    segment_span: Optional[Dict[str, int]] = None,
    true_segment_num: Optional[int] = None,
    segment_reaches: Optional[List[Dict[str, Any]]] = None,
    causal_reach_bounds: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Build a single segment's review record.

    ``segment_reaches`` (the detected reaches in the segment's frames) and
    ``causal_reach_bounds`` (the causal reach's first/last frame as the person
    checked them) add ``human.reach_calls`` and ``human.causal_reach_bounds``
    -- the explicit call on every reach (comment at REACH_CALLS_KEY).

    ``segment_span`` is the segment's frame range ({"start": .., "end": ..}) as
    it stood when the human looked at it, and it is what makes the record
    durable. A human review is a fact about what happens in a stretch of video,
    so it stays true no matter which algo or DLC version runs next. But the
    record was anchored only to ``segment_num`` -- an index the segmenter
    reassigns every time it re-cuts the video. Re-segment, and segment 7's
    review silently starts describing a different stretch of footage.

    With the span stored, a review is matched to the pellet whose frames it
    was actually about, never to whatever pellet now carries its number. After
    any re-cut (a person's or the segmenter's) an answer given before it
    stands on the new pellet that is certainly the same presentation
    (answer_survives_recut); any other is kept as a record, applied nowhere,
    and every pellet its frames touch is asked again with it shown
    (recut_voided_segments).

    Optional because reviews written before this field existed do not have it;
    those were backfilled in place from the segmentation each was made against
    (see scripts/backfill_causal_review_spans.py).

    ``true_segment_num`` is for when the segmentation is wrong about WHICH pellet
    presentation this stretch is -- boundaries offset by one, so what it calls
    segment 1 is really segment 2. That is a fact about the segmentation rather
    than about the reach or the outcome, and a reviewer needs to be able to say
    it in one action instead of writing prose nothing can read. It is recorded
    only when it differs from what the segmenter said; the frame span still says
    which footage was judged, so the review stays anchored either way.
    """
    rec: Dict[str, Any] = {
        "segment_num": segment_num,
        "pellet_num": pellet_num,
        "segment_span": segment_span,
        "algo": {
            "outcome": algo_outcome,
            "causal_reach": algo_causal_reach,
            "interaction_frame": algo_interaction_frame,
        },
        "human": {
            "outcome": human_outcome,
            "causal_reach": human_causal_reach,
            "is_phantom": is_phantom,
            "agreed": agreed,
        },
        "answers": answers,
        "notes": notes,
    }
    if true_segment_num is not None and true_segment_num != segment_num:
        rec["true_segment_num"] = int(true_segment_num)
        rec["segmentation_wrong"] = True
    if human_causal_reach and causal_reach_bounds:
        rec["human"][CAUSAL_BOUNDS_KEY] = {"start": int(causal_reach_bounds["start"]),
                                           "end": int(causal_reach_bounds["end"])}
    if segment_reaches is not None:
        calls = segment_reach_calls(human_outcome, human_causal_reach, segment_reaches,
                                    rec["human"].get(CAUSAL_BOUNDS_KEY))
        if calls is not None:
            rec["human"][REACH_CALLS_KEY] = calls
    return rec


# ---------------------------------------------------------------------------
# Save per-video review file
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Who answered each segment
# ---------------------------------------------------------------------------
# WHY per segment: ONE "reviewer" and
# "reviewed_at" for the whole file would let one person saving a single answer in a
# video another person had answered earlier credit the
# second person with every answer in it, the first person's included. Each
# segment's record carries its own "reviewer" and "reviewed_at", set only
# when that segment's answer is new or changed in a save; an unchanged answer
# keeps the values it had. The file-level fields stay as they were and mean
# "who saved the file last, and when". Readers that need "who answered
# segment N" use segment_reviewer(), which falls back to the file-level
# fields for files written before this.

# The parts of a record that ARE the person's answer. Not "algo" (it changes
# when the algorithm is re-run), not human.agreed (it is derived from the
# algorithm's call), not segment_num / pellet_num / segment_span (a re-cut
# renumbers them without anyone answering anything).
def _answer_signature(rec: Dict[str, Any]) -> str:
    human = rec.get("human") or {}
    return json.dumps({
        "outcome": human.get("outcome"),
        "causal_reach": human.get("causal_reach"),
        "causal_reach_bounds": human.get(CAUSAL_BOUNDS_KEY),
        "is_phantom": human.get("is_phantom"),
        "answers": rec.get("answers"),
        "notes": rec.get("notes"),
        "true_segment_num": rec.get("true_segment_num"),
    }, sort_keys=True, default=str)


def _previous_review(video_stem: str, output_dir: Path) -> Optional[Dict[str, Any]]:
    """The review as last saved -- the working copy about to be replaced, or
    else the durable copy -- or None. Never raises: without it every answer
    in this save is simply treated as given now."""
    for path in (Path(output_dir) / f"{video_stem}_causal_review.json",
                 durable_review_path(video_stem)):
        try:
            if path is not None and Path(path).is_file():
                return _read_json(Path(path))
        except Exception as err:
            logger.warning('Could not read the saved review %s, so every answer counts as given now: %s', path, err)
            continue
    return None


def _previous_reviews(docs) -> Optional[Dict[str, Any]]:
    """Every earlier copy's records in one document, each carrying its own
    reviewer and time, for stamp_segment_reviewers: an answer kept from ANY
    copy keeps the name and time of the person who gave it. None when there
    is no earlier copy."""
    docs = [d for d in (docs or []) if isinstance(d, dict)]
    if not docs:
        return None
    recs = [_with_own_reviewer(r, d) for d in docs
            for r in (d.get("segments") or []) if isinstance(r, dict)]
    return {"reviewer": docs[0].get("reviewer"),
            "reviewed_at": docs[0].get("reviewed_at"), "segments": recs}


def segment_reviewer(rec: Dict[str, Any], doc: Optional[Dict[str, Any]] = None):
    """(reviewer, reviewed_at) of ONE segment's answer: the record's own
    values, or -- for a file saved before records carried them -- the
    file-level ones."""
    rec, doc = rec or {}, doc or {}
    return (rec.get("reviewer") or doc.get("reviewer"),
            rec.get("reviewed_at") or doc.get("reviewed_at"))


def stamp_segment_reviewers(
    segments: List[Dict[str, Any]],
    previous: Optional[Dict[str, Any]],
    reviewer: str,
    timestamp: str,
    recut: Optional[datetime] = None,
    carried=(),
    replaced=None,
    asked_again=(),
) -> List[Dict[str, Any]]:
    """Give every answered record its own "reviewer" and "reviewed_at"
    (see the comment block above for why). For each record:

    - not answered (a ``reviewed: False`` placeholder): no reviewer -- nobody
      answered it; any left over from an earlier answer is removed;
    - the same answer as the previous save's record for that segment (matched
      by segment number, else by frame span): keeps that record's reviewer
      and time, or, if the previous file had none per record, the previous
      file's own -- the person who saved that file gave that answer;
    - otherwise (new or changed): this save's reviewer and time.

    ``recut``: when a re-cut (a person's or the segmenter's, cuts_set_at) set
    the current cuts. A person's answer in THIS
    save never inherits a time from before then -- it was given now, on the
    new cuts. WHY: an answer re-given after a re-cut is often the same as the
    earlier one that could not be placed (same pellet number, same outcome);
    inheriting the old time left it unplaced (answer_survives_recut), so the
    pellet was asked again on every pass for ever. ``carried``: segment
    numbers whose record this save did not answer but took back from an
    earlier copy (carry_earlier_answers) -- those keep their own time, so an
    unplaced answer carried along as a record is never made to look as if it
    had been given on the new cuts.
    ``replaced``: the cut frames the person's re-cut replaced (replaced_cuts).
    An earlier answer kept as the very same answer on the very same frames
    (_kept_across_recut: its pellet's frames are the same on those cuts and on
    this record's frames) keeps its own reviewer and time: it was given by that person, then, and
    restamping it would credit it to whoever saved next. Without
    ``replaced`` no earlier answer can be shown to be kept, and it is
    restamped as above.

    ``asked_again``: segment numbers a re-cut sent back to be asked
    (recut_voided_segments). A record for one that carries no time of its own
    was made from the screen now, so it is this save's, even when it says what
    the earlier answer said. WHY: keeping the earlier time left the answer
    "given before the re-cut", and the pellet was asked for ever. A record
    put back from a file carries its time and keeps it.

    Returns new record dicts; the caller's are not changed."""
    prev_doc = previous or {}
    by_num: Dict[int, List[Dict[str, Any]]] = {}
    by_span: Dict[str, List[Dict[str, Any]]] = {}
    for p in prev_doc.get("segments") or []:
        if p.get("segment_num") is not None:
            by_num.setdefault(int(p["segment_num"]), []).append(p)
        if p.get("segment_span"):
            by_span.setdefault(json.dumps(p["segment_span"], sort_keys=True), []).append(p)
    out = []
    for rec in segments:
        rec = dict(rec)
        if (rec.get("answers") or {}).get("reviewed") is False:
            rec.pop("reviewer", None)
            rec.pop("reviewed_at", None)
            out.append(rec)
            continue
        sig = _answer_signature(rec)
        cands = []
        if rec.get("segment_num") is not None:
            cands.extend(by_num.get(int(rec["segment_num"])) or [])
        if rec.get("segment_span"):
            cands.extend(by_span.get(json.dumps(rec["segment_span"], sort_keys=True)) or [])
        same = next((p for p in cands if p is not None
                     and (p.get("answers") or {}).get("reviewed") is not False
                     and _answer_signature(p) == sig), None)
        source = None
        if same is not None:
            who, when = segment_reviewer(same, prev_doc)
            source = same
        elif not prev_doc and rec.get("reviewer") and rec.get("reviewed_at"):
            # No previous file to compare with (moved, or not readable) and the
            # record already says who answered it: it came back from a saved
            # review unchanged -- keep it.
            who, when = rec["reviewer"], rec["reviewed_at"]
            source = rec
        else:
            who, when = reviewer, timestamp
        if (rec.get("segment_num") is not None
                and int(rec["segment_num"]) in asked_again
                and int(rec["segment_num"]) not in carried
                and not rec.get("reviewed_at")):
            who, when = reviewer, timestamp
        if (recut is not None and when and rec.get("segment_num") is not None
                and int(rec["segment_num"]) not in carried
                and given_before_recut(when, recut)
                and not _kept_across_recut(source, rec, when, recut, replaced)):
            who, when = reviewer, timestamp
        rec["reviewer"] = who or reviewer
        rec["reviewed_at"] = when or timestamp
        out.append(rec)
    return out


def _kept_across_recut(source, rec, when, recut, replaced) -> bool:
    """stamp_segment_reviewers: does the re-cut rule keep the earlier answer
    ``source`` (given at ``when``) as the answer on ``rec``'s pellet? Decided
    by answer_survives_recut, with the current pellet being ``rec``'s frames."""
    if source is None or not replaced or len(replaced) < 2:
        return False
    span = _span_of(rec)
    if span is None:
        return False
    old = sorted(int(b) for b in replaced)
    cut = Recut(recut, frozenset(pellet_span(old, i) for i in range(len(old) - 1)),
                frozenset({span}))
    return answer_survives_recut(dict(source, reviewed_at=when), None, cut) \
        and _span_of(source) == span


def save_causal_review(
    video_stem: str,
    output_dir: Path,
    segments: List[Dict[str, Any]],
    provenance: Dict[str, Any],
    reviewer: Optional[str] = None,
    manual_segmentation: Optional[Dict[str, Any]] = None,
    unmatched_answers: Optional[List[Dict[str, Any]]] = None,
    other_copies=(),
    problems: Optional[List[str]] = None,
    cuts_set_at: Optional[str] = None,
    cuts_replaced: Optional[List[int]] = None,
    create_folder: bool = True,
    asked_again=(),
) -> Path:
    """Write (or overwrite) the per-video causal review JSON.

    ``create_folder`` False (the review window saving into a queue bundle):
    when ``output_dir`` no longer exists, the durable copy is still written
    and ReviewFolderGone is raised instead of recreating the folder -- a
    bundle that left the queue while the window had it open must not come
    back as a folder holding only a review copy.

    ``cuts_set_at``: when a person set the cuts this save's answers were given
    on (the segments file's ``corrected_at``, causal_review_io.cuts_set_at);
    an answer given in this save is then never stamped with an earlier time
    (stamp_segment_reviewers says why) -- except an earlier answer the re-cut
    rule keeps, recognised with ``cuts_replaced`` (the cuts the re-cut
    replaced, replaced_cuts), which keeps its own reviewer and time.

    A save can add or change answers; it never drops one. Before writing, every
    existing copy is read -- the working copy about to be replaced, the durable
    copy, and any folder in ``other_copies`` -- and for each segment this save
    does not answer, the newest answer (or recheck) an earlier copy holds for
    its frames is kept in its place; an earlier answer matching no current
    segment is kept in ``unmatched_answers`` (carry_earlier_answers). WHY: the
    durable copy must not be overwritten with whatever the window held, or an
    answer the window had not loaded would be replaced by a "not reviewed"
    placeholder and lost from every copy.

    ``asked_again``: the pellets a re-cut sent back to be asked
    (stamp_segment_reviewers).

    Parameters
    ----------
    video_stem : str
        Video identifier (without extension).
    output_dir : Path
        Directory to write the WORKING copy into -- normally wherever the
        reviewer is looking. This may be a transient triage bundle, so it is
        never the only copy written (see ``durable_review_dir``).
    segments : list of dict
        Per-segment review records (from ``build_segment_record``). Each
        answered record is saved with its own "reviewer" / "reviewed_at"
        (``stamp_segment_reviewers``): this save's for an answer that is new
        or changed since the file was last saved, the earlier ones otherwise.
    provenance : dict
        Algo version stamps (from ``collect_provenance``).
    reviewer : str, optional
        Reviewer name; defaults to OS username. Saved at file level as "who
        saved the file last"; per segment only for the answers this save
        gives or changes.
    manual_segmentation : dict, optional
        History only: cuts an old version of the review window stored in the
        review file. When not given, the block an earlier copy holds is kept
        unchanged. No reader uses it; the segments file holds the cuts.
    unmatched_answers : list of dict, optional
        Earlier answers whose frames match no current segment
        (``restore_review_for_segments``). Kept under ``UNMATCHED_ANSWERS_KEY``
        so a re-cut never deletes what a person decided; nothing applies them.
    problems : list, optional
        A failure this save survives -- the durable copy could not be
        written, so the review is saved only in ``output_dir`` -- is appended
        here as a sentence for the person, besides being logged. WHY: the
        review window shows these; a log line alone was never seen, and the
        reviewer went on believing the review was safely kept.

    Returns
    -------
    Path to the working copy (the durable copy is written first, and its
    location is available from ``durable_review_path``).
    """
    reviewer = reviewer or _get_username()
    timestamp = _get_timestamp()
    earlier = review_copies(video_stem, [output_dir] + [d for d in (other_copies or ()) if d])
    segments, unmatched_answers, kept = carry_earlier_answers(
        segments, earlier, unmatched_answers)
    if kept:
        logger.warning(
            "%s: segment(s) %s were not answered in this save, but an earlier "
            "copy holds a person's answer for their frames; that answer is kept",
            video_stem, ", ".join(str(k) for k in kept))
    segments = stamp_segment_reviewers(
        segments, _previous_reviews(earlier), reviewer, timestamp,
        recut=_when(cuts_set_at) if cuts_set_at else None, carried=set(kept),
        replaced=cuts_replaced, asked_again=asked_again)

    doc: Dict[str, Any] = {
        "type": "causal_review",
        "schema_version": "1.1",   # 1.1 adds segment_span to every record
        "video_stem": video_stem,
        "reviewer": reviewer,
        "reviewed_at": timestamp,
        "provenance": provenance,
        "segments": segments,
    }
    # Cuts an old version of the review window saved inside the review file.
    # Nothing reads them any more (the segments file holds the cuts), but they
    # are a record of what a person did, so they ride along UNCHANGED: the
    # block given here, else the first one an earlier copy holds. WHY: a save
    # from a window that had not loaded the block wrote the review without
    # it, and the record was gone from every copy.
    if not manual_segmentation:
        manual_segmentation = next(
            (d["manual_segmentation"] for d in earlier
             if isinstance(d, dict) and d.get("manual_segmentation")), None)
    if manual_segmentation:
        doc["manual_segmentation"] = manual_segmentation
    if unmatched_answers:
        doc[UNMATCHED_ANSWERS_KEY] = list(unmatched_answers)
    # The video's ordered re-run history (review_rerun_history), from any
    # earlier copy: a save never drops it (a record only; it decides nothing).
    history = review_rerun_history(earlier)
    if history:
        doc[ORDERED_RERUN_KEY] = history

    # The durable copy first. If the process dies between the two writes, the
    # surviving one is the copy nothing else can delete -- the working copy sits
    # in a directory the pipeline regenerates.
    durable = durable_review_path(video_stem)
    durable_written = False
    if durable is None:
        logger.warning(
            "%s: no NAS or processing root configured, so this review has only "
            "the copy in %s. That directory is not durable -- a reprocess can "
            "regenerate it. Configure a root (mousereach-setup) so reviews are "
            "kept.", video_stem, output_dir)
    else:
        try:
            _write_json(durable, doc)
            durable_written = True
        except Exception as e:
            # Loud, and not fatal: refusing to save would lose the reviewer's
            # work outright, which is worse than saving it in one place.
            logger.error(
                "%s: DURABLE review copy could not be written to %s (%s). The "
                "review is saved only at %s, which a reprocess can destroy. "
                "Copy it somewhere safe.", video_stem, durable, e, output_dir)
            if problems is not None:
                problems.append(
                    "The lasting copy of this review could not be written (%s: "
                    "%s). It is saved only in %s, which reprocessing can "
                    "replace. Save again; if this keeps happening, tell whoever "
                    "looks after the pipeline." % (durable.parent, e, output_dir))

    out_path = output_dir / f"{video_stem}_causal_review.json"
    if not create_folder and not Path(output_dir).is_dir():
        # This save's own result, never an older copy that happens to exist.
        kept = ("Your answers were saved in the lasting copy (%s)." % durable
                if durable_written else
                "Your answers could NOT be saved anywhere: write them down.")
        raise ReviewFolderGone(
            "%s has left this queue (its folder %s is gone): the watcher or another "
            "window moved it while it was open here. %s Nothing was written into the "
            "queue. Load the next video." % (video_stem, output_dir, kept))
    try:
        if create_folder:
            _write_json(out_path, doc)
        else:
            _write_json(out_path, doc, make_folder=False)
    except FileNotFoundError:
        if create_folder:
            raise
        raise ReviewFolderGone(
            "%s has left this queue (its folder %s is gone) while it was being saved. "
            "%s Load the next video."
            % (video_stem, output_dir,
               "Your answers were saved in the lasting copy (%s)." % durable
               if durable_written else
               "Your answers could NOT be saved anywhere: write them down."))
    return out_path


def load_causal_review(video_stem: str, output_dir: Path):
    """Load a saved per-video causal review, if present.

    Returns ``(doc, {segment_num: record})``; ``(None, {})`` if no file. The
    per-segment records are exactly what ``_collect_answers`` produced, so they
    can be dropped straight back into the widget's ``_review_records`` to restore
    a prior review session (resume + re-populate the panel).
    """
    path = Path(output_dir) / f"{video_stem}_causal_review.json"
    if not path.exists():
        return None, {}
    doc = _read_json(path)
    by_seg: Dict[int, Any] = {}
    for rec in doc.get("segments", []):
        sn = rec.get("segment_num")
        if sn is not None:
            by_seg[int(sn)] = rec
    return doc, by_seg


# ---------------------------------------------------------------------------
# Review -> outcomes bridge: apply a reviewer's corrections onto the algo's
# per-segment outcomes so a correction made in the Causal Review tool actually
# flows FORWARD into kinematics (which reads outcome + causal_reach_id from the
# outcomes). This is the missing link between review and the data product.
# ---------------------------------------------------------------------------

_TOUCHED_OUTCOMES = ("retrieved", "displaced_sa", "displaced_outside")

# A reach a reviewer TYPES (the review window's "Undetected reach (enter frames
# manually)" row) is the same as a detected reach only when that detected reach
# covers at least this share of the typed frames. WHY one rule, in one place:
# a window that swaps a typed reach for any detected reach touching it by a
# single frame, while the results step matches by half the frames, would record a typed
# reach between the two rules as one reach and resolve it to another
# (the causal reach lost, or pointed to another reach). Both call typed_reach_match.
TYPED_REACH_COVER = 0.5

# The longest a TYPED reach may be. A typed reach the detector missed is added
# to the reach list with exactly these frames and measured over them, so a typo
# in a frame number becomes a "reach" of hundreds of frames with nonsense
# kinematics. Real reaches, detected or typed, are short (a median of roughly
# a dozen frames, almost all under a hundred); a typed span of many hundreds of
# frames reads like a slip of the keys. 300 frames is far past any real reach
# and still catches that.
MAX_TYPED_REACH_FRAMES = 300


def typed_reach_match(start, end, reaches):
    """The detected reach a typed [start, end] reach IS, or None when no detected
    reach covers at least TYPED_REACH_COVER of its frames (then it is a reach
    the detector missed, and is kept with the frames the person typed).

    ``reaches`` are dicts with start/end frames under ``start``/``end`` (the
    review window's list) or ``start_frame``/``end_frame`` (reaches.json).
    Frames are inclusive. The largest overlap wins."""
    s, e = int(start), int(end)
    span = max(1, e - s + 1)
    best, best_ov = None, 0
    for r in reaches or []:
        rs = r.get("start", r.get("start_frame"))
        re_ = r.get("end", r.get("end_frame"))
        if rs is None or re_ is None:
            continue
        ov = min(e, int(re_)) - max(s, int(rs)) + 1
        if ov > best_ov:
            best, best_ov = r, ov
    if best is not None and best_ov >= TYPED_REACH_COVER * span:
        return best
    return None


def _span_of(rec):
    """The frames a reviewer actually looked at, or None."""
    sp = rec.get("segment_span")
    if not isinstance(sp, dict):
        return None
    a, b = sp.get("start"), sp.get("end")
    if a is None or b is None:
        return None
    a, b = int(a), int(b)
    return (a, b) if b >= a else (b, a)


def _seg_span(seg):
    """The frames a current segment covers, or None."""
    a, b = seg.get("start_frame"), seg.get("end_frame")
    if a is None or b is None:
        return None
    a, b = int(a), int(b)
    return (a, b) if b >= a else (b, a)


def _overlap(x, y):
    lo, hi = max(x[0], y[0]), min(x[1], y[1])
    return max(0, hi - lo + 1)


# A review is only re-attached to a segment that covers most of the frames the
# reviewer saw. Below this the two are different stretches of video and applying
# the judgement would be inventing one.
MIN_SPAN_OVERLAP = 0.5

# How much the best candidate must beat the runner-up by. Below this the review
# straddles two segments and there is no honest way to choose.
MIN_MARGIN = 0.15

# A span shorter than this many frames is not footage: the tray advance alone
# takes ~15 frames and the shortest real pellet trial runs hundreds. The only
# sources of shorter spans are the duplicate-boundary defect (a zero-length
# segment) and a review recorded against one. Such a span must never be a
# matching target OR a matchable review: overlap is normalised by the SHORTER
# span, so a 1-frame segment inside any review span scores 100%, ties the true
# target, and the tie then drops the human's answer (e.g. a segment whose
# start and end are the same frame).
MIN_REAL_SEGMENT_FRAMES = 5


def _too_short(span, human_segmentation: bool = False) -> bool:
    """A span no pellet presentation fits in (see MIN_REAL_SEGMENT_FRAMES); a
    person's own cuts are taken as made, however short."""
    return (span is not None and not human_segmentation
            and span[1] - span[0] + 1 < MIN_REAL_SEGMENT_FRAMES)


def _reach_outside(reach, span) -> bool:
    """The reach lies wholly outside the span."""
    return reach is not None and span is not None and (reach[1] < span[0] or reach[0] > span[1])


def answer_sends_to_reseg(rec, human_segmentation: bool = False) -> bool:
    """True when ``rec`` is an answer whose causal reach lies wholly outside the
    frames it records, on a segment long enough to be a pellet. The review
    window records such an answer instead of refusing it, and the video goes
    to re-segmentation (reach_outside_answers says why)."""
    if not _is_answered(rec):
        return False
    span = _span_of(rec)
    if span is None or _too_short(span, human_segmentation):
        return False
    return _reach_outside(_decided_reach(rec), span)


def answer_problem(rec, human_segmentation: bool = False) -> Optional[str]:
    """Why an answer cannot count for the segment it was given for, in words
    for the reviewer -- or None when it can.

    The span and reach-position tests are the SAME tests the matching applies
    (index_review_by_segment): an answer failing them is dropped there. Two
    tests are asked only here, when answering: a touched outcome needs its
    causal reach, and an ignore window may not cover that whole reach. A
    stored record of either shape is still matched; the results then use the
    reach assignment's causal reach for it (truth_resolver). WHY the review tool asks this at
    the moment of answering: recording such an answer would have the
    pipeline drop it without a word, and the video come back asking the same
    question -- a reviewer could answer one segment again and again. Part of
    triage is checking the event happened to the pellet shown; when it did
    not, the answer is not saved and the video goes to deep review (the
    Escalate button), where the cuts are fixed."""
    if not _is_answered(rec) or ((rec or {}).get("answers") or {}).get("is_boundary"):
        return None
    span = _span_of(rec)
    if span is None:
        return None
    n = rec.get("segment_num")
    if _too_short(span, human_segmentation):
        return ("Segment %s is only %d frame(s) long (frames %d-%d): two cuts almost "
                "on top of each other, not a pellet presentation. No pellet can be "
                "answered here -- the cuts need fixing."
                % (n, span[1] - span[0] + 1, span[0], span[1]))
    cr = _decided_reach(rec)
    if _reach_outside(cr, span):
        return ("The reach you chose (frames %d-%d) is outside segment %s, which runs "
                "from frame %d to %d. As this video is cut, that reach cannot have "
                "touched this segment's pellet." % (cr[0], cr[1], n, span[0], span[1]))
    human = rec.get("human") or {}
    if human.get("outcome") in _TOUCHED_OUTCOMES and cr is None:
        # WHY: a touched pellet with no causal reach was saved as a complete
        # answer, and the results then shipped the pellet with no causal reach
        # at all (the person's empty pick blocked the reach assignment's).
        # Saying which reach touched it is part of answering a touched pellet.
        return ("Pellet %s is marked %s, but no reach is picked as the one that "
                "touched it. Pick that reach, or type its frames under 'Undetected "
                "reach'. If no reach touched the pellet, choose 'untouched', or "
                "mark the frames where something else moved it under 'Ignore "
                "windows'." % (rec.get("pellet_num") or n, human.get("outcome")))
    for w in (rec.get("answers") or {}).get("abnormal_ranges") or []:
        # WHY: an ignore window takes its frames out of the measurements, so
        # one over the whole causal reach leaves the pellet's own reach
        # unmeasured -- the two answers contradict each other.
        try:
            ws, we = int(w["start_frame"]), int(w["end_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if cr is not None and ws <= cr[0] and we >= cr[1]:
            return ("The ignore window at frames %d-%d covers the whole reach you "
                    "chose as the one that touched the pellet (frames %d-%d), so "
                    "that reach would not be measured at all. If something other "
                    "than a reach moved the pellet, leave the reach unpicked; "
                    "otherwise make the window cover only the frames that are not "
                    "the reach." % (ws, we, cr[0], cr[1]))
    typed = (human.get("causal_reach") or {}).get("typed")
    if typed and typed[1] - typed[0] + 1 > MAX_TYPED_REACH_FRAMES:
        return ("The reach you typed runs %d frames (frames %d-%d); no reach lasts that "
                "long. Check the two frame numbers and type them again."
                % (typed[1] - typed[0] + 1, typed[0], typed[1]))
    if cr is not None and human.get("outcome") in _TOUCHED_OUTCOMES:
        # A causal answer includes the reach's first and last frame (comment at
        # REACH_CALLS_KEY): the reach's frames are what
        # its kinematics are computed over. Naming the reach
        # IS the confirmation of its frames (no separate tick), so the review
        # window always records them; this message is reached only by a record
        # written some other way without them.
        b = human.get(CAUSAL_BOUNDS_KEY)
        if not b:
            return ("The first and last frame of the reach you named as the one that "
                    "touched pellet %s (frames %d-%d) were not recorded. Name the reach "
                    "again; if its frames are wrong, enter it as a manual reach with the "
                    "right frames." % (rec.get("pellet_num") or n, cr[0], cr[1]))
        try:
            bs, be = int(b["start"]), int(b["end"])
        except (KeyError, TypeError, ValueError):
            bs, be = 1, 0
        if be < bs:
            return ("The causal reach's last frame (%s) is before its first frame (%s). "
                    "Correct them." % (b.get("end"), b.get("start")))
        if _reach_outside((bs, be), span):
            return ("The causal reach's checked frames (%d-%d) are outside segment %s, "
                    "which runs from frame %d to %d." % (bs, be, n, span[0], span[1]))
    return None


# Each matching note (index_review_by_segment), in a reviewer's words, and
# which of its numbers are the frames the note is about -- so the triage banner
# can show a note only on the segment it concerns: a reviewer needs only the
# note for the segment being looked at. Words None: nothing to act on.
_PLAIN_NOTES = [
    (re.compile(r"^segment (\S+) answer \(frames (\d+)-(\d+)\) was given before a (?:person|re-cut) set"),
     "earlier answer for frames {1}-{2} was given before the re-cut -- answer again", (1, 2)),
    (re.compile(r"^segment (\S+) answer \(frames not recorded\) was given before a (?:person|re-cut) set"),
     "an earlier answer was given before the re-cut -- answer again", None),
    (re.compile(r"^segment (\S+) review names causal reach (\d+)-(\d+), outside the frames "
                r"it records \((\d+)-(\d+)\)"),
     "earlier answer's reach {1}-{2} is outside this segment", (3, 4)),
    (re.compile(r"^current segment (\S+) \(frames (\d+)-(\d+)\) is shorter than any real"),
     "too short to be a pellet -- Escalate", (1, 2)),
    (re.compile(r"^segment (\S+) review covers frames .* shorter than any real footage"),
     None, None),
    (re.compile(r"^segment (\S+) review \(frames (\d+)-(\d+)\) matches no current segment"),
     "earlier answer for frames {1}-{2} (video re-cut since)", (1, 2)),
    (re.compile(r"^segment (\S+) review \(frames (\d+)-(\d+)\) splits across current "
                r"segments (\d+) and (\d+)"),
     "earlier answer for frames {1}-{2} (video re-cut since)", (1, 2)),
    (re.compile(r"^segment (\d+): two answers for frames (\d+)-(\d+) disagree"),
     "two earlier answers disagree -- answer again", (1, 2)),
    (re.compile(r"^review of segment (\S+) now applies to segment (\d+)"),
     None, None),
    (re.compile(r"^segment (\S+) review \(frames (\d+)-(\d+)\) overlaps current segment "
                r"(\d+) less than another review"),
     None, None),
]


def plain_review_note(note: str, span=None) -> Optional[str]:
    """A matching note (index_review_by_segment) in words for the reviewer, or
    None when it says nothing they need to act on. With ``span`` (start, end),
    also None unless the note is about frames inside that span. A note in no
    known form is returned as written."""
    for rx, words, about in _PLAIN_NOTES:
        m = rx.match(note or "")
        if not m:
            continue
        if not words:
            return None
        if span is not None and about is not None:
            g = m.groups()
            a, b = int(g[about[0]]), int(g[about[1]])
            if b < span[0] or a > span[1]:
                return None
        return words.format(*m.groups())
    return note


def pellet_span(boundaries, i) -> Tuple[int, int]:
    """THE frames of pellet ``i + 1``: from cut ``i`` to the frame before cut
    ``i + 1``, both ends included.

    The one definition of where a pellet starts and ends. Every reader that
    matches a person's answer to a pellet builds its pellets with it -- the
    review window (which stamps these frames on each answer it saves), the
    review gate, the release check, the results step (truth_resolver, through
    current_pellets) and the ground-truth readers.

    WHY one definition: the reach detector writes its own segment list into
    the reaches file with a different end -- a segment there ends AT the next
    cut, and it adds a last segment from the last cut to the end of the video
    (reach_detector.py). The results step must match answers against this
    list like the window and the gate, or the two disagree by
    one frame on every pellet; under the re-cut rule (answer_survives_recut)
    the gate would pass a video as answered while the results step dropped every
    one of its answers and filed the algorithm's calls, with only a log line.
    The reaches file's list is still where each pellet's detected reaches are
    found (by number); never where a pellet's frames come from."""
    return int(boundaries[i]), int(boundaries[i + 1]) - 1


def reach_file_segment_span(seg) -> Tuple[int, int]:
    """The frames of one segment of a ``*_reaches.json`` file, as
    ``(first frame, last frame)``, BOTH ENDS INCLUDED -- the same convention as
    pellet_span, the outcomes file and every reach's own start/end.

    THE FRAME CONVENTION (one, used everywhere): a window of frames is written
    as its first frame and its last frame, and both belong to it. A window's
    length in frames is therefore ``last - first + 1``. Reaches, pellets
    (pellet_span), outcome segments and every measurement window follow it.

    The one place on disk that does not: the reaches file's own segment list
    (span_to_reaches.segments_from_boundaries) stores each segment's
    ``end_frame`` as the frame AFTER its last one -- the next cut, or
    ``total_frames`` for the stretch after the last cut. That format is kept
    as it is, because thousands of filed reaches files carry it; this function
    is where a reader turns it into the convention, so every reader turns it
    the same way. For pellet i of cuts b it gives exactly ``pellet_span(b, i)``.

    WHY it matters: a reader that took the stored ``end_frame`` as the last
    frame measured every pellet over one frame of the NEXT pellet and made
    every pellet one frame too long (kinematics before extractor 2.6.0)."""
    return int(seg["start_frame"]), int(seg["end_frame"]) - 1


# The first kinematic extractor whose features file stores a segment's end_frame
# as the pellet's LAST frame. Earlier features files copied the reaches file's
# end (the next pellet's first frame).
FEATURES_SEGMENT_END_INCLUSIVE_FROM = (2, 6, 0)


def features_segment_span(seg, extractor_version) -> Tuple[int, int]:
    """The frames of one segment of a ``*_features.json`` file, as
    ``(first frame, last frame)``, both included (reach_file_segment_span
    states the convention).

    Features files written before extractor 2.6.0 store the reaches file's
    end (the frame after the pellet's last one); from 2.6.0 they store the
    last frame. ``extractor_version`` is the file's own ``extractor_version``;
    one that cannot be read is taken as current."""
    first, end = int(seg["start_frame"]), int(seg["end_frame"])
    try:
        ver = tuple(int(p) for p in str(extractor_version).split(".")[:3])
    except (TypeError, ValueError):
        ver = FEATURES_SEGMENT_END_INCLUSIVE_FROM
    return (first, end) if ver >= FEATURES_SEGMENT_END_INCLUSIVE_FROM else (first, end - 1)


def frames_in(first: int, last: int) -> int:
    """How many frames the window ``first .. last`` holds, both ends included
    (reach_file_segment_span states the convention): ``last - first + 1``."""
    return int(last) - int(first) + 1


def reach_duration_frames(reach) -> Optional[int]:
    """A reach's ``duration_frames``: the number of frames from its
    ``start_frame`` to its ``end_frame``, both included -- what the reach
    detector writes. None when either frame is missing.

    WHY it is counted from the frames, never copied from a stored
    ``duration_frames``: the reach review window and the reach command line
    wrote ``end - start`` (one frame short) for every reach a person moved or
    added, and the results step wrote the same for every ground-truth reach,
    so a stored value cannot be trusted. Counting from the frames gives the
    same answer whoever wrote the file."""
    s = (reach or {}).get("start_frame")
    e = (reach or {}).get("end_frame")
    if s is None or e is None:
        return None
    return frames_in(s, e)


def _cut_frames(seg_doc) -> Optional[List[int]]:
    """The cut frames of a ``*_segments.json`` document, or None when one of
    them cannot be read."""
    bounds = []
    for b in (seg_doc or {}).get("boundaries") or []:
        try:
            bounds.append(int(b.get("frame", b.get("index", 0))) if isinstance(b, dict) else int(b))
        except (TypeError, ValueError):
            return None
    return bounds


def algo_files_on_other_cuts(seg_doc, reaches_doc) -> Optional[str]:
    """Why the algorithm's files beside a segments file (reaches, outcomes,
    reach assignment) describe OTHER cuts than that segments file -- or None
    when nothing says so.

    WHY: in the re-segmentation queue a person saves new cuts into the bundle's
    segments file, but the reaches, outcomes and assignment files in the
    bundle are still the run on the OLD cuts until the video goes round the
    pipeline again. The review window built its pellets from the new cuts and
    took each pellet's algorithm outcome, causal reach and reach list from the
    old files BY SEGMENT NUMBER -- another pellet's. Answers were then given
    (and "agree with the algorithm" confirmed) against another pellet's
    results: on a re-cut video, answers could name reaches of the pellets
    two cuts earlier.

    Decided by frames when the reaches file records each segment's frames (the
    detector's nested format: its segments' starts are the cuts it ran on,
    followed by one segment after the last cut): any difference from the
    segments file's cuts. Otherwise by
    the in-file times the review gate uses: the reaches were detected before
    the current cuts were set (``detected_at`` older than cuts_set_at)."""
    cur = _cut_frames(seg_doc)
    if not cur or len(cur) < 2 or not isinstance(reaches_doc, dict):
        return None
    segs = [s for s in reaches_doc.get("segments") or [] if isinstance(s, dict)]
    try:
        if segs and all(s.get("start_frame") is not None and s.get("end_frame") is not None
                        and s.get("segment_num") is not None for s in segs):
            segs = sorted(segs, key=lambda s: int(s["segment_num"]))
            theirs = [int(s["start_frame"]) for s in segs] + [int(segs[-1]["end_frame"])]
            # The detector adds one segment after the last cut (to the end of
            # the video), so its cuts run one past the segments file's.
            if theirs[:len(cur)] != sorted(cur):
                return ("the reaches, outcomes and reach assignment in this folder were made "
                        "on other cuts (%d cuts, first %d) than the current ones (%d cuts, "
                        "first %d)" % (len(theirs), theirs[0], len(cur), min(cur)))
            return None
    except (TypeError, ValueError):
        pass
    set_at, detected = _when(cuts_set_at(seg_doc)), _when(reaches_doc.get("detected_at"))
    if set_at is not None and detected is not None and detected < set_at:
        return ("the reaches, outcomes and reach assignment in this folder were made before "
                "the current cuts were set (%s, cuts %s)"
                % (reaches_doc.get("detected_at"), cuts_set_at(seg_doc)))
    return None


def segments_from_segmentation(seg_doc) -> List[Dict[str, Any]]:
    """The current pellets ``[{segment_num, start_frame, end_frame}]`` from a
    ``*_segments.json`` document's boundaries, framed by pellet_span (the one
    definition). When a person set these cuts each also carries what the
    re-cut rule needs (recut_keys: ``cuts_set_at`` and ``cuts_replaced``).
    Empty when the document has no usable boundaries."""
    bounds = _cut_frames(seg_doc)
    if not bounds or len(bounds) < 2:
        return []
    segs = []
    for i in range(len(bounds) - 1):
        start, end = pellet_span(bounds, i)
        segs.append({"segment_num": i + 1, "start_frame": start, "end_frame": end})
    keys = recut_keys(seg_doc)
    for s in segs:
        s.update(keys)
    return segs


def current_pellets(seg_doc, reaches_doc=None) -> List[Dict[str, Any]]:
    """The current pellets for the results step: segments_from_segmentation's
    frames (pellet_span), each with the reach detector's ``reaches`` of the
    same-numbered segment of ``reaches_doc`` attached (a causal pick is placed
    on a reach by frames, truth_resolver). The reaches file's own segment
    frames are NOT used (pellet_span says why). Empty when the segments
    document has no usable cuts: the caller then has no person's cuts and no
    re-cut to honour."""
    pellets = segments_from_segmentation(seg_doc)
    if not pellets:
        return []
    reaches_by_num = {}
    for s in (reaches_doc or {}).get("segments") or []:
        if isinstance(s, dict) and s.get("segment_num") is not None:
            try:
                reaches_by_num[int(s["segment_num"])] = s.get("reaches") or []
            except (TypeError, ValueError):
                continue
    for p in pellets:
        p["reaches"] = reaches_by_num.get(p["segment_num"], [])
    return pellets


def segmentation_is_human(seg_doc) -> bool:
    """True when a person made (or corrected) this segmentation."""
    return (seg_doc or {}).get("boundary_source") == "human"


# Written into a segments file when a person CONFIRMS the cuts as they stand
# ({"by", "at", "note"}): the cuts are right even though they look irregular
# (e.g. a recording whose tray cadence is uneven). Readers that do not know
# the key ignore it.
CUTS_CONFIRMED_KEY = "cuts_confirmed"


def cuts_confirmed(seg_doc) -> bool:
    """True when a person has confirmed these cuts as correct (CUTS_CONFIRMED_KEY)."""
    rec = (seg_doc or {}).get(CUTS_CONFIRMED_KEY)
    return isinstance(rec, dict) and bool(rec.get("by"))


def cuts_taken_as_made(seg_doc) -> bool:
    """True when no automated check may question the LENGTH, spacing or count
    of this video's segments: a person made the cuts (segmentation_is_human)
    or a person confirmed them (cuts_confirmed).

    WHY: a person's cuts on an irregular recording were
    re-asked about segment length again and again. A person's word on the
    cuts is final; the checks that judge cuts by length or count are there to
    catch the segmenter's mistakes, not a person's decisions. Used wherever a
    reader derives ``human_segmentation`` for the review matching (which only
    decides whether a too-short segment is taken as made), and by the
    segment-length/count checks (triage_status, pipeline.triage,
    segmentation.core.triage). Deliberately NOT used for the re-cut records
    (cuts_set_at, replaced_cuts): those read the fixer's own fields, which
    only boundary_source "human" guarantees."""
    return segmentation_is_human(seg_doc) or cuts_confirmed(seg_doc)


# Carried on each current segment (segments_from_segmentation, and every
# caller that builds its own list of current segments, through recut_keys):
# when the current cuts were set by a re-cut, and the cut frames that re-cut
# replaced. index_review_by_segment uses them to decide which answers given
# before the re-cut still stand (answer_survives_recut).
CUTS_SET_AT_KEY = "cuts_set_at"
REPLACED_CUTS_KEY = "cuts_replaced"

# Written into a segments file by the SEGMENTER (segmenter_recut_record) when
# its new cuts replace different cuts: when, and the cut frames it replaced.
# Separate names from the fixer's ``corrected_at`` / ``algo_boundaries``
# because those mean "a person set these cuts" to every reader (the review
# gate's stale-output check, the re-segmentation proof, the segmenter's
# keep-a-person's-cuts rule); the segmenter must never pass for a person.
SEGMENTER_RECUT_AT_KEY = "segmenter_recut_at"
SEGMENTER_REPLACED_KEY = "segmenter_recut_replaced"

# Written beside them when the re-cut is a person-started re-run from the
# segmentation step (watcher/rerun_from_segmentation.py). A record only: every
# re-cut follows the answers by their FRAMES (recut_of), so this flag decides
# nothing. CUTS_BY_FRAMES_KEY is carried on every current segment of every
# re-cut (recut_keys), for readers of the review file.
SEGMENTER_RECUT_BY_FRAMES_KEY = "segmenter_recut_by_frames"
CUTS_BY_FRAMES_KEY = "cuts_by_frames"
# Carried on every current segment when the video has the ordered re-run's
# history (ordered_rerun_history). Read only under the rule filed videos were
# filed by (rule_filed_videos_were_filed_by).
CUTS_RERUN_HISTORY_KEY = "cuts_rerun_history"

# FILED VIDEOS DO NOT CHANGE WITH THE RE-CUT RULE. Before every re-cut
# followed the answers by their frames, only a video with the ordered re-run's
# history did; on any other a re-cut kept an answer only on a pellet whose
# frames were unchanged and voided the rest. Filed videos were filed by that
# rule. Inside rule_filed_videos_were_filed_by() recut_of decides as it did
# then (by frames only with that history), so the version scan's check of a
# filed features file (answers_applied.unapplied_answers, rule="filed") and a
# kinematics-only re-run of a filed video (FeatureExtractor.resolve_decisions
# with keep_filed) neither require nor apply an answer that rule voided. WHY:
# an answer voided then would otherwise count as "not applied" now, and the
# scan would re-run filed videos and change their results; nothing filed is
# reopened by a rule change. An answer that rule applied and the features file
# lacks still marks the video, as before.
_FILED_RULE = contextvars.ContextVar("mousereach_recut_filed_rule", default=False)


@contextlib.contextmanager
def rule_filed_videos_were_filed_by():
    """Decide re-cuts as filed videos were filed: answers follow their frames
    only on a video with the ordered re-run's history (_FILED_RULE says why)."""
    token = _FILED_RULE.set(True)
    try:
        yield
    finally:
        _FILED_RULE.reset(token)

# A video that has had a person-started re-run from the segmentation step keeps
# that in its history: when the first such re-run cut it (ISO time). Written by
# segmenter_recut_record and carried into every later segments file of the
# video -- the segmenter's next cuts (segmenter_recut_record) and a person's
# cuts in the segment fixer or from ground truth (hand_cuts.mark_as_hand_cuts
# keeps the fields of the file it replaces). A RECORD ONLY: every re-cut of
# every video follows the answers by their frames (recut_of), so this key
# decides nothing. It is still written and carried (when the video was first
# re-run this way); nothing reads it to choose a rule.
ORDERED_RERUN_KEY = "answers_follow_frames_since"


def ordered_rerun_history(seg_doc) -> bool:
    """Has this video had a person-started re-run from the segmentation step
    (ORDERED_RERUN_KEY, or the re-run's own re-cut flag still in the file)?"""
    doc = seg_doc or {}
    return bool(doc.get(ORDERED_RERUN_KEY) or doc.get(SEGMENTER_RECUT_BY_FRAMES_KEY))


# The same history is ALSO written into every copy of the video's review, by
# the re-run command itself when it takes the video back
# (watcher/rerun_from_segmentation._record_rerun_history), under the same key,
# and every writer of the review keeps it (save_causal_review,
# merge_review_into, merge_review_copies). A record only, like the segments
# file's: no reader chooses a rule by it.
def review_rerun_history(docs) -> Optional[str]:
    """The earliest ORDERED_RERUN_KEY any of ``docs`` (copies of one video's
    review, or one copy) holds, or None."""
    if isinstance(docs, dict):
        docs = [docs]
    found = [str(d.get(ORDERED_RERUN_KEY)) for d in docs or []
             if isinstance(d, dict) and d.get(ORDERED_RERUN_KEY)]
    return min(found) if found else None


def _recut_for(review_doc, current_segments) -> Optional["Recut"]:
    """recut_of(current_segments). The review's ORDERED_RERUN_KEY decides
    nothing (every re-cut follows the answers by their frames) except under
    the rule filed videos were filed by (_FILED_RULE), where it counts as the
    video's history as it did then."""
    recut = recut_of(current_segments)
    if (_FILED_RULE.get() and recut is not None and not recut.by_frames
            and review_rerun_history(review_doc)):
        recut = recut._replace(by_frames=True)
    return recut


def _frames_of(raw) -> Optional[List[int]]:
    """Sorted cut frames from a list of frames or of ``{frame}`` / ``{index}``
    entries; None when it is not such a list of at least two cuts."""
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    try:
        return sorted(int(b.get("frame", b.get("index", 0))) if isinstance(b, dict) else int(b)
                      for b in raw)
    except (TypeError, ValueError, AttributeError):
        return None


def person_cuts_set_at(seg_doc) -> Optional[str]:
    """When a PERSON saved the current cuts (the fixer's ``corrected_at``), or
    None for the segmenter's cuts or a file that does not record it. Used
    where only a person's word about the cuts counts (hand_scores: a person's
    re-cut settles an older "this segment is really pellet N" statement; a
    segmenter re-cut does not)."""
    if not segmentation_is_human(seg_doc):
        return None
    return (seg_doc or {}).get("corrected_at") or None


def cuts_set_at(seg_doc) -> Optional[str]:
    """When the current cuts were set by a RE-CUT, or None when the file
    records none: a person's re-cut (the fixer's ``corrected_at``), else the
    segmenter's re-cut -- new cuts it wrote over different ones
    (``segmenter_recut_at``, segmenter_recut_record).

    WHY the segmenter's counts: a re-cut moves the answers given before it
    onto the new cuts by their frames, whoever made it (recut_verdict). A
    triage return whose algorithm cuts are out of date resumes at segmentation
    and the segmenter cuts again; without a re-cut time its earlier answers
    would be matched as if given on these cuts, without the same-presentation
    check -- an answer about other footage could be applied to a pellet
    nobody judged on these cuts."""
    if segmentation_is_human(seg_doc):
        return person_cuts_set_at(seg_doc)
    return (seg_doc or {}).get(SEGMENTER_RECUT_AT_KEY) or None


def replaced_cuts(seg_doc) -> Optional[List[int]]:
    """The cut frames the re-cut behind the current cuts replaced -- for a
    person's, the cuts the segment fixer had loaded when the person saved
    theirs (its ``algo_boundaries``); for the segmenter's, the cuts it wrote
    over (``segmenter_recut_replaced``) -- or None when the segments file does
    not record them (or no re-cut set the current cuts).

    WHY these are "the cuts an earlier answer was given on": every answer
    given before the re-cut was given while those cuts, or still older ones,
    were in force. Both writers store the cuts they REPLACED, so after a
    second re-cut they are the first re-cut's; older cuts are not kept
    anywhere, which answer_survives_recut allows for."""
    if not cuts_set_at(seg_doc):
        return None
    key = "algo_boundaries" if segmentation_is_human(seg_doc) else SEGMENTER_REPLACED_KEY
    return _frames_of((seg_doc or {}).get(key))


def segmenter_recut_record(new_cuts, previous_doc, now: str,
                           previous_unreadable: bool = False,
                           answers_by_frames: bool = False) -> Dict[str, Any]:
    """The re-cut keys the segmenter writes into its new segments file
    (SEGMENTER_RECUT_AT_KEY, SEGMENTER_REPLACED_KEY), given the segments file
    it is about to replace (``previous_doc``, already read; None when there
    was none) -- so that a segmenter re-cut treats the answers given before
    it exactly as a person's does (cuts_set_at, then the one rule,
    recut_verdict: each earlier answer is placed by its frames on the
    same-presentation pellet, or kept and its pellet asked again).

    - The same cuts as before: not a re-cut. The previous file's own record
      (if it had one) is carried over unchanged, so running the segmenter
      again changes nothing.
    - Different cuts: ``now`` and the previous cut frames.
    - A previous file that could not be read (``previous_unreadable``), or
      one whose cuts cannot be read: a re-cut with no record of the cuts it
      replaced. The earlier answers still follow their own frames; the
      replaced cuts are only a record.
    - No previous file at all: nothing is recorded (an empty dict). A video
      segmented for the first time has no earlier answers; a re-run that
      does not bring its earlier cuts along is not detected as a re-cut
      here (the callers bring them: the watcher's re-run copies the filed
      segments file down, bring-current passes the filed one).
    - ``answers_by_frames``: the re-cut is a person-started re-run from the
      segmentation step; SEGMENTER_RECUT_BY_FRAMES_KEY is written beside the
      re-cut record, as a record only. Identical cuts still record no re-cut.
    - ORDERED_RERUN_KEY (the video's history of such a re-run) is written by
      such a re-cut and carried from ``previous_doc`` in every case, as a
      record only: no reader chooses a rule by it."""
    history = (previous_doc or {}).get(ORDERED_RERUN_KEY) if isinstance(previous_doc, dict) else None
    if not history and isinstance(previous_doc, dict) and previous_doc.get(SEGMENTER_RECUT_BY_FRAMES_KEY):
        history = previous_doc.get(SEGMENTER_RECUT_AT_KEY) or now
    if not history and answers_by_frames:
        history = now
    kept = {ORDERED_RERUN_KEY: history} if history else {}
    if previous_doc is None and not previous_unreadable:
        return kept
    old = None if previous_unreadable else _cut_frames(previous_doc)
    try:
        new = sorted(int(b) for b in new_cuts)
    except (TypeError, ValueError):
        new = None
    if old is not None and new is not None and sorted(old) == new:
        if segmentation_is_human(previous_doc):
            return kept
        out = {k: previous_doc[k] for k in (SEGMENTER_RECUT_AT_KEY, SEGMENTER_REPLACED_KEY,
                                             SEGMENTER_RECUT_BY_FRAMES_KEY)
               if k in previous_doc}
        out.update(kept)
        return out
    out: Dict[str, Any] = {SEGMENTER_RECUT_AT_KEY: now}
    if answers_by_frames:
        out[SEGMENTER_RECUT_BY_FRAMES_KEY] = True
    if old is not None and len(old) >= 2:
        out[SEGMENTER_REPLACED_KEY] = sorted(old)
    out.update(kept)
    return out


def recut_keys(seg_doc) -> Dict[str, Any]:
    """What every current segment carries for the re-cut rule, to be merged
    into each one by a caller that builds its own list of current segments
    (the review window does): ``cuts_set_at`` (when a re-cut -- a person's or
    the segmenter's -- set the current cuts) and ``cuts_replaced``
    (replaced_cuts). Empty for cuts no re-cut set.

    ``cuts_by_frames`` (CUTS_BY_FRAMES_KEY): the answers follow their frames
    across this re-cut -- set for every re-cut (recut_of says why)."""
    when = cuts_set_at(seg_doc)
    if not when:
        return {}
    out: Dict[str, Any] = {CUTS_SET_AT_KEY: when, CUTS_BY_FRAMES_KEY: True}
    old = replaced_cuts(seg_doc)
    if old is not None:
        out[REPLACED_CUTS_KEY] = old
    if ordered_rerun_history(seg_doc):
        out[CUTS_RERUN_HISTORY_KEY] = True
    return out


class Recut(NamedTuple):
    """A re-cut (a person's in the segment fixer, or the segmenter's when it
    replaced different cuts) as the re-cut rule sees it (recut_of)."""
    at: datetime                       # when the current cuts were set
    replaced: Optional[frozenset]      # pellet spans of the cuts it replaced; None = not recorded
    current: frozenset                 # pellet spans of the current cuts
    by_frames: bool = False            # answers follow their frames (SEGMENTER_RECUT_BY_FRAMES_KEY)


def recut_of(current_segments) -> Optional["Recut"]:
    """The re-cut behind ``current_segments`` (each carrying recut_keys) --
    a person's or the segmenter's (cuts_set_at) -- or None when no re-cut set
    them."""
    at = recut_time(current_segments)
    if at is None:
        return None
    replaced = None
    for s in current_segments or []:
        old = (s or {}).get(REPLACED_CUTS_KEY)
        if isinstance(old, list) and len(old) >= 2:
            replaced = frozenset(pellet_span(old, i) for i in range(len(old) - 1))
            break
    current = frozenset(sp for sp in (_seg_span(s or {}) for s in current_segments or [])
                        if sp is not None)
    # EVERY re-cut follows the answers by their frames -- a person's in the
    # fixer, the segmenter's, an ordered re-run's alike, on every video. WHY:
    # a re-cut changes the segment and what the pellet is called; the frames
    # at which a person noted that a reach did something to a pellet stay the
    # same. (Before, only a video with an ordered re-run in its history did;
    # on any other an answer on a pellet whose frames moved was voided and
    # never asked.) Under the rule filed videos were filed by (_FILED_RULE)
    # only a video with that history follows its answers by frames.
    if _FILED_RULE.get():
        return Recut(at, replaced, current,
                     any((s or {}).get(CUTS_RERUN_HISTORY_KEY) for s in current_segments or []))
    return Recut(at, replaced, current, True)


def given_before_recut(when, recut_at: Optional[datetime]) -> bool:
    """Was a statement timed ``when`` made before a re-cut set the current
    cuts (``recut_at``)? A time that cannot be read counts as before."""
    if recut_at is None:
        return False
    given = _when(when)
    return given is None or given < recut_at


def recut_time(current_segments) -> Optional[datetime]:
    """When a re-cut set the current cuts (the newest ``cuts_set_at`` the
    current pellets carry: a person's or the segmenter's, cuts_set_at), or
    None when no re-cut set them."""
    return max((t for t in (_when((s or {}).get(CUTS_SET_AT_KEY))
                            for s in current_segments or [])
                if t is not None), default=None)


# Why an answer given before a person's re-cut does or does not stand
# (recut_verdict). Only the RECUT_KEPT verdicts stand.
RECUT_NONE = "no re-cut"                     # no re-cut set the current cuts
RECUT_AFTER = "given after the re-cut"
RECUT_UNCHANGED = "pellet frames unchanged by the re-cut"
RECUT_MOVED = "pellet frames moved by the re-cut"
RECUT_NO_RECORD = "no record of the cuts it was given on"
RECUT_FRAMES = "its frames fall in one stretch of the new cuts, which is the same presentation"
RECUT_KEPT = frozenset({RECUT_NONE, RECUT_AFTER, RECUT_UNCHANGED, RECUT_FRAMES})


def _inside(inner, outer) -> bool:
    """The frames ``inner`` (first, last) all lie within ``outer``."""
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _named_frames(rec):
    """Every frame window an answer names besides its segment span, in the shapes
    the review window saves: the causal reach (as picked or typed, and as the person
    checked its first and last frame) and each ignore window
    (``answers.abnormal_ranges``, ``start_frame`` / ``end_frame``) and the
    interaction frame the record carries (the person's, when the record has one, and
    the one the algorithm showed the person, ``algo.interaction_frame``). Each is
    ``(first, last)``."""
    out = []
    human = (rec or {}).get("human") or {}
    answers = (rec or {}).get("answers") or {}

    def add(first, last=None):
        try:
            a = int(first)
            b = a if last is None else int(last)
        except (TypeError, ValueError):
            return
        out.append((a, b) if b >= a else (b, a))

    for hc in (human.get("causal_reach"), human.get(CAUSAL_BOUNDS_KEY)):
        if isinstance(hc, dict) and hc.get("start") is not None:
            add(hc.get("start"), hc.get("end", hc.get("start")))
    for w in answers.get("abnormal_ranges") or []:
        if isinstance(w, dict) and w.get("start_frame") is not None and w.get("end_frame") is not None:
            add(w["start_frame"], w["end_frame"])
    for frame in (human.get("interaction_frame"), ((rec or {}).get("algo") or {}).get("interaction_frame")):
        if frame is not None:
            add(frame)
    return out


def _all_answered(review_doc):
    """Every answered record the review file holds: its segments and the answers
    it keeps aside (UNMATCHED_ANSWERS_KEY)."""
    doc = review_doc or {}
    return [r for r in list(doc.get("segments") or []) + list(doc.get(UNMATCHED_ANSWERS_KEY) or [])
            if isinstance(r, dict) and is_answered(r)]


# How much of a stretch another stretch may take before the old and the new one are no longer "the same presentation": a cut that moved a little. A share of the stretch
# that is taken from (the new one for another old presentation, the old one for another new stretch), so it scales with the length of a presentation.
SAME_PRESENTATION_EDGE = 0.10


def _same_presentation_stretch(rec, review_doc, recut: "Recut"):
    """The new stretch ``(first, last)`` that is essentially the same presentation the answer ``rec`` was given on, or None.

    The old stretch O is the answer's own ``segment_span``; S is the new stretch that shares most frames with it. O must be one of the pellets of
    the cuts this re-cut replaced (recorded): otherwise the old presentations around it are unknown and nothing is applied. S is O's counterpart
    when ALL hold:
      * O and S correspond one to one: each contains more than half of the other;
      * no other old stretch overlaps S by more than the small edge (SAME_PRESENTATION_EDGE of S) and no other new stretch overlaps O by more than the same share of
        O: no merge and no split. The other old stretches are the cuts the re-cut replaced and the frames of the other answers on record that do not
        overlap O;
      * every frame the answer names (its causal reach as picked and as checked, an interaction frame, an ignore window) lies inside S. An answer that names no
        frames ("untouched") needs the first two alone."""
    span = _span_of(rec or {})
    if span is None:
        return None
    if span in recut.current:
        return span
    # The merge check below needs the old presentations around the answer: the
    # cuts the re-cut replaced, which are known only when the answer's own
    # stretch is one of them. An answer given on older cuts (two re-cuts ago:
    # its stretch is not among the recorded replaced cuts) or on cuts no record
    # shows is never applied on a guess: it is kept on record and its pellet
    # asked with it shown (recut_voided_segments). WHY: with the neighbouring
    # old presentations unknown, a stretch that took in part of the next
    # presentation passes every other check.
    if not recut.replaced or span not in recut.replaced:
        return None
    best, best_ov = None, 0
    for sp in recut.current:
        ov = _overlap(span, sp)
        if ov > best_ov:
            best, best_ov = sp, ov
    if best is None:
        return None
    len_old, len_new = span[1] - span[0] + 1, best[1] - best[0] + 1
    if not (best_ov * 2 > len_old and best_ov * 2 > len_new):
        return None
    edge_old, edge_new = SAME_PRESENTATION_EDGE * len_old, SAME_PRESENTATION_EDGE * len_new
    if any(not _inside(fr, best) for fr in _named_frames(rec)):
        return None
    for sp in recut.current:
        if sp != best and _overlap(span, sp) > edge_old:
            return None                                              # a split: another new stretch holds a real part of the old one
    olds = set(recut.replaced)
    for other in _all_answered(review_doc):
        osp = _span_of(other)
        if osp is not None and not _overlap(osp, span):
            olds.add(osp)
    for old in olds:
        if old != span and _overlap(old, best) > edge_new:
            return None                                              # a merge: another old presentation is in the new stretch
    return best


def answer_is_same_presentation(rec, review_doc, recut: "Recut") -> bool:
    """After a re-cut: is the new stretch holding this answer's frames essentially the SAME presentation the person answered? A cut that moved a few
    frames is still the same presentation; a merge, a split, a cut that moved across the answer's frames, or a reach that is now in another stretch is not. The rule
    is _same_presentation_stretch's. When it is not the same presentation the answer is not applied, stays on record, and its pellet is asked again
    (recut_voided_segments)."""
    return _same_presentation_stretch(rec, review_doc, recut) is not None


def recut_verdict(rec, review_doc, recut: Optional[Recut]) -> str:
    """answer_survives_recut's decision with its reason (one of RECUT_*), for
    the notes and for counting."""
    if recut is None:
        return RECUT_NONE
    if not given_before_recut((rec or {}).get("reviewed_at") or (review_doc or {}).get("reviewed_at"),
                              recut.at):
        return RECUT_AFTER
    span = _span_of(rec or {})
    if recut.by_frames:
        # Every re-cut (recut_of): the answer follows its frames, whatever
        # cuts it was given on -- but only onto a stretch that is the same
        # presentation (answer_is_same_presentation).
        if span is not None and span in recut.current:
            return RECUT_UNCHANGED
        return RECUT_FRAMES if answer_is_same_presentation(rec, review_doc, recut) else RECUT_MOVED
    # Only stamp_segment_reviewers' identity check (_kept_across_recut) gets
    # here: is this the very answer on the very same frames.
    if span is None or recut.replaced is None or span not in recut.replaced:
        return RECUT_NO_RECORD
    return RECUT_UNCHANGED if span in recut.current else RECUT_MOVED


def answer_survives_recut(rec, review_doc, recut: Optional[Recut]) -> bool:
    """Does a person's saved answer still stand on the current cuts?

    THE re-cut rule, decided here and nowhere else: the review window, the
    review gate, the release check and the results step all reach it through
    index_review_by_segment. ``recut`` is recut_of(current segments): None
    when no re-cut set the current cuts. A re-cut is a person's in the
    segment fixer or the segmenter's when its new cuts replaced different
    ones (cuts_set_at, segmenter_recut_record): the rule is the same for
    both.

    The rule, for EVERY re-cut (recut_of: a person's in the fixer, the
    segmenter's, an ordered re-run's, on every video):

    - an answer given at or after the re-cut stands;
    - an answer given before it stands on the current pellet whose frames are
      its own (RECUT_UNCHANGED), or on the new pellet that is essentially the
      same presentation (RECUT_FRAMES, _same_presentation_stretch: each holds
      more than half of the other, no merge or split beyond a tenth, every
      frame the answer names inside it). An answer is never applied to a
      pellet whose frames do not hold it;
    - any other (RECUT_MOVED) is not applied: it stays in the file as a
      record and its pellet is asked again in triage with the answer shown in
      words (recut_voided_segments, earlier_answers_on).

    The verdict RECUT_NO_RECORD (no record of the cuts it was given on) is
    only reached through a Recut built without by_frames
    (stamp_segment_reviewers' own check). An answer whose time cannot be read
    counts as given before."""
    return recut_verdict(rec, review_doc, recut) in RECUT_KEPT


def answered_segments(review_doc, current_segments=None,
                      human_segmentation: bool = False) -> set:
    """CURRENT segment numbers a person has answered: their review's frames
    match the segment (index_review_by_segment), and the record is an answer
    (``is_answered``: not a ``reviewed: False`` placeholder, not a pellet left
    undecided).

    WHY this is the one definition: the release check, the review gate and the
    queue views counted an answer by the segment NUMBER it was written against,
    while the results step matches it by FRAMES. After a person re-cut a video,
    an old answer for "segment 7" -- about other footage -- counted as answering
    today's segment 7: the video left review, the results step correctly ignored
    the answer, and today's segment 7 reached the data with nobody having
    watched it. A nightly check then sent the same videos back, every night.
    Without ``current_segments`` this falls back to numbers, the
    only handle a video without a segmentation file has.
    """
    return set(applied_answers(review_doc, current_segments,
                               human_segmentation=human_segmentation))


def applied_answers(review_doc, current_segments=None,
                    human_segmentation: bool = False) -> Dict[int, Dict[str, Any]]:
    """``{current segment number: the answered record applied to it}``: what
    answered_segments counts, with the records (index_review_by_segment).

    THE test of "a person's answer is on this pellet" for anything that
    writes an answer (triage_answers.persons_words). WHY one test: a writer
    that looked for any answer whose frames touch the pellet refused a pellet
    whose only answer a re-cut had set aside -- an answer applied nowhere, its
    pellet asked again. The pellet was open and could not be written: void and
    binding at once. An answer binds exactly where it is applied."""
    mapping, _ = index_review_by_segment(review_doc, current_segments,
                                         human_segmentation=human_segmentation)
    return {int(sn): rec for sn, rec in mapping.items() if is_answered(rec)}


def index_review_by_segment(review_doc, current_segments=None,
                            human_segmentation: bool = False,
                            voided: Optional[list] = None):
    """Map each CURRENT segment number to the review record describing it.

    Reviews must not be found by segment number alone. That number is an index
    the segmenter hands out fresh on every re-cut, so after a re-segmentation
    the review of "segment 7" was applied to whatever the new segment 7 happened
    to be -- a human judgement stamped onto footage nobody looked at, recorded as
    outcome_source "human_review" and indistinguishable from a real one.

    Every record written since review schema 1.1 carries ``segment_span``: the
    frames the reviewer was actually shown. When both sides carry frames this
    matches on overlap and ignores the numbers entirely. A review whose frames
    no longer correspond to any segment is DROPPED rather than guessed at, and
    said so in the returned notes.

    Records with no span -- written before 1.1, or ones whose original
    segmentation could not be recovered -- fall back to matching by number,
    which is all that has ever been available for them.

    AFTER A RE-CUT THE ANSWERS FOLLOW THEIR FRAMES (answer_survives_recut,
    the one place the rule is decided). When a re-cut set the current cuts (a
    current segment carries ``cuts_set_at``, recut_keys), an answer given
    before it is applied on the pellet that is the same presentation; any
    other is not applied, stays in the file as a record
    (restore_review_for_segments keeps it under ``unmatched_answers``), and
    its pellet is asked again (recut_voided_segments). Answers that stand are
    matched as below.

    A segment shorter than MIN_REAL_SEGMENT_FRAMES is treated as a segmenter
    artifact -- unless ``human_segmentation`` is set: a person who cut the video
    decided where its segments are, and their cuts are logged as made, however
    short: if a human segmented the video, that is what the algorithm logs,
    even when the range is short.

    Args:
        review_doc: a loaded causal review document
        current_segments: the segments of the CURRENT segmentation, each with
            start_frame / end_frame. When absent, behaviour is the old
            number-matching, so callers that have no segmentation still work.
        human_segmentation: the current segmentation was made by a person
            (``boundary_source == "human"`` in its segments file).
        voided: a list; when given, every record a re-cut voided is appended
            to it (for counting and the notes; after any re-cut an answer
            follows its frames and is placed only on the same presentation,
            otherwise it is kept on record and its pellet is asked with the
            answer shown).

    Returns:
        (mapping, notes) -- mapping is {current segment_num: review record};
        notes is a list of human-readable strings about anything that moved or
        was dropped, for logging.
    """
    notes = []
    records = [r for r in (review_doc or {}).get("segments", []) if isinstance(r, dict)]
    segment_records = list(records)

    by_num = {}
    for rec in records:
        sn = rec.get("segment_num")
        if sn is not None:
            by_num[int(sn)] = rec

    if not current_segments:
        return by_num, notes

    spans = {}
    for seg in current_segments:
        sn, sp = seg.get("segment_num"), _seg_span(seg)
        if sn is None or sp is None:
            continue
        if _too_short(sp, human_segmentation):
            notes.append(
                "current segment %s (frames %d-%d) is shorter than any real "
                "footage; excluded as a review-matching target"
                % (sn, sp[0], sp[1]))
            continue
        spans[int(sn)] = sp
    if not spans:
        return by_num, notes

    recut = _recut_for(review_doc, current_segments)
    aside_ids = set()
    if recut is not None and recut.by_frames:
        # After any re-cut an answer a save set aside earlier (UNMATCHED_ANSWERS_KEY) is considered again, by the same rule, against the cuts as they
        # are now: an answer set aside after one re-cut attaches again when a later one brings its stretch back (A -> B -> A). One a pellet's own newer answer
        # competes with is settled below as for any two answers for the same frames.
        aside_records = [r for r in (review_doc or {}).get(UNMATCHED_ANSWERS_KEY) or []
                         if isinstance(r, dict) and is_answered(r) and not any(r is k for k in segment_records)]
        aside_ids = {id(r) for r in aside_records}
        records = records + aside_records

    mapping = {}
    claimed = {}
    conflicted = {}

    def _set_aside(r):
        # After a re-cut an answer that is not applied is never
        # lost without a trace: it is counted with the voided ones, which stay
        # on record and whose pellet is asked again (recut_voided_segments).
        if voided is not None and recut is not None and recut.by_frames:
            voided.append(r)

    for rec in records:
        rspan = _span_of(rec)
        old_num = rec.get("segment_num")
        if _too_short(rspan, human_segmentation):
            notes.append(
                "segment %s review covers frames %d-%d, shorter than any real "
                "footage (a zero-length-segment artifact); dropped"
                % (old_num, rspan[0], rspan[1]))
            _set_aside(rec)          # after a re-cut: kept and asked, never lost
            continue
        verdict = recut_verdict(rec, review_doc, recut)
        if verdict not in RECUT_KEPT:
            notes.append(
                "segment %s answer (frames %s) was given before a re-cut set the "
                "current cuts (%s), %s; its frames are no current pellet -- "
                "kept, not applied, the pellet is asked again"
                % (old_num, "%d-%d" % rspan if rspan else "not recorded",
                   recut.at.isoformat(timespec="seconds"), verdict))
            if voided is not None:
                voided.append(rec)
            continue
        if rspan is None:
            # No frames recorded; the number is the only handle there is.
            if old_num is not None and int(old_num) in spans:
                mapping.setdefault(int(old_num), rec)
            continue

        # An answer whose causal reach lies wholly outside the frames it records
        # is about other footage: the review tool once put an old answer back on
        # the wrong segment and the next save stamped that segment's frames on
        # it (typically shifted by one segment). Applied, it would make a neighbouring segment's reach this
        # segment's causal reach. Not guessed at: dropped, and the segment goes
        # back to a person.
        cr = _decided_reach(rec)
        if _reach_outside(cr, rspan):
            notes.append(
                "segment %s review names causal reach %d-%d, outside the frames it "
                "records (%d-%d); not applied -- it is about other footage"
                % (old_num, cr[0], cr[1], rspan[0], rspan[1]))
            continue

        scored = []
        for sn, sspan in spans.items():
            ov = _overlap(rspan, sspan)
            if not ov:
                continue
            frac = ov / max(1, min(rspan[1] - rspan[0] + 1, sspan[1] - sspan[0] + 1))
            scored.append((frac, sn))
        scored.sort(reverse=True)
        best_frac, best_num = scored[0] if scored else (0.0, None)

        # A re-cut can split the reviewed stretch across two new segments, and
        # then "best" is a coin flip. Picking one silently is the same quiet
        # guess this matching exists to stop, so an ambiguous match is dropped.
        if len(scored) > 1 and (scored[0][0] - scored[1][0]) < MIN_MARGIN:
            notes.append(
                "segment %s review (frames %d-%d) splits across current segments "
                "%d and %d (%.0f%% vs %.0f%%); dropped rather than assigned to "
                "one of them"
                % (old_num, rspan[0], rspan[1], scored[0][1], scored[1][1],
                   scored[0][0] * 100, scored[1][0] * 100))
            _set_aside(rec)
            continue

        if best_num is None or best_frac < MIN_SPAN_OVERLAP:
            notes.append(
                "segment %s review (frames %d-%d) matches no current segment; "
                "dropped rather than applied to different footage"
                % (old_num, rspan[0], rspan[1]))
            _set_aside(rec)
            continue

        # An answer a save kept aside never competes with one the review holds in its segments: the newer work stands, the aside one stays on record.
        if id(rec) in aside_ids and best_num in mapping and id(mapping[best_num]) not in aside_ids:
            notes.append(
                "segment %s answer set aside earlier (frames %d-%d) stays aside: segment %d has an answer of its own"
                % (old_num, rspan[0], rspan[1], best_num))
            _set_aside(rec)
            continue

        # Two records for the SAME frames: the review tool must not restore a
        # saved answer by segment number, or after a re-cut it files an old
        # answer under the wrong number and the person's new answer for those
        # frames beside it. File order is not time order,
        # so "first wins" could apply the older answer -- or a left-blank
        # 'triaged' record over the person's real one. A decision beats a
        # placeholder or a blank; two decisions that agree are one; two that
        # DISAGREE are neither, and the segment goes back to a person.
        held = mapping.get(best_num)
        if held is not None and _span_of(held) == rspan:
            if not _is_decided(rec):
                continue
            if not _is_decided(held):
                mapping[best_num] = rec
                continue
            if _applied_call(held) != _applied_call(rec):
                conflicted[best_num] = (old_num, held.get("segment_num"), rspan)
            continue

        prev = claimed.get(best_num)
        if prev is not None and prev >= best_frac:
            notes.append(
                "segment %s review (frames %d-%d) overlaps current segment %d "
                "less than another review; dropped"
                % (old_num, rspan[0], rspan[1], best_num))
            _set_aside(rec)
            continue

        mapping[best_num] = rec
        claimed[best_num] = best_frac
        if old_num is not None and int(old_num) != best_num:
            notes.append(
                "review of segment %s now applies to segment %d "
                "(frames %d-%d, %.0f%% overlap) -- the segmentation changed"
                % (old_num, best_num, rspan[0], rspan[1], best_frac * 100))

    for sn, (a, b, rspan) in sorted(conflicted.items()):
        for r in records:
            if _span_of(r) == rspan and is_answered(r):
                _set_aside(r)
        mapping.pop(sn, None)
        notes.append(
            "segment %d: two answers for frames %d-%d disagree (saved as segments "
            "%s and %s); neither is applied -- a person must answer it again"
            % (sn, rspan[0], rspan[1], b, a))
    if recut is not None and recut.by_frames:
        # Two earlier answers in one new pellet. The same-presentation test
        # lets a merge through when the other old pellet was a sliver (less
        # than SAME_PRESENTATION_EDGE of the new one): the big old pellet's
        # answer is applied and the sliver's is set aside on that same pellet.
        # Asked nowhere, it was seen by no one (recut_voided_segments asks
        # only unanswered pellets). So: an earlier answer that is not applied,
        # on a pellet whose applied answer is also earlier and says something
        # else (another outcome or another causal reach), un-applies it --
        # neither stands until a person answers, both are shown. Answers that
        # agree leave it applied; recut_voided_segments still asks the pellet.
        # Not decided in code: whether an "untouched" sliver contradicts a
        # reach outside its frames -- a person is asked.
        applied = {id(r) for r in mapping.values()}
        for other in records:
            if id(other) in applied or not is_answered(other):
                continue
            ospan = _span_of(other)
            if ospan is None or not any(_overlap(ospan, sp) for sp in spans.values()):
                continue                                             # past every pellet: below
            if recut_verdict(other, review_doc, recut) == RECUT_AFTER:
                continue
            for sn in pellets_for(other, spans):
                held = mapping.get(sn)
                if (held is None or not is_answered(held) or _same_answer(held, other)
                        or recut_verdict(held, review_doc, recut) == RECUT_AFTER):
                    continue
                _set_aside(held)
                mapping.pop(sn, None)
                notes.append(
                    "segment %d: earlier answers about frames %d-%d and %s disagree; neither is "
                    "applied -- a person must answer it again"
                    % (sn, ospan[0], ospan[1], "%d-%d" % _span_of(held) if _span_of(held) else "?"))
        # An earlier answer, recheck or note whose frames lie wholly outside
        # every current pellet (the new cuts end before it, or skip it) belongs
        # to no pellet; it is put to a person on the nearest one (pellets_for).
        # When that pellet holds an answer given before the re-cut, the two are
        # treated as two answers landing on one pellet: neither is applied and
        # the pellet is asked, both shown. WHY: otherwise the nearest pellet
        # stayed answered, nobody was asked, and the earlier answer was seen by
        # no one. An answer given on the new cuts stands (the person has seen
        # both by then).
        pool = segment_records + [r for r in (review_doc or {}).get(UNMATCHED_ANSWERS_KEY) or [] if isinstance(r, dict)]
        for orphan in pool:
            # A note never un-applies an answer: an orphan note goes on the
            # nearest pellet's record instead (_note_pellet).
            if not (is_answered(orphan) or open_recheck(orphan)):
                continue
            ospan = _span_of(orphan)
            if ospan is None:
                continue
            named = _named_frames(orphan) if is_answered(orphan) else []
            if any(_overlap(ospan, sp) or any(_overlap(fr, sp) for fr in named) for sp in spans.values()):
                continue
            for sn in pellets_for(orphan, spans):
                held = mapping.get(sn)
                if held is None or held is orphan or recut_verdict(held, review_doc, recut) == RECUT_AFTER:
                    continue
                _set_aside(held)
                mapping.pop(sn, None)
                notes.append(
                    "segment %d: an earlier record about frames %d-%d, past every current pellet, "
                    "is put to a person on this nearest pellet; its own earlier answer is not "
                    "applied until a person answers it again" % (sn, ospan[0], ospan[1]))
    return mapping, notes


def _same_answer(a, b) -> bool:
    """Two answers say the same about a pellet: the same outcome and the same
    causal reach frames (a reach id is not compared: it is only valid in the
    reach file that gave it)."""
    return (((a or {}).get("human") or {}).get("outcome") == ((b or {}).get("human") or {}).get("outcome")
            and _decided_reach(a) == _decided_reach(b))


def open_recheck(rec) -> bool:
    """A pellet sent back with "are you sure?" (route_cli: ``answers.reviewed``
    False with ``answers.recheck``) that nobody has answered since."""
    answers = (rec or {}).get("answers") or {}
    return (isinstance(rec, dict) and not is_answered(rec)
            and isinstance(answers.get("recheck"), dict))


def note_only(rec) -> bool:
    """A record that is no answer and no recheck but holds a person's note."""
    return (isinstance(rec, dict) and not is_answered(rec) and not open_recheck(rec)
            and bool(str(rec.get("notes") or "").strip()))


def kept_for_a_person(rec) -> bool:
    """What a person said about a pellet that must never be lost: an answer, an
    open recheck (the answer it questions), or a note."""
    return is_answered(rec) or open_recheck(rec) or note_only(rec)


def _aside_key(rec) -> tuple:
    """Identity of a record kept aside (UNMATCHED_ANSWERS_KEY), for keeping
    each once: its frames and the call it makes; for a recheck also when it
    was asked, for a note its text (two notes on the same frames are two)."""
    rec = rec or {}
    kind: Any = "answer"
    if open_recheck(rec):
        kind = ["recheck", str(((rec.get("answers") or {}).get("recheck") or {}).get("asked_at"))]
    elif note_only(rec):
        kind = ["note", str(rec.get("notes") or "").strip()]
    return (json.dumps(rec.get("segment_span"), sort_keys=True, default=str),
            json.dumps(_applied_call(rec), sort_keys=True, default=str),
            json.dumps(kind, default=str))


def pellets_for(rec, spans) -> set:
    """The current pellets an earlier record is put to a person on, given
    ``spans`` ``{segment_num: (first, last)}``: the ones its recorded frames
    overlap most, and every one a frame it names lies in; else -- its frames
    lie wholly outside every current pellet, e.g. past the end of the new
    cuts -- the nearest. A record with no frames: the pellet with its number,
    else the nearest number. Empty only when there are no pellets. WHY the
    nearest: an earlier answer with no pellet over its frames was kept but
    asked nowhere and shown nowhere -- a person never saw it again."""
    if not spans:
        return set()
    rspan = _span_of(rec or {})
    if rspan is None:
        try:
            num = int((rec or {}).get("segment_num"))
        except (TypeError, ValueError):
            return {min(spans)}
        if num in spans:
            return {num}
        return {min(spans, key=lambda sn: (abs(sn - num), sn))}
    scored = [(_overlap(rspan, sp), sn) for sn, sp in spans.items()]
    best = max((ov for ov, _ in scored), default=0)
    # Every pellet holding a frame the answer names (its causal reach, an
    # interaction frame, an ignore window) is asked too. WHY: the pellet
    # holding the causal reach is the one the answer is about; asking only the
    # one with most of its frames let that pellet take the algorithm's call
    # unasked.
    named = _named_frames(rec) if is_answered(rec) else []
    hit = {sn for sn, sp in spans.items() if any(_overlap(fr, sp) for fr in named)}
    if best:
        return {sn for ov, sn in scored if ov == best} | hit
    if hit:
        return hit

    def gap(sp):
        return max(sp[0] - rspan[1], rspan[0] - sp[1], 0)

    near = min(gap(sp) for sp in spans.values())
    return {sn for sn, sp in spans.items() if gap(sp) == near}


def recut_voided_segments(review_doc, current_segments=None,
                          human_segmentation: bool = False) -> set:
    """CURRENT segment numbers a re-cut sends back to be ASKED AGAIN: each
    pellet holding (by its frames, pellets_for) a person's answer, open
    recheck or note given before the re-cut that no reader applies -- it is
    not the same presentation on the new cuts (answer_survives_recut), was
    kept aside by a save (``unmatched_answers``), or landed in a pellet that
    holds another earlier answer (_earlier_other) -- and that nobody has
    answered on the new cuts. The rule holds for every re-cut (recut_of).
    WHY: an answer is tied to frames, not to the cuts; one that cannot be
    placed is put in front of a person with its words shown, never left
    unused. Empty when no re-cut set the current cuts, or there is none."""
    if not current_segments:
        return set()
    voided: list = []
    recut_now = _recut_for(review_doc, current_segments)
    # After a re-cut an answer that is not the same presentation on the new
    # cuts is kept on record (it stays in the file) and its pellet is ASKED
    # AGAIN. (recut_of always sets by_frames; kept as the switch it reads.)
    by_frames = bool(recut_now is not None and recut_now.by_frames)
    mapping, _ = index_review_by_segment(review_doc, current_segments,
                                         human_segmentation=human_segmentation,
                                         voided=voided if by_frames else None)
    aside = [r for r in (review_doc or {}).get("unmatched_answers") or []
             if isinstance(r, dict)]
    if aside:
        # The aside answers given before the re-cut that no pellet took (the
        # index considers them again by their frames): their pellet is asked.
        # One given after the re-cut was never applied and is not asked
        # about here.
        aside_doc = {"segments": aside, "reviewed_at": (review_doc or {}).get("reviewed_at")}
        recut = _recut_for(review_doc, current_segments)
        if recut is not None:
            asked = ({RECUT_UNCHANGED, RECUT_FRAMES, RECUT_MOVED} if recut.by_frames
                     else {RECUT_UNCHANGED})
            taken = {id(r) for r in mapping.values()}
            # After a re-cut an open recheck or a note kept aside
            # is put to a person too, whenever it was saved: it was set aside
            # because no current pellet holds its frames.
            voided.extend(r for r in aside
                          if id(r) not in taken
                          and (recut_verdict(r, aside_doc, recut) in asked
                               or (recut.by_frames and (open_recheck(r) or note_only(r)))))
    if not voided:
        return set()
    answered = {int(sn) for sn, rec in mapping.items() if is_answered(rec)}
    spans = {}
    for seg in current_segments:
        sn, sp = seg.get("segment_num"), _seg_span(seg)
        if sn is not None and sp is not None and not _too_short(sp, human_segmentation):
            spans[int(sn)] = sp
    out = set()
    for rec in voided:
        if not (is_answered(rec) or (by_frames and (open_recheck(rec) or note_only(rec)))):
            continue
        # The pellet its frames overlap most; with none over its frames (the
        # new cuts end before them), the nearest (pellets_for).
        for sn in pellets_for(rec, spans):
            held = mapping.get(sn)
            if sn in answered and not (by_frames and is_answered(rec) and _earlier_other(held, rec, review_doc, recut_now)):
                continue
            out.add(sn)
    return out


def _earlier_other(held, rec, review_doc, recut) -> bool:
    """recut_voided_segments, after a re-cut: the pellet's applied
    answer ``held`` was itself given before the re-cut and is not a copy of
    the set-aside answer ``rec``. Then the pellet is asked although it is
    answered: an earlier answer landed on it that is not the one applied
    (two old pellets in one new one), and a person must see both. WHY: asking
    only unanswered pellets left such an answer kept but asked nowhere. An
    answer given on the new cuts settles it.

    Nor is the pellet asked when ``held`` sits on exactly the pellet's current
    frames and says what ``rec`` says: a person answered these very frames,
    and the answer kept aside (an older copy of it on the stretch as an
    earlier re-cut had it, a few frames off) adds nothing a person has yet to
    see. WHY: a later save of the same cuts makes that answer "given before
    the re-cut"; comparing the two answers' frames alone then asked a pellet
    a person had answered on its own frames, and the video waited in triage
    for the same answer once more. Two answers that differ are never settled
    here (index_review_by_segment applies neither)."""
    if held is None or recut is None:
        return False
    if recut_verdict(held, review_doc, recut) == RECUT_AFTER:
        return False
    if not _same_answer(held, rec):
        return True
    span = _span_of(held)
    return not (span == _span_of(rec) or (span is not None and span in recut.current))


def recut_answer_fates(review_doc, current_segments=None, human_segmentation: bool = False) -> Dict[str, list]:
    """Where every earlier answer of a review ends on the current cuts: ``{"attached": [...],
    "kept": [...]}``, each a list of the review's own answer records.

    ``attached``: applied to a current pellet (index_review_by_segment).
    ``kept``: applied nowhere -- it stays on record in the review file as a
    previous answer, and its pellet is asked again (recut_voided_segments) unless
    the pellet has been answered since.
    An answered record is in exactly one of the two, so ``len(attached) +
    len(kept)`` is the number of answers the review holds (its segments' and the
    ones it keeps aside): nothing is dropped without being counted."""
    mapping, _ = index_review_by_segment(review_doc, current_segments,
                                         human_segmentation=human_segmentation)
    taken = {id(r) for r in mapping.values()}
    out: Dict[str, list] = {"attached": [], "kept": []}
    for rec in _all_answered(review_doc):
        out["attached" if id(rec) in taken else "kept"].append(rec)
    return out


# ---------------------------------------------------------------------------
# An earlier answer a re-cut could not place, in words
# ---------------------------------------------------------------------------
# After any re-cut an answer whose frames no longer fall in one stretch of the
# new cuts is not applied: it stays on record and its pellet is asked again
# (recut_voided_segments). The person asked again sees that earlier answer in
# words on the pellet its frames touch, so nothing the earlier reviewer saw is
# lost to them (docs/REVIEW_TOOLS.md).

_OUTCOME_WORDS = {
    "retrieved": "retrieved",
    "displaced_sa": "displaced (in the scoring area)",
    "displaced_outside": "displaced (outside the scoring area)",
    "untouched": "untouched",
    "abnormal_exception": "a non-reach event (no causal reach)",
}


def earlier_answer_words(rec) -> str:
    """One earlier answer in words for the person asked again: the frames it was
    given on, the outcome, the causal reach's frames, the ignore windows, and
    the reviewer's note, as saved. An open recheck is described by the answer
    it questions; a note-only record by its note. Never raises."""
    rec = rec or {}
    if note_only(rec):
        span = _span_of(rec)
        who = rec.get("reviewer") or ""
        return 'Earlier note (%s%s): "%s"' % (("frames %d-%d" % span) if span else "frames not recorded",
                                             ", " + str(who) if who else "", str(rec.get("notes")).strip())
    if open_recheck(rec):
        prev = ((rec.get("answers") or {}).get("recheck") or {}).get("previous") or {}
        base = dict(rec, human=prev.get("human") or rec.get("human") or {},
                    answers={k: v for k, v in (prev.get("answers") or {}).items() if k != "reviewed"},
                    reviewer=prev.get("reviewer") or rec.get("reviewer"))
        return earlier_answer_words(base).replace("Earlier answer (", "Earlier answer, sent back to be checked again (", 1)
    human = rec.get("human") or {}
    answers = rec.get("answers") or {}
    span = _span_of(rec)
    head = ("frames %d-%d" % span) if span else "frames not recorded"
    if answers.get("is_boundary"):
        body = "a boundary record"
    else:
        ho = human.get("outcome")
        body = _OUTCOME_WORDS.get(ho, str(ho).replace("_", " ") if ho else "no outcome")
    reach = _decided_reach(rec)
    if reach:
        body += ", causal reach frames %d-%d" % reach
    for w in answers.get("abnormal_ranges") or []:
        if isinstance(w, dict) and w.get("start_frame") is not None and w.get("end_frame") is not None:
            body += ", ignore window frames %s-%s" % (w["start_frame"], w["end_frame"])
    note = str(rec.get("notes") or "").strip()
    if note:
        body += '; note: "%s"' % note
    who = rec.get("reviewer") or ""
    return "Earlier answer (%s%s): %s" % (head, ", " + str(who) if who else "", body)


def earlier_answers_on(span, unmatched, seg_doc, current_spans=None, review_doc=None) -> List[str]:
    """The words (earlier_answer_words) of every earlier answer, open recheck
    or note that is on record but not applied (``unmatched``:
    restore_review_for_segments' second value) and whose frames touch the
    current pellet ``span`` (first, last): its recorded frames overlap it, or
    a frame it names (causal reach, interaction frame, ignore window) lies in
    it -- or, given ``current_spans`` (every current pellet's (first, last)),
    one whose frames touch no current pellet at all, on the pellet nearest
    them (pellets_for: the one it is asked on). Empty unless a re-cut set the
    current cuts (recut_keys: CUTS_SET_AT_KEY); after every re-cut the answers
    follow their frames. ``review_doc`` decides nothing (kept for callers).
    Never raises."""
    try:
        if not span or not recut_keys(seg_doc).get(CUTS_SET_AT_KEY):
            return []
        span = (int(span[0]), int(span[1]))
        spans = {}
        for i, sp in enumerate(current_spans or []):
            try:
                spans[i] = (int(sp[0]), int(sp[1]))
            except (TypeError, ValueError, IndexError):
                continue
        out = []
        for rec in unmatched or []:
            if not isinstance(rec, dict) or not kept_for_a_person(rec):
                continue
            own = _span_of(rec)
            named = _named_frames(rec)
            touches = (own is not None and _overlap(own, span)) or any(_overlap(fr, span) for fr in named)
            if not touches and spans and own is not None and not any(
                    _overlap(own, sp) or any(_overlap(fr, sp) for fr in named) for sp in spans.values()):
                touches = any(spans[i] == span for i in pellets_for(rec, spans))
            if touches:
                words = earlier_answer_words(rec)
                if words not in out:
                    out.append(words)
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# An answer whose causal reach lies outside its pellet: the cuts are in doubt
# ---------------------------------------------------------------------------

def reach_outside_answers(review_doc, current_segments=None,
                          human_segmentation: bool = False,
                          person_cut_at=None) -> Dict[int, str]:
    """``{current segment number: words}`` for every person's answer that
    names a causal reach lying wholly outside the frames of the pellet it was
    given for, as the video is cut NOW -- and that nothing has settled since.
    Empty when there is none, or without ``current_segments``.

    WHY: such an answer does not make sense on these cuts. The matching drops
    it (index_review_by_segment: "it is about other footage"), so on its own
    it was lost without a word and its pellet stayed open -- the video waited
    in triage for an answer the window refuses, or the results refused it
    later. The rule: if it doesn't make sense, put it in
    front of the reviewer again. A reach a person saw touch the pellet, outside
    that pellet's frames, means the cuts are wrong (a pellet presented before
    the first cut, a cut placed on the wrong side of the touch, cuts the window
    showed were not the ones it answered against). So the video goes to
    re-segmentation (deep review), which also makes every later step, triage
    included, run again on the corrected cuts.

    Counted: an ANSWER (is_answered) about a touched outcome whose causal reach
    (frames) lies wholly outside its own recorded frames (``segment_span``),
    read from the review's statements and its ``unmatched_answers`` (where
    every copy's dropped answers are carried, merge_review_copies).
    Not counted:
      * an answer the re-cut rule cannot place (answer_survives_recut): it is
        applied nowhere and its pellet is asked again (recut_voided_segments);
      * an answer given before a PERSON last set or confirmed the cuts
        (``person_cut_at``, the segments file's ``corrected_at``): that person
        had the last word on the cuts. Without this a video re-cut in
        re-segmentation could be sent back there for ever;
      * an answer whose frames match no current pellet;
      * an answer a newer statement about the same current pellet replaced.
    The pellet it is about is the current pellet its frames overlap most."""
    if not current_segments:
        return {}
    spans = {}
    for seg in current_segments:
        sn, sp = (seg or {}).get("segment_num"), _seg_span(seg or {})
        if sn is not None and sp is not None and not _too_short(sp, human_segmentation):
            spans[int(sn)] = sp
    if not spans:
        return {}
    doc = review_doc or {}
    recut = recut_of(current_segments)
    cut_at = _when(person_cut_at) if person_cut_at else None
    mapping, _ = index_review_by_segment(doc, current_segments,
                                         human_segmentation=human_segmentation)
    records = [r for r in list(doc.get("segments") or []) + list(doc.get(UNMATCHED_ANSWERS_KEY) or [])
               if isinstance(r, dict)]
    out: Dict[int, str] = {}
    for rec in records:
        if not is_answered(rec):
            continue
        span, reach = _span_of(rec), _decided_reach(rec)
        if span is None or not _reach_outside(reach, span):
            continue
        if recut_verdict(rec, doc, recut) not in RECUT_KEPT:
            continue
        when = _when(segment_reviewer(rec, doc)[1])
        if cut_at is not None and (when is None or when < cut_at):
            continue
        scored = sorted(((_overlap(span, sp), sn) for sn, sp in spans.items()
                         if _overlap(span, sp)), reverse=True)
        if not scored:
            continue
        sn = scored[0][1]
        held = mapping.get(sn)
        if held is not None and held is not rec and is_answered(held):
            held_when = _when(segment_reviewer(held, doc)[1])
            if held_when is not None and (when is None or held_when > when):
                continue
        a, b = spans[sn]
        out.setdefault(sn, "segment %d: reach %d-%d, segment frames %d-%d"
                       % (sn, reach[0], reach[1], a, b))
    return out


def reach_outside_reason(found: Dict[int, str]) -> str:
    """The routing reason for reach_outside_answers' findings. Starts with
    "segmentation:", so the re-segmentation tools release the video once a
    person saves (or confirms) its cuts (release_cli._names_segmentation)."""
    return ("segmentation: a reviewer's answer names a causal reach outside its "
            "pellet's frames as the video is cut now (%s); the cuts must be set or "
            "confirmed in manual segmentation"
            % "; ".join(found[k] for k in sorted(found)))


# ---------------------------------------------------------------------------
# Ground truth matched to the CURRENT cuts by frames
# ---------------------------------------------------------------------------

def gt_segments(gt) -> List[Dict[str, Any]]:
    """The segments a ground-truth file was made on, ``[{segment_num,
    start_frame, end_frame}]``, from its own ``segmentation.boundaries``
    (pellet_span, the rule every other reader uses). Empty when the file records no usable
    boundaries.

    Each boundary is placed by its own ``index`` (0 = the first cut), not by
    its position in the list: segment N exists only when the boundaries with
    index N-1 and N are both in the file. WHY: "Save as Ground Truth" writes
    only the boundaries a person determined, so a file can hold cuts 3, 4 and
    9; numbered by position they made "segment 1" of cuts 3-4 and "segment 2"
    of cuts 4-9, and the outcomes of pellets 1 and 2 were matched to the
    footage of pellets 4 and 5-9. A segment whose two cuts are not both in
    the file has no frames here; its outcome then falls back to its number
    (index_gt_outcomes_by_segment). A file whose boundaries carry no index
    (an older format) is numbered by position, as before."""
    bounds = ((gt or {}).get("segmentation") or {}).get("boundaries") or []
    by_index = {}
    for b in bounds:
        if not isinstance(b, dict) or b.get("index") is None or b.get("frame") is None:
            return segments_from_segmentation((gt or {}).get("segmentation") or {})
        try:
            by_index[int(b["index"])] = int(b["frame"])
        except (TypeError, ValueError):
            return []
    out = []
    for i in sorted(by_index):
        if i + 1 in by_index:
            start, end = pellet_span(by_index, i)
            out.append({"segment_num": i + 1, "start_frame": start, "end_frame": end})
    return out


def index_gt_outcomes_by_segment(gt, current_segments=None,
                                 human_segmentation: bool = False):
    """Map each CURRENT segment number to the ground-truth outcome entry about
    its frames. Returns ``(mapping, notes)``.

    WHY by frames: ground truth was applied by segment NUMBER, while every
    review answer is matched by the frames it was given for
    (index_review_by_segment). After a re-cut renumbers the segments, the
    ground truth's "segment 7" is other footage than today's segment 7, and
    its outcome would be stamped on a pellet nobody judged. Each outcome entry
    takes the frames of its segment in the ground truth's OWN segmentation and
    goes through the same matching as a review answer: an entry whose frames
    match no current segment, or split across two, is dropped and said so.
    A file without its own segmentation, or a call without
    ``current_segments``, falls back to the number -- the only handle there is.
    """
    spans = {s["segment_num"]: s for s in gt_segments(gt)}
    records = []
    for seg in (((gt or {}).get("outcomes") or {}).get("segments") or []):
        sn = seg.get("segment_num") if isinstance(seg, dict) else None
        if sn is None:
            continue
        own = spans.get(int(sn))
        records.append({
            "segment_num": int(sn),
            "segment_span": ({"start": own["start_frame"], "end": own["end_frame"]}
                             if own else None),
            "human": {"outcome": seg.get("outcome")},
            "answers": {},
            # When the person determined it, for the re-cut rule
            # (answer_survives_recut): ground truth made AFTER a re-cut set
            # the current cuts is an answer about those cuts and stands;
            # without a time it counts as given before, as any answer does.
            "reviewed_at": seg.get("determined_at") or (gt or {}).get("last_modified_at"),
            "_gt": seg,
        })
    mapping, notes = index_review_by_segment(
        {"segments": records}, current_segments if spans else None,
        human_segmentation=human_segmentation)
    return {int(sn): rec["_gt"] for sn, rec in mapping.items()}, \
        ["ground truth " + n for n in notes]


# Outcomes that are not a decision: the algorithm's own "triaged", an older
# tool's "uncertain", and none at all.
UNDECIDED_OUTCOMES = (None, "triaged", "uncertain")


def gt_outcome_is_answer(seg) -> bool:
    """True when a ground-truth outcome entry is a person's DECIDED answer.

    Two conditions: the entry is not marked ``determined: False``, and its
    outcome is a decision (not in UNDECIDED_OUTCOMES). A ground-truth file can
    hold an outcome a person marked determined whose value is "uncertain": the
    person looked and could not tell. That is no answer to the question "what
    happened to this pellet", so it does not outrank a lower layer's answer.

    WHY one definition: human answers are taken by precedence --
    ground truth > deep review > triage, the highest that GAVE AN ANSWER wins,
    and a video is never held over the disagreement. The review gate counted a
    determined "uncertain" as settled while the kinematics applied it as the
    pellet's outcome, so the gate passed a video whose features then said
    "uncertain" and the archive step refused to file it (it does not file an
    undecided pellet). Every reader of ground-truth outcomes -- the gate and
    release check (triage_status.gt_resolved_segments), the kinematics
    (truth_resolver), the triage lift (triage.gt_resolve) -- asks here, so
    they cannot disagree again."""
    if not isinstance(seg, dict):
        return False
    if seg.get("determined") is False:
        return False
    return seg.get("outcome") not in UNDECIDED_OUTCOMES


def is_answered(rec) -> bool:
    """True when a saved review record is a person's ANSWER for its segment.

    Not answered: a record marked ``reviewed: False`` (a segment the reviewer
    never reached), and a pellet record whose outcome is still undecided. The
    review window saves a pellet whose outcome question was left on
    "-- select outcome --" with the algorithm's "triaged" still in it; that
    must not count as an answer, or a video with a pellet nobody
    decided left triage and was FILED (reaching the exports as
    "Undetermined"). A
    boundary record carries no pellet and needs no outcome.

    The ONE definition: every check of whether a person answered a segment --
    the release from triage, the review gate, the hand-score check, routing,
    restoring answers in the review window -- comes here."""
    rec = rec or {}
    answers = rec.get("answers") or {}
    if answers.get("reviewed") is False:
        return False
    if answers.get("is_boundary"):
        return True
    return (rec.get("human") or {}).get("outcome") not in UNDECIDED_OUTCOMES


_is_answered = is_answered


def _decided_reach(rec):
    """(start, end) of a decided touched outcome's causal reach, else None."""
    human = (rec or {}).get("human") or {}
    hc = human.get("causal_reach")
    if (not _is_answered(rec) or human.get("outcome") not in _TOUCHED_OUTCOMES
            or not isinstance(hc, dict)):
        return None
    try:
        start = int(hc["start"])
        return start, int(hc.get("end", start))
    except (KeyError, TypeError, ValueError):
        return None


def _is_decided(rec) -> bool:
    """Answered AND carrying an outcome: a reviewer who leaves an element open
    saves it as 'triaged', which is not a decision about the footage."""
    ho = ((rec or {}).get("human") or {}).get("outcome")
    return _is_answered(rec) and ho not in (None, "triaged")


def _applied_call(rec):
    """What apply_review_overrides would take from a record -- the parts two
    answers must share to be the same answer."""
    human = (rec or {}).get("human") or {}
    ho = human.get("outcome")
    hc = human.get("causal_reach") or {}
    reach = None
    if ho in _TOUCHED_OUTCOMES and isinstance(hc, dict):
        reach = (hc.get("reach_id"), hc.get("start"), hc.get("end"))
    ranges = ((rec or {}).get("answers") or {}).get("abnormal_ranges") or []
    return (ho, reach, json.dumps(ranges, sort_keys=True, default=str))


# Earlier answers whose frames match no current segment. A re-cut must never
# delete what a person decided, and applying them to other footage would be
# worse, so they ride along in the file under this key and nothing applies them.
UNMATCHED_ANSWERS_KEY = "unmatched_answers"


def restore_review_for_segments(review_doc, current_segments,
                                human_segmentation: bool = False):
    """What the review tool restores when it reopens a video.

    Returns ``(restored, unmatched, notes)``: ``restored`` maps each CURRENT
    segment number to the saved answer whose frames it covers (renumbered to
    the current number, frames kept as reviewed); ``unmatched`` holds answered
    records that match no current segment, plus any carried from before.

    WHY by frames: the tool restored by segment number. After a re-cut, an
    answer about other footage sat on today's segment N, the tool counted N as
    done and never showed it, while the release check -- which matches by
    frames -- counted N unanswered and kept the video held: a video nobody
    could finish. Both now use index_review_by_segment.
    """
    mapping, notes = index_review_by_segment(
        review_doc, current_segments, human_segmentation=human_segmentation)
    restored = {}
    for sn, rec in mapping.items():
        if not _is_answered(rec):
            continue
        r = dict(rec)
        r["segment_num"] = int(sn)
        restored[int(sn)] = r
    used = {id(r) for r in mapping.values()}
    records = [r for r in (review_doc or {}).get("segments", []) if isinstance(r, dict)]
    taken = [r for r in records if id(r) in used]
    unmatched = []
    for r in records:
        if id(r) in used or not _is_answered(r):
            continue
        # An exact copy of an answer that was restored adds nothing.
        if any(_span_of(r) == _span_of(k) and _applied_call(r) == _applied_call(k)
               for k in taken):
            continue
        unmatched.append(r)
    unmatched.extend(r for r in (review_doc or {}).get(UNMATCHED_ANSWERS_KEY) or [] if id(r) not in used)
    return restored, unmatched, notes


# ---------------------------------------------------------------------------
# Several copies of one review: the newest statement per pellet
# ---------------------------------------------------------------------------
# A video's review exists in more than one place: the durable copy, the copy
# in the bundle being reviewed, a copy beside the video. They can differ: a
# copy can be older (written before a later save elsewhere), and a recheck
# ("are you sure?") reopens a pellet in one copy only. The review window used
# to read the FIRST copy that had any records and never the durable one, and
# a save wrote only what the window held over every copy. When the window
# opened a bundle without a working copy, the reviewer answered what was open
# and the save overwrote the durable copy's earlier answers with "not
# reviewed" placeholders: answers a person gave were gone from every live
# copy. So both the window and the save now read every copy and, for each
# current segment, take the NEWEST statement a person made about its frames.

def _when(value) -> Optional[datetime]:
    """An ISO time as a comparable local time, or None when unreadable."""
    try:
        t = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if t.tzinfo is not None:
        t = t.astimezone().replace(tzinfo=None)
    return t


def _statement(rec, doc) -> Optional[tuple]:
    """("answer" | "recheck", when) for a record that is a person's statement
    about its pellet, else None. An answer (is_answered) was given at its own
    ``reviewed_at`` (the file's for records saved before records carried one).
    A recheck -- a pellet sent back with "are you sure?" -- is a statement too:
    it reopened an answer at ``answers.recheck.asked_at``. A placeholder or a
    pellet left undecided says nothing and never replaces an answer."""
    if is_answered(rec):
        return "answer", _when(segment_reviewer(rec, doc)[1])
    recheck = ((rec or {}).get("answers") or {}).get("recheck")
    if isinstance(recheck, dict):
        return "recheck", _when(recheck.get("asked_at"))
    return None


def _with_own_reviewer(rec, doc) -> Dict[str, Any]:
    """A copy of ``rec`` carrying its own reviewer and time, so they survive
    being moved out of the file that held them at file level."""
    out = dict(rec)
    if is_answered(rec):
        who, when = segment_reviewer(rec, doc)
        if who and not out.get("reviewer"):
            out["reviewer"] = who
        if when and not out.get("reviewed_at"):
            out["reviewed_at"] = when
    return out


def newest_statements(docs, current_segments=None, human_segmentation: bool = False):
    """For each CURRENT segment, the newest statement a person made about its
    frames in ANY of ``docs`` (several copies of one video's review).

    Returns ``(chosen, unmatched, notes)``: ``chosen`` maps a current segment
    number to the newest answer or recheck matched to it by frames
    (index_review_by_segment, the one matching rule); ``unmatched`` holds the
    answers that match no current segment, from every copy, each once, plus
    every copy's carried ``unmatched_answers``. A newer answer replaces an
    older one, a newer recheck reopens an older answer, a newer answer ends an
    older recheck. Placeholders and undecided records are never chosen: they
    say nothing, so they can never replace an answer. On equal times the copy
    earlier in ``docs`` wins; a time that cannot be read counts as oldest.

    ``docs`` without ``current_segments`` match by segment number."""
    best: Dict[int, tuple] = {}
    unmatched: List[Dict[str, Any]] = []
    notes: List[str] = []
    seen_unmatched = set()

    def keep_unmatched(rec):
        key = _aside_key(rec)
        if key not in seen_unmatched:
            seen_unmatched.add(key)
            unmatched.append(rec)

    for rank, doc in enumerate(d for d in (docs or []) if isinstance(d, dict)):
        stated = [r for r in doc.get("segments") or []
                  if isinstance(r, dict) and _statement(r, doc) is not None]
        # The copy's own fields go with its statements. WHY: a record saved
        # before records carried their own time has only the file's
        # "reviewed_at", and the re-cut rule reads it from here
        # (recut_verdict). Matched as {"segments": stated} alone, every such
        # answer had no time, counted as given before the latest re-cut, and
        # was voided -- answers given AFTER the re-cut were lost.
        stated_doc = {k: v for k, v in doc.items()
                      if k not in ("segments", UNMATCHED_ANSWERS_KEY)}
        stated_doc["segments"] = stated
        mapping, n = index_review_by_segment(
            stated_doc, current_segments, human_segmentation=human_segmentation)
        notes.extend(n)
        used = set()
        for sn, rec in mapping.items():
            used.add(id(rec))
            kind, when = _statement(rec, doc)
            order = (when or datetime.min, -rank)
            held = best.get(int(sn))
            if held is None or order > held[0]:
                best[int(sn)] = (order, _with_own_reviewer(rec, doc))
        for rec in stated:
            # An open recheck that matches no current pellet is kept aside like
            # an answer: it holds the answer it questions (recheck.previous).
            if id(rec) not in used and (is_answered(rec) or open_recheck(rec)):
                keep_unmatched(_with_own_reviewer(rec, doc))
        # A note no current pellet holds is kept aside too (one that a
        # pellet holds is put back on that pellet's record by the save,
        # _attach_notes). WHY: a note is no statement, so it was never chosen
        # and a save dropped it once its pellet moved.
        for rec in _note_records(doc):
            if _note_pellet(rec, stated_doc, current_segments, human_segmentation) is None:
                keep_unmatched(rec)
        for rec in doc.get(UNMATCHED_ANSWERS_KEY) or []:
            if isinstance(rec, dict) and not note_only(rec):     # notes: _note_records, above
                keep_unmatched(rec)
    chosen = {sn: rec for sn, (_, rec) in best.items()}
    # An answer that lost to a newer statement about the same frames in one
    # copy can be "unmatched" in another copy only by accident of numbering;
    # drop any unmatched answer or recheck that IS a chosen record.
    def _key2(r):
        return (json.dumps(r.get("segment_span"), sort_keys=True, default=str),
                json.dumps(_applied_call(r), sort_keys=True, default=str))
    chosen_keys = {_key2(r) for r in chosen.values()}
    unmatched = [r for r in unmatched if note_only(r) or _key2(r) not in chosen_keys]
    return chosen, unmatched, notes


def _note_records(doc) -> List[Dict[str, Any]]:
    """Every note a person left in one copy of a review that is not part of an
    answer or recheck: each note-only record (note_only), and each note a save
    put back on a pellet's record (``earlier_notes``), as a note-only record
    with the frames it was given on; and each note a save kept aside
    (UNMATCHED_ANSWERS_KEY), so that one a later re-cut gives a pellet again
    goes back on that pellet."""
    out = []
    for rec in (doc or {}).get(UNMATCHED_ANSWERS_KEY) or []:
        if note_only(rec):
            out.append(rec)
    for rec in (doc or {}).get("segments") or []:
        if not isinstance(rec, dict):
            continue
        if note_only(rec):
            out.append(_with_own_reviewer(rec, doc))
        for e in rec.get(EARLIER_NOTES_KEY) or []:
            if isinstance(e, dict) and str(e.get("notes") or "").strip():
                out.append({"segment_num": rec.get("segment_num"),
                            "segment_span": e.get("segment_span") or rec.get("segment_span"),
                            "human": {"outcome": None}, "answers": {"reviewed": False},
                            "notes": str(e["notes"]).strip(),
                            "reviewer": e.get("reviewer"), "reviewed_at": e.get("reviewed_at")})
    return out


def _note_pellet(rec, doc, current_segments, human_segmentation) -> Optional[int]:
    """The current pellet a note belongs on, by the same matching as an
    answer (index_review_by_segment); a note whose frames lie wholly outside
    every current pellet (the cuts end before it), the nearest pellet
    (pellets_for), where it is kept on that pellet's record without touching
    its answer. None when no pellet holds it (it is kept aside)."""
    one = {k: v for k, v in (doc or {}).items() if k not in ("segments", UNMATCHED_ANSWERS_KEY)}
    one["segments"] = [rec]
    mapping, _ = index_review_by_segment(one, current_segments, human_segmentation=human_segmentation)
    for sn, r in mapping.items():
        if r is rec:
            return int(sn)
    span = _span_of(rec)
    spans = {}
    for seg in current_segments or []:
        sn, sp = (seg or {}).get("segment_num"), _seg_span(seg or {})
        if sn is not None and sp is not None:
            spans[int(sn)] = sp
    if span is not None and spans and not any(_overlap(span, sp) for sp in spans.values()):
        return min(pellets_for(rec, spans))
    return None


# Notes a save put back on a pellet's record: a note left on the pellet
# before its cuts moved, kept with the frames it was given on.
EARLIER_NOTES_KEY = "earlier_notes"


def _cleared_by_a_person(target, note_rec) -> bool:
    """Did a person clear this note? ``target`` (the record now held for the
    pellet) is about exactly the note's frames, is a person's own record with
    no answer (the note's own kind: a pellet left open with a note, never a
    placeholder the window writes for a pellet nobody touched), is no older
    than the note (a record of this save has no time yet), and its note is
    empty. Only then: a note the person never saw on screen is never treated
    as cleared."""
    if not isinstance(target, dict) or is_answered(target):
        return False
    if ((target.get("answers") or {}).get("reviewed")) is False:
        return False
    if _span_of(target) is None or _span_of(target) != _span_of(note_rec):
        return False
    if str(target.get("notes") or "").strip():
        return False
    mine, theirs = _when(target.get("reviewed_at")), _when(note_rec.get("reviewed_at"))
    return mine is None or theirs is None or mine >= theirs


def _attach_notes(segs, docs, current_segments, human_segmentation=True) -> None:
    """Put every note an earlier copy holds (_note_records) back, in place, on
    the record in ``segs`` of the current pellet it belongs on (_note_pellet),
    under EARLIER_NOTES_KEY, unless that record already carries it. A note no
    current pellet holds is kept aside by newest_statements."""
    by_num = {int(r["segment_num"]): i for i, r in enumerate(segs)
              if isinstance(r, dict) and r.get("segment_num") is not None}
    for doc in docs or []:
        if not isinstance(doc, dict):
            continue
        for rec in _note_records(doc):
            sn = _note_pellet(rec, doc, current_segments, human_segmentation)
            if sn is None or sn not in by_num:
                continue
            i = by_num[sn]
            target = dict(segs[i])
            text = str(rec.get("notes") or "").strip()
            # A note the person cleared stays cleared: the record for these
            # same frames is the person's own newer word on the pellet (no
            # placeholder) that no longer holds the note.
            if _cleared_by_a_person(target, rec):
                continue
            have = [str(target.get("notes") or "").strip()] + [
                str((e or {}).get("notes") or "").strip() for e in target.get(EARLIER_NOTES_KEY) or []]
            if text in have:
                continue
            target[EARLIER_NOTES_KEY] = list(target.get(EARLIER_NOTES_KEY) or []) + [
                {"notes": text, "segment_span": rec.get("segment_span"),
                 "reviewer": rec.get("reviewer"), "reviewed_at": rec.get("reviewed_at")}]
            segs[i] = target


def merge_review_copies(docs, current_segments=None, human_segmentation: bool = False):
    """One review document built from several copies of the same video's
    review (newest_statements says which record wins). Returns
    ``(doc, notes)``; ``doc`` is None when no copy was given. The result
    holds only statements (answers and rechecks) and the carried unmatched
    answers -- what restoring, releasing and counting need."""
    docs = [d for d in (docs or []) if isinstance(d, dict)]
    if not docs:
        return None, []
    chosen, unmatched, notes = newest_statements(docs, current_segments, human_segmentation)
    merged: Dict[str, Any] = {k: v for k, v in docs[0].items()
                              if k not in ("segments", UNMATCHED_ANSWERS_KEY)}
    merged["segments"] = [chosen[sn] for sn in sorted(chosen)]
    if unmatched:
        merged[UNMATCHED_ANSWERS_KEY] = unmatched
    history = review_rerun_history(docs)
    if history:
        merged[ORDERED_RERUN_KEY] = history          # any copy's: it is never dropped
    return merged, notes


def merge_review_into(doc, others):
    """``doc`` (one copy of a video's review) with every segment record
    replaced by the newest statement -- answer or recheck -- that ``doc`` or
    any of ``others`` holds about that record's frames (newest_statements),
    and every copy's unmatched answers carried. Records no copy has a
    statement for (placeholders) stay as ``doc`` has them, and ``doc``'s other
    fields are kept, so the result is still a complete copy of the review.

    WHY: a machine that keeps a second copy of a review (the durable copy made
    when a bundle leaves its queue, the copy put back into a re-staged bundle)
    would REPLACE the older-looking file with the newer one by file time. An
    "are you sure?" recheck, or an answer, that only the other copy held was
    lost. Merging statement by statement keeps the newest word a person gave
    about every pellet, whichever copy it is in.

    NON-STATEMENT FIELDS ARE KEPT TOO: a record's other fields -- above all a
    "this segment is really pellet N" record (``segmentation_wrong`` with
    ``true_segment_num``), which is usually saved with the pellet left open and
    so is no statement -- are filled into the result's record for the same
    frames from whichever copy holds them, when the chosen record has no value
    of its own; a record about frames the result has no record for at all is
    added. Without this a mislabel only one copy held was dropped by the merge,
    and the release check and the hand-score check act on exactly those
    records."""
    docs = [d for d in [doc] + list(others or []) if isinstance(d, dict)]
    if not docs:
        return None
    base = docs[0]
    recs = [r for r in (base.get("segments") or []) if isinstance(r, dict)]
    current = []
    for rec in recs:
        sp = _span_of(rec)
        if sp is not None and rec.get("segment_num") is not None:
            current.append({"segment_num": int(rec["segment_num"]),
                            "start_frame": sp[0], "end_frame": sp[1]})
    if len(current) != len(recs):
        current = None
    chosen, unmatched, _ = newest_statements(docs, current, human_segmentation=True)
    out = dict(base)
    segs, used = [], set()
    for rec in recs:
        sn = rec.get("segment_num")
        pick = chosen.get(int(sn)) if sn is not None else None
        if pick is not None:
            pick = dict(pick)
            pick["segment_num"] = int(sn)
            used.add(int(sn))
            segs.append(pick)
        else:
            segs.append(rec)
    # A statement about a segment the base copy has no record for at all.
    for sn in sorted(set(chosen) - used):
        segs.append(chosen[sn])
    _carry_record_fields(segs, docs)
    _attach_notes(segs, docs, current, human_segmentation=True)
    out["segments"] = segs
    history = review_rerun_history(docs)
    if history:
        out[ORDERED_RERUN_KEY] = history
    if unmatched:
        out[UNMATCHED_ANSWERS_KEY] = unmatched
    else:
        out.pop(UNMATCHED_ANSWERS_KEY, None)
    return out


# The fields of a review record that make up a person's STATEMENT (the answer
# or recheck that merge_review_into chooses per pellet) and the record's
# identity. Every other field is filled across copies by _carry_record_fields.
_STATEMENT_FIELDS = frozenset({"segment_num", "segment_span", "human", "answers",
                               "reviewer", "reviewed_at"})


def _same_frames(a, b) -> bool:
    """Do two review records describe the same segment? By frames when both
    carry them (segment numbers can differ between two cuts), else by number."""
    sa, sb = _span_of(a), _span_of(b)
    if sa is not None and sb is not None:
        return sa == sb
    return (a.get("segment_num") is not None
            and a.get("segment_num") == b.get("segment_num"))


def _record_when(rec, doc) -> datetime:
    """When ``rec`` (a record of copy ``doc``) was written, for deciding which
    of two records about the same frames is the newer word. A statement's own
    time (_statement: an answer's ``reviewed_at``, a recheck's ``asked_at``);
    any other record's own ``reviewed_at``, else its copy's -- the save that
    wrote it. A time that cannot be read counts as oldest."""
    st = _statement(rec, doc or {})
    if st is not None:
        return st[1] or datetime.min
    when = (rec or {}).get("reviewed_at") or (doc or {}).get("reviewed_at")
    return _when(when) or datetime.min


def _is_mislabel(rec) -> bool:
    return (isinstance(rec, dict) and bool(rec.get("segmentation_wrong"))
            and rec.get("true_segment_num") is not None)


def _mislabel_superseded(rec, doc, docs) -> bool:
    """True when some copy in ``docs`` holds a NEWER statement (answer or
    recheck) about the same frames as the mislabel record ``rec`` that does
    not repeat the mislabel. WHY: a person's later word about those frames
    is their current view; an older "this is really pellet N" must not be
    brought back over it from a copy that happens to be older -- that sent
    the video to re-segmentation and steered the hand-score check on a call
    the person had since replaced. A later placeholder (pellet left open)
    says nothing about the pellet, so it never supersedes a mislabel."""
    when = _record_when(rec, doc)
    for d in docs:
        for other in (d or {}).get("segments") or []:
            if (isinstance(other, dict) and other is not rec
                    and _statement(other, d) is not None
                    and _same_frames(other, rec)
                    and not (_is_mislabel(other)
                             and other.get("true_segment_num") == rec.get("true_segment_num"))
                    and _record_when(other, d) > when):
                return True
    return False


def _carry_record_fields(segs, docs) -> None:
    """Fill, in place, every field of ``segs``' records that the record lacks
    (or holds as None) from another copy's record about the same frames, the
    copies read in order; then add any record that carries a mislabel
    (``segmentation_wrong`` + ``true_segment_num``) about frames none of
    ``segs`` describes. Statement fields are never touched: which answer counts
    is decided by newest_statements alone.

    RECENCY: a field is carried only from a record that is not older than the
    chosen one (_record_when), or onto a chosen record that is no statement at
    all (a placeholder says nothing to override); and a mislabel is never
    carried or added when a newer statement about its frames does not repeat
    it (_mislabel_superseded). Without this, a later answer that no longer
    says "this is really pellet N" had the older copy's mislabel grafted back
    and written to disk."""
    for d in docs:
        for other in d.get("segments") or []:
            if not isinstance(other, dict):
                continue
            if _is_mislabel(other) and _mislabel_superseded(other, d, docs):
                other = {k: v for k, v in other.items()
                         if k not in ("segmentation_wrong", "true_segment_num")}
            match = [r for r in segs if isinstance(r, dict) and _same_frames(r, other)]
            if not match:
                if _is_mislabel(other):
                    rec = dict(other)
                    rec.setdefault("reviewer", d.get("reviewer"))
                    rec.setdefault("reviewed_at", d.get("reviewed_at"))
                    segs.append(rec)
                continue
            other_when = _record_when(other, d)
            for i, r in enumerate(segs):
                if not any(r is m for m in match):
                    continue
                st = _statement(r, {})
                if st is not None and other_when < (st[1] or datetime.min):
                    continue   # an older record never fills a newer statement
                fill = {k: v for k, v in other.items()
                        if k not in _STATEMENT_FIELDS and v is not None and r.get(k) is None}
                if fill:
                    r = dict(r)
                    r.update(fill)
                    segs[i] = r


def mislabel_records(video_stem: str, dirs=(),
                     unreadable: Optional[list] = None) -> Dict[str, Any]:
    """Every record, in EVERY copy of the review (review_copies), in which a
    person said the segment is really another pellet (``segmentation_wrong``
    with ``true_segment_num``) and no newer statement about the same frames
    replaced it (_mislabel_superseded), as one document ``{"segments": [...]}``.
    Each record carries its copy's reviewer and time when it has none of its
    own.

    WHY separate from effective_review: the merged review keeps only answers
    and rechecks (merge_review_copies), and a mislabel record is usually saved
    with the pellet left open -- so it is not a statement and the merge drops
    it. The checks that act on a mislabel (the release check's seg_corrected,
    the hand-score check) must still see it, from whichever copy holds it --
    but not after a person's later answer about those frames left it out."""
    copies = review_copies(video_stem, dirs, unreadable=unreadable)
    out: List[Dict[str, Any]] = []
    seen = set()
    for doc in copies:
        for rec in doc.get("segments") or []:
            if not _is_mislabel(rec) or _mislabel_superseded(rec, doc, copies):
                continue
            rec = dict(rec)
            rec.setdefault("reviewer", doc.get("reviewer"))
            rec.setdefault("reviewed_at", doc.get("reviewed_at"))
            key = json.dumps(rec, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                out.append(rec)
    return {"segments": out}


def review_copy_paths(video_stem: str, dirs=(), include_durable: bool = True) -> List[Path]:
    """Where every copy of a video's review can be: ``{stem}_causal_review.json``
    in each of ``dirs`` (in that order), then the durable copy, each place once.
    The files need not exist.

    WHY one function: review_copies reads exactly these paths, and a cache of
    anything computed from the copies (watcher/review_return.py) must be
    keyed on exactly these paths -- a second list of them would drift."""
    paths: List[Path] = [Path(d) / f"{video_stem}_causal_review.json" for d in dirs if d]
    if include_durable:
        try:
            dp = durable_review_path(video_stem)
        except Exception:
            dp = None
        if dp is not None:
            paths.append(Path(dp))
    out, seen = [], set()
    for p in paths:
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def review_copies(video_stem: str, dirs=(), include_durable: bool = True,
                  unreadable: Optional[list] = None,
                  strict: bool = False) -> List[Dict[str, Any]]:
    """Every readable copy of a video's review: ``{stem}_causal_review.json``
    in each of ``dirs`` (in that order), then the durable copy. A copy that
    cannot be read is logged and skipped -- never treated as "no answers"
    silently. When ``unreadable`` is a list, each such copy is also added to
    it as words for a person: the kinematics step refuses to write features
    while a copy of the person's answers cannot be read
    (truth_resolver.resolve_truth_layers), because the answers in it would be
    missing from the result.

    ``strict`` True RAISES instead of skipping, when a copy exists but cannot
    be read (cut off, not JSON, a read error on the share). WHY: a caller that
    acts on "this pellet is not answered" -- routing a video back to a person,
    reopening answers -- must not decide that from the copies it happened to
    be able to read: the unreadable copy may be the only one holding the
    person's answer, and skipping it would ask the person again."""
    out = []
    for p in review_copy_paths(video_stem, dirs, include_durable):
        try:
            if p.is_file():
                out.append(_read_json(p))
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not read the review copy %s: %s", p, err)
            if unreadable is not None:
                unreadable.append(f"the review copy {p} could not be read ({err})")
    return out


def review_dirs(video_stem: str, primary=None) -> List[Path]:
    """Every folder a copy of this video's review can sit in, besides the
    durable store (which review_copies always adds): ``primary`` (a folder, or
    the review file itself -- its folder is used), the triage and
    re-segmentation queue bundles, and the video's filed folder. Folders that
    do not exist are harmless (nothing is read from them). Never raises."""
    out: List[Path] = []
    if primary is not None:
        p = Path(primary)
        try:
            out.append(p.parent if p.is_file() else p)
        except OSError:
            out.append(p)
    try:
        from mousereach.config import Paths
        for q in (getattr(Paths, "TRIAGE_REVIEW", None), getattr(Paths, "DEEP_REVIEW", None)):
            if q:
                out.append(Path(q) / video_stem)
    except Exception:
        pass
    try:
        from mousereach.review.bundle_media import filed_media_dirs
        out += [Path(d) for d in filed_media_dirs(video_stem)[:1]]
    except Exception:
        pass
    return out


def effective_review(video_stem: str, dirs=(), seg_doc=None, current_segments=None,
                     human_segmentation=None, unreadable: Optional[list] = None,
                     strict: bool = False):
    """THE way to read a video's review: every copy (``{stem}_causal_review.json``
    in each of ``dirs``, then the durable copy -- review_copies), merged per
    current segment to the newest answer or recheck a person gave about its
    frames (merge_review_copies), matched against the segmentation in
    ``seg_doc`` -- or against ``current_segments`` (``[{segment_num,
    start_frame, end_frame}]``) when the caller has them already. Returns the
    merged document, or None when no copy exists.

    WHY one function: the review window's restore, its "already reviewed"
    check and the bulk release check each picked their own copies -- the
    first copy with records, a union over two folders, the bundle copy alone
    -- so one could call a pellet answered that another called open, or miss
    an answer only the durable copy still held.

    ``strict`` is passed to review_copies: True raises when a copy exists but
    cannot be read, for callers that would act on a pellet looking open."""
    current = current_segments or (segments_from_segmentation(seg_doc) if seg_doc else None)
    human = (cuts_taken_as_made(seg_doc) if human_segmentation is None
             else bool(human_segmentation))
    doc, _ = merge_review_copies(review_copies(video_stem, dirs, unreadable=unreadable,
                                              strict=strict),
                                 current or None,
                                 human_segmentation=human)
    return doc


def carry_earlier_answers(segments, earlier_docs, unmatched_answers=None):
    """What a save must still hold of the earlier copies it is about to
    replace. Returns ``(segments, unmatched_answers, kept)``.

    For each current segment whose new record is NOT an answer (a placeholder
    or a pellet left open) while an earlier copy's newest statement about its
    frames is an answer or a recheck, that earlier record takes its place: a
    save can add or change answers, never drop one. An earlier answer whose
    frames match no current segment is added to ``unmatched_answers`` unless it
    is there already. ``kept`` lists the segment numbers whose earlier answer
    was put back, for the log. The current segments are read from the new
    records' own ``segment_span``; records without one match by number."""
    current = []
    for rec in segments:
        sp = _span_of(rec)
        if sp is not None and rec.get("segment_num") is not None:
            current.append({"segment_num": int(rec["segment_num"]),
                            "start_frame": sp[0], "end_frame": sp[1]})
    if len(current) != len(segments):
        current = None
    chosen, unmatched, _ = newest_statements(earlier_docs, current,
                                             human_segmentation=True)
    out, kept = [], []
    for rec in segments:
        sn = rec.get("segment_num")
        prior = chosen.get(int(sn)) if sn is not None else None
        if prior is not None and not is_answered(rec):
            prior = dict(prior)
            prior["segment_num"] = int(sn)
            if is_answered(prior):
                kept.append(int(sn))
            out.append(prior)
            continue
        out.append(rec)
    # A note an earlier copy holds goes back on its pellet's record (or is
    # kept aside, above): a save never drops a note.
    _attach_notes(out, earlier_docs, current, human_segmentation=True)
    carried = list(unmatched_answers or [])
    have = {_aside_key(r) for r in list(carried) + out if isinstance(r, dict)}
    for rec in unmatched:
        key = _aside_key(rec)
        if key not in have:
            have.add(key)
            carried.append(rec)
    return out, carried, kept


def apply_review_overrides(
    outcomes_data: Dict[str, Any],
    review_by_seg: Dict[int, Dict[str, Any]],
    reviewer: Optional[str] = None,
) -> Dict[str, Any]:
    """Override the algo's per-segment ``outcome`` + ``causal_reach_id`` with the
    human review, for segments that were actually reviewed.

    NON-DESTRUCTIVE: returns a deep copy. The algo's originals are preserved on
    each segment as ``algo_outcome`` / ``algo_causal_reach_id``; provenance is
    recorded as ``outcome_source`` ("human_review", "algo", or "checkers" for a
    segment the checkers decided).

    - A touched human outcome (retrieved / displaced_sa / displaced_outside)
      sets ``causal_reach_id`` to the human's causal-reach id.
    - untouched / abnormal_exception carry NO causal reach (``causal_reach_id``
      = None), so kinematics excludes them from causal-reach kinematics.
    - abnormal ignore-windows are carried onto the segment as ``abnormal_ranges``.
    - Segments without an answer (``is_answered``: unreviewed, ``reviewed:
      False`` placeholders, or a pellet saved with its outcome left undecided)
      are untouched.
    """
    import copy
    out = copy.deepcopy(outcomes_data)
    by_seg = {int(k): v for k, v in (review_by_seg or {}).items()}
    from mousereach.checker_answers import decided_by_checkers, SOURCE as _CHECKERS
    for seg in out.get("segments", []):
        # "checkers": decided by the checkers, not by an algorithm
        # step (mousereach/checker_answers); a person's answer below replaces it.
        seg["outcome_source"] = _CHECKERS if decided_by_checkers(seg) else "algo"
        sn = seg.get("segment_num")
        if sn is None:
            continue
        rec = by_seg.get(int(sn))
        if not rec:
            continue
        ans = rec.get("answers") or {}
        # Not an answer (is_answered): a placeholder, or a pellet left undecided.
        # Applying the latter stamped the algorithm's "triaged" onto the result
        # as outcome_source "human_review" -- a non-answer recorded as a person's.
        if not is_answered(rec):
            continue
        human = rec.get("human") or {}
        ho = human.get("outcome")
        if ho is None:
            continue
        hc = human.get("causal_reach") or {}
        seg["algo_outcome"] = seg.get("outcome")
        seg["algo_causal_reach_id"] = seg.get("causal_reach_id")
        seg["outcome"] = ho
        seg["causal_reach_id"] = hc.get("reach_id") if ho in _TOUCHED_OUTCOMES else None
        seg["outcome_source"] = "human_review"
        if seg["causal_reach_id"] is not None:
            # Who chose the causal reach (the kinematics read this to keep a
            # person's pick; a touched pellet with no pick is left to the
            # reach assignment -- feature_extractor.causal_reach_owned_by_person).
            seg["causal_reach_source"] = "human_review"
        # Who answered this segment; the file-level reviewer only for files
        # saved before records carried their own (segment_reviewer).
        who = rec.get("reviewer") or reviewer
        if who:
            seg["reviewed_by"] = who
        if ans.get("abnormal_ranges"):
            seg["abnormal_ranges"] = ans["abnormal_ranges"]
    return out


def load_and_apply_review(
    outcomes_data: Dict[str, Any],
    review_path: Path,
    video_stem: Optional[str] = None,
    current_segments: Optional[List[Dict[str, Any]]] = None,
    human_segmentation: bool = False,
) -> Dict[str, Any]:
    """Load a causal-review file and apply its corrections onto ``outcomes_data``.

    Pass ``current_segments`` (the segments of the segmentation being applied to,
    each with start_frame / end_frame) so reviews are matched to the frames the
    reviewer actually saw rather than to a segment number the segmenter may have
    reassigned. Without it the old number-matching is used.

    ``review_path`` may be the review JSON itself OR a directory containing
    ``{video_stem}_causal_review.json``. Returns ``outcomes_data`` unchanged if
    no review is found (safe no-op)."""
    review_path = Path(review_path)
    doc = None
    if review_path.is_file():
        doc = _read_json(review_path)
    elif review_path.is_dir():
        stem = video_stem or outcomes_data.get("video_name") or ""
        cand = review_path / f"{stem}_causal_review.json"
        if cand.exists():
            doc = _read_json(cand)
    if not doc:
        return outcomes_data
    by_seg, notes = index_review_by_segment(doc, current_segments,
                                            human_segmentation=human_segmentation)
    for n in notes:
        logger.warning("%s: %s", video_stem or "", n)
    return apply_review_overrides(outcomes_data, by_seg, reviewer=doc.get("reviewer"))


# ---------------------------------------------------------------------------
# Ground-truth detection -- a video that's already GT'd shouldn't be reviewed;
# we already know the answer. GT files are chained to a video by stem and may
# live anywhere (improvement snapshots, Processing, next to the video, or in the
# bundle), so we index them by stem across the known roots.
# ---------------------------------------------------------------------------

def _gt_index_roots():
    """Where ground-truth files may live: the configured Processing tree, plus
    any extra roots in MOUSEREACH_GT_ROOTS (path-separator-joined). No
    lab-specific default -- an unconfigured install indexes nothing."""
    import os
    roots = []
    try:
        from mousereach.config import Paths
        if Paths.PROCESSING:
            roots.append(Path(Paths.PROCESSING))
    except Exception:
        pass
    for extra in (os.environ.get("MOUSEREACH_GT_ROOTS") or "").split(os.pathsep):
        if extra.strip():
            roots.append(Path(extra.strip()))
    return roots


GT_INDEX_ROOTS = _gt_index_roots()

_GT_INDEX_CACHE: Optional[Dict[str, Path]] = None


def build_gt_index(roots=None) -> Dict[str, Path]:
    """Scan the GT roots for ``*_unified_ground_truth.json`` -> {stem: path}
    (most-recently-modified wins on duplicates)."""
    roots = roots or GT_INDEX_ROOTS
    idx: Dict[str, Path] = {}
    for r in roots:
        r = Path(r)
        if not r.exists():
            continue
        for p in r.rglob("*_unified_ground_truth.json"):
            stem = p.name.split("_unified_ground_truth.json")[0]
            try:
                if stem not in idx or p.stat().st_mtime > idx[stem].stat().st_mtime:
                    idx[stem] = p
            except OSError:
                idx.setdefault(stem, p)
    return idx


def gt_index(refresh: bool = False) -> Dict[str, Path]:
    """Cached stem -> unified-GT-path index (built once per process)."""
    global _GT_INDEX_CACHE
    if _GT_INDEX_CACHE is None or refresh:
        _GT_INDEX_CACHE = build_gt_index()
    return _GT_INDEX_CACHE


def find_gt(video_stem: str, extra_dirs=()) -> Optional[Path]:
    """Path to the video's unified GT if it exists ANYWHERE, else None.

    Checks co-located dirs first (bundle / next-to-video -- "chained at the hip"),
    then the corpus-wide GT index.
    """
    for d in extra_dirs:
        p = Path(d) / f"{video_stem}_unified_ground_truth.json"
        if p.exists():
            return p
    return gt_index().get(video_stem)


def has_gt(video_stem: str, extra_dirs=()) -> bool:
    return find_gt(video_stem, extra_dirs) is not None


# ---------------------------------------------------------------------------
# Session flags -- "this mouse+day has a physical issue; review ALL its videos"
# ---------------------------------------------------------------------------

def session_key(video_stem: str) -> str:
    """Group key for videos of the same mouse on the same day: {date}_{mouse}.

    e.g. ``20250624_CNT0101_P1`` -> ``20250624_CNT0101``. A session-level issue
    (a cage artifact that day, a misplaced pellet, etc.) affects every ``P#`` of
    that mouse+day, so they should all get human review.
    """
    parts = str(video_stem).split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else str(video_stem)


# ---------------------------------------------------------------------------
# Shared corpus files: one writer at a time
# ---------------------------------------------------------------------------
#
# The corpus index (review_records/causal_review_index.json) and
# flagged_sessions.json are each ONE file that every review window on every
# machine reads, changes and writes back. Two reviewers saving at the same
# moment both read the old file, each added their own entries, and the second
# write threw away the first one's. So the read-change-write is done while
# holding a lock file beside the shared file:
#
#   <file>.lock   created with O_CREAT | O_EXCL -- the file server creates it
#                 only if it does not exist, so exactly one window holds it;
#                 it records a random token, the host and the process.
#
# Inside the lock the file is read AGAIN (never a copy read before waiting),
# changed, and replaced in one step (_write_json). The lock is removed only by
# the holder whose token it carries.
#
# WHY not watcher.claim_marker: a claim there is held per HOST, and a host that
# already holds a claim "wins" again -- two windows on the same machine (two
# reviewers logged on to one server) would both get in. WHY not one index file
# per video: readers outside this package read the single file.
#
# A lock whose holder died (a window killed mid-save) is broken once it is
# INDEX_LOCK_STALE_S old, measured by the file server's own clock: its age is
# the modified time of a probe file written now minus the lock's modified time,
# both stamped by the server, so machines whose clocks disagree cannot break a
# live lock early. A waiter does not write a probe file on every poll: it
# probes once to learn how far its own clock is from the server's, estimates
# from that, and probes again only when the estimate says the lock is stale or
# the last probe is SHARE_CLOCK_REFRESH_S old (_ShareClock).
#
# Breaking a stale lock must never remove a LIVE one. Between looking at the
# stale lock and removing it, another waiter may break it too and a new
# holder take a fresh lock under the same name. So the breaker reads the
# lock's token BEFORE looking at its age, moves the lock aside under a name of
# its own (one rename: only one breaker can win it), and then checks that what
# it moved is still the file it judged stale -- same token, same modified
# time, same size. If not, it moved a fresh holder's lock and renames it back.
# Residual limit, accepted: if in that instant a THIRD writer has created a
# new lock, the rename back is refused, the fresh holder has lost its lock and
# two writers can be inside at once (logged at ERROR). That needs a lock left
# by a dead window, two windows breaking it at the same instant and a third
# arriving within the same few milliseconds.
#
# A writer that cannot get the lock within its wait gives up with
# IndexLockBusy, naming the lock file. Background callers wait up to
# INDEX_LOCK_WAIT_S. The review window waits only GUI_LOCK_WAIT_S: it waits on
# the window's own thread, so a long wait froze the window ("Not responding")
# on every save while a dead window's lock was younger than
# INDEX_LOCK_STALE_S -- and a frozen window invites being killed, which is how
# stale locks are made. For the index, the review itself is already saved by
# then (both copies are written before the index) and the window says the
# index was not updated and asks for one more Save: the video's index
# entries are written again only when it is saved again (nothing retries).

INDEX_LOCK_WAIT_S = 60.0
GUI_LOCK_WAIT_S = 3.0
INDEX_LOCK_STALE_S = 600.0
INDEX_LOCK_POLL_S = 0.25
# How often (seconds) a waiter re-learns the server clock's offset even when
# its estimate says the lock is still fresh.
SHARE_CLOCK_REFRESH_S = 30.0


class IndexLockBusy(RuntimeError):
    """Another writer held a shared corpus file's lock for longer than the
    caller's wait (and it was not stale). The message names the lock file."""


def _lock_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".lock")


def _lock_token(lock: Path) -> Optional[str]:
    try:
        return json.loads(Path(lock).read_text(encoding="utf-8")).get("token")
    except Exception:
        return None


def _share_now(folder: Path) -> Optional[float]:
    """'Now' by the file server's clock: the modified time of a probe file
    written in ``folder``. None when it cannot be written."""
    import tempfile
    try:
        fd, name = tempfile.mkstemp(prefix=".clock.", suffix=".tmp", dir=str(folder))
    except OSError:
        return None
    try:
        os.write(fd, b"0")
        os.close(fd)
        return os.stat(name).st_mtime
    except OSError:
        return None
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


class _ShareClock:
    """The file server's 'now', without a probe file on every poll.

    One probe (_share_now) gives the offset between this machine's clock and
    the server's; later readings are this machine's clock plus that offset.
    A decision to break a lock is always made on a FRESH probe (confirm), so
    a drifting offset can delay a break but never cause an early one."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.offset: Optional[float] = None
        self.probed_at: Optional[float] = None   # time.monotonic() of last probe

    def confirm(self) -> Optional[float]:
        now = _share_now(self.folder)
        if now is not None:
            self.offset = now - time.time()
            self.probed_at = time.monotonic()
        return now

    def just_probed(self) -> bool:
        return (self.probed_at is not None
                and time.monotonic() - self.probed_at < 1.0)

    def estimate(self) -> Optional[float]:
        if (self.offset is None or self.probed_at is None
                or time.monotonic() - self.probed_at > SHARE_CLOCK_REFRESH_S):
            return self.confirm()
        return time.time() + self.offset


def _break_if_stale(lock: Path, stale_s: float,
                    clock: Optional[_ShareClock] = None) -> bool:
    """Remove ``lock`` if its holder is gone (see the block comment above).
    True when the lock is gone afterwards, so the caller may try again."""
    # First a look at the lock's age from its metadata only, WITHOUT opening
    # it. WHY: on Windows a file opened for reading (read_text) cannot be
    # deleted while it is open, so a waiter that read the lock on every poll
    # made the holder's release fail whenever the two met -- and the released
    # lock then stood for INDEX_LOCK_STALE_S. A live lock is never opened by
    # a waiter now; only one old enough to be stale is.
    try:
        st0 = os.stat(str(lock))
    except FileNotFoundError:
        return True
    except OSError:
        return False
    clock = clock or _ShareClock(lock.parent)
    est = clock.estimate()
    if est is None or est - st0.st_mtime < stale_s:
        return False
    # It may be stale. The token is read BEFORE the age that decides. Read
    # after it, a fresh holder's token (taken in the gap) would be compared
    # with itself below and its live lock removed.
    stale_token = _lock_token(lock)
    try:
        st = os.stat(str(lock))
    except FileNotFoundError:
        return True
    except OSError:
        return False
    # Decide on a fresh reading of the server clock (the estimate itself,
    # when it was just probed).
    now = est if clock.just_probed() else clock.confirm()
    if now is None or now - st.st_mtime < stale_s:
        return False
    aside = lock.with_name(".%s.broken.%s.tmp" % (lock.name, uuid.uuid4().hex))
    try:
        os.rename(str(lock), str(aside))
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        ast = os.stat(str(aside))
        same = (ast.st_mtime == st.st_mtime and ast.st_size == st.st_size
                and _lock_token(aside) == stale_token)
    except OSError:
        same = False
    if not same:
        # What we moved is not the lock we judged stale: another waiter broke
        # that one and a new holder took a fresh lock in between. Put it back.
        try:
            os.rename(str(aside), str(lock))
        except OSError as e:
            # The residual limit in the block comment: a third writer already
            # holds a new lock, and the holder whose lock we moved cannot be
            # told. Its moved lock is deleted (it guards nothing now).
            logger.error("Lock on %s: moved a live lock aside while breaking a "
                         "stale one and could not put it back (%s); two writers "
                         "may be updating it at once",
                         lock.name[:-len(".lock")], e)
            if not _unlink_lock_file(aside):
                logger.error("Could not delete the moved-aside lock %s", aside)
        return False
    if not _unlink_lock_file(aside):
        # It no longer guards anything (its name is not the lock's), so it is
        # only clutter -- but said, so a stray file is explicable.
        logger.warning("Could not delete the moved-aside stale lock %s", aside)
    logger.warning("Broke a stale lock on %s (held %.0f s; its holder is gone)",
                   lock.name[:-len(".lock")], now - st.st_mtime)
    return True


# How long (seconds) removing a lock file keeps retrying while something has
# it open for a moment (Windows refuses to delete an open file).
LOCK_UNLINK_RETRY_S = 2.0


def _unlink_lock_file(path: Path, retry_s: Optional[float] = None) -> bool:
    """Delete a lock file; True when it is gone.

    WHY the retry: on Windows (and over an SMB share) a delete is refused
    with a sharing violation while any other handle has the file open -- a
    waiter reading a possibly-stale lock's token, a virus scanner, an indexer.
    Those holds last milliseconds. Giving up on the first refusal left a
    released lock standing for INDEX_LOCK_STALE_S, and for those ten minutes
    every save skipped the index and every Flag Session failed."""
    from mousereach.pipeline.fsutil import is_transient_lock
    retry_s = LOCK_UNLINK_RETRY_S if retry_s is None else retry_s
    deadline = time.monotonic() + retry_s
    while True:
        try:
            os.unlink(str(path))
            return True
        except FileNotFoundError:
            return True
        except OSError as e:
            if not is_transient_lock(e) or time.monotonic() >= deadline:
                return False
            time.sleep(0.02)


# How many times a refused create of a lock that does NOT exist is retried
# (LOCK_CREATE_REFUSED_SLEEP_S apart) before the refusal is raised.
LOCK_CREATE_REFUSED_TRIES = 8
LOCK_CREATE_REFUSED_SLEEP_S = 0.05


def _take_lock(lock: Path, token: str, wait_s: Optional[float] = None,
               stale_s: Optional[float] = None) -> None:
    """Create ``lock`` holding ``token``; wait at most ``wait_s`` for it.

    Every pass of the loop ends at the deadline -- including a pass where
    the lock vanished (a stale break, a holder's release) -- so a caller's
    wait is always honoured. WHY: the review window takes this lock on its
    own thread; a loop that could go round without looking at the clock
    froze the window for good."""
    wait_s = INDEX_LOCK_WAIT_S if wait_s is None else wait_s
    # ``stale_s``: a caller whose lock is only ever held for a moment (the
    # pipeline index) may break a dead holder's lock sooner than the default.
    stale_s = INDEX_LOCK_STALE_S if stale_s is None else stale_s
    deadline = time.monotonic() + wait_s
    clock = _ShareClock(lock.parent)
    body = json.dumps({"token": token, "host": socket.gethostname(),
                       "pid": os.getpid(), "taken_at": _get_timestamp()}).encode("utf-8")
    from mousereach.pipeline.fsutil import is_transient_lock
    refused = 0
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as e:
            # A PermissionError here is Windows' answer for a lock file that
            # is being deleted at this instant (a holder releasing it) or a
            # passing sharing violation on the share: the lock is busy for a
            # moment, so it is waited out like a held lock, not raised.
            if not isinstance(e, FileExistsError) and not is_transient_lock(e):
                raise
            if isinstance(e, PermissionError) and not os.path.lexists(str(lock)):
                # The create was refused and there is no lock to wait for:
                # most likely this account may not create files in the
                # folder at all. A delete-pending lock clears within
                # milliseconds, so a few short retries cover that case; past
                # them the refusal is the answer and is raised (the window
                # shows it), never retried for the whole wait.
                refused += 1
                if (refused >= LOCK_CREATE_REFUSED_TRIES
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(LOCK_CREATE_REFUSED_SLEEP_S)
                continue
            if (_break_if_stale(lock, stale_s, clock)
                    and time.monotonic() < deadline):
                # The lock is gone: try again at once -- but only inside the
                # wait, so this branch can never loop past the deadline.
                continue
            if time.monotonic() >= deadline:
                raise IndexLockBusy(
                    "%s is being written by another review window (gave up "
                    "after %.0f s). If no other review window is saving, the "
                    "lock was left by a window that closed mid-save: it is "
                    "removed automatically %d minutes after it was made, or "
                    "delete %s by hand while no review window is open"
                    % (lock.name[:-len(".lock")], wait_s,
                       int(INDEX_LOCK_STALE_S // 60), lock))
            time.sleep(INDEX_LOCK_POLL_S)
            continue
        try:
            os.write(fd, body)
        except BaseException:
            # The lock exists but says nothing (no token): left standing it
            # would block every writer for INDEX_LOCK_STALE_S. Nobody else
            # can hold it (we created it), so it is removed before the error
            # goes on.
            os.close(fd)
            _unlink_lock_file(lock)
            raise
        os.close(fd)
        return


def _release_lock(lock: Path, token: str) -> None:
    held = _lock_token(lock)
    if held == token:
        # Retried for a moment: something (a scanner, an indexer, a waiter
        # judging a stale lock) may have the lock open for reading at this
        # instant, and Windows refuses to delete an open file
        # (_unlink_lock_file).
        if not _unlink_lock_file(lock):
            logger.error("Could not remove the lock %s after %.0f s of "
                         "retrying; until it is %d minutes old every review "
                         "save skips the index and Flag Session fails",
                         lock, LOCK_UNLINK_RETRY_S, int(INDEX_LOCK_STALE_S // 60))
    elif held is None and lock.exists():
        # Our own lock could not be read back: left in place (it may not be
        # ours), and broken once stale. Said, so a slow index is explicable.
        logger.warning("Could not read back the lock %s to remove it; it is "
                       "broken once stale", lock)


def _locked_update(path: Path, change: Callable[[Dict[str, Any]], None],
                   wait_s: Optional[float] = None) -> Dict[str, Any]:
    """Read ``path`` (a JSON object, {} when absent), apply ``change`` to it,
    and write it back, all while holding ``<path>.lock``. Returns the document
    written. Raises IndexLockBusy when the lock cannot be had within
    ``wait_s`` (default INDEX_LOCK_WAIT_S), and whatever the read or the write
    raises (an unreadable file is never overwritten)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _lock_path(path)
    token = uuid.uuid4().hex
    _take_lock(lock, token, wait_s)
    try:
        doc = _read_json(path)
        change(doc)
        _write_json(path, doc)
        return doc
    finally:
        _release_lock(lock, token)


def _flagged_sessions_path(review_root: Path) -> Path:
    return Path(review_root) / "flagged_sessions.json"


_FLAGGED_SESSIONS_CACHE: Dict[str, Dict[str, Any]] = {}


def load_flagged_sessions(review_root: Path, use_cache: bool = True) -> Dict[str, Any]:
    """Return {session_key: flag_record} for the review corpus.

    PERF: cached per review_root for the process. This is read once per bundle
    during the review-queue scan (via :func:`is_session_flagged`); without the
    cache that re-reads the same small NAS file hundreds of times per scan. The
    cache is invalidated by :func:`flag_session` (the only writer)."""
    key = str(review_root)
    if use_cache and key in _FLAGGED_SESSIONS_CACHE:
        return _FLAGGED_SESSIONS_CACHE[key]
    p = _flagged_sessions_path(review_root)
    data = _read_json(p).get("sessions", {}) if p.exists() else {}
    _FLAGGED_SESSIONS_CACHE[key] = data
    return data


def is_session_flagged(video_stem: str, review_root: Path) -> bool:
    return session_key(video_stem) in load_flagged_sessions(review_root)


def flag_session(video_stem: str, review_root: Path, reason: str = "",
                 flagged_by: Optional[str] = None,
                 lock_wait_s: Optional[float] = None) -> str:
    """Record a person's flag on the video's whole session (mouse+day):
    who, when and why.

    A NOTE, nothing more ("flags are there so
    we could in theory find them"). It holds no video, moves none, leaves none
    out and asks nobody anything. It is found later in every features file of
    the session (orchestrator.with_session_flag stamps it as
    ``session_flag``), which is where a database integrator reads it as a
    marker. Idempotent: re-flagging the same session updates the record.
    Returns the session key. ``lock_wait_s``: how long to wait for another
    writer's lock (the review window passes GUI_LOCK_WAIT_S); IndexLockBusy
    after that.
    """
    key = session_key(video_stem)
    p = _flagged_sessions_path(review_root)
    record = {
        "session_key": key,
        "reason": reason,
        "flagged_by": flagged_by or _get_username(),
        "flagged_at": _get_timestamp(),
    }

    def change(doc):
        doc.setdefault("type", "flagged_sessions")
        doc.setdefault("schema_version", "1.0")
        doc.setdefault("sessions", {})[key] = record
        doc["last_updated"] = _get_timestamp()

    # Under the shared-file lock (block comment above _lock_path): two windows
    # flagging at once must not drop each other's session.
    _locked_update(p, change, lock_wait_s)
    _FLAGGED_SESSIONS_CACHE.pop(str(review_root), None)  # invalidate read cache
    return key


# ---------------------------------------------------------------------------
# Corpus index
# ---------------------------------------------------------------------------

def _default_index_dir() -> Optional[Path]:
    """Resolve the corpus index directory.

    Prefers NAS_ROOT/review_records/ if NAS is configured,
    otherwise falls back to PROCESSING_ROOT/review_records/.
    """
    try:
        from mousereach.config import Paths
        if Paths.NAS_ROOT is not None:
            return Paths.NAS_ROOT / "review_records"
        if Paths.PROCESSING_ROOT is not None:
            return Paths.PROCESSING_ROOT / "review_records"
    except Exception:
        pass
    return None


def update_corpus_index(
    video_stem: str,
    review_file_path: Path,
    segments: List[Dict[str, Any]],
    reviewer: str,
    reviewed_at: str,
    index_dir: Optional[Path] = None,
    lock_wait_s: Optional[float] = None,
) -> Path:
    """Append or update corpus-level index entries for a reviewed video.

    The index is a JSON file mapping ``(video_stem, segment_num)`` pairs
    to their review file path plus key summary fields. Re-reviewing a
    segment overwrites the prior entry (idempotent).

    Parameters
    ----------
    video_stem : str
        Video identifier.
    review_file_path : Path
        Absolute path to the per-video review JSON.
    segments : list of dict
        Per-segment review records.
    reviewer : str
        Who reviewed.
    reviewed_at : str
        ISO timestamp.
    index_dir : Path, optional
        Override index directory. Defaults to NAS/review_records/.
    lock_wait_s : float, optional
        How long to wait for another writer's lock on the index (default
        INDEX_LOCK_WAIT_S; the review window passes GUI_LOCK_WAIT_S so it
        never freezes for long). IndexLockBusy after that.

    Returns
    -------
    Path to the index file.
    """
    if index_dir is None:
        index_dir = _default_index_dir()
    if index_dir is None:
        # No NAS or PROCESSING configured -- skip silently
        return Path("(no index directory configured)")

    index_path = Path(index_dir) / "causal_review_index.json"
    new_entries: Dict[str, Dict[str, Any]] = {}

    # 1.1 carries the full per-segment payload, not just a pointer plus two
    # summary fields. Entries written under 1.0 keep their shape until the
    # segment is reviewed again; read them defensively.
    for seg in segments:
        seg_num = seg.get("segment_num")
        key = f"{video_stem}__seg{seg_num}"
        human = seg.get("human", {}) or {}
        entry = {
            "video_stem": video_stem,
            "segment_num": seg_num,
            "pellet_num": seg.get("pellet_num"),
            "review_file": str(review_file_path),
            "durable_file": str(durable_review_path(video_stem) or ""),
            # Who answered THIS segment (the record's own values, saved by
            # save_causal_review), not who saved the file last.
            "reviewer": seg.get("reviewer") or reviewer,
            "reviewed_at": seg.get("reviewed_at") or reviewed_at,
            "human_outcome": human.get("outcome"),
            "agreed": human.get("agreed", False),
            # --- everything below is what makes a lost review recoverable ---
            # An index holding only the two fields above plus a path is not enough: when
            # the file at that path is destroyed, what the reviewer actually
            # decided -- which frames they looked at, which reach they picked --
            # was gone, and the index could not rebuild it. A pointer to a file
            # that no longer exists is not a record.
            "segment_span": seg.get("segment_span"),
            "human_causal_reach": human.get("causal_reach"),
            "human_is_phantom": human.get("is_phantom"),
            "algo_outcome": (seg.get("algo", {}) or {}).get("outcome"),
            "algo_causal_reach": (seg.get("algo", {}) or {}).get("causal_reach"),
            "answers": seg.get("answers"),
            "notes": seg.get("notes", ""),
        }
        if seg.get("true_segment_num") is not None:
            entry["true_segment_num"] = seg["true_segment_num"]
            entry["segmentation_wrong"] = True
        new_entries[key] = entry

    def change(index):
        if "type" not in index:
            index["type"] = "causal_review_index"
        # 1.1 carries the full per-segment payload (comment above).
        index["schema_version"] = "1.1"
        index.setdefault("entries", {}).update(new_entries)
        index["last_updated"] = _get_timestamp()

    # Read, change and write under the shared-file lock (block comment above
    # _lock_path). WHY: two reviewers saving at once would read the same old
    # index, and the second write would drop the first one's entries.
    _locked_update(index_path, change, lock_wait_s)
    return index_path

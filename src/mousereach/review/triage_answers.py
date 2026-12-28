"""The triage answer, from the pellet list to the saved file, without a window.

WHY THIS EXISTS
---------------
A triage answer can be given in two places: the review window on the desktop
(causal_review_widget.py) and the phone triage window (review/phone_triage).
An answer given on the phone must be indistinguishable from one given at the
desk -- the same pellet list, the same open question, the same record, the
same checks before saving, the same file. So every step that decides what an
answer IS lives here, once, as plain functions with no Qt, and both places
call them:

- which pellets a video has and which are open (build_segment_list,
  restore_saved_review, open_pellets);
- why a pellet was sent to a person (segment_triage, candidate_reach_ids);
- what the outcome and reach pickers start on (outcome_default,
  reach_choices), and the checker's suggestion they may start on instead
  (load_suggestions, attach_suggestions, suggestion_label);
- the record an answer becomes (triage_record, snap_to_detected_reach);
- the check before saving an answer both the algorithm and the tray sheet
  contradict (double_check, keep_answer);
- the save itself (write_review);
- all of the above for answers that come from no window, one video's chosen
  pellets at once (save_answers);
- which video of the queue is handed to a person next (pick_by_priority,
  bundle_needs_review, triage_bundle_eligible).

The window reads its widgets and passes what they show; the phone window sends
what was tapped. Nothing here shows anything to anyone: a caller says it.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Outcome choices (matches the cascade label set)
# ---------------------------------------------------------------------------
OUTCOME_CHOICES = [
    "untouched",
    "displaced_sa",
    "displaced_outside",
    "retrieved",
    "abnormal",
]

# Sentinel shown pre-selected in an outcome dropdown that the reviewer MUST
# answer (outcome-uncertain / both-uncertain triage). Leaving it selected means
# "not answered yet" -- we never fabricate an outcome the reviewer didn't pick.
OUTCOME_PICK_SENTINEL = "-- select outcome --"

# Outcomes that cannot have a causal reach, by their own definition. 'untouched'
# means nothing reached the pellet, so naming the reach that caused it is a
# statement that contradicts itself. When one of these is chosen the reach
# picker is cleared and locked, rather than left holding a stale selection that
# would be saved as fact.
OUTCOMES_WITHOUT_A_REACH = ("untouched",)

# Outcomes the outcome step commits that touch the pellet.
TOUCHED_OUTCOMES = ("retrieved", "displaced_sa", "displaced_outside")

# Outcomes that count as known when deciding why a pellet was sent
# (segment_triage).
KNOWN_OUTCOMES = TOUCHED_OUTCOMES + ("abnormal", "abnormal_exception")


def reaches_in_frames(reaches, start_frame, end_frame):
    """The reaches that overlap frames ``start_frame``..``end_frame``."""
    out = []
    for r in reaches or []:
        try:
            a, b = int(r.get("start_frame", 0)), int(r.get("end_frame", 0))
        except (TypeError, ValueError):
            continue
        if b >= start_frame and a <= end_frame:
            out.append(r)
    return out


def segment_span(seg) -> Optional[Dict[str, int]]:
    """The segment's frame range, stored on every review record.

    The review has to survive re-segmentation: ``segment_num`` is an index the
    segmenter reassigns, the frame range is what the human actually looked at.
    Returns None rather than a half-filled span if either bound is missing.
    """
    start, end = seg.get("start_frame"), seg.get("end_frame")
    if start is None or end is None:
        return None
    return {"start": int(start), "end": int(end)}


def is_bench_mismatch(reason) -> bool:
    """True when a pellet was sent back because the hand-scored sheet
    disagrees with the algorithm (the bench check; route_cli puts
    "bench disagreement ..." first in the pellet's flag_reason)."""
    return str(reason or "").strip().lower().startswith("bench disagreement")


# Why the pipeline flagged a pellet, as a label of two or three words. The
# codes are the outcome step's own (pellet_outcomes.json flag_reason); the
# segment line already says WHAT is open (outcome / causal reach), so this only
# adds the reason when there is one (anything longer is far too many words).
_FLAG_REASON_LABELS = {
    "fell_through_all_committing_stages": "",
    "cv_artifact_landing_no_pellet_arrival": "possible tracking artifact",
    "causal_reach_too_near_segment_start": "reach at segment edge",
    "causal_reach_too_near_segment_end": "reach at segment edge",
    "lost_in_shadow_dark_sa_region": "pellet out of view",
}


def plain_flag_reason(reason) -> str:
    """A pellet's flag reason as a short label ('' when the open question
    already says it). See _FLAG_REASON_LABELS."""
    r = str(reason or "").strip()
    if r.lower().startswith("bench disagreement"):
        m = re.search(r"hand score says (\w+); the algorithm says (\w+)", r)
        return ("hand score mismatch (hand: %s, algo: %s)" % m.groups() if m
                else "hand score mismatch")
    code = re.split(r"[ (:]", r, maxsplit=1)[0]
    if code in _FLAG_REASON_LABELS:
        return _FLAG_REASON_LABELS[code]
    if code and re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)+", code):
        return ""
    return r




# ---------------------------------------------------------------------------
# Opening a video: its name, its pose, and where a pellet opens
# ---------------------------------------------------------------------------

def video_stem_of(video_path: Path) -> str:
    """The video's name as the review files use it: the file's stem without
    "_preview" and without a pose suffix ("...DLC_resnet...")."""
    video_stem = Path(video_path).stem.replace("_preview", "")
    if "DLC" in video_stem:
        video_stem = video_stem.split("DLC")[0].rstrip("_")
    return video_stem


def display_video(video_path: Path) -> Tuple[Path, float]:
    """The file to show and its scale: the smaller "<stem>_preview.mp4" beside
    the video when there is one (scale 0.75), else the video itself. The frame
    numbers are the same in both."""
    video_path = Path(video_path)
    stem = video_stem_of(video_path)
    preview = video_path.parent / f"{stem}_preview.mp4"
    if "_preview" not in video_path.stem and preview.exists():
        return preview, 0.75
    return video_path, 1.0


def pose_candidates(video_path: Path, video_stem: str, manifest=None,
                    bundle_dir=None) -> List[Path]:
    """The pose files to try, in order: the manifest's (resolved, since the
    manifest's absolute path goes stale on a folder rename; the bundle's own
    pose is the fallback), then any "<stem>*.h5" beside the video."""
    candidates: List[Path] = []
    if manifest:
        try:
            from mousereach.review.bundle_media import resolve_bundle_pose
            pose = resolve_bundle_pose(manifest, bundle_dir, video_stem)
        except Exception:
            pose = None
        if pose is not None:
            candidates.append(pose)
    candidates.extend(Path(video_path).parent.glob(f"{video_stem}*.h5"))
    return candidates


def read_pose(candidates):
    """The first readable pose table of ``candidates``, its columns flattened
    to "<bodypart>_<coord>" (Pellet_x, Pellet_likelihood); None when none
    reads."""
    import pandas as pd
    for h5_path in candidates:
        try:
            df = pd.read_hdf(h5_path)
            df.columns = ['_'.join([str(c) for c in col[1:]]) for col in df.columns]
            return df
        except Exception:
            pass
    return None


def most_likely_reach(seg: Dict[str, Any], cand_ids) -> Optional[Dict[str, Any]]:
    """The candidate reach the reviewer most likely needs -- the one nearest
    the interaction frame, i.e. the SAME reach the question panel highlights.
    With no interaction frame: the last candidate that starts before the pellet
    was gone from the pillar, when the pose shows that moment clearly
    (note_when_the_pellet_left); else the first candidate, which is only
    somewhere to start (starting_reach_basis says which). Keeps the
    playhead and the panel's suggested reach in agreement. ``cand_ids`` may be
    a function of the segment, called only when the segment has reaches."""
    all_reaches = seg.get("all_reaches") or []
    if not all_reaches:
        return None
    if callable(cand_ids):
        cand_ids = cand_ids(seg)
    cands = ([r for r in all_reaches if r.get("reach_id") in cand_ids]
             if cand_ids is not None else list(all_reaches)) or list(all_reaches)
    ifr = seg.get("interaction_frame")
    if ifr is not None:
        return min(cands, key=lambda r: min(abs(r["start"] - ifr),
                                            abs(r["end"] - ifr)))
    before = _reaches_before_the_pellet_left(seg, cands)
    if before:
        return max(before, key=lambda r: r.get("start", 0))
    return min(cands, key=lambda r: r.get("start", 0))


# When the pellet left, read from the pose -- only to choose the reach a pellet
# the algorithm gave up on OPENS on. It is never an answer and is not recorded.
# Against reviewers' answers (300 videos, 574 such pellets with several
# candidates; the limits below chosen on half the videos): right on 178 of the
# 181 it spoke on in the other half. Where it is silent the first candidate was
# right on 104 of 203 and the last on 44.
PELLET_LAST_ON_KEY = "pellet_last_on_frame"   # set on the segment
_ON_LIKELIHOOD = 0.9        # the pellet is seen...
_ON_DISTANCE_PX = 6.0       # ...at the pillar's place...
_HIDDEN_LIKELIHOOD = 0.5    # ...with the pillar hidden under it
_BARE_LIKELIHOOD = 0.6      # the pillar is seen, and no pellet
_MIN_ON_FRAMES = 1
_MIN_BARE_FRAMES = 5
_START_SLACK = 3            # a reach may start this many frames after it


def pellet_last_on_frame(dlc_df, start, end) -> Optional[int]:
    """The last frame of [start, end] the pellet is seen on the pillar, before
    the pillar stays bare. None when the pose does not show both clearly."""
    import numpy as np
    try:
        p = dlc_df.iloc[int(start):int(end) + 1]
        pel, pil = (p[b + "_likelihood"].to_numpy(float) for b in ("Pellet", "Pillar"))
        away = np.hypot(p["Pellet_x"].to_numpy(float) - p["Pillar_x"].to_numpy(float),
                        p["Pellet_y"].to_numpy(float) - p["Pillar_y"].to_numpy(float))
    except Exception:
        return None
    on = (pel > _ON_LIKELIHOOD) & (away < _ON_DISTANCE_PX) & (pil < _HIDDEN_LIKELIHOOD)
    bare = (pil > _BARE_LIKELIHOOD) & (pel < _HIDDEN_LIKELIHOOD)
    if on.sum() < _MIN_ON_FRAMES or bare.sum() < _MIN_BARE_FRAMES:
        return None
    # The split with the most "on" frames before it and "bare" frames after it.
    split = int((np.cumsum(on) + np.cumsum(bare[::-1])[::-1]).argmax())
    seen = np.flatnonzero(on[:split + 1])
    return int(start) + int(seen[-1]) if len(seen) else None


def note_when_the_pellet_left(seg: Dict[str, Any], dlc_df) -> None:
    """Put pellet_last_on_frame on a segment the algorithm named no moment and
    no reach for (most_likely_reach reads it). Both windows call it where they
    work out the candidates."""
    if (dlc_df is None or PELLET_LAST_ON_KEY in seg
            or seg.get("interaction_frame") is not None or seg.get("causal_reach")):
        return
    seg[PELLET_LAST_ON_KEY] = pellet_last_on_frame(
        dlc_df, seg["start_frame"], seg["end_frame"])


def _reaches_before_the_pellet_left(seg, cands) -> List[Dict[str, Any]]:
    last_on = seg.get(PELLET_LAST_ON_KEY)
    if last_on is None:
        return []
    return [r for r in cands if r.get("start", 0) <= last_on + _START_SLACK]


# Why the picker starts on the reach it starts on (starting_reach_basis).
BASIS_EARLIER = "earlier_answer"
BASIS_CHECKER = "checker"
BASIS_ALGORITHM = "algorithm"
BASIS_INTERACTION = "nearest_interaction"
BASIS_PELLET_LEFT = "pellet_left"
BASIS_START_ONLY = "start_only"


def starting_reach_basis(seg: Dict[str, Any], record, cand_ids) -> Optional[str]:
    """Where relevant_reach's answer comes from, in its order, so a window can
    say what the reach on screen is: a call, or only somewhere to start. None
    when the pellet opens on no reach."""
    if opens_at_end(seg, record) or relevant_reach(seg, record, cand_ids) is None:
        return None
    hc = ((record or {}).get("human") or {}).get("causal_reach")
    if hc and hc.get("start") is not None and hc.get("end") is not None:
        return BASIS_EARLIER
    if (seg.get(SUGGESTION_KEY) or {}).get("reach"):
        return BASIS_CHECKER
    if seg.get("causal_reach"):
        return BASIS_ALGORITHM
    if seg.get("interaction_frame") is not None:
        return BASIS_INTERACTION
    if callable(cand_ids):
        cand_ids = cand_ids(seg)
    reaches = seg.get("all_reaches") or []
    cands = [r for r in reaches if cand_ids is None or r.get("reach_id") in cand_ids]
    return (BASIS_PELLET_LEFT if _reaches_before_the_pellet_left(seg, cands or reaches)
            else BASIS_START_ONLY)


# ---------------------------------------------------------------------------
# A checker's suggestion: what the pickers start on, never an answer
# ---------------------------------------------------------------------------
#
# WHY: pellets the algorithm could not decide are looked at by automatic
# checkers before a person sees them. Their verdict is a SUGGESTION: it saves
# the person clicks when it is right, and it must never count as an answer.
# So it lives in its own file beside the review records (one per video), it is
# read by the two triage windows through the functions below and by nothing
# else, it only changes what the pickers START on, and the saved record does
# not say a suggestion was shown: a saved answer is the person's, whatever the
# window started on. Deleting the file puts the windows back as they were.

SUGGESTION_KEY = "suggestion"          # the key on a pellet of build_segment_list
SUGGESTIONS_DIRNAME = "triage_suggestions"
SUGGESTION_FILE_TYPE = "triage_suggestions"
SUGGESTION_SOURCE = "checker"
SUGGESTABLE_OUTCOMES = OUTCOMES_WITHOUT_A_REACH + TOUCHED_OUTCOMES


def suggestions_dir() -> Optional[Path]:
    """The folder of the suggestion files (beside the review records), or
    None when no records root is configured."""
    try:
        from .causal_review_io import _default_index_dir
        base = _default_index_dir()
    except Exception:
        return None
    return (Path(base) / SUGGESTIONS_DIRNAME) if base else None


def suggestion_path(video_stem: str, directory=None) -> Optional[Path]:
    directory = Path(directory) if directory is not None else suggestions_dir()
    if directory is None:
        return None
    return directory / ("%s_triage_suggestions.json" % video_stem)


def load_suggestions(video_stem: str, directory=None) -> List[Dict[str, Any]]:
    """The suggestions on file for a video; an empty list when there is no
    file or it cannot be used. Never raises: a broken suggestion file must
    not keep a person from answering."""
    path = suggestion_path(video_stem, directory)
    try:
        if path is None or not path.is_file():
            return []
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(doc, dict) or doc.get("type") != SUGGESTION_FILE_TYPE
                or doc.get("video_stem") != video_stem):
            logger.warning("%s: not a suggestion file for this video; ignored", path)
            return []
        return [s for s in (doc.get("suggestions") or []) if isinstance(s, dict)]
    except Exception as exc:
        logger.warning("%s: suggestion file unreadable (%s); ignored", path, exc)
        return []


def _usable_suggestion(seg: Dict[str, Any], sug: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``sug`` as the pickers use it on ``seg``, or None when it does not
    apply. It applies only where it cannot mislead:

    - its frames are exactly this pellet's (a suggestion made on other cuts is
      another pellet's);
    - the pellet is not back from the hand-score check (there the algorithm's
      own call is what the window offers, outcome_default);
    - its outcome is one a checker may suggest, and where the algorithm
      committed an outcome (only the reach is asked) it is that outcome;
    - a touched outcome names exactly one of the pellet's detected reaches,
      and an untouched one names none."""
    if seg.get("is_boundary") or is_bench_mismatch(seg.get("flag_reason")):
        return None
    span = sug.get("segment_span") or {}
    try:
        if (int(span.get("start")), int(span.get("end"))) != (
                int(seg["start_frame"]), int(seg["end_frame"])):
            return None
    except (TypeError, ValueError, KeyError):
        return None
    outcome = sug.get("outcome")
    if outcome not in SUGGESTABLE_OUTCOMES:
        return None
    if seg.get("outcome") in KNOWN_OUTCOMES and outcome != seg.get("outcome"):
        return None
    cr = sug.get("causal_reach")
    reach = None
    if outcome in OUTCOMES_WITHOUT_A_REACH:
        if cr:
            return None
    else:
        try:
            a, b = int(cr["start"]), int(cr["end"])
        except (TypeError, ValueError, KeyError):
            return None
        hits = [r for r in (seg.get("all_reaches") or [])
                if (r.get("start"), r.get("end")) == (a, b)]
        if len(hits) != 1:
            return None
        reach = hits[0]
    return {"outcome": outcome, "reach": reach, "source": SUGGESTION_SOURCE,
            "agreement": str(sug.get("agreement") or "").strip()}


def attach_suggestions(segment_list, suggestions) -> int:
    """Put each usable suggestion on its pellet (``seg[SUGGESTION_KEY]``) and
    return how many were placed. A pellet with two suggestions gets none."""
    placed = 0
    for seg in segment_list or []:
        seg.pop(SUGGESTION_KEY, None)
        usable = [u for u in (_usable_suggestion(seg, s) for s in suggestions or [])
                  if u is not None]
        if len(usable) == 1:
            seg[SUGGESTION_KEY] = usable[0]
            placed += 1
    return placed


def attach_video_suggestions(segment_list, video_stem: str, other_cuts=None,
                             directory=None) -> int:
    """What both windows call once a video's pellets are built: put the
    video's suggestions on its OPEN pellets and return how many were placed.
    None is placed when the algorithm's files describe other cuts
    (build_segment_list's second value): nothing of theirs is shown then."""
    for seg in segment_list or []:
        seg.pop(SUGGESTION_KEY, None)
    if other_cuts or not video_stem:
        return 0
    suggestions = load_suggestions(video_stem, directory)
    if not suggestions:
        return 0
    open_segs = [seg for seg in segment_list or [] if is_triaged(seg)]
    return attach_suggestions(open_segs, suggestions)


def suggestion_label(seg: Dict[str, Any]) -> str:
    """The line a window shows where its pickers start on a suggestion
    ("" when the pellet has none)."""
    s = seg.get(SUGGESTION_KEY)
    if not s:
        return ""
    r = s.get("reach")
    what = ("reach %s (frames %s-%s)" % (r.get("reach_id", "?"), r["start"], r["end"])
            if r else "no reach")
    agree = " (%s)" % s["agreement"] if s.get("agreement") else ""
    return "Suggested by checker%s: %s, %s. Not an answer until you save." % (
        agree, s["outcome"], what)


def is_suggestion_as_shown(seg: Dict[str, Any], record) -> bool:
    """True when ``record`` says exactly what the pellet's suggestion says
    and nothing more (no note, no ignore window): what a window reads back
    from pickers that opened on a suggestion nobody has touched. Such a
    record is the checker's statement, not a person's; a window keeps it only
    when the person saves the pellet (the desktop's Prev/Next and its
    whole-review save read the pickers too, and must not turn a suggestion
    they merely showed into an answer)."""
    sug = seg.get(SUGGESTION_KEY)
    if not sug or not record:
        return False
    human = record.get("human") or {}
    if human.get("outcome") != sug.get("outcome"):
        return False
    hr, sr = human.get("causal_reach"), sug.get("reach")
    if bool(hr) != bool(sr):
        return False
    if sr and (hr.get("start"), hr.get("end")) != (sr.get("start"), sr.get("end")):
        return False
    answers = record.get("answers") or {}
    return not (record.get("notes") or answers.get("abnormal_ranges"))


def relevant_reach(seg: Dict[str, Any], record, cand_ids) -> Optional[Dict[str, int]]:
    """The reach the reviewer should open ON for a segment: the causal reach
    of the person's saved answer (``record``), else the algorithm's causal
    reach, else the most likely candidate (most_likely_reach). None only if
    the segment has no reaches. A checker's suggested reach comes after the
    person's answer and before everything else: it is what the reach picker
    starts on (reach_choices)."""
    if record:
        hc = (record.get("human") or {}).get("causal_reach")
        if hc and hc.get("start") is not None and hc.get("end") is not None:
            return {"start": int(hc["start"]), "end": int(hc["end"])}
    sr = (seg.get(SUGGESTION_KEY) or {}).get("reach")
    if sr:
        return {"start": int(sr["start"]), "end": int(sr["end"])}
    cr = seg.get("causal_reach")
    if cr:
        return {"start": int(cr["start"]), "end": int(cr["end"])}
    ml = most_likely_reach(seg, cand_ids)
    if ml is not None:
        return {"start": int(ml["start"]), "end": int(ml["end"])}
    return None


def opens_at_end(seg: Dict[str, Any], record) -> bool:
    """An 'untouched' call is judged by where the pellet is at the END of its
    segment, so it opens there -- whether or not the mouse reached. A reach the
    reviewer has chosen for it still comes first (relevant_reach). A checker's
    suggestion stands in for the algorithm's call here: a suggested untouched
    opens at the end, a suggested reach opens on that reach."""
    hc = ((record or {}).get("human") or {}).get("causal_reach")
    if hc and hc.get("start") is not None:
        return False
    sug = seg.get(SUGGESTION_KEY)
    outcome = sug["outcome"] if sug else seg.get("outcome")
    return outcome in OUTCOMES_WITHOUT_A_REACH


# Frames shown either side of the relevant reach.
WINDOW_PAD = 45
# How many frames before a reach's start every view of it lands: opening a
# pellet, tapping the reach on the phone, selecting it on the desktop. Short on
# purpose: a long run-up can put other reaches in front of the one that matters.
REACH_RUN_UP = 2


def reach_view_frame(reach_start, seg: Dict[str, Any], n_frames: int) -> int:
    """The frame a reach is shown at: REACH_RUN_UP frames before its start,
    kept inside the segment and the video."""
    last = int(seg["end_frame"])
    if n_frames > 0:
        last = min(last, n_frames - 1)
    first = max(0, int(seg["start_frame"]))
    return max(first, min(last, int(reach_start) - REACH_RUN_UP))


def segment_window(seg: Dict[str, Any], record, cand_ids, n_frames: int,
                   pad: int = WINDOW_PAD) -> Tuple[int, int]:
    """Absolute frame range to frame for a segment: the RELEVANT REACH plus a
    few frames each side, clamped to the segment: touched -> causal reach;
    miss/triaged -> the most likely reach; untouched -> the segment's end."""
    sf, ef = int(seg["start_frame"]), int(seg["end_frame"])
    reach = None if opens_at_end(seg, record) else relevant_reach(seg, record, cand_ids)
    if reach is None:
        # No reaches at all -> frame the segment-CHANGING move (the tray cycle
        # at the segment end): open ~30 frames before it.
        lead = 30
        return (max(sf, ef - lead - pad), min(n_frames - 1, ef + 15))
    return (max(sf, min(reach["start"] - pad, ef)),
            max(sf, min(reach["end"] + pad, ef)))


def opening_frame(seg: Dict[str, Any], record, cand_ids, n_frames: int,
                  pad: int = WINDOW_PAD) -> int:
    """The frame a pellet opens on: the relevant reach's view
    (reach_view_frame, the same frame choosing that reach shows), or ~30 frames before the segment's end for an untouched call or a segment
    with no reaches; inside the segment's window (segment_window)."""
    reach = None if opens_at_end(seg, record) else relevant_reach(seg, record, cand_ids)
    if reach is not None:
        return reach_view_frame(reach["start"], seg, n_frames)
    lo, hi = segment_window(seg, record, cand_ids, n_frames, pad)
    lo = max(0, int(lo))
    hi = max(lo, min(n_frames - 1, int(hi)))
    return max(lo, min(hi, int(seg["end_frame"]) - 30))


def untouched_frame(seg: Dict[str, Any], n_frames: int) -> int:
    """The frame an untouched call opens on (opening_frame), for a pellet
    whatever it was called: where the view goes when the reviewer answers
    that nothing did it."""
    as_untouched = {**seg, "outcome": "untouched", SUGGESTION_KEY: None}
    return opening_frame(as_untouched, None, None, n_frames)


# ---------------------------------------------------------------------------
# An answer that cannot count
# ---------------------------------------------------------------------------

def answer_check(record: Dict[str, Any], human_segmentation: bool) -> Tuple[Optional[str], bool]:
    """(problem, recorded) for an answer about to be kept.

    - (None, True): nothing wrong.
    - (problem, True): a causal reach outside this segment's frames -- the
      person saw that reach touch the pellet, so the CUTS are in doubt, not
      the answer. It is recorded as given, and the video goes to
      re-segmentation on its own once saved (the return scan and the review
      gate route it there, causal_review_io.reach_outside_answers). The
      caller tells the person.
    - (problem, False): the answer cannot count for this segment (answer_problem)
      and is never recorded: the pipeline would drop it later without a word,
      and when the event belongs to another pellet the right action is to
      escalate the cuts, not to answer."""
    from .causal_review_io import answer_problem, answer_sends_to_reseg
    problem = answer_problem(record, human_segmentation=human_segmentation)
    if problem and answer_sends_to_reseg(record, human_segmentation=human_segmentation):
        return problem, True
    if problem:
        return problem, False
    return None, True


RESEG_NOTE = ("Your answer is recorded. Because of it this video will go to "
              "re-segmentation automatically once you save; after the cuts are "
              "fixed it comes back to triage.")


# ---------------------------------------------------------------------------
# A video's pellets
# ---------------------------------------------------------------------------

def load_algo_files(folder: Path, stem: str) -> Dict[str, Dict[str, Any]]:
    """The four algorithm files of a video in ``folder`` (a queue bundle),
    each {} when absent: segments (or the older segmentation file), reaches,
    outcomes, assignments."""
    folder = Path(folder)

    def _try_load(suffix: str) -> Dict[str, Any]:
        path = folder / f"{stem}{suffix}"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    segments = _try_load("_segments.json") or _try_load("_segmentation.json")
    return {"segments": segments,
            "reaches": _try_load("_reaches.json"),
            "outcomes": _try_load("_pellet_outcomes.json"),
            "assignments": _try_load("_reach_assignments.json")}


def build_segment_list(segments_data, reaches_data, outcomes_data,
                       assignments_data) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The video's pellets as the review shows them, and the reason the
    algorithm's files describe other cuts (None when they do not).

    The cuts come from the segments file and nowhere else. An old review's
    ``manual_segmentation`` block is history only: the save carries it along
    unchanged (causal_review_io.save_causal_review), and nothing reads it.

    The algorithm's files may describe OTHER cuts than the segments file (a
    person re-cut the video in the re-segmentation queue and the pipeline has
    not run on the new cuts yet): their per-segment results are then another
    pellet's (causal_review_io.algo_files_on_other_cuts says why). None of
    them is used: every pellet is open (no algorithm call to agree with), and
    each pellet's reaches are the detected reaches inside its own frames.

    Returns ([], None) when the segments file names fewer than two cuts."""
    from .causal_review_io import algo_files_on_other_cuts, pellet_span
    segments_data = segments_data or {}
    reaches_data = reaches_data or {}
    outcomes_data = outcomes_data or {}
    assignments_data = assignments_data or {}

    boundaries: List[int] = []
    if "boundaries" in segments_data:
        for b in segments_data["boundaries"]:
            if isinstance(b, dict):
                boundaries.append(int(b.get("frame", b.get("index", 0))))
            else:
                boundaries.append(int(b))
    elif "segments" in segments_data:
        for s in segments_data["segments"]:
            sf = s.get("start_frame")
            ef = s.get("end_frame")
            if sf is not None and ef is not None:
                if not boundaries:
                    boundaries.append(int(sf))
                boundaries.append(int(ef) + 1)

    if len(boundaries) < 2:
        return [], None

    n_segments = len(boundaries) - 1
    other_cuts = algo_files_on_other_cuts(segments_data, reaches_data)

    outcomes_by_seg: Dict[int, Dict] = {}
    for seg in ([] if other_cuts else outcomes_data.get("segments", [])):
        sn = seg.get("segment_num")
        if sn is not None:
            outcomes_by_seg[int(sn)] = seg

    assignments_by_seg: Dict[int, List[Dict]] = {}
    for r in ([] if other_cuts else assignments_data.get("reaches", [])):
        sn = r.get("segment_num")
        if sn is not None:
            assignments_by_seg.setdefault(int(sn), []).append(r)

    # Raw reaches (from the reach detector) grouped by segment. Flatten both
    # storage formats to one list first.
    raw_reaches_by_seg: Dict[int, List[Dict]] = {}
    _all_raw: List[Dict] = []
    if isinstance(reaches_data.get("reaches"), list):
        _all_raw = list(reaches_data["reaches"])            # flat (v8+)
    elif isinstance(reaches_data.get("segments"), list):
        for _s in reaches_data["segments"]:                # nested
            _all_raw.extend(_s.get("reaches", []))

    if isinstance(reaches_data.get("reaches"), list) or other_cuts:
        # Flat reach list -- or a nested one made on other cuts, whose
        # grouping is another pellet's: each reach goes to the segment
        # whose window contains its midpoint.
        for r in _all_raw:
            mid = (int(r.get("start_frame", 0)) + int(r.get("end_frame", 0))) // 2
            for seg_idx in range(n_segments):
                if boundaries[seg_idx] <= mid < boundaries[seg_idx + 1]:
                    raw_reaches_by_seg.setdefault(seg_idx + 1, []).append(r)
                    break
    elif isinstance(reaches_data.get("segments"), list):
        # Nested format on the algo's own boundaries: trust the detector's
        # per-segment grouping.
        for seg in reaches_data["segments"]:
            sn = seg.get("segment_num")
            if sn is not None:
                raw_reaches_by_seg[int(sn)] = seg.get("reaches", [])

    out: List[Dict[str, Any]] = []
    for seg_idx in range(n_segments):
        seg_num = seg_idx + 1
        # The one definition of a pellet's frames (pellet_span): the frames
        # saved on every answer, and the frames the gate and the results step
        # match answers against.
        start_frame, end_frame = pellet_span(boundaries, seg_idx)

        # The segmenter emits one segment per pellet presentation and drops
        # the pre/post no-pellet brackets, so EVERY segment is a real pellet
        # segment and gets the full review flow. In the segmenter's numbering,
        # segment N == pellet N.
        is_boundary = False
        pellet_num = seg_num

        outcome_info = outcomes_by_seg.get(seg_num, {})
        # On other cuts every pellet is open: "triaged" is the code for an
        # outcome the person must call (outcome_uncertain below).
        outcome = "triaged" if other_cuts else outcome_info.get("outcome")
        interaction_frame = outcome_info.get("interaction_frame")
        flagged = bool(outcome_info.get("flagged_for_review", False))
        # Why something outside the pipeline sent this pellet back
        # (mousereach-route-to-queue); shown in the triage banner.
        flag_reason = outcome_info.get("flag_reason") if flagged else None

        causal_reach = None
        for ar in assignments_by_seg.get(seg_num, []):
            if ar.get("is_causal"):
                causal_reach = {
                    "start": int(ar["start_frame"]),
                    "end": int(ar["end_frame"]),
                    "reach_id": ar.get("reach_id"),
                    "label": ar.get("label"),
                }
                break

        # All reaches in this segment (for the reach picker) -- only those
        # inside the segment's own frames. WHY: the reach file's grouping
        # puts reaches made before the first pellet arrived into segment 1,
        # and the picker offered them as answers for pellet 1 -- answers the
        # tool then refuses (answer_problem).
        all_reaches = []
        for r in reaches_in_frames(raw_reaches_by_seg.get(seg_num, []),
                                   start_frame, end_frame):
            all_reaches.append({
                "start": int(r.get("start_frame", 0)),
                "end": int(r.get("end_frame", 0)),
                "reach_id": r.get("reach_id"),
            })

        # Two independent triage axes (mutually exclusive in practice):
        #   outcome_uncertain -> algo-3 could not call the OUTCOME (== "triaged").
        #   reach_uncertain   -> algo-3 committed a touched outcome but algo-4
        #     pinned NO causal reach.
        outcome_uncertain = (outcome == "triaged") or flagged
        reach_uncertain = (outcome in TOUCHED_OUTCOMES) and (causal_reach is None)

        out.append({
            "segment_num": seg_num,
            "pellet_num": pellet_num,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "is_boundary": is_boundary,
            "outcome": outcome,
            "interaction_frame": interaction_frame,
            "flagged": flagged,
            "flag_reason": flag_reason,
            "outcome_uncertain": outcome_uncertain,
            "reach_uncertain": reach_uncertain,
            "causal_reach": causal_reach,
            "all_reaches": all_reaches,
        })
    return out, other_cuts


def is_triaged(seg: Dict) -> bool:
    """A segment needs human triage: the algo could not call the outcome
    (outcome_uncertain) or committed a touched outcome with no causal reach
    (reach_uncertain)."""
    return bool(seg.get("outcome_uncertain") or seg.get("reach_uncertain"))


def triaged_indices(segment_list) -> List[int]:
    """Indices of the triaged segments, in order."""
    return [i for i, s in enumerate(segment_list or []) if is_triaged(s)]


# ---------------------------------------------------------------------------
# Answers already given
# ---------------------------------------------------------------------------

def segment_answered(seg, records) -> bool:
    """A person's saved answer covers this segment (matched by its frames,
    restore_review_for_segments). It stands whatever the algorithm has said
    since: a person's answer is what happened in those frames. A changed
    algorithm call must not re-open it, or reviewers would be asked again
    about pellets they had answered.

    A record counts only when it is an answer (is_answered, the one
    definition): a pellet saved with no outcome picked stays open."""
    from .causal_review_io import is_answered
    return is_answered((records or {}).get(seg["segment_num"]))


def review_complete(records) -> bool:
    """Every segment record is an answer (is_answered). A re-segmentation save
    that leaves this true releases the video by itself. WHY is_answered and not
    "has an outcome": a pellet left with no outcome picked is saved with the
    algorithm's "triaged" in its outcome, and the old test released videos
    that still held such a pellet."""
    from .causal_review_io import is_answered
    return bool(records) and all(is_answered(r) for r in records)


def open_triaged_indices(indices, segments, records) -> list:
    """The triaged segments a person has NOT already answered -- the only ones
    triage walks (answered pellets kept being shown when a video came back
    for new ones)."""
    return [i for i in indices if not segment_answered(segments[i], records)]


def ground_truth_answered(stem, dirs, current_segments, human: bool) -> set:
    """Current pellet numbers ground truth has answered on unchanged frames
    (triage_status.gt_resolved_segments, ground truth in ``dirs`` first, then
    the corpus index). Empty when there is none or it cannot be read."""
    try:
        from .triage_status import gt_resolved_segments
        return set(gt_resolved_segments(stem, extra_dirs=tuple(dirs or ()),
                                        current_segments=current_segments or None,
                                        human_segmentation=human)[1])
    except Exception:
        return set()


def segmentation_is_human(segments_data) -> bool:
    """The current cuts were made by a person (the matching takes a person's
    cuts as made, however short). A person's confirmation of the cuts counts
    the same (causal_review_io.cuts_taken_as_made)."""
    from .causal_review_io import cuts_taken_as_made
    return cuts_taken_as_made(segments_data)


class RestoredReview(NamedTuple):
    """What a video's saved review copies put back (restore_saved_review)."""
    records: Dict[int, Dict[str, Any]]   # current segment number -> answer
    unmatched: List[Dict[str, Any]]      # earlier answers placed on no segment
    notes: List[str]                     # what the restore could not use, in words
    history_doc: Dict[str, Any]          # the review document without its segments
    current: List[Dict[str, Any]]        # the current segments as the matching sees them
    human: bool                          # the cuts were made by a person
    # Pellets a re-cut sent back to be asked again (recut_voided_segments):
    # open although ``records`` may hold an answer for them.
    asked_again: frozenset = frozenset()


def restore_saved_review(video_stem, candidates, segment_list,
                         segments_data) -> RestoredReview:
    """Read EVERY copy of the video's review -- in ``candidates`` (the bundle,
    the folder beside the video) and the durable copy -- and put each saved
    answer back on the CURRENT segment whose frames it covers, as the release
    check and the results step match it, never by segment number, which a
    re-cut reassigns. Placeholders (reviewed: False) do not count as done;
    answers that match no segment are carried, never applied.

    WHY every copy: taking the first copy that has any records and never
    reading the durable one would start a bundle opened without a working
    copy empty, and the save would overwrite the durable copy's earlier
    answers with "not reviewed" placeholders."""
    from .causal_review_io import (merge_review_copies, recut_keys,
                                   recut_voided_segments,
                                   restore_review_for_segments, review_copies)
    copies = review_copies(video_stem, list(candidates))
    _cut = recut_keys(segments_data)
    current = [dict({"segment_num": s["segment_num"],
                     "start_frame": s.get("start_frame"),
                     "end_frame": s.get("end_frame")}, **_cut)
               for s in segment_list]
    human = segmentation_is_human(segments_data)
    doc, merge_notes = merge_review_copies(copies, current, human_segmentation=human)
    history = {k: v for k, v in (doc or {}).items() if k != "segments"}
    records: Dict[int, Dict[str, Any]] = {}
    unmatched: List[Dict[str, Any]] = []
    notes: List[str] = []
    if doc is not None:
        records, unmatched, rnotes = restore_review_for_segments(
            doc, current, human_segmentation=human)
        notes = list(dict.fromkeys(list(merge_notes) + list(rnotes)))
        for n in notes:
            logger.debug("review restore %s: %s", video_stem, n)
    asked = (recut_voided_segments(doc, current, human_segmentation=human)
             if doc is not None else set())
    return RestoredReview(records, unmatched, notes, history, current, human,
                          frozenset(asked))


def open_pellets(triaged, segment_list, restored: RestoredReview, video_stem,
                 candidates) -> List[int]:
    """The triaged pellets triage walks: those no person has answered, those a
    re-cut sent back to be asked again (restored.asked_again), and
    never one ground truth already answered on these same frames (a person's
    answer about the correct pellet is never asked again;
    triage_status.gt_resolved_segments, the rule the release check applies)."""
    unanswered = set(open_triaged_indices(triaged, segment_list, restored.records))
    still_open = [i for i in triaged
                  if i in unanswered
                  or segment_list[i]["segment_num"] in restored.asked_again]
    if len(still_open) < len(triaged):
        logger.debug("review restore %s: %d answered pellet(s) not walked",
                     video_stem, len(triaged) - len(still_open))
    if still_open:
        gt_done = ground_truth_answered(video_stem, candidates, restored.current,
                                        restored.human)
        if gt_done:
            still_open = [i for i in still_open
                          if segment_list[i]["segment_num"] not in gt_done]
    return still_open


# ---------------------------------------------------------------------------
# Why a pellet was sent, and what the pickers start on
# ---------------------------------------------------------------------------

def candidate_reach_ids(seg: Dict, dlc_df, cv_state=None, cv_valid=None):
    """Reach ids algo-4's reduction could NOT rule out as misses for this
    triaged segment -- the few the reviewer should actually consider (the
    rest provably never moved the pellet, so they can't be causal). Returns
    None when it can't be computed (no pose, no reaches, the reduction
    failed), so the caller falls back to showing all reaches."""
    if dlc_df is None:
        return None
    all_reaches = seg.get("all_reaches") or []
    if not all_reaches:
        return None
    seg_reaches = [
        {"reach_id": r.get("reach_id"), "start_frame": r["start"], "end_frame": r["end"]}
        for r in all_reaches if r.get("reach_id") is not None
    ]
    if not seg_reaches:
        return None
    try:
        from mousereach.assignment.v2.triage_reduction import reduce_triaged_segment
        outcome_known = seg.get("outcome") in TOUCHED_OUTCOMES
        labels, _ = reduce_triaged_segment(
            dlc_df, int(seg["start_frame"]), int(seg["end_frame"]),
            seg_reaches, outcome_known=bool(outcome_known),
            cv_state=cv_state, cv_valid=cv_valid)
        return {rid for rid, lab in labels.items() if lab != "miss"}
    except Exception:
        return None


def segment_triage(seg: Dict, cand_ids) -> Tuple[str, List[Dict]]:
    """Classify WHY this segment is triaged and return (kind, candidates):

      reach_uncertain   -- outcome is algo-committed; the causal reach is
                           open. candidates = reaches algo-4 couldn't rule
                           out as misses.
      outcome_uncertain -- exactly one candidate reach survives, so the
                           causal reach is effectively pinned; the outcome
                           is open. candidates = [that reach].
      both_uncertain    -- outcome unknown AND zero or >1 candidate reaches
                           -- both are open.

    ``cand_ids`` is candidate_reach_ids's answer (None: every reach).
    candidates is a list of the seg's reach dicts ({start,end,reach_id})."""
    all_reaches = seg.get("all_reaches") or []
    if cand_ids is None:
        cands = list(all_reaches)
    else:
        cands = [r for r in all_reaches if r.get("reach_id") in cand_ids] or list(all_reaches)
    if seg.get("outcome") in KNOWN_OUTCOMES:
        kind = "reach_uncertain"
    elif len(cands) == 1:
        kind = "outcome_uncertain"
    else:
        kind = "both_uncertain"
    return kind, cands


def requires_outcome_pick(kind: str) -> bool:
    """The outcome is an open question for this kind (the picker starts on
    the sentinel unless outcome_default says otherwise)."""
    return kind in ("outcome_uncertain", "both_uncertain")


def outcome_default(seg: Dict, require_pick: bool) -> Tuple[bool, Optional[str]]:
    """What the outcome picker offers first: (offers_sentinel, preselected).

    require_pick: an outcome-uncertain / both-uncertain segment is only
    resolved once the reviewer actively chooses (we never default to a
    concrete outcome they didn't pick) -- EXCEPT a hand-score mismatch (the
    bench check sent a finished pellet back because the hand-scored sheet
    disagrees): the algorithm did commit an outcome, and it is usually the one
    that is right, so it is pre-selected and "Save + Next" then means "the
    algorithm was right". A pellet the algorithm itself could not decide keeps
    the sentinel: there is no outcome to offer.

    A checker's suggestion (attach_suggestions) is pre-selected where the
    outcome is asked. The sentinel stays in the list, and nothing is recorded
    until the person saves.

    ``preselected`` None means the sentinel when one is offered, else the
    first choice."""
    current = seg.get("outcome", "")
    sug = seg.get(SUGGESTION_KEY)
    if sug and require_pick and sug.get("outcome") in OUTCOME_CHOICES:
        return True, sug["outcome"]
    algo_default = (current in OUTCOME_CHOICES
                    and is_bench_mismatch(seg.get("flag_reason")))
    sentinel = bool(require_pick and not algo_default)
    pre = current if ((not require_pick or algo_default)
                      and current in OUTCOME_CHOICES) else None
    return sentinel, pre


class ReachChoices(NamedTuple):
    """The reach picker's list (reach_choices)."""
    ordered: List[Dict]     # candidates first, then the ruled-out ones
    n_candidates: int
    best: Optional[int]     # index in ``ordered`` of the reach nearest the interaction frame
    default: Optional[int]  # index picked when the panel opens; None: "no reach"
    suggested: Optional[int] = None  # index of the checker's suggested reach


def reach_choices(seg: Dict, cand_ids, record=None) -> ReachChoices:
    """The reaches the picker lists and what it starts on.

    Candidates = reaches algo-4's reduction could not rule out as misses; the
    reviewer normally only needs these. But the narrowing can be wrong (it
    ruled out the TRUE reach), so the ruled-out reaches are listed too, after
    them. ``best`` is the candidate nearest the known interaction frame.
    ``default``, picked when the pellet opens, is the reach the view opens on
    (relevant_reach), so what is selected is what is shown; none when the
    pellet opens at the segment's end (opens_at_end)."""
    all_reaches = seg.get("all_reaches", []) or []
    if cand_ids is not None:
        candidate = [r for r in all_reaches if r.get("reach_id") in cand_ids]
        other = [r for r in all_reaches if r.get("reach_id") not in cand_ids]
    else:
        candidate, other = list(all_reaches), []
    if not candidate:
        candidate, other = list(all_reaches), []
    ordered = candidate + other
    n_cand = len(candidate)
    ifr = seg.get("interaction_frame")
    best = None
    if ifr is not None and candidate:
        best = min(range(n_cand),
                   key=lambda j: min(abs(candidate[j]["start"] - ifr),
                                     abs(candidate[j]["end"] - ifr)))
    default = None
    chosen = (None if opens_at_end(seg, record)
              else relevant_reach(seg, record, cand_ids))
    if chosen is not None:
        default = next((i for i, r in enumerate(ordered)
                        if (r.get("start"), r.get("end")) == (chosen["start"], chosen["end"])),
                       None)
    sug = seg.get(SUGGESTION_KEY)
    suggested = None
    if sug:
        sr = sug.get("reach")
        if sr is not None:
            suggested = next((i for i, r in enumerate(ordered) if r is sr or (
                r.get("start"), r.get("end")) == (sr.get("start"), sr.get("end"))), None)
    return ReachChoices(ordered, n_cand, best, default, suggested)


# ---------------------------------------------------------------------------
# The record an answer becomes
# ---------------------------------------------------------------------------

def snap_to_detected_reach(start, end, all_reaches):
    """A manually-typed [start, end] causal reach, as recorded: the detected
    reach it IS ({start, end, reach_id}) when one covers most of the typed
    frames (causal_review_io.typed_reach_match), otherwise the typed frames
    themselves -- a reach the detector missed, which the results step adds
    to the reach list with these frames (truth_resolver). Either way the
    frames the person typed are kept as ``typed`` for the record.

    A detected reach touching the typed frames by a single frame is not
    taken instead, as an answer could land on the wrong reach."""
    from .causal_review_io import typed_reach_match
    s, e = int(start), int(end)
    r = typed_reach_match(s, e, all_reaches)
    if r is not None:
        return {"start": r["start"], "end": r["end"], "reach_id": r.get("reach_id"),
                "typed": [s, e]}
    return {"start": s, "end": e, "typed": [s, e]}


def triage_record(seg: Dict[str, Any], kind: Optional[str], *,
                  outcome_text: Optional[str] = None,
                  reach_pick: Optional[Dict[str, Any]] = None,
                  pinned_reach: Optional[Dict[str, Any]] = None,
                  abnormal_ranges=None,
                  notes: str = "",
                  bounds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The record a triage answer on ``seg`` becomes.

    ``kind`` is segment_triage's; ``outcome_text`` what the outcome picker
    shows (OUTCOME_PICK_SENTINEL or None: nothing picked); ``reach_pick`` the
    reach picked ({start, end, reach_id[, typed]}, None for "no reach");
    ``pinned_reach`` the one candidate an outcome-uncertain pellet pins;
    ``abnormal_ranges`` the ignore windows; ``bounds`` the causal reach's
    first and last frame as the person confirmed them by naming the reach
    (None when no reach is named) -- used only when the answer has a causal
    reach.

    The recorded shape is the same for every kind (human outcome + human
    causal reach), so the kinematics bridge is unaffected. A left-unanswered
    element stays 'triaged' -- we never fabricate a decision the reviewer
    didn't make."""
    from .causal_review_io import UNDECIDED_OUTCOMES, build_segment_record
    if seg["is_boundary"]:
        # Boundary segments auto-agree (no questions)
        return build_segment_record(
            segment_num=seg["segment_num"],
            pellet_num=None,
            algo_outcome=seg.get("outcome"),
            algo_causal_reach=seg.get("causal_reach"),
            algo_interaction_frame=seg.get("interaction_frame"),
            human_outcome=seg.get("outcome"),
            human_causal_reach=None,
            is_phantom=False,
            agreed=True,
            answers={"is_boundary": True},
            notes="",
            segment_span=segment_span(seg),
        )

    answers: Dict[str, Any] = {}
    human_outcome = seg.get("outcome")
    human_causal_reach = seg.get("causal_reach")
    is_phantom = False
    agreed = True
    answers["triage_kind"] = kind

    if kind == "reach_uncertain":
        # Outcome is algo-committed; the reviewer pins the causal reach.
        picked = reach_pick
        if picked is not None:
            human_causal_reach = picked
            answers["causal_pick"] = picked
            if picked != seg.get("causal_reach"):
                agreed = False
        # Outcome override: correct the algo-confirmed outcome if it's wrong;
        # an unchanged picker keeps the algo outcome.
        otxt = outcome_text
        if otxt and otxt != OUTCOME_PICK_SENTINEL and otxt != seg.get("outcome"):
            human_outcome = otxt
            agreed = False
            answers["outcome_override"] = otxt
            if otxt == "untouched":
                human_causal_reach = None
        else:
            human_outcome = seg.get("outcome")

    elif kind == "outcome_uncertain":
        # Causal reach is pinned (reach picker defaults to it); the reviewer
        # says what it did, and may override the reach too.
        pinned = pinned_reach
        rpick = reach_pick
        human_causal_reach = rpick if rpick is not None else pinned
        if rpick is not None and rpick != pinned:
            answers["reach_override"] = rpick
            agreed = False
        picked = outcome_text
        if picked and picked != OUTCOME_PICK_SENTINEL:
            human_outcome = picked
            agreed = False  # the algo could not call the outcome; the human did
            answers["outcome_pick"] = picked
            if picked == "untouched":
                human_causal_reach = None

    elif kind == "both_uncertain":
        # Neither known: outcome first (untouched => no causal reach), else
        # the reviewer also pins which reach acted.
        picked = outcome_text
        if picked and picked != OUTCOME_PICK_SENTINEL:
            human_outcome = picked
            agreed = False
            answers["outcome_pick"] = picked
            if picked == "untouched":
                human_causal_reach = None
            else:
                human_causal_reach = reach_pick
                answers["causal_pick"] = human_causal_reach

    # Ignore windows: frame ranges where a NON-reach event moved the pellet.
    # Recorded alongside the normal reach scoring (misses stay misses). If no
    # reach is affirmed causal but a window is set, the pellet's displacement
    # was not reach-caused -> the segment outcome is abnormal_exception (a
    # human-only, non-evaluable class, excluded from causal-reach kinematics).
    abnormal_ranges = list(abnormal_ranges or [])
    if abnormal_ranges:
        answers["abnormal_ranges"] = abnormal_ranges
        if human_causal_reach is None:
            human_outcome = "abnormal_exception"
            human_causal_reach = None
            if seg.get("outcome") not in ("abnormal", "abnormal_exception"):
                agreed = False

    # No outcome picked: the pellet is NOT answered, and the record says so,
    # so the video stays in triage until someone picks one. WHY: saved as it
    # was -- the algorithm's 'triaged' in the outcome and nothing marking it
    # open -- it counted as an answer and the video was filed with a pellet
    # nobody decided (causal_review_io.is_answered).
    if human_outcome in UNDECIDED_OUTCOMES:
        answers["reviewed"] = False

    # The explicit call on every reach of this segment and the causal
    # reach's checked frames (causal_review_io.REACH_CALLS_KEY).
    return build_segment_record(
        segment_num=seg["segment_num"],
        pellet_num=seg["pellet_num"],
        algo_outcome=seg.get("outcome"),
        algo_causal_reach=seg.get("causal_reach"),
        algo_interaction_frame=seg.get("interaction_frame"),
        human_outcome=human_outcome,
        human_causal_reach=human_causal_reach,
        is_phantom=is_phantom,
        agreed=agreed,
        answers=answers,
        notes=(notes or "").strip(),
        segment_span=segment_span(seg),
        segment_reaches=seg.get("all_reaches") or [],
        causal_reach_bounds=bounds if human_causal_reach is not None else None,
    )


# ---------------------------------------------------------------------------
# The check before saving an answer the algorithm AND the tray sheet contradict
# ---------------------------------------------------------------------------

class DoubleCheck(NamedTuple):
    """An answer to ask about once more before saving (double_check)."""
    text: str
    human: str
    algo: str
    hand: Any


def double_check(record: Dict[str, Any], review_records, outcomes_data,
                 video_stem: str = "") -> Optional[DoubleCheck]:
    """None to save ``record`` as usual; otherwise the question to put to the
    person ("Keep my answer" / "Take another look") before saving it.

    WHY: answers that look like fatigue errors were found among filed
    pellets -- "retrieved" where both the algorithm and the tray sheet's
    hand score said displaced. The person watching the video outranks
    both, so this never blocks or changes an answer; it only asks once
    more before saving one that BOTH readings contradict. The decision
    lives in review/double_disagreement.py. An answer already kept once is
    marked again here and not asked about (answers["double_disagreement"]).
    No hand score to compare with: None, and one console line says the check
    did not run.

    The hand score is the one the pipeline kept in this video's outcomes
    file when it compared the video with the sheet (hand_scores.record,
    under "hand_scores")."""
    from . import double_disagreement as dd
    if not record or (record.get("answers") or {}).get("is_boundary"):
        return None
    human = (record.get("human") or {}).get("outcome")
    algo = (record.get("algo") or {}).get("outcome")
    seg_num = record.get("segment_num")
    answers = record.setdefault("answers", {})
    prev = dd.already_kept((review_records or {}).get(seg_num), human)
    if prev is not None:
        answers[dd.FIELD] = prev   # already asked about this same answer
        return None
    if not dd.disagrees_with_algorithm(human, algo):
        return None                # agrees with the algorithm (or it has none)
    from mousereach.watcher.hand_scores import pellet_of_record, score_from_outcomes
    # The pellet this answer is about: the record's own true_segment_num
    # when a person said the cuts number it wrongly; none at all when
    # another record of this video says so (pellet_of_record).
    pellet, why_not = pellet_of_record(record, review_records or {})
    hand = None
    if pellet is not None:
        hand, why_not = score_from_outcomes(outcomes_data, pellet)
    if hand is None:
        print(f"[!] Algorithm-and-sheet check not run for {video_stem} "
              f"segment {seg_num}: {why_not}")
        return None
    if not dd.double_disagreement(human, algo, hand):
        return None
    return DoubleCheck(dd.dialog_text(human, algo, hand), human, algo, hand)


def keep_answer(record: Dict[str, Any], question: DoubleCheck) -> None:
    """The person chose "Keep my answer": note it in the record so it can be
    audited later (answers["double_disagreement"])."""
    from . import double_disagreement as dd
    from . import causal_review_io as io
    record.setdefault("answers", {})[dd.FIELD] = dd.kept_record(
        question.human, question.algo, question.hand, io._get_timestamp())


# ---------------------------------------------------------------------------
# The save
# ---------------------------------------------------------------------------

class SavedReview(NamedTuple):
    """What write_review did."""
    path: Path                      # the working copy written
    segments: List[Dict[str, Any]]  # every record saved, in segment order
    reviewer: str
    reviewed_at: str
    problems: List[str]             # failures the save survived, as sentences
    index_error: Optional[str]      # the shared index was not updated, and why


def write_review(video_stem: str, review_dir: Path, algo_dir: Path,
                 segment_list, review_records, unmatched_answers=None,
                 segments_data=None, video_path: Optional[Path] = None,
                 in_queue_bundle: bool = True,
                 problems: Optional[List[str]] = None,
                 reviewer: Optional[str] = None) -> SavedReview:
    """Save a video's review: every segment's record in order (a "not
    reviewed" placeholder for a segment with no record), the review file
    beside ``review_dir`` and its durable copy (save_causal_review), then the
    corpus index (update_corpus_index).

    ``in_queue_bundle``: the review is saved into a queue bundle, which is
    never recreated -- if it left the queue while open, the save keeps the
    answers in the lasting copy and raises ReviewFolderGone instead of making
    the folder again as a one-file leftover.

    ``reviewer``: the name on the answers given in this save; default the
    person logged in. Answers kept from earlier saves keep their own.

    A durable-copy failure does not stop the save (refusing would lose the
    answers outright); it is appended to ``problems`` (also returned) for the
    caller to show -- given, so a caller that catches ReviewFolderGone still
    has them. An index failure is returned in ``index_error``: the review
    itself is already saved (both copies are written before the index), and
    the pipeline reads the review copies, never the index."""
    from . import causal_review_io as io
    segments = []
    for seg in segment_list:
        sn = seg["segment_num"]
        if sn in review_records:
            segments.append(review_records[sn])
        else:
            segments.append(io.build_segment_record(
                segment_num=sn,
                pellet_num=seg["pellet_num"],
                algo_outcome=seg.get("outcome"),
                algo_causal_reach=seg.get("causal_reach"),
                algo_interaction_frame=seg.get("interaction_frame"),
                human_outcome=None,
                human_causal_reach=None,
                is_phantom=False,
                agreed=False,
                answers={"reviewed": False},
                notes="",
                segment_span=segment_span(seg),
            ))

    provenance = io.collect_provenance(Path(algo_dir), video_stem)
    reviewer = reviewer or io._get_username()
    timestamp = io._get_timestamp()
    problems = [] if problems is None else problems
    # Read before the save changes the files: the pellets a re-cut sent back.
    asked_again = set()
    if segments_data:
        dirs = [Path(review_dir)] + ([Path(video_path).parent] if video_path else [])
        earlier = io.effective_review(video_stem, dirs, segments_data)
        asked_again = io.recut_voided_segments(
            earlier, io.segments_from_segmentation(segments_data),
            human_segmentation=io.cuts_taken_as_made(segments_data))
    out_path = io.save_causal_review(
        video_stem=video_stem,
        output_dir=Path(review_dir),
        segments=segments,
        provenance=provenance,
        reviewer=reviewer,
        unmatched_answers=unmatched_answers,
        other_copies=[Path(video_path).parent] if video_path else (),
        problems=problems,
        # An answer given now on a person's cuts is stamped now, never with an
        # earlier unplaced answer's time; an earlier answer on an unmoved
        # pellet keeps its own (stamp_segment_reviewers).
        cuts_set_at=io.cuts_set_at(segments_data),
        cuts_replaced=io.replaced_cuts(segments_data),
        create_folder=not in_queue_bundle,
        asked_again=asked_again,
    )
    index_error = None
    try:
        io.update_corpus_index(
            video_stem=video_stem,
            review_file_path=out_path,
            segments=[s for s in segments if io.is_answered(s)],
            reviewer=reviewer,
            reviewed_at=timestamp,
            # Short wait: a window's own thread (and a phone request) must not
            # freeze for a minute while a closed window's lock stands.
            lock_wait_s=io.GUI_LOCK_WAIT_S,
        )
    except Exception as e:
        logger.warning("%s: corpus index not updated: %s", video_stem, e)
        index_error = str(e)
    return SavedReview(out_path, segments, reviewer, timestamp, problems, index_error)


# ---------------------------------------------------------------------------
# Answers given without a window: the same save, one video's chosen pellets
# ---------------------------------------------------------------------------
#
# WHY HERE: what the checkers decided counts exactly as a person's triage
# answer does, so it is written by the functions above, the ones the windows
# call -- the same pellet list, record, review file, lasting copy, index entry
# and reach calls. Only the name on the answer differs.

# The name on an answer the checkers decided, used exactly. An answer under
# this name may be replaced by a later one; an answer under any other name is
# a person's and is never written over.
CHECKER_LABEL = "decided by the checkers"

# Why a pellet's answer is not saved: short fixed words reports count by (the
# sentence saved beside them says which pellet and what was found).
WHY_FRAMES = "its frames are not exactly a pellet of the video's files"
WHY_REACH = "the named reach is not exactly one detected reach of the segment"
WHY_TWO_ANSWERS = "two different answers were given for it"
WHY_PERSON = "a person answered or marked it"
WHY_RECHECK = "a person's \"are you sure?\" on it is still open"
WHY_SHORT = "the segment is too short to be a presentation"
WHY_CUTS = "the video's cuts are in doubt"
WHY_NOT_OPEN = "the segment is no longer open"
WHY_ANSWER = "the answer cannot count for the segment"

_PERSON_MARKS = ("human_verified", "human_corrected", "triage_cleared")


class _CouldNotSave(Exception):
    """Nothing can be judged for the video; nothing is written."""


def _claim_holder(folder: Path, video_stem: str) -> Optional[str]:
    """Who has the video open in a review window (its own folder or a queue
    bundle of it), None when nobody."""
    from . import review_claims
    places = [folder] if folder.name == video_stem else []
    try:
        from mousereach.config import Paths
        for q in (getattr(Paths, "TRIAGE_REVIEW", None), getattr(Paths, "DEEP_REVIEW", None)):
            if q and (Path(q) / video_stem) not in places:
                places.append(Path(q) / video_stem)
    except Exception:
        pass
    for bundle in places:
        held = review_claims.holder(bundle)
        if held:
            return held
    return None


def persons_words(folder: Path, video_stem: str, spans,
                  replaceable=(CHECKER_LABEL,), seg_doc=None) -> Tuple[Dict[int, str], set]:
    """({segment number: what a person left on it}, {segment numbers with an
    open "are you sure?"}) from EVERY copy of the video's review.
    ``spans``: {segment number: (first, last frame)}.

    A person's ANSWER counts for the pellet it is applied to, and for no
    other: the queue's own test (causal_review_io.applied_answers on the
    merged review, the one triage_status and the review gate read). An answer
    a re-cut set aside -- applied nowhere, kept in the file, its pellet asked
    again -- keeps nobody off the pellet: the new answer is saved for the
    current segment and the earlier one stays on record. WHY: counting every
    answer whose frames touch the pellet left such a pellet open and
    unwritable at once. ``seg_doc``: the video's segments document, which that
    test needs; without it (no cuts to match against) an answer counts for the
    pellet it numbers.

    A note and an open "are you sure?" count for each pellet their frames
    touch; one without frames for the pellet it numbers. An answer under a
    name in ``replaceable`` (CHECKER_LABEL unless the caller says otherwise)
    is not counted. Raises when a copy cannot be read."""
    from .causal_review_io import (_span_of, applied_answers, cuts_taken_as_made,
                                   effective_review, is_answered, note_only,
                                   open_recheck, review_copies, review_dirs,
                                   segment_reviewer, segments_from_segmentation)
    dirs = review_dirs(video_stem, folder)
    copies = review_copies(video_stem, dirs, strict=True)
    said: Dict[int, str] = {}
    asked = set()
    current = segments_from_segmentation(seg_doc) if seg_doc else None
    merged = effective_review(video_stem, dirs, seg_doc, strict=True)
    for n, rec in sorted(applied_answers(
            merged, current, human_segmentation=bool(seg_doc and cuts_taken_as_made(seg_doc))).items()):
        if (n in spans and isinstance(rec.get("human"), dict)
                and segment_reviewer(rec, merged)[0] not in replaceable):
            span = _span_of(rec)
            said[n] = "a person's answer on frames %s" % (
                ("%d-%d" % span) if span else "of pellet %s" % rec.get("segment_num"))
    for doc in copies:
        if not isinstance(doc, dict):
            continue
        for rec in list(doc.get("segments") or []) + list(doc.get("unmatched_answers") or []):
            if not isinstance(rec, dict) or (rec.get("answers") or {}).get("is_boundary"):
                continue
            recheck = open_recheck(rec)
            if recheck:
                what = "an open \"are you sure?\""
            elif note_only(rec):
                what = "a person's note"
            else:
                continue                      # an answer: by applied_answers, above
            span = _span_of(rec)
            if span is None:
                hit = {int(rec["segment_num"])} if isinstance(rec.get("segment_num"), int) else set()
            else:
                hit = {n for n, (a, b) in spans.items() if a <= span[1] and span[0] <= b}
            for n in hit:
                if recheck:
                    asked.add(n)
                said.setdefault(n, "%s on frames %s" % (
                    what, ("%d-%d" % span) if span else "of pellet %s" % rec.get("segment_num")))
    return said, asked


def _wanted_reach(answer) -> Optional[Tuple[int, int]]:
    r = answer.get("reach")
    return None if not r else (int(r[0]), int(r[1]))


def save_answers(video_stem: str, folder, answers, *, answerer: str,
                 dry_run: bool = False, algo: Optional[Dict[str, Any]] = None,
                 video_path: Optional[Path] = None,
                 replace_own: bool = False) -> Dict[str, Any]:
    """Save triage answers for chosen pellets of ONE video, by the triage
    window's own save, under the name ``answerer``.

    ``folder``: where the video's segments, reaches, outcomes and assignments
    files are (its queue bundle, the processing folder or its filed folder);
    the review file is written there, its lasting copy and the index entries
    as a window writes them.

    ``answers``: one dict per pellet::

        {"segment_num": 2,            # and/or "frames": (first, last)
         "outcome": "retrieved",      # one of OUTCOME_CHOICES
         "reach": (2000, 2015),       # first, last frame of ONE detected reach
                                      # of the pellet; None for untouched
         "notes": ""}                 # optional

    Each pellet is saved or set aside by itself. Set aside: its frames or
    reach do not fit the files; a person's answer is applied to it
    (persons_words: an answer a re-cut set aside is not, and stays on record
    beside the new one); a person's note, mark, ground truth or open "are you
    sure?" is on it; the video's cuts are in doubt; it is not
    open and holds no earlier answer of the checkers; or the window would not
    record the answer. An earlier answer under CHECKER_LABEL is replaced; with
    ``replace_own`` so is an earlier answer under ``answerer`` itself. The same
    answer again changes nothing.

    ``dry_run``: judge everything, write nothing. ``algo``: the four algorithm
    documents (load_algo_files) to judge against instead of those in
    ``folder``.

    Returns ``{"video", "could_not_run": cause or None, "saved": [{segment_num,
    outcome, reach, frames, record}], "unchanged": [the same, without record],
    "set_aside": [{segment_num, frames, why, reason}], "path": the review file
    or None, "problems": [sentences], "index_error"}``. With ``dry_run``
    "saved" lists what would be saved. Never raises for a video it cannot
    judge: "could_not_run" says why, and nothing was written."""
    out: Dict[str, Any] = {"video": video_stem, "could_not_run": None, "saved": [],
                           "unchanged": [], "set_aside": [], "path": None,
                           "problems": [], "index_error": None}
    if not str(answerer or "").strip():
        raise ValueError("save_answers needs the name to put on the answers")
    try:
        _save_answers(out, video_stem, Path(folder), list(answers or []),
                      str(answerer).strip(), dry_run, algo, video_path, replace_own)
    except Exception as err:
        logger.warning("%s: answers not saved: %s", video_stem, err,
                       exc_info=not isinstance(err, _CouldNotSave))
        out["could_not_run"] = str(err)
        out["saved"] = []
    return out


def _bundle_video(folder: Path, video_stem: str):
    """(manifest or None, the video file or None) as the windows open it."""
    from .bundle_media import resolve_bundle_video
    from .causal_review_io import bundle_manifest_path
    manifest = None
    try:
        p = bundle_manifest_path(folder, video_stem)
        if p.is_file():
            manifest = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        manifest = None
    try:
        video = resolve_bundle_video(manifest, folder) if manifest else None
    except Exception:
        video = None
    if video is None and (folder / ("%s.mp4" % video_stem)).is_file():
        video = folder / ("%s.mp4" % video_stem)
    return manifest, (Path(video) if video else None)


def _save_answers(out, video_stem, folder, answers, answerer, dry_run, algo,
                  video_path, replace_own=False) -> None:
    from . import causal_review_io as io
    from .triage_status import held_for_segmentation, triage_status
    if not folder.is_dir():
        raise _CouldNotSave("its folder %s is not there" % folder)
    if algo is None:
        algo = load_algo_files(folder, video_stem)
    for key in ("segments", "reaches", "outcomes", "assignments"):
        if not algo.get(key):
            raise _CouldNotSave("its %s file is missing or empty" % key)
    held = _claim_holder(folder, video_stem)
    if held:
        raise _CouldNotSave("it is open in a review window (%s)" % held)
    segment_list, other_cuts = build_segment_list(
        algo["segments"], algo["reaches"], algo["outcomes"], algo["assignments"])
    spans = {s["segment_num"]: (s["start_frame"], s["end_frame"]) for s in segment_list}
    by_num = {s["segment_num"]: s for s in segment_list}
    manifest, found = _bundle_video(folder, video_stem)
    video_path = Path(video_path) if video_path else found

    def _aside(answer, n, why, reason):
        out["set_aside"].append({"segment_num": n, "frames": answer.get("frames"),
                                 "why": why, "reason": reason})

    # one pellet per answer, one answer per pellet
    by_pellet: Dict[int, List[dict]] = {}
    for a in answers:
        n = a.get("segment_num")
        frames = a.get("frames")
        if frames is not None:
            hits = [k for k, sp in spans.items() if sp == (int(frames[0]), int(frames[1]))]
            if len(hits) != 1 or (n is not None and int(n) != hits[0]):
                _aside(a, n, WHY_FRAMES, "no pellet of the video's files runs from frame %s to %s "
                                         "(its cuts are not the ones the answer was given on)"
                       % (frames[0], frames[1]))
                continue
            n = hits[0]
        if n is None or int(n) not in by_num:
            _aside(a, n, WHY_FRAMES, "the video's files have no segment %s" % n)
            continue
        by_pellet.setdefault(int(n), []).append(a)

    st_problems: list = []
    st = triage_status(folder, video_stem, problems=st_problems)
    if st_problems:
        raise _CouldNotSave("an input of its triage status could not be read (%s)"
                            % "; ".join(str(p) for p in st_problems))
    cuts_in_doubt = None
    if other_cuts:
        cuts_in_doubt = str(other_cuts)
    elif held_for_segmentation(folder, video_stem, st):
        cuts_in_doubt = "its segmentation failed and waits for a person"
    elif getattr(st, "seg_pending_reseg", False):
        cuts_in_doubt = "a person said a segment is another pellet, so it waits for re-segmentation"
    elif getattr(st, "reach_outside", None):
        cuts_in_doubt = "a person's answer names a reach outside its pellet on these cuts"

    replaceable = {CHECKER_LABEL} | ({answerer} if replace_own else set())
    said, asked = persons_words(folder, video_stem, spans, replaceable, algo["segments"])
    candidates = [folder]
    if video_path and video_path.parent not in candidates:
        candidates.append(video_path.parent)
    restored = restore_saved_review(video_stem, candidates, segment_list, algo["segments"])
    records = dict(restored.records)
    gt_done = ground_truth_answered(video_stem, candidates, restored.current, restored.human)

    dlc_df = None
    pose_read = False
    new: List[Dict[str, Any]] = []
    for n in sorted(by_pellet):
        given = by_pellet[n]
        a = given[0]
        seg = by_num[n]
        calls = {(x.get("outcome"), _wanted_reach(x)) for x in given}
        if len(calls) > 1:
            _aside(a, n, WHY_TWO_ANSWERS, "segment %d was given different answers" % n)
            continue
        outcome, want = a.get("outcome"), _wanted_reach(a)
        entry = {"segment_num": n, "outcome": outcome, "reach": list(want) if want else None,
                 "frames": list(spans[n])}
        algo_seg = next((s for s in algo["outcomes"].get("segments") or []
                         if s.get("segment_num") == n), {})
        marked = {k for k in _PERSON_MARKS if algo_seg.get(k)}
        marked |= {k for r in algo["assignments"].get("reaches") or []
                   if r.get("segment_num") == n for k in _PERSON_MARKS if r.get(k)}
        earlier = records.get(n)
        ours = bool(io.is_answered(earlier) and earlier.get("reviewer") in replaceable)
        if cuts_in_doubt:
            _aside(a, n, WHY_CUTS, cuts_in_doubt)
            continue
        if n in asked:
            _aside(a, n, WHY_RECHECK, "a person asked \"are you sure?\" about it and nobody has answered that yet")
            continue
        if marked:
            _aside(a, n, WHY_PERSON, "a person's check is saved on it in the files (%s)" % ", ".join(sorted(marked)))
            continue
        if n in said:
            _aside(a, n, WHY_PERSON, "the video's review holds %s" % said[n])
            continue
        if io.is_answered(earlier) and not ours:
            _aside(a, n, WHY_PERSON, "the video's review holds a person's answer on it")
            continue
        if n in gt_done:
            _aside(a, n, WHY_PERSON, "ground truth answers it")
            continue
        if outcome not in OUTCOME_CHOICES:
            _aside(a, n, WHY_ANSWER, "\"%s\" is not an outcome" % outcome)
            continue
        if (outcome in OUTCOMES_WITHOUT_A_REACH) != (want is None):
            _aside(a, n, WHY_REACH, "a %s pellet %s" % (
                outcome, "has no causal reach and one was named" if want else "needs a causal reach and none was named"))
            continue
        pick = None
        if want is not None:
            hits = [r for r in seg.get("all_reaches") or [] if (r["start"], r["end"]) == want]
            if len(hits) != 1:
                _aside(a, n, WHY_REACH, "the reach named (frames %d-%d) is not exactly one detected reach of segment %d (found %d)"
                       % (want[0], want[1], n, len(hits)))
                continue
            pick = dict(hits[0])
        if ours:
            human = earlier.get("human") or {}
            cr = human.get("causal_reach")
            if human.get("outcome") == outcome and (
                    (cr["start"], cr["end"]) if cr else None) == want:
                out["unchanged"].append(entry)
                continue
        elif n in (getattr(st, "too_short", None) or {}):
            _aside(a, n, WHY_SHORT, "segment %d is too short to be a pellet presentation" % n)
            continue
        elif not is_triaged(seg):
            _aside(a, n, WHY_NOT_OPEN, "segment %d is not open: the pipeline has decided it" % n)
            continue

        if not pose_read:
            pose_read = True
            dlc_df = read_pose(pose_candidates(
                video_path or folder / ("%s.mp4" % video_stem), video_stem, manifest, folder))
        cand_ids = candidate_reach_ids(seg, dlc_df)
        kind, cands = segment_triage(seg, cand_ids)
        pinned = cands[0] if (kind == "outcome_uncertain" and cands) else None
        named = pick if pick is not None else pinned
        rec = triage_record(
            seg, kind, outcome_text=outcome, reach_pick=pick, pinned_reach=pinned,
            abnormal_ranges=[], notes=a.get("notes") or "",
            bounds=None if named is None else {"start": named["start"], "end": named["end"]})
        problem, _recorded = answer_check(rec, restored.human)
        if problem:
            _aside(a, n, WHY_ANSWER, problem)
            continue
        # The window asks once more about an answer the algorithm and the tray
        # sheet both contradict; an answer given here is already the decision.
        question = double_check(rec, records, algo["outcomes"], video_stem)
        if question is not None:
            keep_answer(rec, question)
        records[n] = rec
        new.append(dict(entry, record=rec))

    out["saved"] = new
    if dry_run or not new:
        return
    problems: List[str] = []
    saved = write_review(
        video_stem=video_stem, review_dir=folder, algo_dir=folder,
        segment_list=segment_list, review_records=records,
        unmatched_answers=restored.unmatched, segments_data=algo["segments"],
        video_path=video_path, in_queue_bundle=True, problems=problems,
        reviewer=answerer)
    out["path"] = str(saved.path)
    out["problems"] = list(saved.problems)
    out["index_error"] = saved.index_error


# ---------------------------------------------------------------------------
# Which video of the queue is handed to a person next
# ---------------------------------------------------------------------------

def pick_by_priority(bundles):
    """One bundle to hand a reviewer, and the tier it came from.

    The lab's order (priority_order.json on the pipeline drive -- see
    watcher/work_priority.py) decides WHICH group of videos gets worked
    through first. The long-standing random draw, which is there to keep the
    reviewed set unbiased across cohorts and days, still decides which video
    inside that group. If the order cannot be read for any reason the pick
    falls back to plain random: a reviewer must never be blocked by a
    configuration file.
    """
    import random
    try:
        from mousereach.watcher.work_priority import (
            as_item, best_tier_choice, load_lab_policy,
        )
        policy = load_lab_policy()
        chosen = best_tier_choice(bundles, policy=policy)
        if chosen is not None:
            return chosen, policy.tier(as_item(chosen))
    except Exception:
        pass
    return random.choice(list(bundles)), None


def _seg_doc(bundle, stem: str):
    """The bundle's segments document, or None. Answers are counted by the
    frames they match in it (triage_status.resolved_segments)."""
    p = Path(bundle) / f"{stem}_segments.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except Exception:
        return None


def bundle_review_complete(bundle_dir, stem, dirs, triage_only: bool) -> bool:
    """Is this bundle's review finished, as the review window judges it when
    choosing what to show? Read through effective_review: every copy in
    ``dirs`` AND the durable copy, newest statement per segment, matched to
    the bundle's segments by frames.

    Triage-only: every triaged segment is answered (triage_status's rule).
    Full review: every current segment is answered -- or, with no segments
    file, every segment number any copy holds."""
    from .causal_review_io import effective_review, review_copies, segments_from_segmentation
    from .triage_status import resolved_segments, triaged_in_range
    bundle_dir = Path(bundle_dir)
    seg_doc = _seg_doc(bundle_dir, stem)
    doc = effective_review(stem, dirs, seg_doc)
    resolved = resolved_segments(doc, seg_doc) if doc else set()
    if triage_only:
        def _rj(p):
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        od = _rj(bundle_dir / f"{stem}_pellet_outcomes.json")
        ad = _rj(bundle_dir / f"{stem}_reach_assignments.json")
        # An empty triaged set is trivially done; such bundles are filtered
        # out earlier (bundle_triage). A flag on a segment that does not exist
        # is not asked (triaged_in_range), so it cannot keep the review from
        # reading complete.
        kept, _ghost = triaged_in_range(od, ad, seg_doc)
        return kept.issubset(resolved)
    current = segments_from_segmentation(seg_doc) if seg_doc else []
    if current:
        wanted = {s["segment_num"] for s in current}
    else:
        wanted = set()
        for c in review_copies(stem, dirs):
            wanted |= {int(r["segment_num"]) for r in c.get("segments") or []
                       if isinstance(r, dict) and r.get("segment_num") is not None}
    return bool(wanted) and wanted.issubset(resolved)


def review_dirs(bundle_dir: Path) -> List[Path]:
    """Every folder that may hold a copy of this bundle's review: the bundle,
    the folder of the manifest's video, and where the video is filed now
    (the manifest's folder goes stale when the finished-work folders are
    reorganised)."""
    from .causal_review_io import bundle_manifest_path
    from .bundle_media import filed_media_dirs
    bundle_dir = Path(bundle_dir)
    dirs = [bundle_dir]
    try:
        man = json.loads(bundle_manifest_path(bundle_dir).read_text(encoding="utf-8"))
        cvp = man.get("canonical_video_path")
        if cvp:
            dirs.append(Path(cvp).parent)
    except Exception:
        pass
    dirs += [d for d in filed_media_dirs(bundle_dir.name)[:1] if d not in dirs]
    return dirs


def bundle_needs_review(bundle_dir: Path, triage_only: bool,
                        deep_review: bool = False) -> bool:
    """A bundle needs review iff it is NOT already ground-truthed (ground
    truth IS the answer -- it stands in for a review) and NOT already
    reviewed (bundle_review_complete over every copy, durable included).

    Ground truth hides a bundle only when it (with the review) leaves no
    flagged pellet open -- the return scan then releases the bundle. A pellet
    the ground truth does not answer on unchanged frames is still a question,
    so such a bundle is shown and only those pellets are walked.

    In the re-segmentation queue ground truth hides nothing: a video leaves
    that queue only through its clear marker, never because a ground-truth
    file exists."""
    from .causal_review_io import has_gt
    bundle_dir = Path(bundle_dir)
    stem = bundle_dir.name
    if not deep_review and has_gt(stem, extra_dirs=[bundle_dir]):
        try:
            from .triage_status import triage_status
            if triage_status(bundle_dir, stem).fully_resolved:
                return False
        except Exception as err:
            logger.warning("Skipped %s: could not read its triage status (%s)",
                           stem, err)
            return False
        return True
    return not bundle_review_complete(bundle_dir, stem, review_dirs(bundle_dir),
                                      triage_only)


def bundle_has_triage(bundle_dir: Path) -> bool:
    """True if the bundle has >=1 triaged element on a segment that exists --
    the ONE rule the gate and the return scan use (triage_status.bundle_triage).
    Unreadable outcomes: False, logged."""
    from .triage_status import bundle_triage
    key = Path(bundle_dir).name
    try:
        kept, _ghost = bundle_triage(Path(bundle_dir), key)
        return bool(kept)
    except Exception as err:
        logger.warning("Skipped %s: its outcomes could not be read (%s)", key, err)
        return False


def triage_bundle_eligible(bundle_dir: Path) -> bool:
    """Whether a triage queue bundle should be handed to a person now: it has
    a manifest, deep review does not supersede it, its segmentation did not
    fail (those go to deep review), it has something to triage, and it is not
    already ground-truthed or fully answered. The same rules the review
    window applies to the triage queue (CausalReviewWidget._bundle_eligible)."""
    from .causal_review_io import bundle_manifest_path
    from .triage_status import held_for_segmentation
    from mousereach.watcher.review_routing import superseded_by_deep_review
    b = Path(bundle_dir)
    if not bundle_manifest_path(b).exists():
        return False
    if superseded_by_deep_review(b):
        return False
    if held_for_segmentation(b, b.name):
        return False
    if not bundle_has_triage(b):
        return False
    return bundle_needs_review(b, triage_only=True, deep_review=False)

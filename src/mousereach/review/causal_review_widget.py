"""
Causal Review Widget -- results-checker / triage-answerer for MouseReach.

Walks the segments of a video and presents an editable question panel
for each segment, collecting algo-vs-human review records that the
active-learning loop can bulk-read.

Design:
  - Reuses GroundTruthWidget's video loading, DLC overlay, pillar
    overlay, and playback machinery via composition (not subclassing).
  - Walks segments sequentially; per-segment question panels are
    editable Yes/No toggles with inline correction widgets.
  - Saves to a NEW file type (``*_causal_review.json``) plus a
    corpus-level index.

Entry points:
  - napari plugin contribution (``mousereach.causal_review_widget``)
  - Tab inside UnifiedReviewWidget
"""
from __future__ import annotations

import logging
import os
import re
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QFrame, QComboBox, QSpinBox,
    QTextEdit, QRadioButton, QButtonGroup, QSizePolicy,
    QFileDialog, QProgressBar, QCheckBox, QMessageBox,
)
from qtpy.QtCore import Qt, Signal, QTimer
from qtpy.QtGui import QFont, QColor

import napari
from napari.utils.notifications import show_info, show_warning, show_error

from .small_screen import fit_review_window, wrap_all_labels
from .keyboard import keep_typing_in_panel, review_keys_on_layer
from . import double_disagreement as dd
from .queue_count import make_queue_line_label, queue_name_for, show_queue_line
from .causal_review_io import (
    _answer_signature,
    cuts_set_at,
    recut_keys,
    replaced_cuts,
    UNDECIDED_OUTCOMES,
    build_segment_record,
    is_answered,
    typed_reach_match,
    collect_provenance,
    save_causal_review,
    load_causal_review,
    restore_review_for_segments,
    merge_review_copies,
    review_copies,
    effective_review,
    pellet_span,
    segments_from_segmentation,
    segmentation_is_human,
    answer_problem,
    answer_sends_to_reseg,
    algo_files_on_other_cuts,
    plain_review_note,
    earlier_answers_on,
    update_corpus_index,
    flag_session,
    GUI_LOCK_WAIT_S,
    is_session_flagged,
    session_key,
    find_gt,
    has_gt,
    bundle_manifest_path,
    _get_username,
    _get_timestamp,
)

# The flag-session and escalate handlers log their failures here; it was
# never defined, so a failure there raised NameError instead.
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


def segment_answered(seg, records) -> bool:
    """A person's saved answer covers this segment (matched by its frames,
    restore_review_for_segments). It stands whatever the algorithm has said
    since: a person's answer is what happened in those frames. A changed
    algorithm call must not re-open it, or reviewers would be asked
    again about pellets they had answered -- e.g. answered "displaced_sa", then
    a newer detector could not decide and the pellet came back, although the
    thing that was unsure had already been answered by a human reviewer.

    A record counts only when it is an answer (is_answered, the one
    definition): a pellet saved with no outcome picked stays open."""
    return is_answered((records or {}).get(seg["segment_num"]))


def review_complete(records) -> bool:
    """Every segment record is an answer (is_answered). A re-segmentation save
    that leaves this true releases the video by itself. WHY is_answered and not
    "has an outcome": a pellet left with no outcome picked is saved with the
    algorithm's "triaged" in its outcome, and the old test released videos
    that still held such a pellet."""
    return bool(records) and all(is_answered(r) for r in records)


def _seg_doc(bundle, stem: str):
    """The bundle's segments document, or None. Answers are counted by the
    frames they match in it (triage_status.resolved_segments).

    WHY it lives here: the window lists the queue folder itself, with no separate
    queue index."""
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
    file, every segment number any copy holds.

    WHY the durable copy too: this check read only the bundle and the filed
    folder. A pellet reopened ("are you sure?") in the durable copy, or an
    answer only the durable copy held, was judged differently here than by
    the window's own restore and the release check."""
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
        # out earlier by _bundle_has_triage. A flag on a segment that does not
        # exist is not asked (triaged_in_range), so it cannot keep the review
        # from reading complete.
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

def _let_claim_go(bundle) -> None:
    """Release this window's review claim on ``bundle`` (review_claims,
    one review window per video). Never raises."""
    if bundle is None:
        return
    try:
        from . import review_claims
        review_claims.release(bundle)
    except Exception as err:
        logger.debug("Could not release the review claim on %s: %s", bundle, err)


def _claim_for_pick(window, b) -> bool:
    """Claim bundle ``b`` before it is handed to the reviewer of ``window``;
    False when another review window holds it (review_claims: two
    windows must not be handed the same video). The bundle the window already shows
    is let go first, so a window holds one claim at a time."""
    from . import review_claims
    cur = getattr(window, "_bundle_dir", None)
    if cur is not None and Path(cur) != Path(b):
        _let_claim_go(cur)
    if review_claims.claim(b):
        return True
    logger.info("Skipped %s: another review window has it open (%s)", Path(b).name,
                review_claims.holder(b) or "unknown")
    return False


def open_triaged_indices(indices, segments, records) -> list:
    """The triaged segments a person has NOT already answered -- the only ones
    triage walks (answered pellets kept being shown when a video came back
    for new ones)."""
    return [i for i in indices if not segment_answered(segments[i], records)]


def is_bench_mismatch(reason) -> bool:
    """True when a pellet was sent back because the hand-scored sheet
    disagrees with the algorithm (mousedb's bench check; route_cli puts
    "bench disagreement ..." first in the pellet's flag_reason)."""
    return str(reason or "").strip().lower().startswith("bench disagreement")


def _record_note(report) -> str:
    """The line a move's message adds when the watcher database did NOT
    record the video's new state (route_to_queue's ``report``); '' when it
    did. WHY: the database is opened through the reviewer's own login, and
    one that cannot be written (wrong file, no write access, no row for the
    video) must not fail silently while the message says the video moved."""
    if not report or report.get("state_recorded", True):
        return ""
    return ("\n\nNote: the watcher's record was NOT updated ("
            + str(report.get("state_note") or "reason unknown")
            + "); the folder is right, the record says the old state until the "
            "video returns. Tell whoever runs the watcher.")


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


def _pick_by_priority(bundles):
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


def _refresh_queue_line(window) -> None:
    """Show how many videos of this window's queue the person has not got to yet.

    The count is the queue folder's listing, as made when the window opened (or
    when it last listed the folder again), minus every bundle the window has
    moved past: one the person answered (``_reviewed_this_session``) and one
    the window skipped as needing nothing or as open in another window
    (``_queue_skipped``, filled by ``_pick_eligible``). So it starts at the
    listing's size, goes down by one for each bundle passed, and says
    "nothing left" only when the walk is over. It is not the number that need
    review: that is known only after every bundle has been looked at.

    Only names already in memory are used: no folder is read and no file
    opened. Called after the pool is listed and after each pick. A stand-in
    window without the label is left alone; the line never stops a review
    (queue_count.show_queue_line).
    """
    listing = getattr(window, "_queue_listing", None)
    if listing is None:
        names = None
    else:
        gone = set(getattr(window, "_reviewed_this_session", None) or ())
        gone |= set(getattr(window, "_queue_skipped", None) or ())
        names = [Path(b).name for b in listing if str(b) not in gone]
    if getattr(window, "_worklist", None):
        scope = "your worklist only"
    elif getattr(window, "_group", None):
        scope = "%s only" % window._group
    else:
        scope = None
    show_queue_line(window, names,
                    queue_name_for(bool(getattr(window, "_triage_only", False)),
                                   bool(getattr(window, "_deep_review", False))),
                    scope)


def _pick_note(tier_n) -> str:
    """How the status line describes the way this video was chosen."""
    if tier_n is None:
        return "random pick"
    if tier_n == 0:
        return "top-priority pick"
    return "priority pick (group %d)" % (tier_n + 1)


def _segment_span(seg) -> Optional[Dict[str, int]]:
    """The segment's frame range, stored on every review record.

    The review has to survive re-segmentation: ``segment_num`` is an index the
    segmenter reassigns, the frame range is what the human actually looked at.
    Returns None rather than a half-filled span if either bound is missing.
    """
    start, end = seg.get("start_frame"), seg.get("end_frame")
    if start is None or end is None:
        return None
    return {"start": int(start), "end": int(end)}


class _LazyVideo:
    """Array-like view of a video that decodes frames on demand.

    Presents ``shape (n_frames, H, W, 3)`` uint8 to napari. ``__getitem__`` over
    the time axis reads (and caches) individual frames directly -- NO dask graph,
    so slicing is O(1) instead of O(n_frames) (a 37k-frame dask stack makes
    per-frame slicing pathologically slow). Sequential reads skip the per-frame
    seek so Play runs at decode speed; a bounded cache serves re-visits instantly.
    """

    def __init__(self, path, n_frames, h, w, max_cache=1500):
        import threading
        self._path = str(path)
        self.shape = (int(n_frames), int(h), int(w), 3)
        self.dtype = np.dtype(np.uint8)
        self.ndim = 4
        self._h, self._w = int(h), int(w)
        self._cache: Dict[int, Any] = {}
        self._order: List[int] = []
        self._max = int(max_cache)
        self._lock = threading.Lock()
        self._tl = threading.local()
        # Every reader opened on the file, whichever thread opened it, and a
        # generation that close() bumps so each thread opens a new one. WHY:
        # an open reader keeps the mp4 open, and on Windows a file held open
        # cannot be moved -- Escalate left the video behind in the triage
        # folder (WinError 32) while the rest of the bundle went to deep
        # review (close()).
        self._caps: List[Any] = []
        self._gen = 0

    def close(self) -> None:
        """Release every reader this view opened, so the file is no longer
        held open (a move of the video needs that on Windows). A later read
        opens a new reader; cached frames stay. Never raises."""
        with self._lock:
            caps, self._caps = self._caps, []
            self._gen += 1
        for cap in caps:
            try:
                cap.release()
            except Exception:
                pass

    def __len__(self):
        return self.shape[0]

    def _frame(self, i: int):
        import cv2
        i = int(i)
        if i < 0:
            i += self.shape[0]
        with self._lock:
            a = self._cache.get(i)
        if a is not None:
            return a
        cap = getattr(self._tl, "cap", None)
        pos = getattr(self._tl, "pos", -10)
        if cap is None or getattr(self._tl, "gen", None) != self._gen:
            cap = self._tl.cap = cv2.VideoCapture(self._path)
            self._tl.gen = self._gen
            with self._lock:
                self._caps.append(cap)
            pos = -10
        if i != pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # seek only when NOT sequential
        ok, frame = cap.read()
        self._tl.pos = i
        rgb = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok
               else np.zeros((self._h, self._w, 3), np.uint8))
        with self._lock:
            self._cache[i] = rgb
            self._order.append(i)
            if len(self._order) > self._max:
                self._cache.pop(self._order.pop(0), None)
        return rgb

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        t = key[0]
        rest = key[1:]
        if isinstance(t, (int, np.integer)):
            frame = self._frame(int(t))          # (H, W, 3)
            return frame[rest] if rest else frame
        if isinstance(t, slice):
            idxs = range(*t.indices(self.shape[0]))
        else:
            idxs = [int(x) for x in np.atleast_1d(t)]
        stacked = np.stack([self._frame(int(i)) for i in idxs], axis=0)
        return stacked[(slice(None),) + rest] if rest else stacked

    def __array__(self, dtype=None):
        # Last-resort full materialization; napari shouldn't call this for
        # display, but keep it correct just in case.
        arr = np.stack([self._frame(i) for i in range(self.shape[0])], axis=0)
        return arr.astype(dtype) if dtype is not None else arr


class _NotesTextEdit(QTextEdit):
    """QTextEdit that consumes its own keystrokes, so typing notes does not leak
    through to napari's single-key shortcuts (which otherwise fire mid-word)."""

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        event.accept()


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------

def _kept_reasons_line(folder, stem) -> str:
    """One line for a banner: why the video was in a queue before a re-run
    from segmentation took it back (review_routing.kept_reasons_text) -- a
    reviewer's escalation note stays in view wherever the video ends. ''
    when there is none."""
    if not folder or not stem:
        return ""
    try:
        from mousereach.watcher.review_routing import kept_reasons_text
        kept = kept_reasons_text(Path(folder), stem)
    except Exception:
        return ""
    if not kept:
        return ""
    import html as _html
    return "<b>Earlier:</b> %s" % _html.escape(kept)


class CausalReviewWidget(QWidget):
    """Per-segment causal-reach review tool.

    Loads a video's algo outputs (segments, reaches, outcomes,
    assignments) and walks through each segment presenting yes/no
    questions about the algo's causal attribution. Human corrections
    are saved as ``*_causal_review.json``.
    """

    data_saved = Signal(Path)

    def __init__(self, napari_viewer: napari.Viewer, triage_only: bool = False,
                 deep_review: bool = False):
        super().__init__()
        self.viewer = napari_viewer

        # Deep-review mode: reviews the DEEP_REVIEW queue (seg-failed or escalated
        # videos). Walks ALL segments (a failed-seg bundle has no per-element
        # triage) and exposes a CLEAR button that writes
        # {stem}_deep_review_cleared.json -- the watcher return scan then re-injects
        # the video just after segmentation (watcher/resume_point.py): the cuts
        # are kept and every later step runs.
        self._deep_review = bool(deep_review)

        # Triaged-only mode: the video queue only includes videos that still
        # have an unresolved triaged element, and the segment walk SKIPS the
        # segments the algo already got right -- so the reviewer walks ONLY
        # triaged elements. Decisions still save to _causal_review.json and feed
        # kinematics in place of the algo's "triaged" call (existing bridge).
        self._triage_only = bool(triage_only) and not self._deep_review
        self._triaged_indices: List[int] = []
        self._worklist: Optional[Dict[str, set]] = None
        self._has_triage_cache: Dict[str, bool] = {}
        # The review queue folder (Pending) this window walks, kept apart from
        # the bundle on screen. WHY: Browse and a failed load forget the bundle
        # (so no button can act on a bundle that is not the video's), but the
        # queue is still there -- "Save Review + Next Video" must be able to
        # take it up again, and corpus files (flagged_sessions.json) must keep
        # going to the queue root, never beside a video opened by hand.
        self._queue_pending_dir: Optional[Path] = None
        # Bundles already logged as held for their segmentation: the pool is
        # scanned on every "next video", and one line per scan per held bundle
        # filled the log with the same skip over and over.
        self._held_logged: set = set()

        # Video state
        self.video_path: Optional[Path] = None
        self.video_layer = None
        self.n_frames = 0
        self.fps = 60.0
        self.scale_factor = 1.0
        self.frame_offset = 0
        self.frame_window_end = 0

        # DLC overlay state
        self.dlc_df = None
        self.points_layer = None

        # Algo data
        self._segments_data: Dict[str, Any] = {}
        self._reaches_data: Dict[str, Any] = {}
        self._outcomes_data: Dict[str, Any] = {}
        self._assignments_data: Dict[str, Any] = {}
        self._video_stem: str = ""

        # Segment walking state
        self._segment_list: List[Dict[str, Any]] = []
        self._current_seg_idx: int = 0

        # Per-segment review records (accumulated across the walk)
        self._review_records: Dict[int, Dict[str, Any]] = {}

        # Playback
        self.is_playing = False
        self.playback_speed = 1.0
        self.playback_direction = 1
        self.playback_timer = QTimer()
        self.playback_timer.timeout.connect(self._playback_step)

        self._build_ui()
        self._setup_keybindings()

    def showEvent(self, event):
        super().showEvent(event)
        # Docked by now: what is typed in this panel stays in it and never
        # runs the video's keys (review/keyboard.py).
        keep_typing_in_panel(self)

    # ===================================================================
    # UI construction
    # ===================================================================

    def _quick_guide_text(self) -> str:
        if self._deep_review:
            return """
Walks EVERY segment of a deep-review video, asking what the outcome was and
which reach caused it. Use it for videos held out for reasons other than
boundaries. If the problem IS the boundaries, close this and use the
Re-segmentation tool instead (Review Queues tab).

* Answer each segment's outcome and causal reach, or confirm the algo's.
* Navigation: play/speed buttons, frame steps (keyboard: Space play/pause,
  b reverse, arrows 1 frame, Shift-arrows 10, Ctrl-arrows 100, 1-6 speed,
  \\ Save Segment + Next), segment prev/next.
  The keys work while the video has the keyboard -- click the video
  first. Anything typed while you are working in this panel stays in
  the panel and never runs a key.
* "Check your answer" box: if your outcome disagrees with BOTH the
  algorithm and the tray sheet's hand score, a box says what each said
  before anything is saved. "Take another look" (the default) saves
  nothing and keeps you on the same pellet with the video as it was;
  "Keep my answer" saves and moves on as usual. Before keeping it,
  watch well past the causal reach: a pellet can be out of view for a
  moment and still be bouncing around the SA. You are watching the
  video, so your answer wins -- the box only asks you to be sure.
* When the whole video is judged (and its cuts are right), press
  "Clear -> re-enter pipeline". THAT is what releases the video. It is run
  again at the next pass: by itself when the automatic watcher runs;
  otherwise press "Run the pipeline now" on the Run Pipeline tab.

The notes box travels with the video -- say what you saw.
"""
        return """
Walks ONLY the flagged/triaged segments across the review queue -- the
questions the algorithm could not answer itself (including bench-sheet
disagreements: the paper score says one thing, the algorithm another; watch
and settle it).

* Each segment shows the algo's answer; confirm it or set the real outcome
  and pick the causal reach (candidates are offered -- click to jump there).
* "Save Segment + Next" records the answer and moves on. Answers save into
  the video's review file; when every flagged segment is answered, the
  video goes back into the pipeline at the next pass: by itself when the
  automatic watcher runs; otherwise press "Run the pipeline now" on the
  Run Pipeline tab.
* "Check your answer" box: if your outcome disagrees with BOTH the
  algorithm and the tray sheet's hand score, a box says what each said
  before anything is saved. "Take another look" (the default) saves
  nothing and keeps you on the same pellet with the video as it was;
  "Keep my answer" saves and moves on as usual. Before keeping it,
  watch well past the causal reach: a pellet can be out of view for a
  moment and still be bouncing around the SA. You are watching the
  video, so your answer wins -- the box only asks you to be sure.
* Wrong pellet, or wrong cuts: do not answer. Press "Escalate: bad
  segmentation -> re-segmentation"; the cuts are fixed there.
* "Flag Session" records a note on the whole mouse+day session (who,
  when, and the text in the notes box as the reason). It is only a note:
  nothing is moved or held, and you stay on this video. The note is
  carried into the session's results so it can be found later.

Navigation: play/speed buttons and frame steps (keyboard: Space play/pause,
b reverse, arrows 1 frame, Shift-arrows 10, Ctrl-arrows 100, 1-6 speed,
\\ Save Segment + Next).
The keys work while the video has the keyboard -- click the video first.
Anything typed while you are working in this panel stays in the panel and
never runs a key.
The notes box travels with the video.
"""

    def _build_ui(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(4)
        self.setLayout(main_layout)

        # --- One quiet line: how many videos are left in this queue (by
        # project). Hidden until a queue is loaded; see queue_count.py. ---
        self._queue_line = make_queue_line_label()
        main_layout.addWidget(self._queue_line)

        # --- Header: video selector ---
        header = QGroupBox("Video")
        header_layout = QVBoxLayout()
        header.setLayout(header_layout)

        tool_name = ("Triage Review Tool" if self._triage_only
                     else ("Re-segmentation Review" if self._deep_review
                           else "Causal Review Tool"))
        title_row = QHBoxLayout()
        title = QLabel("<b>" + tool_name + "</b>")
        title.setStyleSheet("font-size: 14px;")
        title_row.addWidget(title, 1)
        try:
            from mousereach.review.help_button import attach_help
            attach_help(title_row, tool_name, self._quick_guide_text(), self)
        except Exception:
            pass
        header_layout.addLayout(title_row)

        # WHY-AM-I-HERE banner (deep review). The tool must explain itself:
        # a video's routing reason decides what the human should do, and the
        # guidance must never point at re-segmentation for a video that is
        # not here because the segmentation is wrong.
        self._routing_banner = QLabel("")
        self._routing_banner.setWordWrap(True)
        self._routing_banner.setVisible(False)
        header_layout.addWidget(self._routing_banner)

        vid_row = QHBoxLayout()
        browse_btn = QPushButton("Load Video...")
        browse_btn.clicked.connect(self._browse_video)
        vid_row.addWidget(browse_btn)
        self._video_label = QLabel("No video loaded")
        self._video_label.setWordWrap(True)
        self._video_label.setStyleSheet("color: #888;")
        vid_row.addWidget(self._video_label, stretch=1)
        header_layout.addLayout(vid_row)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        header_layout.addWidget(self._progress)

        main_layout.addWidget(header)

        # --- Navigation bar ---
        nav = QGroupBox("Navigation")
        nav_layout = QVBoxLayout()
        nav.setLayout(nav_layout)

        # Frame display
        frame_row = QHBoxLayout()
        self._frame_label = QLabel("Frame: -- / --")
        self._frame_label.setFont(QFont("", 11, QFont.Bold))
        frame_row.addWidget(self._frame_label)
        frame_row.addStretch()
        self._time_label = QLabel("Time: --:--")
        frame_row.addWidget(self._time_label)
        nav_layout.addLayout(frame_row)

        # Playback buttons
        play_row = QHBoxLayout()
        self._play_rev_btn = QPushButton("Rev")
        self._play_rev_btn.clicked.connect(self._play_reverse)
        self._play_rev_btn.setEnabled(False)
        self._play_rev_btn.setMaximumWidth(40)
        play_row.addWidget(self._play_rev_btn)
        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._play_forward)
        self._play_btn.setEnabled(False)
        self._play_btn.setMaximumWidth(40)
        play_row.addWidget(self._play_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.clicked.connect(self._stop_play)
        self._stop_btn.setEnabled(False)
        self._stop_btn.setMaximumWidth(40)
        play_row.addWidget(self._stop_btn)
        play_row.addStretch()
        nav_layout.addLayout(play_row)
        # Speed buttons, on their own row so the panel fits a small screen
        play_row = QHBoxLayout()
        play_row.addWidget(QLabel("Speed:"))
        self._speed_buttons = {}
        for speed in [0.25, 0.5, 1, 2, 4, 8]:
            label = f"{speed}x" if speed < 1 else f"{int(speed)}x"
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setMaximumWidth(35)
            btn.clicked.connect(lambda _, s=speed: self._set_speed(s))
            self._speed_buttons[speed] = btn
            play_row.addWidget(btn)
        self._speed_buttons[1].setChecked(True)
        play_row.addStretch()
        nav_layout.addLayout(play_row)

        # Frame step buttons
        step_row = QHBoxLayout()
        for delta, label in [(-100, "<<"), (-10, "<"), (-1, "-1"), (1, "+1"), (10, ">"), (100, ">>")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _, d=delta: self._jump_frames(d))
            btn.setMaximumWidth(35)
            step_row.addWidget(btn)
        nav_layout.addLayout(step_row)

        # Segment navigation
        seg_nav_row = QHBoxLayout()
        self._prev_seg_btn = QPushButton("<< Prev Segment")
        self._prev_seg_btn.clicked.connect(self._prev_segment)
        self._prev_seg_btn.setEnabled(False)
        seg_nav_row.addWidget(self._prev_seg_btn)
        self._seg_label = QLabel("Segment: -- / --")
        self._seg_label.setAlignment(Qt.AlignCenter)
        seg_nav_row.addWidget(self._seg_label, stretch=1)
        self._next_seg_btn = QPushButton("Next Segment >>")
        self._next_seg_btn.clicked.connect(self._next_segment)
        self._next_seg_btn.setEnabled(False)
        seg_nav_row.addWidget(self._next_seg_btn)
        nav_layout.addLayout(seg_nav_row)

        # Load whole segment button
        whole_seg_row = QHBoxLayout()
        self._load_whole_seg_btn = QPushButton("Load Whole Segment")
        self._load_whole_seg_btn.setToolTip(
            "Load the full segment's frame range (default view shows "
            "only the causal reach neighborhood)"
        )
        self._load_whole_seg_btn.clicked.connect(self._load_whole_segment)
        self._load_whole_seg_btn.setEnabled(False)
        whole_seg_row.addWidget(self._load_whole_seg_btn)
        whole_seg_row.addStretch()
        nav_layout.addLayout(whole_seg_row)

        main_layout.addWidget(nav)

        # --- Scrollable question panel ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self._questions_container = QWidget()
        self._questions_layout = QVBoxLayout()
        self._questions_layout.setSpacing(6)
        self._questions_container.setLayout(self._questions_layout)
        scroll.setWidget(self._questions_container)
        main_layout.addWidget(scroll, stretch=1)

        # --- Footer: save + status ---
        # Two rows of buttons and the status line under them, so the panel
        # fits a small screen (one row ran off a small laptop screen).
        footer = QFrame()
        footer_outer = QVBoxLayout()
        footer_outer.setContentsMargins(0, 0, 0, 0)
        footer.setLayout(footer_outer)
        footer_layout = QHBoxLayout()
        footer_row2 = QHBoxLayout()
        footer_outer.addLayout(footer_layout)
        footer_outer.addLayout(footer_row2)

        self._save_btn = QPushButton("Save Review")
        self._save_btn.setStyleSheet("font-weight: bold; background: #2d5016; color: white;")
        self._save_btn.setToolTip("Save all reviewed segments to *_causal_review.json")
        self._save_btn.clicked.connect(self._save_review)
        self._save_btn.setEnabled(False)
        footer_layout.addWidget(self._save_btn)

        self._save_advance_btn = QPushButton("Save Segment + Next")
        self._save_advance_btn.setToolTip(
            "Record this segment's answers and advance to the next "
            "(key: \\ backslash)"
        )
        self._save_advance_btn.clicked.connect(self._save_segment_and_advance)
        self._save_advance_btn.setEnabled(False)
        footer_layout.addWidget(self._save_advance_btn)

        self._save_next_video_btn = QPushButton("Save Review + Next Video")
        self._save_next_video_btn.setStyleSheet("background: #16405a; color: white;")
        self._save_next_video_btn.setToolTip(
            "Save this video's review and load the next video in the Pending queue."
        )
        self._save_next_video_btn.clicked.connect(self._save_and_next_video)
        self._save_next_video_btn.setEnabled(False)
        footer_layout.addWidget(self._save_next_video_btn)

        self._flag_session_btn = QPushButton("Flag Session (note)")
        self._flag_session_btn.setStyleSheet("background: #5a3a16; color: white;")
        self._flag_session_btn.setToolTip(
            "Record a note on this mouse+day session (every P# of this date) "
            "-- e.g. a cage artifact affecting every video shot that day. The "
            "notes box is the reason. Only a note: nothing is moved or held; "
            "it is carried into the session's results so it can be found later."
        )
        self._flag_session_btn.clicked.connect(self._flag_session)
        self._flag_session_btn.setEnabled(False)
        footer_row2.addWidget(self._flag_session_btn)

        # Triage only: the reviewer noticed the SEGMENTATION is wrong (not just
        # one element) -- the whole video needs manual re-segmentation, so it
        # moves to the deep-review queue right now instead of waiting for the
        # per-element answers to finish.
        self._escalate_btn = QPushButton("Escalate: bad segmentation -> re-segmentation")
        self._escalate_btn.setStyleSheet("background: #5a1616; color: white;")
        self._escalate_btn.setToolTip(
            "The segment boundaries themselves are wrong (offset, missing, or "
            "misplaced cuts). Saves what you have answered so far and moves the "
            "whole video to the re-segmentation queue, where the cuts are fixed. "
            "Put what you saw in the notes first -- it becomes the routing reason."
        )
        self._escalate_btn.clicked.connect(self._escalate_to_deep_review)
        self._escalate_btn.setVisible(not self._deep_review)
        self._escalate_btn.setEnabled(False)
        footer_row2.addWidget(self._escalate_btn)

        # Deep-review only: mark this video cleared so the watcher re-injects it.
        self._clear_deep_btn = QPushButton("Clear -> re-enter pipeline")
        self._clear_deep_btn.setStyleSheet("background: #3a5a16; color: white; font-weight: bold;")
        self._clear_deep_btn.setToolTip(
            "Re-segmentation done: save the review and mark this video cleared. "
            "The next pass re-runs it from the step after segmentation (your "
            "cuts are kept; reaches, outcomes and every check run again): by "
            "itself when the automatic watcher runs, otherwise when you press "
            "'Run the pipeline now' on the Run Pipeline tab. Only "
            "possible once its cuts were saved in the Re-segmentation tool since "
            "it arrived."
        )
        self._clear_deep_btn.clicked.connect(self._clear_deep_review)
        self._clear_deep_btn.setVisible(self._deep_review)
        self._clear_deep_btn.setEnabled(False)
        footer_row2.addWidget(self._clear_deep_btn)

        footer_layout.addStretch()
        footer_row2.addStretch()

        self._status_label = QLabel("Load a video to begin")
        self._status_label.setStyleSheet("color: #888;")
        self._status_label.setWordWrap(True)
        footer_outer.addWidget(self._status_label)

        main_layout.addWidget(footer)

        # Connect frame change
        self.viewer.dims.events.current_step.connect(self._on_frame_change)

    # ===================================================================
    # Video loading (reuses GT widget patterns)
    # ===================================================================

    def _browse_video(self):
        try:
            from mousereach.config import Paths
            default_dir = str(Paths.PROCESSING_ROOT) if Paths.PROCESSING_ROOT else ""
        except Exception:
            default_dir = ""

        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", default_dir,
            "Video Files (*.mp4 *.avi);;All Files (*)"
        )
        if path:
            # A video opened by hand is not a queue bundle: end the queue
            # session first. WHY: the window kept the previous bundle's folder
            # and manifest, so Escalate, Flag Session and Clear acted on that
            # OTHER video's bundle under this video's name -- a route of the
            # wrong folder, and answers saved into a bundle that is not this
            # video's. With no bundle loaded those buttons say so and do
            # nothing. The queue folder itself is kept (_queue_pending_dir),
            # so "Save Review + Next Video" takes up the queue again; the bundle
            # being left counts as visited, as when the next-video button leaves it.
            left = getattr(self, "_bundle_dir", None)
            if left is not None:
                seen = getattr(self, "_reviewed_this_session", None)
                if seen is None:
                    seen = self._reviewed_this_session = set()
                seen.add(str(left))
            _let_claim_go(left)
            self._bundle_dir = None
            self._manifest = None
            self._load_video(Path(path))
            self._update_routing_banner()

    def load_from_manifest(self, manifest: Dict[str, Any], bundle_dir: Path) -> None:
        """Load a copy-free review bundle.

        The bundle dir holds only the four algo JSONs + manifest.json; the mp4
        and DLC pose are loaded from the manifest's canonical paths (they live
        in different dirs and are never copied). See mousereach.review.staging
        for how bundles are produced.

        The manifest's paths are ABSOLUTE, so they go stale when a folder above
        the bundle is renamed; the video is therefore resolved (manifest path,
        else the bundle's own copy) -- see mousereach.review.bundle_media.
        """
        from mousereach.review.bundle_media import resolve_bundle_video
        bundle_dir = Path(bundle_dir)
        video = resolve_bundle_video(manifest, bundle_dir)
        if video is None:
            # WHY stop before touching self._manifest/_bundle_dir: the video
            # already on screen must stay paired with its own bundle, or a save
            # would land in the wrong bundle.
            stem = manifest.get("video_stem") or bundle_dir.name
            # Counted as visited, so the next-video button does not hand the
            # same unopenable bundle straight back.
            seen = getattr(self, "_reviewed_this_session", None)
            if seen is None:
                seen = self._reviewed_this_session = set()
            seen.add(str(bundle_dir))
            # The queue is known even though this bundle cannot be shown. WHY:
            # when this is the FIRST bundle of a launch nothing else ever set
            # the queue folder, so the next-video button stayed disabled and,
            # pressed later, said "No review queue found" -- the reviewer had
            # to relaunch to get past one unopenable bundle.
            self._queue_pending_dir = bundle_dir.parent
            if not getattr(self, "video_path", None):
                try:
                    self._save_next_video_btn.setEnabled(True)
                except Exception:
                    pass
            show_error(
                f"Could not open review bundle {stem}: no video at the "
                f"manifest's path ({manifest.get('canonical_video_path')}) and "
                f"no {stem}.mp4 inside the bundle folder ({bundle_dir}).")
            return
        # One review window per video (review_claims): the bundle
        # left is let go, this one claimed. A video another window has open is
        # still opened when it was asked for by name -- the person is told.
        prev = getattr(self, "_bundle_dir", None)
        if prev is not None and Path(prev) != bundle_dir:
            _let_claim_go(prev)
        from . import review_claims
        if not review_claims.claim(bundle_dir):
            show_warning("Another review window has %s open (%s). Answers saved "
                         "in both are merged, the later one winning on a pellet "
                         "both answered." % (bundle_dir.name,
                                             review_claims.holder(bundle_dir) or "unknown"))
        self._manifest = dict(manifest)
        self._bundle_dir = bundle_dir
        self._queue_pending_dir = bundle_dir.parent
        self._load_video(video)
        self._update_routing_banner()

    def closeEvent(self, event):
        """Closing the window lets its video go (review_claims)."""
        _let_claim_go(getattr(self, "_bundle_dir", None))
        super().closeEvent(event)

    def _update_routing_banner(self):
        """Say WHY this video is in deep review and what the right action is.

        Routing-aware on purpose: what clearing (or fixing) means depends on
        why the video was routed here, and the guidance must never propose
        re-segmentation for a video that is not here because the segmentation
        is wrong. Every action named is a button in this tool -- the tool has
        to be usable end-to-end with no one to interpret the queue.
        """
        banner = getattr(self, "_routing_banner", None)
        if banner is None:
            return
        if not self._deep_review:
            self._update_triage_banner(banner)
            return
        bundle = getattr(self, "_bundle_dir", None)
        stem = self._video_stem
        if not bundle or not stem:
            banner.setVisible(False)
            return
        try:
            from mousereach.review.release_cli import (
                _routing_reason, _names_segmentation,
            )
            reason = _routing_reason(Path(bundle), stem)
        except Exception:
            reason = ""
        # Why it was in a queue before a re-run from segmentation took it back
        # (a reviewer's escalation and note), under whatever this banner says.
        earlier = _kept_reasons_line(bundle, stem)
        _set_text = banner.setText
        if earlier:
            def _set_text(text, _orig=banner.setText):
                _orig(text + "<br>" + earlier)
        base = "padding:6px; border-radius:3px; font-size:12px;"
        # WHY every recorded reason is shown: a banner that shows a reason
        # only when it names segmentation or "qc" tells the reviewer "no
        # routing reason was recorded" for every other one -- the quality
        # triage that could not run, a session a reviewer flagged (with their
        # note), a reason typed on the routing command. The reason is the
        # only thing that says what is asked of the reviewer.
        import html as _html
        shown = _html.escape(reason or "")
        flagged = "reviewer flagged session"
        if reason and _names_segmentation(reason):
            banner.setStyleSheet(base + "background:#16405a; color:white;")
            _set_text(
                "<b>Why this video is here:</b> %s<br>"
                "The segment CUTS are in question. Fix them in the "
                "Re-segmentation tool -- or, if they are actually fine, confirm "
                "them there -- and save; saving releases the video. Nothing "
                "leaves this queue until its cuts have been saved there." % shown)
        elif reason and reason.lower().startswith("triage_failed"):
            banner.setStyleSheet(base + "background:#5a4a16; color:white;")
            _set_text(
                "<b>Why this video is here:</b> the pipeline's automatic "
                "quality check could not run on this video, so nothing has "
                "checked it (%s).<br>"
                "<b>Your job:</b> watch enough to judge whether the tracking "
                "follows the paw and pellet and whether the cuts fall on the "
                "tray advances. If it does, confirm the cuts in the "
                "Re-segmentation tool and save, then press Clear -- nothing "
                "leaves this queue until its cuts have been saved there. If the "
                "tracking is visibly broken, do NOT Clear: press \"Flag "
                "Session (needs review)\" instead." % shown)
        elif reason and "qc" in reason.lower():
            # What the check found, read from the bundle's _triage.json (the
            # routed reason is only the bare word; release_cli.qc_hold_findings
            # says why it stays that way).
            from mousereach.review.release_cli import qc_hold_findings
            found = qc_hold_findings(Path(bundle), stem)
            found_html = ("<b>What the check found:</b><br>&nbsp;&bull; %s<br>"
                          % "<br>&nbsp;&bull; ".join(_html.escape(f) for f in found)
                          if found else
                          "<b>What the check found:</b> not recorded with this "
                          "video (no quality-check file in the bundle).<br>")
            banner.setStyleSheet(base + "background:#5a4a16; color:white;")
            _set_text(
                "<b>Why this video is here:</b> the pipeline's own quality "
                "self-check flagged the video (%s).<br>" % shown
                + found_html +
                "<b>Your job:</b> watch enough to judge whether the tracking "
                "follows the paw and pellet. If it does, confirm the cuts in "
                "the Re-segmentation tool and save, then press Clear -- nothing "
                "leaves this queue until its cuts have been saved there; the "
                "flag stays attached to this video's data either way. If the "
                "tracking is visibly broken, do NOT Clear: press \"Flag "
                "Session (needs review)\" instead.")
        elif reason and reason.lower().startswith(flagged):
            # "reviewer flagged session <key> -- <the reviewer's note>"
            head, _, note = reason.partition(" -- ")
            banner.setStyleSheet(base + "background:#5a2a16; color:white;")
            _set_text(
                "<b>Why this video is here:</b> a %s.<br>"
                "<b>The reviewer's note:</b> %s<br>"
                "<b>Your job:</b> check this video for what the note "
                "describes. Confirm or fix its cuts in the Re-segmentation "
                "tool and save, answer anything flagged, then press Clear."
                % (_html.escape(head), _html.escape(note) if note
                   else "(none was written)"))
        elif reason:
            banner.setStyleSheet(base + "background:#3a3a3a; color:white;")
            _set_text(
                "<b>Why this video is here:</b> %s<br>"
                "Look it over with that in mind, answer anything flagged, "
                "confirm or fix its cuts in the Re-segmentation tool and save, "
                "then press Clear." % shown)
        else:
            banner.setStyleSheet(base + "background:#3a3a3a; color:white;")
            _set_text(
                "<b>Why this video is here:</b> no routing reason was "
                "recorded (an older bundle -- that is a bookkeeping gap, not "
                "your problem).<br>Look it over, answer anything flagged, "
                "confirm or fix its cuts in the Re-segmentation tool and save, "
                "then press Clear.")
        banner.setVisible(True)

    _TRIAGE_KIND_WORDS = {
        "reach_uncertain": "causal reach",
        "outcome_uncertain": "outcome",
        "both_uncertain": "outcome + causal reach",
    }

    def _update_triage_banner(self, banner) -> None:
        """Say what is open on the segment on screen, and why it was flagged
        when there is a reason beyond that -- nothing else. Only that segment
        (a reviewer needs only the note for the segment being looked at).
        Nothing about earlier answers or re-cut segments: a reviewer answers
        what is open, and those words only made it unclear what to do -- with
        one exception: on a video that has had a re-run from segmentation a
        person ordered, an earlier answer, recheck or note the new cuts could
        not place is shown in words on the open pellet its frames touch, or
        the nearest pellet when none does (causal_review_io.earlier_answers_on),
        so it is not lost to the person asked again.
        """
        if not self._video_stem or not self._segment_list:
            banner.setVisible(False)
            return
        seg = self._segment_list[self._current_seg_idx]
        lines = []
        if self._current_seg_idx in (getattr(self, "_triaged_indices", []) or []):
            try:
                kind, _ = self._segment_triage(seg)
            except Exception:
                kind = None
            why = plain_flag_reason(seg.get("flag_reason")) if seg.get("flag_reason") else ""
            lines.append("<b>Open:</b> %s%s" % (self._TRIAGE_KIND_WORDS.get(kind, "open"),
                                                " (%s)" % why if why else ""))
            import html as _html
            try:
                span = (int(seg.get("start_frame")), int(seg.get("end_frame")))
            except (TypeError, ValueError):
                span = None
            every = []
            for s in self._segment_list:
                try:
                    every.append((int(s.get("start_frame")), int(s.get("end_frame"))))
                except (TypeError, ValueError):
                    continue
            for words in earlier_answers_on(span, getattr(self, "_unmatched_answers", None),
                                            getattr(self, "_segments_data", None),
                                            current_spans=every,
                                            review_doc=getattr(self, "_review_history_doc", None)):
                lines.append(_html.escape(words))
        # The lab suspended the hand-score comparison for this session
        # (hand_scores.suspension): say so on every segment, so a reviewer
        # knows there is no bench score to weigh and why.
        kept = (getattr(self, "_outcomes_data", None) or {}).get("hand_scores") or {}
        if kept.get("verdict") == "suspended":
            lines.append("<b>Bench comparison suspended</b> for this session: %s"
                         % (kept.get("reason") or "no reason recorded"))
        # Why it was in a queue before a re-run from segmentation took it
        # back (a reviewer's escalation and note): kept beside the video.
        earlier = _kept_reasons_line(getattr(self, "_bundle_dir", None), self._video_stem)
        if earlier:
            lines.append(earlier)
        if not lines:
            banner.setVisible(False)
            return
        banner.setStyleSheet("padding:6px; border-radius:3px; font-size:12px; "
                             "background:#3a2a5a; color:white;")
        banner.setText("<br>".join(lines))
        banner.setVisible(True)

    # frames of context padded around a reach when windowing a segment
    WINDOW_PAD = 45
    # Land the playhead this many frames BEFORE the likely reach starts, so the
    # reviewer sees the pellet's pre-reach state and can watch the reach happen.
    OPEN_LEAD = 25

    def _load_video(self, video_path: Path):
        """One-time setup: a lazy full-video layer + overlays + algo data.

        The video is added ONCE as a decode-on-demand image layer, so its
        extent is stable and we NEVER swap image layers on navigation. Repeated
        layer add/remove or in-place data swaps churn the vispy/OpenGL renderer
        and crash it here (OpenGL fault / evented-model stack overflow). With a
        static full-video layer, navigation just moves the playhead to the
        segment's reach -- nothing to churn. A new video swaps the layers' data
        once (the pillar circle's redraw loop is not used, as it overflowed the stack).
        """
        import cv2

        self.video_path = video_path
        self._video_label.setText(f"Loading: {video_path.name}")
        self._progress.setVisible(True)
        self._progress.setValue(0)

        try:
            # Resolve preview / scale
            video_stem = video_path.stem.replace("_preview", "")
            if "DLC" in video_stem:
                video_stem = video_stem.split("DLC")[0].rstrip("_")
            self._video_stem = video_stem

            preview_path = video_path.parent / f"{video_stem}_preview.mp4"
            if "_preview" not in video_path.stem and preview_path.exists():
                self._actual_video = preview_path
                self.scale_factor = 0.75
            else:
                self._actual_video = video_path
                self.scale_factor = 1.0

            cap = cv2.VideoCapture(str(self._actual_video))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")
            self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
            self.frame_offset = 0
            self.frame_window_end = self.n_frames - 1
            self._progress.setValue(20)

            # Lazy, decode-on-demand video layer. Navigation never touches it.
            # On the next video the SAME layer gets the new video: deleting it
            # and adding a new one made napari rebuild its display objects,
            # about half of a next-video load.
            lazy = self._make_lazy_video(self._actual_video, self.n_frames, h, w)
            if self.video_layer is not None and self.video_layer in self.viewer.layers:
                self.video_layer.data = lazy
                self.video_layer.name = video_path.stem
            else:
                self.video_layer = self.viewer.add_image(
                    lazy, name=video_path.stem, rgb=True)
                review_keys_on_layer(self.video_layer, self._review_keys)
            self._progress.setValue(40)

            # Load pose + algo/segments FIRST (both cheap) so the DLC overlay can
            # be built only over the frames the reviewer will actually visit --
            # on an over-long video the segments occupy a small slice of ~37k
            # frames, and windowing the overlay is the biggest load-time win.
            self._load_dlc_data()
            self._load_algo_data()
            # The cuts are the segments file's, always (_build_segment_list).
            self._build_segment_list()
            self._progress.setValue(60)

            # DLC overlay (windowed to the segment span) + pillar overlay
            # (per-frame callback). Built once; navigation just moves the playhead.
            self._add_dlc_points_layer(frame_span=self._segment_overlay_span())
            self._progress.setValue(85)

            self._enable_controls(True)
            # Resume: load any prior review, restore answers, skip to the first
            # segment no person has answered.
            self._load_saved_review()
            self._show_current_segment()

            self._video_label.setText(
                f"Loaded: {video_path.name}  --  {self.n_frames} frames, "
                f"{len(self._segment_list)} segments (lazy)"
            )
            self._progress.setValue(100)

        except Exception as e:
            # Nothing of a half-loaded video may stay usable. WHY: the new
            # video's name was already set while the previous video's answers,
            # segments and bundle were still held, so a save (or Escalate,
            # Flag Session, Clear) after a failed load wrote the PREVIOUS
            # video's answers under THIS video's name, into a bundle that is
            # not its own. Forgetting all of it makes every button say "no
            # video loaded" until a video loads cleanly. A queue bundle that
            # failed to load counts as visited this session, so the next-video
            # button does not hand the same broken bundle straight back. The
            # queue folder is kept and that button stays usable, so the
            # reviewer goes on to the next bundle without relaunching.
            failed_bundle = getattr(self, "_bundle_dir", None)
            if failed_bundle is not None:
                seen = getattr(self, "_reviewed_this_session", None)
                if seen is None:
                    seen = self._reviewed_this_session = set()
                seen.add(str(failed_bundle))
            self.video_path = None
            self._video_stem = None
            self._review_records = {}
            self._segment_list = []
            self._current_seg_idx = 0
            _let_claim_go(failed_bundle)
            self._bundle_dir = None
            self._manifest = None
            try:
                self._enable_controls(False)
            except Exception:
                pass
            try:
                queue_known = self._pending_dir() is not None
            except Exception:
                queue_known = False
            if queue_known:
                try:
                    self._save_next_video_btn.setEnabled(True)
                except Exception:
                    pass
            show_error(f"Error loading video: {e}\n\nNothing is loaded; open "
                       f"another video"
                       + (" or press 'Save Review + Next Video' to go on to the "
                          "next video in the queue." if queue_known else "."))
            import traceback
            traceback.print_exc()
        finally:
            self._progress.setVisible(False)

    def _make_lazy_video(self, path: Path, n_frames: int, h: int, w: int):
        """Return a decode-on-demand array-like for the whole video.

        Uses a custom __getitem__ array (_LazyVideo) rather than a dask stack:
        dask's stack-of-37k-delayed graph makes per-frame slicing O(n_frames)
        and freezes scrubbing/playback. _LazyVideo slices in O(1) with a frame
        cache + sequential-read fast path.
        """
        video = _LazyVideo(path, n_frames, h, w)
        self._frame_cache = video._cache
        self._lazy_video = video
        return video

    def _release_video_file(self) -> None:
        """Stop holding the video's mp4 open (see _LazyVideo.close). Called
        before this window moves the video to another queue: on Windows an
        open file cannot be moved, and the route left the mp4 behind."""
        video = getattr(self, "_lazy_video", None)
        if video is not None:
            video.close()

    def _relevant_reach(self, seg: Dict[str, Any]) -> Optional[Dict[str, int]]:
        """The reach the reviewer should open ON for a segment.

        Priority (this is the whole point of the tool -- always land on the
        evaluated element, never on a segment boundary or arbitrary frame):
          1. YOUR corrected causal reach, if you've reviewed this segment and set
             one -- once you correct it, THAT is the evaluated element.
          2. the algo's causal reach (touched)
          3. the MOST-LIKELY candidate reach -- nearest the interaction frame,
             the same reach the panel highlights -- for miss / triaged.
        None only if the segment genuinely has no reaches.
        """
        rec = self._review_records.get(seg["segment_num"]) if getattr(self, "_review_records", None) else None
        if rec:
            hc = (rec.get("human") or {}).get("causal_reach")
            if hc and hc.get("start") is not None and hc.get("end") is not None:
                return {"start": int(hc["start"]), "end": int(hc["end"])}
        cr = seg.get("causal_reach")
        if cr:
            return {"start": int(cr["start"]), "end": int(cr["end"])}
        # Triaged / miss: open on the MOST-LIKELY candidate reach -- the same one
        # the question panel highlights -- so the playhead and the suggested reach
        # agree (not the LAST reach, which often disagrees).
        ml = self._most_likely_reach(seg)
        if ml is not None:
            return {"start": int(ml["start"]), "end": int(ml["end"])}
        return None

    def _most_likely_reach(self, seg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The candidate reach the reviewer most likely needs -- the one nearest
        the interaction frame, i.e. the SAME reach the question panel highlights.
        Falls back to the last candidate, then any reach. Keeps the playhead and
        the panel's suggested reach in agreement."""
        all_reaches = seg.get("all_reaches") or []
        if not all_reaches:
            return None
        cand_ids = self._candidate_reach_ids(seg)
        cands = ([r for r in all_reaches if r.get("reach_id") in cand_ids]
                 if cand_ids is not None else list(all_reaches)) or list(all_reaches)
        ifr = seg.get("interaction_frame")
        if ifr is not None:
            return min(cands, key=lambda r: min(abs(r["start"] - ifr),
                                                abs(r["end"] - ifr)))
        return max(cands, key=lambda r: r.get("start", 0))

    def _opens_at_end(self, seg: Dict[str, Any]) -> bool:
        """An 'untouched' call is judged by where the pellet is at the END of
        its segment, so it opens there -- whether or not the mouse reached.
        WHY: an untouched call with no reaches already opened at the end, but
        one with reaches (every hand-score mismatch the algorithm called
        untouched) opened on its last reach, often hundreds of frames earlier,
        and the reviewer had to skip forward to see the pellet. A reach the reviewer has
        chosen for it still comes first (_relevant_reach)."""
        if seg.get("outcome") not in OUTCOMES_WITHOUT_A_REACH:
            return False
        rec = (getattr(self, "_review_records", None) or {}).get(seg["segment_num"])
        hc = ((rec or {}).get("human") or {}).get("causal_reach")
        return not (hc and hc.get("start") is not None)

    def _compute_segment_window(self, seg: Dict[str, Any]) -> Tuple[int, int]:
        """Absolute frame range to frame for a segment: the RELEVANT REACH plus a
        few frames each side, clamped to the segment: touched -> causal reach;
        miss/triaged -> the most likely reach; untouched -> the segment's end
        (_opens_at_end).
        """
        pad = self.WINDOW_PAD
        sf, ef = int(seg["start_frame"]), int(seg["end_frame"])
        reach = None if self._opens_at_end(seg) else self._relevant_reach(seg)
        if reach is None:
            # No reaches at all -> don't force watching the whole segment. Frame
            # the segment-CHANGING move (the tray cycle at the segment end): open
            # ~30 frames before it (the full video stays scrubbable to watch it).
            lead = 30
            return (max(sf, ef - lead - pad), min(self.n_frames - 1, ef + 15))
        return (max(sf, min(reach["start"] - pad, ef)),
                max(sf, min(reach["end"] + pad, ef)))

    def _load_frame_window(self, frame_range: Tuple[int, int]):
        """Frame the current segment: record the window bounds so the playhead
        and playback stay near the relevant reach. No layer manipulation -- the
        lazy video layer is static, so navigation can't churn/crash the renderer.
        The actual playhead jump happens in _navigate_to_segment.
        """
        fr_start = max(0, int(frame_range[0]))
        fr_end = min(self.n_frames - 1, int(frame_range[1]))
        if fr_end < fr_start:
            fr_end = fr_start
        self.frame_offset = fr_start
        self.frame_window_end = fr_end

    def _load_dlc_data(self):
        """Load DLC H5 for overlays.

        In manifest (bundle) mode the pose h5 is loaded from the manifest's
        canonical path (it lives in a different dir than the mp4); otherwise we
        glob the video's parent dir.
        """
        if not self.video_path:
            return
        import pandas as pd
        candidates = []
        manifest = getattr(self, "_manifest", None)
        if manifest:
            # WHY resolve, not the raw manifest path: it is absolute and goes
            # stale on a folder rename; the bundle's own pose is the fallback.
            try:
                from mousereach.review.bundle_media import resolve_bundle_pose
                pose = resolve_bundle_pose(
                    manifest, getattr(self, "_bundle_dir", None), self._video_stem)
            except Exception:
                pose = None
            if pose is not None:
                candidates.append(pose)
        candidates.extend(self.video_path.parent.glob(f"{self._video_stem}*.h5"))
        for h5_path in candidates:
            try:
                df = pd.read_hdf(h5_path)
                df.columns = ['_'.join([str(c) for c in col[1:]]) for col in df.columns]
                self.dlc_df = df
                return
            except Exception:
                pass
        self.dlc_df = None

    def _segment_overlay_span(self, margin: int = 60) -> Optional[Tuple[int, int]]:
        """The frame span the reviewer actually visits -- [min segment start, max
        segment end] padded by ``margin`` frames -- used to window the DLC overlay
        so an over-long video's junk tail isn't decorated needlessly. Returns None
        (whole video) when there are no segments."""
        segs = getattr(self, "_segment_list", None) or []
        if not segs:
            return None
        # Only the segments the reviewer will actually open: triaged-only in
        # triage mode (often a handful), every segment otherwise. On an over-long
        # video whose segments span the whole recording, this is what makes the
        # window narrow.
        try:
            vis = self._visible_indices()
        except Exception:
            vis = list(range(len(segs)))
        visible = [segs[i] for i in vis] if vis else segs
        starts = [int(s["start_frame"]) for s in visible if s.get("start_frame") is not None]
        ends = [int(s["end_frame"]) for s in visible if s.get("end_frame") is not None]
        if not starts or not ends:
            return None
        return (min(starts) - margin, max(ends) + margin)

    def _add_dlc_points_layer(self, frame_span: Optional[Tuple[int, int]] = None):
        """Add the DLC tracking-points overlay (built once).

        Built ONLY over ``frame_span`` (inclusive) when given -- the reviewer only
        ever visits the segment windows, which on an over-long (camera-kept-
        rolling) video are a small fraction of the ~37k frames. Restricting the
        overlay to that span is the single biggest load-time win: it slashes both
        the point count and the per-point text-label cost, which together
        dominate the load (measured ~5s -> ~1s on a 37k-frame video). None =
        whole video (backward-compatible). napari renders only the current
        frame, so nothing changes on nav; frames outside the span (the junk tail)
        simply carry no overlay, which is fine -- there's nothing to review there.
        """
        if self.dlc_df is None:
            return
        df = self.dlc_df
        n = len(df)
        lo, hi = (0, n - 1)
        if frame_span is not None:
            lo = max(0, int(frame_span[0]))
            hi = min(n - 1, int(frame_span[1]))
        in_span = np.zeros(n, dtype=bool)
        in_span[lo:hi + 1] = True
        bodyparts = sorted({col[:-2] for col in df.columns if col.endswith('_x')})
        colors_base = [
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
            [1, 0.5, 0], [0.5, 0, 1], [0, 1, 0.5], [1, 0, 0.5]
        ]
        scale = self.scale_factor
        frames_all = np.arange(n)

        pts_chunks, col_chunks, bp_list = [], [], []
        for i, bp in enumerate(bodyparts):
            xcol, ycol, lcol = f'{bp}_x', f'{bp}_y', f'{bp}_likelihood'
            if xcol not in df.columns or ycol not in df.columns:
                continue
            xs = df[xcol].to_numpy(dtype=float)
            ys = df[ycol].to_numpy(dtype=float)
            lks = df[lcol].to_numpy(dtype=float) if lcol in df.columns else np.ones(n)
            valid = ~(np.isnan(xs) | np.isnan(ys)) & in_span
            if not valid.any():
                continue
            fv = frames_all[valid]
            xv = xs[valid] * scale
            yv = ys[valid] * scale
            lv = np.clip(lks[valid], 0.0, 1.0)
            alpha = np.where(lv < 0.5, 0.05,
                             0.10 + 0.90 * (((lv - 0.5) / 0.5) ** 2))
            base = np.array(colors_base[i % len(colors_base)], dtype=float)
            m = len(fv)
            pts_chunks.append(np.column_stack([fv, yv, xv]))
            col_chunks.append(np.column_stack([np.tile(base, (m, 1)), alpha]))
            bp_list.extend([bp] * m)

        points_data = (np.vstack(pts_chunks) if pts_chunks
                       else np.empty((0, 3)))
        point_colors = (np.vstack(col_chunks) if col_chunks
                        else np.empty((0, 4)))

        # Name labels in deep review only. Building a label for every point
        # costs load time and every frame, and triage does not need them; in
        # deep review the labels jumping is what tells a reviewer it is time to
        # call a new segment.
        labels = bool(self._deep_review)
        # On the next video the SAME layer gets the new points (see the video
        # layer in _load_video) -- and a video with no points empties it, so
        # the previous video's dots do not stay on screen.
        if self.points_layer is not None and self.points_layer in self.viewer.layers:
            self.points_layer.data = points_data
            # Re-take the list of dots on screen NOW, before the colours are set.
            # napari keeps that list (which points sit on the current frame) and
            # skips re-taking it while the layer is hidden. A reviewer who hid the
            # dots and moved to a video with fewer points then crashed the load:
            # setting the colours redraws, the redraw read the previous video's
            # list, and that list pointed past the end of the new points
            # ("index ... is out of bounds").
            # force=True re-takes it even while hidden.
            self.points_layer.refresh(force=True)
            if len(points_data):
                self.points_layer.face_color = point_colors
                if labels:
                    self.points_layer.features = {'bp': bp_list}
        elif len(points_data):
            extra = ({'features': {'bp': bp_list},
                      'text': {'string': '{bp}', 'size': 7, 'color': 'white',
                               'translation': [0, -7, 0]}} if labels else {})
            self.points_layer = self.viewer.add_points(
                points_data, name='DLC Points', size=3,
                face_color=point_colors, **extra,
            )
            review_keys_on_layer(self.points_layer, self._review_keys)

    # ===================================================================
    # Algo data loading
    # ===================================================================

    def _load_algo_data(self):
        """Load segments, reaches, outcomes, and assignments JSONs.

        In manifest (bundle) mode the JSONs live in the bundle dir, not next to
        the canonical mp4.
        """
        if not self.video_path:
            return
        bundle_dir = getattr(self, "_bundle_dir", None)
        parent = Path(bundle_dir) if bundle_dir else self.video_path.parent
        stem = self._video_stem

        def _try_load(suffix: str) -> Dict[str, Any]:
            path = parent / f"{stem}{suffix}"
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
            return {}

        self._segments_data = _try_load("_segments.json")
        if not self._segments_data:
            self._segments_data = _try_load("_segmentation.json")
        self._reaches_data = _try_load("_reaches.json")
        self._outcomes_data = _try_load("_pellet_outcomes.json")
        self._assignments_data = _try_load("_reach_assignments.json")

    def _review_dir(self) -> Path:
        """Where to SAVE the review: the bundle dir in manifest mode (so it
        travels with the bundle Pending->Reviewed), else next to the video.
        Loading checks both locations."""
        bd = getattr(self, "_bundle_dir", None)
        return Path(bd) if bd else self.video_path.parent

    def _algo_dir(self) -> Path:
        """Where the algo output JSONs live (the bundle dir in manifest mode)."""
        bd = getattr(self, "_bundle_dir", None)
        return Path(bd) if bd else self.video_path.parent

    def _load_saved_review(self):
        """Load a prior review (if any) so answered segments restore their
        answers and the walk RESUMES at the first segment no person has answered.

        A segment counts as done when a person's answer covers its frames
        (segment_answered), whatever the algorithm has said since: a person's
        answer is what happened in those frames. An answer given before a
        re-cut counts on the new pellet that is the same presentation as its
        frames (causal_review_io.answer_survives_recut); one that cannot be
        placed is kept and its pellet asked, with the answer shown.
        """
        self._review_records = {}
        # Check next to the video (canonical) first, then the bundle dir, so a
        # review saved under either location is always found.
        candidates = []
        bd = getattr(self, "_bundle_dir", None)
        if bd:
            candidates.append(Path(bd))
        if self.video_path.parent not in candidates:
            candidates.append(self.video_path.parent)
        self._unmatched_answers = []
        self._restore_notes = []
        # EVERY copy -- the bundle's, the one beside the video, and the
        # durable copy -- and for each segment the newest statement a person
        # made about its frames (merge_review_copies). WHY: taking
        # the first copy that has any records and never reading the durable one
        # would start a bundle opened without a working copy empty, and the
        # save would overwrite the durable copy's earlier answers with "not
        # reviewed" placeholders.
        copies = review_copies(self._video_stem, candidates)
        # recut_keys: when a re-cut set these cuts and which cuts it
        # replaced -- an answer given before then follows its frames
        # (causal_review_io.answer_survives_recut).
        _cut = recut_keys(getattr(self, "_segments_data", None))
        current = [dict({"segment_num": s["segment_num"],
                         "start_frame": s.get("start_frame"),
                         "end_frame": s.get("end_frame")}, **_cut)
                   for s in self._segment_list]
        human = self._segmentation_is_human()
        doc, merge_notes = merge_review_copies(copies, current, human_segmentation=human)
        # The review's document without its segments (its ordered re-run record among them, a record only), passed to the banner's earlier answers.
        self._review_history_doc = {k: v for k, v in (doc or {}).items() if k != "segments"}
        # Each saved answer goes back on the CURRENT segment whose frames it
        # covers, as the release check and the results step match it -- never
        # by segment number, which a re-cut reassigns (restore_review_for_segments
        # says what went wrong). Placeholders (reviewed: False) do not count as
        # done; answers that match no segment are carried, never applied.
        if doc is not None:
            restored, unmatched, notes = restore_review_for_segments(
                doc, current, human_segmentation=human)
            notes = list(dict.fromkeys(list(merge_notes) + list(notes)))
            for n in notes:
                logger.debug("review restore %s: %s", self._video_stem, n)
            # Shown to the reviewer in the triage banner: an earlier answer that
            # was not used must say so on screen, or the reviewer meets the same
            # question again with no idea why.
            self._restore_notes = list(notes)
            self._review_records = restored
            self._unmatched_answers = unmatched

        def _done(seg):
            return segment_answered(seg, self._review_records)

        # Triage walks only the pellets still OPEN when the video loads. A video
        # comes back (the nightly hand-score check) for new pellets, but its
        # pellet file still flags the ones a person answered before, and "Next"
        # would walk those too, showing the earlier answers -- "the thing that
        # was unsure has already been answered". A pellet
        # answered in this session stays in the walk (it was open at load), so
        # Prev reaches it.
        if self._triage_only and self._triaged_indices:
            still_open = open_triaged_indices(self._triaged_indices,
                                              self._segment_list, self._review_records)
            if len(still_open) < len(self._triaged_indices):
                logger.debug("review restore %s: %d answered pellet(s) not walked",
                             self._video_stem,
                             len(self._triaged_indices) - len(still_open))
            self._triaged_indices = still_open
        # ...and never a pellet ground truth already answered on these same
        # frames (a person's answer about the correct
        # pellet is never asked again; triage_status.gt_resolved_segments, the
        # rule the release check applies). A bundle with ground truth is shown
        # at all only when some flagged pellet is still open
        # (_bundle_needs_review), and only those are walked.
        if self._triage_only and self._triaged_indices:
            gt_done = ground_truth_answered(self._video_stem, candidates, current,
                                            human)
            if gt_done:
                self._triaged_indices = [
                    i for i in self._triaged_indices
                    if self._segment_list[i]["segment_num"] not in gt_done]

        idx = self._first_visible_idx()
        for i in self._visible_indices():
            if not _done(self._segment_list[i]):
                idx = i
                break
        self._current_seg_idx = idx

        if self._segment_list:
            self._status_label.setText(
                f"Opening segment {self._segment_list[idx]['segment_num']}")

    def _build_segment_list(self):
        """Build the unified segment list from segments + outcomes + assignments.

        The cuts come from the segments file and nowhere else. WHY: this window
        once had its own re-cut editor, which saved cuts as a
        ``manual_segmentation`` block inside the review file. That editor is
        gone (a wrong cut is fixed in deep review, which writes the segments
        file), but the window kept building its pellets from such a block when
        an old review had one -- so it showed cuts no pipeline step uses, asked
        about segments with no algorithm outcome, and its answers were matched
        against the real cuts later. An old block is now history only: the
        save carries it along unchanged (causal_review_io.save_causal_review),
        and nothing reads it."""
        self._segment_list = []

        # Extract boundaries
        boundaries = []
        if "boundaries" in self._segments_data:
            for b in self._segments_data["boundaries"]:
                if isinstance(b, dict):
                    boundaries.append(int(b.get("frame", b.get("index", 0))))
                else:
                    boundaries.append(int(b))
        elif "segments" in self._segments_data:
            for s in self._segments_data["segments"]:
                sf = s.get("start_frame")
                ef = s.get("end_frame")
                if sf is not None and ef is not None:
                    if not boundaries:
                        boundaries.append(int(sf))
                    boundaries.append(int(ef) + 1)

        if len(boundaries) < 2:
            self._status_label.setText("No segments found in algo data")
            return

        # Build segment entries
        n_segments = len(boundaries) - 1

        # The algorithm's files may describe OTHER cuts than the segments file
        # (a person re-cut the video in the re-segmentation queue and the
        # pipeline has not run on the new cuts yet): their per-segment results
        # are then another pellet's (causal_review_io.algo_files_on_other_cuts
        # says why). None of them is shown: every pellet is open (no algorithm
        # call to agree with), and each pellet's reaches are the detected
        # reaches inside its own frames.
        other_cuts = algo_files_on_other_cuts(self._segments_data, self._reaches_data)
        self._algo_on_other_cuts = other_cuts
        if other_cuts:
            logger.warning("%s: %s; the algorithm's calls are not shown, every pellet "
                           "is asked", self._video_stem, other_cuts)
            show_warning(f"{other_cuts}. The algorithm's calls are not shown: every "
                         "pellet is asked, and each pellet's reaches are the detected "
                         "reaches inside its frames.")

        # Index outcomes by segment_num
        outcomes_by_seg: Dict[int, Dict] = {}
        for seg in ([] if other_cuts else self._outcomes_data.get("segments", [])):
            sn = seg.get("segment_num")
            if sn is not None:
                outcomes_by_seg[int(sn)] = seg

        # Index reaches by segment_num from assignments
        assignments_by_seg: Dict[int, List[Dict]] = {}
        for r in ([] if other_cuts else self._assignments_data.get("reaches", [])):
            sn = r.get("segment_num")
            if sn is not None:
                assignments_by_seg.setdefault(int(sn), []).append(r)

        # Raw reaches (from the reach detector) grouped by segment. Flatten both
        # storage formats to one list first.
        raw_reaches_by_seg: Dict[int, List[Dict]] = {}
        _all_raw: List[Dict] = []
        if isinstance(self._reaches_data.get("reaches"), list):
            _all_raw = list(self._reaches_data["reaches"])            # flat (v8+)
        elif isinstance(self._reaches_data.get("segments"), list):
            for _s in self._reaches_data["segments"]:                # nested
                _all_raw.extend(_s.get("reaches", []))

        if isinstance(self._reaches_data.get("reaches"), list) or other_cuts:
            # Flat reach list -- or a nested one made on other cuts, whose
            # grouping is another pellet's: each reach goes to the segment
            # whose window contains its midpoint.
            for r in _all_raw:
                mid = (int(r.get("start_frame", 0)) + int(r.get("end_frame", 0))) // 2
                for seg_idx in range(n_segments):
                    if boundaries[seg_idx] <= mid < boundaries[seg_idx + 1]:
                        raw_reaches_by_seg.setdefault(seg_idx + 1, []).append(r)
                        break
        elif isinstance(self._reaches_data.get("segments"), list):
            # Nested format on the algo's own boundaries: trust the detector's
            # per-segment grouping.
            for seg in self._reaches_data["segments"]:
                sn = seg.get("segment_num")
                if sn is not None:
                    raw_reaches_by_seg[int(sn)] = seg.get("reaches", [])

        for seg_idx in range(n_segments):
            seg_num = seg_idx + 1
            # The one definition of a pellet's frames (pellet_span): the
            # frames saved on every answer, and the frames the gate and the
            # results step match answers against.
            start_frame, end_frame = pellet_span(boundaries, seg_idx)

            # The segmenter emits one segment per pellet presentation and drops
            # the pre/post no-pellet brackets, so EVERY segment is a real pellet
            # segment (the validated pipeline scores all N as pellet outcomes)
            # and gets the full review flow. In the segmenter's numbering,
            # segment N == pellet N. (If the segmenter is later fixed to emit the
            # two bracket segments, revisit this.)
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

            # Find the causal reach from assignments
            causal_reach = None
            assigned_reaches = assignments_by_seg.get(seg_num, [])
            for ar in assigned_reaches:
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
            #     The human must make the outcome call.  ("OUTCOME CALL" tag)
            #   reach_uncertain   -> algo-3 committed a touched outcome but algo-4
            #     pinned NO causal reach. The outcome is algo-confirmed; the human
            #     must identify the reach.  ("TRIAGED (reach)" tag)
            _TOUCHED = ("retrieved", "displaced_sa", "displaced_outside")
            outcome_uncertain = (outcome == "triaged") or flagged
            reach_uncertain = (outcome in _TOUCHED) and (causal_reach is None)

            self._segment_list.append({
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

        self._recompute_triaged_indices()

    # ===================================================================
    # Triaged-only navigation helpers
    # ===================================================================

    def _is_triaged(self, seg: Dict) -> bool:
        """A segment needs human triage: the algo could not call the outcome
        (outcome_uncertain) or committed a touched outcome with no causal reach
        (reach_uncertain)."""
        return bool(seg.get("outcome_uncertain") or seg.get("reach_uncertain"))

    def _recompute_triaged_indices(self) -> None:
        self._triaged_indices = [
            i for i, s in enumerate(self._segment_list) if self._is_triaged(s)]

    def _visible_indices(self) -> List[int]:
        """Segment indices the reviewer walks: the worklist's segments when a
        worklist is loaded, else triaged-only in triage mode, else every
        segment."""
        wl = self._worklist_indices()
        if wl is not None:
            return wl
        if self._triage_only:
            return self._triaged_indices
        return list(range(len(self._segment_list)))

    def _first_visible_idx(self) -> int:
        vis = self._visible_indices()
        return vis[0] if vis else 0

    def _next_visible_idx(self, cur: int) -> Optional[int]:
        for i in self._visible_indices():
            if i > cur:
                return i
        return None

    def _prev_visible_idx(self, cur: int) -> Optional[int]:
        prev = None
        for i in self._visible_indices():
            if i < cur:
                prev = i
            else:
                break
        return prev

    # ===================================================================
    # Segment display
    # ===================================================================

    def _show_current_segment(self):
        """Update the question panel for the current segment."""
        if not self._segment_list:
            return

        seg = self._segment_list[self._current_seg_idx]
        vis = self._visible_indices()

        if self._triage_only and vis:
            pos = (vis.index(self._current_seg_idx) + 1
                   if self._current_seg_idx in vis else "?")
            self._seg_label.setText(
                f"Triaged element: {pos} / {len(vis)}  "
                f"(seg #{seg['segment_num']}, "
                f"frames {seg['start_frame']}-{seg['end_frame']})"
            )
        else:
            self._seg_label.setText(
                f"Segment: {self._current_seg_idx + 1} / {len(self._segment_list)}  "
                f"(seg #{seg['segment_num']}, "
                f"frames {seg['start_frame']}-{seg['end_frame']})"
            )

        # Update nav button state (visible-list aware: in triaged-only mode the
        # arrows step between triaged elements, not raw segments).
        self._prev_seg_btn.setEnabled(self._prev_visible_idx(self._current_seg_idx) is not None)
        self._next_seg_btn.setEnabled(self._next_visible_idx(self._current_seg_idx) is not None)

        # Load ONLY this segment's reach window (fast; no full-video decode)
        self._load_frame_window(self._compute_segment_window(seg))

        # Navigate playhead within the loaded window
        self._navigate_to_segment(seg)

        # Build question panel
        self._build_question_panel(seg)
        # The triage banner is about the segment on screen, so it follows it.
        if not self._deep_review and getattr(self, "_routing_banner", None) is not None:
            self._update_triage_banner(self._routing_banner)

        # Pre-populate from saved record if re-visiting
        self._restored_panel = None
        if seg["segment_num"] in self._review_records:
            self._restore_answers(seg["segment_num"])

    def _navigate_to_segment(self, seg: Dict[str, Any]):
        """Open the playhead ON the relevant reach -- the causal reach for a
        touched segment, the last reach for a miss/triaged segment -- NOT on a
        segment-relative frame. An untouched call opens at the segment's end
        instead (_opens_at_end)."""
        reach = None if self._opens_at_end(seg) else self._relevant_reach(seg)
        if reach is not None:
            # Land a bit BEFORE the reach so the reviewer sees the pellet's
            # pre-reach state and can watch the reach happen.
            target = int(reach["start"]) - self.OPEN_LEAD
        else:
            # no reaches -> open ~30 frames before the segment-changing move (end)
            target = int(seg["end_frame"]) - 30
        target = max(self.frame_offset, min(self.frame_window_end, target))
        try:
            self.viewer.dims.set_current_step(0, target)
        except Exception:
            pass

    def _build_question_panel(self, seg: Dict[str, Any]):
        """Build the editable question panel for one segment."""
        # Clear existing questions
        while self._questions_layout.count():
            child = self._questions_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        # --- Segment info banner ---
        banner = QFrame()
        banner.setStyleSheet(
            "QFrame { background: #1a3a5c; border: 1px solid #2a5a8c; padding: 6px; }"
        )
        banner_layout = QVBoxLayout()
        banner_layout.setContentsMargins(6, 4, 6, 4)
        banner.setLayout(banner_layout)

        seg_info = (
            f"<b>Segment {seg['segment_num']}</b> "
            f"(frames {seg['start_frame']}-{seg['end_frame']})"
        )
        if seg["is_boundary"]:
            seg_info += "  --  <i>BOUNDARY (no pellet)</i>"
        else:
            # Always tell the reviewer which pellet the algo thinks this is
            # (segmenter numbering: segment N == pellet N). Fall back to the
            # segment number if pellet_num wasn't populated in the algo output.
            pnum = seg.get("pellet_num")
            if pnum is None:
                pnum = seg.get("segment_num")
            seg_info += f"  --  <b>Pellet #{pnum}</b>"

        if seg.get("outcome"):
            seg_info += f"  --  Algo outcome: <b>{seg['outcome']}</b>"

        if seg.get("outcome_uncertain"):
            seg_info += "  --  <span style='color: #ffa500;'>OUTCOME CALL</span>"
        if seg.get("reach_uncertain"):
            seg_info += "  --  <span style='color: #ffcc00;'>TRIAGED (reach)</span>"

        banner_layout.addWidget(QLabel(seg_info))

        # Nothing on screen says a segment was answered before or re-cut: a
        # reviewer answers what is open, and those words only confused it.
        # Earlier answers are still filled in below.

        if seg.get("causal_reach"):
            cr = seg["causal_reach"]
            cr_info = (
                f"Algo causal reach: frames {cr['start']}-{cr['end']}"
                f"  (label: {cr.get('label', '?')})"
            )
            cr_label = QLabel(cr_info)
            cr_label.setStyleSheet("color: #8ac; font-size: 11px;")
            banner_layout.addWidget(cr_label)

        self._questions_layout.addWidget(banner)

        # --- Boundary segments: no causal questions ---
        if seg["is_boundary"]:
            no_q = QLabel(
                "<i>Boundary segment (no pellet) -- no causal questions. "
                "Advance to next segment.</i>"
            )
            no_q.setWordWrap(True)
            no_q.setStyleSheet("color: #888; padding: 8px;")
            self._questions_layout.addWidget(no_q)
            self._questions_layout.addStretch()
            wrap_all_labels(self._questions_container)
            return

        # Store question widget references for answer collection
        self._q_widgets: Dict[str, Any] = {}

        # Triaged-only reviewer: present ONLY the open question(s) for this
        # triaged element, driven by WHY it was triaged. The pellet is shown in
        # the banner above (not a question); a wrong pellet is a segmentation
        # issue: the reviewer answers nothing and presses "Escalate: bad
        # segmentation -> deep review".
        #   reach_uncertain   -> outcome is algo-known; pick the causal reach.
        #   outcome_uncertain -> the causal reach is pinned (1 candidate); pick
        #                        what it did to the pellet.
        #   both_uncertain    -> pick which reach (if any) acted, then what it did.
        kind, cand_reaches = self._segment_triage(seg)
        self._panel_kind = kind
        self._pinned_reach = None

        def _hdr(text):
            lbl = QLabel(text)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("font-weight: bold; margin-bottom: 4px;")
            self._questions_layout.addWidget(lbl)

        if kind == "reach_uncertain":
            _hdr(f"The outcome is '<span style='color:#8f8'>{seg.get('outcome')}</span>' "
                 f"(algo-confirmed). Which reach caused it?")
            self._questions_layout.addWidget(self._make_reach_picker(seg))
            # Override: the algo-confirmed outcome can still be wrong.
            self._questions_layout.addWidget(QLabel(
                "<i>Outcome also wrong? Correct it here:</i>"))
            self._questions_layout.addWidget(
                self._make_outcome_picker(seg, require_pick=False))

        elif kind == "outcome_uncertain":
            r = cand_reaches[0] if cand_reaches else None
            self._pinned_reach = r
            if r is not None:
                _hdr(f"Causal reach pinned: <span style='color:#8cf'>reach "
                     f"{r.get('reach_id')}</span> (frames {r['start']}-{r['end']}). "
                     f"What did it do to the pellet?")
            else:
                _hdr("Something moved the pellet but no reach was detected. "
                     "What happened to the pellet?")
            self._questions_layout.addWidget(
                self._make_outcome_picker(seg, require_pick=True))
            # Override: the pinned reach can be wrong -- pick a different one
            # ("Show all reaches" reaches one algo-4 ruled out as a miss).
            self._questions_layout.addWidget(QLabel(
                "<i>Wrong reach? Pick the correct one here:</i>"))
            self._questions_layout.addWidget(self._make_reach_picker(seg))

        else:  # both_uncertain
            _hdr("Neither the causal reach nor the outcome is known. Pick which "
                 "reach (if any) acted, then what it did "
                 "(choose 'untouched' if nothing happened).")
            self._questions_layout.addWidget(self._make_reach_picker(seg))
            self._questions_layout.addWidget(
                self._make_outcome_picker(seg, require_pick=True))

        # An outcome of 'untouched' says nothing reached the pellet, so it cannot
        # also have a causal reach. Keep the two answers from contradicting each
        # other instead of leaving it to the reviewer to notice.
        combo = self._q_widgets.get("_outcome_combo")
        if combo is not None and self._q_widgets.get("_reach_picker"):
            combo.currentTextChanged.connect(self._sync_reach_picker_to_outcome)
            self._sync_reach_picker_to_outcome(combo.currentText())

        # --- Ignore windows (abnormal non-reach events) -- on ANY non-boundary
        # segment, independent of the reach questions above ---
        self._questions_layout.addWidget(self._make_abnormal_ranges_widget(seg))

        # --- Notes ---
        notes_group = QGroupBox("Notes")
        notes_layout = QVBoxLayout()
        notes_group.setLayout(notes_layout)
        self._notes_edit = _NotesTextEdit()
        self._notes_edit.setPlaceholderText("Optional free-text notes for this segment...")
        self._notes_edit.setMaximumHeight(60)
        notes_layout.addWidget(self._notes_edit)
        self._questions_layout.addWidget(notes_group)

        self._questions_layout.addStretch()
        # Every label in the question panel wraps to the panel's width, so a
        # long banner or prompt never runs off the right edge on a small
        # screen (review/small_screen.py).
        wrap_all_labels(self._questions_container)

    # ===================================================================
    # Question widgets
    # ===================================================================

    def _make_yes_no_question(
        self,
        question_text: str,
        key: str,
        correction_widget_factory=None,
    ) -> QGroupBox:
        """Create a Yes/No toggle question with optional inline correction."""
        group = QGroupBox()
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 4, 6, 4)
        group.setLayout(layout)

        q_label = QLabel(question_text)
        q_label.setWordWrap(True)
        q_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(q_label)

        btn_row = QHBoxLayout()
        yes_btn = QPushButton("Yes")
        yes_btn.setCheckable(True)
        yes_btn.setMaximumWidth(60)
        yes_btn.setStyleSheet(
            "QPushButton:checked { background: #28a745; color: white; font-weight: bold; }"
        )
        no_btn = QPushButton("No")
        no_btn.setCheckable(True)
        no_btn.setMaximumWidth(60)
        no_btn.setStyleSheet(
            "QPushButton:checked { background: #dc3545; color: white; font-weight: bold; }"
        )

        btn_group = QButtonGroup(group)
        btn_group.setExclusive(True)
        btn_group.addButton(yes_btn, 1)
        btn_group.addButton(no_btn, 0)

        btn_row.addWidget(yes_btn)
        btn_row.addWidget(no_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Correction widget (hidden by default, shown on No)
        correction_container = QWidget()
        correction_container.setVisible(False)
        correction_layout = QVBoxLayout()
        correction_layout.setContentsMargins(10, 4, 4, 4)
        correction_container.setLayout(correction_layout)

        if correction_widget_factory is not None:
            correction_content = correction_widget_factory()
            if correction_content is not None:
                correction_layout.addWidget(correction_content)

        layout.addWidget(correction_container)

        # Toggle correction visibility based on Yes/No
        def on_toggle(btn_id):
            correction_container.setVisible(btn_id == 0)  # Show on No

        btn_group.idClicked.connect(on_toggle)

        # Store references
        self._q_widgets[key] = {
            "btn_group": btn_group,
            "yes_btn": yes_btn,
            "no_btn": no_btn,
            "correction_container": correction_container,
        }

        return group

    def _candidate_reach_ids(self, seg: Dict):
        """Reach ids algo-4's reduction could NOT rule out as misses for this
        triaged segment -- the few the reviewer should actually consider (the
        rest provably never moved the pellet, so they can't be causal). Cached
        per (video, segment). Returns None when it can't be computed, so the
        caller falls back to showing all reaches."""
        if self.dlc_df is None:
            return None
        all_reaches = seg.get("all_reaches") or []
        if not all_reaches:
            return None
        cache = getattr(self, "_cand_cache", None)
        if cache is None:
            cache = self._cand_cache = {}
        key = (getattr(self, "_video_stem", ""), seg.get("segment_num"))
        if key in cache:
            return cache[key]
        seg_reaches = [
            {"reach_id": r.get("reach_id"), "start_frame": r["start"], "end_frame": r["end"]}
            for r in all_reaches if r.get("reach_id") is not None
        ]
        result = None
        if seg_reaches:
            try:
                from mousereach.assignment.v2.triage_reduction import reduce_triaged_segment
                outcome_known = seg.get("outcome") in (
                    "retrieved", "displaced_sa", "displaced_outside")
                cv_state, cv_valid = self._get_cv_states()
                labels, _ = reduce_triaged_segment(
                    self.dlc_df, int(seg["start_frame"]), int(seg["end_frame"]),
                    seg_reaches, outcome_known=bool(outcome_known),
                    cv_state=cv_state, cv_valid=cv_valid)
                result = {rid for rid, lab in labels.items() if lab != "miss"}
            except Exception:
                result = None
        cache[key] = result
        return result

    def _get_cv_states(self):
        """Per-video CV pellet localization (CV_ON / CV_OFF / CV_GONE per frame)
        for the TRIAGED frames only, computed once per video and cached. This is
        the confluence signal the reduction uses to verify the pellet's on/off
        state where the small keypoint is unreliable (it both recovers dropped
        on-pillar reads and overrides a fragile keypoint 'off'). Only the triaged
        segments' frames are decoded, so it stays fast. Returns (None, None) if
        the video/CV is unavailable -- the reduction then uses its safe
        keypoint-only fallback (conservative off->off gate).

        Off by default: CV decodes the video (slow over the NAS -- ~15s on a
        video whose triaged segments span most of it). The CLI --cv flag opts in.
        Without it the reduction uses its fast, safe DLC-only path, which still
        narrows via the departure recursion."""
        if not getattr(self, "_use_cv", False):
            return None, None
        if self.dlc_df is None:
            return None, None
        cache = getattr(self, "_cv_cache", None)
        if cache is None:
            cache = self._cv_cache = {}
        stem = getattr(self, "_video_stem", "")
        if stem in cache:
            return cache[stem]
        result = (None, None)
        try:
            from mousereach.review.staging import (
                resolve_canonical_paths, DEFAULT_CONNECTOME_ROOT)
            from mousereach.lib.dlc_cleaning import clean_dlc_bodyparts
            from mousereach.lib.pillar_geometry import compute_pillar_geometry_series
            from mousereach.lib.cv_pellet_presence import compute_cv_states
            from mousereach.assignment.v2.triage_reduction import compute_pellet_states
            mp4 = resolve_canonical_paths(stem, DEFAULT_CONNECTOME_ROOT).get("mp4")
            n = len(self.dlc_df)
            needed = []
            for s in self._segment_list:
                if not s.get("is_boundary") and self._is_triaged(s):
                    a = max(0, int(s["start_frame"]))
                    b = min(n - 1, int(s["end_frame"]))
                    if b >= a:
                        needed.extend(range(a, b + 1))
            if mp4 and Path(mp4).exists() and needed:
                on, off, paw = compute_pellet_states(self.dlc_df, 0, n - 1)
                sub = clean_dlc_bodyparts(self.dlc_df, other_bodyparts_to_clean=("Pellet",))
                g = compute_pillar_geometry_series(sub)
                st, vv, _ = compute_cv_states(
                    mp4, g["pillar_cx"].to_numpy(float), g["pillar_cy"].to_numpy(float),
                    g["pillar_r"].to_numpy(float), on, off, paw,
                    sub["Pellet_x"].to_numpy(float), sub["Pellet_y"].to_numpy(float),
                    self.dlc_df["Pellet_likelihood"].to_numpy(float),
                    frames_needed=needed)
                result = (st, vv)
        except Exception:
            result = (None, None)
        cache[stem] = result
        return result

    def _segment_triage(self, seg: Dict):
        """Classify WHY this segment is triaged and return (kind, candidates):

          reach_uncertain   -- outcome is algo-committed; the causal reach is
                               open. candidates = reaches algo-4 couldn't rule
                               out as misses.
          outcome_uncertain -- exactly one candidate reach survives, so the
                               causal reach is effectively pinned; the outcome
                               is open. candidates = [that reach].
          both_uncertain    -- outcome unknown AND zero or >1 candidate reaches
                               -- both are open.

        candidates is a list of the seg's reach dicts ({start,end,reach_id}).
        """
        all_reaches = seg.get("all_reaches") or []
        cand_ids = self._candidate_reach_ids(seg)
        if cand_ids is None:
            cands = list(all_reaches)
        else:
            cands = [r for r in all_reaches if r.get("reach_id") in cand_ids] or list(all_reaches)
        outcome_known = seg.get("outcome") in (
            "retrieved", "displaced_sa", "displaced_outside", "abnormal",
            "abnormal_exception",
        )
        if outcome_known:
            kind = "reach_uncertain"
        elif len(cands) == 1:
            kind = "outcome_uncertain"
        else:
            kind = "both_uncertain"
        return kind, cands

    def _read_reach_pick(self, rp: Dict):
        """Read the reach chosen in a reach-picker widget dict, or None.

        Radio ids 0..len(candidates)-1 index the candidate list; id ==
        len(candidates) is the manual-entry row, which snaps to an overlapping
        detected reach so a hand-typed range still matches the algo."""
        if not rp:
            return None
        checked_id = rp["reach_group"].checkedId()
        reaches = rp["all_reaches"]
        if 0 <= checked_id < len(reaches):
            r = reaches[checked_id]
            return {"start": r["start"], "end": r["end"], "reach_id": r.get("reach_id")}
        if checked_id == len(reaches):
            return self._snap_to_detected_reach(
                rp["start_spin"].value(), rp["end_spin"].value(),
                rp.get("all_detected", reaches))
        return None

    def _make_reach_picker(self, seg: Dict) -> QWidget:
        """Inline reach picker: choose from detected reaches or draw a new one.

        Shows ONLY the reaches algo-4's reduction could not rule out as misses
        (never every reach), in a height-capped SCROLL AREA. The reach nearest
        the known interaction frame (the likely causal one) is highlighted."""
        w = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)

        all_reaches = seg.get("all_reaches", [])
        # Candidates = reaches algo-4's reduction could not rule out as misses;
        # the reviewer normally only needs these. But the narrowing can be wrong
        # (it ruled out the TRUE reach), so the ruled-out reaches are built too --
        # hidden behind a "Show all reaches" toggle -- so a wrong call is always
        # correctable. Radio ids index into `ordered` (candidates first).
        cands = self._candidate_reach_ids(seg)
        if cands is not None:
            candidate_reaches = [r for r in all_reaches if r.get("reach_id") in cands]
            other_reaches = [r for r in all_reaches if r.get("reach_id") not in cands]
        else:
            candidate_reaches, other_reaches = list(all_reaches), []
        if not candidate_reaches:
            candidate_reaches, other_reaches = list(all_reaches), []
        ordered = candidate_reaches + other_reaches
        n_cand = len(candidate_reaches)
        n_ruled = len(other_reaches)
        if n_ruled > 0:
            layout.addWidget(QLabel(
                f"Pick the causal reach -- {n_cand} candidate(s) "
                f"({n_ruled} ruled out as misses):"))
        else:
            layout.addWidget(QLabel(
                f"Pick the correct causal reach ({n_cand} reach(es)):"))

        reach_group = QButtonGroup(w)
        reach_group.setExclusive(True)

        # "No reach" has to be an option a reviewer can actually choose. Some
        # outcomes cannot have a causal reach at all: 'untouched' means nothing
        # reached the pellet, so naming a reach that caused it is a statement
        # that contradicts itself. A radio group also cannot be un-checked by
        # clicking, so without an explicit option here a reviewer who picked a
        # reach and then decided none applied had no way to take it back.
        # Its id is deliberately outside the range _read_reach_pick understands,
        # so choosing it reads back as no reach at all.
        none_rb = QRadioButton("No reach -- nothing acted on this pellet")
        none_rb.setStyleSheet("color: #d88;")
        NO_REACH_ID = len(all_reaches) + 2
        reach_group.addButton(none_rb, NO_REACH_ID)
        layout.addWidget(none_rb)

        # Likely causal reach = the shown reach nearest the known interaction
        # frame. Highlight it, don't auto-pick.
        ifr = seg.get("interaction_frame")
        best_i = None
        if ifr is not None and candidate_reaches:
            best_i = min(
                range(n_cand),
                key=lambda j: min(abs(candidate_reaches[j]["start"] - ifr),
                                  abs(candidate_reaches[j]["end"] - ifr)))

        # Height-capped, scrollable list of detected reaches.
        reaches_box = QWidget()
        reaches_layout = QVBoxLayout()
        reaches_layout.setContentsMargins(2, 2, 2, 2)
        reaches_layout.setSpacing(1)
        reaches_box.setLayout(reaches_layout)
        other_radios = []
        for i, r in enumerate(ordered):
            is_other = i >= n_cand
            label = f"Reach {r.get('reach_id', i)}: frames {r['start']}-{r['end']}"
            if i == best_i:
                label += "   * nearest interaction frame"
            elif is_other:
                label += "   (ruled out as miss)"
            rb = QRadioButton(label)
            rb.setProperty("reach_data", r)
            if i == best_i:
                rb.setStyleSheet("font-weight: bold;")
            elif is_other:
                rb.setStyleSheet("color: #999;")
                rb.setVisible(False)           # revealed by the "Show all reaches" toggle
                other_radios.append(rb)
            reach_group.addButton(rb, i)
            reaches_layout.addWidget(rb)
        # Default the selection to the highlighted (likely causal) reach so the
        # reviewer confirms or overrides rather than starting from nothing --
        # unless the outcome on record cannot have a causal reach, in which case
        # pre-picking one would be asserting something impossible.
        if seg.get("outcome") in OUTCOMES_WITHOUT_A_REACH:
            none_rb.setChecked(True)
        elif best_i is not None:
            btn = reach_group.button(best_i)
            if btn is not None:
                btn.setChecked(True)

        # Selecting a reach moves the viewer to its first frame. Reviewers were
        # having to select, then reach for a separate button, to see the thing
        # they had just selected.
        def _on_reach_selected(button):
            rid = reach_group.id(button)
            if 0 <= rid < len(ordered):
                self._goto_frame(ordered[rid]["start"])
        reach_group.buttonClicked.connect(_on_reach_selected)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(reaches_box)
        scroll.setMaximumHeight(160)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        layout.addWidget(scroll)

        # "Show all reaches" -- reveal the ruled-out reaches so the reviewer can
        # override a wrong narrowing and pick a reach algo-4 called a miss.
        if other_radios:
            show_all = QCheckBox(f"Show all reaches ({n_ruled} ruled out)")
            show_all.toggled.connect(
                lambda checked, radios=other_radios: [rb.setVisible(bool(checked)) for rb in radios])
            layout.addWidget(show_all)

        # Option: undetected reach (manual entry) -- outside the scroll so it is
        # always visible.
        manual_rb = QRadioButton("Undetected reach (enter frames manually):")
        reach_group.addButton(manual_rb, len(ordered))
        layout.addWidget(manual_rb)

        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Start:"))
        start_spin = QSpinBox()
        start_spin.setRange(0, self.n_frames - 1)
        start_spin.setValue(seg["start_frame"])
        start_spin.setMaximumWidth(80)
        manual_row.addWidget(start_spin)
        manual_row.addWidget(QLabel("End:"))
        end_spin = QSpinBox()
        end_spin.setRange(0, self.n_frames - 1)
        end_spin.setValue(seg["end_frame"])
        end_spin.setMaximumWidth(80)
        manual_row.addWidget(end_spin)
        manual_row.addStretch()
        layout.addLayout(manual_row)
        # Choosing manual entry means a frame gets typed next: give Start the
        # keyboard so the number lands in the box, not on the video's keys
        # (review/keyboard.py). clicked, not toggled: restoring a saved answer
        # must not move the keyboard.
        manual_rb.clicked.connect(
            lambda: (start_spin.setFocus(), start_spin.selectAll()))

        # (Abnormal / non-reach events are marked with the standalone "Ignore
        # windows" section on the segment -- not a reach-picker option -- so they
        # can be recorded even when every reach is a genuine miss.)

        # Jump button for each reach
        jump_row = QHBoxLayout()
        jump_btn = QPushButton("Jump to selected reach")
        jump_btn.clicked.connect(
            lambda: self._jump_to_selected_reach(reach_group, ordered, start_spin)
        )
        jump_row.addWidget(jump_btn)
        jump_row.addStretch()
        layout.addLayout(jump_row)

        # The causal reach's first and last frame, ALWAYS shown and always
        # checked by the person when a reach is named ("a causal answer always
        # includes the person checking that reach's
        # start/end, even if not asked"). Filled with the picked reach's frames;
        # the person corrects them if needed; naming the reach confirms them.
        # Saved as human.causal_reach_bounds (causal_review_io.CAUSAL_BOUNDS_KEY).
        bounds_box = QGroupBox("Causal reach: its first and last frames (correct them only if they are wrong)")
        bounds_row = QHBoxLayout()
        bounds_box.setLayout(bounds_row)
        bounds_row.addWidget(QLabel("First:"))
        b_start = QSpinBox()
        b_start.setRange(0, max(0, self.n_frames - 1))
        b_start.setMaximumWidth(80)
        bounds_row.addWidget(b_start)
        bounds_row.addWidget(QLabel("Last:"))
        b_end = QSpinBox()
        b_end.setRange(0, max(0, self.n_frames - 1))
        b_end.setMaximumWidth(80)
        bounds_row.addWidget(b_end)
        # No separate "Checked" tick: naming a reach IS the
        # person's statement that it is this reach with these frames; a reach
        # whose frames are wrong is corrected here or entered by hand. The box
        # is kept, hidden, only so older code paths that set it still work.
        b_checked = QCheckBox("Checked: these are its first and last frames")
        b_checked.setVisible(False)
        bounds_row.addWidget(b_checked)
        bounds_row.addStretch()
        layout.addWidget(bounds_box)

        rp = {
            "reach_group": reach_group,
            "none_button": none_rb,
            "reach_radios": [reach_group.button(i) for i in range(len(ordered))],
            "all_reaches": ordered,        # radio ids index into THIS (candidates first, then ruled-out)
            "all_detected": all_reaches,   # every detected reach -- for snapping a manual entry
            "manual_button": manual_rb,
            "start_spin": start_spin,
            "end_spin": end_spin,
            "bounds_start": b_start,
            "bounds_end": b_end,
            "bounds_checked": b_checked,
        }
        self._q_widgets["_reach_picker"] = rp
        reach_group.buttonClicked.connect(lambda _b: self._fill_causal_bounds(rp))
        start_spin.valueChanged.connect(
            lambda _v: manual_rb.isChecked() and self._fill_causal_bounds(rp))
        end_spin.valueChanged.connect(
            lambda _v: manual_rb.isChecked() and self._fill_causal_bounds(rp))
        self._fill_causal_bounds(rp)

        return w

    def _fill_causal_bounds(self, rp: Dict, frames=None) -> None:
        """Put the named reach's first/last frame in the bounds row (and reset
        the hidden legacy tick). With no
        reach named the row is greyed out."""
        if not rp or "bounds_start" not in rp:
            return
        if frames is None:
            pick = self._read_reach_pick(rp)
            if pick is None:
                pick = getattr(self, "_pinned_reach", None)
            if pick is not None:
                frames = tuple(pick.get("typed") or (pick["start"], pick["end"]))
        on = frames is not None
        for key in ("bounds_start", "bounds_end", "bounds_checked"):
            rp[key].setEnabled(on)
        rp["bounds_checked"].setChecked(False)
        if on:
            rp["bounds_start"].setValue(int(frames[0]))
            rp["bounds_end"].setValue(int(frames[1]))

    def _checked_causal_bounds(self) -> Optional[Dict[str, int]]:
        """The causal reach's first/last frame as the person confirmed them by
        naming the reach (and correcting the frames if needed), or None when no
        reach is named. Naming the reach is the check -- no separate tick."""
        rp = (getattr(self, "_q_widgets", None) or {}).get("_reach_picker") or {}
        box = rp.get("bounds_checked")
        if box is None or not box.isEnabled():
            return None
        return {"start": int(rp["bounds_start"].value()),
                "end": int(rp["bounds_end"].value())}

    def _sync_reach_picker_to_outcome(self, outcome_text: str = "") -> None:
        """Clear and lock the reach picker when the outcome cannot have a reach.

        Without this a reviewer can leave a reach selected, switch the outcome to
        'untouched', and save a record that says both that nothing touched the
        pellet and that a particular reach is what touched it.
        """
        rp = self._q_widgets.get("_reach_picker") or {}
        if not rp:
            return
        if not outcome_text:
            combo = self._q_widgets.get("_outcome_combo")
            outcome_text = combo.currentText() if combo is not None else ""
        impossible = outcome_text in OUTCOMES_WITHOUT_A_REACH

        if impossible:
            none_btn = rp.get("none_button")
            if none_btn is not None:
                none_btn.setChecked(True)
        for rb in (rp.get("reach_radios") or []):
            if rb is not None:
                rb.setEnabled(not impossible)
        for key in ("manual_button", "start_spin", "end_spin"):
            widget = rp.get(key)
            if widget is not None:
                widget.setEnabled(not impossible)
        if "bounds_start" in rp and (impossible or not rp["bounds_start"].isEnabled()):
            # No reach, no bounds to check (an untouched pellet has no reach
            # whose frames anyone judged); back from that, refill. Any other
            # outcome change keeps the frames and the tick as they are.
            self._fill_causal_bounds(rp)

    def _goto_frame(self, frame: int) -> None:
        """Move the viewer to a frame, clamped to the video."""
        try:
            frame = max(0, min(self.n_frames - 1, int(frame)))
            self.viewer.dims.set_current_step(0, frame)
        except Exception:
            pass

    def _jump_to_selected_reach(self, group, reaches, start_spin):
        """Jump viewer to the selected reach's start frame."""
        checked_id = group.checkedId()
        if checked_id < 0:
            return
        if checked_id < len(reaches):
            frame = reaches[checked_id]["start"]
        else:
            frame = start_spin.value()
        frame = max(0, min(self.n_frames - 1, frame))
        try:
            self.viewer.dims.set_current_step(0, frame)
        except Exception:
            pass

    def _make_frame_setter(self, label_text: str, default: int) -> QWidget:
        """Inline frame setter for correcting an end frame."""
        w = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)

        layout.addWidget(QLabel(label_text))
        spin = QSpinBox()
        spin.setRange(0, self.n_frames - 1)
        spin.setValue(default)
        spin.setMaximumWidth(80)
        layout.addWidget(spin)

        use_current_btn = QPushButton("Use current frame")
        use_current_btn.clicked.connect(
            lambda: spin.setValue(int(self.viewer.dims.current_step[0]))
        )
        layout.addWidget(use_current_btn)
        layout.addStretch()

        self._q_widgets["_end_frame_spin"] = spin
        return w

    def _make_outcome_picker(self, seg: Dict, require_pick: bool = False) -> QWidget:
        """Inline outcome picker dropdown.

        require_pick: prepend the "-- select outcome --" sentinel and leave it
        selected, so an outcome-uncertain / both-uncertain segment is only
        resolved once the reviewer actively chooses (we never default to a
        concrete outcome they didn't pick) -- EXCEPT a hand-score mismatch,
        see below."""
        w = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)

        layout.addWidget(QLabel("What did it do to the pellet?"
                                if require_pick else "Correct outcome:"))
        combo = QComboBox()
        current = seg.get("outcome", "")
        # A hand-score mismatch (the bench check sent a finished pellet back
        # because the hand-scored sheet disagrees): the algorithm did commit an
        # outcome, and it is usually the one that is right.
        # So its outcome is pre-selected instead of the sentinel -- "Save
        # Segment + Next" then means "the algorithm was right" -- and every
        # other outcome stays in the list. A pellet the algorithm itself could
        # not decide keeps the sentinel: there is no outcome to offer.
        algo_default = (current in OUTCOME_CHOICES
                        and is_bench_mismatch(seg.get("flag_reason")))
        if require_pick and not algo_default:
            combo.addItem(OUTCOME_PICK_SENTINEL)
        combo.addItems(OUTCOME_CHOICES)
        # Pre-select the current algo outcome only when it's a real one and we're
        # not forcing an explicit pick (or it is a hand-score mismatch).
        if (not require_pick or algo_default) and current in OUTCOME_CHOICES:
            combo.setCurrentText(current)
        layout.addWidget(combo)
        layout.addStretch()

        self._q_widgets["_outcome_combo"] = combo
        return w

    def _make_untouched_correction(self, seg: Dict) -> QWidget:
        """Correction widget for untouched-was-wrong: identify the causal reach + outcome."""
        w = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)

        layout.addWidget(QLabel(
            "This segment was called untouched but it's not. "
            "Identify the causal reach and outcome:"
        ))

        # Reach picker (reuse)
        reach_widget = self._make_reach_picker(seg)
        layout.addWidget(reach_widget)

        # Outcome picker
        outcome_row = QHBoxLayout()
        outcome_row.addWidget(QLabel("Correct outcome:"))
        combo = QComboBox()
        combo.addItems([o for o in OUTCOME_CHOICES if o != "untouched"])
        outcome_row.addWidget(combo)
        outcome_row.addStretch()
        layout.addLayout(outcome_row)

        self._q_widgets["_untouched_outcome_combo"] = combo

        return w

    def _make_abnormal_ranges_widget(self, seg: Dict) -> QWidget:
        """Ignore-window picker: mark frame ranges where a NON-reach event moved
        the pellet (tail bump, artifact). Available on every non-boundary segment
        ALONGSIDE the normal reach scoring -- reaches keep their own miss/causal
        labels. The windows exclude that stretch from causal attribution +
        causal-reach kinematics; if no reach is affirmed causal but a window is
        set, the segment's outcome becomes abnormal_exception (a human-only,
        non-evaluable class)."""
        box = QGroupBox("Ignore windows (abnormal non-reach events)")
        layout = QVBoxLayout()
        box.setLayout(layout)

        info = QLabel(
            "Mark frame ranges with non-reach weirdness (e.g. tail/bump moved the "
            "pellet) to exclude from causal attribution + kinematics. Reaches still "
            "get their own miss/causal scoring.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #9ab; font-size: 11px;")
        layout.addWidget(info)

        summary = QLabel("Ignore windows: (none)")
        summary.setWordWrap(True)
        layout.addWidget(summary)

        ranges: List[Dict[str, Any]] = []

        def _refresh():
            if ranges:
                summary.setText("Ignore windows: " + ", ".join(
                    f"{r['start_frame']}-{r['end_frame']}" for r in ranges))
            else:
                summary.setText("Ignore windows: (none)")

        row = QHBoxLayout()
        row.addWidget(QLabel("Start:"))
        start_spin = QSpinBox()
        start_spin.setRange(0, self.n_frames - 1)
        start_spin.setValue(seg["start_frame"])
        start_spin.setMaximumWidth(80)
        row.addWidget(start_spin)
        start_cur = QPushButton("Use current")
        start_cur.clicked.connect(
            lambda: start_spin.setValue(int(self.viewer.dims.current_step[0])))
        row.addWidget(start_cur)
        row.addWidget(QLabel("End:"))
        end_spin = QSpinBox()
        end_spin.setRange(0, self.n_frames - 1)
        end_spin.setValue(seg["end_frame"])
        end_spin.setMaximumWidth(80)
        row.addWidget(end_spin)
        end_cur = QPushButton("Use current")
        end_cur.clicked.connect(
            lambda: end_spin.setValue(int(self.viewer.dims.current_step[0])))
        row.addWidget(end_cur)
        row.addStretch()
        layout.addLayout(row)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add ignore window")
        clear_btn = QPushButton("Clear windows")
        btn_row.addWidget(add_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        def _add():
            s, e = int(start_spin.value()), int(end_spin.value())
            if e < s:
                s, e = e, s
            ranges.append({"start_frame": s, "end_frame": e, "reason": ""})
            _refresh()

        def _clear():
            ranges.clear()
            _refresh()

        add_btn.clicked.connect(_add)
        clear_btn.clicked.connect(_clear)

        self._q_widgets["_abnormal_ranges"] = {"ranges": ranges, "refresh": _refresh}
        return box

    # ===================================================================
    # Answer collection
    # ===================================================================

    def _snap_to_detected_reach(self, start, end, all_reaches):
        """A manually-typed [start, end] causal reach, as recorded: the detected
        reach it IS ({start, end, reach_id}) when one covers most of the typed
        frames (causal_review_io.typed_reach_match), otherwise the typed frames
        themselves -- a reach the detector missed, which the results step adds
        to the reach list with these frames (truth_resolver). Either way the
        frames the person typed are kept as ``typed`` for the record.

        A detected reach touching the typed frames by a
        single frame is not taken instead, as an answer could land on the wrong
        reach."""
        s, e = int(start), int(end)
        r = typed_reach_match(s, e, all_reaches)
        if r is not None:
            return {"start": r["start"], "end": r["end"], "reach_id": r.get("reach_id"),
                    "typed": [s, e]}
        return {"start": s, "end": e, "typed": [s, e]}

    def _collect_answers(self) -> Optional[Dict[str, Any]]:
        """Collect current segment's answers from the question widgets.

        Returns None if the segment has no questions (boundary segment), or if
        the answer cannot count for this segment -- then ``self._answer_problem``
        says why (answer_problem: a reach outside the segment's frames, or a
        segment too short to be a pellet presentation). Such an answer is never
        recorded: the pipeline would drop it later without a word, and when the
        event belongs to another pellet the right action is Escalate, not an
        answer.
        """
        self._answer_problem = None
        rec = self._collect_answers_unchecked()
        if rec is None:
            return None
        # A saved answer put back on screen and left as it was is NOT a new
        # answer: the stored record is kept as it is -- its reviewer, its time,
        # and anything the panel cannot show. WHY: re-collecting the panel on Next / Prev / Save
        # and storing it as the person's answer would let merely
        # stepping past an answered pellet rewrite it (a reach restored
        # by an id a re-run had renumbered; an outcome the list did not offer).
        restored = getattr(self, "_restored_panel", None)
        if restored is not None and restored[0] == rec.get("segment_num"):
            if (restored[1] == _answer_signature(rec)
                    and rec.get("segment_num") in self._review_records):
                return copy.deepcopy(self._review_records[rec["segment_num"]])
            # The person changed the panel: from now on it is their new answer,
            # even if they change it back -- the stored record may by then be
            # the changed one, not the one that was restored.
            self._restored_panel = None
        problem = answer_problem(rec, human_segmentation=self._segmentation_is_human())
        if problem and answer_sends_to_reseg(rec, human_segmentation=self._segmentation_is_human()):
            # A causal reach outside this segment's frames: the person saw that
            # reach touch the pellet, so the CUTS are in doubt, not the answer.
            # It is recorded as given, and the video goes to re-segmentation on
            # its own ("if it doesn't make sense, put it
            # in front of the reviewer again"): the return scan and the review
            # gate route it there (causal_review_io.reach_outside_answers).
            # Refusing it would leave the person to remember to Escalate.
            show_warning(f"{problem}\n\nYour answer is recorded. Because of it this "
                         "video will go to re-segmentation automatically once you "
                         "save; after the cuts are fixed it comes back to triage.")
            return rec
        if problem:
            self._answer_problem = problem
            return None
        return rec

    def _segmentation_is_human(self) -> bool:
        """The current cuts were made by a person (the matching takes a person's
        cuts as made, however short). A person's confirmation of the cuts
        counts the same (causal_review_io.cuts_taken_as_made)."""
        from .causal_review_io import cuts_taken_as_made
        return cuts_taken_as_made(getattr(self, "_segments_data", None))

    def _refusal_text(self) -> str:
        """The full message for an answer that was not recorded."""
        return (f"{self._answer_problem}\n\nNothing was recorded for this segment.\n\n"
                "If what you see really happens to a different pellet or segment than "
                "the one shown, the algorithm is on the wrong pellet here: do not answer "
                "-- write what you saw in the notes and press \"Escalate: bad "
                "segmentation -> re-segmentation\". Otherwise choose a reach inside this "
                "segment.")

    def _tell_not_recorded(self, blocking: bool = False) -> None:
        msg = self._refusal_text()
        self._status_label.setText("[NOT RECORDED] " + (self._answer_problem or ""))
        if blocking:
            QMessageBox.warning(self, "Answer not recorded", msg)
        else:
            show_warning(msg)

    def _collect_answers_unchecked(self) -> Optional[Dict[str, Any]]:
        """Build the current segment's record from the question widgets."""
        if not self._segment_list:
            return None

        seg = self._segment_list[self._current_seg_idx]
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
                segment_span=_segment_span(seg),
            )

        answers: Dict[str, Any] = {}
        human_outcome = seg.get("outcome")
        human_causal_reach = seg.get("causal_reach")
        is_phantom = False
        agreed = True

        # Triaged-only: collect the answer(s) for the open question(s), per the
        # reason this element was triaged. The recorded shape is unchanged
        # (human_outcome + human_causal_reach), so the kinematics bridge is
        # unaffected. A left-unanswered element stays 'triaged' -- we never
        # fabricate a decision the reviewer didn't make.
        kind = getattr(self, "_panel_kind", None)
        answers["triage_kind"] = kind

        if kind == "reach_uncertain":
            # Outcome is algo-committed; the reviewer pins the causal reach.
            picked = self._read_reach_pick(self._q_widgets.get("_reach_picker", {}))
            if picked is not None:
                human_causal_reach = picked
                answers["causal_pick"] = picked
                if picked != seg.get("causal_reach"):
                    agreed = False
            # Outcome override: correct the algo-confirmed outcome if it's wrong;
            # an unchanged picker keeps the algo outcome.
            combo = self._q_widgets.get("_outcome_combo")
            otxt = combo.currentText() if combo else None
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
            pinned = getattr(self, "_pinned_reach", None)
            rpick = self._read_reach_pick(self._q_widgets.get("_reach_picker", {}))
            human_causal_reach = rpick if rpick is not None else pinned
            if rpick is not None and rpick != pinned:
                answers["reach_override"] = rpick
                agreed = False
            combo = self._q_widgets.get("_outcome_combo")
            picked = combo.currentText() if combo else None
            if picked and picked != OUTCOME_PICK_SENTINEL:
                human_outcome = picked
                agreed = False  # the algo could not call the outcome; the human did
                answers["outcome_pick"] = picked
                if picked == "untouched":
                    human_causal_reach = None

        elif kind == "both_uncertain":
            # Neither known: outcome first (untouched => no causal reach), else
            # the reviewer also pins which reach acted.
            combo = self._q_widgets.get("_outcome_combo")
            picked = combo.currentText() if combo else None
            if picked and picked != OUTCOME_PICK_SENTINEL:
                human_outcome = picked
                agreed = False
                answers["outcome_pick"] = picked
                if picked == "untouched":
                    human_causal_reach = None
                else:
                    human_causal_reach = self._read_reach_pick(
                        self._q_widgets.get("_reach_picker", {}))
                    answers["causal_pick"] = human_causal_reach

        # Ignore windows: frame ranges where a NON-reach event moved the pellet.
        # Recorded alongside the normal reach scoring (misses stay misses). If no
        # reach is affirmed causal but a window is set, the pellet's displacement
        # was not reach-caused -> the segment outcome is abnormal_exception (a
        # human-only, non-evaluable class, excluded from causal-reach kinematics).
        # The windows also pin WHERE the weirdness is for frame-level exclusion
        # downstream.
        abn = self._q_widgets.get("_abnormal_ranges")
        abnormal_ranges = list(abn["ranges"]) if abn else []
        if abnormal_ranges:
            answers["abnormal_ranges"] = abnormal_ranges
            # No human-affirmed causal reach? (untouched w/ all-miss, or touched
            # w/ the algo reach rejected and no replacement chosen.)
            # No human-affirmed causal reach (reach left unpicked, or the
            # reviewer chose 'untouched') + an ignore-window set => the pellet's
            # displacement was a non-reach event.
            no_causal = human_causal_reach is None
            if no_causal:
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

        notes = self._notes_edit.toPlainText().strip() if hasattr(self, '_notes_edit') else ""

        # The explicit call on every reach of this segment and the causal
        # reach's checked frames (causal_review_io.REACH_CALLS_KEY).
        bounds = self._checked_causal_bounds() if human_causal_reach is not None else None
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
            notes=notes,
            segment_span=_segment_span(seg),
            segment_reaches=seg.get("all_reaches") or [],
            causal_reach_bounds=bounds,
        )

    def _get_toggle_answer(self, key: str) -> Optional[bool]:
        """Get Yes/No/unanswered from a toggle question."""
        q = self._q_widgets.get(key)
        if not q:
            return None
        checked = q["btn_group"].checkedId()
        if checked < 0:
            return None  # unanswered
        return checked == 1  # 1 = Yes, 0 = No

    def _restore_answers(self, segment_num: int):
        """Pre-populate the question panel from a saved review record, including
        the corrections, so a revisited segment shows your work as you left it."""
        rec = self._review_records.get(segment_num)
        if not rec:
            return
        answers = rec.get("answers", {}) or {}
        human = rec.get("human", {}) or {}
        hc = human.get("causal_reach") or {}
        ho = human.get("outcome")

        # The triaged-only panel has no yes/no toggles -- restore the reviewer's
        # decision directly: set the outcome dropdown, and pre-check the picked
        # causal reach (or its manual-entry fallback) in the reach picker.
        if ho:
            combo = self._q_widgets.get("_outcome_combo")
            if combo:
                i = combo.findText(ho)
                if i < 0:
                    # A saved outcome the list does not offer (abnormal_exception,
                    # written when an ignore window is set with no reach) is
                    # added, so the panel shows the answer as saved instead of
                    # falling back to the default.
                    combo.addItem(ho)
                    i = combo.findText(ho)
                combo.setCurrentIndex(i)
        if hc:
            rp = self._q_widgets.get("_reach_picker", {})
            if rp:
                reaches = rp.get("all_reaches", [])
                # By FRAMES, never by reach id: a re-run renumbers the reaches,
                # and the id then names another reach. A reach the person typed
                # goes back in the typed-frames row as typed.
                idx = None
                if hc.get("start") is not None and not hc.get("typed"):
                    try:
                        m = typed_reach_match(int(hc["start"]),
                                              int(hc.get("end", hc["start"])), reaches)
                    except (TypeError, ValueError):
                        m = None
                    idx = next((j for j, r in enumerate(reaches) if r is m), None)
                elif hc.get("start") is None:
                    idx = next((j for j, r in enumerate(reaches)
                                if r.get("reach_id") == hc.get("reach_id")), None)
                if hc.get("typed") and "start_spin" in rp:
                    hc = dict(hc, start=hc["typed"][0], end=hc["typed"][1])
                if idx is not None:
                    btn = rp["reach_group"].button(idx)
                    if btn is not None:
                        btn.setChecked(True)
                elif hc.get("start") is not None and "start_spin" in rp:
                    # saved reach isn't among the candidates -> manual-entry row
                    try:
                        rp["start_spin"].setValue(int(hc["start"]))
                        rp["end_spin"].setValue(int(hc["end"]))
                        man = rp["reach_group"].button(len(reaches))
                        if man is not None:
                            man.setChecked(True)
                    except Exception as err:
                        logger.warning('Could not restore a saved reach answer %s, so its row is blank: %s', hc, err)
                        pass

        # The causal reach's confirmed frames: as saved, else the restored
        # reach's own frames.
        rp = self._q_widgets.get("_reach_picker") or {}
        if "bounds_start" in rp:
            saved_b = human.get("causal_reach_bounds")
            if saved_b and hc:
                try:
                    self._fill_causal_bounds(rp, (int(saved_b["start"]), int(saved_b["end"])))
                    rp["bounds_checked"].setChecked(True)
                except (KeyError, TypeError, ValueError):
                    self._fill_causal_bounds(rp)
            else:
                self._fill_causal_bounds(rp)

        # Restore the ignore windows (abnormal non-reach events).
        abn = self._q_widgets.get("_abnormal_ranges")
        saved_ranges = answers.get("abnormal_ranges")
        if abn is not None and saved_ranges:
            abn["ranges"].clear()
            abn["ranges"].extend(saved_ranges)
            abn["refresh"]()

        notes = rec.get("notes", "")
        if hasattr(self, '_notes_edit') and notes:
            self._notes_edit.setPlainText(notes)

        # What the panel reads as right now, with the saved answer on it: when
        # the person leaves the panel like this, the saved record is kept as is
        # (_collect_answers).
        try:
            shown = self._collect_answers_unchecked()
        except Exception as err:
            logger.warning("Could not read back restored answer for segment %s: %s",
                           segment_num, err)
            shown = None
        if shown is not None:
            self._restored_panel = (segment_num, _answer_signature(shown))

    # ===================================================================
    # Save
    # ===================================================================

    def _save_segment_and_advance(self):
        """Save current segment's answers and advance."""
        record = self._collect_answers()
        if record is None and getattr(self, "_answer_problem", None):
            # Stay on this segment: the reviewer fixes the answer or escalates.
            self._tell_not_recorded(blocking=True)
            return
        if record is not None and not self._passes_double_check(record):
            # "Take another look": nothing saved, same question, same video.
            return
        if record is not None:
            seg_num = record["segment_num"]
            self._review_records[seg_num] = record
            if is_answered(record):
                show_info(f"Segment {seg_num} recorded")
                self._status_label.setText(
                    f"[OK] Recorded segment {seg_num}  "
                    f"({len(self._review_records)} reviewed so far)")
            else:
                # Said plainly, because moving on without picking is allowed
                # and silently leaving the video in triage would look like a bug.
                show_info(f"Segment {seg_num} left open: no outcome was picked")
                self._status_label.setText(
                    f"[OPEN] Segment {seg_num} left open -- no outcome was picked. The "
                    f"video stays in triage until it is answered (pick an outcome, or "
                    f"Escalate if the pellet or the cuts are wrong).")

        nxt = self._next_visible_idx(self._current_seg_idx)
        if nxt is not None:
            self._current_seg_idx = nxt
            self._show_current_segment()
        else:
            show_info("Last triaged element -- saving review and loading next video."
                      if self._triage_only
                      else "Last segment -- saving review and loading next video.")
            self._save_and_next_video()

    # ===================================================================
    # Speed bump: an answer both the algorithm and the tray sheet contradict
    # ===================================================================

    def _passes_double_check(self, record: Dict[str, Any]) -> bool:
        """True to save ``record`` as usual; False when the reviewer chose
        "Take another look" (then nothing may be saved and the same question
        stays open, with the video where it is).

        WHY: answers that look like fatigue errors were found among filed
        pellets -- "retrieved" where both the algorithm and the tray sheet's
        hand score said displaced. The person watching the video outranks
        both, so this never blocks or changes an answer; it only asks once
        more before saving one that BOTH readings contradict. The decision
        lives in review/double_disagreement.py; this method only fetches the
        hand score, shows the box, and notes a kept answer in the record
        (answers["double_disagreement"]) so it can be audited later. No hand
        score to compare with: the answer is saved as usual and one console
        line says the check did not run.

        The hand score is the one the pipeline kept in this video's outcomes
        file when it compared the video with the sheet (hand_scores.record,
        under "hand_scores"). WHY from there: it is the very score the
        pipeline compared with, it travels inside the bundle, and the review
        window needs no setting or access to the scores file."""
        if not record or (record.get("answers") or {}).get("is_boundary"):
            return True
        human = (record.get("human") or {}).get("outcome")
        algo = (record.get("algo") or {}).get("outcome")
        seg_num = record.get("segment_num")
        answers = record.setdefault("answers", {})
        prev = dd.already_kept(self._review_records.get(seg_num), human)
        if prev is not None:
            answers[dd.FIELD] = prev   # already asked about this same answer
            return True
        if not dd.disagrees_with_algorithm(human, algo):
            return True                # agrees with the algorithm (or it has none)
        from mousereach.watcher.hand_scores import pellet_of_record, score_from_outcomes
        # The pellet this answer is about: the record's own true_segment_num
        # when a person said the cuts number it wrongly; none at all when
        # another record of this video says so (pellet_of_record).
        pellet, why_not = pellet_of_record(record, self._review_records)
        hand = None
        if pellet is not None:
            hand, why_not = score_from_outcomes(getattr(self, "_outcomes_data", None), pellet)
        if hand is None:
            print(f"[!] Algorithm-and-sheet check not run for {self._video_stem} "
                  f"segment {seg_num}: {why_not}")
            return True
        if not dd.double_disagreement(human, algo, hand):
            return True
        if not self._ask_keep_answer(dd.dialog_text(human, algo, hand)):
            self._status_label.setText(
                f"[LOOK AGAIN] Segment {seg_num}: nothing saved -- the question "
                f"is still open.")
            return False
        answers[dd.FIELD] = dd.kept_record(human, algo, hand, _get_timestamp())
        return True

    def _ask_keep_answer(self, text: str) -> bool:
        """The box. True = "Keep my answer"; False = "Take another look" (the
        default button, and also what Esc or closing the box means)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Your answer disagrees with the algorithm and the tray sheet")
        box.setText(text)
        keep = box.addButton("Keep my answer", QMessageBox.AcceptRole)
        look = box.addButton("Take another look", QMessageBox.RejectRole)
        box.setDefaultButton(look)
        box.setEscapeButton(look)
        box.exec_()
        return box.clickedButton() is keep

    # ===================================================================
    # Review queue (Pending folder) navigation
    # ===================================================================

    def _pending_dir(self) -> Optional[Path]:
        """The review queue folder (Pending) this window walks.

        Read from _queue_pending_dir, which every queue bundle load sets and which
        Browse and a failed load do NOT clear -- those forget only the bundle on
        screen. Falls back to the bundle's parent for a window that never set it."""
        qd = getattr(self, "_queue_pending_dir", None)
        if qd is not None:
            return Path(qd)
        bd = getattr(self, "_bundle_dir", None)
        return Path(bd).parent if bd else None

    def _review_root(self) -> Optional[Path]:
        """Root of the review corpus (Processing/Review/triage), where corpus-level files
        like flagged_sessions.json live -- the parent of Pending. None when this
        window has no queue. WHY no fallback to the video's own folder: a video
        opened by hand may sit in a filed or retained-copy folder, where nothing
        reads a session note and nothing the review tools do may write."""
        pd = self._pending_dir()
        return pd.parent if pd is not None else None

    def _flag_session(self):
        """Record a note on this video's whole mouse+day session: who, when,
        and the notes box as the reason. Then save the review. Nothing else.

        WHAT IT DOES NOT DO ("flags are there
        so we could in theory find them. I don't know that we need to
        necessarily have a predestined role for them"): it moves no video,
        holds none, sends none to re-segmentation, and leaves none out of
        anything. The button does not move the video on screen to the
        re-segmentation queue, nor mark the whole
        session; neither is what a flag is for. The person stays
        on this video and goes on reviewing it.

        Where the note is found: flagged_sessions.json in the review root (the
        record), and the ``session_flag`` field of every features file of the
        session made from then on (orchestrator.with_session_flag), which the
        database integrator reads as a marker."""
        if not self._video_stem:
            return
        bundle = getattr(self, "_bundle_dir", None)
        root = self._review_root()
        if not bundle or root is None:
            # No queue bundle on screen (a video opened with Browse): nothing
            # is recorded. WHY: a note must not fall back to the video's own
            # folder -- for a video opened by hand possibly a filed folder,
            # where nobody reads it and nothing the review tools do may write.
            show_info("No bundle loaded: nothing was flagged or moved.")
            self._status_label.setText(
                f"[NOT FLAGGED] {self._video_stem}: no queue bundle loaded")
            return
        reason = (self._notes_edit.toPlainText().strip()
                  if hasattr(self, "_notes_edit") else "")
        try:
            # A short wait for another window's lock: this runs on the
            # window's own thread, and a long wait froze it (GUI_LOCK_WAIT_S,
            # causal_review_io). The error names the lock file if it is stuck.
            key = flag_session(self._video_stem, root, reason=reason,
                               lock_wait_s=GUI_LOCK_WAIT_S)
        except Exception as e:
            show_error(f"Could not flag session: {e}")
            return
        try:
            saved = self._save_review()
        except Exception as e:
            logger.error("flag session: %s flagged, but the review did not save: %s",
                         self._video_stem, e)
            show_error(f"Session {key} is flagged, but your answers did not save: {e}")
            return
        if saved is False:
            return       # the save asked for another look; the flag is recorded
        show_info(f"Session {key} flagged (a note only: nothing was moved or held).")
        self._status_label.setText(f"[FLAG] Session {key} flagged -- note recorded")

    @staticmethod
    def _watcher_db_for_move():
        """``(db, note)`` for moving a video between queues from this tool.

        ``db`` is the watcher's own database, so a move records the video's
        new state there ('deep_review') and the folder and the database agree.
        WHY: Escalate must not move the bundle with no
        database, leaving the row at 'triage' while the video sat in deep
        review. When the database cannot be opened (``db`` None) the move still
        happens and ``note`` tells the person the state was not updated."""
        from mousereach.watcher.db_location import open_watcher_db_if_present
        db, why = open_watcher_db_if_present()
        if db is None:
            logger.warning("queue move without the watcher database: %s", why)
            return None, (f"\n\nNote: the watcher's record was not updated ({why}); "
                          f"it catches up when the video comes back from "
                          f"re-segmentation.")
        return db, ""

    def _escalate_to_deep_review(self):
        """The reviewer says the SEGMENTATION is wrong: move the whole video to
        the deep-review queue for manual re-segmentation, right now.

        Saves the review first so any per-element answers already given travel
        with the bundle. Once a person saves new cuts each follows its frames
        onto the same-presentation pellet, or is kept and its pellet asked
        again in triage with the answer shown
        (causal_review_io.answer_survives_recut). The notes text becomes the routing reason so the person doing
        the re-seg knows what was seen."""
        bundle = getattr(self, "_bundle_dir", None)
        if not self._video_stem or not bundle:
            show_error("No bundle loaded -- escalation only works on a queue bundle.")
            return
        try:
            if self._save_review() is False:
                return   # take another look: nothing moved yet
        except Exception as e:
            # Same rule as Flag Session and Clear: answers that did not save
            # must not be left behind by moving the video and loading the next.
            logger.error("escalate: %s did not save, so it was not moved: %s",
                         self._video_stem, e)
            show_error(f"Your answers did not save, so {self._video_stem} was NOT "
                       f"moved: {e}. Press Escalate again once saving works.")
            self._status_label.setText(
                f"[NOT MOVED] {self._video_stem}: the review did not save")
            return
        note = (self._notes_edit.toPlainText().strip()
                if hasattr(self, "_notes_edit") else "")
        from mousereach.watcher.review_gate import ESCALATED_FOR_SEGMENTATION
        reason = (ESCALATED_FOR_SEGMENTATION
                  + (f" -- {note}" if note else ""))
        db, db_note = self._watcher_db_for_move()
        # The window has the mp4 open; release it so the move can take it
        # (on Windows an open file cannot be moved, and the route would go
        # on without it, leaving the video in the triage folder).
        self._release_video_file()
        try:
            from mousereach.watcher.review_gate import escalate_to_deep_review
            report = {}
            escalate_to_deep_review(self._video_stem, Path(bundle), reason, db=db,
                                    report=report)
            show_info(f"{self._video_stem} moved to the re-segmentation queue "
                      "(re-segmentation)." + (db_note or _record_note(report)))
            self._status_label.setText(
                f"[ESCALATED] {self._video_stem} -> re-segmentation (bad segmentation).")
        except Exception as e:
            show_error(f"Could not escalate {self._video_stem}: {e}")
            logger.exception("escalate to deep review failed")
            return
        self._load_next_video()

    def _list_queue(self) -> List[Path]:
        """Sorted per-video bundle dirs in the Pending queue (a bundle is a dir
        containing a manifest.json)."""
        pd = self._pending_dir()
        if pd is None or not pd.exists():
            return []
        return sorted(d for d in pd.iterdir()
                      if d.is_dir() and bundle_manifest_path(d).exists())

    def _bundle_reviewed(self, bundle_dir: Path) -> bool:
        """True if this bundle's review is COMPLETE.

        In TRIAGE-ONLY mode "complete" means every *triaged* segment is resolved
        -- the same rule the watcher's ``triage_status.fully_resolved`` uses --
        NOT every segment. The triage walk only ever visits triaged segments, but
        ``_save_review`` writes a ``reviewed: False`` placeholder for every
        non-triaged segment; demanding all-segments-reviewed (the old behavior)
        made a triage-only bundle NEVER register as done, so the random picker
        kept re-surfacing already-reviewed videos. In full-review mode, every
        segment must be reviewed. The review may live in the bundle or next to
        the canonical video, so we gather resolved segments from both.

        Every copy is read through effective_review (bundle_review_complete),
        the durable copy included, so this agrees with the window's restore
        and the release check.
        """
        stem = bundle_dir.name
        dirs = [bundle_dir]
        try:
            man = json.loads(bundle_manifest_path(bundle_dir).read_text(encoding="utf-8"))
            cvp = man.get("canonical_video_path")
            if cvp:
                dirs.append(Path(cvp).parent)
        except Exception:
            pass
        # Where the video is filed NOW: the manifest's folder goes stale when
        # the finished-work folders are reorganised.
        from mousereach.review.bundle_media import filed_media_dirs
        dirs += [d for d in filed_media_dirs(stem)[:1] if d not in dirs]

        return bundle_review_complete(bundle_dir, stem, dirs, self._triage_only)

    def _bundle_needs_review(self, bundle_dir: Path, root: Path) -> bool:
        """A bundle needs review iff it is NOT already ground-truthed (ground
        truth IS the answer -- it stands in for a review) and NOT already
        reviewed (_bundle_reviewed, which reads every copy of the review,
        durable included, through effective_review).

        A session flag suppresses nothing here: flagging diverts the video to
        the re-segmentation queue (_flag_session), and the flag record is kept
        as provenance only. (It does not hide every flagged session's videos,
        or the queue would read as empty.)

        In the re-segmentation queue ground truth hides nothing. WHY: a video
        leaves that queue only through its clear marker (Clear here, or the
        fixer's save for a video sent for its cuts), never because a
        ground-truth file exists. Hidden here, a video with ground truth that
        was sent for a quality hold or a flagged session, or an Easy/Flat
        tray (which the fixer never lists), had no button anywhere that
        could clear it."""
        stem = bundle_dir.name
        if (not getattr(self, "_deep_review", False)
                and has_gt(stem, extra_dirs=[bundle_dir])):
            # Ground truth is a person's answer. Hidden only when it (with the
            # review) leaves no flagged pellet open -- the return scan then
            # releases the bundle (triage_status reads ground truth inside the
            # bundle). A pellet the ground
            # truth does not answer on unchanged frames is still a question,
            # so such a bundle is shown and only those pellets are walked.
            # (Hiding every bundle with ground truth left one with an open
            # pellet neither shown nor released, for ever.)
            try:
                from .triage_status import triage_status
                if triage_status(bundle_dir, stem).fully_resolved:
                    return False
            except Exception as err:
                logger.warning("Skipped %s: could not read its triage status (%s)",
                               stem, err)
                return False
            return True
        if self._bundle_reviewed(bundle_dir):
            return False
        return True

    def _held_for_segmentation(self, b: Path) -> bool:
        """True if this bundle waits for its segmentation to be fixed (failed,
        missing or unreadable segments, and no person cleared it) -- those go
        to deep review, not to triage. The SAME rule the return scan applies
        (triage_status.held_for_segmentation); the window must not have its own
        copy, which would offer a bundle with an unreadable segments file that the
        scan then moved to deep review under the reviewer."""
        from .triage_status import held_for_segmentation
        stem = b.name
        held = held_for_segmentation(b, stem)
        if held and stem not in self._held_logged:
            self._held_logged.add(stem)
            logger.info("Skipped %s: its segmentation must be fixed first (deep review)",
                        stem)
        return held

    def _bundle_has_triage(self, b: Path) -> bool:
        """True if bundle ``b`` has >=1 triaged element on a segment that
        exists -- the ONE rule the gate and the return scan use
        (triage_status.bundle_triage). A missing assignments file skips only
        the touched-without-causal test, never the algorithm's own flags (this
        copy must not answer "nothing to triage" then, hiding a flagged bundle
        the scan would never release). Cached per session: the algo data is
        static, so a bundle's triage status never changes within a run, which
        keeps repeated 'next video' pool scans cheap."""
        key = b.name
        cached = self._has_triage_cache.get(key)
        if cached is not None:
            return cached
        from .triage_status import bundle_triage
        try:
            kept, _ghost = bundle_triage(b, key)
            result = bool(kept)
        except Exception as err:
            logger.warning("Skipped %s: its outcomes could not be read (%s)", key, err)
            result = False
        self._has_triage_cache[key] = result
        return result

    def _bundle_eligible(self, b: Path, root: Path) -> bool:
        """Whether bundle ``b`` should be handed to the reviewer now: it has a
        manifest, its segmentation did not fail (those go to deep review), it
        has something to triage (triaged-only mode), and it is not already
        ground-truthed or fully answered. A worklist names its videos on
        purpose, so for a worklist only the manifest is checked."""
        if not bundle_manifest_path(b).exists():
            return False
        # A triage copy of a video that is in deep review is never shown:
        # deep review supersedes triage (watcher/review_routing.py).
        from mousereach.watcher.review_routing import superseded_by_deep_review
        if superseded_by_deep_review(b):
            return False
        if self._worklist:
            return True
        if self._held_for_segmentation(b):
            return False   # failed-seg -> manual re-seg queue, not normal review
        if self._triage_only and not self._bundle_has_triage(b):
            return False   # triaged-only: skip videos with no triaged element
        return self._bundle_needs_review(b, root)

    def _review_pool_paths_unfiltered(self, pending_dir, root):
        """Every bundle folder in the queue folder, by name only.

        WHY a plain listing: reading a queue index and, when that
        is empty, opening every bundle's files would take to decide which still need review
        -- minutes over the NAS for a deep queue, at every launch. The index was stale (one entry, for a bundle long gone; only a
        one-off catch-up job ever pushed to it), and a partly filled index would
        have hidden the rest of the queue. A video is in the queue because its
        bundle is in this folder; whether the one about to be shown still needs
        a person is checked when it is picked (_pick_eligible) -- a handful of
        file reads instead of thousands.
        """
        out = []
        try:
            with os.scandir(pending_dir) as it:
                for e in it:
                    if e.is_dir() and not e.name.startswith((".", "_")):
                        out.append(Path(e.path))
        except OSError:
            pass
        return out

    def _pick_eligible(self, candidates, root):
        """The bundle to show next: the lab's priority order picks a group and
        a random video inside it (_pick_by_priority), and that one video is
        checked (_bundle_eligible). One that does not need review is dropped
        from the cached pool so it is not checked again from it, noted in
        ``_queue_skipped`` (the queue line counts it as passed), and the pick
        is made again. Returns (bundle, tier) or (None, None)."""
        pool = list(candidates)
        skipped = getattr(self, "_queue_skipped", None)
        if skipped is None:
            skipped = self._queue_skipped = set()
        while pool:
            b, tier_n = _pick_by_priority(pool)
            if self._bundle_eligible(b, root) and _claim_for_pick(self, b):
                skipped.discard(str(b))   # on screen now: left until it is passed
                return b, tier_n
            skipped.add(str(b))   # passed: the queue line counts it down for good
            pool.remove(b)
            cache = getattr(self, "_pool_cache", None)
            if cache and b in cache:
                cache.remove(b)
        return None, None

    def _review_pool_paths(self, pending_dir, root):
        """Needs-review bundles, narrowed to the worklist when one is loaded.

        Without a worklist this is every bundle in the queue. With one, the
        reviewer only ever sees the videos the worklist names -- which is how a
        targeted question ("check these segments") gets asked without
        editing anyone's data to make the tool walk them.

        With a group set (--group / --<GROUP>), only that group's videos are
        listed, in both cases. WHY here and not once at launch: the pool is
        listed again whenever it runs out (_load_next_video), and a filter
        applied only at launch would then drop the reviewer out of the group.
        """
        from .queue_groups import filter_bundles
        group = getattr(self, "_group", None)
        if self._worklist:
            # Build straight from the worklist rather than filtering the
            # needs-review pool. That pool drops anything already reviewed or
            # ground-truthed, which is exactly backwards here: naming a video on
            # a worklist means "I want another look at these segments", and most
            # of them have been reviewed once already.
            pending = Path(pending_dir)
            return filter_bundles([pending / stem for stem in sorted(self._worklist)
                                   if (pending / stem).is_dir()], group)
        return filter_bundles(self._review_pool_paths_unfiltered(pending_dir, root), group)

    def load_worklist(self, path: Path) -> int:
        """Restrict this session to specific segments of specific videos.

        Accepts a CSV with ``vid`` and ``segment_num`` columns, or a JSON list
        of {"vid": .., "segment_num": ..} records. Returns the segment count.
        """
        path = Path(path)
        rows = []
        if path.suffix.lower() == ".json":
            doc = json.loads(path.read_text())
            rows = doc if isinstance(doc, list) else doc.get("segments", [])
        else:
            import csv
            with open(path, newline="") as fh:
                rows = list(csv.DictReader(fh))
        wl: Dict[str, set] = {}
        for r in rows:
            vid = str(r.get("vid") or r.get("video") or r.get("video_stem") or "").strip()
            seg = r.get("segment_num")
            if not vid or seg in (None, ""):
                continue
            wl.setdefault(vid, set()).add(int(seg))
        self._worklist = wl or None
        return sum(len(v) for v in wl.values())

    def _worklist_indices(self) -> Optional[List[int]]:
        """Indices this video is on the worklist for, or None if no worklist."""
        if not self._worklist:
            return None
        wanted = self._worklist.get(getattr(self, "_video_stem", None) or "")
        if not wanted:
            return None
        return [i for i, seg in enumerate(self._segment_list)
                if seg.get("segment_num") in wanted]

    def load_pending_queue(self, pending_dir: Path):
        """Enter the review queue on the highest-priority video that still needs
        review (skips flagged sessions and already-complete videos). The lab's
        order decides which group of videos is worked through first; inside that
        group the pick is random, which keeps the reviewed set unbiased across
        cohorts/days.

        PERF: the needs-review pool is scanned over the NAS ONCE here and cached
        on the widget (``self._pool_cache``). The per-video advance
        (:meth:`_load_next_video`) then draws from that cache instead of
        re-scanning every bundle each time -- a full re-scan per 'next' made the
        tool freeze for minutes as the queue grew into the thousands. The cache is
        refreshed only when exhausted, so newly-staged bundles are still picked up."""
        import random
        pending_dir = Path(pending_dir)
        root = pending_dir.parent
        self._queue_pending_dir = pending_dir   # the queue this window walks
        self._reviewed_this_session = set()
        self._queue_skipped = set()      # bundles passed as needing nothing (queue line)
        self._pool_cache = self._review_pool_paths(pending_dir, root)  # folder listing, by name
        self._queue_listing = list(self._pool_cache)   # whole, for the queue line
        b, tier_n = self._pick_eligible(self._pool_cache, root)
        _refresh_queue_line(self)
        if b is None:
            group = getattr(self, "_group", None)
            show_info("Review queue: nothing left to review%s (all flagged or complete)."
                      % (" among %s videos" % group if group else ""))
            return
        manifest = json.loads(bundle_manifest_path(b).read_text(encoding="utf-8"))
        self.load_from_manifest(manifest, b)
        self._status_label.setText(
            self._status_label.text()
            + f"   [{_pick_note(tier_n)} -- {len(self._pool_cache)} in the queue folder]")

    def _load_next_video(self):
        """Load the next video that still NEEDS review -- highest-priority group
        first, random inside it -- drawn from the pool cached at launch minus the
        bundles already visited this session. Only when that cache is exhausted do
        we pay for a fresh full NAS scan (which also picks up bundles staged since
        launch). The random draw inside a group keeps the reviewed set unbiased
        across cohorts/days."""
        import random
        pending = self._pending_dir()
        if pending is None or not pending.exists():
            show_info("No review queue found (not loaded from a Pending bundle).")
            return
        seen = getattr(self, "_reviewed_this_session", None)
        if seen is None:
            seen = self._reviewed_this_session = set()
        cur = getattr(self, "_bundle_dir", None)
        if cur is not None:
            seen.add(str(cur))  # the video just reviewed -- don't hand it back
        root = self._review_root()
        cache = getattr(self, "_pool_cache", None)
        candidates = [b for b in cache if str(b) not in seen] if cache else []
        nxt, tier_n = self._pick_eligible(candidates, root)
        if nxt is None:
            # Cache exhausted -> list the folder again; this also catches
            # bundles staged since launch.
            self._pool_cache = self._review_pool_paths(pending, root)
            self._queue_listing = list(self._pool_cache)
            candidates = [b for b in self._pool_cache if str(b) not in seen]
            nxt, tier_n = self._pick_eligible(candidates, root)
        _refresh_queue_line(self)
        if nxt is None:
            group = getattr(self, "_group", None)
            msg = ("Queue complete -- nothing left to review%s."
                   % (" among %s videos" % group if group else ""))
            show_info(msg)
            self._status_label.setText(msg)
            return
        try:
            manifest = json.loads(bundle_manifest_path(nxt).read_text(encoding="utf-8"))
            self.load_from_manifest(manifest, nxt)
            self._status_label.setText(
                self._status_label.text()
                + f"   [{_pick_note(tier_n)} -- {len(candidates)} left this pass]")
        except Exception as e:
            show_error(f"Could not load next video ({nxt.name}): {e}")

    def _save_and_next_video(self):
        """Save this video's review, then load the next video in the queue.

        With nothing loaded (a load just failed) there is nothing to save, so
        this goes straight on to the next bundle."""
        if getattr(self, "video_path", None) and getattr(self, "_video_stem", None):
            if self._save_review() is False:
                return   # the reviewer chose to take another look
        # No queue index is touched here. WHY: the old SQLite list of queued
        # videos (review_records/triage_queue.db on the shared drive) was
        # written on every save-and-next but read by nothing -- the next video
        # comes from listing the queue folder -- and a SQLite database in WAL
        # mode on a network share is a lock and corruption risk for no gain.
        self._load_next_video()

    def _save_review(self):
        """Save all accumulated review records to the per-video file + index."""
        if not self.video_path or not self._video_stem:
            show_warning("No video loaded")
            return
        # Still working this video: keep this window's claim on it fresh
        # (review_claims.IDLE_AFTER_S).
        if getattr(self, "_bundle_dir", None) is not None:
            try:
                from . import review_claims
                review_claims.touch(self._bundle_dir)
            except Exception:
                pass

        # Collect current segment's answers if not already saved
        record = self._collect_answers()
        if record is not None:
            if not self._passes_double_check(record):
                # "Take another look": nothing is saved -- not this answer and
                # not the file -- and the caller stays where it is.
                return False
            self._review_records[record["segment_num"]] = record
        elif getattr(self, "_answer_problem", None):
            self._tell_not_recorded()

        if not self._review_records:
            show_warning("No segments reviewed yet")
            return

        # Build the segment list in order
        segments = []
        for seg in self._segment_list:
            sn = seg["segment_num"]
            if sn in self._review_records:
                segments.append(self._review_records[sn])
            else:
                # Unreviewed segments get a placeholder
                segments.append(build_segment_record(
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
                    segment_span=_segment_span(seg),
                ))

        # Provenance from the algo JSONs (bundle dir in manifest mode); the
        # review file itself saves next to the video (_review_dir).
        provenance = collect_provenance(self._algo_dir(), self._video_stem)
        reviewer = _get_username()
        timestamp = _get_timestamp()

        # Save per-video file
        save_problems: List[str] = []
        from .causal_review_io import ReviewFolderGone
        try:
            out_path = save_causal_review(
                video_stem=self._video_stem,
                output_dir=self._review_dir(),
                segments=segments,
                provenance=provenance,
                reviewer=reviewer,
                unmatched_answers=getattr(self, "_unmatched_answers", None),
                other_copies=[self.video_path.parent] if self.video_path else (),
                problems=save_problems,
                # An answer given now on a person's cuts is stamped now, never
                # with an earlier unplaced answer's time; an earlier answer on an
                # unmoved pellet keeps its own (stamp_segment_reviewers).
                cuts_set_at=cuts_set_at(getattr(self, "_segments_data", None)),
                cuts_replaced=replaced_cuts(getattr(self, "_segments_data", None)),
                # A queue bundle is never recreated: if it left the queue
                # while open here, the save keeps the answers in the lasting
                # copy and says so (ReviewFolderGone) instead of making the
                # folder again as a one-file leftover.
                create_folder=not getattr(self, "_bundle_dir", None),
            )
        except ReviewFolderGone as gone:
            logger.warning("%s: %s", self._video_stem, gone)
            for msg in save_problems:
                show_warning(msg)
            show_error(str(gone))
            self._status_label.setText(f"[NOT SAVED IN THE QUEUE] {self._video_stem}")
            return False
        # A durable-copy failure does not stop the save (refusing would lose
        # the answers outright), but the reviewer must see it, not only the log.
        for msg in save_problems:
            show_warning(msg)

        # Update corpus index
        try:
            update_corpus_index(
                video_stem=self._video_stem,
                review_file_path=out_path,
                segments=[s for s in segments if is_answered(s)],
                reviewer=reviewer,
                reviewed_at=timestamp,
                # Short wait: this runs on the window's own thread, and the
                # full wait froze the window for a minute on every save while
                # a closed window's lock stood (GUI_LOCK_WAIT_S).
                lock_wait_s=GUI_LOCK_WAIT_S,
            )
        except Exception as e:
            # Shown in the window, not printed to a console nobody watches.
            # The review itself is already saved (both copies are written
            # before the index), and the pipeline reads the review copies,
            # never the index. Only the shared summary is behind: this video's
            # entries are written again only when it is SAVED again -- nothing
            # retries on its own, and a video that leaves the queue after this
            # save is never saved again. So the message asks for one more
            # Save rather than promising a catch-up that may never come.
            logger.warning("%s: corpus index not updated: %s", self._video_stem, e)
            show_warning(
                f"Your answers are saved. The shared review index was not "
                f"updated ({e}). Press Save again in a few seconds: until this "
                f"video is saved once more, its answers are missing from the "
                f"shared index (the pipeline itself does not need the index).")

        n_reviewed = sum(1 for s in segments if is_answered(s))
        from mousereach.review.after_release import TAKEN_BACK_HOW
        show_info(
            f"Saved review: {n_reviewed}/{len(segments)} segments "
            f"-> {out_path.name}. {TAKEN_BACK_HOW}"
        )

        # Deep review: answering and releasing as separate acts would let
        # finished bundles sit in the
        # queue with no path out. When this save leaves EVERY segment answered
        # (is_answered -- the one definition; a pellet saved with no outcome
        # picked is still open, although the algorithm's "triaged" sits in its
        # outcome), the review is complete by the measure release uses
        # -- write the clear marker now. Partial walks (placeholders remain)
        # still go through the Clear button or the release CLI, where a human
        # judges whether covering every triaged segment was enough.
        try:
            bundle = getattr(self, "_bundle_dir", None)
            if self._deep_review and bundle:
                marker = Path(bundle) / f"{self._video_stem}_deep_review_cleared.json"
                # Judged on the file as saved: the save keeps earlier answers
                # this window did not hold (save_causal_review).
                try:
                    saved = json.loads(Path(out_path).read_text(encoding="utf-8"))
                    complete = review_complete(saved.get("segments") or [])
                except Exception as err:
                    logger.warning("%s: could not read back the saved review, so "
                                   "it is judged on this window's answers: %s",
                                   self._video_stem, err)
                    complete = review_complete(segments)
                from mousereach.config import is_outcome_free_tray
                from .resegmented import resegmented_since_entry
                reseg_ok, reseg_why = (
                    (True, "") if is_outcome_free_tray(self._video_stem)
                    else resegmented_since_entry(Path(bundle), self._video_stem))
                if complete and not marker.exists() and not reseg_ok:
                    show_info(f"Answers saved. {self._video_stem} stays in the "
                              f"re-segmentation queue -- {reseg_why}")
                if complete and not marker.exists() and reseg_ok:
                    # Create-only, never into a recreated folder
                    # (write_clear_marker_once says why).
                    from .causal_review_io import write_clear_marker_once
                    if write_clear_marker_once(marker, {
                        "type": "deep_review_cleared",
                        "video_stem": self._video_stem,
                        "cleared_by": reviewer,
                        "cleared_at": timestamp,
                        "reason": "review complete on save: every segment "
                                  "answered",
                        "gated_on": "is_answered",
                    }):
                        from mousereach.review.after_release import NEXT_STEP
                        show_info(f"Review complete -- released back to the pipeline. "
                                  f"{NEXT_STEP}")
                    elif marker.exists() or not Path(bundle).is_dir():
                        show_info(f"{self._video_stem} was not released from here: it "
                                  f"has already left the queue or been released.")
                    else:
                        show_warning(f"Answers saved, but the release marker for "
                                     f"{self._video_stem} could not be written: press "
                                     f"Clear to release it.")
        except Exception as e:
            print(f"Warning: auto-release check failed: {e}")
        self._status_label.setText(f"Saved: {out_path.name}")
        self.data_saved.emit(out_path)

    # ===================================================================
    # Navigation
    # ===================================================================

    def _prev_segment(self):
        # Save current before leaving
        record = self._collect_answers()
        if record is not None:
            if not self._passes_double_check(record):
                return   # "Take another look": stay on this segment
            self._review_records[record["segment_num"]] = record
        elif getattr(self, "_answer_problem", None):
            self._tell_not_recorded()
        prev = self._prev_visible_idx(self._current_seg_idx)
        if prev is not None:
            self._current_seg_idx = prev
            self._show_current_segment()

    def _next_segment(self):
        record = self._collect_answers()
        if record is not None:
            if not self._passes_double_check(record):
                return   # "Take another look": stay on this segment
            self._review_records[record["segment_num"]] = record
        elif getattr(self, "_answer_problem", None):
            self._tell_not_recorded()
        nxt = self._next_visible_idx(self._current_seg_idx)
        if nxt is not None:
            self._current_seg_idx = nxt
            self._show_current_segment()

    def _load_whole_segment(self):
        """Load the entire current segment's frames (wider than the default
        reach window) so the reviewer can hunt outside the reach."""
        if not self._segment_list:
            return
        seg = self._segment_list[self._current_seg_idx]
        self._load_frame_window((seg["start_frame"], seg["end_frame"]))
        try:
            self.viewer.dims.set_current_step(0, seg["start_frame"])
        except Exception:
            pass

    # ===================================================================
    # Playback (reused from GT widget pattern)
    # ===================================================================

    def _setup_keybindings(self):
        """Keyboard shortcuts, bound THROUGH napari (viewer.bind_key) so they
        actually fire in a docked widget AND are suppressed while a text field
        (notes) is focused -- which also stops napari's own single-key shortcuts
        from hijacking the arrows/space during playback.

        The same keys are bound on the video and dots layers as they are added
        (review_keys_on_layer): napari looks a key up in the selected layer's
        shortcuts first, so without that 1 deleted dots and 2-5 changed the dots'
        mode instead of setting the speed (review/keyboard.py)."""
        def _toggle_play(_):
            if self.is_playing:
                self._stop_play()
            else:
                self._play_forward()

        def _toggle_reverse(_):
            if self.is_playing:
                self._stop_play()
            else:
                self._play_reverse()

        keys = {'Space': _toggle_play, 'b': _toggle_reverse}
        for key, delta in [('Left', -1), ('Right', 1), ('Shift-Left', -10),
                           ('Shift-Right', 10), ('Control-Left', -100),
                           ('Control-Right', 100)]:
            keys[key] = (lambda d: (lambda _: self._jump_frames(d)))(delta)

        # Speed keys 1..6 -> 0.25, 0.5, 1, 2, 4, 8
        for key, spd in zip('123456', [0.25, 0.5, 1, 2, 4, 8]):
            keys[key] = (lambda s: (lambda _: self._set_speed(s)))(spd)

        # Backslash presses "Save Segment + Next": exactly a click on the
        # button, and nothing while the button is disabled. napari names the
        # key "\\" (the names "Backslash"/"backslash" give an empty binding).
        def _save_and_next(_):
            if self._save_advance_btn.isEnabled():
                self._save_advance_btn.click()

        keys['\\'] = _save_and_next

        self._review_keys = keys
        for key, func in keys.items():
            self.viewer.bind_key(key, func, overwrite=True)

    def _play_forward(self):
        self.playback_direction = 1
        self._start_playback()

    def _play_reverse(self):
        self.playback_direction = -1
        self._start_playback()

    def _stop_play(self):
        self.is_playing = False
        self.playback_timer.stop()
        self._play_btn.setText("Play")
        self._play_rev_btn.setText("Rev")

    def _start_playback(self):
        if self.is_playing:
            self._stop_play()
            return
        self.is_playing = True
        interval = max(1, int(1000 / (self.fps * self.playback_speed)))
        self.playback_timer.start(interval)
        if self.playback_direction == 1:
            self._play_btn.setText("||")
        else:
            self._play_rev_btn.setText("||")

    def _playback_step(self):
        current = self.viewer.dims.current_step[0]
        skip = max(1, int(self.playback_speed))
        new_frame = current + (skip * self.playback_direction)
        if 0 <= new_frame < self.n_frames:
            self.viewer.dims.set_current_step(0, new_frame)
        else:
            self._stop_play()

    def _set_speed(self, speed: float):
        self.playback_speed = speed
        for s, btn in self._speed_buttons.items():
            btn.setChecked(s == speed)
        if self.is_playing:
            interval = max(1, int(1000 / (self.fps * self.playback_speed)))
            self.playback_timer.stop()
            self.playback_timer.start(interval)

    def _jump_frames(self, delta: int):
        if self.n_frames == 0:
            return
        current = self.viewer.dims.current_step[0]
        new_frame = max(0, min(self.n_frames - 1, current + delta))
        self.viewer.dims.set_current_step(0, new_frame)

    def _on_frame_change(self, event=None):
        if self.n_frames == 0:
            return
        frame_idx = self.viewer.dims.current_step[0]
        time_sec = frame_idx / self.fps
        mins = int(time_sec // 60)
        secs = time_sec % 60
        self._frame_label.setText(f"Frame: {int(frame_idx)} / {self.n_frames}")
        self._time_label.setText(f"Time: {mins}:{secs:05.2f}")

    def _enable_controls(self, enabled: bool):
        self._play_btn.setEnabled(enabled)
        self._play_rev_btn.setEnabled(enabled)
        self._stop_btn.setEnabled(enabled)
        self._prev_seg_btn.setEnabled(enabled)
        self._next_seg_btn.setEnabled(enabled)
        self._load_whole_seg_btn.setEnabled(enabled)
        self._save_btn.setEnabled(enabled)
        self._save_advance_btn.setEnabled(enabled)
        self._save_next_video_btn.setEnabled(enabled)
        self._flag_session_btn.setEnabled(enabled)
        self._escalate_btn.setEnabled(enabled and not self._deep_review)
        self._clear_deep_btn.setEnabled(enabled and self._deep_review)

    def _clear_deep_review(self):
        """Deep review complete: persist the review, then write the cleared
        marker the watcher return scan consumes to re-inject the video just
        after segmentation. Advances to the next deep-review bundle."""
        bundle = getattr(self, "_bundle_dir", None)
        stem = self._video_stem
        if not bundle or not stem:
            show_info("No video loaded to clear.")
            return
        # Save the human's work first (it travels with the bundle to Processing).
        try:
            if self._save_review() is False:
                return   # take another look: nothing cleared yet
        except Exception as err:
            # The save failed, so the person's answers exist only on screen.
            # WHY stop: clearing anyway sent the video on and advanced to the next
            # one, losing the answers without a word.
            logger.error("%s: the review did not save, so it was not cleared: %s", stem, err)
            show_error(f"Your answers did not save, so {stem} was NOT cleared: {err}")
            self._status_label.setText(f"[NOT CLEARED] {stem}: the review did not save")
            return
        # Nothing leaves the re-segmentation queue un-re-segmented
        # (review/resegmented.py): say so here, where the person can act on it,
        # instead of writing a clear the watcher would then hold.
        from mousereach.config import is_outcome_free_tray
        if not is_outcome_free_tray(stem):
            from .resegmented import resegmented_since_entry
            ok, why = resegmented_since_entry(Path(bundle), stem)
            if not ok:
                show_error(f"{stem} cannot be cleared yet -- {why}")
                self._status_label.setText(f"[NOT CLEARED] {stem}: {why}")
                return
        # Create-only, and never into a folder that is gone: a bundle the
        # return scan (or another window) moved out of the queue while it was
        # open here must not come back as a folder holding only a marker
        # (causal_review_io.write_clear_marker_once).
        marker = Path(bundle) / f"{stem}_deep_review_cleared.json"
        try:
            from .causal_review_io import write_clear_marker_once
            written = write_clear_marker_once(marker, {
                "type": "deep_review_cleared",
                "video_stem": stem,
                "cleared_by": _get_username(),
                "cleared_at": _get_timestamp(),
                "reason": "deep review complete -- re-enter pipeline",
            })
        except Exception as e:
            show_error(f"Could not write clear marker: {e}")
            return
        if not written:
            if not Path(bundle).is_dir():
                show_error(f"{stem} has already left the re-segmentation queue (the "
                           f"watcher or another window moved it). Nothing was written. "
                           f"Load the next video.")
                self._status_label.setText(f"[NOT CLEARED] {stem}: it has left the queue")
                return
            if not marker.exists():
                # The folder is there but the marker could not be written
                # (the share refused the file): an error, not a clear.
                show_error(f"Could not write the clear marker for {stem}; it was NOT "
                           f"cleared. Press Clear again; if it keeps failing, tell "
                           f"whoever looks after the pipeline.")
                self._status_label.setText(f"[NOT CLEARED] {stem}: the marker could not "
                                           f"be written")
                return
            show_info(f"{stem} was already cleared (someone else released it first).")
            try:
                self._load_next_video()
            except Exception:
                pass
            return
        from mousereach.review.after_release import NEXT_STEP
        show_info(f"[OK] Cleared {stem}. {NEXT_STEP}")
        # The return scan removes the bundle from the queue; advance to the next.
        try:
            self._load_next_video()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI entry point: triage review, TRIAGED-ONLY over the routine Pending queue
# ---------------------------------------------------------------------------
def main(argv=None):
    """Launch the triage review tool in TRIAGED-ONLY mode (CLI: mousereach-review-tool).

    Walks ONLY the triaged elements the algo could not resolve, across the
    routine Pending queue (videos with nothing to triage are skipped). Each
    decision saves to the video's _causal_review.json; the kinematics extractor
    substitutes those human calls for the algo's "triaged" before computing
    kinematics (existing review->kinematics bridge). --all-segments walks every
    segment (full review) instead.
    """
    import argparse
    import napari
    from .staging import DEFAULT_PENDING_DIR

    parser = argparse.ArgumentParser(
        description="Triage review: resolve just the triaged segments the algo "
                    "could not, over the routine Pending queue.")
    parser.add_argument("--pending-dir", type=Path, default=DEFAULT_PENDING_DIR,
                        help="Review queue root of per-video bundles. "
                             "Default: MouseReach_Pipeline/Processing/Review/triage.")
    parser.add_argument("--all-segments", action="store_true",
                        help="Walk ALL segments, not just triaged ones (full review).")
    parser.add_argument("--worklist", type=Path, default=None,
                        help="CSV/JSON naming specific videos and segment numbers. "
                             "Only those videos are offered and only those segments "
                             "are walked -- for asking a targeted question of the "
                             "corpus without editing any video's data to force it.")
    parser.add_argument("--cv", action="store_true",
                        help="Use CV pellet localization for tighter narrowing "
                             "(slower: decodes each loaded video over the NAS).")
    from .queue_groups import (NO_CONFIG_MESSAGE, add_group_arguments,
                               count_in_group, no_group_videos_message)
    add_group_arguments(parser)
    args = parser.parse_args(argv)

    # WHY checked before Path(): with no MouseReach settings on this account
    # the default is None, and Path(None) failed with a bare TypeError.
    if args.pending_dir is None:
        print(NO_CONFIG_MESSAGE % "--pending-dir <queue folder>")
        return 1
    pending_dir = Path(args.pending_dir)
    if not pending_dir.is_dir():
        print(f"Pending queue not found: {pending_dir}")
        return 1
    if args.group and count_in_group(pending_dir, args.group) == 0:
        print(no_group_videos_message(args.group, pending_dir))
        return 1

    triage_only = not args.all_segments
    tool_name = "Triage Review" if triage_only else "Causal Review"
    mode = "triaged-only" if triage_only else "full review"
    if args.worklist:
        mode = "worklist"
    if args.group:
        mode += ", %s only" % args.group
    print(f"Launching {tool_name} ({mode}) over {pending_dir} ...")
    print("Building queue (scanning bundles for triaged elements) ...", flush=True)
    viewer = napari.Viewer(title=f"MouseReach {tool_name} ({mode})")
    widget = CausalReviewWidget(viewer, triage_only=triage_only)
    widget._use_cv = bool(args.cv)
    widget._group = args.group
    if args.worklist:
        n = widget.load_worklist(args.worklist)
        print(f"Worklist: {n} segments across "
              f"{len(widget._worklist or {})} videos -- nothing else will be shown.")
    dock = viewer.window.add_dock_widget(widget, name=tool_name, area="right")
    # napari's layer panels hidden, the panel capped at ~40% of the screen
    # so the video gets most of it (review/small_screen.py).
    fit_review_window(viewer, widget, dock)
    widget.load_pending_queue(pending_dir)
    napari.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

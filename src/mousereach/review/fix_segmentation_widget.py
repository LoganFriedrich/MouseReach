"""Fix a video's segment boundaries, and nothing else.

WHY THIS EXISTS
---------------
The segmenter always emits exactly 21 boundaries. That count is hard-coded and
forced by a safety net, so downstream sees a complete, plausible segmentation
whatever actually happened -- boundaries invented at the median cadence, real
detections discarded to fit the count, or an even grid when reference tracking
failed. Nothing about the output says which.

The damage is not that a segment is roughly wrong. It is that the NUMBERING
shifts: if the segmenter misses one tray advance, everything after it is called
by the wrong number, and the pellet a person scored as number 7 on the bench gets
compared against footage of pellet 8. Reviewers hitting this found the algorithm
right every time and the numbering wrong -- drifting by one, then two, through a
single video.

The segmenter already knows where the alternatives are. It proposes candidate
timepoints from four tray corners, merges them by agreement, then keeps 21 and
throws the rest away. Those discarded candidates are exactly what a person needs
to see, so they are now saved and this tool puts them in front of you.

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
No outcomes, no reaches, no causal attribution. Segmentation only. Getting the
cuts right is a different job from judging what happened between them, and mixing
them makes both slower. When you are done here the video goes back through the
pipeline and the other tools ask their own questions.

USAGE
-----
  mousereach-fix-segmentation
  mousereach-fix-segmentation --queue-dir &lt;dir&gt;   # default: the deep-review queue

ASCII-only console output (Windows consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import logging
logger = logging.getLogger(__name__)

import numpy as np


# Archive-then-remove everything computed from the old cuts. It lives in the
# Qt-free hand_cuts module, which every cut editor saves through; imported here
# under its old name for the callers that import it from this module.
from .hand_cuts import (invalidate_stale_downstream, mark_as_hand_cuts,  # noqa: E402
                        commit_hand_cuts, HandCutsNotSaved, BOUNDARY_CALLS_KEY,
                        finished_cuts, save_unfinished, load_unfinished,
                        drop_unfinished, add_video_note, video_notes,
                        release_after_hand_cuts, asked_again_note,
                        save_fixer_cuts, AnswersNotMarked, is_uncut_bundle,
                        find_pose_file, DOUBLED_CUT_FRAMES)


from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QGroupBox, QMessageBox,
    QCheckBox, QSpinBox, QGridLayout, QFrame, QSizePolicy, QPlainTextEdit,
)

from .small_screen import (CollapsibleSection, fit_review_window,
                           scrollable_body, wrap_all_labels)
from .queue_count import (CHECKED_TOOLTIP, RESEG_QUEUE, make_queue_line_label,
                          show_queue_line)

# Candidate chips per row in the guided walk (a grid, so five chips never
# make the panel wider than a small screen allows).
CHIP_COLUMNS = 3

from . import filming_problem
from .keyboard import keep_typing_in_panel, review_keys_on_layer

# How close a proposed boundary has to be to an existing one to count as "the
# same boundary". The segmenter merges candidates within 30 frames, so anything
# inside that is the same tray advance seen twice.
# It only marks proposals: a person may set two cuts this close (the tray can be
# moved twice in a row), so it never refuses a person's cut.
SAME_BOUNDARY_FRAMES = 30


def read_segmentation(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def needs_fixing(seg: dict) -> List[str]:
    """The segmenter's own reasons this video wants a person, if any."""
    return list((seg or {}).get("needs_human") or [])


def segments_from(boundaries: List[int], total_frames: int) -> List[tuple]:
    """(segment_num, start, end) pairs, the way outcome detection reads them."""
    b = sorted(int(x) for x in boundaries)
    out = []
    for i in range(len(b) - 1):
        out.append((i + 1, b[i], b[i + 1] - 1))
    return out


# How far the algo's boundary may be from the human's judgment before the
# guided walk counts it as wrong and asks for the real frame.
GUIDED_TOLERANCE_FRAMES = 10

# THE question the panel asks at every boundary, word for word: the pinned box
# at the top shows it and the quick guide quotes it. This is the only place its
# wording lives.
BOUNDARY_QUESTION = ("Boundary {n} of {m}, frame {frame}. "
                     "Is the wall on the slit middle here?")

# The three answers, one word each: what each one means is its tooltip and the
# "?" help. Yes = the boundary is right where it is; Here = move it to the
# frame the video is on; None = there is no boundary here.
ANSWER_YES = "Yes"
ANSWER_HERE = "Here"
ANSWER_NONE = "None"
ANSWER_ADD = "Add"
NO_VIDEO_LINE = "No video loaded"
NOTHING_TO_SAVE_LINE = "Nothing to save"
QUEUE_DONE_LINE = "Queue finished. There is no further video to load."
UNFINISHED_LINE = "Unfinished work loaded: %d of %d boundaries."
# After the panel switches to "Add" the button waits this long before it takes
# a click: the second click of a double-click on the answer that caused the
# switch (the last Yes, or the None that removed the last boundary) lands where
# the Add button now is, and must not add a boundary.
ADD_DELAY_MS = 500

# Small, dim text for what must not compete with the answer buttons.
DIM = "color: #999; font-size: 11px; border: none;"


def _block(name: str) -> "QFrame":
    """A framed block of the panel (the question and its answers; the play and
    step controls; Save and Skip): visibly apart from the others."""
    f = QFrame()
    f.setObjectName(name)
    f.setStyleSheet("QFrame#%s { border: 1px solid #555; border-radius: 6px; }" % name)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(8, 6, 8, 6)
    return f


# What the question says when there is no boundary to ask about: the video
# has none yet, or every boundary it has is answered. One button, "Add", then
# puts a boundary at the frame the video is on.
NO_BOUNDARY_QUESTION = "No boundary yet. Is the wall on the slit middle here?"
BOUNDARIES_SET_QUESTION = "{n} of {full} boundaries set. Add the next one?"
ALL_SET_LINE = "All {full} boundaries set. Press Save these cuts."
TOO_MANY_LINE = "{n} boundaries set, but there should be {full}. Remove the extra."

# A full video: 20 segments, a boundary at the start of each and one more at
# the end of the last, where the tray moves out to the right.
FULL_BOUNDARIES = filming_problem.FULL_BOUNDARIES


def boundaries_line(n: int) -> str:
    """What the question says once every boundary there is has its answer."""
    if n == 0:
        return NO_BOUNDARY_QUESTION
    line = (BOUNDARIES_SET_QUESTION if n < FULL_BOUNDARIES else
            ALL_SET_LINE if n == FULL_BOUNDARIES else TOO_MANY_LINE)
    return line.format(n=n, full=FULL_BOUNDARIES)

# What the panel says when some of a video's cuts already have a person's
# answer ("18 of 21 already set by a person"): one short phrase.
CARRIED_CALLS_LINE = "%d of %d already set by a person"


def move_segment_start(boundaries: List[int], seg_idx: int, frame: int) -> List[int]:
    """New boundary list with segment ``seg_idx`` (0-based) STARTING at
    ``frame``. A segment's start IS its opening boundary, so this moves
    boundary[seg_idx]. Pure -- returns a new sorted list."""
    b = sorted(int(x) for x in boundaries)
    if not (0 <= seg_idx < len(b) - 1):
        return b
    b[seg_idx] = int(frame)
    return sorted(b)


def move_segment_end(boundaries: List[int], seg_idx: int, frame: int) -> List[int]:
    """New boundary list with segment ``seg_idx`` (0-based) ENDING at
    ``frame``. A segment ends one frame before the NEXT boundary, so this
    moves boundary[seg_idx + 1] to frame + 1. Pure -- returns a new sorted
    list."""
    b = sorted(int(x) for x in boundaries)
    if not (0 <= seg_idx < len(b) - 1):
        return b
    b[seg_idx + 1] = int(frame) + 1
    return sorted(b)


def _say(window, short: str, full: str = "") -> None:
    """Put ``short`` on the panel's status line; the long account, if any, is
    that line's tooltip (and a save's is also in the "?" help). No sentence on
    the panel is longer than the question."""
    window.status.setText(short)
    set_tip = getattr(window.status, "setToolTip", None)
    if set_tip is not None:
        set_tip(full)


def _say_edit(window, text: str) -> None:
    """Say what a cut edit did, beside the answer buttons and on the status
    line. The line belongs to the video being edited: _load_bundle clears it, so
    it is never read as being about the next video."""
    _say(window, text)
    window._edit_line = text
    line = getattr(window, "gw_status", None)
    if line is not None:
        line.setText(text)


def _refresh_queue_line(window) -> None:
    """Show how many videos are left in the re-segmentation queue.

    Tallies the list the window already holds (``_queue``, built once by
    ``_load_queue``, which kept only the videos that need their cuts checked):
    no folder is read and no file opened. Called after that listing and each
    time a video leaves the list (finished, or skipped because another window
    has it open), so it goes down by one for each. A stand-in window without
    the label is left alone.
    """
    queue = getattr(window, "_queue", None)
    names = None if queue is None else [Path(b).name for b in queue]
    group = getattr(window, "_group", None)
    show_queue_line(window, names, RESEG_QUEUE,
                    ("%s only" % group) if group else None, brief=True)


def _mark_cuts(window) -> None:
    """Show in the list of cuts which one is asked about (a stand-in window
    without the list is left alone)."""
    mark = getattr(window, "_mark_cut_list", None)
    if mark is not None:
        mark()


class FixSegmentationWidget(QWidget):
    """Accept or reject the segmenter's candidate timepoints, and save the cuts."""

    def __init__(self, napari_viewer, queue_dir: Path, group: Optional[str] = None):
        super().__init__()
        self.viewer = napari_viewer
        self.queue_dir = Path(queue_dir)
        # Only this group's videos are listed (--group / --<GROUP>); None = all.
        self._group = group

        self.video_stem: Optional[str] = None
        self.seg_path: Optional[Path] = None
        self.seg: dict = {}
        self.candidates: List[dict] = []
        self.boundaries: List[int] = []
        self.original_boundaries: List[int] = []
        self.n_frames: int = 0
        self._uncut: bool = False          # no segments file: cut from scratch
        self._pose_frames: Optional[int] = None  # frames in the pose file shown
        self._video_layer = None
        self._queue: List[Path] = []
        self._gw_idx: int = 0
        # What the person did with each cut, keyed by the cut's CURRENT frame
        # (never by its position in the list, which shifts when a cut moves
        # past another, is removed or is added). A cut is called once it has
        # an entry here; Save refuses while any cut has none (hand_cuts.BOUNDARY_CALLS_KEY).
        self._calls: Dict[int, dict] = {}
        self._removed_calls: List[dict] = []
        # The full reason this video is here, and the queue's own note: shown
        # only behind the "?" (and as the reason line's tooltip).
        self._why_full: str = ""
        self._queue_note: str = ""
        self._last_save: str = ""
        self._video_ok: bool = False       # a video is loaded in the viewer
        self._adding: bool = False         # the panel asks to add, not to answer
        self._gw_frame: Optional[int] = None   # the cut the question shows

        from qtpy.QtCore import QTimer
        self.is_playing = False
        self.playback_direction = 1
        self.playback_speed = 1.0
        self.playback_timer = QTimer()
        self.playback_timer.timeout.connect(self._playback_step)

        self._build_ui()
        self._load_queue()

    # ---------------------------------------------------------------- ui

    QUICK_GUIDE = """
This tool fixes ONE thing: where a video's segment boundaries are -- nothing
else. A boundary is the frame where the centre of the dark wall between two
scoring areas sits on the middle of the slit. The pellet to the right of that
line owns the stretch up to the next boundary.

Boundary 1 ends the pre-roll (the pre-pellet setup footage) and begins
segment 1 / pellet 1; boundary N ends segment N-1 and begins segment N. The
DLC points are drawn on the video -- watch the wall and the scoring-area points
cross the slit to see where a boundary really is. The WHOLE video is loaded,
pre-roll and post-roll included: step backwards from boundary 1 to watch the
pre-roll end.

THE WORK -- the block pinned at the top always shows the current boundary as
"{question}"
with three big buttons. The video is parked on that boundary.
* "Yes" -- the boundary is right where it is: records Yes and loads the next
  boundary.
* "Here" -- the boundary is on the frame the video is on now. Put the video on
  the frame where the centre of the wall is on the slit middle (step the video,
  or open "More" and click a candidate frame or type a frame in "Go to frame"
  and press Go), then press it: the boundary moves there and the next one
  loads.
* "None" -- no wall crosses the slit middle anywhere near: the segmenter
  invented the boundary. It is removed and later segments renumber.
Answer every boundary, then press "Save these cuts" (pinned at the bottom).
The walk goes on to the next boundary nobody has answered; "Back a boundary"
revisits the previous one.

When there is no boundary to ask about -- the video has none yet (the
segmenter could not cut it), or every one is answered -- the three buttons
give way to one, "Add", and the question reads "No boundary yet. Is the wall on
the slit middle here?" or "N of 21 boundaries set. Add the next one?". Put the video
on the frame where the centre of the wall is on the slit middle and press
"Add": a boundary is added there (the same as "Add a cut at the current frame"
under "More") and counts as answered. Add as many as the video needs, then
Save. From "Add", "Back a boundary" returns to the last boundary and the three
buttons come back. "Here" and "Add" place a boundary by the frame the video is
on, so with no video loaded they say "No video loaded" and place nothing.

Hover the question to see which pellet is BEFORE and which is AFTER the
boundary (check that the footage on both sides matches), what the segmenter
said about this cut, and whether a person already answered it. The small line
under the buttons says where the walk stands, for example "18 of 21 already
set by a person" (those answers are kept; the walk starts at boundary 1). The
line "The segmenter left this cut to you" marks a cut it could not decide.

THE SMALL LINES AT THE TOP: the video's name and length, how many videos are
left in this queue (hover it for the split by project), and, in a few words,
why the video is here. Hover that last line, or read the section "WHY THIS
VIDEO IS HERE" at the end of this guide, for the full reason and why it cannot
leave yet. The small line under Save and Skip says what the last action did
(saved, skipped, no video file); hover it, or read "THE LAST SAVE" at the end
of this guide, for the whole account.

"MORE" (closed by default; it closes again for every video) holds the rest:
* The candidate frames: the tray advances the segmenter itself proposed near
  this boundary, labelled by frame. Clicking one jumps the video there; hover
  it to see how many of the four corner trackers proposed it and the agreement
  score. Press "Here" to use it.
* "Go to frame": type a frame number and press Go.
* "Back to the algorithm's cuts" throws away every answer and change on this
  video; the line beside it counts the cuts now and the algorithm's own.
* The cut table: every timepoint the corner trackers proposed ('yes' rows are
  the current cuts; click a row to jump there) with "Use this candidate",
  "Drop this cut" and "Add a cut at the current frame". Use it when a cut is
  MISSING or EXTRA (e.g. a segment-number offset): the three answer buttons
  only move existing cuts. A cut you add counts as answered by you.
* The segment table: what the current boundaries produce. A tray advance
  comes about every 30 seconds; a segment far from that (a red row) is where a
  cut is missing or wrong.
If you never need them, Yes at every boundary + Save is the whole job.

EVERY BOUNDARY MUST BE ANSWERED BEFORE SAVING: "Save these cuts" refuses, and
says which frames are left, until every boundary has been accepted (Yes),
moved (Here), removed (None), or added by you. A video saved before this rule with
boundaries left unanswered is listed here again; the boundaries already
answered keep their answer and the walk starts at boundary 1. Saving stamps
the boundaries as human-made; the pipeline keeps them on the re-run.

IF A BOUNDARY WAS MISSED (a segment looks double-length in the segment table,
or you saw an extra crossing): answer the others, then press "Add" at the
missing wall crossing (or use "Add a cut at the current frame" in "More" at any
time).

NAVIGATION (identical to the other review tools, plus segment jumps):
Play/Rev/Stop with speed buttons; step buttons for 1/10/100 frames; the seg
buttons jump ONE SEGMENT LENGTH (this video's median boundary spacing) -- the
fast way to chase an offset that shifted every later segment. Keyboard:
Space = play/pause, b = reverse, arrows = 1 frame, Shift-arrows = 10,
Ctrl-arrows = 100, Alt-arrows = 1 segment, keys 1-6 = speed. The keys work
while the video has the keyboard -- click the video first. Anything typed
while you are working in this panel stays in the panel and never runs a key.

WHICH VIDEOS ARE LISTED: every video in the queue that cannot leave until a
person sets or confirms its cuts, and nobody has since it arrived -- whatever
sent it (bad cuts, a flagged session, a quality hold), and also a video whose
cuts were fixed on an earlier visit and that was sent back. If the cuts
already look right, answer Yes at every boundary and Save: confirming them is
the step the queue is waiting for.

A VIDEO WITH NO CUTS AT ALL: when the segmenter failed with an error, the
video arrives with no segments file. It is listed after the others, with the
note "The segmenter could not run on this video". Press "Add" at each wall
crossing, then Save: that writes its first segments file. If neither its pose file nor its video can be read,
its length is unknown and Save says so and writes nothing.

GROUND TRUTH DOES NOT COUNT HERE: a ground-truth file with every boundary
determined does not release a video or stand in for this step. Set or confirm
the cuts here even when the video has ground truth.

FINISHING: saving releases a video that was sent here for its cuts. Reach
detection, outcomes and reach assignment then run again on the new cuts. An
answer a person gave on the old cuts follows its frames: it stands on the new
pellet that is the same presentation (a cut moved a little keeps it); one that
cannot be placed (a merge, a split) is kept and its pellet is asked again in
triage with the earlier answer shown. A video
sent for another reason (a flagged session, a quality hold) is released once
its cuts are saved: by the "Release finished videos" button on the Review
Queues tab if every pellet is already answered, otherwise by answering its
open pellets in Re-segmentation Review (it releases on the save that answers
the last one, or with "Clear -> re-enter pipeline"). A released video is run
again at the next pass: by itself when the automatic watcher runs; otherwise
press "Run the pipeline now" on the Run Pipeline tab (the status line says so
after a save that releases).

FEWER THAN 21 BOUNDARIES: Save asks. If the video really has no more segments,
say which ones it has. If there are more to cut and you want to stop, press
"Save as unfinished, finish later": your boundaries are kept and come back when
the video is opened; it is not cut, nothing is released and it stays in the
queue.

THE LIST under the play controls shows every cut as it stands; click one to go
to it. NOTES above Save are kept with the video's review and shown again when it
is opened.

"Skip this video" moves on without saving your cuts.
""".replace("{question}", BOUNDARY_QUESTION.format(n="N", m="M", frame="X"))

    def _build_ui(self):
        # Four things, top to bottom, and nothing else on screen:
        #   a small dim strip (the video, how many are left, why it is here,
        #   the "?"); block 1, the question with its three answer buttons;
        #   block 2, the play and step controls (and "Back a boundary", and
        #   "More", folded); block 3, Save and Skip.
        # Every other control sits in ONE folded section, "More"; every
        # explanation is behind the "?" (or a tooltip). The answer buttons carry
        # one word each and are the biggest thing on the panel: the person
        # should never have to look for them among text.
        # Small-screen layout (review/small_screen.py): block 2 and More sit in
        # a scroll area; blocks 1 and 3 and the strip are pinned, always in reach.
        layout = scrollable_body(self)
        outer = self.layout()
        self._scroll_body = layout.parentWidget()

        # --- the small dim strip at the very top ---------------------------
        strip = QWidget()
        sv = QVBoxLayout(strip)
        sv.setContentsMargins(4, 2, 4, 0)
        sv.setSpacing(0)
        head_row = QHBoxLayout()
        self.header = QLabel("No video loaded")
        self.header.setStyleSheet(DIM)
        self.header.setWordWrap(True)
        head_row.addWidget(self.header, 1)
        from mousereach.review.help_button import attach_help
        # The text is read each time "?" is pressed: it carries this video's
        # own reason for being here (_help_text).
        attach_help(head_row, "Re-segmentation", self._help_text, self)
        sv.addLayout(head_row)
        # How many videos are left in this queue (queue_count.py): hidden
        # until the queue is listed; its tooltip has the split by project.
        self._queue_line = make_queue_line_label(CHECKED_TOOLTIP)
        self._queue_line.setStyleSheet(DIM)
        self._queue_line.setWordWrap(True)
        sv.addWidget(self._queue_line)
        # Why the video is here: one short plain line; the full reason is its
        # tooltip and sits behind the "?".
        self.why = QLabel("")
        self.why.setWordWrap(True)
        self.why.setStyleSheet(DIM)
        sv.addWidget(self.why)
        outer.insertWidget(0, strip)

        # --- block 1: the question and the three answers, PINNED ------------
        # Outside the scroll area, so the question and its answer buttons are
        # always on screen together, whatever is scrolled below. The three
        # buttons are the whole of the answer: each records the person's call
        # on the cut (self._call) and loads the next boundary.
        quick = _block("answer_block")
        qv = quick.layout()
        self.gw_plain = QLabel("")
        self.gw_plain.setWordWrap(True)
        self.gw_plain.setStyleSheet("font-weight: bold; font-size: 13px; border: none;")
        qv.addWidget(self.gw_plain)
        qrow = QHBoxLayout()
        qrow.setSpacing(8)
        for caption, slot, colour, tip in (
                (ANSWER_YES, self._gw_quick_yes, "#2d5016",
                 "Yes: the centre of the wall is on the slit middle at this "
                 "frame (within %d frames). Records Yes and goes to the next "
                 "boundary." % GUIDED_TOLERANCE_FRAMES),
                (ANSWER_HERE, self._gw_quick_move, "#28507a",
                 "Here: the centre of the wall is on the slit middle at the "
                 "frame the video is on now. Step the video to that frame, "
                 "then press this: the boundary moves to the current frame and "
                 "the next boundary loads."),
                (ANSWER_NONE, self._gw_remove_boundary, "#7a2020",
                 "None: no wall crosses the slit middle anywhere near this "
                 "frame, so the segmenter invented this boundary. Removing it "
                 "merges the two segments it separated, and every later "
                 "segment renumbers.")):
            b = QPushButton(caption)
            b.setToolTip(tip)
            b.setMinimumHeight(60)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setStyleSheet("font-size: 20px; font-weight: bold; color: white; "
                            "background: %s; border-radius: 6px;" % colour)
            b.clicked.connect(slot)
            qrow.addWidget(b)
        self._answer_widgets = [qrow.itemAt(i).widget() for i in range(qrow.count())]
        qv.addLayout(qrow)
        # When there is no boundary to ask about (none yet, or all answered):
        # the three answers give way to one button that adds a boundary at the
        # frame the video is on, by the same code as "Add a cut at the current
        # frame" under More.
        self.add_button = QPushButton(ANSWER_ADD)
        self.add_button.setToolTip(
            "Add: put a boundary at the frame the video is on now. Step the "
            "video to the frame where the centre of the wall is on the slit "
            "middle, then press this. It counts as your answer.")
        self.add_button.setMinimumHeight(60)
        self.add_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.add_button.setStyleSheet("font-size: 20px; font-weight: bold; color: white; "
                                      "background: #2d5016; border-radius: 6px;")
        self.add_button.clicked.connect(self._add_here)
        self.add_button.setVisible(False)
        from qtpy.QtCore import QTimer
        self._add_timer = QTimer(self)
        self._add_timer.setSingleShot(True)
        self._add_timer.timeout.connect(lambda: self.add_button.setEnabled(True))
        qv.addWidget(self.add_button)
        # The other answer to "Add the next one?": there is no next one.
        from .filming_problem_dialog import ALL_THERE_IS_TEXT, ALL_THERE_IS_TIP
        self.all_there_is_button = QPushButton(ALL_THERE_IS_TEXT)
        self.all_there_is_button.setToolTip(ALL_THERE_IS_TIP)
        self.all_there_is_button.setMinimumHeight(36)
        self.all_there_is_button.setStyleSheet("font-weight: bold;")
        self.all_there_is_button.clicked.connect(self._save)
        self.all_there_is_button.setVisible(False)
        qv.addWidget(self.all_there_is_button)
        # Where it matters, in a short phrase each (small, under the buttons):
        # the segmenter left this cut to you; and where the walk stands.
        self.gw_mark = QLabel("")
        self.gw_mark.setWordWrap(True)
        self.gw_mark.setStyleSheet(DIM + " color: #e08020;")
        self.gw_mark.setVisible(False)
        qv.addWidget(self.gw_mark)
        self.gw_status = QLabel("")
        self.gw_status.setWordWrap(True)
        self.gw_status.setStyleSheet(DIM + " color: #e08020;")
        qv.addWidget(self.gw_status)
        outer.insertWidget(1, quick)

        # --- block 2: play and step controls -------------------------------
        # SAME controls and keys as the causal/triage review tool, so
        # operators never re-learn navigation between tools.
        nav_block = _block("nav_block")
        nv = nav_block.layout()
        play_row = QHBoxLayout()
        self._play_rev_btn = QPushButton("Rev")
        self._play_rev_btn.setToolTip("Play backwards (keyboard: b)")
        self._play_rev_btn.setMaximumWidth(40)
        self._play_rev_btn.clicked.connect(self._play_reverse)
        play_row.addWidget(self._play_rev_btn)
        self._play_btn = QPushButton("Play")
        self._play_btn.setToolTip("Play forwards (keyboard: Space toggles)")
        self._play_btn.setMaximumWidth(40)
        self._play_btn.clicked.connect(self._play_forward)
        play_row.addWidget(self._play_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setToolTip("Stop playback")
        self._stop_btn.setMaximumWidth(40)
        self._stop_btn.clicked.connect(self._stop_play)
        play_row.addWidget(self._stop_btn)
        play_row.addStretch()
        bb = QPushButton("< Back a boundary")
        bb.setToolTip("Revisit the previous boundary.")
        bb.clicked.connect(self._gw_back)
        play_row.addWidget(bb)
        nv.addLayout(play_row)
        # The speed choices on their own row: beside Rev/Play/Stop they were
        # wider than a small screen's panel.
        play_row = QHBoxLayout()
        play_row.addWidget(QLabel("Speed:"))
        self._speed_buttons = {}
        for speed in [0.25, 0.5, 1, 2, 4, 8]:
            label = ("%sx" % speed) if speed < 1 else ("%dx" % int(speed))
            b = QPushButton(label)
            b.setCheckable(True)
            b.setMaximumWidth(35)
            b.setToolTip("Playback speed (keyboard: 1-6)")
            b.clicked.connect(lambda _=False, s=speed: self._set_speed(s))
            self._speed_buttons[speed] = b
            play_row.addWidget(b)
        self._speed_buttons[1].setChecked(True)
        play_row.addStretch()
        nv.addLayout(play_row)

        step_row = QHBoxLayout()
        segb = QPushButton("<seg")
        segb.setMaximumWidth(42)
        segb.setToolTip("Jump ONE SEGMENT LENGTH backwards (the median "
                        "boundary-to-boundary interval of this video, "
                        "~30s of tray cadence). Keyboard: Alt-Left. For "
                        "chasing an offset that shifted every later segment.")
        segb.clicked.connect(lambda: self._jump_frames(-self._segment_length()))
        step_row.addWidget(segb)
        for delta, label in [(-100, "<<"), (-10, "<"), (-1, "-1"),
                             (1, "+1"), (10, ">"), (100, ">>")]:
            b = QPushButton(label)
            b.setMaximumWidth(35)
            b.setToolTip("Step %+d frame(s) (keyboard: arrows = 1, "
                         "Shift-arrows = 10, Ctrl-arrows = 100)" % delta)
            b.clicked.connect(lambda _=False, d=delta: self._jump_frames(d))
            step_row.addWidget(b)
        segf = QPushButton("seg>")
        segf.setMaximumWidth(42)
        segf.setToolTip("Jump ONE SEGMENT LENGTH forwards (the median "
                        "boundary-to-boundary interval of this video). "
                        "Keyboard: Alt-Right.")
        segf.clicked.connect(lambda: self._jump_frames(self._segment_length()))
        step_row.addWidget(segf)
        step_row.addStretch()
        nv.addLayout(step_row)
        # Frame/time readout on its own row (it did not fit beside the step
        # buttons on a small screen).
        step_row = QHBoxLayout()
        self._frame_label = QLabel("Frame: -- / --")
        step_row.addWidget(self._frame_label)
        self._time_label = QLabel("Time: --:--")
        step_row.addWidget(self._time_label)
        step_row.addStretch()
        nv.addLayout(step_row)

        layout.addWidget(nav_block)

        # --- the cuts as they stand, always in sight ------------------------
        self.cut_list = QTableWidget(0, 4)
        self.cut_list.setHorizontalHeaderLabels(["cut", "frame", "time", "your answer"])
        self.cut_list.setToolTip("Every cut as it stands. Click one to go to it.")
        self.cut_list.verticalHeader().setVisible(False)
        self.cut_list.verticalHeader().setDefaultSectionSize(22)
        self.cut_list.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cut_list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cut_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cut_list.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # The arrow keys stay the video's.
        self.cut_list.setFocusPolicy(Qt.NoFocus)
        self.cut_list.setMinimumHeight(90)         # the heading and three cuts
        # Ignored: the list takes what room is left, never a preferred height
        # that would push "More" below the fold.
        self.cut_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.cut_list.cellClicked.connect(self._go_to_cut)
        layout.addWidget(self.cut_list, 1)

        # --- "More": every other control, folded away ----------------------
        # Closed by default and closed again for every video (_load_bundle):
        # its state is not remembered. Nothing in it changes behaviour while
        # it is closed. Explanations are in the quick guide (the "?").
        more = CollapsibleSection("More")
        self.more_section = more
        mv = QVBoxLayout()
        mv.setContentsMargins(4, 0, 0, 0)
        more.content.setLayout(mv)

        # The segmenter's candidate frames near the current boundary: jump
        # buttons, labelled by frame; the numbers go to the tooltip. They sit
        # in a grid (CHIP_COLUMNS across) so five never make the panel wider
        # than a small screen allows.
        mv.addWidget(QLabel("Candidate frames"))
        self.gw_cands = QGridLayout()
        self.gw_cands.setHorizontalSpacing(4)
        self.gw_cands.setVerticalSpacing(2)
        mv.addLayout(self.gw_cands)

        goto_row = QHBoxLayout()
        goto_row.addWidget(QLabel("Go to frame:"))
        self._goto_spin = QSpinBox()
        self._goto_spin.setRange(0, 10_000_000)
        self._goto_spin.setToolTip("Type a frame number and press Go")
        goto_row.addWidget(self._goto_spin)
        gb = QPushButton("Go")
        gb.setMaximumWidth(36)
        gb.setToolTip("Jump the video to the typed frame")
        gb.clicked.connect(lambda: self._goto(int(self._goto_spin.value())))
        goto_row.addWidget(gb)
        goto_row.addStretch()
        mv.addLayout(goto_row)

        reset_row = QHBoxLayout()
        rb = QPushButton("Back to the algorithm's cuts")
        rb.setToolTip("Throw away every change on this video and restore the "
                      "algorithm's original cuts.")
        rb.clicked.connect(self._reset)
        reset_row.addWidget(rb)
        reset_row.addStretch()
        mv.addLayout(reset_row)
        self.count_label = QLabel("")
        self.count_label.setStyleSheet("font-weight: bold;")
        self.count_label.setWordWrap(True)
        mv.addWidget(self.count_label)

        # The cut table and the add/drop-cut buttons, for fixes the three
        # answer buttons cannot express (a MISSING or EXTRA cut).
        mv.addWidget(QLabel("Cuts"))
        self.cand_table = QTableWidget(0, 5)
        self.cand_table.setToolTip(
            "Every timepoint the corner trackers proposed; 'yes' rows are the "
            "current cuts. Click a row to jump the video there.")
        self.cand_table.setHorizontalHeaderLabels(
            ["cut?", "frame", "time", "corners agreeing", "agreement"])
        self.cand_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cand_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cand_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cand_table.itemSelectionChanged.connect(self._jump_to_selected)
        self.cand_table.setMinimumHeight(180)
        mv.addWidget(self.cand_table)

        # Two rows of buttons: one row was wider than a small screen's panel.
        row = QHBoxLayout()
        row2 = QHBoxLayout()
        for i, (text, slot, tip) in enumerate((
                ("Use this candidate", self._use_selected,
                 "Add the selected table row's timepoint as a new cut."),
                ("Drop this cut", self._drop_selected,
                 "Remove the cut at/near the selected table row's timepoint."),
                ("Add a cut at the current frame", self._add_here,
                 "Add a cut exactly where the video playhead is now -- for a "
                 "tray advance the segmenter never proposed."))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            (row if i < 2 else row2).addWidget(b)
        self.only_unused = QCheckBox("Hide candidates already used")
        self.only_unused.setToolTip(
            "Show only proposed timepoints that are NOT currently cuts.")
        self.only_unused.toggled.connect(lambda _: self._refresh_candidates())
        row2.addWidget(self.only_unused)
        row.addStretch()
        row2.addStretch()
        mv.addLayout(row)
        mv.addLayout(row2)

        # What the current cuts produce: a check, nothing to fill in.
        mv.addWidget(QLabel("Segments these cuts produce"))
        self.seg_table = QTableWidget(0, 4)
        self.seg_table.setToolTip(
            "A tray advance comes about every 30 seconds. A segment far from "
            "that is where a cut is missing or wrong (red rows).")
        self.seg_table.setHorizontalHeaderLabels(
            ["segment", "starts at frame", "length (s)", ""])
        self.seg_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.seg_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.seg_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.seg_table.itemSelectionChanged.connect(self._jump_to_segment)
        self.seg_table.setMinimumHeight(180)
        mv.addWidget(self.seg_table)
        layout.addWidget(more)
        layout.addStretch()

        # Every label in the scrolling part wraps to the panel's width.
        wrap_all_labels(self._scroll_body)

        # --- block 3: Save and Skip (pinned under the scroll area) ----------
        act_block = _block("save_block")
        from .filming_problem_dialog import BUTTON_STYLE, BUTTON_TEXT, BUTTON_TIP
        self.problem_btn = QPushButton(BUTTON_TEXT)
        self.problem_btn.setToolTip(BUTTON_TIP)
        self.problem_btn.setMinimumHeight(32)
        self.problem_btn.setStyleSheet(BUTTON_STYLE)
        self.problem_btn.clicked.connect(self._ask_problem)
        act_block.layout().addWidget(self.problem_btn)
        self.problem_line = QLabel("")
        self.problem_line.setWordWrap(True)
        self.problem_line.setVisible(False)
        act_block.layout().addWidget(self.problem_line)
        self.earlier_notes = QLabel("")
        self.earlier_notes.setWordWrap(True)
        self.earlier_notes.setStyleSheet("border: none;")
        self.earlier_notes.setVisible(False)
        act_block.layout().addWidget(self.earlier_notes)
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlaceholderText("Notes on this video (optional)")
        self.notes_edit.setToolTip("Kept with the video's review when you save, skip or close, "
                                   "and shown again when the video is opened.")
        self.notes_edit.setFixedHeight(40)
        self.notes_edit.setTabChangesFocus(True)
        act_block.layout().addWidget(self.notes_edit)
        act = QHBoxLayout()
        for text, slot, style, tip in (
                ("Save these cuts", self._save, "font-weight: bold;",
                 "Write the cuts (stamped human-made, kept by the pipeline) "
                 "and load the next video. A video sent here for its cuts is "
                 "released by this save; one sent for another reason is "
                 "released by the Clear button in Re-segmentation Review."),
                ("Skip this video", self._skip, "",
                 "Move on WITHOUT saving anything on this video; it stays in "
                 "the queue.")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setMinimumHeight(32)
            b.clicked.connect(slot)
            b.setStyleSheet(style)
            act.addWidget(b)
        act.addStretch()
        act_block.layout().addLayout(act)
        outer.addWidget(act_block)

        # What the last action did (saved, skipped, a video that could not be
        # opened): empty, so out of the way, until there is something to say;
        # one short line, the long account is its tooltip.
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(DIM)
        outer.addWidget(self.status)

    # ------------------------------------------------------------- queue

    def _needs_reseg(self, bundle: Path, seg: dict) -> bool:
        """Does this bundle belong in the re-segmentation queue?

        Exactly when it cannot leave the queue until a person sets or confirms
        its cuts, and nobody has done so since it arrived
        (resegmented.needs_recut). That is the proof every way out of the
        queue demands of a pillar video, whatever brought it here: the
        segmenter's needs_human verdict, a reviewer's mislabel, the triage
        escalate button, a flagged session or a quality hold.

        WHY not the old three-ways-in test: it listed only bundles routed for
        a segmentation reason whose cuts had never been set by hand. A video
        whose cuts were hand-fixed on an earlier visit and then sent back, and
        a video sent here for a flagged session, were never listed, yet could
        not leave without new cuts -- no tool offered them any way out.
        ``seg`` is unused; kept so callers need not change."""
        from mousereach.review.resegmented import needs_recut
        return needs_recut(bundle, bundle.name)[0]

    @staticmethod
    def _uncut_bundle(bundle: Path) -> bool:
        """hand_cuts.is_uncut_bundle: sent here with no segments file."""
        return is_uncut_bundle(bundle)

    def _load_queue(self):
        """Videos that cannot leave the queue until a person sets or confirms
        their cuts (see _needs_reseg)."""
        from .queue_groups import in_group
        self._queue = []
        group = getattr(self, "_group", None)
        if not self.queue_dir.is_dir():
            self.header.setText("Queue not found: %s" % self.queue_dir)
            return
        for bundle in sorted(self.queue_dir.iterdir()):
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
                if self._uncut_bundle(bundle) and self._needs_reseg(bundle, {}):
                    self._queue.append((bundle, 0))
                continue
            try:
                seg = read_segmentation(sp)
                if not self._needs_reseg(bundle, seg):
                    continue
                cands = seg.get("candidates") or []
                cuts = sorted(int(b) for b in (seg.get("boundaries") or []))
                spare = sum(
                    1 for c in cands
                    if not any(abs(int(c["frame"]) - b) <= SAME_BOUNDARY_FRAMES
                               for b in cuts))
                self._queue.append((bundle, spare))
            except Exception as err:
                logger.warning('Left %s out of the re-segmentation queue, because it could not be read: %s', bundle, err)
                continue
        # The lab's order decides which videos come first. Within one tier,
        # most alternatives first: a video where the segmenter bailed out has
        # no candidates at all, so it has to be marked from scratch -- that is
        # the slowest work and should not be what the tool opens on.
        try:
            from mousereach.watcher.work_priority import load_lab_policy
            _policy = load_lab_policy()
            self._queue.sort(
                key=lambda t: (_policy.rank({"video_id": t[0].name}), -t[1]))
        except Exception:
            self._queue.sort(key=lambda t: -t[1])
        n_blind = sum(1 for _, spare in self._queue if spare == 0)
        self._queue = [b for b, _ in self._queue]
        _refresh_queue_line(self)
        among = (" %s" % group) if group else ""
        # Said in the "?" help, not on the panel (the queue line already
        # counts the videos left).
        self._queue_note = (
            "%d%s video(s) need their cuts checked. %d of them have no candidate "
            "timepoints at all (the segmenter bailed out) and have to be marked "
            "by hand -- those are last." % (len(self._queue), among, n_blind))
        if self._queue:
            self._load_bundle(self._queue[0])
        else:
            self.header.setText("Nothing%s in the queue needs its cuts checked."
                                % ((" among %s videos" % group) if group else ""))

    def _still_waiting(self, bundle: Path) -> bool:
        """The list is made when the window opens; since then the video may
        have been cut by someone else and left the queue."""
        sp = Path(bundle) / ("%s_segments.json" % Path(bundle).name)
        try:
            if sp.is_file():
                return self._needs_reseg(bundle, read_segmentation(sp))
            return (Path(bundle).is_dir() and self._uncut_bundle(bundle)
                    and self._needs_reseg(bundle, {}))
        except Exception as err:
            logger.warning("Passed over %s: it could not be read (%s)", bundle, err)
            return False

    def _drop_videos_that_left(self):
        while self._queue and not self._still_waiting(self._queue[0]):
            self._queue.pop(0)

    def _next_video(self):
        if self.video_stem:
            self._queue = [b for b in self._queue if b.name != self.video_stem]
        self._drop_videos_that_left()
        _refresh_queue_line(self)
        if self._queue:
            self._load_bundle(self._queue[0])
        else:
            self._show_no_video("Queue finished.")

    def _show_no_video(self, header: str) -> None:
        """Nothing is left to open: take the last video off the screen, so it
        is not taken for one still to be done."""
        if self.seg_path:
            from . import review_claims
            review_claims.release(Path(self.seg_path).parent)
        self.video_stem = self.seg_path = None
        self.seg, self.candidates, self.boundaries, self.original_boundaries = {}, [], [], []
        self._calls, self._removed_calls = {}, []
        self._video_ok = False
        for layer in (self._video_layer, getattr(self, "_points_layer", None)):
            if layer is not None and layer in self.viewer.layers:
                layer.visible = False
        self.header.setText(header)
        self.why.setText("")
        self.why.setToolTip("")
        self._why_full = ""
        self._set_problem(None)
        self._refresh_candidates(); self._refresh_segments()
        self._set_adding(False)
        for button in self._answer_widgets:
            button.setVisible(False)
        self.gw_plain.setText(QUEUE_DONE_LINE)
        self.gw_mark.setVisible(False)
        self.gw_status.setText("")
        self.notes_edit.clear()
        self.earlier_notes.setVisible(False)

    def _skip(self) -> None:
        """Leave this video as it is (a typed note is kept) and load the next."""
        if self._keep_note():
            self._next_video()

    def _keep_note(self) -> bool:
        """Write what is typed in Notes to the video's review. False when it
        could not be written; the text then stays in the box."""
        text = self.notes_edit.toPlainText().strip()
        if not text or not self.seg_path or not Path(self.seg_path).parent.is_dir():
            return True
        try:
            add_video_note(Path(self.seg_path).parent, self.video_stem, text, self.seg)
        except Exception as e:
            QMessageBox.warning(self, "Note not saved",
                                "Your note could not be saved (%s). It is still in the box." % e)
            return False
        self.notes_edit.clear()
        self._show_notes()
        return True

    def _show_notes(self) -> None:
        notes = []
        if self.seg_path:
            try:
                notes = video_notes(Path(self.seg_path).parent, self.video_stem)
            except Exception as e:
                logger.warning("Could not read the notes of %s: %s", self.video_stem, e)
                notes = ["The notes of this video could not be read."]
        shown = notes[-1][:60] + ("..." if len(notes[-1]) > 60 else "") if notes else ""
        more = " (+%d more)" % (len(notes) - 1) if len(notes) > 1 else ""
        self.earlier_notes.setText("Note: %s%s" % (shown, more) if notes else "")
        self.earlier_notes.setToolTip("\n".join(notes))
        self.earlier_notes.setVisible(bool(notes))

    def _load_bundle(self, bundle: Path):
        stem = bundle.name
        # One review window per video (review_claims): two people
        # re-cutting the same video at once would each save over the other's
        # cuts. The video left is let go; one another window holds is skipped.
        from . import review_claims
        prev = self.seg_path.parent if getattr(self, "seg_path", None) else None
        if prev is not None and Path(prev) != Path(bundle):
            review_claims.release(prev)
        if not review_claims.claim(bundle):
            self._queue = [b for b in self._queue if Path(b) != Path(bundle)]
            self._drop_videos_that_left()
            _refresh_queue_line(self)
            _say(self, "Skipped: another review window has it open.",
                 "Skipped %s: another review window has it open (%s)."
                 % (stem, review_claims.holder(bundle) or "unknown"))
            if self._queue:
                self._load_bundle(self._queue[0])
            else:
                self._show_no_video("Queue finished (the rest is open in other "
                                    "review windows).")
            return
        # What an edit said about the last video is not about this one.
        if getattr(self, "_edit_line", "") and self.status.text() == self._edit_line:
            _say(self, "")
        self._edit_line = ""
        self.video_stem = stem
        self.seg_path = bundle / ("%s_segments.json" % stem)
        # No segments file (the segmenter could not run): start from no cuts;
        # saving writes the first segments file, all of it the person's.
        self._uncut = not self.seg_path.is_file()
        self._pose_frames = None
        self.seg = {} if self._uncut else read_segmentation(self.seg_path)
        self.candidates = list(self.seg.get("candidates") or [])
        # Without the places kept for pellets that were not filmed.
        self.boundaries = sorted(filming_problem.persons_cuts(self.seg))
        self._set_problem(self.seg.get(filming_problem.KEY)
                          or filming_problem.suggestion(bundle, stem))
        self.original_boundaries = list(self.boundaries)
        self.n_frames = int(self.seg.get("total_frames") or 0)

        reasons = needs_fixing(self.seg)
        self.header.setText("%s   --   %d frames" % (stem, self.n_frames))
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
        if self._uncut:
            try:
                from .release_cli import _routing_reason
                sent_for = _routing_reason(bundle, stem)
            except Exception:
                sent_for = ""
            note = ("The segmenter could not run on this video (%s): there are "
                    "no cuts yet. Mark every cut by hand from the video, then "
                    "save." % (sent_for or "no reason was recorded"))
        elif not self.candidates and not self.seg.get("boundary_decisions"):
            note += ("   |   No candidate timepoints for this video: the "
                     "segmenter could not track the enclosure well enough to "
                     "propose any, so its cuts are an even grid that means "
                     "nothing. Mark the cuts by hand from the video.")
        # What the tray-chain segmenter decided and left to a person
        # (resegmented.segmenter_summary): its cuts are proposals below, the
        # doubtful ones marked.
        try:
            from .resegmented import segmenter_summary
            told = segmenter_summary(self.seg)
        except Exception as err:
            logger.warning("Could not read the segmenter's record of %s: %s", stem, err)
            told = ""
        if told:
            note = (note + "   |   " + told) if note else told
        # On the panel only one short plain line; the whole reason is its
        # tooltip and part of the "?" help (_help_text).
        try:
            from .resegmented import why_here_short
            short = why_here_short(bundle, stem, self.seg, self._uncut)
        except Exception as err:
            logger.warning("Could not word why %s is in the queue: %s", stem, err)
            short = "Here because: its cuts need a person to set or confirm them"
        self._why_full = note
        self.why.setText(short)
        self.why.setToolTip(note)
        self.more_section.set_expanded(False)

        # Cuts a person kept as unfinished on an earlier visit.
        draft = load_unfinished(bundle, stem, self.seg)
        if draft:
            self.boundaries = sorted(int(b) for b in draft["boundaries"])
            if draft.get("problem"):
                self._set_problem(draft["problem"])
        self.notes_edit.clear()
        self._show_notes()

        self._load_video(bundle, stem)
        self._refresh_candidates()
        self._refresh_segments()
        self._removed_calls = []
        # Calls a person already made on these very cuts on this visit (a save
        # that left boundaries unwalked) or that the video was sent back to
        # finish: kept, so only the remaining boundaries are walked
        # (resegmented.carried_calls).
        try:
            from .resegmented import carried_calls
            kept = {} if self._uncut else carried_calls(bundle, stem, self.seg)
        except Exception as err:
            logger.warning("Could not read the earlier boundary calls of %s: %s", stem, err)
            kept = {}
        if draft:
            kept = {int(r["frame"]): r for r in draft.get("calls") or []}
            self._removed_calls = list(draft.get("removed_calls") or [])
        self._calls = {f: r for f, r in kept.items() if f in self.boundaries}
        # The walk always starts at boundary 1: the person sees
        # every cut in order; ones already answered keep their answer.
        self._gw_idx = 0
        self._gw_load()
        if self._calls:
            self.gw_status.setText(CARRIED_CALLS_LINE
                                   % (len(self._calls), len(self.boundaries)))
        if draft:
            if not self._uncalled():
                self._gw_show_adding()          # where it was left: add the next
            self.gw_status.setText(UNFINISHED_LINE % (len(self.boundaries), FULL_BOUNDARIES))
        self._mark_cut_list()

    def closeEvent(self, event):
        """Closing the window lets its video go (review_claims)."""
        self._keep_note()
        if getattr(self, "seg_path", None):
            from . import review_claims
            review_claims.release(Path(self.seg_path).parent)
        super().closeEvent(event)

    # ------------------------------------------------------------ guided walk

    def _call(self, frame: int, action: str, shown: Optional[int] = None) -> None:
        """Record a person's explicit call on the cut now at ``frame``."""
        rec = {"frame": int(frame), "action": action,
               "by": os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
               "at": datetime.now().isoformat()}
        if shown is not None:
            rec["shown_frame"] = int(shown)
        self._calls[int(frame)] = rec

    def _uncall(self, frame: int, action: str = "removed") -> None:
        """The cut at ``frame`` is gone: drop its call, keep the removal."""
        self._calls.pop(int(frame), None)
        self._removed_calls.append({
            "frame": int(frame), "action": action,
            "by": os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
            "at": datetime.now().isoformat()})

    def _uncalled(self) -> List[int]:
        """Cut frames nobody has accepted, moved or added yet, in order."""
        return [b for b in sorted(self.boundaries) if int(b) not in self._calls]

    def _first_uncalled_idx(self, after: Optional[int] = None) -> int:
        """Position of the first uncalled cut after position ``after`` (else
        the first anywhere); the last position when every cut is called."""
        b = sorted(self.boundaries)
        order = list(range(len(b)))
        if after is not None:
            order = order[after + 1:] + order[:after + 1]
        for i in order:
            if int(b[i]) not in self._calls:
                return i
        return max(0, len(b) - 1)

    def _gw_load(self, park: bool = True):
        """Show the question for the current boundary and park the playhead
        ON it, so stepping backwards shows the wall cross the slit (and, for
        boundary 1, the pre-roll) immediately (``park`` False leaves the video
        where it is: used after a cut list change from "More")."""
        b = sorted(self.boundaries)
        if not b:
            self._gw_show_adding()
            return
        self._set_adding(False)
        self._gw_idx = max(0, min(self._gw_idx, len(b) - 1))
        i = self._gw_idx
        frame = int(b[i])
        self._gw_frame = frame          # the cut the question shows (and Yes acts on)
        num = i + 1
        n = len(b)
        left = "the PRE-ROLL (no pellet yet -- setup footage)" if i == 0 \
            else "pellet %d (segment %d)" % (num - 1, num - 1)
        right = "the POST-ROLL (no pellet -- session over)" if i == n - 1 \
            else "pellet %d (segment %d)" % (num, num)
        self.gw_plain.setText(BOUNDARY_QUESTION.format(n=num, m=n, frame=frame))
        # Hover text: what the panel used to print under the question.
        tip = ("BEFORE this boundary (earlier frames): %s.\n"
               "AFTER this boundary (later frames): %s." % (left, right))
        mark = ""
        try:
            from .resegmented import boundary_marks, boundary_note
            said = boundary_note(self.seg, frame)
            m = boundary_marks(self.seg).get(frame)
            if m is not None and not m["decided"]:
                mark = "The segmenter left this cut to you"
        except Exception:
            said = ""
        if said:
            tip += "\n" + said
        done = self._calls.get(frame)
        if done:
            tip += "\nAlready %s by %s -- answering again is fine." % (
                done.get("action"), done.get("by"))
        self.gw_plain.setToolTip(tip)
        self.gw_mark.setText(mark)
        self.gw_mark.setVisible(bool(mark))
        self.gw_status.setText("")
        self._gw_fill_candidate_row(self.gw_cands, frame)
        _mark_cuts(self)
        if park:
            self._goto(frame)

    def _gw_repoint(self) -> None:
        """The cut list changed from "More" (a cut added, dropped or taken
        from the candidates): the question keeps naming the cut it showed, found
        by its frame, never by its position (which shifts). If that cut is gone
        the question shows the one now in its place. Whatever the question
        shows is the cut Yes, Here and None act on."""
        b = sorted(self.boundaries)
        if self._adding or not b:
            self._gw_show_adding()
            return
        shown = self._gw_frame
        if shown is not None and shown in b:
            self._gw_idx = b.index(shown)
            self._gw_load(park=False)
        else:
            self._gw_idx = max(0, min(self._gw_idx, len(b) - 1))
            self._gw_load()                 # a different cut: park the video on it

    def _set_adding(self, adding: bool) -> None:
        """Show the three answers (a boundary to ask about) or the one "Add"
        button (none to ask about)."""
        was_adding = getattr(self, "_adding", False)
        self._adding = bool(adding)
        for w in getattr(self, "_answer_widgets", []):
            w.setVisible(not adding)
        rest = getattr(self, "all_there_is_button", None)
        if rest is not None:
            rest.setVisible(bool(adding) and 2 <= len(self.boundaries) < FULL_BOUNDARIES)
        add = getattr(self, "add_button", None)
        if add is not None:
            add.setVisible(bool(adding))
            timer = getattr(self, "_add_timer", None)
            if adding and not was_adding and ADD_DELAY_MS > 0 and timer is not None:
                add.setEnabled(False)           # see ADD_DELAY_MS
                timer.start(ADD_DELAY_MS)
            elif not adding:
                if timer is not None:
                    timer.stop()
                add.setEnabled(True)

    def _gw_show_adding(self) -> None:
        """No boundary to ask about: none exists yet (a video the segmenter
        could not cut), or every one has its answer. The question says how many
        are set, and "Add" puts the next at the frame the video is on. "Back a
        boundary" goes back to the last one; the walk is the other state
        (_gw_load shows it again as soon as a boundary is asked about)."""
        self._set_adding(True)
        # A new state starts with no leftover line: what the last state said
        # ("21 of 21 boundaries answered.") is not about this one.
        self.gw_status.setText("")
        self._gw_frame = None
        n = len(self.boundaries)
        self.gw_plain.setText(
            boundaries_line(n))
        self.gw_plain.setToolTip(
            "Step the video to the frame where the centre of the wall is on "
            "the slit middle and press Add. Segment 20 needs a boundary at its "
            "end too, where the tray moves out to the right.")
        self.gw_mark.setVisible(False)
        self._gw_fill_candidate_row(self.gw_cands, int(self._playhead_frame() or 0))
        _mark_cuts(self)

    def _refresh_cut_list(self) -> None:
        fps = self._fps()
        cuts = sorted(self.boundaries)
        self.cut_list.setRowCount(len(cuts))
        for i, f in enumerate(cuts):
            call = self._calls.get(f) or {}
            said = {"accepted": "yes", "moved": "moved", "added": "added"}.get(call.get("action"), "")
            for j, v in enumerate((str(i + 1), str(f), "%.1f s" % (f / fps), said)):
                self.cut_list.setItem(i, j, QTableWidgetItem(v))
        self._mark_cut_list()

    def _mark_cut_list(self) -> None:
        """Highlight the cut the question is about."""
        cuts = sorted(self.boundaries)
        self.cut_list.clearSelection()
        if not self._adding and self._gw_frame in cuts:
            row = cuts.index(self._gw_frame)
            self.cut_list.selectRow(row)
            if self.cut_list.item(row, 0) is not None:
                self.cut_list.scrollToItem(self.cut_list.item(row, 0))

    def _go_to_cut(self, row: int, _column: int = 0) -> None:
        if 0 <= row < len(self.boundaries):
            self._gw_idx = row
            self._gw_load()

    def _gw_candidates_near(self, frame: int, limit: int = 5) -> List[dict]:
        """The segmenter's candidate tray advances nearest ``frame``, closest
        first. Excludes only candidates within the question's own tolerance
        of the boundary -- those are the same answer as 'yes'. Candidates
        just outside it (11-30 frames off) are exactly the alternatives the
        question exists to surface, so they stay."""
        cands = [c for c in self.candidates
                 if abs(int(c["frame"]) - frame) > GUIDED_TOLERANCE_FRAMES]
        cands.sort(key=lambda c: abs(int(c["frame"]) - frame))
        return cands[:limit]

    def _gw_fill_candidate_row(self, row: QGridLayout, boundary_frame: int):
        """Rebuild the candidate frame buttons under More. Each is labelled by
        its frame only (how many corner trackers proposed it, and how well
        they agree, is its tooltip); clicking one jumps the playhead there,
        and "Here" then uses it.

        The buttons fill a grid CHIP_COLUMNS wide, so the row never makes the
        panel wider than a small screen allows."""
        # drop previous buttons
        while row.count():
            item = row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        cands = self._gw_candidates_near(boundary_frame)
        if not cands:
            lbl = QLabel("(none nearby)")
            lbl.setStyleSheet("color: #666;")
            row.addWidget(lbl, 0, 0)
            return
        for i, c in enumerate(cands):
            cut = int(c["frame"])
            btn = QPushButton("f=%d" % cut)
            btn.setToolTip(
                "Tray advance the segmenter saw at frame %d (proposed by %s; "
                "%d of 4 corners agree, agreement %.2f). Click: jump there, "
                "then press Here to use it." % (
                    cut, ", ".join(c.get("proposers") or []) or "?",
                    int(c.get("n_proposers") or 0),
                    float(c.get("consensus_score") or 0.0)))
            btn.clicked.connect(lambda _=False, f=cut: self._goto(f))
            row.addWidget(btn, i // CHIP_COLUMNS, i % CHIP_COLUMNS)

    def _has_video(self) -> bool:
        """True when the video of the bundle on screen is loaded. Without it
        the playhead is not a frame of this video (the viewer holds no frames,
        or an earlier video's), so nothing is placed by it."""
        return bool(getattr(self, "_video_ok", False))

    def _playhead_frame(self) -> Optional[int]:
        """The frame the video is on now, or None when it cannot be read."""
        try:
            return int(self.viewer.dims.current_step[0])
        except Exception:
            return None

    def _gw_confirm(self, move_to: Optional[int] = None):
        """Record this boundary's answer, then go to the next boundary nobody
        has called: accepted as it stands, or (``move_to`` given) moved to that
        frame. The answer is kept under the cut's frame (its frame after a
        move), never its position."""
        b = sorted(self.boundaries)
        if not b:
            return
        i = self._gw_idx
        frame = int(b[i])
        note = ""
        now_at = frame
        if move_to is not None:
            f = int(move_to)
            if f != frame and f in b:
                self.gw_status.setText(
                    "Frame %d is already another boundary: pick another frame." % f)
                return
            self._calls.pop(frame, None)
            b[i] = f
            self.boundaries = sorted(b)
            self._call(f, "moved", shown=frame)
            now_at = f
            note = "boundary %d moved to frame %d." % (i + 1, f)
        else:
            self._call(frame, "accepted", shown=frame)
        self._refresh_candidates(); self._refresh_segments()
        left = self._uncalled()
        total = len(self.boundaries)
        if left:
            pos = sorted(self.boundaries).index(now_at)
            self._gw_idx = self._first_uncalled_idx(after=pos)
            self._gw_load()
            if note:
                self.gw_status.setText(note)
        else:
            # Nothing left to ask: the panel offers "Add" for any boundary
            # still missing (the cut table and the segment table under More
            # show every cut).
            self._gw_show_adding()
            self.gw_status.setText("%d of %d boundaries answered." % (total, FULL_BOUNDARIES))

    def _gw_quick_yes(self):
        """Pinned 'Yes': the boundary is right as it stands."""
        if not self.boundaries:
            return
        self._gw_confirm()

    def _gw_quick_move(self):
        """Pinned 'Here': the boundary moves to the
        frame the video is on."""
        if not self.boundaries:
            return
        if not self._has_video():
            self.gw_status.setText(NO_VIDEO_LINE)
            return
        f = self._playhead_frame()
        if f is None:
            self.gw_status.setText("Could not read the current frame -- "
                                   "nothing was changed.")
            return
        self._gw_confirm(f)

    def _gw_remove_boundary(self):
        """The segmenter invented this boundary: remove the cut entirely."""
        b = sorted(self.boundaries)
        if not b:
            return
        i = self._gw_idx
        frame = int(b[i])
        self._uncall(frame)
        del b[i]
        self.boundaries = b
        self._refresh_candidates(); self._refresh_segments()
        self.gw_status.setText(
            "Boundary at frame %d removed; later segments renumber." % frame)
        if not self.boundaries or not self._uncalled():
            self._gw_show_adding()
            self.gw_status.setText(
                "Boundary at frame %d removed; later segments renumber." % frame)
        else:
            self._gw_idx = self._first_uncalled_idx(after=i - 1 if i > 0 else None)
            self._gw_load()

    def _gw_back(self):
        if self._adding:
            # From "add the next one" back to the last boundary.
            if self.boundaries:
                self._gw_idx = len(self.boundaries) - 1
                self._gw_load()
        elif self._gw_idx > 0:
            self._gw_idx -= 1
            self._gw_load()

    def _help_text(self) -> str:
        """The quick guide, then this video's own reason for being here and
        how many videos wait: what the panel itself no longer prints."""
        parts = [self.QUICK_GUIDE.strip()]
        full = getattr(self, "_why_full", "")
        if full:
            parts.append("WHY THIS VIDEO IS HERE (%s):\n%s" % (
                self.video_stem, full.replace("   |   ", "\n\n")))
        note = getattr(self, "_queue_note", "")
        if note:
            parts.append("THE QUEUE: " + note)
        last = getattr(self, "_last_save", "")
        if last:
            parts.append("THE LAST SAVE: " + last.strip())
        return "\n\n".join(parts)

    def _set_problem(self, doc: Optional[dict]) -> None:
        """The filming problem this video has (filming_problem.py), applied by
        Save; one suggested from another video of the recording is only shown."""
        self._problem = doc
        text = ""
        if doc:
            source = ("Said in triage" if doc.get("from_video") == self.video_stem
                      else "Suggested from %s" % doc.get("from_video"))
            text = ("%s: %s Press the button above to check it."
                    % (source, filming_problem.words(doc)) if doc.get("from_video")
                    else "%s Applied when you save." % filming_problem.words(doc))
        self.problem_line.setText(text)
        self.problem_line.setVisible(bool(text))

    def _ask_problem(self):
        if not self.video_stem or not self.seg_path:
            return
        from .filming_problem_dialog import ask, told
        by = os.environ.get("USERNAME", os.environ.get("USER", "unknown"))
        doc, cleared, others = ask(self, self.video_stem, self.boundaries, by, self._problem,
                                   frame=int(self._playhead_frame() or 0))
        if cleared:
            self._set_problem(None)
        if doc is None:
            return
        stem, db = self.video_stem, None
        if doc["kind"] == filming_problem.UNUSABLE:
            from mousereach.watcher.db_location import open_watcher_db_if_present
            db, _ = open_watcher_db_if_present()
            if self._video_layer is not None and hasattr(self._video_layer.data, "close"):
                self._video_layer.data.close()      # an open file cannot be moved
            try:
                filming_problem.set_aside(Path(self.seg_path).parent, stem, doc["note"], by, db=db)
            except filming_problem.ProblemError as e:
                QMessageBox.warning(self, "Not set aside", str(e))
                return
        else:
            self._set_problem(doc)
        if others:
            QMessageBox.information(self, "The other videos of this recording", told(
                filming_problem.apply_to_recording(stem, doc, others, db=db)))
        if doc["kind"] == filming_problem.UNUSABLE:
            _say(self, "Set aside: %s." % stem)
            self._next_video()

    def _load_video(self, bundle: Path, stem: str):
        """Decode-on-demand layer, added once (swapping layers crashes the
        renderer -- see the causal review tool, which learned this the hard way)."""
        import cv2
        from mousereach.review.causal_review_widget import _LazyVideo
        # Until this video is in the viewer the playhead is not a frame of it.
        self._video_ok = False

        # Bundles are staged NOT self-contained: the mp4 normally stays in the
        # finished-work tree and the bundle carries only the small JSONs plus a
        # manifest naming where the real files are. Look in all three places, in
        # the order that costs least.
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
        if not mp4.is_file():
            _say(self, "No video file found.",
                 "No video file found for %s -- cuts can still be edited from "
                 "the candidate list under More." % stem)
            return
        try:
            cap = cv2.VideoCapture(str(mp4))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
            lazy = _LazyVideo(mp4, n, h, w)
            # On the next video the SAME layer gets the new video (as the
            # causal review window does): removing it and adding another
            # rebuilds napari's display objects, which can fail.
            if self._video_layer is not None and self._video_layer in self.viewer.layers:
                old = self._video_layer.data
                self._video_layer.data = lazy
                self._video_layer.name = stem
                self._video_layer.visible = True
                if hasattr(old, "close"):
                    old.close()
            else:
                self._video_layer = self.viewer.add_image(lazy, name=stem, rgb=True)
            self.n_frames = self.n_frames or n
            self._goto_spin.setRange(0, max(0, self.n_frames - 1))
            self._video_ok = True
        except Exception as e:
            _say(self, "Could not open the video.",
                 "Could not open the video (%s); the candidate list under More "
                 "still works." % e)
        self._add_dlc_overlay(bundle, stem, mp4)
        self._bind_nav_keys()
        try:
            self.viewer.dims.events.current_step.connect(self._on_frame_change)
        except Exception:
            pass

    def _add_dlc_overlay(self, bundle: Path, stem: str, mp4: Path):
        """Draw the DLC tracking points on the video -- the scoring-area
        points crossing the slit IS how a human sees a segment boundary, so
        re-seg is blind without them. Pose found like the mp4: bundle -> manifest ->
        next to the canonical video."""
        import numpy as np
        try:
            import pandas as pd
            pose = find_pose_file(bundle, stem, mp4.parent)
            if pose is None:
                _say(self, "No pose file found: no tracking points.",
                     "No DLC pose file found -- video loads without tracking "
                     "points (boundary checking is much harder without them).")
                return
            df = pd.read_hdf(pose)
            df.columns = ['_'.join(str(c) for c in col[1:]) for col in df.columns]
            n = len(df)
            self._pose_frames = n
            bodyparts = sorted({c[:-2] for c in df.columns if c.endswith('_x')})
            colors_base = [
                [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                [0, 1, 1], [1, 0.5, 0], [0.5, 0, 1], [0, 1, 0.5], [1, 0, 0.5]]
            frames_all = np.arange(n)
            pts, cols, bps = [], [], []
            for i, bp in enumerate(bodyparts):
                xc, yc, lc = bp + '_x', bp + '_y', bp + '_likelihood'
                if xc not in df.columns or yc not in df.columns:
                    continue
                xs = df[xc].to_numpy(dtype=float)
                ys = df[yc].to_numpy(dtype=float)
                lks = (df[lc].to_numpy(dtype=float)
                       if lc in df.columns else np.ones(n))
                valid = ~(np.isnan(xs) | np.isnan(ys))
                if not valid.any():
                    continue
                fv = frames_all[valid]
                lv = np.clip(lks[valid], 0.0, 1.0)
                alpha = np.where(lv < 0.5, 0.05,
                                 0.10 + 0.90 * (((lv - 0.5) / 0.5) ** 2))
                base = np.array(colors_base[i % len(colors_base)], dtype=float)
                pts.append(np.column_stack([fv, ys[valid], xs[valid]]))
                cols.append(np.column_stack([np.tile(base, (len(fv), 1)), alpha]))
                bps.extend([bp] * len(fv))
            if not pts:
                return
            if (getattr(self, "_points_layer", None) is not None
                    and self._points_layer in self.viewer.layers):
                self.viewer.layers.remove(self._points_layer)
            self._points_layer = self.viewer.add_points(
                np.vstack(pts), name='DLC Points', size=3,
                face_color=np.vstack(cols),
                features={'bp': bps},
                text={'string': '{bp}', 'size': 7, 'color': 'white',
                      'translation': [0, -7, 0]},
            )
        except Exception as e:
            _say(self, "Tracking points could not be drawn.",
                 "DLC points could not be drawn (%s); the video still works." % e)

    # -- playback: byte-for-byte the causal review tool's machinery, so the
    # two tools can never feel different to drive.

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
        interval = max(1, int(1000 / (self._fps_play * self.playback_speed)))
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
            interval = max(1, int(1000 / (self._fps_play * self.playback_speed)))
            self.playback_timer.stop()
            self.playback_timer.start(interval)

    @property
    def _fps_play(self) -> float:
        return float(self.seg.get("fps") or 60.0)

    def _segment_length(self) -> int:
        """This video's typical segment length in frames: the median interval
        between the current boundaries. Falls back to 30s of video when there
        are not enough boundaries to measure."""
        import numpy as np
        b = sorted(self.boundaries)
        if len(b) >= 3:
            return int(np.median(np.diff(b)))
        return int(30 * self._fps_play)

    def _jump_frames(self, delta: int):
        try:
            cur = int(self.viewer.dims.current_step[0])
        except Exception:
            return
        self._goto(cur + int(delta))

    def _on_frame_change(self, event=None):
        try:
            f = int(self.viewer.dims.current_step[0])
            self._frame_label.setText("Frame: %d / %d" % (f, self.n_frames))
            t = f / self._fps_play
            self._time_label.setText("Time: %d:%05.2f" % (int(t // 60), t % 60))
        except Exception:
            pass

    def _bind_nav_keys(self):
        """The causal review tool's exact keyboard scheme, bound through
        napari so it fires in a docked widget: Space play/pause, b reverse,
        arrows 1 frame, Shift-arrows 10, Ctrl-arrows 100, 1-6 speeds.

        Called after every video load: the keys go on the viewer once, and on
        the video and dots layers each time they are made, because napari looks
        a key up in the selected layer's shortcuts first (review/keyboard.py)."""
        if not getattr(self, "_nav_keys_bound", False):
            self._nav_keys_bound = True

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
            # One segment length at a time -- for chasing a shifted-by-one video.
            keys['Alt-Left'] = lambda _: self._jump_frames(-self._segment_length())
            keys['Alt-Right'] = lambda _: self._jump_frames(self._segment_length())
            for key, spd in zip('123456', [0.25, 0.5, 1, 2, 4, 8]):
                keys[key] = (lambda s: (lambda _: self._set_speed(s)))(spd)
            self._review_keys = keys
            for key, func in keys.items():
                self.viewer.bind_key(key, func, overwrite=True)
        for layer in (self._video_layer, getattr(self, "_points_layer", None)):
            if layer is not None and layer in self.viewer.layers:
                review_keys_on_layer(layer, self._review_keys)

    def showEvent(self, event):
        super().showEvent(event)
        # Docked by now: what is typed in this panel stays in it and never
        # runs the video's keys (review/keyboard.py).
        keep_typing_in_panel(self)

    # -------------------------------------------------------------- tables

    def _fps(self) -> float:
        return float(self.seg.get("fps") or 60.0)

    def _is_cut(self, frame: int) -> bool:
        return any(abs(frame - b) <= SAME_BOUNDARY_FRAMES for b in self.boundaries)

    def _refresh_candidates(self):
        # Every cut is listed, also one the segmenter never proposed (set by
        # hand, or the file kept no candidates).
        proposed = {int(c["frame"]) for c in self.candidates}
        by_hand = [{"frame": int(b), "by_hand": True} for b in self.boundaries
                   if int(b) not in proposed]
        rows = [c for c in list(self.candidates) + by_hand
                if not (self.only_unused.isChecked() and self._is_cut(int(c["frame"])))]
        rows.sort(key=lambda c: int(c["frame"]))
        self.cand_table.setRowCount(len(rows))
        self._cand_rows = rows
        fps = self._fps()
        for i, c in enumerate(rows):
            f = int(c["frame"])
            cut = f in self.boundaries
            vals = ["yes" if cut else "near a cut" if self._is_cut(f) else "",
                    str(f),
                    "%.1f s" % (f / fps),
                    "not suggested" if c.get("by_hand") else
                    "%d of 4  (%s)" % (int(c.get("n_proposers") or 0),
                                       ", ".join(c.get("proposers") or [])),
                    "" if c.get("by_hand") else
                    "%.2f" % float(c.get("consensus_score") or 0.0)]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if cut:
                    item.setBackground(Qt.darkGreen)
                self.cand_table.setItem(i, j, item)
        self.count_label.setText("%d cuts  (the algorithm made %d)"
                                 % (len(self.boundaries), len(self.original_boundaries)))

    @property
    def _doubtful(self):
        """frames of the cuts now in the window that the segmenter left to a person"""
        try:
            from .resegmented import doubtful_frames
            return set(doubtful_frames(self.seg, self.boundaries))
        except Exception:
            return set()

    def _refresh_segments(self):
        self._refresh_cut_list()
        segs = segments_from(self.boundaries, self.n_frames)
        fps = self._fps()
        lengths = [(e - s + 1) / fps for _, s, e in segs]
        median = float(np.median(lengths)) if lengths else 0.0
        self.seg_table.setRowCount(len(segs))
        for i, (num, s, e) in enumerate(segs):
            secs = (e - s + 1) / fps
            odd = median > 0 and (secs > median * 1.5 or secs < median * 0.5)
            doubt = s in self._doubtful
            vals = [str(num), str(s), "%.1f" % secs,
                    ("unusual length -- check for a missing cut" if odd else "")
                    + (("; " if odd else "") + "the segmenter left the cut that starts this segment to you" if doubt else "")]
            odd = odd or doubt
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if odd:
                    item.setBackground(Qt.darkRed)
                self.seg_table.setItem(i, j, item)

    # ------------------------------------------------------------- actions

    def _selected_candidate(self) -> Optional[dict]:
        rows = self.cand_table.selectionModel().selectedRows()
        if not rows:
            return None
        i = rows[0].row()
        return self._cand_rows[i] if i < len(self._cand_rows) else None

    def _goto(self, frame: int):
        try:
            self.viewer.dims.set_current_step(
                0, max(0, min(int(frame), max(0, self.n_frames - 1))))
        except Exception:
            pass

    def _jump_to_selected(self):
        c = self._selected_candidate()
        if c:
            self._goto(int(c["frame"]))

    def _jump_to_segment(self):
        rows = self.seg_table.selectionModel().selectedRows()
        if not rows:
            return
        segs = segments_from(self.boundaries, self.n_frames)
        i = rows[0].row()
        if i < len(segs):
            self._goto(segs[i][1])

    def _use_selected(self):
        c = self._selected_candidate()
        if not c:
            _say_edit(self, "Click a row in the table under More first.")
            return
        self._add_cut(int(c["frame"]))

    def _drop_selected(self):
        c = self._selected_candidate()
        if not c:
            _say_edit(self, "Click a row in the table under More first.")
            return
        f = int(c["frame"])
        near = [b for b in self.boundaries if abs(b - f) <= SAME_BOUNDARY_FRAMES]
        if not near:
            _say_edit(self, "Frame %d is not a cut." % f)
            return
        # Only the nearest: another cut close by is a cut of its own.
        b = min(near, key=lambda x: abs(x - f))
        self.boundaries.remove(b)
        self._uncall(b)
        self._refresh_candidates(); self._refresh_segments()
        self._gw_repoint()
        _say_edit(self, "Removed the cut at frame %d." % b)

    def _add_here(self):
        if not self._has_video():
            _say(self, NO_VIDEO_LINE)
            if hasattr(self, "gw_status"):
                self.gw_status.setText(NO_VIDEO_LINE)
            return
        f = self._playhead_frame()
        if f is None:
            self.gw_status.setText("Could not read the current frame -- "
                                   "nothing was changed.")
            return
        self._add_cut(f)

    def _add_cut(self, f: int) -> None:
        """Add a person's cut at frame ``f``. Only the very same frame is
        refused: how close two cuts may be is the person's call."""
        if f in self.boundaries:
            _say_edit(self, "There is already a cut at frame %d." % f)
            return
        near = [b for b in self.boundaries if abs(b - f) <= SAME_BOUNDARY_FRAMES]
        self.boundaries = sorted(self.boundaries + [f])
        self._call(f, "added")
        self._refresh_candidates(); self._refresh_segments()
        self._gw_repoint()                  # the question follows its cut / counts the cuts set
        text = "Added a cut at frame %d." % f
        if near:
            b = min(near, key=lambda x: abs(x - f))
            text = "Added a cut at frame %d (%d from the cut at %d)." % (f, abs(b - f), b)
        _say_edit(self, text)

    def _reset(self):
        self.boundaries = list(self.original_boundaries)
        # Back to the algorithm's cuts: no cut is a person's call any more.
        self._calls = {}
        self._removed_calls = []
        self._gw_idx = 0
        if self.seg_path:
            drop_unfinished(Path(self.seg_path).parent, self.video_stem)
        self._gw_load()
        _say(self, "Back to the algorithm's cuts.",
             "Back to the algorithm's cuts. Walk every boundary again.")
        self._refresh_candidates(); self._refresh_segments()

    def _save(self):
        if not self.seg_path or not self.boundaries:
            _say(self, NOTHING_TO_SAVE_LINE)
            return
        # The bundle may have left the queue while it was open here (the
        # return scan or another window moved it). Nothing is written then:
        # writing would recreate its folder holding only these cuts and a
        # clear marker -- a "cleared" video with no files.
        if not Path(self.seg_path).parent.is_dir():
            QMessageBox.warning(self, "This video has left the queue",
                                "%s is no longer in the re-segmentation queue (the "
                                "watcher or another window moved it while it was open "
                                "here). Nothing was saved. Load the next video."
                                % self.video_stem)
            self._next_video()
            return
        keep = getattr(self, "_keep_note", None)     # a stand-in window has none
        if keep is not None and not keep():
            return
        if len(self.boundaries) < 2:
            QMessageBox.warning(self, "Too few cuts",
                                "At least two cuts are needed to make a segment.")
            return
        # Every boundary must be explicitly accepted or moved first: saving stamps the cuts as a person's,
        # and a cut nobody looked at is not a person's call.
        left = self._uncalled()
        if left:
            shown = ", ".join(str(f) for f in left[:10]) + (" ..." if len(left) > 10 else "")
            QMessageBox.warning(
                self, "Not every boundary checked",
                "%d of %d boundaries have not been accepted or moved yet (frames %s).\n\n"
                "Answer each one: Yes, Here or None. Nothing was saved." % (len(left), len(self.boundaries), shown))
            self._gw_idx = self._first_uncalled_idx()
            self._gw_load()
            return

        cuts = sorted(self.boundaries)
        doubled = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a <= DOUBLED_CUT_FRAMES]
        if doubled:
            gap, a, b = max((b - a, a, b) for a, b in zip(cuts, cuts[1:]))
            answer = QMessageBox.question(
                self, "Two cuts almost on the same frame",
                "These cuts are almost on the same frame: %s.\n\n"
                "That is usually one tray move marked twice, with a cut missing "
                "somewhere else. The longest stretch without a cut is %d to %d "
                "(%d frames).\n\nSave anyway?"
                % ("; ".join("%d and %d" % d for d in doubled), a, b, gap),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                _say_edit(self, "Not saved: check cuts %d and %d." % doubled[0])
                return

        problem = getattr(self, "_problem", None)
        short = (0 if filming_problem.full_count(len(cuts)) else FULL_BOUNDARIES - len(cuts))
        named_now = False
        if short > 0 and ((problem or {}).get("from_video")
                          or not (problem or {}).get("pellets")):
            # Fewer than a full video: is this all of it, and which segments?
            from .filming_problem_dialog import ask_all_there_is, UNFINISHED
            doc = ask_all_there_is(
                self, cuts, int(self.n_frames or 0),
                os.environ.get("USERNAME", os.environ.get("USER", "unknown")), problem)
            if doc is None:
                _say_edit(self, "Not saved: %d of %d boundaries." % (len(cuts), FULL_BOUNDARIES))
                return
            if doc == UNFINISHED:
                self._save_unfinished()
                return
            problem, named_now = doc, True
        if problem and problem.get("from_video"):
            answer = QMessageBox.question(
                self, "Suggested problem not checked",
                "%s\n\nSave this video WITHOUT it?" % self.problem_line.text(),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
            problem = None
        # The one check for a finished set (hand_cuts.finished_cuts), on the
        # cuts as they are now: they may have been moved since the answer.
        try:
            to_write, problem = finished_cuts(cuts, problem)
        except filming_problem.ProblemError as e:
            if (problem or {}).get("pellets"):
                QMessageBox.warning(self, "The problem does not fit these cuts", str(e))
                return
            QMessageBox.warning(self, "%d boundaries, not %d" % (len(cuts), FULL_BOUNDARIES),
                                "%s\n\nNothing was saved." % e)
            _say_edit(self, "Not saved: %d of %d boundaries." % (len(cuts), FULL_BOUNDARIES))
            return

        uncut = not Path(self.seg_path).is_file()
        # A first segments file takes the video's length from its pose file,
        # as the segmenter does (len of the pose table); the video's own
        # frame count only when no pose was found.
        length = int(getattr(self, "_pose_frames", None) or self.n_frames or 0)
        if uncut and length <= 0:
            # A first segments file must say how long the video is; every
            # later step reads the last segment's end from it.
            QMessageBox.warning(self, "Video length unknown",
                                "This video has no segments file and its video "
                                "could not be opened, so its length is not "
                                "known. Nothing was saved.")
            return

        # The save itself is hand_cuts.save_fixer_cuts, which a save from a
        # table (review/save_from_table.py) calls too.
        calls = ([self._calls[f] for f in sorted(self._calls) if f in self.boundaries]
                 + list(self._removed_calls))
        try:
            removed, release_words = save_fixer_cuts(
                self.seg_path, self.video_stem, self.seg, to_write,
                self.original_boundaries, calls,
                os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
                problem=problem, length=length)
        except HandCutsNotSaved as e:
            QMessageBox.critical(self, ("Could not archive" if e.stage == "archive"
                                        else "Could not invalidate stale outputs"),
                                 str(e))
            return
        except AnswersNotMarked as e:
            QMessageBox.critical(self, "Not released",
                                 "The cuts are saved, but the pellets that cannot be used "
                                 "could not be marked (%s). Press Save again." % e)
            return

        n_added = len([b for b in self.boundaries if b not in self.original_boundaries])
        n_removed = len([b for b in self.original_boundaries if b not in self.boundaries])
        saved = ("Saved %d cuts for %s (%d added, %d removed). Original archived."
                 % (len(self.boundaries), self.video_stem, n_added, n_removed)
                 + ("  %d downstream file(s) computed from the old cuts were "
                    "archived and removed; they are computed again when the video "
                    "is next run."
                    % len(removed) if removed else ""))

        # Whether the video was released (hand_cuts.release_after_hand_cuts
        # gates it on the routing reason).
        saved += release_words
        # One short line on the panel -- did the video leave the queue (the
        # clear marker is there) or not; what the save did, and how the video
        # gets back into the pipeline, is its tooltip and sits behind the "?".
        released = (Path(self.seg_path).parent
                    / ("%s_deep_review_cleared.json" % self.video_stem)).exists()
        if named_now:
            # Shown when the recording's other videos are opened; each has its
            # own cuts, so nothing in them is changed.
            try:
                filming_problem.apply_to_recording(
                    self.video_stem, problem, filming_problem.same_recording(self.video_stem))
            except Exception as err:
                logger.warning("Not suggested for the recording's other videos: %s", err)
        self._last_save = saved
        _say(self, "Saved %d cuts. %s." % (
            len(self.boundaries), "Released" if released else "Not released"), saved)

        self._next_video()

    def _save_unfinished(self) -> None:
        """Keep a partly cut video's work (hand_cuts.save_unfinished), say
        plainly that it is not cut yet, and load the next video."""
        bundle, stem, n = Path(self.seg_path).parent, self.video_stem, len(self.boundaries)
        try:
            save_unfinished(
                bundle, stem, self.seg, self.boundaries,
                [self._calls[f] for f in sorted(self._calls) if f in self.boundaries],
                self._removed_calls,
                os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
                getattr(self, "_problem", None))
        except OSError as e:
            QMessageBox.critical(self, "Not saved", "The unfinished cuts were not saved: %s" % e)
            return
        said = "Saved as unfinished: %d of %d boundaries." % (n, FULL_BOUNDARIES)
        self._last_save = ("%s %s is NOT cut yet: it stays in the re-segmentation queue and "
                           "nothing was released. Open it again to carry on." % (said, stem))
        QMessageBox.information(self, "Saved as unfinished", self._last_save)
        _say(self, said, self._last_save)
        self._next_video()


def _asked_again_note(bundle: Path, stem: str) -> str:
    """hand_cuts.asked_again_note, under the name this module always had."""
    return asked_again_note(bundle, stem)


def main(argv=None):
    """Launch the segmentation fixer over the re-segmentation queue."""
    import argparse
    import napari
    from mousereach.config import Paths
    from .queue_groups import (NO_CONFIG_MESSAGE, add_group_arguments,
                               count_in_group, no_group_videos_message)

    ap = argparse.ArgumentParser(
        description="Correct a video's segment cuts, using the candidate tray "
                    "advances the segmenter found but did not use.")
    ap.add_argument("--queue-dir", type=Path, default=None,
                    help="Queue of bundles to work through "
                         "(default: the re-segmentation queue)")
    add_group_arguments(ap)
    args = ap.parse_args(argv)

    queue = args.queue_dir or getattr(Paths, "DEEP_REVIEW", None)
    if queue is None:
        print(NO_CONFIG_MESSAGE % "--queue-dir <queue folder>")
        return 1
    queue = Path(queue)
    if not queue.is_dir():
        print("Re-segmentation queue not found: %s" % queue)
        return 1
    if args.group and count_in_group(queue, args.group) == 0:
        print(no_group_videos_message(args.group, queue))
        return 1

    print("Segmentation fixer over %s%s" % (
        queue, (" (%s only)" % args.group) if args.group else ""))
    viewer = napari.Viewer(title="MouseReach -- fix segmentation" + (
        " (%s)" % args.group if args.group else ""))
    widget = FixSegmentationWidget(viewer, queue, group=args.group)
    dock = viewer.window.add_dock_widget(widget, name="Fix segmentation",
                                         area="right")
    fit_review_window(viewer, widget, dock)
    napari.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

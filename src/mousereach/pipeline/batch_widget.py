"""The "Run Pipeline" tab: run the pipeline by hand from a window.

WHAT IT DOES
------------
Two buttons. "Run the pipeline now" (everything waiting) runs ONE pass of
this machine's own watcher -- exactly what ``mousereach-watch --once`` and the Watcher Control
tab's "Run Once" run -- and stops when nothing is left waiting. What that pass
does depends on the role this machine is configured for (``watcher.mode`` in
~/.mousereach/config.json, shown on the tab):

On a pose-only graphics-card PC (``dlc_pc``, ``also_process`` false) the pass
is the pose pass: it cuts waiting recordings into single-animal videos, poses
them and stages each pose for the processing machine. It does NOT run
segmentation or anything after it; the analysis below happens on the
processing machine. (A ``dlc_pc`` with ``also_process`` true also analyses
what it posed and files it, as below.)

On the processing machine (``processing_server``):

  * every posed video waiting on this machine goes through segmentation,
    reach detection, the outcome cascade, reach assignment, the quality
    check, the hand-score comparison and the review gate, in the watcher's
    order;
  * a video the gate holds goes to its review queue (triage or manual
    segmentation), with its watcher record, as it would overnight;
  * a video that passed every check gets its kinematics and is filed;
  * videos coming back from review go on from where they were sent.

"Run chosen videos..." asks for one or more video files and runs each one
through the same steps, now (watcher/run_one.py: run_chosen_videos -- the
watcher's own handlers for that one video, as the old Run All Steps tab did).
On a single machine (``standalone``) a chosen video that has no pose yet is
posed first by the machine's posing half, and a chosen multi-animal recording
in the intake folder is cut first and each of its videos run. A video in a
review queue whose review is finished is taken back and run (the watcher's own
return scan, for that video only). A filed video, a video whose review is not
finished and a crystallized one are refused with the reason (filed means
final; an unfinished review is finished from the Review Queues tab).

No automatic watcher has to be running. The pass refuses to start, with the
reason shown, where the watcher itself would not start work: another watcher
is already running on this PC, the watcher is paused (by hand or because a
recording program is open), a stop was requested, or the machine's role is
not configured.

WHY IT IS BUILT THIS WAY
------------------------
Running the pipeline by hand from a window is the most important capability
the tool has, so the tab stays. It does not run its own copy of the steps
(an older copy would run the old outcome detector BEFORE reach detection, in
the folder the watcher works in, with no reach assignment, no hand-score
check, no gate, no review queue and no watcher record).

So there is ONE implementation and two ways to start it. This tab IS the
Watcher Control panel's run-once (it subclasses WatcherControlWidget and keeps
its guards and its run-once unchanged) with a smaller screen: same steps, same
order, same gates and holds, same outputs, same refusals. A change to how the
watcher runs a video reaches this button with no second copy to keep in step.

CHOOSING WHICH VIDEOS GO FIRST. The "Do one animal's videos first" box puts
one animal first, through the watcher's own priority (watcher/priority_animal.py,
the same file ``mousereach-watch-prioritize`` writes): the next passes take
that animal's videos before any other, with every step, check and hold
unchanged. That is how a person has chosen videos done now from a window.

CHOSEN VIDEOS. Everything must be runnable by hand, easily, from the window
and the command line. "Run chosen videos..." runs each chosen
video through the watcher's own steps; what it does with a filed, held or
crystallized video is what the watcher does (refuse, and say why). There is
no "Reprocess All": it would delete every segments, reaches and outcomes
file in Processing, a person's hand-set cuts included, and filed results are
final (a filed video is run again only by a person's explicit command, e.g.
the dashboard's "Re-run video"). There is no separate Run All Steps tab:
this button does the same for one or many.

ASCII-only console output (Windows cp1252). Qt widget text may use Unicode,
but this module prints nothing to the terminal.
"""
from __future__ import annotations

import logging

from qtpy.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton, QGroupBox,
    QTableWidget, QTextEdit, QHeaderView, QSpinBox
)
# WrapLabel and FitCombo stand in for QLabel and QComboBox so this panel's text wraps
# and its drop-downs do not widen it (ui/panel_fit.py).
from mousereach.ui.panel_fit import WrapLabel as QLabel, FitCombo as QComboBox
from mousereach.ui.panel_fit import short_note

from qtpy.QtCore import QObject, Signal

from mousereach.watcher.control_widget import WatcherControlWidget, status_headline
from mousereach.ui.idle_guard import BusyThread

logger = logging.getLogger(__name__)

# The Run Pipeline widgets built in this process (weak references), newest
# last. The dashboard's "Run pipeline" button finds the window's own widget
# here, so a pass started from either place is ONE pass of ONE widget (its
# running state, its guards and its status line are per widget).
_LIVE_WIDGETS: list = []
# A widget made for the dashboard when no Run Pipeline tab exists (kept alive
# here, because nothing else holds it).
_STANDALONE: list = []


def _alive(widget) -> bool:
    try:
        widget.objectName()          # raises RuntimeError once Qt has deleted it
        return True
    except Exception:
        return False


def run_pipeline_allowed(panel_running, external_pid) -> bool:
    """THE condition for pressing "Run the pipeline now": no pass of the tab's
    own watcher is running and no watcher runs outside it on this PC. The Run
    Pipeline tab enables its button by this (``_refresh``), and the dashboard's
    "Run pipeline" button follows that button, so there is one rule and one
    source for both."""
    return not (panel_running or external_pid)


def live_run_pipeline_widget():
    """The newest Run Pipeline widget still alive in this process, or None."""
    for ref in reversed(_LIVE_WIDGETS):
        w = ref()
        if w is not None and _alive(w):
            return w
    return None


def run_pipeline_widget(viewer=None):
    """The widget whose button runs the pipeline: the window's own Run
    Pipeline tab when there is one (built now, and brought to the front, if it
    was not built yet); otherwise one is made (and docked into ``viewer``'s
    window when a viewer is given)."""
    w = live_run_pipeline_widget()
    if w is not None:
        return w
    # The window's own tab, not yet built (tabs build when first shown): the
    # launcher builds THE one and brings it to the front. A second widget here
    # would be a stray dock, and the tab opened later a third.
    try:
        from mousereach import launcher
        w = launcher.open_tab("2")
    except Exception:
        logger.exception("could not open the Run Pipeline tab")
        w = None
    if w is not None:
        return w
    w = UnifiedPipelineWidget(viewer)
    docked = False
    if viewer is not None:
        try:
            viewer.window.add_dock_widget(w, name="Run Pipeline", area="right")
            docked = True
        except Exception:
            logger.exception("could not dock the Run Pipeline widget")
    if not docked:
        _STANDALONE.append(w)
    return w


def run_the_pipeline_now(viewer=None, widget=None):
    """THE one way to press "Run the pipeline now".

    The Run Pipeline tab's button and the dashboard's "Run pipeline" button
    both come here, and both end in the same widget method, ``_run_once``
    (one pass of this machine's watcher: the same guards, steps, order, holds
    and outputs). There is no second implementation to keep in step. Returns
    the widget that ran it.
    """
    w = widget if widget is not None else run_pipeline_widget(viewer)
    w._run_once()
    return w


class _ChosenRelay(QObject):
    """Carries lines from the chosen-videos thread to the tab (queued signals)."""
    line = Signal(str)
    done = Signal()


# One line per chosen video: the same words as mousereach-run-videos.
from mousereach.watcher.run_one import chosen_summary_line  # noqa: E402


RUN_PIPELINE_INTRO = (
    "Runs one pass of this machine's watcher on everything waiting here, then "
    "stops: the same steps the automatic watcher runs on this machine, in the "
    "same order, with the same checks. What that is depends on this machine's "
    "role (shown below). On the processing machine: segmentation, reaches, "
    "outcomes, causal reach, quality check, hand-score comparison, review "
    "gate, kinematics, filing -- a video with a problem goes to its review "
    "queue, and a video that passed every check is filed. On a pose-only "
    "graphics-card PC: cutting recordings and posing them, then handing the "
    "poses to the processing machine, which does the analysis. No watcher "
    "has to be running."
)


def role_explanation(mode, also_process=False) -> str:
    """One sentence saying what a pass does on a machine of role ``mode``.

    WHY: the tab runs THIS machine's watcher role. On a pose-only
    graphics-card PC that is the pose pass, not the analysis, and a person
    who pressed the button there must not expect videos to be analysed or
    filed by it."""
    if mode == "standalone":
        return ("This machine is the lab's only MouseReach machine: a pass cuts and "
                "poses waiting recordings, then analyses every posed video, takes "
                "back videos a person has finished reviewing, sends a video with a "
                "problem to its review queue and files a video that passed every "
                "check.")
    if mode == "processing_server":
        return ("This machine is the processing machine: a pass analyses the "
                "posed videos waiting here, sends a video with a problem to its "
                "review queue and files a video that passed every check.")
    if mode == "dlc_pc" and also_process:
        return ("This machine is a graphics-card PC that also analyses: a pass "
                "cuts and poses waiting recordings, then analyses what it posed "
                "and files it (or sends it to its review queue), as the "
                "processing machine would.")
    if mode == "dlc_pc":
        return ("This machine is a pose-only graphics-card PC: a pass cuts waiting "
                "recordings and poses them, and hands each pose to the processing "
                "machine. It does not analyse or file anything; that happens on "
                "the processing machine.")
    return f"This machine's role ({mode}) is not one the pipeline knows."

RUN_PIPELINE_BUTTON_TEXT = "Run the pipeline now"
RUN_CHOSEN_BUTTON_TEXT = "Run chosen videos..."
RERUN_BUTTON_TEXT = "Re-run triage videos from segmentation..."

# Checker answers written the old way (checker_answers/convert.py is the code, and the command).
CONVERT_BUTTON_TEXT = "Convert old checker answers..."
CONVERT_NOTE = (
    "\"Convert old checker answers...\" turns answers of the checkers that were written into a video's outcome files "
    "into triage answers saved as a person's are, under the name \"decided by the checkers\". It shows what would change "
    "first and asks. A person's answers are never changed. A filed video's results follow when the server watcher next "
    "checks it. Same as: mousereach-convert-checker-answers."
)

# Shown under the button (watcher/rerun_from_segmentation.py is the code, and the command).
RERUN_NOTE = (
    "\"Re-run triage videos from segmentation...\" takes videos that wait in the triage "
    "queue back and runs them again from the segmentation step: the segmenter cuts them "
    "again, then reaches, outcomes, causal reach, the quality check, the hand-score check "
    "and the review gate run, and each ends filed or in a queue again. Answers already "
    "given stay with the pellets their frames fall in; one whose frames no longer fall in "
    "one stretch is kept on record and its pellet is asked again. Choose a project (every "
    "video of it in the triage queue is taken back, after a question that says how many and "
    "that offers Cancel first), or a list file of video names. With the automatic watcher running the videos are queued "
    "for it; otherwise they are run now. Same as: mousereach-rerun-from-segmentation."
)

def rerun_confirmation(n: int, what: str, by_project: bool) -> str:
    """The question the re-run button asks before it takes anything back (see confirm_rerun).

    ``what`` names the choice ("project X", "the list F"); ``by_project`` is True when a project was chosen, which takes back EVERY video of it that waits in the triage
    queue (not a list of named videos), and the text says so."""
    count = "%d video%s" % (n, "" if n == 1 else "s")
    if by_project:
        return ("Every video of %s that waits in the triage queue will be taken back from it, re-cut by the segmenter and run again from segmentation: "
                "%s in all. Answers already given stay with the pellets their frames fall in. Continue?" % (what, count))
    return ("%s from %s will be taken back from the triage queue, re-cut by the segmenter and run again from segmentation. "
            "Answers already given stay with the pellets their frames fall in. Continue?" % (count, what))


def confirm_rerun(parent, n: int, what: str, by_project: bool, box=None) -> bool:
    """Ask whether to go on (rerun_confirmation says what). Yes and Cancel are offered and Cancel is the default, so Enter changes nothing. True only on Yes.
    ``box`` is the message box class (a test passes its own)."""
    if box is None:
        from qtpy.QtWidgets import QMessageBox as box
    answer = box.question(parent, RERUN_BUTTON_TEXT, rerun_confirmation(n, what, by_project), box.Yes | box.Cancel, box.Cancel)
    return answer == box.Yes


# Shown under the two buttons (module docstring).
SELECTION_NOTE = (
    "\"Run the pipeline now\" runs everything waiting on this machine. \"Run "
    "chosen videos...\" asks for video files and runs each one now, through the "
    "same steps with every check (on a single machine a video with no pose yet is "
    "posed first, and a multi-animal recording in the intake folder is cut "
    "first). After you finish a review, press \"Run the pipeline now\" to take "
    "every finished video back, or choose that video with \"Run chosen "
    "videos...\" to take back just that one (the automatic watcher, when it "
    "runs, does it by itself). A filed video, a video whose review is not "
    "finished and a crystallized one are not run, and the reason is shown: filed "
    "results are final, and an unfinished review is finished from the Review "
    "Queues tab. Same as: mousereach-watch --once (everything) and "
    "mousereach-run-videos <file> ... (chosen)."
)

PRIORITY_INTRO = (
    "Do one animal's videos first: type the animal (e.g. ABC0101) and press "
    "\"Put first\". The next passes take that animal's videos before any other; "
    "every step and check is the same. It stays in force -- for the automatic "
    "watcher too, overnight included -- until you press \"Back to normal order\". "
    "Same as mousereach-watch-prioritize."
)


class UnifiedPipelineWidget(WatcherControlWidget):
    """Run the pipeline by hand: one pass of this machine's watcher.

    Everything that decides what happens to a video is inherited from
    WatcherControlWidget (``_run_once`` and the guards it calls); this class
    only lays out a smaller screen. See the module docstring for why.
    """

    def __init__(self, napari_viewer=None):
        super().__init__(napari_viewer)
        import weakref
        _LIVE_WIDGETS.append(weakref.ref(self))

    def _build_ui(self):
        root = QVBoxLayout(self)

        header = QLabel("<b>Run the pipeline by hand</b>")
        header.setStyleSheet("font-size: 14px; padding: 5px;")
        root.addWidget(header)

        # One short line; the rest of what the paragraph said is behind "?".
        root.addWidget(short_note(
            "Runs one pass of this machine's watcher on everything waiting here, "
            "then stops.", RUN_PIPELINE_INTRO, "Run the pipeline by hand"))

        self._status_label = QLabel("Status: unknown")
        self._status_label.setStyleSheet("font-weight: bold;")
        self._status_label.setWordWrap(True)
        root.addWidget(self._status_label)

        self._mode_label = QLabel("")
        self._mode_label.setStyleSheet("font-weight: bold;")
        self._mode_label.setWordWrap(True)
        root.addWidget(self._mode_label)

        # The role is this machine's configured one; _take_start_guards reads
        # the "Run as" box when there is one, and there is none on this tab.
        self._mode_select = None

        self.run_btn = QPushButton(RUN_PIPELINE_BUTTON_TEXT)
        self.run_btn.setStyleSheet("font-weight: bold; padding: 12px; font-size: 13px;")
        self.run_btn.setToolTip(
            "One pass of this machine's watcher (the same as Run Once on the "
            "Watcher Control tab and mousereach-watch --once).")
        # Through the one shared entry point, so the dashboard's button and
        # this one cannot drift apart (run_the_pipeline_now).
        self.run_btn.clicked.connect(lambda _checked=False: run_the_pipeline_now(widget=self))
        root.addWidget(self.run_btn)

        self._pause_reason_label = QLabel("")
        self._pause_reason_label.setWordWrap(True)
        self._pause_reason_label.setStyleSheet("color:#c80; font-weight:bold;")
        root.addWidget(self._pause_reason_label)

        # What the last pass did with the review queues: N taken back, M not
        # finished (the watcher's own line, pass_summary_line). WHY shown: a
        # pass takes back every finished review, and a person who pressed the
        # button has to see that it did, and how many still wait for them.
        self._pass_label = QLabel("")
        self._pass_label.setWordWrap(True)
        root.addWidget(self._pass_label)

        prio = QGroupBox("Do one animal's videos first")
        pl = QVBoxLayout(prio)
        pl.addWidget(short_note(
            "Type the animal (e.g. ABC0101) and press \"Put first\".",
            PRIORITY_INTRO, "Do one animal's videos first"))
        prow = QHBoxLayout()
        self.priority_edit = QLineEdit()
        self.priority_edit.setPlaceholderText("animal, e.g. ABC0101")
        prow.addWidget(self.priority_edit)
        self.priority_btn = QPushButton("Put first")
        self.priority_btn.clicked.connect(self._set_priority)
        prow.addWidget(self.priority_btn)
        self.priority_clear_btn = QPushButton("Back to normal order")
        self.priority_clear_btn.clicked.connect(self._clear_priority)
        prow.addWidget(self.priority_clear_btn)
        pl.addLayout(prow)
        self.priority_label = QLabel("")
        self.priority_label.setWordWrap(True)
        pl.addWidget(self.priority_label)
        root.addWidget(prio)

        # Chosen videos, through the same steps (module docstring).
        self.chosen_btn = QPushButton(RUN_CHOSEN_BUTTON_TEXT)
        self.chosen_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self.chosen_btn.setToolTip(
            "Pick one or more video files; each is run now through the watcher's own "
            "steps (the same as mousereach-run-videos).")
        self.chosen_btn.clicked.connect(self._pick_and_run_chosen)
        chosen_row = QHBoxLayout()
        chosen_row.addWidget(self.chosen_btn, 1)
        # mousereach-run-videos --lanes (watcher/run_one.py).
        from mousereach.config import MAX_PIPELINE_LANES
        from mousereach.watcher.run_one import lanes_setting
        self.lanes_box = QSpinBox()
        self.lanes_box.setRange(1, MAX_PIPELINE_LANES)
        self.lanes_box.setValue(lanes_setting())
        self.lanes_box.setPrefix("At once: ")
        self.lanes_box.setToolTip(
            "How many of the chosen videos are run at the same time (pipeline lanes). "
            "1 = one after another. Starts at the watcher.pipeline_lanes setting.")
        chosen_row.addWidget(self.lanes_box)
        root.addLayout(chosen_row)
        self._chosen_log = QTextEdit()
        self._chosen_log.setReadOnly(True)
        self._chosen_log.setMaximumHeight(140)
        self._chosen_log.setPlaceholderText("What happened to each chosen video appears here.")
        root.addWidget(self._chosen_log)
        self._chosen_thread = None
        self._chosen_relay = _ChosenRelay()
        self._chosen_relay.line.connect(self._chosen_log.append)
        self._chosen_relay.done.connect(self._chosen_finished)

        # Triage videos, run again from segmentation (module docstring of
        # watcher/rerun_from_segmentation.py: one function, this button and the command).
        self.rerun_btn = QPushButton(RERUN_BUTTON_TEXT)
        self.rerun_btn.setStyleSheet("padding: 8px;")
        self.rerun_btn.setToolTip(RERUN_NOTE)
        self.rerun_btn.clicked.connect(self._pick_and_rerun)
        root.addWidget(self.rerun_btn)

        self.convert_btn = QPushButton(CONVERT_BUTTON_TEXT)
        self.convert_btn.setStyleSheet("padding: 8px;")
        self.convert_btn.setToolTip(CONVERT_NOTE)
        self.convert_btn.clicked.connect(self._pick_and_convert)
        root.addWidget(self.convert_btn)
        root.addWidget(short_note(
            "Takes videos waiting in the triage queue back and runs them again "
            "from the segmentation step.", RERUN_NOTE, RERUN_BUTTON_TEXT))

        root.addWidget(short_note(
            "\"Run the pipeline now\" runs everything waiting; \"Run chosen "
            "videos...\" runs the files you pick.", SELECTION_NOTE,
            "Which button to use"))

        stats = QGroupBox("Videos on this machine, by state")
        sl = QVBoxLayout(stats)
        self._totals_label = QLabel("")
        self._totals_label.setWordWrap(True)
        sl.addWidget(self._totals_label)
        self._state_table = QTableWidget(0, 2)
        self._state_table.setHorizontalHeaderLabels(["State", "Videos"])
        self._state_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._state_table.verticalHeader().setVisible(False)
        sl.addWidget(self._state_table)
        sl.addWidget(QLabel("Recent steps:"))
        self._activity = QTextEdit()
        self._activity.setReadOnly(True)
        sl.addWidget(self._activity)
        root.addWidget(stats)

        more = QLabel(
            "Start or stop the automatic watcher, pause it, or change its "
            "settings on the Watcher Control tab. Held videos are reviewed from "
            "the Review Queues tab.")
        more.setWordWrap(True)
        more.setStyleSheet("color: #888;")
        root.addWidget(more)
        root.addStretch()

    # ------------------------------------------------------ chosen videos
    def _pick_and_run_chosen(self):
        from qtpy.QtWidgets import QFileDialog
        start = ""
        try:
            from mousereach.config import Paths
            start = str(Paths.NAS_ROOT or "")
        except Exception:
            pass
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose videos to run", start, "Videos (*.mp4 *.avi *.mkv)")
        if files:
            self.run_chosen(files)

    def run_chosen(self, files) -> None:
        """Run ``files`` on a background thread (watcher/run_one.py:
        run_chosen_videos); each line of what happens is shown on the tab."""
        if self._chosen_thread is not None and self._chosen_thread.is_alive():
            self._chosen_log.append("A run of chosen videos is still going; wait for it.")
            return
        relay = self._chosen_relay
        lanes = self.lanes_box.value()      # read here: the thread touches no widget

        def _work():
            from mousereach.watcher.run_one import run_chosen_videos
            try:
                results = run_chosen_videos(
                    list(files), lanes=lanes, progress=lambda st, msg: relay.line.emit(f"  {st}: {msg}"))
                for r in results:
                    relay.line.emit(chosen_summary_line(r))
            except Exception as e:
                relay.line.emit(f"[FAIL] {e}")
            relay.done.emit()

        self._chosen_log.append(f"Running {len(files)} chosen file(s)...")
        self.chosen_btn.setEnabled(False)
        self._chosen_thread = BusyThread(target=_work, daemon=True,
                                         name="run-chosen-videos",
                                         reason="running chosen videos")
        self._chosen_thread.start()

    def _pick_and_rerun(self):
        """Ask which triage videos (a project, or a list file), say how many, then re-run them."""
        from qtpy.QtWidgets import QFileDialog, QInputDialog
        from mousereach.watcher import rerun_from_segmentation as rr
        project, ok = QInputDialog.getText(
            self, RERUN_BUTTON_TEXT,
            "Project (every triage video of that project). Leave empty to choose a list file of video names instead:")
        if not ok:
            return
        by_project = bool(project.strip())
        try:
            if by_project:
                ids = rr.triage_videos(project.strip())
                what = "project %s" % project.strip()
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Choose a list of video names", "", "Text files (*.txt *.csv);;All files (*)")
                if not path:
                    return
                ids = rr.read_list_file(path)
                what = "the list %s" % path
        except Exception as e:
            self._chosen_log.append("[NOT DONE] could not read the choice: %s" % e)
            return
        if not ids:
            self._chosen_log.append("[NOT DONE] no triage video found for %s." % what)
            return
        if not confirm_rerun(self, len(ids), what, by_project):
            return
        self.rerun(ids)

    def _pick_and_convert(self):
        """Ask which videos (names, a list file, or all), show what would change, then convert after a question."""
        from qtpy.QtWidgets import QFileDialog, QInputDialog
        from mousereach.watcher.rerun_from_segmentation import read_list_file
        names, ok = QInputDialog.getText(
            self, CONVERT_BUTTON_TEXT,
            "Video names (separated by spaces), or ALL for every video with old checker answers. "
            "Leave empty to choose a list file instead:")
        if not ok:
            return
        try:
            if names.strip().upper() == "ALL":
                ids = None
            elif names.strip():
                ids = names.replace(",", " ").split()
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Choose a list of video names", "", "Text files (*.txt *.csv);;All files (*)")
                if not path:
                    return
                ids = read_list_file(path)
        except Exception as e:
            self._chosen_log.append("[NOT DONE] could not read the choice: %s" % e)
            return
        self.convert_checker_answers(ids, dry_run=True)

    def convert_checker_answers(self, ids, dry_run: bool) -> None:
        """checker_answers/convert.convert (the command's function) on a background thread; ``ids`` None: every video that needs it.
        After a preview that found something to convert, ask and then convert."""
        if self._chosen_thread is not None and self._chosen_thread.is_alive():
            self._chosen_log.append("A run of chosen videos is still going; wait for it.")
            return
        relay = self._chosen_relay
        self._convert_next = None

        def _work():
            from mousereach.checker_answers import convert as conv
            try:
                chosen = conv.find_videos() if ids is None else list(ids)
                res = conv.convert(chosen, dry_run=dry_run, progress=relay.line.emit)
                for line in res["lines"]:
                    relay.line.emit(line)
                n = sum(len(r["converted"]) for r in res["records"])
                if dry_run and n:
                    self._convert_next = (chosen, n)
            except Exception as e:
                relay.line.emit(f"[FAIL] {e}")
            relay.done.emit()

        self._chosen_log.append("Looking at what would change..." if dry_run else "Converting...")
        self.chosen_btn.setEnabled(False)
        self.rerun_btn.setEnabled(False)
        self.convert_btn.setEnabled(False)
        self._chosen_thread = BusyThread(target=_work, daemon=True,
                                         name="convert-checker-answers",
                                         reason="converting checker answers")
        self._chosen_thread.start()

    def _confirm_convert(self):
        from qtpy.QtWidgets import QMessageBox
        if not self._convert_next:
            return
        chosen, n = self._convert_next
        self._convert_next = None
        answer = QMessageBox.question(
            self, CONVERT_BUTTON_TEXT, "%d segment(s) would be converted. Convert them now?" % n,
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer == QMessageBox.Yes:
            self.convert_checker_answers(chosen, dry_run=False)

    def rerun(self, ids) -> None:
        """Re-run ``ids`` from segmentation on a background thread (watcher/rerun_from_segmentation.py:
        rerun_from_segmentation, the function the command calls); each result is shown on the tab."""
        if self._chosen_thread is not None and self._chosen_thread.is_alive():
            self._chosen_log.append("A run of chosen videos is still going; wait for it.")
            return
        relay = self._chosen_relay

        def _work():
            from mousereach.watcher.rerun_from_segmentation import rerun_from_segmentation, summary_line
            try:
                for rec in rerun_from_segmentation(
                        list(ids), progress=lambda st, msg: relay.line.emit(f"  {st}: {msg}")):
                    relay.line.emit(summary_line(rec))
            except Exception as e:
                relay.line.emit(f"[FAIL] {e}")
            relay.done.emit()

        self._chosen_log.append(f"Re-running {len(ids)} triage video(s) from segmentation...")
        self.chosen_btn.setEnabled(False)
        self.rerun_btn.setEnabled(False)
        self._chosen_thread = BusyThread(target=_work, daemon=True, name="rerun-from-segmentation",
                                          reason="re-running videos from segmentation")
        self._chosen_thread.start()

    def _chosen_finished(self):
        self.rerun_btn.setEnabled(True)
        self.chosen_btn.setEnabled(True)
        self.convert_btn.setEnabled(True)
        self._chosen_log.append("Done.")
        if getattr(self, "_convert_next", None):
            from qtpy.QtCore import QTimer
            QTimer.singleShot(0, self._confirm_convert)
        try:
            self._refresh()
        except Exception:
            pass

    def _show_priority(self):
        """Say which animal goes first now, if any."""
        try:
            from mousereach.watcher.priority_animal import current_priority
            data = current_priority()
        except Exception as e:
            self.priority_label.setText(f"Could not read the priority animal: {e}")
            return
        if data:
            self.priority_label.setText(
                f"First now: {data['animal_id']} (set {data.get('set_at', '?')}).")
        else:
            self.priority_label.setText("No animal is first: normal order.")

    def _set_priority(self):
        from mousereach.watcher.priority_animal import set_priority_animal
        try:
            animal = set_priority_animal(self.priority_edit.text())
        except Exception as e:
            self.priority_label.setText(f"Not set: {e}")
            return
        self.priority_label.setText(
            f"First now: {animal}. Press \"{RUN_PIPELINE_BUTTON_TEXT}\".")

    def _clear_priority(self):
        from mousereach.watcher.priority_animal import clear_priority
        try:
            clear_priority()
        except Exception as e:
            self.priority_label.setText(f"Could not clear it: {e}")
            return
        self._show_priority()

    def _refresh(self):
        """The Watcher Control panel's refresh, for this tab's fewer controls."""
        cfg = None
        try:
            from mousereach.config import WatcherConfig, Paths
            cfg = WatcherConfig.load()
            # The file the watcher and every tool use (watcher/db_location),
            # or why this login cannot name it.
            from mousereach.watcher.db_location import resolve_watcher_db_path
            try:
                db_path = resolve_watcher_db_path()
            except Exception as e:
                db_path = f"NOT NAMED -- {e}"
            self._mode_label.setText(
                f"{role_explanation(cfg.mode, getattr(cfg, 'also_process', False))}"
                f"   (role: {cfg.mode}   |   db: {db_path})")
        except Exception as e:
            self._mode_label.setText(
                f"Not configured ({e}). Use the Setup tab, then come back.")

        panel_running = self._is_running()
        external_pid = None if panel_running else self._external_watcher_pid()
        reason = self._current_pause_reason(cfg)
        txt, color = status_headline(panel_running, external_pid, reason, self._run_error)
        if panel_running:
            txt = "Status: a pass is running"
        self._status_label.setText(txt)
        self._status_label.setStyleSheet(f"font-weight:bold; color:{color};")
        self.run_btn.setEnabled(run_pipeline_allowed(panel_running, external_pid))
        self._pause_reason_label.setText(f"Paused: {reason}" if reason else "")
        self._pass_label.setText(getattr(self, "_pass_line", None) or "")
        self._show_priority()
        self._refresh_stats()


__all__ = ["UnifiedPipelineWidget", "run_the_pipeline_now", "run_pipeline_widget",
           "run_pipeline_allowed", "live_run_pipeline_widget", "RUN_PIPELINE_INTRO", "RUN_PIPELINE_BUTTON_TEXT",
           "RUN_CHOSEN_BUTTON_TEXT", "RERUN_BUTTON_TEXT", "RERUN_NOTE", "CONVERT_BUTTON_TEXT", "CONVERT_NOTE", "SELECTION_NOTE", "PRIORITY_INTRO",
           "role_explanation", "chosen_summary_line", "rerun_confirmation", "confirm_rerun"]


def main():
    """Open the tab on its own in a napari window."""
    import napari
    viewer = napari.Viewer(title="MouseReach - Run Pipeline")
    viewer.window.add_dock_widget(UnifiedPipelineWidget(viewer), name="Run Pipeline",
                                  area="right")
    from mousereach.ui.idle_guard import run_app
    run_app("Run Pipeline")


if __name__ == "__main__":
    main()

"""Review Queues launcher tab -- clear the Triage and Re-segmentation folders.

"The GUI is god": an operator clears the pipeline's two human-review queues by
clicking, without a terminal. This tab shows how many videos are waiting in each
queue and opens the right review tool for each:

  * Triage queue (Paths.TRIAGE_REVIEW) -- per-element "which reach / what
    outcome" questions; opens the causal review tool in TRIAGED-ONLY mode.
  * Re-segmentation queue (Paths.DEEP_REVIEW) -- segmentation-failed or escalated
    videos; opens the causal review tool in DEEP-REVIEW mode (full-segment walk +
    a CLEAR button that writes {stem}_deep_review_cleared.json so the watcher
    re-injects the video just after segmentation).

A third panel, 'Folders left for a person', lists every folder in either
queue that is NOT a video's live bundle but holds something a person did with
no current copy anywhere else (a leftover kept for a person, watcher/
review_routing.clear_leftover), and every route refused because of a queue
folder, each with its reason and what can be done about it from here.

Each queue opens in ITS OWN napari viewer window. The causal review widget owns
the viewer's single playhead, layers, and single-key shortcuts, so two of them
cannot share one viewer -- a separate window per queue avoids the collision.

ASCII-only console output (Windows cp1252). Qt text may use Unicode.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QGroupBox,
    QMessageBox, QDialog, QDialogButtonBox, QListWidget, QListWidgetItem
)
# WrapLabel and FitCombo stand in for QLabel and QComboBox so this panel's text wraps
# and its drop-downs do not widen it (ui/panel_fit.py).
from mousereach.ui.panel_fit import WrapLabel as QLabel, FitCombo as QComboBox
from mousereach.ui.panel_fit import short_note
from mousereach.ui.panel_fit import group_note as _group_note
from qtpy.QtCore import Qt, QObject, QTimer, Signal

from napari.utils.notifications import show_info, show_error

# How a finished video gets back into the pipeline, worded once for every
# tool (review/after_release.py says why).
from mousereach.review.after_release import TAKEN_BACK_HOW

logger = logging.getLogger(__name__)


class _CountsRelay(QObject):
    """Carries the finished counts from the reading thread to the screen."""
    done = Signal(object)


class HeldReleaseDialog(QDialog):
    """Choose which held-back videos to release, each shown with the reason it
    was sent to the queue. Nothing is ticked to start with: a held video is
    only released when a person picks it after seeing why it is there."""

    def __init__(self, items, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Release held videos")
        self.resize(560, 360)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Their cuts are set, but each was sent here for the reason shown, "
            "with pellets still open. Tick only those whose reason is dealt "
            "with: releasing is the same as 'Clear -> re-enter pipeline'."))
        self.list = QListWidget()
        self.list.setWordWrap(True)
        for stem, why in items:
            it = QListWidgetItem("%s: %s" % (stem, why))
            it.setData(Qt.UserRole, stem)
            it.setToolTip(why)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.list.addItem(it)
        lay.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        every = buttons.addButton("Tick all", QDialogButtonBox.ActionRole)
        every.clicked.connect(lambda _=False: self.tick_all())
        go = buttons.addButton("Release ticked", QDialogButtonBox.AcceptRole)
        go.setDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def tick_all(self):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked)

    def chosen(self) -> list:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]


class ReviewQueuesWidget(QWidget):
    """Launcher tab to open + clear the Triage / Re-segmentation queues."""

    def __init__(self, napari_viewer=None):
        super().__init__()
        self.viewer = napari_viewer
        self._open_windows: List = []   # keep refs so viewers are not GC'd
        self._counting = False
        self._count_again = False
        self._relay = _CountsRelay()
        self._relay.done.connect(self._show_counts)
        self._build_ui()
        QTimer.singleShot(150, self._refresh_counts)

    QUICK_GUIDE = """
The pipeline holds videos it cannot finish on its own in two queues; this
tab is where a person clears them. Counts refresh on open and via the
Refresh button.

A video you finish here goes back into the pipeline at the next pass: by
itself within about 2 minutes when the automatic watcher runs; otherwise
press "Run the pipeline now" on the Run Pipeline tab (every finished video),
or "Run chosen videos..." there (just the one you pick).

* Open Triage Review -- per-segment questions (which reach, what outcome,
  bench-sheet disagreements). Resolving every flagged segment finishes the
  video; it goes back at the next pass (above).
* Save answers from a table... -- the same save as Open Triage Review, for
  many videos at once: choose the CSV table (video, segment, outcome, reach),
  check it (nothing is written), then save the ticked videos.
* Open Re-segmentation Review -- full-video walk for videos held for their
  cuts; its "Clear -> re-enter pipeline" button releases one, once its cuts
  were saved in Re-segmentation since it arrived.
* Open Re-segmentation -- fix WHERE the segment cuts are, guided
  segment-by-segment. Use for boundary/numbering problems. Saving now
  releases the video by itself IF it was routed here for segmentation;
  otherwise the status bar says why it stays.
* Save cuts from a table... -- the same save as Open Re-segmentation, for
  many videos at once: choose the CSV table of boundary frames, check it
  (nothing is written), then save the ticked videos.
* Release finished videos -- one button that removes every FINISHED
  video from the re-segmentation queue and sends it back through the
  pipeline: a video whose cuts were set or confirmed since it arrived AND
  whose every pellet is answered (whoever cut it), or one whose cuts were
  fixed after it was sent for its cuts. A video with open pellets that was
  sent for another reason is not touched; Re-segmentation Review shows its
  open pellets. When you confirm, the queue is checked again: a video that
  left the queue, was sent back or was released by someone else since the
  list was made is skipped, and the message says how many.

* Folders left for a person -- a folder in a queue that is not a video's
  live bundle but holds a person's work with no copy anywhere else (an
  older review, ground truth, checked results). The machine never deletes
  those. "Show and resolve..." lists each one with why it was left; look at
  it, and when nothing in it is needed press "Nothing in it is needed:
  delete this folder". A route refused because the queue holds the video's
  live bundle is listed there too: finish that bundle's review.

Each tool opens in its own window and has its own ? guide.
"""

    def _build_ui(self):
        root = QVBoxLayout(self)

        head = QHBoxLayout()
        head.addStretch()
        try:
            from mousereach.review.help_button import attach_help
            attach_help(head, "Review Queues", self.QUICK_GUIDE, self)
        except Exception:
            pass
        root.addLayout(head)

        root.addWidget(short_note(
            "Clear the pipeline's human-review queues. Each opens in its own window.",
            "Clear the pipeline's human-review queues. Each opens in its own "
            "window. Resolving a triage video (or clearing a re-segmentation video) "
            "finishes it. " + TAKEN_BACK_HOW,
            "Review Queues"))

        # --- Triage ---
        # A group title cannot wrap, so the part in brackets is a wrapped line
        # inside the group (ui/panel_fit.py).
        tri = QGroupBox("Triage queue")
        tl = QVBoxLayout(tri)
        tl.addWidget(_group_note("(per-element questions)"))
        self._triage_count = QLabel("(counting...)")
        self._triage_count.setStyleSheet("font-weight:bold;")
        tl.addWidget(self._triage_count)
        tbtn = QPushButton("Open Triage Review")
        tbtn.setStyleSheet("background:#16405a; color:white; font-weight:bold;")
        tbtn.clicked.connect(self._open_triage)
        tl.addWidget(tbtn)
        abtn = QPushButton("Save answers from a table...")
        abtn.setToolTip(
            "Save the triage answers of many videos from a CSV table, checked "
            "first, through the same save as Triage Review.")
        abtn.clicked.connect(self._save_triage_table)
        tl.addWidget(abtn)
        root.addWidget(tri)

        # --- Deep review ---
        deep = QGroupBox("Re-segmentation queue")
        dl = QVBoxLayout(deep)
        dl.addWidget(_group_note("(bad cuts / escalated)"))
        self._deep_count = QLabel("(counting...)")
        self._deep_count.setStyleSheet("font-weight:bold;")
        dl.addWidget(self._deep_count)
        dbtn = QPushButton("Open Re-segmentation Review")
        dbtn.setStyleSheet("background:#3a5a16; color:white; font-weight:bold;")
        dbtn.clicked.connect(self._open_deep)
        dl.addWidget(dbtn)
        sbtn = QPushButton("Open Re-segmentation")
        sbtn.setStyleSheet("background:#5a3a16; color:white; font-weight:bold;")
        sbtn.setToolTip(
            "Fix segment boundaries by hand for re-segmentation videos whose "
            "problem is the segmentation (segmenter needs_human, "
            "reviewer-declared mislabels, triage escalations). Saving stamps "
            "the cuts as human-made so the pipeline keeps them on re-run."
        )
        sbtn.clicked.connect(self._open_reseg)
        dl.addWidget(sbtn)
        cbtn = QPushButton("Save cuts from a table...")
        cbtn.setToolTip(
            "Save the boundary frames of many re-segmentation videos from a CSV "
            "table, checked first, through the same save as Re-segmentation.")
        cbtn.clicked.connect(self._save_cuts_table)
        dl.addWidget(cbtn)

        # Release panel. The target user has no computing background -- the
        # GUI is the product, and a button's label must state its effect
        # outright: this one releases finished videos out of this queue and
        # back into the pipeline, and says so.
        self._release_info = QLabel("")
        self._release_info.setWordWrap(True)
        self._release_info.setStyleSheet("color:#888;")
        dl.addWidget(self._release_info)
        # The caption is short (a button cannot wrap); what it does is said in
        # full in the line above it and in the tooltip.
        dl.addWidget(_group_note(
            "Release finished videos: sends them back into the pipeline."))
        self._release_btn = QPushButton("Release finished videos")
        self._release_btn.setStyleSheet("background:#0f5a2e; color:white; font-weight:bold;")
        self._release_btn.setToolTip(
            "Removes every FINISHED video from this queue and sends it back "
            "through the pipeline: reviews with every segment answered, and "
            "hand-fixed segmentations on videos that were routed here FOR a "
            "segmentation problem. They are picked up at the next pass (by itself "
            "within about two minutes when the automatic watcher runs; otherwise "
            "press 'Run the pipeline now' on the Run Pipeline tab) and re-run from "
            "the reach stage on the existing pose; "
            "hand-set cuts are preserved. Videos held for other reasons (a QC "
            "hold, no routing reason recorded) are NOT touched by this button "
            "-- use 'Release held videos...' or, in Re-segmentation Review, "
            "'Clear -> re-enter pipeline' once their real concern is addressed.")
        self._release_btn.setEnabled(False)
        self._release_btn.clicked.connect(self._release_finished_clicked)
        dl.addWidget(self._release_btn)
        self._held_btn = QPushButton("Release held videos...")
        self._held_btn.setToolTip(
            "Videos whose cuts are set but which were sent here for another "
            "reason: shows each reason, and releases the ones you tick.")
        self._held_btn.setEnabled(False)
        self._held_btn.clicked.connect(self._release_held_clicked)
        dl.addWidget(self._held_btn)
        root.addWidget(deep)

        # --- Folders left for a person ---
        left = QGroupBox("Folders left for a person")
        ll = QVBoxLayout(left)
        ll.addWidget(_group_note("(not a live bundle; a person's work inside)"))
        self._left_count = QLabel("(counting...)")
        self._left_count.setWordWrap(True)
        ll.addWidget(self._left_count)
        self._left_btn = QPushButton("Show and resolve...")
        self._left_btn.setToolTip(
            "Lists every folder in the queues that is not a video's live bundle but "
            "holds a person's work with no copy anywhere else, every route "
            "refused because of a queue folder, and every finished video that "
            "could not be taken back, with why and what you can do.")
        self._left_btn.clicked.connect(self._open_left_for_a_person)
        ll.addWidget(self._left_btn)
        root.addWidget(left)

        rbtn = QPushButton("Refresh counts")
        rbtn.clicked.connect(self._refresh_counts)
        root.addWidget(rbtn)
        root.addStretch()

    # ------------------------------------------------------------- counts
    def _count(self, queue_root: Optional[Path]) -> int:
        if not queue_root:
            return -1  # not configured (NAS root unset)
        root = Path(queue_root)
        if not root.exists():
            return 0   # configured but empty -- the folder is created on first routing
        try:
            from mousereach.review.causal_review_io import bundle_manifest_path
            n = 0
            # A triage copy of a video in deep review is not counted: deep
            # review supersedes triage (watcher/review_routing.py).
            from mousereach.config import Paths
            from mousereach.watcher.review_routing import deep_review_stems
            triage = getattr(Paths, "TRIAGE_REVIEW", None)
            deep = (deep_review_stems() if triage and root == Path(triage)
                    else set())
            for d in root.iterdir():
                if (d.is_dir() and d.name not in deep
                        and bundle_manifest_path(d).exists()):
                    n += 1
            return n
        except Exception as e:
            logger.debug(f"queue count failed: {e}")
            self._count_error = str(e)
            return -2

    def _refresh_counts(self):
        """Count the queues. The counting reads every bundle folder of the
        queues over the network, which on a large queue takes long enough to
        freeze the window, so it runs on a thread and the numbers are put on the
        screen when it is done. A second request while one is running makes one
        more pass after it, so the numbers shown are never older than the
        request."""
        if self._counting:
            self._count_again = True
            return
        self._counting = True

        def job():
            try:
                data = self._read_counts()
            except Exception as e:           # reported on the screen, not lost
                logger.exception("queue counting failed")
                data = {"error": str(e)}
            self._relay.done.emit(data)

        # A count in progress is the tool at work, not an idle tool
        # (ui/idle_guard.py): a person waiting for the numbers is not closed out.
        from mousereach.ui.idle_guard import BusyThread
        BusyThread(target=job, daemon=True, name="review-queue-counts",
                   reason="counting the review queues").start()

    def _read_counts(self) -> dict:
        """Everything the tab shows about the queues, read from the folders.
        Touches no widget, so it can run on a thread."""
        from mousereach.config import Paths
        data = {"counts": []}
        for root, name in (
            (getattr(Paths, "TRIAGE_REVIEW", None), "Triage"),
            (getattr(Paths, "DEEP_REVIEW", None), "Re-segmentation"),
        ):
            data["counts"].append((name, self._count(root)))
        try:
            from mousereach.review.release_cli import classify_queue
            data["release"] = classify_queue(getattr(Paths, "DEEP_REVIEW", None))
        except Exception as e:
            data["release_error"] = str(e)
        data["left"] = len(self._left_items())
        return data

    def _show_counts(self, data):
        """Put the counts read by _read_counts on the screen."""
        self._counting = False
        if "error" in data:
            # Say so on each line, short; the reason is the tooltip.
            for lbl in (self._triage_count, self._deep_count, self._left_count):
                lbl.setText("count failed")
                lbl.setToolTip(data["error"])
        else:
            for lbl in (self._triage_count, self._deep_count, self._left_count):
                lbl.setToolTip("")
            labels = {"Triage": self._triage_count, "Re-segmentation": self._deep_count}
            for name, n in data["counts"]:
                if n == -2:
                    labels[name].setText(f"{name}: count failed")
                    labels[name].setToolTip(getattr(self, "_count_error", ""))
                elif n < 0:
                    labels[name].setText(f"{name}: (queue not configured -- NAS root unset)")
                else:
                    labels[name].setText(f"{name}: {n} video(s) waiting")
            self._show_release_info(data.get("release"), data.get("release_error"))
            n_left = data["left"]
            self._left_count.setText(
                f"{n_left} folder(s) or refused move(s) need a person" if n_left
                else "Nothing left for a person.")
        if self._count_again:
            self._count_again = False
            self._refresh_counts()

    @staticmethod
    def _left_items() -> list:
        """The rows of 'Folders left for a person': every leftover in the
        queues (read from the folders, review_routing.leftover_folders), and
        every route refused because of a queue folder or finished video that
        could not be taken back, not already listed (from the machines' lists,
        watcher/attention.read_items)."""
        items = []
        try:
            from mousereach.watcher.review_routing import leftover_folders
            items = leftover_folders()
        except Exception as e:
            logger.warning(f"could not list the leftover queue folders: {e}")
        try:
            from mousereach.config import Paths
            from mousereach.watcher.attention import read_items
            nas = getattr(Paths, "NAS_ROOT", None)
            seen = {i["folder"] for i in items}
            for i in (read_items(nas) if nas else []):
                if (i.get("kind") in ("queue_folder_in_the_way",
                                      "return_blocked",
                                      "triage_ground_truth_not_counted")
                        and i.get("folder") not in seen
                        and Path(str(i.get("folder") or "")).is_dir()):
                    items.append(i)
                    seen.add(i.get("folder"))
        except Exception as e:
            logger.warning(f"could not read the refused routes: {e}")
        return items

    def _open_left_for_a_person(self):
        """The same Resolve window the Pipeline Dashboard uses, over the rows
        of 'Folders left for a person'."""
        from mousereach.dashboard.attention_dialog import AttentionResolveDialog
        AttentionResolveDialog(self._left_items(), self,
                               on_change=self._left_items).exec_()
        self._refresh_counts()

    def _show_release_info(self, classified, error):
        """Populate the release panel: how many videos this button would
        release, and how many it deliberately will not (with why)."""
        if classified is None:
            self._release_info.setText(f"(release check failed: {error})")
            self._release_btn.setEnabled(False)
            self._held_btn.setEnabled(False)
            return
        self._release_cls = classified
        c = self._release_cls
        n = len(c["complete"]) + len(c["fixed_release"])
        held = len(c["fixed_held"])
        self._held_btn.setEnabled(bool(held))
        pw = len(c["partial_walk"])
        bits = []
        if n:
            bits.append(f"{n} finished and releasable "
                        f"({len(c['complete'])} fully answered, "
                        f"{len(c['fixed_release'])} segmentation fixed by hand)")
        else:
            bits.append("nothing finished to release")
        if held:
            bits.append(f"{held} held back -- routed for something a cut-fix "
                        f"does not address; see why and release them with "
                        f"'Release held videos...'")
        if pw:
            bits.append(f"{pw} answered for every triaged segment -- open "
                        f"Re-segmentation Review to judge and Clear them")
        if c["already"]:
            bits.append(f"{len(c['already'])} already released, waiting for the "
                        f"next pass (by itself within ~2 min when the automatic "
                        f"watcher runs; otherwise press 'Run the pipeline now' on "
                        f"the Run Pipeline tab)")
        if c.get("not_resegmented"):
            bits.append(f"{len(c['not_resegmented'])} not re-segmented since they "
                        f"arrived -- they stay until someone sets or confirms "
                        f"every cut in the segmentation fixer")
        self._release_info.setText("; ".join(bits) + ".")
        if n:
            self._release_btn.setText(f"Release {n} finished video(s)")
            self._release_btn.setEnabled(True)
        else:
            self._release_btn.setText("Release finished videos (none right now)")
            self._release_btn.setEnabled(False)

    def _release_finished_clicked(self):
        """Confirm, then write the release marker for every finished video.
        Never touches held-back or partial bundles."""
        from mousereach.config import Paths
        queue = getattr(Paths, "DEEP_REVIEW", None)
        c = getattr(self, "_release_cls", None)
        if not queue or not c:
            show_error("Release: queue not available.")
            return
        n = len(c["complete"]) + len(c["fixed_release"])
        if not n:
            show_info("Nothing finished to release.")
            return
        held = len(c["fixed_held"])
        msg = (f"Release {n} finished video(s) OUT of the re-segmentation queue "
               f"and back into the pipeline?\n\n"
               f"  {len(c['complete'])} with every segment answered\n"
               f"  {len(c['fixed_release'])} with segmentation fixed by hand "
               f"(routed here for segmentation)\n\n"
               f"They re-enter at the next pass (by itself within ~2 minutes "
               f"when the automatic watcher runs; otherwise press 'Run the "
               f"pipeline now' on the Run Pipeline tab); hand-set cuts are "
               f"preserved.")
        if held:
            msg += (f"\n\n{held} video(s) will NOT be touched (routed for "
                    f"something a cut-fix does not address) -- they stay in "
                    f"the queue until released with 'Release held videos...' "
                    f"or cleared inside Re-segmentation Review.")
        if QMessageBox.question(
                self, "Release finished videos?", msg,
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            from mousereach.review.release_cli import release_finished
            # release_finished classifies the queue again and releases only
            # what is still finished: the list shown above can be minutes old.
            done, failures = release_finished(Path(queue), c)
            skipped = n - done - len(failures)
            note = (f" {skipped} were not released: since this list was made "
                    f"they left the queue, were released by someone else, or "
                    f"are no longer finished." if skipped > 0 else "")
            if failures:
                show_error(f"Released {done}; {len(failures)} failed -- "
                           f"first: {failures[0]}.{note}")
            else:
                from mousereach.review.after_release import NEXT_STEP
                show_info(f"Released {done} video(s). {NEXT_STEP}{note}")
        except Exception as e:
            show_error(f"Release failed: {e}")
        self._refresh_counts()

    def _release_held_clicked(self):
        """Release the held-back videos the person ticks, having seen why each
        is there. Same function as the command (release_cli)."""
        from mousereach.config import Paths
        queue = getattr(Paths, "DEEP_REVIEW", None)
        c = getattr(self, "_release_cls", None)
        if not queue or not c or not c["fixed_held"]:
            show_info("No held videos to release.")
            return
        try:
            from mousereach.review.release_cli import (describe_routing_reason,
                                                       release_finished)
            items = [(s, describe_routing_reason(Path(queue) / s, s) or r)
                     for s, r in c["fixed_held"]]
            dlg = HeldReleaseDialog(items, self)
            if dlg.exec_() != QDialog.Accepted:
                return
            chosen = dlg.chosen()
            if not chosen:
                show_info("No video was ticked; nothing was released.")
                return
            done, failures = release_finished(Path(queue), c, only=set(), held=chosen)
            skipped = len(chosen) - done - len(failures)
            note = (f" {skipped} were not released: since this list was made "
                    f"they left the queue, were released by someone else, or "
                    f"were sent back." if skipped > 0 else "")
            if failures:
                show_error(f"Released {done}; {len(failures)} not released -- "
                           f"first: {failures[0]}.{note}")
            else:
                from mousereach.review.after_release import NEXT_STEP
                show_info(f"Released {done} video(s). {NEXT_STEP}{note}")
        except Exception as e:
            show_error(f"Release failed: {e}")
        self._refresh_counts()

    # -------------------------------------------------------------- open
    def _open_triage(self):
        from mousereach.config import Paths
        self._open_queue(getattr(Paths, "TRIAGE_REVIEW", None),
                         triage_only=True, deep_review=False, title="Triage Review")

    def _open_deep(self):
        from mousereach.config import Paths
        self._open_queue(getattr(Paths, "DEEP_REVIEW", None),
                         triage_only=False, deep_review=True,
                         title="Re-segmentation Review")

    def _open_reseg(self):
        """Open the fix-segmentation tool over the re-segmentation queue in its own
        window -- manual boundary cuts for videos whose problem is the
        segmentation itself."""
        from mousereach.config import Paths
        queue_root = getattr(Paths, "DEEP_REVIEW", None)
        if not queue_root or not Path(queue_root).exists():
            show_error(f"Re-segmentation: queue folder not found ({queue_root}).")
            return
        try:
            import napari
            from mousereach.review.fix_segmentation_widget import FixSegmentationWidget
            v = napari.Viewer(title="Re-segmentation")
            from mousereach.review.small_screen import fit_review_window
            w = FixSegmentationWidget(v, Path(queue_root))
            dock = v.window.add_dock_widget(w, name="Re-segmentation", area="right")
            fit_review_window(v, w, dock)   # fits a small screen
            self._open_windows.append((v, w))
            show_info("Opened Re-segmentation.")
        except Exception as e:
            show_error(f"Could not open Re-segmentation: {e}")
            logger.exception("open re-segmentation failed")
        self._refresh_counts()

    def _save_triage_table(self):
        from mousereach.review.save_from_table_dialog import triage_dialog
        triage_dialog(self, on_saved=self._refresh_counts).exec_()

    def _save_cuts_table(self):
        from mousereach.review.save_from_table_dialog import cuts_dialog
        cuts_dialog(self, on_saved=self._refresh_counts).exec_()

    def _open_queue(self, queue_root, triage_only, deep_review, title):
        if not queue_root or not Path(queue_root).exists():
            show_error(f"{title}: queue folder not found ({queue_root}).")
            return
        try:
            import napari
            from mousereach.review.causal_review_widget import CausalReviewWidget
            v = napari.Viewer(title=title)
            from mousereach.review.small_screen import fit_review_window
            w = CausalReviewWidget(v, triage_only=triage_only, deep_review=deep_review)
            dock = v.window.add_dock_widget(w, name=title, area="right")
            fit_review_window(v, w, dock)   # fits a small screen
            w.load_pending_queue(Path(queue_root))
            self._open_windows.append((v, w))
            show_info(f"Opened {title}.")
        except Exception as e:
            show_error(f"Could not open {title}: {e}")
            logger.exception("open review queue failed")
        self._refresh_counts()


def main():
    """Standalone launch of the Review Queues panel."""
    import napari
    viewer = napari.Viewer()
    viewer.window.add_dock_widget(ReviewQueuesWidget(viewer), name="Review Queues", area="right")
    from mousereach.ui.idle_guard import run_app
    run_app("Review Queues")


if __name__ == "__main__":
    main()

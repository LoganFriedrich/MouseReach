"""The "Wrong-size recordings" window: bring shrunk multi-animal recordings back
to the right size, one, some or all.

The window way of ``mousereach-fix-recording-size``: both call
watcher/recording_repair.repair_many. Nothing is changed until a person has
checked the rows, seen what would be done, and confirmed. Opened from the
cropping window and from the dashboard's "Resolve..." window.
"""
from __future__ import annotations

from pathlib import Path

from mousereach.ui.idle_guard import BusyThread
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QVBoxLayout,
)

from mousereach.watcher import recording_repair as repair

INTRO = (
    "A recording made shrunk, with black bars around the picture, is encoded again at "
    "the right size. The original is kept unchanged in Unanalyzed/"
    "Multi-Animal_Original_Size. Anything that cannot be told for sure is left alone. "
    "Single-animal videos already cut are not replaced: for those, use 'Redo a "
    "recording...' (Dashboard, Pipeline Overview tab) afterwards. 'Check' only looks; 'Bring to the right size' works on the ticked rows "
    "that passed the check and takes several minutes each.")


class ResizeDialog(QDialog):
    found = Signal(list)                 # recordings of the wrong size
    said = Signal(str)                   # status line
    done_one = Signal(str, object)       # name as listed, Result
    finished_work = Signal()

    def __init__(self, parent=None, recordings=(), on_change=None):
        super().__init__(parent)
        self.setWindowTitle("Wrong-size recordings")
        self.resize(900, 520)
        self._on_change = on_change
        self._results = {}               # full name -> Result of the last check
        self._worker = None

        layout = QVBoxLayout(self)
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        layout.addWidget(self.list)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        row = QHBoxLayout()
        layout.addLayout(row)
        self.find_btn = self._button(row, "Find all", self._find)
        self.add_btn = self._button(row, "Add files...", self._add_files)
        self.check_btn = self._button(row, "Check (changes nothing)", self._check)
        self.fix_btn = self._button(row, "Bring to the right size...", self._fix)
        self.close_btn = self._button(row, "Close", self.reject)

        self.found.connect(self._add)
        self.said.connect(self.status.setText)
        self.done_one.connect(self._show_result)
        self.finished_work.connect(self._idle)
        self._add(recordings)
        self._idle()

    def _button(self, row, text, slot):
        b = QPushButton(text)
        b.clicked.connect(lambda _=False: slot())
        row.addWidget(b)
        return b

    # ------------------------------------------------------------ the list

    def _add(self, names):
        listed = {self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())}
        for name in names:
            name = str(name)
            if name in listed:
                continue
            item = QListWidgetItem(Path(name).name)
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.list.addItem(item)

    def ticked(self):
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _add_files(self):
        from mousereach.config import Paths
        files, _ = QFileDialog.getOpenFileNames(
            self, "Choose recordings", str(Paths.MULTI_ANIMAL_SOURCE or ""),
            "Video Files (*.mkv *.mp4 *.avi)")
        self._add(files)

    def _show_result(self, name, result):
        self._results[name] = result
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.UserRole) == name:
                item.setText("%s\n    %s: %s" % (Path(name).name,
                                                result.outcome.replace("_", " "),
                                                result.message))

    # ------------------------------------------------------------ the work

    def _run(self, job):
        for b in (self.find_btn, self.add_btn, self.check_btn, self.fix_btn, self.close_btn):
            b.setEnabled(False)

        def work():
            try:
                job()
            except Exception as e:
                self.said.emit("It did not work: %s" % e)
            finally:
                self.finished_work.emit()

        self._worker = BusyThread(target=work, daemon=True)
        self._worker.start()

    def _idle(self):
        for b in (self.find_btn, self.add_btn, self.check_btn, self.close_btn):
            b.setEnabled(True)
        self.fix_btn.setEnabled(bool(self._repairable()))

    def _repairable(self):
        return [n for n in self.ticked()
                if getattr(self._results.get(n), "outcome", None) == repair.WOULD_REPAIR]

    def _find(self):
        def job():
            names = repair.wrong_size_recordings(self.said.emit)
            self.found.emit([str(n) for n in names])
            self.said.emit("%d recording(s) of the wrong size found" % len(names))
        self._run(job)

    def _check(self):
        names = self.ticked()

        def job():
            self.said.emit("Looking at %d recording(s)..." % len(names))
            repair.repair_many(names, dry_run=True,
                               report=lambda n, p, r: self.done_one.emit(n, r))
            self.said.emit("Checked. Nothing was changed.")
        self._run(job)

    def _fix(self):
        names = self._repairable()
        if not names or QMessageBox.question(
                self, "Bring to the right size",
                "Bring %d recording(s) to the right size? Each original is kept unchanged.%s"
                % (len(names), "".join(
                    "\n\nAlready cut, so its single videos are NOT replaced: %s"
                    % Path(n).name for n in names
                    if repair.CUT_NOTE in self._results[n].message)),
                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return

        def job():
            self.said.emit("Working on %d recording(s); this takes several minutes each..."
                           % len(names))
            done = repair.repair_many(names, report=lambda n, p, r: self.done_one.emit(n, r))
            self.said.emit("%d of %d brought to the right size" % (
                sum(r.outcome == repair.REPAIRED for _, _, r in done), len(done)))
        self._run(job)

    def reject(self):
        # Closing while a recording is being worked on would leave nobody to be
        # told how it ended.
        if self._worker is not None and self._worker.is_alive():
            return
        if self._on_change is not None:
            self._on_change()
        super().reject()

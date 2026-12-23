"""The window way of ``mousereach-save-from-table``: choose the table, see the
dry run, tick the videos, save. It calls the same function as the command
(save_from_table.py) and runs it off the screen's thread.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from mousereach.ui.idle_guard import BusyThread
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from . import save_from_table as sft

logger = logging.getLogger(__name__)


class _Relay(QObject):
    done = Signal(object, bool)      # (results or the exception, was it a dry run)


class SaveFromTableDialog(QDialog):
    """``save(table, answered_by, videos=, dry_run=, replace_own=)`` returns a
    list of save_from_table.Result."""

    def __init__(self, title: str, save: Callable, help_text: str,
                 replace_text: str, parent=None, on_saved: Callable = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 620)
        self._save = save
        self._on_saved = on_saved
        self._busy = False
        self._checked_with = None    # the choices the shown dry run was made with
        self._relay = _Relay()
        self._relay.done.connect(self._finished)

        root = QVBoxLayout(self)
        about = QLabel(help_text)
        about.setWordWrap(True)
        root.addWidget(about)

        row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setPlaceholderText("Table (CSV file)")
        row.addWidget(self.path)
        browse = QPushButton("Choose table...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        root.addLayout(row)

        self.by = QLineEdit()
        self.by.setPlaceholderText("Who these answers are from (required)")
        root.addWidget(self.by)
        self.replace = QCheckBox(replace_text)
        root.addWidget(self.replace)

        self.check_button = QPushButton("Check the table (writes nothing)")
        self.check_button.clicked.connect(self.check)
        root.addWidget(self.check_button)

        self.videos = QListWidget()
        self.videos.setMaximumHeight(150)
        root.addWidget(self.videos)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        root.addWidget(self.out)

        self.save_button = QPushButton("Save the ticked videos")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        root.addWidget(self.save_button)

        # A changed choice makes the shown check stale.
        self.path.textChanged.connect(self._stale)
        self.by.textChanged.connect(self._stale)
        self.replace.stateChanged.connect(self._stale)

    def _browse(self):
        name, _ = QFileDialog.getOpenFileName(self, "Choose the table", "",
                                              "CSV files (*.csv);;All files (*)")
        if name:
            self.path.setText(name)

    def _choices(self):
        return (self.path.text().strip(), self.by.text().strip(), self.replace.isChecked())

    def _stale(self, *_):
        if not self._busy and self._checked_with != self._choices():
            self.save_button.setEnabled(False)

    def ticked(self):
        return [self.videos.item(i).text() for i in range(self.videos.count())
                if self.videos.item(i).checkState() == Qt.Checked]

    def check(self):
        table, by, _ = self._choices()
        if not table or not by:
            self.out.setPlainText("Choose the table and say who the answers are from.")
            return
        self._run(None, dry_run=True)

    def save(self):
        videos = self.ticked()
        if not videos:
            self.out.setPlainText("No video is ticked.")
            return
        self._run(videos, dry_run=False)

    def _run(self, videos, dry_run: bool):
        if self._busy:
            return
        table, by, replace = self._choices()
        self._busy = True
        self._checked_with = self._choices()
        for w in (self.check_button, self.save_button, self.path, self.by, self.replace):
            w.setEnabled(False)
        self.out.setPlainText("Checking..." if dry_run else
                              "Saving... leave this window open until it is done.")

        def job():
            try:
                got = self._save(Path(table), by, videos=videos, dry_run=dry_run,
                                 replace_own=replace)
            except Exception as e:     # shown in the window, not lost
                logger.warning("save from table: %s", e)
                got = e
            self._relay.done.emit(got, dry_run)

        self._thread = BusyThread(target=job, daemon=True, name="save-from-table")
        self._thread.start()

    def _finished(self, got, dry_run: bool):
        self._busy = False
        for w in (self.check_button, self.path, self.by, self.replace):
            w.setEnabled(True)
        if isinstance(got, Exception):
            self.out.setPlainText(str(got))
            return
        self.out.setPlainText(sft.report(got, dry_run))
        if not dry_run:
            if self._on_saved:
                self._on_saved()
            return
        self.videos.clear()
        for r in got:
            item = QListWidgetItem(r.video)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked if r.refused else Qt.Checked)
            if r.refused:
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            self.videos.addItem(item)
        self.save_button.setEnabled(bool(self.ticked()))

    def reject(self):
        """Not closed under a running save."""
        if not self._busy:
            super().reject()


def triage_dialog(parent=None, on_saved=None) -> SaveFromTableDialog:
    return SaveFromTableDialog(
        "Save triage answers from a table", sft.save_triage_from_table,
        "One row per segment: video, segment, outcome, reach_start, reach_end "
        "(notes, segment_start, segment_end if wanted). Saved as the triage window "
        "saves; a person's answer is never written over.",
        "Also replace answers saved earlier under this same name",
        parent=parent, on_saved=on_saved)


def cuts_dialog(parent=None, on_saved=None) -> SaveFromTableDialog:
    return SaveFromTableDialog(
        "Save cuts from a table", sft.save_cuts_from_table,
        "One row per boundary (video, boundary, frame; 21 boundaries per video), or "
        "one row per video (video, then 21 frames). Saved as the re-segmentation "
        "window saves; a video with something wrong is refused and says why.",
        "Also replace cuts saved under this same name (video still in the queue)",
        parent=parent, on_saved=on_saved)

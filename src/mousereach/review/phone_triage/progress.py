"""The phone triage window's Progress tab: what tab 1 of the pipeline
dashboard shows, laid out for a phone-sized window.

Nothing here counts anything itself. It opens with the dashboard's saved
count (summary.load_counts on the same file tab 1 reads, so it is instant),
shows it with the dashboard's own summaries (SavedCounts.summary_for, with
the focus tick box and the always-visible focus box, "what still waits for a
person", when the lab's settings name a focus list), and Refresh runs
the dashboard's count (summary.recount: the same folder scan, sheets, focus
list and open pellets, saved to the same file) on a background thread, so
triage never waits for it.
"""
from __future__ import annotations

import logging
import threading

from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout,
                            QHeaderView, QLabel, QPushButton, QTableWidget,
                            QTableWidgetItem, QVBoxLayout, QWidget)

from mousereach.dashboard import summary as summary_mod

logger = logging.getLogger(__name__)


class _CountSignals(QObject):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)


def counts_file():
    from mousereach.config import Paths
    return summary_mod.counts_path(Paths.PROCESSING_ROOT)


class ProgressPanel(QWidget):
    """Where the videos are (and, ticked, what is left of the focus list)."""

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        self.path = path if path is not None else counts_file()
        self.saved = None
        self.counting = False
        self._signals = _CountSignals()
        self._signals.progress.connect(self._on_progress)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._thread = None

        lay = QVBoxLayout(self)
        pick = QHBoxLayout()
        self.project_combo = QComboBox()
        self.cohort_combo = QComboBox()
        pick.addWidget(self.project_combo, 1)
        pick.addWidget(self.cohort_combo, 1)
        lay.addLayout(pick)
        self.focus_box = QLabel("")            # always on show with a focus list
        self.focus_box.setWordWrap(True)
        self.focus_box.setObjectName("focus_box")
        self.focus_box.setStyleSheet("QLabel#focus_box { border: 1px solid #6a7380; "
                                     "padding: 4px 6px; font-weight: bold; }")
        self.focus_box.setToolTip(summary_mod.REMAINING_TOOLTIP)
        self.focus_box.setVisible(False)
        lay.addWidget(self.focus_box)
        self.focus_check = QCheckBox("")
        self.focus_check.setVisible(False)
        lay.addWidget(self.focus_check)
        self.table = QTableWidget(0, 2)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        lay.addWidget(self.table, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #b8bec4;")
        lay.addWidget(self.status)
        self.refresh_btn = QPushButton("Refresh counts")
        self.refresh_btn.clicked.connect(self.refresh)
        lay.addWidget(self.refresh_btn)

        self.project_combo.currentIndexChanged.connect(self._project_changed)
        self.cohort_combo.currentIndexChanged.connect(lambda *_: self.render())
        self.focus_check.toggled.connect(lambda *_: self.render())
        self.load()

    # ------------------------------------------------------------ saved count
    def load(self, saved=None):
        """Show the saved count (read from the file unless given)."""
        self.saved = saved if saved is not None else summary_mod.load_counts(self.path)
        keep_p = self.project_combo.currentData()
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        self.project_combo.addItem("All projects", None)
        for p in sorted((self.saved.catalog if self.saved else {}) or {}):
            self.project_combo.addItem(p, p)
        i = self.project_combo.findData(keep_p) if keep_p else 0
        self.project_combo.setCurrentIndex(max(i, 0))
        self.project_combo.blockSignals(False)
        self._fill_cohorts()
        label = self.saved.focus_label() if self.saved else ""
        self.focus_check.setText("Table below: only %s" % label if label else "")
        self.focus_check.setVisible(bool(label))
        if not label:
            self.focus_check.setChecked(False)
        box = self.saved.remaining_text() if self.saved else ""
        self.focus_box.setText(box)
        self.focus_box.setVisible(bool(box))
        self.render()

    def _fill_cohorts(self):
        project = self.project_combo.currentData()
        cohorts = ((self.saved.catalog or {}).get(project, {})
                   if (self.saved and project) else {})
        self.cohort_combo.blockSignals(True)
        self.cohort_combo.clear()
        self.cohort_combo.addItem("All cohorts", None)
        for nn in sorted(cohorts):
            self.cohort_combo.addItem(cohorts[nn], nn)
        self.cohort_combo.setEnabled(bool(cohorts))
        self.cohort_combo.blockSignals(False)

    def _project_changed(self, *_):
        self._fill_cohorts()
        self.render()

    def render(self):
        """Fill the table from the saved count, as tab 1 does."""
        t = self.table
        if self.saved is None:
            t.setRowCount(0)
            self.note.setText("")
            if not self.counting:
                self.status.setText("No saved count yet. Press Refresh counts.")
            return
        focus = not self.focus_check.isHidden() and self.focus_check.isChecked()
        result = self.saved.summary_for(self.project_combo.currentData(),
                                        self.cohort_combo.currentData(), focus=focus)
        rows = result.shown_rows() if result is not None else []
        cols = (["Where", "Pellets", "Videos"] if focus
                else ["Where", result.column if result is not None else "Videos"])
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(cols)):
            t.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            item = QTableWidgetItem(r.label)
            item.setToolTip(r.tooltip or "")
            item.setData(Qt.UserRole, r.key)
            t.setItem(i, 0, item)
            values = (r.pellets, r.count) if focus else (r.count,)
            for c, v in enumerate(values, start=1):
                n = QTableWidgetItem("" if v is None else format(v, ","))
                n.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(i, c, n)
        t.resizeRowsToContents()
        self.note.setText(result.note if result is not None else "")
        self.note.setStyleSheet("font-weight: bold;" if focus else "color: #b8bec4;")
        if not self.counting:
            self.status.setText("Saved count, as of %s."
                                % summary_mod.format_when(self.saved.counted_at))

    # ------------------------------------------------------------ Refresh
    def refresh(self, recount=None):
        """Run the dashboard's count in the background; the numbers on show
        stay until it is done."""
        if self.counting:
            return
        recount = recount or summary_mod.recount
        self.counting = True
        self.refresh_btn.setEnabled(False)
        self.status.setText("Counting the pipeline folders (about a minute)...")
        sig, path = self._signals, self.path

        def emit(signal, *a):
            try:
                signal.emit(*a)
            except RuntimeError:        # the window is gone
                pass

        def job():
            try:
                saved = recount(path, progress=lambda m: emit(sig.progress, str(m)))
            except Exception as e:
                logger.warning("Phone triage: count failed: %s", e)
                emit(sig.failed, str(e) or type(e).__name__)
                return
            emit(sig.done, saved)

        self._thread = threading.Thread(target=job, daemon=True, name="phone-progress-count")
        self._thread.start()

    def _on_progress(self, message):
        if self.counting:
            self.status.setText("Counting: %s" % message)

    def _on_done(self, saved):
        self.counting = False
        self.refresh_btn.setEnabled(True)
        self.load(saved)

    def _on_failed(self, reason):
        self.counting = False
        self.refresh_btn.setEnabled(True)
        self.render()
        self.status.setText("Count failed (%s). The numbers shown are the saved ones."
                            % reason)

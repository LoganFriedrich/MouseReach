"""The dashboard's "Redo a recording..." window.

The window form of ``mousereach-watch-unresolvable --forget-recordings``: pick
recordings, read the same dry-run lines the command prints, confirm. Every
check and the deletion itself are watcher/forget.py's, so the two cannot
differ. Nothing is read until the window is opened, and the databases (on a
shared drive) are read off the GUI thread.
"""
from __future__ import annotations


from mousereach.ui.idle_guard import BusyThread
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout,
                            QListWidget, QMessageBox, QPlainTextEdit,
                            QPushButton, QVBoxLayout)

from mousereach.ui.panel_fit import short_note

TITLE = "Redo a recording"
SHORT = "Choose the replaced recordings, press Preview, then Forget."
HELP = (
    "For a recording file that was replaced (for example recorded at the wrong "
    "frame size). It deletes the records and claims of each chosen recording and "
    "of the videos cut from it, so the new file is taken up as new. No video or "
    "result file is touched.\n\n"
    "First stop the watcher and delete the files made from the old recording; "
    "this window does neither. A watcher on this computer is refused; one on "
    "another computer cannot be seen from here.\n\n"
    "Preview changes nothing. \"This computer only\": use it on the other "
    "machines after one machine has done this and the file is back in the "
    "queue, so the shared records of the new cut are not deleted.\n\n"
    "Same as: mousereach-watch-unresolvable --forget-recordings FILE "
    "[--dry-run] [--local-only]."
)


class _Relay(QObject):
    """Brings a worker thread's result back to the GUI thread (queued)."""
    done = Signal(object, object, object)   # what to call, result, error


def _database_path():
    """This machine's watcher database, or an error saying what to do."""
    from mousereach.watcher.db_location import (no_watcher_db_remedy,
                                                open_watcher_db_if_present,
                                                resolve_watcher_db_path)
    db, why = open_watcher_db_if_present()
    if db is None:
        raise RuntimeError(f"{why} -- {no_watcher_db_remedy(why)}".rstrip(" -"))
    return resolve_watcher_db_path()


class RedoRecordingDialog(QDialog):
    def __init__(self, parent=None, on_forgotten=None):
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.resize(720, 560)
        self._on_forgotten = on_forgotten
        self._previewed = None      # (db path, names, local only, counts)
        self._thread = None
        self._relay = _Relay()
        self._relay.done.connect(self._finished)

        lay = QVBoxLayout(self)
        lay.addWidget(short_note(SHORT, HELP, TITLE))
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._selection_changed)
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.all_btn = QPushButton("Select all")
        self.all_btn.clicked.connect(self.list.selectAll)
        row.addWidget(self.all_btn)
        self.local_only = QCheckBox("This computer only")
        self.local_only.setToolTip(
            "Leave the shared records and claim markers alone (--local-only).")
        self.local_only.toggled.connect(lambda _on: self.load())
        row.addWidget(self.local_only)
        row.addStretch()
        lay.addLayout(row)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        lay.addWidget(self.output, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.preview_btn = QPushButton("Preview")
        self.preview_btn.clicked.connect(self.preview)
        row.addWidget(self.preview_btn)
        self.forget_btn = QPushButton("Forget...")
        self.forget_btn.clicked.connect(self.forget)
        row.addWidget(self.forget_btn)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        row.addWidget(self.close_btn)
        lay.addLayout(row)
        self._enable()
        self.load()

    # ------------------------------------------------------------- choosing
    def chosen(self) -> list:
        """The selected recording names, in list order."""
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).isSelected()]

    def _busy(self) -> bool:
        return self._thread is not None

    def _enable(self):
        idle = not self._busy()
        for w in (self.list, self.all_btn, self.local_only, self.close_btn):
            w.setEnabled(idle)
        self.preview_btn.setEnabled(idle and bool(self.chosen()))
        # Only after a preview that found something to delete.
        self.forget_btn.setEnabled(
            idle and self._previewed is not None and any(self._previewed[3].values()))

    def _selection_changed(self):
        if self._previewed is not None:
            self._previewed = None
            self.output.setPlainText("The choice changed: press Preview again.")
        self._enable()

    def reject(self):
        # Closing mid-deletion would hide how it ended.
        if not self._busy():
            super().reject()

    # ----------------------------------------------------------------- work
    def _run(self, job, then):
        """``job()`` off the GUI thread; ``then(result, error)`` back on it."""
        relay = self._relay

        def work():
            try:
                result, error = job(), None
            except Exception as e:
                result, error = None, e
            relay.done.emit(then, result, error)

        self._thread = BusyThread(target=work, daemon=True, name="redo-recording")
        self._enable()
        self._thread.start()

    def _finished(self, then, result, error):
        self._thread = None
        then(result, error)
        self._enable()

    def load(self):
        local_only = self.local_only.isChecked()
        self._previewed = None
        self.list.clear()
        self.output.setPlainText("Reading the recordings on record...")

        def job():
            from mousereach.watcher.forget import known_recordings
            return known_recordings(_database_path(), local_only=local_only)

        def then(names, error):
            if error is not None:
                self.output.setPlainText(f"Not done: {error}")
                return
            self.list.addItems(names)
            self.output.setPlainText(
                "" if names else "No recording is on record here.")

        self._run(job, then)

    def preview(self):
        names, local_only = self.chosen(), self.local_only.isChecked()
        if not names or self._busy():
            return
        self._previewed = None

        def job():
            from mousereach.watcher.forget import forget_by_name
            path = _database_path()
            return path, forget_by_name(path, names, dry_run=True,
                                        local_only=local_only, require_stopped=True)

        def then(result, error):
            if error is not None:
                self.output.setPlainText(f"Not done: {error}")
                return
            path, counts = result
            self._previewed = (path, names, local_only, counts)
            self._show(path, names, counts, dry_run=True)

        self.output.setPlainText("Counting...")
        self._run(job, then)

    def _show(self, path, names, counts, dry_run):
        from mousereach.watcher.forget import report_lines
        self.output.setPlainText("\n".join(
            [f"[watcher db] {path}"] + report_lines(len(names), counts, dry_run)))

    def _confirm(self, names) -> bool:
        shown = "\n".join(names[:10])
        if len(names) > 10:
            shown += f"\n... and {len(names) - 10} more"
        answer = QMessageBox.question(
            self, TITLE,
            f"Delete the records of {len(names)} recording(s) and of the videos "
            f"cut from them? This cannot be undone.\n\n{shown}",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        return answer == QMessageBox.Yes

    def forget(self):
        if self._previewed is None or self._busy():
            return
        path, names, local_only, counts = self._previewed
        if not self._confirm(names):
            return
        self._previewed = None

        def job():
            from mousereach.watcher.forget import forget_by_name
            return forget_by_name(path, names, local_only=local_only,
                                  expect=counts, require_stopped=True)

        def then(done, error):
            from mousereach.watcher.forget import ForgetRefused
            if isinstance(error, ForgetRefused):
                self.output.setPlainText(f"Not done: {error}")
                return
            if error is not None:
                # A failure part way can leave some records deleted.
                self.output.setPlainText(
                    f"Failed: {error}\nSome records may already be deleted. "
                    "Press Preview to see what is left.")
                return
            self._show(path, names, done, dry_run=False)
            if self._on_forgotten is not None:
                self._on_forgotten()

        self.output.setPlainText("Deleting...")
        self._run(job, then)

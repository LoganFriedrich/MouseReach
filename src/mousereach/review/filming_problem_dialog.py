"""The "Problem with this video" window, the same one in both review tools.
What each answer means and does is in filming_problem.py."""
from __future__ import annotations

from typing import List, Optional

from qtpy.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QGridLayout,
                            QLabel, QLineEdit, QPlainTextEdit, QRadioButton, QVBoxLayout)

from . import filming_problem as fp

BUTTON_TEXT = "Problem with this video"
BUTTON_TIP = ("The recording started late, ended early, misses a segment, or cannot be used? "
              "Say so here. You can also leave a note.")
BUTTON_STYLE = "background: #8a5a00; color: white; font-weight: bold;"
NOTE_ONLY = "note"


class ProblemDialog(QDialog):
    def __init__(self, parent, stem: str, cuts: List[int], others: List[str],
                 by: str, current: Optional[dict] = None, allow_note_only: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Problem with %s" % stem)
        self._cuts, self._by, self.answer, self.cleared = list(cuts), by, None, False
        box = QVBoxLayout(self)
        title = QLabel("What is wrong with this video?")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        box.addWidget(title)
        grid, self._group, self._rows = QGridLayout(), QButtonGroup(self), {}
        choices = fp.CHOICES + (((NOTE_ONLY, "Nothing is wrong. Just save my note.", ""),)
                                if allow_note_only else ())
        for i, (kind, text, ask) in enumerate(choices):
            radio = QRadioButton(text)
            self._group.addButton(radio)
            grid.addWidget(radio, i, 0)
            label = field = None
            if ask:
                label, field = QLabel(ask), QLineEdit()
                field.setMaximumWidth(90)
                field.textChanged.connect(self._refresh)
                grid.addWidget(label, i, 1)
                grid.addWidget(field, i, 2)
            radio.toggled.connect(self._refresh)
            self._rows[kind] = (radio, label, field)
        box.addLayout(grid)
        box.addWidget(QLabel("Note"))
        self.note = QPlainTextEdit()
        self.note.setMaximumHeight(60)
        self.note.textChanged.connect(self._refresh)
        box.addWidget(self.note)
        self.all = QCheckBox("The other %d videos of this recording have the same problem"
                             % len(others))
        self.all.setToolTip("One recording films 8 mice at once: %s" % ", ".join(others))
        self.all.setChecked(bool(others))
        self.all.setVisible(bool(others))
        box.addWidget(self.all)
        self.says = QLabel("")
        self.says.setWordWrap(True)
        self.says.setMinimumHeight(48)
        box.addWidget(self.says)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        if current and not current.get("from_video"):
            clear = buttons.addButton("Remove this answer", QDialogButtonBox.ResetRole)
            clear.clicked.connect(self._clear)
        box.addWidget(buttons)
        if current and current.get("kind") in self._rows:
            radio, _, field = self._rows[current["kind"]]
            if field is not None:
                field.setText(str(current.get("pellets") or ""))
            self.note.setPlainText(str(current.get("note") or ""))
            radio.setChecked(True)
        self._refresh()

    def _clear(self):
        self.cleared = True
        self.accept()

    def _refresh(self, *_):
        """Say, before anything is saved, exactly what the answer will do."""
        kind = next((k for k, (r, _, _) in self._rows.items() if r.isChecked()), None)
        for k, (_, label, field) in self._rows.items():
            if field is not None:
                label.setEnabled(k == kind)
                field.setEnabled(k == kind)
        note = self.note.toPlainText().strip()
        self.all.setEnabled(kind not in (None, NOTE_ONLY))
        self.answer = None
        try:
            if kind is None:
                raise fp.ProblemError("Choose one.")
            if kind in (fp.UNUSABLE, NOTE_ONLY):
                if not note:
                    raise fp.ProblemError("Write a short note first.")
                pellets, plan = "", None
                text = ("The video leaves the queue for good. The file is kept."
                        if kind == fp.UNUSABLE else "The note is saved with the video.")
            else:
                pellets = self._rows[kind][2].text().strip()
                plan = fp.plan(self._cuts, kind, pellets)
                usable = [n for n in plan.numbers if n not in plan.unusable]
                text = ("The segment starting at frame %d is pellet %d. Usable pellets: %s."
                        % (self._cuts[0], plan.numbers[0],
                           ", ".join(str(n) for n in usable) or "none"))
                if plan.unusable:
                    text += " Not usable: %s." % ", ".join(str(n) for n in plan.unusable)
            self.answer = fp.record(kind, pellets, note, self._by, plan)
        except fp.ProblemError as e:
            text = str(e)
        self.says.setText(text)
        self.ok.setEnabled(self.answer is not None)

    @property
    def for_all(self) -> bool:
        return self.all.isChecked() and self.all.isEnabled()


def ask(parent, stem, cuts, by, current=None, allow_note_only=True):
    """(answer or None, cleared, other videos to carry it to)."""
    others = fp.same_recording(stem)
    d = ProblemDialog(parent, stem, cuts, others, by, current, allow_note_only)
    if d.exec_() != QDialog.Accepted:
        return None, False, []
    if d.cleared:
        return None, True, []
    return d.answer, False, (others if d.for_all else [])


def told(result) -> str:
    """What happened to the other videos of the recording, for the person."""
    lines = []
    for key, text in (("done", "Also set aside"), ("suggested", "Suggested when opened"),
                      ("left", "Not changed")):
        if result.get(key):
            lines.append("%s:\n  %s" % (text, "\n  ".join(result[key])))
    return "\n\n".join(lines)

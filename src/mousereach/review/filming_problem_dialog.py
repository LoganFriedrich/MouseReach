"""The "Bad video, or a segment is missing" window, the same one in both review tools.
What each answer means and does is in filming_problem.py."""
from __future__ import annotations

from typing import List, Optional

from qtpy.QtCore import Qt
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog, QDialogButtonBox,
                            QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                            QPushButton, QRadioButton, QScrollArea, QVBoxLayout, QWidget)

from . import filming_problem as fp

BUTTON_TEXT = "Bad video, or a segment is missing"
BUTTON_TIP = ("The video cannot be used, or it started late, ended early or misses a segment? "
              "Say so here. You can also leave a note.")
# The answer to "Add the next one?" when there is no next one.
ALL_THERE_IS_TEXT = "No more: this is all the video has"
ALL_THERE_IS_TIP = ("The video is shorter than 20 segments. Say which segments these are "
                    "(1-8, or 2-9 when it starts at segment 2), and it is saved.")
BUTTON_STYLE = "background: #8a5a00; color: white; font-weight: bold;"
NOTE_ONLY = "note"
# What ask_all_there_is returns for "keep these cuts, I will finish later".
UNFINISHED = "unfinished"
UNFINISHED_TEXT = "Save as unfinished, finish later"


class RecordingPictures(QWidget):
    """The other videos of the recording, a picture and a tick box each: a
    person can only say they have the same problem after seeing them."""
    WIDTH, ACROSS = 150, 7

    def __init__(self, others: List[str], frame: int, read=None):
        super().__init__()
        self._read, self._frame, self._shown = read or fp.picture, int(frame or 0), False
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("Filmed at the same time. Tick each one with the same problem:"))
        row = QHBoxLayout()
        for text, which in (("This frame", self._frame), ("First frame", 0), ("Last frame", -1)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, w=which: self.show_frame(w))
            row.addWidget(b)
        row.addStretch()
        for text, on in (("Tick all", True), ("Tick none", False)):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, v=on: self.tick(v))
            row.addWidget(b)
        box.addLayout(row)
        grid, self._tiles = QGridLayout(), {}
        for i, stem in enumerate(others):
            tick, pic = QCheckBox("_".join(stem.split("_")[1:-1]) or stem), QLabel("")
            tick.setToolTip(stem)
            pic.setFixedSize(self.WIDTH, self.WIDTH * 9 // 8)
            pic.setAlignment(Qt.AlignCenter)
            r, c = divmod(i, self.ACROSS)
            grid.addWidget(pic, 2 * r, c)
            grid.addWidget(tick, 2 * r + 1, c)
            self._tiles[stem] = (tick, pic)
        box.addLayout(grid)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._shown:
            self.show_frame(self._frame)

    def show_frame(self, frame: int) -> None:
        self._shown = True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for stem, (_, pic) in self._tiles.items():
                rgb = self._read(stem, frame)
                if rgb is None:
                    pic.setText("No picture")
                    continue
                h, w = rgb.shape[:2]
                image = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format_RGB888)
                pic.setPixmap(QPixmap.fromImage(image).scaled(
                    pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        finally:
            QApplication.restoreOverrideCursor()

    def tick(self, on: bool) -> None:
        for box, _ in self._tiles.values():
            box.setChecked(on)

    def ticked(self) -> List[str]:
        return [s for s, (box, _) in self._tiles.items() if box.isChecked()]


class ProblemDialog(QDialog):
    def __init__(self, parent, stem: str, cuts: List[int], others: List[str],
                 by: str, current: Optional[dict] = None, allow_note_only: bool = True,
                 frame: int = 0):
        super().__init__(parent)
        self.setWindowTitle("Problem with %s" % stem)
        self._cuts, self._by, self.answer, self.cleared = list(cuts), by, None, False
        # Everything but OK/Cancel sits in a scroll area: with the pictures the
        # window is bigger than some screens.
        outer = QVBoxLayout(self)
        self.scroll, self.body = QScrollArea(), QWidget()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)
        box = QVBoxLayout(self.body)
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
        # Shown once an answer is chosen that the others can share.
        self.pictures = RecordingPictures(others, frame) if others else None
        self._ticked_for = None
        if self.pictures is not None:
            self.pictures.setVisible(False)
            box.addWidget(self.pictures)
        else:
            box.addWidget(QLabel("No other video of this recording is in a review queue."))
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
        outer.addWidget(buttons)
        if current and current.get("kind") in self._rows:
            radio, _, field = self._rows[current["kind"]]
            if field is not None:
                field.setText(str(current.get("pellets") or ""))
            self.note.setPlainText(str(current.get("note") or ""))
            radio.setChecked(True)
        self._refresh()

    def _screen_area(self):
        screen = self.screen() or QApplication.primaryScreen()
        return screen.availableGeometry()

    def fit_screen(self):
        """Size the window to what it holds, never past the screen, and move it
        back onto the screen (it grows from its corner when the pictures open)."""
        area = self._screen_area()
        self.body.layout().activate()
        want = self.body.sizeHint()
        extra = self.height() - self.scroll.height() if self.isVisible() else 90
        # 40 px: the window's own title bar and frame.
        w = min(want.width() + 30, area.width() - 20)
        h = min(want.height() + max(extra, 60) + 4, area.height() - 40)
        self.resize(w, h)
        x = max(area.left(), min(self.x(), area.right() - w - 8))
        y = max(area.top(), min(self.y(), area.bottom() - h - 36))
        self.move(x, y)

    def showEvent(self, event):
        super().showEvent(event)
        self.fit_screen()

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
        if self.pictures is not None and kind != self._ticked_for:
            # Setting a video aside is only ever ticked by the person; any
            # other answer is just shown when that video is opened.
            self._ticked_for = kind
            self.pictures.tick(kind not in (None, NOTE_ONLY, fp.UNUSABLE))
            self.pictures.setVisible(kind not in (None, NOTE_ONLY))
            self.fit_screen()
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
    def same_problem(self) -> List[str]:
        """The other videos the person ticked."""
        return self.pictures.ticked() if self.pictures is not None else []


def ask(parent, stem, cuts, by, current=None, allow_note_only=True, frame=0):
    """(answer or None, cleared, other videos to carry it to)."""
    # Only those still in a review queue: nothing is done to the rest.
    others = [s for s in fp.same_recording(stem) if fp.where(s)[0].endswith("queue")]
    d = ProblemDialog(parent, stem, cuts, others, by, current, allow_note_only, frame)
    if d.exec_() != QDialog.Accepted:
        return None, False, []
    if d.cleared:
        return None, True, []
    return d.answer, False, d.same_problem


class AllThereIsDialog(QDialog):
    """"This is all the video has": which segments the cuts mark."""

    def __init__(self, parent, cuts: List[int], n_frames: int, by: str,
                 suggested: Optional[dict] = None):
        super().__init__(parent)
        self._cuts, self._by, self.answer = sorted(cuts), by, None
        m = len(self._cuts) - 1
        some = "1 segment" if m == 1 else "%d segments" % m
        self.setWindowTitle("Is this all the video has?")
        box = QVBoxLayout(self)
        title = QLabel("This video has only %s?" % some)
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        box.addWidget(title)
        # Where a boundary may have been forgotten instead.
        gaps = [b - a for a, b in zip(self._cuts, self._cuts[1:])]
        usual = sorted(gaps)[len(gaps) // 2]
        look = ["no boundary from frame %d to %d" % (a, b)
                for a, b in zip(self._cuts, self._cuts[1:]) if b - a > 1.5 * usual]
        if n_frames - self._cuts[-1] > 0.75 * usual:
            look.append("the video goes on after the last boundary (frame %d of %d)"
                        % (self._cuts[-1], n_frames))
        self.check = QLabel("Check first: %s." % "; ".join(look) if look else "")
        self.check.setWordWrap(True)
        self.check.setStyleSheet("color: #e08020;")
        self.check.setVisible(bool(look))
        box.addWidget(self.check)
        row = QGridLayout()
        row.addWidget(QLabel("These are segments"), 0, 0)
        self.field = QLineEdit(self._first_guess(m, suggested))
        self.field.setMaximumWidth(120)
        row.addWidget(self.field, 0, 1)
        row.addWidget(QLabel("(for example 2-%d if there is no segment 1)" % (m + 1)), 0, 2)
        box.addLayout(row)
        self.says = QLabel("")
        self.says.setWordWrap(True)
        self.says.setMinimumHeight(48)
        box.addWidget(self.says)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Yes, save %s" % some)
        buttons.button(QDialogButtonBox.Cancel).setText("No, go back and add more")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.unfinished = False
        self.later = buttons.addButton(UNFINISHED_TEXT, QDialogButtonBox.ActionRole)
        self.later.setToolTip("There are more segments to cut. Keeps what you have; the video "
                              "stays in the queue and nothing is released.")
        self.later.clicked.connect(self._later)
        box.addWidget(buttons)
        self.field.textChanged.connect(self._refresh)
        self._refresh()

    def _later(self):
        self.unfinished = True
        self.accept()

    @staticmethod
    def _first_guess(m: int, suggested: Optional[dict]) -> str:
        """The numbers given for another video of the recording when they fit
        this many segments, else counted from 1."""
        text, first = str((suggested or {}).get("pellets") or ""), 1
        try:
            given = fp.parse_pellets(text)
            if (suggested or {}).get("kind") == fp.ONLY and len(given) == m:
                return text
            if suggested.get("kind") == fp.STARTED_LATE and given[0] + m - 1 <= fp.PELLETS_PER_TRAY:
                first = given[0]
        except fp.ProblemError:
            pass
        return str(first) if m == 1 else "%d-%d" % (first, first + m - 1)

    def _refresh(self, *_):
        self.answer, m = None, len(self._cuts) - 1
        try:
            given = fp.parse_pellets(self.field.text())
            if len(given) != m:
                raise fp.ProblemError("That is %d segment(s), but the boundaries make %d."
                                      % (len(given), m))
            plan = fp.plan(self._cuts, fp.ONLY, given)
            # Every pellet of the tray that is not named is not in the video.
            gone = [n for n in range(1, fp.PELLETS_PER_TRAY + 1) if n not in given]
            text = ("Later steps use these %d. The video has no segment %s."
                    % (m, ", ".join(str(n) for n in gone)))
            self.answer = fp.record(fp.ONLY, self.field.text().strip(), "", self._by, plan)
        except fp.ProblemError as e:
            text = str(e)
        self.says.setText(text)
        self.ok.setEnabled(self.answer is not None)


def ask_all_there_is(parent, cuts, n_frames, by, suggested=None) -> Optional[dict]:
    """The answer to save with the cuts, UNFINISHED, or None to go back."""
    d = AllThereIsDialog(parent, cuts, n_frames, by, suggested)
    if d.exec_() != QDialog.Accepted:
        return None
    return UNFINISHED if d.unfinished else d.answer


def told(result) -> str:
    """What happened to the other videos of the recording, for the person."""
    lines = []
    for key, text in (("done", "Also set aside"), ("suggested", "Suggested when opened"),
                      ("left", "Not changed")):
        if result.get(key):
            lines.append("%s:\n  %s" % (text, "\n  ".join(result[key])))
    return "\n\n".join(lines)

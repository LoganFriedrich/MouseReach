"""What the phone-shaped review windows share (phone triage and phone
re-segmentation): the look and the sizes, the video with zoom and drag, finger
scrolling, popups with big buttons, the group picker, and the window itself
(a working tab and Progress, Group and Close, the idle close, full screen).

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from qtpy.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit,
                            QListWidget, QListWidgetItem, QMessageBox,
                            QPinchGesture, QPushButton, QScroller, QSizePolicy,
                            QTabWidget, QVBoxLayout, QWidget)

logger = logging.getLogger(__name__)

# The lab's tools close themselves after 30 minutes without use, warning first.
IDLE_CLOSE_S = 30 * 60
IDLE_WARN_S = IDLE_CLOSE_S - 5 * 60
_INPUT = {QEvent.MouseButtonPress, QEvent.KeyPress, QEvent.Wheel, QEvent.TouchBegin,
          QEvent.Gesture}
ZMAX = 8.0
STYLE = """
QWidget {{ font-size: {f}px; }}
QLabel#dim {{ color: #b8bec4; font-size: {f3}px; }}
QLabel#note {{ color: #c8ced4; font-size: {f2}px; }}
QFrame#divider {{ color: #6a7380; background: #6a7380; max-height: 2px; border: none; }}
QPushButton {{ min-height: {b}px; padding: 2px 6px; }}
QPushButton[grid="true"] {{ min-height: {g}px; }}
QPushButton#plus {{ font-size: {p}px; font-weight: bold; }}
QPushButton#earlier {{ min-height: 30px; border: none; background: transparent;
                      color: #4fb3ff; text-decoration: underline; text-align: left; }}
QPushButton:checked {{ background: #007acc; color: white; font-weight: bold; }}
QPushButton#save {{ background: #2d5016; color: white; font-weight: bold;
                   min-height: {s}px; }}
QPushButton#needs {{ background: #6b5230; color: white; }}
QPushButton#zoom {{ min-height: 44px; min-width: 44px; font-size: 22px; font-weight: bold;
                   background: rgba(30,30,34,200); color: white; border-radius: 22px;
                   border: 2px solid rgba(255,255,255,160); }}
QListWidget::item {{ min-height: {r}px; }}
QScrollBar:vertical {{ width: 26px; }}
QListWidget::item:selected {{ background: #007acc; color: white; }}
QTabBar::tab {{ min-height: 40px; min-width: 120px; font-size: {f}px; }}
QSplitter::handle {{ background: #5a626c; border: 1px solid #868e93; }}
QSplitter::handle:pressed {{ background: #007acc; }}
QPlainTextEdit {{ background: #1b1d22; border: 1px solid #6a7380; color: #f0f1f2; }}
"""


def two_lines(text: str) -> str:
    """A long button label broken at the space nearest its middle, so it fits
    a half-width button."""
    if len(text) <= 10 or " " not in text:
        return text
    mid = len(text) / 2
    i = min((k for k, ch in enumerate(text) if ch == " "), key=lambda k: abs(k - mid))
    return text[:i] + "\n" + text[i + 1:]


def read_layout(path: Path) -> dict:
    """The reviewer's saved divider and zoom, {} when there is none."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_layout(path: Path, layout: dict) -> None:
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(layout), encoding="utf-8")
    except OSError:
        logger.warning("Could not save the divider position")


def ask_big(parent, text, buttons, f: int = 17):
    """A question with the given (label, value) buttons, each big enough to
    tap on a phone; the chosen value (None if closed unanswered)."""
    box = QMessageBox(parent)
    box.setText(text)
    chosen = {}
    for label, value in buttons:
        b = box.addButton(label, QMessageBox.AcceptRole)
        b.setMinimumSize(round(f * 7), grid_button_px(f))
        chosen[b] = value
    box.exec_()
    return chosen.get(box.clickedButton())


def style(f: int) -> str:
    """The window's own sizes for a base text size of ``f`` pixels."""
    return STYLE.format(f=f, f2=f - 2, f3=f - 3, b=round(f * 2.6), r=round(f * 2.5),
                        g=grid_button_px(f), p=2 * f,
                        s=save_button_px(f))                # Save + Next: the tall one


def grid_cell(b):
    """A right-hand button: at least grid_button_px tall, sharing spare height."""
    b.setProperty("grid", True)
    b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    return b


def grid_button_px(f: int) -> int:
    """The least height of a right-hand button, a touch minimum. In portrait
    the buttons stay at it and the video takes the rest."""
    return max(70, round(f * 2.9))


def save_button_px(f: int) -> int:
    """Save + Next, the tall button."""
    return round(grid_button_px(f) * 1.6)


def text_size(w: int, h: int) -> int:
    """Text grows with a phone-shaped window so it reads on the phone."""
    return int(max(17, min(26, min(w, h * 0.5) / 38)))


def theme() -> str:
    """The review tools' look: napari's dark stylesheet (the phone window's own
    sizes and button colours go on top of it)."""
    try:
        from napari.qt import get_stylesheet
        from napari.resources._icons import _theme_path
        from qtpy.QtCore import QDir
        QDir.addSearchPath("theme_dark", str(_theme_path("dark")))   # its icons
        return get_stylesheet("dark")
    except Exception:            # napari missing: Qt's default look
        return ""


def finger_scroll(area) -> None:
    """Drag with a finger (or the left mouse, which is what Remote Desktop may
    deliver) to scroll ``area``, with kinetic flicks; the scrollbar is a spare."""
    QScroller.grabGesture(area.viewport(), QScroller.LeftMouseButtonGesture)


class FrameView(QWidget):
    """One frame, with zoom and pan on the video only."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pix = QPixmap()
        self.s, self.tx, self.ty = 1.0, 0.0, 0.0
        self._drag = None
        self.on_user = None      # called after the reviewer zooms or pans
        self.overlay = None      # draws on the picture: overlay(painter, rect)
        self.border = None       # a colour name: a frame around the view
        self.setMinimumSize(160, 120)
        self.setAttribute(Qt.WA_AcceptTouchEvents)
        self.grabGesture(Qt.PinchGesture)
        self.setStyleSheet("background: black;")
        self.zin = self._zoom_button("+", lambda: self._user(self.zoom_at, 1.5))
        self.zout = self._zoom_button("-", lambda: self._user(self.zoom_at, 1 / 1.5))
        self.zfit = self._zoom_button("1x", lambda: self._user(self.reset))

    def _user(self, fn, *a):
        fn(*a)
        if self.on_user is not None:
            self.on_user()

    def _picture_rect(self):
        w, h = self.width(), self.height()
        k = min(w / self.pix.width(), h / self.pix.height())
        pw, ph = self.pix.width() * k, self.pix.height() * k
        return (w - pw) / 2, (h - ph) / 2, pw, ph

    def fit_scale(self, w=None, h=None) -> float:
        """Screen pixels per picture pixel at 1x, for a view w x h (default
        this view's own size)."""
        w = self.width() if w is None else w
        h = self.height() if h is None else h
        return min(w / self.pix.width(), h / self.pix.height())

    def view_state(self) -> dict:
        """The zoom and the picture point (as fractions) at the view's centre."""
        if self.pix.isNull():
            return {}
        x0, y0, pw, ph = self._picture_rect()
        cx = (self.width() / 2 - self.tx) / self.s
        cy = (self.height() / 2 - self.ty) / self.s
        return {"zoom": round(self.s, 3), "fx": round((cx - x0) / pw, 4),
                "fy": round((cy - y0) / ph, 4)}

    def set_view(self, st: dict) -> None:
        """Zoom to ``st["zoom"]`` with picture point (fx, fy) at the centre,
        kept inside the picture area."""
        if self.pix.isNull() or not st:
            return
        x0, y0, pw, ph = self._picture_rect()
        self.s = max(1.0, min(ZMAX, float(st.get("zoom", 1.0))))
        self.tx = self.width() / 2 - (x0 + float(st.get("fx", 0.5)) * pw) * self.s
        self.ty = self.height() / 2 - (y0 + float(st.get("fy", 0.5)) * ph) * self.s
        self._changed()

    def _zoom_button(self, text, slot):
        b = QPushButton(text, self)
        b.setObjectName("zoom")
        b.clicked.connect(slot)
        return b

    def set_frame(self, data: bytes) -> None:
        self.pix.loadFromData(data, "JPG")
        self.update()

    # --- zoom -------------------------------------------------------------
    def clamp(self) -> None:
        w, h = self.width(), self.height()
        self.s = max(1.0, min(ZMAX, self.s))
        self.tx = min(0.0, max(w - w * self.s, self.tx))
        self.ty = min(0.0, max(h - h * self.s, self.ty))

    def zoom_at(self, factor: float, px: Optional[float] = None,
                py: Optional[float] = None) -> None:
        """Zoom by ``factor`` keeping the picture point under (px, py)
        (default the centre) where it is."""
        if px is None:
            px, py = self.width() / 2, self.height() / 2
        s = max(1.0, min(ZMAX, self.s * factor))
        cx, cy = (px - self.tx) / self.s, (py - self.ty) / self.s
        self.s, self.tx, self.ty = s, px - cx * s, py - cy * s
        self._changed()

    def reset(self) -> None:
        self.s, self.tx, self.ty = 1.0, 0.0, 0.0
        self._changed()

    def _changed(self) -> None:
        self.clamp()
        self.zfit.setText("1x" if self.s < 1.001 else "%.1fx" % self.s)
        self.update()

    # --- events -----------------------------------------------------------
    def resizeEvent(self, e):
        m, size = 8, 46
        x = self.width() - size - m
        for i, b in enumerate((self.zin, self.zout, self.zfit)):
            b.setGeometry(x, self.height() - (3 - i) * (size + m), size, size)
        self._changed()
        super().resizeEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        if self.pix.isNull():
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.translate(self.tx, self.ty)
        p.scale(self.s, self.s)
        w, h = self.width(), self.height()
        k = min(w / self.pix.width(), h / self.pix.height())
        pw, ph = self.pix.width() * k, self.pix.height() * k
        target = QRectF((w - pw) / 2, (h - ph) / 2, pw, ph)
        p.drawPixmap(target, self.pix, QRectF(self.pix.rect()))
        if self.overlay is not None:
            self.overlay(p, target)
        if self.border:
            p.resetTransform()
            p.setPen(QPen(QColor(self.border), 8))
            p.drawRect(self.rect().adjusted(4, 4, -4, -4))

    def event(self, e):
        if e.type() == QEvent.Gesture:
            pinch = e.gesture(Qt.PinchGesture)
            if pinch is not None:
                c = self.mapFromGlobal(pinch.centerPoint().toPoint())
                self._user(self.zoom_at, pinch.scaleFactor(), c.x(), c.y())
                return True
        return super().event(e)

    def wheelEvent(self, e):
        pos = e.position() if hasattr(e, "position") else QPointF(e.pos())
        self._user(self.zoom_at, 1.25 if e.angleDelta().y() > 0 else 1 / 1.25,
                   pos.x(), pos.y())

    def mousePressEvent(self, e):
        self._drag = (e.pos(), self.tx, self.ty)

    def mouseMoveEvent(self, e):
        if self._drag is not None and self.s > 1.0:
            start, tx, ty = self._drag
            d = e.pos() - start
            self.tx, self.ty = tx + d.x(), ty + d.y()
            self._changed()

    def mouseReleaseEvent(self, e):
        moved = self._drag is not None and self.s > 1.0 and (
            e.pos() - self._drag[0]).manhattanLength() > 3
        self._drag = None
        if moved:
            self._user(lambda: None)

    def mouseDoubleClickEvent(self, e):
        self._user(self.reset)


def group_choices():
    """The command line's choices: no group (every video, in the lab's order)
    and the group shortcuts it offers (queue_groups.shortcut_groups). Any other
    name --group takes is typed into the picker."""
    from mousereach.review.queue_groups import shortcut_groups
    return [("All videos (the lab's order)", None)] + [(n, n) for n in shortcut_groups()]


class GroupPicker(QDialog):
    """Which videos to work on: tap a group, or type any name --group takes.
    A name with no video in the queue is refused, as on the command line."""

    def __init__(self, choices, current, queue, parent=None,
                 question="Triage which videos?"):
        super().__init__(parent)
        self.setWindowTitle("Which videos?")
        self.queue = Path(queue)
        self.picked, self.chosen = False, None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(question))
        self.list = QListWidget()
        finger_scroll(self.list)
        for label, value in choices:
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, value)
            self.list.addItem(item)
            if (value or "").upper() == (current or "").upper():
                item.setSelected(True)
        self.list.itemClicked.connect(lambda it: self.choose(it.data(Qt.UserRole)))
        lay.addWidget(self.list, 1)
        typed = QHBoxLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("Other group: project or cohort name")
        typed.addWidget(self.name, 1)
        go = QPushButton("Open")
        go.clicked.connect(lambda: self.choose(self.name.text()))
        typed.addWidget(go)
        lay.addLayout(typed)
        self.why = QLabel("")
        self.why.setObjectName("note")
        self.why.setWordWrap(True)
        lay.addWidget(self.why)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        lay.addWidget(cancel)

    def choose(self, name):
        name = (name or "").strip() or None
        if name is not None:
            from mousereach.review.queue_groups import (count_in_group,
                                                        no_group_videos_message)
            if count_in_group(self.queue, name) == 0:
                self.why.setText(no_group_videos_message(name, self.queue))
                return
        self.picked, self.chosen = True, name
        self.accept()


class PhoneWindow(QTabWidget):
    """A phone-shaped review window: the working tab | Progress, with Group and
    Close beside the tabs. ``make_panel`` builds the working tab (it has
    load(), stop(), reflow() and set_text_size()); the subclass says where the
    queue is and whether a video is up."""

    TITLE, TAB, QUESTION = "MouseReach", "Review", "Which videos?"

    def __init__(self, session, make_panel, counts_path=None, ask_group=False):
        super().__init__()
        from .phone_triage.progress import ProgressPanel
        self.setWindowTitle(self.TITLE)
        self._theme, self._f = theme(), None
        self._apply_size()
        self.session = session
        self.panel = make_panel()
        self.addTab(self.panel, self.TAB)
        self.progress = ProgressPanel(counts_path)
        self.addTab(self.progress, "Progress")
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 0, 0)
        self.group_btn = QPushButton(self._group_text())
        self.group_btn.clicked.connect(self.choose_group)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        for b in (self.group_btn, self.close_btn):
            b.setStyleSheet("min-height: 32px;")
            row.addWidget(b)
        self.setCornerWidget(corner, Qt.TopRightCorner)
        self.last_input = time.time()
        QApplication.instance().installEventFilter(self)
        self.idle_timer = QTimer(self)
        self.idle_timer.timeout.connect(self.idle_check)
        self.idle_timer.start(30 * 1000)
        # Started without a group (a desktop shortcut passes none): ask first.
        QTimer.singleShot(0, lambda: self.choose_group() if ask_group else self.panel.load())

    def queue_dir(self):
        raise NotImplementedError

    def has_video(self) -> bool:
        raise NotImplementedError

    def busy(self) -> bool:
        """Work going on that counts as use."""
        return self.progress.counting

    def _group_text(self):
        return "Group: %s" % (self.session.group or "all")

    def choose_group(self):
        """The group picker; cancelled at the start, every video is offered."""
        dlg = GroupPicker(group_choices(), self.session.group, self.queue_dir(), self,
                          question=self.QUESTION)
        dlg.resize(int(self.width() * 0.9), int(self.height() * 0.6))
        if dlg.exec_() and dlg.picked:
            self.set_group(dlg.chosen)
        elif not self.has_video():
            self.panel.load()

    def set_group(self, group):
        """Offer only ``group``'s videos (None: all); the open video is let go."""
        self.panel.stop()
        self.session.set_group(group)
        self.group_btn.setText(self._group_text())
        self.setCurrentIndex(0)
        self.panel.load()

    def eventFilter(self, obj, e):
        if e.type() in _INPUT:
            self.last_input = time.time()
        return False

    def idle_check(self, now: Optional[float] = None):
        """Warn five minutes before closing; close after IDLE_CLOSE_S unused."""
        now = time.time() if now is None else now
        idle = 0 if self.busy() else now - max(self.last_input, self.session.last_used)
        if idle >= IDLE_CLOSE_S:
            self.close()
        elif idle >= IDLE_WARN_S:
            self.setTabText(0, "%s: closing in %d min unless used"
                            % (self.TAB, max(1, round((IDLE_CLOSE_S - idle) / 60))))
        else:
            self.setTabText(0, self.TAB)

    def _apply_size(self):
        f = text_size(self.width(), self.height())
        if f != self._f:
            self._f = f
            self.setStyleSheet(self._theme + style(f))
            if hasattr(self, "panel"):
                self.panel.set_text_size(f)
                self.panel.reflow()

    def resizeEvent(self, e):
        self._apply_size()
        super().resizeEvent(e)

    def fill_screen(self):
        """Cover the screen except the taskbar: a frameless window the size of
        the screen's free area (Windows may draw the taskbar over a
        full-screen window in a Remote Desktop session, hiding Save + Next).
        Follows the session when the phone turns."""
        self.setWindowFlags(self.windowFlags() | Qt.FramelessWindowHint)
        self.show()
        screen = self.windowHandle().screen()
        self.setGeometry(screen.availableGeometry())
        if not getattr(self, "_follows_screen", False):
            screen.availableGeometryChanged.connect(self.setGeometry)
            self._follows_screen = True

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
            return
        super().keyPressEvent(e)

    def closeEvent(self, e):
        self.panel.stop()
        self.idle_timer.stop()
        QApplication.instance().removeEventFilter(self)
        self.session.release()
        super().closeEvent(e)

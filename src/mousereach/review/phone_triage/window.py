"""Phone triage window: a phone-shaped desktop window for answering triage
pellets, opened as whoever runs it (``mousereach-phone-triage``).

It is meant to be used through Remote Desktop from a phone: it opens full
screen, so it takes the session's size (the phone's), and lays itself out
for portrait or landscape whenever the window's shape changes.

What is asked and what an answer is come from the desktop Triage Review
window's own code (review/triage_answers.py) through the reviewer's walk
(session.TriageSession): the same queue and order, the same claim on the
video in both directions, the same record and save, the refusal to save
over a review saved elsewhere, and the claim kept in use while looking.
Frames are the window's reader's frames, by number (frames.FrameSource).

Layout, portrait: the video on top (pinch, the wheel or the + / - buttons to
zoom; drag with one finger or the mouse while zoomed; double-tap or "1x" to
reset), then "Segment k" large with its frames, the frame on screen and the
video's name, and
the suggestion. Below that two columns, for a phone held in the right hand:
the reach list on the left (tap: jump to it and select it; double tap: "This
one did it"), and on the right every button in a grid of two columns, grouped
top to bottom as Video (Play, which always plays at 0.25x, -100, -1, +1),
Reach ("This one did it", "+" to add a reach the detector missed, "Start
here", "End here"), Outcome (with the notes box in the cell the five
outcomes leave free), and last "Resegment" (the desktop's Escalate, asked
"Are you sure?" first) beside "Save +
Next", so the most used sit lowest, under the thumb. The buttons stay at
their touch minimum and the video takes the rest of the height. Landscape: the
video on the left, the controls in a strip on the right. A second tab,
Progress, shows the pipeline dashboard's tab 1. Beside Close, "Group" picks
which videos are offered, with the command line's --group choices (asked
first when the window is started without one).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

from qtpy.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from qtpy.QtGui import QPainter, QPixmap
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QDialog, QFrame, QGridLayout,
                            QHBoxLayout, QLabel, QLineEdit, QListWidget,
                            QListWidgetItem, QMessageBox, QSizePolicy,
                            QPinchGesture, QPlainTextEdit, QPushButton, QScrollArea,
                            QScroller, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from mousereach.review import triage_answers as ta
from .session import IDLE_RELEASE_S, PhoneTriageError, TriageSession

# The lab's tools close themselves after 30 minutes without use, warning first;
# playing frames or a running count is use. Unsaved choices are not kept.
IDLE_CLOSE_S = IDLE_RELEASE_S
IDLE_WARN_S = IDLE_CLOSE_S - 5 * 60
_INPUT = {QEvent.MouseButtonPress, QEvent.KeyPress, QEvent.Wheel, QEvent.TouchBegin,
          QEvent.Gesture}

logger = logging.getLogger(__name__)

LABEL = {"untouched": "Untouched", "displaced_sa": "Displaced (in SA)",
         "displaced_outside": "Displaced outside SA", "retrieved": "Retrieved",
         "abnormal": "Abnormal", "triaged": "undecided"}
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


# Where the reviewer left the divider between video and controls: this user's
# own settings folder, outside the code. {"portrait_video": share,
# "landscape": share}, the video's share of the window, and per shape the zoom
# and pan ("view_portrait_video", "view_landscape"). In portrait the video
# takes all the controls leave at their touch minimum; a saved share only
# shrinks it.
LAYOUT_FILE = Path.home() / ".mousereach" / "phone_triage_layout.json"
HANDLE_PX = 24          # thin, still wide enough to grab with a finger
PORTRAIT_KEY = "portrait_video"
# The keys from when the portrait buttons shared the spare height and the
# video was a thin strip: the split is not used, the zoom is carried over at
# the same picture size (old_portrait_zoom).
OLD_PORTRAIT_KEY, OLD_PORTRAIT_SHARE = "portrait", 0.21
SIDE_MARGINS = (6, 2, 6, 2)     # around the controls: left, top, right, bottom
# The video opens a little zoomed, centred towards the pillar row (where the
# pellets are; the cameras frame it alike), with the mouse in view above it.
DEFAULT_VIEW = {"zoom": 1.2, "fx": 0.35, "fy": 0.82}
# Play always runs at the desktop review window's slowest speed, by its rule:
# one frame every 1000 / (fps x speed) ms.
PLAY_SPEED = 0.25


def two_lines(text: str) -> str:
    """A long button label broken at the space nearest its middle, so it fits
    a half-width button."""
    if len(text) <= 10 or " " not in text:
        return text
    mid = len(text) / 2
    i = min((k for k, ch in enumerate(text) if ch == " "), key=lambda k: abs(k - mid))
    return text[:i] + "\n" + text[i + 1:]


def read_layout() -> dict:
    try:
        return json.loads(LAYOUT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_layout(layout: dict) -> None:
    try:
        LAYOUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAYOUT_FILE.write_text(json.dumps(layout), encoding="utf-8")
    except OSError:
        logging.getLogger(__name__).warning("Could not save the divider position")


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
        p.drawPixmap(QRectF((w - pw) / 2, (h - ph) / 2, pw, ph), self.pix,
                     QRectF(self.pix.rect()))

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


class TriagePanel(QWidget):
    """The Triage tab: one pellet at a time from ``session``."""

    def __init__(self, session: TriageSession, parent=None):
        super().__init__(parent)
        self.session = session
        self.S = None            # the session's state for the pellet on screen
        self.cur = 0
        self.selected = None     # reach row selected: index, "typed" or "none"
        self.causal = None       # {"index": i} | {"typed": [s, e]} | None
        self.bounds = None       # {"start", "end"} for the causal reach
        self.outcome = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_step)
        self._build()
        self.set_text_size(17)

    def set_text_size(self, f: int):
        """Rows that are sized in code follow the text size."""
        self._f = f
        row = round(f * 2.5)
        self.reach_list.setMinimumHeight(3 * row + 8)   # at least three rows
        self.notes.setFixedHeight(grid_button_px(f))     # one grid cell

    # --- building ------------------------------------------------------------
    def _button(self, text, slot, name=None):
        b = QPushButton(text)
        if name:
            b.setObjectName(name)
        b.clicked.connect(slot)
        return b

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # A divider the reviewer drags (finger or mouse) to shrink the video.
        self.split = QSplitter(Qt.Vertical)
        self.split.setHandleWidth(HANDLE_PX)
        self.split.setChildrenCollapsible(False)
        self.split.splitterMoved.connect(self._divider_moved)
        outer.addWidget(self.split)
        self.layout_saved = read_layout()
        self.view = FrameView()
        self.view.setMinimumSize(80, 80)
        self.view.on_user = self._view_changed
        self._view_shape = None
        self.split.addWidget(self.view)

        self.side = QWidget()
        side = QVBoxLayout(self.side)
        side.setContentsMargins(*SIDE_MARGINS)
        inner = QWidget()
        top = QVBoxLayout(inner)
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.header = QWidget()
        col = QVBoxLayout(self.header)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        top.addWidget(self.header)
        # One line: "Segment k" and its frames, the video's name small at the right.
        line = QHBoxLayout()
        line.setSpacing(8)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        line.addWidget(self.info, 1)
        self.video_label = QLabel("")
        self.video_label.setObjectName("dim")
        self.video_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        line.addWidget(self.video_label)
        col.addLayout(line)
        self.sugg = QLabel("")
        self.sugg.setWordWrap(True)
        self.sugg.setObjectName("note")
        col.addWidget(self.sugg)
        self.earlier_btn = self._button("Earlier answer (tap)", self.show_earlier, "earlier")
        self.earlier_btn.setVisible(False)
        col.addWidget(self.earlier_btn)
        self.resume_btn = self._button("Continue triage", self.load)
        self.resume_btn.setVisible(False)
        col.addWidget(self.resume_btn)
        # Below the header two columns, for a phone held in the right hand:
        # the reach list on the left, every button on the right in a grid of
        # two columns, grouped by kind (a line between groups, no headings:
        # the height goes to the video), the most used lowest (under the thumb).
        cols = QHBoxLayout()
        cols.setSpacing(8)
        top.addLayout(cols, 1)
        self.reach_list = QListWidget()
        self.reach_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.reach_list.itemClicked.connect(self._reach_tapped)
        # A double tap arrives as a mouse double-click. Read from the event
        # itself: the first tap rebuilds the list, which makes Qt's own
        # itemDoubleClicked never fire.
        self.reach_list.viewport().installEventFilter(self)
        finger_scroll(self.reach_list)
        self.reach_list.setWordWrap(True)
        cols.addWidget(self.reach_list, 9)
        self.right = QWidget()
        rcol = QVBoxLayout(self.right)
        rcol.setContentsMargins(0, 0, 0, 0)
        rcol.setSpacing(4)
        cols.addWidget(self.right, 11)

        def group(first=False):
            if not first:
                line = QFrame()
                line.setFrameShape(QFrame.HLine)
                line.setObjectName("divider")
                rcol.addSpacing(2)
                rcol.addWidget(line)
                rcol.addSpacing(2)
            g = QGridLayout()
            g.setSpacing(6)
            g.setColumnStretch(0, 1)
            g.setColumnStretch(1, 1)
            rcol.addLayout(g, 1)
            return g

        def cell(g, b, r, c, span=1):
            g.addWidget(grid_cell(b), r, c, 1, span)
            return b

        # (a) video: Play (always at 0.25x), -100, -1, +1
        g = group(first=True)
        self.play_btn = cell(g, self._button("Play", self.toggle_play), 0, 1)
        self.play_btn.setToolTip("Play / pause, always at 0.25x")
        self.back100_btn = cell(g, self._button("-100", lambda: self.step(-100)), 0, 0)
        self.back1_btn = cell(g, self._button("-1", lambda: self.step(-1)), 1, 0)
        self.fwd1_btn = cell(g, self._button("+1", lambda: self.step(1)), 1, 1)
        # (b) reach calls
        g = group()
        self.did_btn = cell(g, self._button("This one\ndid it", self.mark_did), 0, 0)
        self.add_btn = cell(g, self._button("+", self.add_reach, "plus"), 0, 1)
        self.add_btn.setToolTip("Add a reach the detector missed, from this frame")
        self.start_btn = cell(g, self._button("Start\nhere",
                                              lambda: self.set_edge("start")), 1, 0)
        self.end_btn = cell(g, self._button("End\nhere",
                                            lambda: self.set_edge("end")), 1, 1)
        self.bounds_label = QLabel("")
        self.bounds_label.setObjectName("note")
        self.bounds_label.setWordWrap(True)
        rcol.addWidget(self.bounds_label)
        # (c) outcomes, and the notes box in the cell the five outcomes leave free
        self.outs = group()
        self.out_buttons = {}
        self.notes = QPlainTextEdit()
        self.notes.setPlaceholderText("Notes (optional)")
        self.outs.addWidget(self.notes, 2, 1)
        # (d) Resegment beside save + next, lowest (Save + Next under the thumb);
        # Resegment asks "Are you sure?" first, away from the outcome buttons.
        g = group()
        self.reseg_btn = cell(g, self._button("Resegment", self.send_for_resegmentation,
                                              "needs"), 0, 0)
        self.reseg_btn.setToolTip(
            "The segment boundaries are wrong: saves what you answered and moves "
            "the whole video to the re-segmentation queue (the desktop's Escalate). "
            "Put what you saw in the notes first: it becomes the routing reason.")
        self.save_btn = cell(g, self._button("Save + Next", lambda: self.save(False),
                                             "save"), 0, 1)
        self.inner = inner
        # Everything fits without scrolling on a phone screen; on a very short
        # window the strip scrolls by finger drag.
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(inner)
        finger_scroll(self.scroll)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._overflow)
        side.addWidget(self.scroll, 1)
        self.split.addWidget(self.side)

    def _overflow(self, _low, high):
        """Portrait: the controls never scroll while the video can give way.
        Whatever they overflow by comes off the video (down to 80 px)."""
        if high <= 0 or self._shape() != "portrait":
            return
        video, side = self.split.sizes()
        give = min(high, video - 80)
        if give > 0:
            self.side.setMinimumHeight(side + give)
            self.split.setSizes([video - give, side + give])

    def resizeEvent(self, e):
        self.reflow()
        super().resizeEvent(e)

    def _shape(self):
        return "landscape" if self.width() > self.height() else "portrait"

    def reflow(self):
        """Portrait: video on top. Landscape: video left, controls right. The
        controls never get less than they need; the video gets the rest, or
        the share the reviewer left the divider at."""
        w, h = self.width(), self.height()
        shape = self._shape()
        if shape == "landscape":
            self.split.setOrientation(Qt.Horizontal)
            self.side.setMinimumSize(300, 0)
            total = w - HANDLE_PX
            side = int(min(max(w * 0.44, 300), 460))
        else:
            self.split.setOrientation(Qt.Vertical)
            # Wrapped text is measured at the real width, the buttons at their
            # least height (they share whatever is left above that).
            head = (self.header.heightForWidth(max(100, w - 24))
                    if self.header.hasHeightForWidth() else -1)
            if head < 0:
                head = self.header.sizeHint().height()
            need = (head + max(self.right.minimumSizeHint().height(),
                               self.reach_list.minimumHeight())
                    + SIDE_MARGINS[1] + SIDE_MARGINS[3] + 4 + 4)   # + header gap, frame
            self.side.setMinimumSize(0, need)
            total = h - HANDLE_PX
            side = need               # the video takes everything the controls leave
        share = self.layout_saved.get(self._key())
        video = int(total * share) if share else total - side
        low = self.side.minimumHeight() if shape == "portrait" else self.side.minimumWidth()
        video = max(80, min(video, total - low))
        self.split.setSizes([video, total - video])
        if shape != self._view_shape:            # turned: that shape's zoom
            self._view_shape = shape
            self.apply_view()

    def _key(self):
        """This shape's key in the layout file."""
        return PORTRAIT_KEY if self._shape() == "portrait" else self._shape()

    def apply_view(self):
        """The zoom and pan last used in this shape, else the default."""
        st = self.layout_saved.get("view_" + self._key())
        if st is None and self._shape() == "portrait":
            st = self.old_portrait_zoom()
        self.view.set_view(st or DEFAULT_VIEW)

    def old_portrait_zoom(self):
        """A zoom saved when the portrait video was a thin strip, as the zoom
        that shows the picture at the same size in today's taller video."""
        old = self.layout_saved.get("view_" + OLD_PORTRAIT_KEY)
        v = self.view
        if not old or v.pix.isNull() or v.height() < 1:
            return None
        strip = (self.layout_saved.get(OLD_PORTRAIT_KEY) or OLD_PORTRAIT_SHARE) * (
            self.height() - HANDLE_PX)
        zoom = float(old.get("zoom", 1.0)) * v.fit_scale(h=strip) / v.fit_scale()
        return dict(old, zoom=round(max(1.0, zoom), 3))

    def _view_changed(self):
        st = self.view.view_state()
        if st:
            self.layout_saved["view_" + self._key()] = st
            save_layout(self.layout_saved)

    def _divider_moved(self, pos, index):
        """Remember the reviewer's split for this shape, for next time."""
        sizes = self.split.sizes()
        if sum(sizes) > 0:
            self.layout_saved[self._key()] = round(sizes[0] / sum(sizes), 4)
            save_layout(self.layout_saved)

    # --- the pellet ----------------------------------------------------------
    def _ask(self, text, buttons):
        """A question with the given (label, value) buttons, each big enough
        to tap on a phone; the chosen value (None if closed unanswered)."""
        box = QMessageBox(self)
        box.setText(text)
        chosen = {}
        f = getattr(self, "_f", 17)
        for label, value in buttons:
            b = box.addButton(label, QMessageBox.AcceptRole)
            b.setMinimumSize(round(f * 7), grid_button_px(f))
            chosen[b] = value
        box.exec_()
        return chosen.get(box.clickedButton())

    def _confirm(self, text):
        """Yes / Cancel; only Yes is True."""
        return self._ask(text, [("Yes", True), ("Cancel", False)]) is True

    def _tell(self, text):
        self._ask(text, [("OK", True)])

    def _enable(self, on: bool):
        for w in self.side.findChildren(QPushButton):
            if w is not self.resume_btn:
                w.setEnabled(on)

    def load(self):
        self.stop()
        self.resume_btn.setVisible(False)
        try:
            st = self.session.state()
        except PhoneTriageError as e:
            self._tell(str(e))
            return
        self.S = st
        if st.get("done"):
            self.video_label.setText("")
            self.info.setText("")
            self.sugg.setText(st.get("message", ""))
            self.reach_list.clear()
            self.earlier_btn.setVisible(False)
            self._enable(False)
            return
        self._enable(True)
        self.video_label.setText(st["video"])
        algo = LABEL.get(st["algo_outcome"], st["algo_outcome"] or "no call")
        r = st.get("suggested_reach")
        rs = "no reach suggested"
        if r:
            rs = "reach %s (%s-%s)" % (r.get("reach_id", "?"), r["start"], r["end"])
            if st.get("suggestion_is_earlier_answer"):
                rs += ", the earlier answer"
            elif st.get("checker_suggestion"):
                pass
            elif not st["suggestion_is_algo_call"]:
                rs += ", nearest the interaction"
        text = "Algorithm: outcome %s; %s" % (algo, rs)
        if st.get("flag_reason"):
            text += " - %s" % st["flag_reason"]
        if st.get("checker_suggestion"):
            text += "\n%s" % st["checker_suggestion"]
        self.sugg.setText(text)
        self.earlier_btn.setVisible(bool(st.get("earlier")))
        self.outcome = st.get("outcome_preselected") or None
        d = st.get("default_reach")
        self.causal = None if d is None else {"index": d}
        if st.get("default_typed"):
            self.causal = {"typed": list(st["default_typed"])}
        self.bounds = self._reach_frames(self.causal)
        self.selected = ("typed" if self.causal and self.causal.get("typed")
                         else self.causal["index"] if self.causal
                         else ("none" if self._no_reach() else None))
        self.notes.setPlainText("")
        self.view.reset()
        self._build_outcomes()
        self._render_reaches()
        self.show_frame(st["opening_frame"])
        self.apply_view()
        # A pellet brings its own outcome rows and text: fit again once laid out.
        QTimer.singleShot(0, self.reflow)

    def show_earlier(self):
        """The earlier answer's details, only when asked for."""
        if self.S and self.S.get("earlier"):
            self._tell("\n\n".join(self.S["earlier"]))

    def show_frame(self, n: int):
        if not self.S or self.S.get("done"):
            return
        n = max(self.S["start_frame"], min(self.S["end_frame"], int(n)))
        try:
            self.view.set_frame(self.session.picture(n))
        except PhoneTriageError:
            # The video is no longer open: say so, nothing is lost.
            self._let_go()
            return
        self.cur = n
        # The segment is the one number to read (the tray position to look at
        # for a segmentation problem); the desktop window's word, "Segment".
        self.info.setText(
            "<span style='font-size:%dpx; font-weight:bold'>Segment %d</span>"
            " &nbsp; frames %d-%d &nbsp; on screen <b>%d</b>"
            % (round(self._f * 1.7), self.S["segment_num"], self.S["start_frame"],
               self.S["end_frame"], n))
        self._render_bounds()

    def step(self, d: int):
        self.stop()
        self.show_frame(self.cur + d)

    def toggle_play(self):
        """Play forward at 0.25x, or pause a play."""
        if self.play_timer.isActive():
            self.stop()
            return
        if not self.S or self.S.get("done"):
            return
        self.play_btn.setText("Pause")
        fps = self.S.get("fps") or 60.0
        self.play_timer.start(max(1, int(1000 / (fps * PLAY_SPEED))))

    def stop(self):
        self.play_timer.stop()
        self.play_btn.setText("Play")

    def _play_step(self):
        if not self.S or self.cur >= self.S["end_frame"]:
            self.stop()
            return
        self.show_frame(self.cur + 1)

    # --- reaches -------------------------------------------------------------
    def _reach_frames(self, c):
        if not c:
            return None
        if c.get("typed"):
            return {"start": c["typed"][0], "end": c["typed"][1]}
        r = self.S["reaches"][c["index"]]
        return {"start": r["start"], "end": r["end"]}

    def _no_reach(self):
        return bool(self.S) and self.outcome in self.S["no_reach_outcomes"]

    def _render_reaches(self):
        lst = self.reach_list
        lst.clear()
        off = self._no_reach()
        rows = [("none", "No reach - nothing acted on this pellet", "")]
        for r in self.S["reaches"]:
            tag = ("nearest interaction" if r["likely"]
                   else "" if r["candidate"] else "ruled out as miss")
            if r.get("suggested"):
                tag = "suggested by checker"
            rows.append((r["index"], "Reach %s: %d-%d" % (
                r["reach_id"] if r["reach_id"] is not None else r["index"],
                r["start"], r["end"]), tag))
        if self.causal and self.causal.get("typed"):
            rows.append(("typed", "Added reach: %d-%d" % tuple(self.causal["typed"]),
                         "not detected"))
        for key, label, tag in rows:
            is_causal = ((key == "none" and self.selected == "none") or
                         (self.causal is not None and (
                             (self.causal.get("typed") and key == "typed") or
                             (not self.causal.get("typed") and self.causal["index"] == key))))
            text = label + ("   (%s)" % tag if tag else "")
            if is_causal:
                text += "   - %s" % ("chosen" if key == "none" else "DID IT")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, key)
            if off and key != "none":
                item.setFlags(Qt.NoItemFlags)
            lst.addItem(item)
            if self.selected == key:
                item.setSelected(True)
                lst.scrollToItem(item)
        self.did_btn.setEnabled(not off and self.selected not in (None, "none"))
        for b in (self.start_btn, self.end_btn, self.add_btn):
            b.setEnabled(not off)
        self._render_bounds()

    def _render_bounds(self):
        if not self.causal:
            self.bounds_label.setText("No reach named.")
            return
        f = self.bounds or self._reach_frames(self.causal)
        self.bounds_label.setText("Causal reach frames: %d to %d%s" % (
            f["start"], f["end"], " (added)" if self.causal.get("typed") else ""))

    def _reach_tapped(self, item):
        key = item.data(Qt.UserRole)
        if self._no_reach() and key != "none":
            return
        self.stop()
        self.selected = key
        if key == "none":
            self.causal, self.bounds = None, None
            self.show_frame(self.S["untouched_frame"])
        else:
            f = (self._reach_frames(self.causal) if key == "typed"
                 else self.S["reaches"][key])
            self.show_frame(ta.reach_view_frame(f["start"], self.S, self.S["n_frames"]))
        self._render_reaches()

    def _make_causal(self, key):
        if key == "typed":
            return
        self.causal = {"index": key}
        r = self.S["reaches"][key]
        self.bounds = {"start": r["start"], "end": r["end"]}

    def mark_did(self):
        if self.selected in (None, "none"):
            return
        self._make_causal(self.selected)
        self._render_reaches()

    def _is_causal(self, key) -> bool:
        c = self.causal
        return bool(c) and ((key == "typed" and bool(c.get("typed"))) or
                            (key != "typed" and not c.get("typed") and c["index"] == key))

    def eventFilter(self, obj, e):
        if (e.type() == QEvent.MouseButtonDblClick
                and obj is self.reach_list.viewport()):
            item = self.reach_list.itemAt(e.pos())
            if item is not None:
                self._reach_double_tapped(item)
            return True
        return super().eventFilter(obj, e)

    def _reach_double_tapped(self, item):
        """Double tap (a double-click through Remote Desktop): "This one did
        it" on that reach, or, on the reach already marked, unmark it (no
        reach named). Same rules as the button: nothing while the outcome
        takes no reach, nothing on the "No reach" row."""
        key = item.data(Qt.UserRole)
        if key in (None, "none") or self._no_reach():
            return
        self.selected = key
        if self._is_causal(key):
            self.causal, self.bounds = None, None
            self._render_reaches()
        else:
            self.mark_did()

    def set_edge(self, which):
        if (self.selected not in (None, "none", "typed")
                and not (self.causal and self.causal.get("index") == self.selected)):
            self._make_causal(self.selected)
        if not self.causal:
            self._tell("Pick a reach first, or + to add one.")
            return
        if self.causal.get("typed"):
            self.causal["typed"][0 if which == "start" else 1] = self.cur
            self.bounds = {"start": self.causal["typed"][0], "end": self.causal["typed"][1]}
        else:
            self.bounds = dict(self.bounds or self._reach_frames(self.causal))
            self.bounds[which] = self.cur
        self._render_reaches()

    def add_reach(self):
        e = min(self.S["end_frame"], self.cur + 10)
        self.causal = {"typed": [self.cur, e]}
        self.bounds = {"start": self.cur, "end": e}
        self.selected = "typed"
        self._render_reaches()

    # --- outcome -------------------------------------------------------------
    def _build_outcomes(self):
        while self.outs.count():
            w = self.outs.takeAt(0).widget()
            if w is not None and w is not self.notes:
                w.hide()                 # gone at once, deleted when Qt is idle
                w.setParent(None)
                w.deleteLater()
        self.out_buttons = {}
        choices = self.S["outcome_choices"]
        for i, o in enumerate(choices):
            b = QPushButton(two_lines(LABEL.get(o, o)))
            b.setCheckable(True)
            b.setChecked(o == self.outcome)
            grid_cell(b)
            b.clicked.connect(lambda _=False, o=o: self.pick_outcome(o))
            self.outs.addWidget(b, i // 2, i % 2)
            self.out_buttons[o] = b
        n = len(choices)                 # the notes box: the next free cell
        self.outs.addWidget(self.notes, n // 2, n % 2)
        self.notes.show()

    def pick_outcome(self, o):
        self.outcome = None if (self.outcome == o and self.S["outcome_required"]) else o
        if self._no_reach():
            self.causal, self.bounds, self.selected = None, None, "none"
            self.stop()
            self.show_frame(self.S["untouched_frame"])
        for k, b in self.out_buttons.items():
            b.setChecked(k == self.outcome)
        self._render_reaches()

    # --- save ------------------------------------------------------------------
    def save(self, keep: bool):
        if not self.S or self.S.get("done"):
            return
        if self.S["outcome_required"] and not self.outcome:
            if not self._ask("No outcome picked: the pellet is saved as still open and "
                             "stays in the queue.",
                             [("Pick one", False), ("Save as open", True)]):
                return
        if self._record(keep, advance=True):
            self.load()

    def _record(self, keep: bool, advance: bool) -> bool:
        """Save the pellet on screen as picked; False when nothing was saved
        (refused, or "Take another look")."""
        no = self._no_reach() or not self.causal
        reach = None if no else ({"typed": list(self.causal["typed"])}
                                 if self.causal.get("typed")
                                 else {"index": self.causal["index"]})
        bounds = None if no else (self.bounds or self._reach_frames(self.causal))
        try:
            r = self.session.answer(self.S["segment_num"], self.outcome, reach, bounds,
                                    self.notes.toPlainText(), keep, advance=advance)
        except PhoneTriageError as e:
            self._tell(str(e))
            return False
        if r.get("ask"):
            if self._ask(r["ask"], [("Take another look", False), ("Keep my answer", True)]):
                return self._record(True, advance)
            return False
        for w in r.get("warnings") or []:
            self._tell(w)
        return True

    def send_for_resegmentation(self):
        """The desktop's "Escalate: bad segmentation": what is answered on
        screen is saved first, as the desktop saves before it moves (and a
        "Take another look" stops it, nothing moved); then the whole video
        goes to the re-segmentation queue with the notes as the reason, and
        the next video opens. On the phone it asks "Are you sure?" first (a
        touch beside Save + Next is easy to make by accident); Cancel does
        nothing."""
        if not self.S or self.S.get("done"):
            return
        self.stop()
        if not self._confirm("Are you sure? This sends the whole video to "
                             "re-segmentation."):
            return
        note = self.notes.toPlainText().strip()
        if (self.outcome or note) and not self._record(False, advance=False):
            return
        try:
            r = self.session.send_for_resegmentation(note)
        except PhoneTriageError as e:
            self._tell(str(e))
            self.load()
            return
        self._tell(r["message"])
        self.load()

    def _let_go(self):
        self.stop()
        self.S = None
        self._enable(False)
        self.sugg.setText("The video is no longer open here (let go, or it left the "
                          "queue). Answers already saved are kept.")
        self.resume_btn.setVisible(True)
        self.resume_btn.setEnabled(True)


def group_choices():
    """The command line's choices: no group (every video, in the lab's order)
    and the group shortcuts it offers (queue_groups.shortcut_groups). Any other
    name --group takes is typed into the picker."""
    from mousereach.review.queue_groups import shortcut_groups
    return [("All videos (the lab's order)", None)] + [(n, n) for n in shortcut_groups()]


class GroupPicker(QDialog):
    """Which videos to triage: tap a group, or type any name --group takes.
    A name with no video in the queue is refused, as on the command line."""

    def __init__(self, choices, current, queue, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Which videos?")
        self.queue = Path(queue)
        self.picked, self.chosen = False, None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Triage which videos?"))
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


class PhoneTriageWindow(QTabWidget):
    """The window: Triage | Progress, with Group and Close beside the tabs."""

    def __init__(self, session: TriageSession, counts_path=None, ask_group=False):
        super().__init__()
        from .progress import ProgressPanel
        self.setWindowTitle("Phone Triage")
        self._theme, self._f = theme(), None
        self._apply_size()
        self.session = session
        self.triage = TriagePanel(session)
        self.addTab(self.triage, "Triage")
        self.progress = ProgressPanel(counts_path)
        self.addTab(self.progress, "Progress")
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 0, 0)
        self.group_btn = QPushButton(self._group_text())
        self.group_btn.clicked.connect(self.choose_group)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (self.group_btn, close):
            b.setStyleSheet("min-height: 32px;")
            row.addWidget(b)
        self.setCornerWidget(corner, Qt.TopRightCorner)
        self.last_input = time.time()
        QApplication.instance().installEventFilter(self)
        self.idle_timer = QTimer(self)
        self.idle_timer.timeout.connect(self.idle_check)
        self.idle_timer.start(30 * 1000)
        # Started without a group (a desktop shortcut passes none): ask first.
        QTimer.singleShot(0, self.choose_group if ask_group else self.triage.load)

    def _group_text(self):
        return "Group: %s" % (self.session.group or "all")

    def choose_group(self):
        """The group picker; cancelled at the start, every video is offered."""
        dlg = GroupPicker(group_choices(), self.session.group,
                          self.session.pending_dir, self)
        dlg.resize(int(self.width() * 0.9), int(self.height() * 0.6))
        if dlg.exec_() and dlg.picked:
            self.set_group(dlg.chosen)
        elif self.triage.S is None and self.triage.resume_btn.isHidden():
            self.triage.load()

    def set_group(self, group):
        """Offer only ``group``'s videos (None: all); the open video is let go."""
        self.triage.stop()
        self.session.set_group(group)
        self.group_btn.setText(self._group_text())
        self.setCurrentIndex(0)
        self.triage.load()

    def eventFilter(self, obj, e):
        if e.type() in _INPUT:
            self.last_input = time.time()
        return False

    def idle_check(self, now: Optional[float] = None):
        """Warn five minutes before closing; close after IDLE_CLOSE_S unused."""
        now = time.time() if now is None else now
        busy = self.triage.play_timer.isActive() or self.progress.counting
        idle = 0 if busy else now - max(self.last_input, self.session.last_used)
        if idle >= IDLE_CLOSE_S:
            self.close()
        elif idle >= IDLE_WARN_S:
            self.setTabText(0, "Triage: closing in %d min unless used"
                            % max(1, round((IDLE_CLOSE_S - idle) / 60)))
        else:
            self.setTabText(0, "Triage")

    def _apply_size(self):
        f = text_size(self.width(), self.height())
        if f != self._f:
            self._f = f
            self.setStyleSheet(self._theme + style(f))
            if hasattr(self, "triage"):
                self.triage.set_text_size(f)
                self.triage.reflow()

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
        self.triage.stop()
        self.idle_timer.stop()
        QApplication.instance().removeEventFilter(self)
        self.session.release()
        super().closeEvent(e)


def main(argv=None) -> int:
    from mousereach.review.queue_groups import add_group_arguments
    from mousereach.review.staging import DEFAULT_PENDING_DIR
    parser = argparse.ArgumentParser(
        prog="mousereach-phone-triage",
        description="Phone triage window: answer triage pellets in a phone-shaped "
                    "window (used from a phone over Remote Desktop). Opens full "
                    "screen as whoever runs it.")
    parser.add_argument("--pending-dir", type=Path, default=DEFAULT_PENDING_DIR,
                        help="The triage queue folder (default: the configured one).")
    parser.add_argument("--windowed", action="store_true",
                        help="Open as a phone-sized window instead of full screen.")
    add_group_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.pending_dir is None or not Path(args.pending_dir).is_dir():
        print("Triage queue folder not found: %s" % args.pending_dir)
        return 1
    app = QApplication.instance() or QApplication(sys.argv)
    group = getattr(args, "group", None)
    win = PhoneTriageWindow(TriageSession(Path(args.pending_dir), group=group),
                            ask_group=group is None)
    if args.windowed:
        win.resize(400, 840)
        win.show()
    else:
        win.fill_screen()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

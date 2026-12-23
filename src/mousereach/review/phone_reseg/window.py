"""Phone re-segmentation window: a phone-shaped desktop window for setting a
video's boundaries (``mousereach-phone-reseg``), used from a phone over Remote
Desktop like the phone triage window, whose parts it shares
(review/phone_common.py: video with zoom, sizes, popups, group picker, tabs,
idle close; phone_triage/frames.py: pictures by frame number).

A boundary is the frame where the centre of the dark wall is on the middle of
the slit. What is on file, the edits, the unfinished draft and the save come
from session.ResegSession, which uses the desktop segmentation fixer's own
code; this file only turns them into buttons.

Portrait: the video on top (a thin line marks the slit middle, a marker shows
when the frame on screen is a boundary), then the status line, one pill per
boundary, the steps, the actions with "BOUNDARY HERE" largest, and Notes /
Problem with this video / Skip / Save. Landscape: the video on the left, the
rest on the right.
"""
from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import time
from pathlib import Path
from typing import Optional

from qtpy.QtCore import QPointF, Qt, QTimer
from qtpy.QtGui import QColor, QPen, QPolygonF
from qtpy.QtWidgets import (QApplication, QDialog, QGridLayout, QHBoxLayout, QLabel,
                            QLineEdit, QPlainTextEdit, QPushButton, QScrollArea,
                            QSizePolicy, QSplitter, QVBoxLayout, QWidget)

from mousereach.review import filming_problem as fp
from mousereach.review import hand_cuts as hc

from .. import phone_common
from ..phone_common import (FrameView, PhoneWindow, ask_big, finger_scroll,
                            grid_button_px, save_button_px)
from .session import ResegSession

logger = logging.getLogger(__name__)

# Where this user left the divider and the zoom, per shape.
LAYOUT_FILE = Path.home() / ".mousereach" / "phone_reseg_layout.json"
HANDLE_PX = 24
# A second press of an action button this soon is a lagging double tap.
DOUBLE_TAP_S = 0.4
PLAY_SPEED = 0.25
# The jump to the next boundary stops this many frames before it, so the wall
# is seen arriving (a tray move lasts about 40 frames).
LEAD_FRAMES = 20
# Pictures kept: this far around the frame on screen, and around where the
# next jump will land (phone_triage/frames.py, windowed mode).
NEAR, AHEAD = 400, 200
MAX_PICTURES = 2 * NEAR + 1 + 2 * AHEAD + 1
# A new window of pictures is asked for once the frame has moved this far.
REFILL_AFTER = 150
PER_ROW = 7
FLASH_MS = 500

PILL = {"green": "background: #2d6b1f; color: white;",
        "grey": "background: #5a626c; color: white;",
        "hollow": "background: transparent; color: #8a929c;"}
HERE_STYLE = "background: #2d5016; color: white; font-weight: bold;"


def pill_px(f: int) -> int:
    """A boundary pill's height: a finger target, smaller than a button."""
    return max(44, round(f * 2))


def slit_x_of(bundle: Path, stem: str, video_path: Optional[Path]) -> Optional[float]:
    """The slit middle in the video's own pixels: halfway between the pose's
    two slit edges, as the segmenter takes it. None when there is no pose."""
    try:
        import pandas as pd
        from mousereach.segmentation.v3.apparatus import SLIT_EDGES
        pose = hc.find_pose_file(bundle, stem, video_path.parent if video_path else None)
        if pose is None:
            return None
        df = pd.read_hdf(pose)
        df.columns = ["_".join(str(c) for c in col[1:]) for col in df.columns]
        edges = []
        for part in SLIT_EDGES:
            sure = df[part + "_x"][df[part + "_likelihood"] > 0.9]
            if sure.empty:
                return None
            edges.append(float(sure.median()))
        return sum(edges) / len(edges)
    except Exception as e:
        logger.warning("No slit line for %s: %s", stem, e)
        return None


def _wrapped(text: str, width: int = 30) -> str:
    return "\n".join(textwrap.wrap(text, width)) or text


class PhoneDialog(QDialog):
    """A popup sized for a phone: text, optional fields, big buttons stacked."""

    def __init__(self, parent, title: str, f: int):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.f, self.value = f, None
        self.lay = QVBoxLayout(self)
        self.buttons = {}
        self.text(title)

    def text(self, words: str) -> QLabel:
        label = QLabel(words)
        label.setWordWrap(True)
        self.lay.addWidget(label)
        return label

    def button(self, label: str, value) -> QPushButton:
        b = QPushButton(_wrapped(label))
        b.setMinimumHeight(grid_button_px(self.f))
        b.setAutoDefault(False)
        b.clicked.connect(lambda _=False, v=value: self.pick(v))
        self.buttons[value] = b
        self.lay.addWidget(b)
        return b

    def pick(self, value) -> None:
        self.value = value
        self.accept() if value is not None else self.reject()

    def run(self):
        w = self.parent().window() if self.parent() is not None else None
        if w is not None:
            self.setMinimumWidth(int(w.width() * 0.9))
        return self.value if self.exec_() == QDialog.Accepted else None


class ResegPanel(QWidget):
    """The Re-seg tab: one video's boundaries through ``session``."""

    def __init__(self, session: ResegSession, parent=None):
        super().__init__(parent)
        self.session = session
        self.frames = None
        self.scale = 1.0
        self.slit_x = None
        self.cur = 0
        self.opened = None              # stem of the video on screen
        self.clock = time.monotonic
        self._pressed = {}
        self._window = None             # (centre, jump target) last asked for
        self._direction = 1
        self._f = 17
        self.layout_saved = phone_common.read_layout(LAYOUT_FILE)
        self._view_shape = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_step)
        self.flash_timer = QTimer(self)
        self.flash_timer.setSingleShot(True)
        self.flash_timer.timeout.connect(self._unflash)
        self._build()
        self.set_text_size(17)

    # --- building ----------------------------------------------------------
    def _button(self, text, slot, repeat=False):
        b = QPushButton(text)
        b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        b.setProperty("grid", True)          # the style's touch minimum
        if repeat:
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(500)
            b.setAutoRepeatInterval(150)
        b.clicked.connect(lambda _=False: slot())
        self.all_buttons.append(b)
        return b

    def _build(self):
        self.all_buttons = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.split = QSplitter(Qt.Vertical)
        self.split.setHandleWidth(HANDLE_PX)
        self.split.setChildrenCollapsible(False)
        self.split.splitterMoved.connect(self._divider_moved)
        outer.addWidget(self.split)
        self.view = FrameView()
        self.view.setMinimumSize(80, 80)
        self.view.on_user = self._view_changed
        self.view.overlay = self._draw
        self.split.addWidget(self.view)

        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(6, 2, 6, 2)
        col.setSpacing(5)
        self.inner = inner
        self.status = QLabel("")
        self.status.setWordWrap(True)
        col.addWidget(self.status)
        self.name_label = QLabel("")
        self.name_label.setObjectName("dim")
        self.name_label.setWordWrap(True)
        col.addWidget(self.name_label)
        self.message = QLabel("")
        self.message.setObjectName("note")
        self.message.setWordWrap(True)
        col.addWidget(self.message)

        self.pill_grid = QGridLayout()
        self.pill_grid.setSpacing(4)
        col.addLayout(self.pill_grid)
        self.pills = []

        def row(*buttons, stretches=None):
            h = QHBoxLayout()
            h.setSpacing(6)
            for i, b in enumerate(buttons):
                h.addWidget(b, stretches[i] if stretches else 1)
            col.addLayout(h)

        self.step_buttons = {
            d: self._button("%+d" % d, lambda d=d: self.step(d), repeat=True)
            for d in (-100, -10, -1, 1, 10, 100)}
        row(*self.step_buttons.values())
        self.back_btn = self._button("<< slow", lambda: self.play(-1))
        self.stop_btn = self._button("Stop", self.stop)
        self.fwd_btn = self._button("slow >>", lambda: self.play(1))
        row(self.back_btn, self.stop_btn, self.fwd_btn)
        self.here_btn = self._button("BOUNDARY HERE", self.boundary_here)
        self.here_btn.setStyleSheet(HERE_STYLE)
        row(self.here_btn)
        self.last_btn = self._button("Back to last\nboundary", self.to_last)
        self.next_btn = self._button("Next\nboundary", self.to_next)
        row(self.last_btn, self.next_btn)
        self.right_btn = self._button("This one is right", self.this_is_right)
        self.remove_btn = self._button("Remove this one", self.remove_this)
        keep = self.right_btn.sizePolicy()
        keep.setRetainSizeWhenHidden(True)     # nothing moves under the thumb
        self.right_btn.setSizePolicy(keep)
        row(self.right_btn, self.remove_btn)
        self.undo_btn = self._button("Undo", self.undo)
        self.clear_btn = self._button("Clear all\nboundaries", self.clear_all)
        row(self.undo_btn, self.clear_btn)
        self.notes_btn = self._button("Notes", self.show_notes)
        self.problem_btn = self._button("Problem with\nthis video", self.show_problem)
        self.skip_btn = self._button("Skip", self.skip)
        self.save_btn = self._button("Save", self.save)
        self.save_btn.setObjectName("save")
        row(self.notes_btn, self.problem_btn, self.skip_btn, self.save_btn,
            stretches=(3, 5, 3, 3))
        col.addStretch(1)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(inner)
        finger_scroll(self.scroll)
        self.side = self.scroll
        self.split.addWidget(self.side)

    def set_text_size(self, f: int):
        self._f = f
        for b in self.all_buttons:
            b.setMinimumHeight(grid_button_px(f))
        self.here_btn.setMinimumHeight(save_button_px(f))
        self.here_btn.setStyleSheet(HERE_STYLE + "min-height: %dpx; font-size: %dpx;"
                                    % (save_button_px(f), round(f * 1.5)))
        self.save_btn.setStyleSheet("min-height: %dpx;" % grid_button_px(f))
        for p in self.pills:
            p.setMinimumHeight(pill_px(f))
        if self.opened:
            self.refresh()

    # --- layout ------------------------------------------------------------
    def _shape(self):
        return "landscape" if self.width() > self.height() else "portrait"

    def resizeEvent(self, e):
        self.reflow()
        super().resizeEvent(e)
        QTimer.singleShot(0, self.reflow)      # again once the splitter has its new size

    def reflow(self):
        """Portrait: video on top, taking what the controls leave but never
        less than a third (on a short screen the controls scroll by finger).
        Landscape: video left, controls right."""
        w, h = self.width(), self.height()
        shape = self._shape()
        if shape == "landscape":
            self.split.setOrientation(Qt.Horizontal)
            self.side.setMinimumSize(300, 0)
            total = w - HANDLE_PX
            video = total - int(min(max(w * 0.44, 300), 460))
        else:
            self.split.setOrientation(Qt.Vertical)
            self.side.setMinimumSize(0, 0)
            total = h - HANDLE_PX
            video = max(int(total * 0.33), total - self.inner.sizeHint().height() - 4)
        share = self.layout_saved.get(shape)
        if share:
            video = int(total * share)
        video = max(80, min(video, total - (300 if shape == "landscape" else 80)))
        self.split.setSizes([video, total - video])
        if shape != self._view_shape:
            self._view_shape = shape
            self.apply_view()

    def apply_view(self):
        st = self.layout_saved.get("view_" + self._shape())
        if st:
            self.view.set_view(st)
        else:
            self.view.reset()

    def _view_changed(self):
        st = self.view.view_state()
        if st:
            self.layout_saved["view_" + self._shape()] = st
            phone_common.save_layout(LAYOUT_FILE, self.layout_saved)

    def _divider_moved(self, pos, index):
        sizes = self.split.sizes()
        if sum(sizes) > 0:
            self.layout_saved[self._shape()] = round(sizes[0] / sum(sizes), 4)
            phone_common.save_layout(LAYOUT_FILE, self.layout_saved)

    # --- popups ------------------------------------------------------------
    def _ask(self, text, buttons):
        return ask_big(self, text, buttons, self._f)

    def _confirm(self, text):
        return self._ask(text, [("Yes", True), ("Cancel", False)]) is True

    def _tell(self, text):
        self._ask(text, [("OK", True)])

    def _first_press(self, key) -> bool:
        """False for a second press within DOUBLE_TAP_S."""
        now, before = self.clock(), self._pressed.get(key)
        self._pressed[key] = now
        return before is None or now - before >= DOUBLE_TAP_S

    # --- the video ---------------------------------------------------------
    def load(self):
        """Show the session's open video, opening the next when none is."""
        self.stop()
        if self.session.stem is None and not self.session.next_video():
            self._nothing(self.session.message)
            return
        self._show_video()

    def close_video(self):
        self.stop()
        if self.frames is not None:
            self.frames.close()
            self.frames = None

    def _nothing(self, message):
        self.close_video()
        self.opened = None
        self.view.pix = type(self.view.pix)()
        self.view.update()
        self.status.setText(message or "The queue is empty.")
        self.name_label.setText("")
        self.message.setText("")
        self._set_pills([])
        for b in self.all_buttons:
            b.setEnabled(False)

    def _show_video(self):
        from mousereach.review.phone_triage.frames import FrameSource
        from mousereach.review.triage_answers import display_video
        self.close_video()
        s = self.session
        self.opened = s.stem
        self.slit_x, self.scale, self._window = None, 1.0, None
        for b in self.all_buttons:
            b.setEnabled(True)
        said = []
        if s.draft_loaded:
            said.append("continuing unfinished work")
        if s.problem_words():
            said.append(s.problem_words())
        try:
            if s.video_path is None:
                raise RuntimeError("no video file was found")
            path, self.scale = display_video(s.video_path)
            self.frames = FrameSource(path, max_pictures=MAX_PICTURES)
            self.slit_x = slit_x_of(s.bundle, s.stem, s.video_path)
        except Exception as e:
            logger.warning("Could not open the video of %s: %s", s.stem, e)
            said.append("The video could not be opened (%s). Skip it." % e)
            self.view.pix = type(self.view.pix)()
        self.message.setText(". ".join(said))
        self.show_frame(s.frame)
        self.apply_view()
        QTimer.singleShot(0, self.reflow)

    def _draw(self, p, rect):
        """On the picture: the slit middle, and a marker on a boundary."""
        here = self.cur in self.session.kept_frames()
        k = max(self.view.s, 1.0)
        x = None
        if self.slit_x is not None and self.frames is not None and self.frames.width:
            x = rect.left() + rect.width() * self.slit_x * self.scale / self.frames.width
            pen = QPen(QColor(255, 220, 0, 170), 1)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        if here:
            x = rect.center().x() if x is None else x
            size = 14 / k
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#3ad13a"))
            top = rect.top() + 2 / k
            p.drawPolygon(QPolygonF([QPointF(x - size, top), QPointF(x + size, top),
                                     QPointF(x, top + size * 1.4)]))

    def show_frame(self, n: int):
        if self.opened is None:
            return
        self.cur = self.session.goto(n)
        if self.frames is not None:
            try:
                n_show = min(self.cur, self.frames.n_frames - 1)
                self.view.set_frame(self.frames.picture(n_show))
                self._prefetch(n_show)
            except Exception as e:
                logger.warning("Frame %d could not be shown: %s", self.cur, e)
                self.stop()
                self.message.setText("Frame %d could not be read." % self.cur)
        self.refresh()

    def _prefetch(self, n: int):
        """Pictures around the frame on screen, and around where the next jump
        will land: the predicted next boundary, or one stretch on from here."""
        target = self.session.predicted_next(n)
        if target <= n + NEAR:
            target = n + self.session.typical_spacing()
        target -= LEAD_FRAMES
        w = self._window
        if (w is None or abs(n - w[0]) > REFILL_AFTER
                or abs(target - w[1]) > REFILL_AFTER):
            self._window = (n, target)
            windows = [(n, NEAR)]
            if target < self.frames.n_frames:
                windows.append((target, AHEAD))
            self.frames.prefetch(windows)

    # --- what is said ------------------------------------------------------
    def refresh(self):
        """Status line, pills and which buttons apply, for the frame on screen."""
        s = self.session
        kept = s.kept_frames()
        report = {r["frame"]: r for r in s.spacing_report()}
        k = sum(1 for b in kept if b <= self.cur)
        words = ["Boundary %d of %d" % (k, max(fp.FULL_BOUNDARIES, len(kept))),
                 "frame %d" % self.cur]
        before = s.last_boundary(self.cur)
        if before is not None:
            gap = "%.1f s since the last one (typical %.1f)" % (
                (self.cur - before) / s.fps, s.typical_spacing() / s.fps)
            if report.get(self.cur, {}).get("flag") in ("short", "long"):
                gap = "<span style='color:#ff5a4f'>%s</span>" % gap
            words.append(gap)
        self.status.setText(" | ".join(words))
        saved = "  (saved)" if s.can_undo() and not s.autosave_error else ""
        self.name_label.setText((s.stem or "") + saved)

        here = self._here_entry()
        right = bool(here) and here["origin"] == "algorithm" and here["call"] is None
        self.right_btn.setVisible(right)
        self.remove_btn.setEnabled(self._near() is not None)
        self.undo_btn.setEnabled(s.can_undo())
        self.clear_btn.setEnabled(bool(kept))
        calls = {d["frame"]: d["call"] for d in s.boundaries() if d["call"] != "removed"}
        self._set_pills([("green" if calls.get(f) else "grey",
                          report.get(f, {}).get("flag") in ("short", "long"), f)
                         for f in kept])
        self.view.update()

    def _set_pills(self, kept):
        """One pill per kept boundary, hollow ones up to a full video."""
        n = max(fp.FULL_BOUNDARIES, len(kept))
        if len(self.pills) != n:
            for b in self.pills:
                b.hide()
                self.pill_grid.removeWidget(b)
                b.setParent(None)
                b.deleteLater()
            self.pills = []
            for i in range(n):
                b = QPushButton(str(i + 1))
                b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                b.clicked.connect(lambda _=False, i=i: self.tap_pill(i))
                self.pill_grid.addWidget(b, i // PER_ROW, i % PER_ROW)
                self.pills.append(b)
        for i, b in enumerate(self.pills):
            state, odd, frame = kept[i] if i < len(kept) else ("hollow", False, None)
            here = frame == self.cur
            border = ("3px solid #ff5a4f" if odd else "3px solid white" if here
                      else "2px dashed #6a7380" if state == "hollow"
                      else "2px solid transparent")
            sheet = "%s border: %s; border-radius: 8px; min-height: %dpx; padding: 0;" % (
                PILL[state], border, pill_px(self._f))
            b.setProperty("state", state)
            b.setProperty("odd", odd)
            b.setProperty("frame", frame)
            b.setMinimumHeight(pill_px(self._f))
            if b.styleSheet() != sheet:
                b.setStyleSheet(sheet)
            b.setEnabled(frame is not None)

    def tap_pill(self, i: int):
        kept = self.session.kept_frames()
        if i < len(kept):
            self.stop()
            self.show_frame(kept[i])

    def _near(self) -> Optional[int]:
        """The kept boundary within the override window of this frame."""
        near = [b for b in self.session.kept_frames()
                if abs(b - self.cur) <= self.session.override_window]
        return min(near, key=lambda b: abs(b - self.cur)) if near else None

    def _here_entry(self) -> Optional[dict]:
        """The boundary that is on the frame on screen."""
        return next((d for d in self.session.boundaries()
                     if d["frame"] == self.cur and d["call"] != "removed"), None)

    # --- moving ------------------------------------------------------------
    def step(self, d: int):
        self.stop()
        self.show_frame(self.cur + d)

    def play(self, direction: int):
        """Play backward (-1) or forward (1) at 0.25x."""
        if self.opened is None:
            return
        self._direction = direction
        fps = self.session.fps or 60.0
        self.play_timer.start(max(1, int(1000 / (fps * PLAY_SPEED))))

    def stop(self):
        self.play_timer.stop()

    def _play_step(self):
        before = self.cur
        self.show_frame(self.cur + self._direction)
        if self.cur == before:
            self.stop()

    def to_last(self):
        self.stop()
        f = self.session.last_boundary(self.cur)
        if f is None:
            self.message.setText("No boundary before this frame.")
            return
        self.show_frame(f)

    def to_next(self):
        self.stop()
        f = self.session.next_boundary(self.cur)
        if f is None:
            f = self.session.predicted_next(self.cur) - LEAD_FRAMES
        self.show_frame(f)

    def _jump_on(self, frame: int):
        """To just before where the boundary after ``frame`` is expected."""
        self.show_frame(self.session.predicted_next(frame) - LEAD_FRAMES)

    # --- edits -------------------------------------------------------------
    def _edited(self, r: dict) -> bool:
        """Say a refusal or a failed save; True when the edit was made."""
        if not r["ok"]:
            self.message.setText(r["reason"])
            self._tell(r["reason"])
            return False
        if r["reason"]:
            self._tell("NOT SAVED. %s" % r["reason"])
        return True

    def _number(self, frame: int) -> int:
        return self.session.kept_frames().index(frame) + 1

    def _flash(self):
        self.view.border = "#3ad13a"
        self.view.update()
        self.flash_timer.start(FLASH_MS)

    def _unflash(self):
        self.view.border = None
        self.view.update()

    def boundary_here(self):
        if not self._first_press("here") or self.opened is None:
            return
        self.stop()
        r = self.session.place_here(self.cur)
        if not self._edited(r):
            return
        number = self._number(r["frame"])
        self.message.setText("%s boundary %d here" % (r["action"], number))
        self._flash()
        self._jump_on(r["frame"])

    def this_is_right(self):
        here = self._here_entry()
        if not self._first_press("right") or not here:
            return
        self.stop()
        r = self.session.accept(here["index"])
        if not self._edited(r):
            return
        self.message.setText("boundary %d is right" % self._number(r["frame"]))
        self._flash()
        self._jump_on(r["frame"])

    def remove_this(self):
        near = self._near()
        if not self._first_press("remove") or near is None:
            return
        self.stop()
        at, number = self.cur, self._number(near)
        index = next(d["index"] for d in self.session.boundaries()
                     if d["frame"] == near and d["call"] != "removed")
        self.session.goto(at)
        if self._edited(self.session.remove(index)):
            self.message.setText("removed boundary %d (frame %d)" % (number, near))
            self.show_frame(at)

    def undo(self):
        if not self._first_press("undo") or not self.session.can_undo():
            return
        self.stop()
        r = self.session.undo()
        if self._edited(r):
            self.message.setText("undone")
            self.show_frame(r["frame"])

    def clear_all(self):
        n = len(self.session.kept_frames())
        if not self._first_press("clear") or not n:
            return
        self.stop()
        if not self._confirm("Remove all %d boundaries? Undo brings them back." % n):
            return
        if self._edited(self.session.clear_all()):
            self.message.setText("removed all %d boundaries" % n)
            self.show_frame(self.cur)

    # --- notes, problem ----------------------------------------------------
    def show_notes(self):
        if self.opened is None:
            return
        self.stop()
        d = PhoneDialog(self, "Notes on this video", self._f)
        earlier = self.session.earlier_notes()
        if earlier:
            d.text("Earlier:\n" + "\n".join(str(n) for n in earlier))
        box = QPlainTextEdit(self.session.notes())
        box.setMinimumHeight(3 * grid_button_px(self._f))
        d.lay.addWidget(box)
        d.button("Keep this note", True)
        d.button("Cancel", None)
        if d.run():
            self.session.set_notes(box.toPlainText())

    def _problem_kind(self) -> Optional[str]:
        """Which problem: a kind of filming_problem.CHOICES, "remove", None."""
        d = PhoneDialog(self, "What is wrong with this video?", self._f)
        for kind, text, _ in fp.CHOICES:
            d.button(text, kind)
        if self.session.problem and not self.session.problem.get("from_video"):
            d.button("Remove this answer", "remove")
        d.button("Cancel", None)
        return d.run()

    def _problem_details(self, kind: str):
        """(pellets, note) for ``kind``, None to go back."""
        text, ask = next((t, a) for k, t, a in fp.CHOICES if k == kind)
        d = PhoneDialog(self, text, self._f)
        field = None
        if ask:
            d.text(ask)
            field = QLineEdit()
            field.setMinimumHeight(grid_button_px(self._f))
            d.lay.addWidget(field)
        d.text("Note")
        note = QPlainTextEdit()
        note.setMinimumHeight(2 * grid_button_px(self._f))
        d.lay.addWidget(note)
        d.button("Set it aside" if kind == fp.UNUSABLE else "Save this answer", True)
        d.button("Cancel", None)
        if not d.run():
            return None
        return (field.text().strip() if field else ""), note.toPlainText().strip()

    def show_problem(self):
        if self.opened is None:
            return
        self.stop()
        kind = self._problem_kind()
        if kind is None:
            return
        if kind == "remove":
            r = self.session.set_problem(None)
        else:
            details = self._problem_details(kind)
            if details is None:
                return
            # "Unusable" moves a video for good, so it is carried to the other
            # videos of the recording only from the desktop, which shows them.
            others = [] if kind == fp.UNUSABLE else self.session.others_of_recording()
            r = self.session.set_problem(kind, details[0], details[1], others=others,
                                         close_video=self.close_video)
        if not r["ok"]:
            self._tell(r["reason"])
        elif r["message"]:
            self._tell(r["message"])
        if self.session.stem != self.opened:
            self._after_leaving(r["message"])
        elif self.frames is None:
            self._show_video()                 # let go of for a move that failed
        else:
            if self.session.autosave_error:
                self._tell("NOT SAVED. %s" % self.session.autosave_error)
            self.message.setText(self.session.problem_words() or r["message"])
            self.refresh()

    # --- leaving a video ---------------------------------------------------
    def _after_leaving(self, said: str):
        if self.session.stem is None:
            text = (said + " " if said else "") + "Nothing more in the queue."
            self._nothing(text)
            self._tell(text)
        else:
            self._show_video()
            if said:
                self.message.setText(said + ". " + self.message.text()
                                     if self.message.text() else said)

    def skip(self):
        if not self._first_press("skip") or self.opened is None:
            return
        self.stop()
        if not self.session.skip() and self.session.stem is not None:
            self._tell(self.session.message)
            return
        self._after_leaving("")

    def _ask_all_there_is(self):
        """"This is all the video has": ("all", pellets), ("unfinished", None)
        or None to go back."""
        kept = self.session.kept_frames()
        m = len(kept) - 1
        some = "1 segment" if m == 1 else "%d segments" % m
        d = PhoneDialog(self, "This video has only %s?" % some, self._f)
        look = self.session.check_first()
        if look:
            d.text("Check first: %s." % "; ".join(look))
        d.text("These are segments (for example 2-%d if there is no segment 1)" % (m + 1))
        field = QLineEdit(self.session.all_there_is_guess())
        field.setMinimumHeight(grid_button_px(self._f))
        d.lay.addWidget(field)
        d.button("That is all there is", "all")
        d.button("Save as unfinished, finish later", "unfinished")
        d.button("No, go back and add more", None)
        answer = d.run()
        if answer is None:
            return None
        return answer, field.text().strip() if answer == "all" else None

    def save(self):
        if not self._first_press("save") or self.opened is None:
            return
        self.stop()
        s = self.session
        kept = s.kept_frames()
        args = {"all_there_is": False, "pellets": None, "allow_doubled": False,
                "drop_suggestion": False}
        short = s.needs_all_there_is()
        # What blocks whatever else is answered comes first, as on the desktop.
        blocking = s.can_save(True, short, None, True, True)
        if len(kept) < 2 or blocking:
            self._tell("Not saved.\n\n" + "\n".join(blocking))
            return
        if hc.doubled_cuts(kept):
            reason = next((r for r in s.can_save(True, short, None, False, True)
                           if r not in blocking), "Two cuts are almost on the same frame.")
            if not self._ask(reason + "\n\nSave anyway?",
                             [("Go back", False), ("Save anyway", True)]):
                return
            args["allow_doubled"] = True
        if short:
            answer = self._ask_all_there_is()
            if answer is None:
                return
            if answer[0] == "unfinished":
                self._save(finished=False)
                return
            args["all_there_is"], args["pellets"] = True, answer[1]
        if s.problem and s.problem.get("from_video"):
            if not self._confirm("%s\n\nSave this video WITHOUT it?" % s.problem_words()):
                return
            args["drop_suggestion"] = True
        reasons = s.can_save(True, **args)
        if reasons:
            self._tell("Not saved.\n\n" + "\n".join(reasons))
            return
        self._save(finished=True, **args)

    def _save(self, **args):
        # let go of the file first: a released video is moved by the watcher
        self.close_video()
        r = self.session.save(**args)
        if not r["saved"]:
            self._show_video()
            self._tell("Not saved.\n\n" + "\n".join(r["reasons"]))
            return
        self._tell(r["message"])
        self._after_leaving(r["short"])


class PhoneResegWindow(PhoneWindow):
    """The window: Re-seg | Progress, with Group and Close beside the tabs."""

    TITLE, TAB = "Phone Re-segmentation", "Re-seg"
    QUESTION = "Re-segment which videos?"

    def __init__(self, session: ResegSession, counts_path=None, ask_group=False):
        super().__init__(session, lambda: ResegPanel(session), counts_path, ask_group)

    def queue_dir(self):
        return self.session.queue_dir

    def has_video(self) -> bool:
        return self.panel.opened is not None

    def busy(self) -> bool:
        return self.panel.play_timer.isActive() or super().busy()

    def closeEvent(self, e):
        # the reader first: an open video file cannot be moved
        self.panel.close_video()
        super().closeEvent(e)


def main(argv=None) -> int:
    from mousereach.config import Paths
    from mousereach.review.queue_groups import add_group_arguments
    parser = argparse.ArgumentParser(
        prog="mousereach-phone-reseg",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Phone re-segmentation window: set a video's segment boundaries from\n"
                    "a phone (over Remote Desktop). Opens full screen as whoever runs it,\n"
                    "on the next video of the re-segmentation queue. Every change is kept\n"
                    "in the video's unfinished draft, the one the desktop fixer uses;\n"
                    "Save writes what the desktop fixer's Save writes.",
        epilog="Example: mousereach-phone-reseg --windowed --group ABC")
    parser.add_argument("--pending-dir", type=Path, default=getattr(Paths, "DEEP_REVIEW", None),
                        help="The re-segmentation queue folder (default: the configured one).")
    parser.add_argument("--windowed", action="store_true",
                        help="Open as a phone-sized window instead of full screen.")
    add_group_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.pending_dir is None or not Path(args.pending_dir).is_dir():
        print("Re-segmentation queue folder not found: %s" % args.pending_dir)
        return 1
    app = QApplication.instance() or QApplication(sys.argv)
    group = getattr(args, "group", None)
    win = PhoneResegWindow(ResegSession(Path(args.pending_dir), group=group),
                           ask_group=group is None)
    if args.windowed:
        win.resize(400, 840)
        win.show()
    else:
        win.fill_screen()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

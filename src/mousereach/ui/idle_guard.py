"""A tool window closes itself after it has sat unused for a while.

WHY: an open tool that nobody is using still holds memory (a loaded video, a
queue of bundles), and on a shared machine that is memory other people need.
So every MouseReach window closes itself after 30 minutes without activity.

THE RULE
--------
* The clock runs ONLY while the tool is idle. Loading a video, a scan, a
  pipeline run, a save, any background worker and any busy state of the tool
  count as activity, so a person who is waiting on the tool is never closed
  out: the 30 minutes start when the tool has completely finished what it was
  doing (``busy``, ``busy_during``, ``BusyThread`` below mark such work).
* Activity is a key press, a mouse click, the wheel, the mouse moving, or a
  finger or pen touch in any of the tool's windows, and any busy state. Every window of the process is
  watched, so a tool that opens a second window (the review queues open their
  review windows) is one tool.
* Two minutes before closing, a dialog says the tool will close for
  inactivity, that work that is not saved will be lost, and offers "Keep
  open". Any activity also cancels it.
* The tool never closes while one of its own modal dialogs is waiting for an
  answer; the 30 minutes start again once it is answered.
* Closing asks nothing and saves no answers: a person's unsaved answers and
  edits are lost (the warning says so). One exception: the fix-segmentation
  window keeps unsaved cuts as unfinished cuts (``before_idle_close``).
* One line is written to the tool's log when it closes for inactivity.
* The length and the warning lead are lab settings (``idle_timeout_minutes``,
  default 30, and ``idle_warning_minutes``, default 2, read with
  ``config.lab_setting``); 0 minutes switches the whole thing off.

HOW: ``install(tool_name)`` (or ``run_app(tool_name)``, which installs and then
runs the napari event loop) puts one application-wide event filter on the Qt
application and one single-shot timer. The filter only stores the time of the
last activity; the timer wakes every few seconds, compares two numbers and goes
back to sleep, so nothing is polled and nothing is busy-waited. The clock is
injectable (``clock=``) so the logic is tested without waiting.

This module does not import Qt until a guard is installed, so the busy-state
helpers can be used anywhere. The watcher daemon and the non-GUI commands
never install a guard.

ASCII only in every message: it can reach the Windows console.
"""

import contextlib
import functools
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

SETTING_TIMEOUT = "idle_timeout_minutes"
SETTING_WARNING = "idle_warning_minutes"
DEFAULT_TIMEOUT_MINUTES = 30.0
DEFAULT_WARNING_MINUTES = 2.0

# The timer wakes this often while the tool is idle and not yet near the
# warning (one clock read and one compare each time).
TICK_S = 15.0
# While the warning is on screen it counts down once a second.
WARNING_TICK_S = 1.0
# A wake-up this much later than planned means the window's thread was blocked
# (a long load that was not marked busy, the machine asleep): that is not idle.
LAG_SLACK_S = 10.0
# A warning is on screen at least this long before the tool closes, even when
# the clock jumped past the time-out.
MIN_WARNING_VISIBLE_S = 5.0
# The warning lead never goes below this many seconds.
MIN_WARNING_S = 10.0


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def read_settings(getter: Optional[Callable] = None):
    """(timeout_seconds, warning_seconds) from the lab settings.

    ``getter(key, default)`` is ``config.lab_setting`` unless given. A missing
    or unusable value (not a number, negative) gives the default; 0 for the
    time-out switches the guard off. The warning lead is kept between 10
    seconds and half the time-out."""
    if getter is None:
        try:
            from mousereach.config import lab_setting as getter
        except Exception:                      # not configured: defaults
            def getter(key, default=None):
                return default

    def minutes(key, default):
        try:
            value = getter(key, None)
        except Exception:
            value = None
        if value is None or isinstance(value, bool):
            return default
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        if value != value or value < 0:
            return default
        return value

    timeout_s = minutes(SETTING_TIMEOUT, DEFAULT_TIMEOUT_MINUTES) * 60.0
    warning_s = minutes(SETTING_WARNING, DEFAULT_WARNING_MINUTES) * 60.0
    if timeout_s > 0:
        warning_s = max(MIN_WARNING_S, min(warning_s, timeout_s / 2.0))
    return timeout_s, warning_s


# ---------------------------------------------------------------------------
# Busy states
# ---------------------------------------------------------------------------

class BusyCounter:
    """The tool's busy states: every running load, scan, pipeline run, save or
    worker holds one token. Thread-safe. A listener is called (with no
    argument) whenever a state begins or ends, so the guard restarts its idle
    clock at the moment the last work finishes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._open = {}
        self._next = 1
        self._listeners = []

    def begin(self, reason: str = "") -> int:
        with self._lock:
            token = self._next
            self._next += 1
            self._open[token] = reason
        self._notify()
        return token

    def end(self, token) -> None:
        with self._lock:
            known = self._open.pop(token, None) is not None
        if known:
            self._notify()

    def count(self) -> int:
        with self._lock:
            return len(self._open)

    def reasons(self):
        with self._lock:
            return sorted(self._open.values())

    def add_listener(self, fn) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn) -> None:
        try:
            self._listeners.remove(fn)
        except ValueError:
            pass

    def _notify(self) -> None:
        for fn in list(self._listeners):
            try:
                fn()
            except Exception:
                logger.debug("idle guard listener failed", exc_info=True)


_BUSY = BusyCounter()


def begin_busy(reason: str = "") -> int:
    """Mark the start of work the tool itself is doing. Pair with end_busy."""
    return _BUSY.begin(reason)


def end_busy(token) -> None:
    _BUSY.end(token)


def busy_count() -> int:
    return _BUSY.count()


@contextlib.contextmanager
def busy(reason: str = ""):
    """``with busy("loading a video"):`` -- the tool is not idle inside it."""
    token = _BUSY.begin(reason)
    try:
        yield
    finally:
        _BUSY.end(token)


def busy_during(reason: str):
    """Decorator: the tool is busy while the function runs.

    WHY the argument trimming: these are methods that buttons are connected
    to. Qt hands a slot every argument its signal carries (``clicked`` gives
    a bool), and drops the extra ones only for a function whose own
    signature takes fewer. A wrapper that takes ``*args`` would receive the
    extra bool and pass it on, so the wrapper drops what the wrapped function
    cannot take, exactly as Qt would have."""
    def wrap(fn):
        code = getattr(fn, "__code__", None)
        limit = None
        if code is not None and not code.co_flags & 0x04:     # no *args
            limit = code.co_argcount

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            if limit is not None and len(args) > limit:
                args = args[:limit]
            with busy(reason):
                return fn(*args, **kwargs)
        return inner
    return wrap


class BusyThread(threading.Thread):
    """A thread that holds a busy state from the moment it is started until
    its target returns (or raises), however it ends. Used wherever a tool
    starts a background worker."""

    def __init__(self, *args, reason: str = "background work", **kwargs):
        super().__init__(*args, **kwargs)
        self._busy_reason = reason
        self._busy_token = None

    def start(self):
        # Begun here, on the starting thread, so there is no gap in which the
        # work has begun and the tool still looks idle.
        self._busy_token = _BUSY.begin(self._busy_reason)
        try:
            super().start()
        except BaseException:
            _BUSY.end(self._busy_token)
            raise

    def run(self):
        try:
            super().run()
        finally:
            _BUSY.end(self._busy_token)


# ---------------------------------------------------------------------------
# The guard (logic: no Qt)
# ---------------------------------------------------------------------------

def _clock_text(seconds: float) -> str:
    seconds = max(0, int(seconds + 0.999))
    return "%d:%02d" % (seconds // 60, seconds % 60)


def _minutes_text(seconds: float) -> str:
    minutes = seconds / 60.0
    if abs(minutes - round(minutes)) < 0.05:
        return "%d minute%s" % (round(minutes), "" if round(minutes) == 1 else "s")
    return "%.1f minutes" % minutes


def default_log_path() -> Path:
    """Where the one-line close notes go: next to the person's own settings
    file (~/.mousereach/)."""
    try:
        from mousereach.config import config_file_path
        return Path(config_file_path()).parent / "idle_close.log"
    except Exception:
        return Path.home() / ".mousereach" / "idle_close.log"


class IdleGuard:
    """Decides when a tool has been idle long enough to warn and to close.

    Everything that touches a clock, a dialog, the windows or the log is
    passed in, so the tests run it with a fake clock and fake windows.

    ``tick()`` is the whole decision and may be called at any time. Its return
    value says what it did: 'off', 'busy', 'idle', 'warned' or 'closed'.
    """

    def __init__(self, tool_name: str, timeout_s: float, warning_s: float, *,
                 clock: Callable[[], float] = time.monotonic,
                 busy_counter: Optional[BusyCounter] = None,
                 modal_open: Optional[Callable[[], bool]] = None,
                 show_warning: Optional[Callable] = None,
                 close_fn: Optional[Callable] = None,
                 log_fn: Optional[Callable[[str], None]] = None):
        self.tool_name = tool_name
        self.timeout_s = float(timeout_s)
        self.warning_s = float(warning_s)
        self._clock = clock
        self._busy = busy_counter if busy_counter is not None else _BUSY
        self._modal_open = modal_open or (lambda: False)
        self._show_warning = show_warning
        self._close_fn = close_fn or (lambda guard: None)
        self._log_fn = log_fn or (lambda line: logger.warning(line))
        self._last = clock()
        self._warning = None
        self._warned_at = None
        self.closed = False
        self.next_delay_s = TICK_S
        self._expected_at = None
        # The moment any busy state begins or ends counts as activity, so the
        # idle clock starts at the moment the last work finishes.
        self._busy.add_listener(self.note_activity)

    def detach(self) -> None:
        """Stop listening to busy states (the guard is done)."""
        self._busy.remove_listener(self.note_activity)

    # -- activity ----------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.timeout_s > 0

    def note_activity(self) -> None:
        """Restart the idle clock. Safe from any thread (stores one number)."""
        self._last = self._clock()

    def on_user_activity(self) -> None:
        """A key, click, wheel or mouse move in a window of the tool (GUI
        thread): restart the clock and take the warning away."""
        self._last = self._clock()
        if self._warned_at is not None:
            self._hide_warning()

    def keep_open(self) -> None:
        """The warning's "Keep open" button."""
        self.on_user_activity()

    def seconds_idle(self) -> float:
        return self._clock() - self._last

    def check_lag(self) -> bool:
        """True (and counts as activity) when the wake-up came much later than
        planned: the window's thread was blocked, so the tool was busy."""
        now = self._clock()
        late = (self._expected_at is not None
                and now - self._expected_at > LAG_SLACK_S)
        if late:
            self._last = now
        return late

    # -- the decision ------------------------------------------------------

    def tick(self) -> str:
        if self.closed or not self.enabled:
            return "off"
        now = self._clock()
        if self._busy.count() > 0 or self._safe_modal_open():
            # The tool is working, or waiting for an answer about data: the
            # clock starts again once that is over.
            self._last = now
            self._hide_warning()
            self.next_delay_s = TICK_S
            self._expected_at = now + self.next_delay_s
            return "busy"
        idle = now - self._last
        if idle >= self.timeout_s and self._warned_at is not None \
                and now - self._warned_at >= MIN_WARNING_VISIBLE_S:
            self._close(idle)
            return "closed"
        if idle >= self.timeout_s - self.warning_s:
            self._warn(max(0.0, self.timeout_s - idle), now)
            self.next_delay_s = WARNING_TICK_S
            self._expected_at = now + self.next_delay_s
            return "warned"
        self._hide_warning()
        self.next_delay_s = max(1.0, min(TICK_S, self.timeout_s - self.warning_s - idle))
        self._expected_at = now + self.next_delay_s
        return "idle"

    # -- pieces ------------------------------------------------------------

    def _safe_modal_open(self) -> bool:
        try:
            return bool(self._modal_open())
        except Exception:
            return False

    def _warn(self, seconds_left: float, now: float) -> None:
        if self._warned_at is None:
            self._warned_at = now
        text = warning_text(self.tool_name, seconds_left, self.timeout_s)
        if self._warning is None and self._show_warning is not None:
            try:
                self._warning = self._show_warning(self)
            except Exception:
                logger.exception("the idle warning could not be shown")
                self._warning = None
        if self._warning is not None:
            try:
                self._warning.update(seconds_left, text)
            except Exception:
                logger.debug("idle warning update failed", exc_info=True)

    def _hide_warning(self) -> None:
        self._warned_at = None
        warning, self._warning = self._warning, None
        if warning is not None:
            try:
                warning.close()
            except Exception:
                logger.debug("idle warning close failed", exc_info=True)

    def _close(self, idle: float) -> None:
        self.closed = True
        warning, self._warning = self._warning, None
        if warning is not None:
            try:
                warning.close()
            except Exception:
                pass
        line = ("MouseReach %s closed for inactivity: no activity for %s."
                % (self.tool_name, _minutes_text(idle)))
        try:
            self._log_fn(line)
        except Exception:
            logger.debug("idle close line could not be written", exc_info=True)
        try:
            self._close_fn(self)
        except Exception:
            logger.exception("closing the tool for inactivity failed")


def warning_text(tool_name: str, seconds_left: float, timeout_s: float) -> str:
    """What the warning says. ASCII only."""
    return (
        "MouseReach (%s) has not been used for %s and will close in %s "
        "to free the computer's memory.\n\n"
        "Work that is not saved will be lost.\n\n"
        "Press \"Keep open\" (or just keep working) to stay open."
        % (tool_name, _minutes_text(timeout_s - seconds_left), _clock_text(seconds_left)))


# ---------------------------------------------------------------------------
# Qt side
# ---------------------------------------------------------------------------

def _activity_types():
    from qtpy.QtCore import QEvent
    types = [
        QEvent.KeyPress, QEvent.KeyRelease, QEvent.Shortcut,
        QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
        QEvent.MouseButtonDblClick, QEvent.MouseMove, QEvent.Wheel,
    ]
    # A finger or a pen (a reviewer working from a phone or tablet over Remote
    # Desktop). The video canvas takes touches for its own pinch zoom, and Qt
    # makes no mouse event out of a touch that a widget took, so these are
    # named here: otherwise zooming and dragging the picture by finger would
    # not count as use.
    for name in ("TouchBegin", "TouchUpdate", "TouchEnd",
                 "TabletPress", "TabletMove", "TabletRelease", "NativeGesture"):
        kind = getattr(QEvent, name, None)
        if kind is not None:
            types.append(kind)
    return frozenset(types)


def make_activity_filter(guard: IdleGuard):
    """The application-wide event filter. It only records that something
    happened; it never consumes an event."""
    from qtpy.QtCore import QEvent, QObject

    types = _activity_types()
    move = QEvent.MouseMove

    class _ActivityFilter(QObject):
        def __init__(self):
            super().__init__()
            self._last_pos = None

        def eventFilter(self, obj, event):          # noqa: N802 (Qt name)
            try:
                kind = event.type()
                if kind not in types:
                    return False
                if kind == move:
                    # A window that appears under a still mouse makes Qt
                    # send a move to the same place: not a person.
                    try:
                        pos = event.globalPos()
                        key = (pos.x(), pos.y())
                    except Exception:
                        key = None
                    if key is not None and key == self._last_pos:
                        return False
                    self._last_pos = key
                guard.on_user_activity()
            except Exception:
                pass
            return False

    return _ActivityFilter()


class _WarningBox:
    """The two-minute warning: a window that does not block the tool (its own
    timer must keep running), with a "Keep open" button. A plain dialog, not a
    QMessageBox: showing a QMessageBox without running it modally is not
    reliable on every Qt platform."""

    def __init__(self, guard: IdleGuard):
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPushButton,
                                    QVBoxLayout)
        box = QDialog()
        box.setWindowTitle("MouseReach will close")
        box.setWindowModality(Qt.NonModal)
        box.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        box.setMinimumWidth(420)
        label = QLabel()
        label.setWordWrap(True)
        label.setTextFormat(Qt.PlainText)
        keep = QPushButton("Keep open")
        keep.setDefault(True)
        keep.clicked.connect(guard.keep_open)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(keep)
        layout = QVBoxLayout(box)
        layout.addWidget(label)
        layout.addLayout(row)
        box.finished.connect(lambda *_: guard.keep_open())
        self._box = box
        self._label = label
        self._keep = keep
        self._shown = False

    def update(self, seconds_left: float, text: str) -> None:
        if self._box is None:
            return
        self._label.setText(text)
        if not self._shown:
            self._shown = True
            self._box.show()
            self._box.raise_()

    def close(self) -> None:
        box, self._box = self._box, None
        if box is not None:
            try:
                box.finished.disconnect()
            except Exception:
                pass
            box.hide()
            box.deleteLater()


def close_all_windows(app) -> None:
    """Close every window of the process and end the event loop. The windows
    are closed from code (not by the person), so napari asks nothing.

    A panel with a ``before_idle_close`` method, in a window still on screen,
    is told first: the one thing kept is what that tool already has a way to
    keep unasked (the fix-segmentation window's unfinished cuts)."""
    for widget in list(getattr(app, "allWidgets", list)()):
        hook = getattr(widget, "before_idle_close", None)
        try:
            if callable(hook) and widget.window().isVisible():
                hook()
        except Exception:
            logger.warning("before closing for inactivity", exc_info=True)
    for widget in list(app.topLevelWidgets()):
        try:
            if widget.isVisible():
                widget.close()
        except Exception:
            logger.debug("a window did not close", exc_info=True)
    app.quit()


_GUARD: Optional["_Installed"] = None


class _Installed:
    """The guard plus the Qt objects that drive it."""

    def __init__(self, guard: IdleGuard, app, log_path: Optional[Path]):
        from qtpy.QtCore import QTimer
        self.guard = guard
        self.app = app
        self.log_path = log_path
        self.filter = make_activity_filter(guard)
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._wake)
        app.installEventFilter(self.filter)
        app.aboutToQuit.connect(self.stop)
        self._wake_first()

    def _wake_first(self):
        self.guard._expected_at = None
        self.timer.start(int(TICK_S * 1000))

    def _wake(self):
        guard = self.guard
        guard.check_lag()
        guard.tick()
        if guard.closed:
            self.timer.stop()
        else:
            self.timer.start(max(250, int(guard.next_delay_s * 1000)))

    def stop(self):
        try:
            self.timer.stop()
            self.app.removeEventFilter(self.filter)
        except Exception:
            pass
        self.guard.detach()


def _write_log_line(path: Optional[Path], line: str) -> None:
    logger.warning(line)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="ascii", errors="replace") as fh:
            fh.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), line))
    except OSError:
        pass                      # the logger line above already said it


def install(tool_name: str, *, app=None, settings=None, clock=None,
            log_path=None, show_warning=None, close_fn=None, modal_open=None):
    """Put the idle guard on this process's Qt application. Returns the
    IdleGuard, or None when it is switched off (time-out 0), when there is no
    Qt application, or when it could not be installed (a tool must never fail
    to open because of this). Installing twice returns the first guard: one
    guard serves every window of the process.

    ``settings`` is (timeout_seconds, warning_seconds); by default the lab
    settings are read. The other keywords are for tests."""
    global _GUARD
    try:
        if _GUARD is not None and not _GUARD.guard.closed:
            return _GUARD.guard
        timeout_s, warning_s = settings if settings is not None else read_settings()
        if timeout_s <= 0:
            return None
        if app is None:
            from qtpy.QtWidgets import QApplication
            app = QApplication.instance()
        if app is None:
            return None
        path = log_path if log_path is not None else default_log_path()
        def modal():
            from qtpy.QtWidgets import QApplication
            return QApplication.activeModalWidget() is not None

        guard = IdleGuard(
            tool_name, timeout_s, warning_s,
            clock=clock or time.monotonic,
            modal_open=modal_open or modal,
            show_warning=show_warning or _WarningBox,
            close_fn=close_fn or (lambda g: close_all_windows(app)),
            log_fn=lambda line: _write_log_line(path, line))
        _GUARD = _Installed(guard, app, path)
        return guard
    except Exception:
        logger.exception("the idle guard could not be installed; the tool runs without it")
        return None


def uninstall() -> None:
    """Take the guard off (tests; a tool never needs this)."""
    global _GUARD
    if _GUARD is not None:
        _GUARD.stop()
        _GUARD = None


def run_app(tool_name: str) -> None:
    """What every tool entry point calls instead of ``napari.run()``: install
    the idle guard, then run the event loop."""
    import napari
    install(tool_name)
    napari.run()

"""A tool in use is never closed; an unused one warns, then closes at 30 minutes.

WHY: the lab rule is that a tool closes itself after 30 minutes without
activity, that the clock runs only while the tool is idle (a person scrubbing
a video, typing a note or waiting on a load or a run is using it), that a
warning comes first, and that nothing is saved on the way out. These tests
drive the installed guard (ui/idle_guard.py) with real Qt input on real
widgets (a napari window's frame slider, a text box), real worker threads and
the lab's own default times, on a clock that is moved by hand.

No test waits and none touches a folder outside tmp_path. Qt runs on the
offscreen platform.
"""
import ast
import os
import re
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mousereach.ui import idle_guard as ig  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "src" / "mousereach"
MINUTE = 60.0


class Clock:
    def __init__(self):
        self.t = 5000.0

    def __call__(self):
        return self.t


class Warning_:
    def __init__(self, guard):
        self.texts = []
        self.closed = False

    def update(self, seconds_left, text):
        self.texts.append(text)

    def close(self):
        self.closed = True


class Tool:
    """The guard as a tool installs it (application-wide filter, the lab's
    default 30 and 2 minutes), with a hand-moved clock and recorders in place
    of the warning window and of closing the windows."""

    def __init__(self, app, tmp_path):
        self.app = app
        self.clock = Clock()
        self.warnings = []
        self.closes = []
        self.log = tmp_path / "idle_close.log"

        def show(guard):
            self.warnings.append(Warning_(guard))
            return self.warnings[-1]

        # The defaults, read the way a tool reads them when no setting is made.
        settings = ig.read_settings(lambda key, default=None: default)
        self.guard = ig.install(
            "Test Tool", app=app, settings=settings, clock=self.clock,
            log_path=self.log, show_warning=show,
            close_fn=self.closes.append, modal_open=lambda: False)
        assert self.guard is not None
        self.installed = ig._GUARD

    def wait(self, seconds):
        """Time passes with nobody at the tool; the guard's timer wakes on
        time and decides. Returns what it decided."""
        self.clock.t += seconds
        self.guard._expected_at = self.clock.t
        return self.guard.tick()

    def warned(self):
        return bool(self.warnings) and not self.warnings[-1].closed


@pytest.fixture
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    application = QApplication.instance() or QApplication([])
    ig.uninstall()
    yield application
    ig.uninstall()


@pytest.fixture
def tool(app, tmp_path):
    return Tool(app, tmp_path)


# ---------------------------------------------------------------------------
# Unused: a warning first, then closed at 30 minutes
# ---------------------------------------------------------------------------

def test_the_lab_defaults_are_30_minutes_with_a_warning_2_minutes_before(tool):
    assert tool.guard.timeout_s == 30 * MINUTE
    assert tool.guard.warning_s == 2 * MINUTE


def test_an_unused_tool_warns_at_28_minutes_and_closes_at_30(tool):
    seen = []
    for _ in range(27):
        seen.append(tool.wait(MINUTE))
    assert set(seen) == {"idle"} and not tool.warnings      # 27 quiet minutes
    assert tool.wait(MINUTE - 1) == "idle"                  # 27:59
    assert tool.wait(1) == "warned"                         # 28:00
    assert tool.warned() and tool.closes == []
    text = tool.warnings[0].texts[-1]
    assert "not saved will be lost" in text and "Keep open" in text
    assert "will close in 2:00" in text
    assert tool.wait(2 * MINUTE - 1) == "warned"            # 29:59: still open
    assert tool.closes == []
    assert tool.wait(1) == "closed"                         # 30:00
    assert tool.closes == [tool.guard]
    line = tool.log.read_text(encoding="ascii")
    assert line.count("closed for inactivity: no activity for 30 minutes") == 1


def test_the_tool_is_never_closed_without_the_warning_having_been_shown(tool):
    """Even when the clock jumps straight past 30 minutes (the machine was
    asleep), the first thing that happens is the warning."""
    assert tool.wait(45 * MINUTE) == "warned"
    assert tool.closes == []


def test_a_closed_tool_is_closed_once(tool):
    tool.wait(28 * MINUTE)
    tool.wait(2 * MINUTE)
    assert tool.wait(60 * MINUTE) == "off"
    assert len(tool.closes) == 1


# ---------------------------------------------------------------------------
# Scrubbing a video is use
# ---------------------------------------------------------------------------

@pytest.fixture
def viewer(app):
    import numpy as np
    napari = pytest.importorskip("napari")
    v = napari.Viewer(show=True)
    v.add_image(np.zeros((200, 16, 16), dtype="uint8"))     # a 200-frame video
    v.window._qt_window.resize(900, 700)
    app.processEvents()
    yield v
    try:
        v.close()
    except Exception:
        pass
    app.processEvents()


def frame_slider(viewer):
    return viewer.window._qt_viewer.dims.slider_widgets[0].slider


def drag(app, widget, x_from, x_to):
    """Press the left button on the widget, drag it sideways, let go."""
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest
    y = max(1, widget.height() // 2)
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, QPoint(x_from, y))
    for x in range(x_from, x_to, 1 if x_to >= x_from else -1):
        QTest.mouseMove(widget, QPoint(x, y))
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, QPoint(x_to, y))
    app.processEvents()


def test_dragging_the_frame_slider_of_a_real_video_window_is_activity(tool, viewer):
    slider = frame_slider(viewer)
    assert slider.isVisible() and slider.width() > 40
    tool.wait(20 * MINUTE)
    assert tool.guard.seconds_idle() == 20 * MINUTE
    before = viewer.dims.current_step[0]
    drag(tool.app, slider, 5, slider.width() - 5)
    assert tool.guard.seconds_idle() == 0
    assert viewer.dims.current_step[0] != before            # the video did move


def test_a_person_who_only_scrubs_for_three_hours_is_never_warned(tool, viewer):
    slider = frame_slider(viewer)
    right = slider.width() - 5
    for turn in range(18):                                  # every 10 minutes
        assert tool.wait(10 * MINUTE) == "idle"
        drag(tool.app, slider, 5, right) if turn % 2 == 0 else drag(tool.app, slider, right, 5)
    assert tool.warnings == [] and tool.closes == []


def test_stepping_frames_with_the_keyboard_and_the_wheel_is_activity(tool, viewer):
    from qtpy.QtCore import QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtTest import QTest
    canvas = viewer.window._qt_viewer.canvas.native
    tool.wait(15 * MINUTE)
    QTest.keyClick(canvas, Qt.Key_Right)
    assert tool.guard.seconds_idle() == 0
    tool.wait(15 * MINUTE)
    wheel = QWheelEvent(QPointF(8, 8), QPointF(8, 8), QPoint(0, 0), QPoint(0, 120),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    tool.app.sendEvent(canvas, wheel)
    assert tool.guard.seconds_idle() == 0
    assert tool.warnings == []


def test_scrubbing_while_the_warning_is_up_takes_it_away_and_restarts_30_minutes(tool, viewer):
    slider = frame_slider(viewer)
    assert tool.wait(29 * MINUTE) == "warned"
    drag(tool.app, slider, 5, slider.width() - 5)
    assert not tool.warned()
    assert tool.wait(27 * MINUTE) == "idle"                 # a full new 30 minutes
    assert tool.wait(MINUTE) == "warned"
    assert tool.closes == []


def test_a_finger_on_the_video_is_activity(tool, viewer):
    """A reviewer on a phone or tablet: the canvas takes the touch for its own
    zoom, so no mouse event follows; the touch itself has to count."""
    from qtpy.QtCore import QEvent
    canvas = viewer.window._qt_viewer.canvas.native
    filt = tool.installed.filter

    class Touch:
        def __init__(self, kind):
            self._kind = kind

        def type(self):
            return self._kind

    for kind in (QEvent.TouchBegin, QEvent.TouchUpdate, QEvent.TouchEnd,
                 QEvent.TabletPress, QEvent.TabletMove):
        tool.wait(5 * MINUTE)
        assert filt.eventFilter(canvas, Touch(kind)) is False    # never consumed
        assert tool.guard.seconds_idle() == 0, kind


def test_a_video_that_only_plays_is_not_a_person(tool, viewer):
    """Frames advanced by the tool's own playback timer, nobody at the mouse
    or keyboard: the 30 minutes run on (docs/REVIEW_TOOLS.md says so)."""
    tool.wait(10 * MINUTE)
    for frame in range(1, 60):
        viewer.dims.set_current_step(0, frame)
        tool.app.processEvents()
    assert tool.guard.seconds_idle() == 10 * MINUTE


# ---------------------------------------------------------------------------
# Typing is use
# ---------------------------------------------------------------------------

def test_typing_a_note_is_activity_and_every_letter_arrives(tool):
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QPlainTextEdit
    box = QPlainTextEdit()
    box.show()
    tool.wait(25 * MINUTE)
    QTest.keyClicks(box, "pellet fell at the slit")
    assert tool.guard.seconds_idle() == 0
    assert box.toPlainText() == "pellet fell at the slit"   # the guard only looks
    box.close()


def test_a_person_typing_now_and_then_for_two_hours_is_never_warned(tool):
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QLineEdit
    box = QLineEdit()
    box.show()
    for _ in range(12):
        assert tool.wait(10 * MINUTE) == "idle"
        QTest.keyClicks(box, "a")
    assert tool.warnings == [] and tool.closes == []
    assert box.text() == "a" * 12
    box.close()


def test_typing_into_the_warning_time_takes_the_warning_away(tool):
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QLineEdit
    box = QLineEdit()
    box.show()
    assert tool.wait(29 * MINUTE) == "warned"
    QTest.keyClicks(box, "x")
    assert not tool.warned()
    assert tool.wait(MINUTE) == "idle" and tool.closes == []
    box.close()


# ---------------------------------------------------------------------------
# A busy tool is never closed
# ---------------------------------------------------------------------------

def run_worker(reason):
    """A real worker thread of the kind the tools start; it runs until the
    returned event is set."""
    stop = threading.Event()
    started = threading.Event()

    def job():
        started.set()
        stop.wait(30)

    thread = ig.BusyThread(target=job, daemon=True, reason=reason)
    thread.start()
    assert started.wait(5)
    return thread, stop


def test_a_tool_running_a_worker_for_six_hours_is_never_warned_or_closed(tool):
    thread, stop = run_worker("a pipeline run")
    try:
        for _ in range(6 * 60):
            assert tool.wait(MINUTE) == "busy"
        assert tool.warnings == [] and tool.closes == []
    finally:
        stop.set()
        thread.join(5)
    assert not thread.is_alive() and ig.busy_count() == 0


def test_the_30_minutes_start_when_the_work_has_finished(tool):
    thread, stop = run_worker("loading a video")
    tool.wait(50 * MINUTE)
    stop.set()
    thread.join(5)                                          # the load ended now
    assert tool.wait(27 * MINUTE) == "idle"
    assert tool.wait(MINUTE) == "warned"
    assert tool.wait(2 * MINUTE) == "closed"
    assert len(tool.closes) == 1


def test_work_that_starts_during_the_warning_stops_the_close(tool):
    assert tool.wait(29 * MINUTE) == "warned"
    thread, stop = run_worker("a save")
    try:
        assert tool.wait(5 * MINUTE) == "busy"              # past 30 minutes
        assert not tool.warned() and tool.closes == []
    finally:
        stop.set()
        thread.join(5)
    assert tool.wait(MINUTE) == "idle"


def test_the_tool_is_busy_while_a_marked_load_or_save_runs(tool):
    seen = []

    @ig.busy_during("loading a video")
    def load():
        seen.append(tool.wait(40 * MINUTE))                 # a very slow load

    load()
    assert seen == ["busy"]
    assert tool.warnings == [] and tool.closes == []
    assert tool.wait(MINUTE) == "idle"


def test_two_jobs_keep_the_tool_open_until_the_last_one_ends(tool):
    first, stop_first = run_worker("a folder scan")
    second, stop_second = run_worker("a backup")
    try:
        stop_first.set()
        first.join(5)
        assert tool.wait(45 * MINUTE) == "busy"             # the backup still runs
        assert tool.closes == []
    finally:
        stop_first.set()
        stop_second.set()
        second.join(5)
    assert tool.wait(27 * MINUTE) == "idle"


def test_a_load_that_blocks_the_window_without_a_mark_is_not_counted_as_idle(tool):
    """The window's thread was stuck for 40 minutes in work nobody marked:
    the guard's wake-up came late, which it reads as busy, not as idle."""
    tool.wait(MINUTE)
    tool.clock.t += 40 * MINUTE                             # no wake-up in between
    assert tool.guard.check_lag() is True
    assert tool.guard.tick() == "idle"
    assert tool.warnings == [] and tool.closes == []


# ---------------------------------------------------------------------------
# A watcher started from Watcher Control keeps its window
# ---------------------------------------------------------------------------

def test_the_watcher_started_from_watcher_control_holds_its_window_open():
    """Closing that window ends the watcher it started (a daemon thread of
    the window's own process), so the thread is a busy state for as long as it
    runs: the window is exempt exactly while it runs a watcher."""
    text = (SRC / "watcher" / "control_widget.py").read_text(encoding="utf-8")
    for name in ("watcher-daemon", "watcher-runonce", "backup-run"):
        found = re.search(r"BusyThread\(([^()]|\([^()]*\))*?name=\"%s\"" % name, text, re.S)
        assert found, name
    assert "threading.Thread(" not in text


def test_no_window_starts_a_plain_worker_thread():
    """Every window file of the tools starts its workers as BusyThread; a
    plain thread would let the tool close under a person waiting on it. The
    phone triage window is left out: it has its own idle rule
    (review/phone_triage/window.py)."""
    offenders = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("review/phone_triage/"):
            continue
        if "widget" not in path.name and path.name != "launcher.py" \
                and "dialog" not in path.name and not rel.startswith("ui/"):
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\bthreading\.Thread\(|\bQThread\(|\bthread_worker\b", code):
                offenders.append("%s:%d" % (rel, number))
    assert offenders == []


def test_counting_the_review_queues_is_marked_busy():
    text = (SRC / "review" / "queue_launcher_widget.py").read_text(encoding="utf-8")
    assert re.search(r'BusyThread\(target=job,[^)]*name="review-queue-counts"', text, re.S)


# ---------------------------------------------------------------------------
# Nothing is saved on the way out
# ---------------------------------------------------------------------------

def test_closing_for_inactivity_saves_nothing(app, tmp_path):
    """A real video window with a panel that holds an unsaved answer: the
    guard's own close (not a stand-in) closes it, asks nothing and calls no
    save; the answer is simply gone, as the warning said."""
    import numpy as np
    from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget
    napari = pytest.importorskip("napari")

    saved = []
    out = tmp_path / "answers.json"

    class Panel(QWidget):
        def __init__(self):
            super().__init__()
            self.unsaved = {"pellet 3": "displaced"}
            button = QPushButton("Save")
            button.clicked.connect(self.save)
            QVBoxLayout(self).addWidget(button)

        def save(self):
            saved.append(dict(self.unsaved))
            out.write_text("saved", encoding="ascii")

    viewer = napari.Viewer(show=True)
    viewer.add_image(np.zeros((5, 16, 16), dtype="uint8"))
    panel = Panel()
    viewer.window.add_dock_widget(panel, name="Review", area="right")
    window = viewer.window._qt_window
    app.processEvents()

    class App:
        quits = 0

        def topLevelWidgets(self):
            return app.topLevelWidgets()

        def quit(self):
            App.quits += 1

        def installEventFilter(self, f):
            app.installEventFilter(f)

        def removeEventFilter(self, f):
            app.removeEventFilter(f)

        class aboutToQuit:
            @staticmethod
            def connect(fn):
                pass

    clock = Clock()
    warnings = []

    def show(guard):
        warnings.append(Warning_(guard))
        return warnings[-1]

    guard = ig.install("Test Tool", app=App(), settings=(30 * MINUTE, 2 * MINUTE),
                       clock=clock, log_path=tmp_path / "idle_close.log",
                       show_warning=show, modal_open=lambda: False)
    clock.t += 28 * MINUTE
    assert guard.tick() == "warned"
    clock.t += 2 * MINUTE
    assert guard.tick() == "closed"
    app.processEvents()
    assert not window.isVisible()
    assert App.quits == 1
    assert app.activeModalWidget() is None                  # nothing was asked
    assert saved == [] and not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["idle_close.log"]


def test_the_guard_itself_knows_no_save():
    """The guard closes windows and writes its one log line; it calls nothing
    named save, write or flush on a tool."""
    tree = ast.parse((SRC / "ui" / "idle_guard.py").read_text(encoding="utf-8"))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            called.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
    assert not [n for n in called if "save" in n.lower() or "autosave" in n.lower()]
    assert "write" in called                                # only its own log line
    assert sorted(n for n in called if "write" in n.lower()) == ["_write_log_line", "write"]


def test_no_window_saves_when_it_is_closed():
    """What a window does when it is closed (by a person or by the guard) is
    let its video go and stop its timers. None of them saves, exports or asks
    a question there, so a close for inactivity cannot write half-done work
    and cannot hang on a dialog."""
    found = 0
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "def closeEvent" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.FunctionDef) and node.name == "closeEvent":
                found += 1
                for call in ast.walk(node):
                    if not isinstance(call, ast.Call):
                        continue
                    f = call.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                    low = name.lower()
                    if any(word in low for word in ("save", "write", "export", "dump",
                                                    "exec", "question", "warning",
                                                    "information", "critical")):
                        offenders.append("%s: %s" % (path.relative_to(SRC).as_posix(), name))
    assert found >= 3, "found no close handlers: the check itself is broken"
    assert offenders == []

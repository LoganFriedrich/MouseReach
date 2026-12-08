"""A tool window closes itself after 30 minutes without activity.

WHY: an open idle tool holds memory on a shared machine. The clock runs only
while the tool is idle (busy states count as activity), a warning with "Keep
open" comes two minutes before closing, and the tool never closes over a
modal dialog that is waiting for an answer. Closing saves nothing (the
warning says unsaved work is lost).

No test waits: the clock is injected and every window, dialog and log is a
stand-in. The Qt tests run on the offscreen platform and touch no folder
outside tmp_path.
"""
import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mousereach.ui import idle_guard as ig  # noqa: E402

TIMEOUT = 30 * 60.0
WARN = 2 * 60.0


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class FakeWarning:
    def __init__(self, guard):
        self.guard = guard
        self.texts = []
        self.closed = False

    def update(self, seconds_left, text):
        self.texts.append(text)

    def close(self):
        self.closed = True


class Rig:
    """A guard with a fake clock, its own busy counter, and recorders."""

    def __init__(self, timeout=TIMEOUT, warning=WARN, modal=None):
        self.clock = FakeClock()
        self.busy = ig.BusyCounter()
        self.warnings = []
        self.closes = []
        self.lines = []
        self.modal = modal or (lambda: False)

        def show(guard):
            w = FakeWarning(guard)
            self.warnings.append(w)
            return w

        self.guard = ig.IdleGuard(
            "Test Tool", timeout, warning, clock=self.clock,
            busy_counter=self.busy, modal_open=lambda: self.modal(),
            show_warning=show, close_fn=self.closes.append,
            log_fn=self.lines.append)

    def at(self, seconds_since_start):
        self.clock.t = 1000.0 + seconds_since_start
        return self.guard.tick()


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------

def test_closes_after_the_timeout_when_idle():
    rig = Rig()
    assert rig.at(60) == "idle"
    assert rig.at(TIMEOUT - WARN - 1) == "idle"
    assert rig.warnings == []
    assert rig.at(TIMEOUT - WARN) == "warned"
    assert rig.closes == []
    assert rig.at(TIMEOUT - 1) == "warned"
    assert rig.closes == []
    assert rig.at(TIMEOUT) == "closed"
    assert rig.closes == [rig.guard]
    assert rig.warnings[0].closed          # the warning is taken down as it closes


def test_close_writes_one_log_line_saying_inactivity():
    rig = Rig()
    rig.at(TIMEOUT - WARN)
    rig.at(TIMEOUT)
    assert len(rig.lines) == 1
    line = rig.lines[0]
    assert "closed for inactivity" in line and "Test Tool" in line
    assert "30 minutes" in line
    line.encode("ascii")
    # Once closed, further ticks do nothing and write nothing more.
    assert rig.at(TIMEOUT + 100) == "off"
    assert len(rig.lines) == 1 and len(rig.closes) == 1


def test_a_clock_jump_past_the_timeout_still_warns_first():
    """The warning is always on screen for a few seconds before closing."""
    rig = Rig()
    assert rig.at(TIMEOUT + 500) == "warned"
    assert rig.closes == []
    assert rig.at(TIMEOUT + 500 + ig.MIN_WARNING_VISIBLE_S) == "closed"


def test_busy_time_is_not_counted_and_the_clock_restarts_when_it_ends():
    rig = Rig()
    token = rig.busy.begin("loading a video")       # at t=0
    assert rig.at(TIMEOUT * 3) == "busy"            # long past the timeout
    assert rig.closes == [] and rig.warnings == []
    rig.busy.end(token)                             # finishes at t = 3 * timeout
    finished = TIMEOUT * 3
    assert rig.at(finished + TIMEOUT - WARN - 1) == "idle"
    assert rig.at(finished + TIMEOUT - WARN) == "warned"
    assert rig.closes == []
    assert rig.at(finished + TIMEOUT - 1) == "warned"
    assert rig.at(finished + TIMEOUT) == "closed"


def test_busy_that_ends_between_ticks_still_restarts_the_clock():
    """No tick saw the busy state: its end alone restarts the 30 minutes."""
    rig = Rig()
    rig.clock.t = 1000.0 + TIMEOUT - 10
    token = rig.busy.begin("scan")
    rig.clock.advance(5)
    rig.busy.end(token)
    assert rig.guard.tick() == "idle"
    assert rig.closes == []


def test_busy_while_the_warning_is_up_takes_it_down():
    rig = Rig()
    rig.at(TIMEOUT - 60)
    assert not rig.warnings[0].closed
    rig.busy.begin("a pipeline run")
    assert rig.at(TIMEOUT - 30) == "busy"
    assert rig.warnings[0].closed
    assert rig.closes == []


def test_activity_resets_the_clock():
    rig = Rig()
    rig.at(TIMEOUT - WARN - 5)
    rig.clock.t = 1000.0 + TIMEOUT - WARN - 5
    rig.guard.on_user_activity()
    assert rig.at(TIMEOUT) == "idle"                 # 30 min from the activity
    assert rig.closes == []
    assert rig.at(TIMEOUT - WARN - 5 + TIMEOUT - WARN) == "warned"
    assert rig.at(TIMEOUT - WARN - 5 + TIMEOUT) == "closed"


def test_the_warning_shows_at_the_lead_and_says_unsaved_work_is_lost():
    rig = Rig()
    assert rig.at(TIMEOUT - WARN - 1) == "idle"
    assert rig.warnings == []
    assert rig.at(TIMEOUT - WARN) == "warned"
    assert len(rig.warnings) == 1
    text = rig.warnings[0].texts[-1]
    assert "2:00" in text
    assert "will close" in text
    assert "lost" in text
    assert "Keep open" in text
    # It counts down and is made once, not once per tick.
    rig.at(TIMEOUT - WARN + 30)
    assert len(rig.warnings) == 1
    assert "1:30" in rig.warnings[0].texts[-1]
    text.encode("ascii")


def test_keep_open_cancels_the_warning_and_restarts_the_clock():
    rig = Rig()
    rig.at(TIMEOUT - 60)
    warning = rig.warnings[0]
    rig.guard.keep_open()
    assert warning.closed
    assert rig.at(TIMEOUT - 59) == "idle"
    assert rig.at(TIMEOUT + 100) == "idle"
    assert rig.closes == []
    # ... and it warns and closes again after another full period.
    assert rig.at(TIMEOUT - 60 + TIMEOUT - WARN) == "warned"
    assert len(rig.warnings) == 2
    assert rig.at(TIMEOUT - 60 + TIMEOUT) == "closed"


def test_never_closes_over_a_modal_dialog_and_restarts_after_it():
    state = {"open": True}
    rig = Rig(modal=lambda: state["open"])
    assert rig.at(TIMEOUT * 2) == "busy"
    assert rig.closes == [] and rig.warnings == []
    state["open"] = False                            # the question is answered
    answered = TIMEOUT * 2
    assert rig.at(answered + TIMEOUT - WARN - 1) == "idle"
    assert rig.at(answered + TIMEOUT) in ("warned",)
    assert rig.closes == []
    assert rig.at(answered + TIMEOUT + ig.MIN_WARNING_VISIBLE_S) == "closed"


def test_a_modal_check_that_fails_does_not_stop_the_guard():
    def boom():
        raise RuntimeError("no windows")
    rig = Rig(modal=boom)
    assert rig.at(10) == "idle"


def test_a_late_wakeup_means_the_thread_was_blocked_and_counts_as_activity():
    rig = Rig()
    rig.at(100)                                      # plans the next wake-up
    rig.clock.advance(ig.TICK_S + ig.LAG_SLACK_S + 5)
    assert rig.guard.check_lag() is True
    assert rig.guard.seconds_idle() == 0
    rig.guard.tick()                                 # plans the next wake-up
    rig.clock.advance(ig.TICK_S + 1)
    assert rig.guard.check_lag() is False


def test_a_zero_timeout_is_off():
    rig = Rig(timeout=0)
    assert not rig.guard.enabled
    assert rig.at(TIMEOUT * 10) == "off"
    assert rig.closes == [] and rig.warnings == []


def test_the_timer_wakes_rarely_while_far_from_the_warning():
    """No busy-wait: while idle and far from the warning the guard asks for a
    wake-up every TICK_S seconds at most; only the warning counts down per
    second."""
    rig = Rig()
    rig.at(10)
    assert rig.guard.next_delay_s == ig.TICK_S
    rig.at(TIMEOUT - WARN - 3)
    assert 1.0 <= rig.guard.next_delay_s <= 3.0      # lands on the warning
    rig.at(TIMEOUT - WARN)
    assert rig.guard.next_delay_s == ig.WARNING_TICK_S


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def getter_of(values):
    return lambda key, default=None: values.get(key, default)


def test_settings_default_to_30_and_2_minutes():
    assert ig.read_settings(getter_of({})) == (1800.0, 120.0)


def test_settings_are_read_in_minutes():
    assert ig.read_settings(getter_of(
        {"idle_timeout_minutes": 10, "idle_warning_minutes": 1})) == (600.0, 60.0)


def test_setting_zero_turns_it_off():
    timeout, _ = ig.read_settings(getter_of({"idle_timeout_minutes": 0}))
    assert timeout == 0


@pytest.mark.parametrize("bad", ["soon", None, True, -5, float("nan"), [], {}])
def test_an_unusable_setting_gives_the_default(bad):
    timeout, warning = ig.read_settings(getter_of(
        {"idle_timeout_minutes": bad, "idle_warning_minutes": bad}))
    assert (timeout, warning) == (1800.0, 120.0)


def test_the_warning_lead_stays_inside_the_timeout():
    timeout, warning = ig.read_settings(getter_of(
        {"idle_timeout_minutes": 3, "idle_warning_minutes": 10}))
    assert warning == timeout / 2
    _, warning = ig.read_settings(getter_of(
        {"idle_timeout_minutes": 30, "idle_warning_minutes": 0}))
    assert warning == ig.MIN_WARNING_S


def test_settings_come_from_the_lab_settings_by_default(monkeypatch):
    import mousereach.config as config
    seen = []

    def lab(key, default=None, strict=False):
        seen.append(key)
        return {"idle_timeout_minutes": 45}.get(key, default)
    monkeypatch.setattr(config, "lab_setting", lab)
    assert ig.read_settings() == (2700.0, 120.0)
    assert set(seen) == {"idle_timeout_minutes", "idle_warning_minutes"}


def test_settings_that_cannot_be_read_give_the_defaults(monkeypatch):
    import mousereach.config as config

    def lab(key, default=None, strict=False):
        raise OSError("storage drive not reachable")
    monkeypatch.setattr(config, "lab_setting", lab)
    assert ig.read_settings() == (1800.0, 120.0)


# ---------------------------------------------------------------------------
# Busy marks
# ---------------------------------------------------------------------------

def test_busy_context_marks_and_releases_even_on_error():
    counter_before = ig.busy_count()
    with pytest.raises(ValueError):
        with ig.busy("x"):
            assert ig.busy_count() == counter_before + 1
            raise ValueError("boom")
    assert ig.busy_count() == counter_before


def test_busy_during_decorator_marks_the_call():
    seen = []

    @ig.busy_during("loading a video")
    def load(a, b=2):
        seen.append(ig.busy_count())
        return a + b

    before = ig.busy_count()
    assert load(1, b=3) == 4
    assert seen == [before + 1]
    assert ig.busy_count() == before
    assert load.__name__ == "load"


def test_a_decorated_slot_still_gets_only_the_arguments_it_takes(app):
    """A button's clicked signal carries a bool; the wrapped method takes
    none, and must still be callable from the button."""
    from qtpy.QtWidgets import QPushButton
    seen = []

    class Panel:
        @ig.busy_during("saving")
        def save(self):
            seen.append(ig.busy_count())

        @ig.busy_during("loading")
        def load(self, path=None):
            seen.append(path)

    panel = Panel()
    before = ig.busy_count()
    button = QPushButton()
    button.clicked.connect(panel.save)
    button.clicked.connect(panel.load)
    button.click()
    assert seen == [before + 1, False]               # load(path=False) as Qt does
    assert ig.busy_count() == before


def test_busy_thread_is_busy_from_start_until_its_target_returns():
    gate = threading.Event()
    before = ig.busy_count()
    t = ig.BusyThread(target=gate.wait, daemon=True, reason="a scan")
    assert ig.busy_count() == before            # not started: not busy
    t.start()
    assert ig.busy_count() == before + 1        # busy at once, no gap
    gate.set()
    t.join(5)
    assert ig.busy_count() == before


def test_busy_thread_ends_when_its_target_raises(monkeypatch):
    monkeypatch.setattr(threading, "excepthook", lambda args: None)

    def boom():
        raise RuntimeError("worker failed")
    before = ig.busy_count()
    t = ig.BusyThread(target=boom, daemon=True, reason="a scan")
    t.start()
    t.join(5)
    assert ig.busy_count() == before


def test_an_end_that_is_called_twice_is_harmless():
    counter = ig.BusyCounter()
    token = counter.begin("x")
    counter.end(token)
    counter.end(token)
    assert counter.count() == 0


def test_the_guard_hears_every_busy_begin_and_end():
    rig = Rig()
    rig.clock.advance(500)
    token = rig.busy.begin("x")
    assert rig.guard.seconds_idle() == 0
    rig.clock.advance(500)
    rig.busy.end(token)
    assert rig.guard.seconds_idle() == 0
    rig.guard.detach()
    rig.clock.advance(5)
    rig.busy.begin("y")
    assert rig.guard.seconds_idle() == 5            # detached: no longer heard


# ---------------------------------------------------------------------------
# The log line
# ---------------------------------------------------------------------------

def test_the_close_line_goes_to_the_log_file(tmp_path):
    log = tmp_path / "logs" / "idle_close.log"
    ig._write_log_line(log, "MouseReach X closed for inactivity: no activity for 30 minutes.")
    ig._write_log_line(log, "MouseReach Y closed for inactivity: no activity for 30 minutes.")
    lines = log.read_text(encoding="ascii").splitlines()
    assert len(lines) == 2
    assert "closed for inactivity" in lines[0]


def test_an_unwritable_log_does_not_stop_the_close(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    ig._write_log_line(blocker / "sub" / "idle_close.log", "a line")   # no error


# ---------------------------------------------------------------------------
# Qt: the event filter, the real warning box, the timer
# ---------------------------------------------------------------------------

@pytest.fixture
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    application = QApplication.instance() or QApplication([])
    yield application
    ig.uninstall()


def install_rig(app, tmp_path, **kw):
    clock = FakeClock()
    rig = {"warnings": [], "closes": []}

    def show(guard):
        w = FakeWarning(guard)
        rig["warnings"].append(w)
        return w
    guard = ig.install(
        "Test Tool", app=app, settings=kw.pop("settings", (TIMEOUT, WARN)),
        clock=clock, log_path=tmp_path / "idle_close.log",
        show_warning=show, close_fn=rig["closes"].append,
        modal_open=kw.pop("modal_open", lambda: False))
    rig.update(clock=clock, guard=guard)
    return rig


def send(app, widget, event):
    app.sendEvent(widget, event)


def key_event():
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent
    return QKeyEvent(QEvent.KeyPress, Qt.Key_A, Qt.NoModifier, "a")


def mouse_event(kind, x, y, button=None):
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    button = Qt.NoButton if button is None else button
    kinds = {"move": QEvent.MouseMove, "press": QEvent.MouseButtonPress}
    return QMouseEvent(kinds[kind], QPointF(x, y), QPointF(x, y), QPointF(x, y),
                       button, button, Qt.NoModifier)


def test_key_click_wheel_and_mouse_move_in_any_window_are_activity(app, tmp_path):
    from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtWidgets import QWidget
    r = install_rig(app, tmp_path)
    w1, w2 = QWidget(), QWidget()                    # two windows of one tool
    start = r["clock"].t
    for widget, make in [
            (w1, key_event),
            (w2, lambda: mouse_event("press", 5, 5, Qt.LeftButton)),
            (w1, lambda: mouse_event("move", 7, 7)),
            (w2, lambda: QWheelEvent(QPointF(1, 1), QPointF(1, 1), QPoint(0, 0),
                                     QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                                     Qt.NoScrollPhase, False))]:
        r["clock"].advance(100)
        send(app, widget, make())
        assert r["guard"].seconds_idle() == 0, make
    assert r["clock"].t == start + 400


def test_a_move_to_the_same_place_is_not_activity_but_a_new_place_is(app, tmp_path):
    from qtpy.QtWidgets import QWidget
    r = install_rig(app, tmp_path)
    w = QWidget()
    r["clock"].advance(10)
    send(app, w, mouse_event("move", 3, 3))
    assert r["guard"].seconds_idle() == 0
    r["clock"].advance(50)
    send(app, w, mouse_event("move", 3, 3))          # a window appeared under it
    assert r["guard"].seconds_idle() == 50
    send(app, w, mouse_event("move", 4, 3))
    assert r["guard"].seconds_idle() == 0


def test_other_events_are_not_activity(app, tmp_path):
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QWidget
    r = install_rig(app, tmp_path)
    w = QWidget()
    r["clock"].advance(60)
    send(app, w, QEvent(QEvent.Paint))
    send(app, w, QEvent(QEvent.Show))
    send(app, w, QEvent(QEvent.Enter))
    assert r["guard"].seconds_idle() == 60


def test_activity_while_the_warning_is_up_takes_it_down(app, tmp_path):
    from qtpy.QtWidgets import QWidget
    r = install_rig(app, tmp_path)
    r["clock"].advance(TIMEOUT - 30)
    assert r["guard"].tick() == "warned"
    assert not r["warnings"][0].closed
    send(app, QWidget(), key_event())
    assert r["warnings"][0].closed


def test_install_twice_gives_the_same_guard(app, tmp_path):
    r = install_rig(app, tmp_path)
    again = ig.install("Another Tool", app=app, settings=(TIMEOUT, WARN))
    assert again is r["guard"]


def test_a_zero_timeout_installs_nothing(app, tmp_path):
    assert ig.install("Test Tool", app=app, settings=(0, 0)) is None
    assert ig._GUARD is None


def test_no_qt_application_installs_nothing(monkeypatch):
    from qtpy.QtWidgets import QApplication
    monkeypatch.setattr(QApplication, "instance", staticmethod(lambda: None))
    assert ig.install("Test Tool", settings=(TIMEOUT, WARN)) is None


def test_the_timer_wakeup_ticks_and_closes_through_the_close_function(app, tmp_path):
    r = install_rig(app, tmp_path)
    installed = ig._GUARD
    assert installed.timer.isSingleShot()
    installed._wake()                                # idle: sleeps again
    assert not r["guard"].closed
    r["clock"].advance(TIMEOUT - WARN)
    installed.guard._expected_at = r["clock"].t      # the wake-up is on time
    installed._wake()
    assert len(r["warnings"]) == 1
    r["clock"].advance(WARN)
    installed.guard._expected_at = r["clock"].t
    installed._wake()
    assert r["closes"] == [r["guard"]]
    assert not installed.timer.isActive()
    log = (tmp_path / "idle_close.log").read_text(encoding="ascii")
    assert log.count("closed for inactivity") == 1


def test_stopping_the_guard_takes_off_its_filter_and_timer(app, tmp_path):
    r = install_rig(app, tmp_path)
    installed = ig._GUARD
    installed.stop()
    assert not installed.timer.isActive()
    r["clock"].advance(60)
    from qtpy.QtWidgets import QWidget
    send(app, QWidget(), key_event())
    assert r["guard"].seconds_idle() == 60           # the filter is gone


def test_the_default_modal_check_sees_a_modal_dialog(app, tmp_path):
    from qtpy.QtWidgets import QDialog
    clock = FakeClock()
    closes = []
    guard = ig.install("Test Tool", app=app, settings=(TIMEOUT, WARN), clock=clock,
                       log_path=tmp_path / "l.log", show_warning=FakeWarning,
                       close_fn=closes.append)
    dlg = QDialog()
    dlg.setModal(True)
    dlg.show()
    app.processEvents()
    try:
        if app.activeModalWidget() is None:
            pytest.skip("this Qt platform reports no active modal widget")
        clock.advance(TIMEOUT * 2)
        assert guard.tick() == "busy"
        assert closes == []
    finally:
        dlg.close()
    app.processEvents()
    clock.advance(10)
    assert guard.tick() == "idle"


def test_the_real_warning_box_says_what_will_happen_and_keep_open_works(app):
    clock = FakeClock()
    guard = ig.IdleGuard("Triage Review", TIMEOUT, WARN, clock=clock)
    box = ig._WarningBox(guard)
    box.update(115, ig.warning_text("Triage Review", 115, TIMEOUT))
    try:
        qbox = box._box
        assert qbox.isVisible()
        assert not qbox.isModal()                    # its timer must keep running
        text = box._label.text()
        assert "will close" in text and "lost" in text
        assert "Triage Review" in text
        assert box._keep.text() == "Keep open"
        clock.advance(500)
        box._keep.click()
        assert guard.seconds_idle() == 0             # Keep open restarts the clock
    finally:
        box.close()
    assert box._box is None
    box.close()                                      # twice is harmless


def test_closing_all_windows_closes_every_window_and_quits():
    from qtpy.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    a, b = QWidget(), QWidget()
    a.show()
    b.show()

    class FakeApp:
        quit_called = 0

        def topLevelWidgets(self):
            return [a, b]

        def quit(self):
            self.quit_called += 1
    fake = FakeApp()
    ig.close_all_windows(fake)
    assert not a.isVisible() and not b.isVisible()
    assert fake.quit_called == 1


def test_closing_a_real_napari_window_with_a_video_loaded_asks_nothing(app):
    """The real close path: a napari window holding a layer closes from code
    without the "are you sure" question, and no modal dialog is left over."""
    import numpy as np
    napari = pytest.importorskip("napari")
    viewer = napari.Viewer(show=True)
    viewer.add_image(np.zeros((3, 20, 20)))
    window = viewer.window._qt_window
    assert window.isVisible()

    class RealWindowsFakeQuit:
        quit_called = 0

        def topLevelWidgets(self):
            return app.topLevelWidgets()

        def quit(self):
            self.quit_called += 1
    fake = RealWindowsFakeQuit()
    ig.close_all_windows(fake)
    assert not window.isVisible()
    assert app.activeModalWidget() is None
    assert fake.quit_called == 1

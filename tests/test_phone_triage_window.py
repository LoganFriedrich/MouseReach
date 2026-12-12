"""The phone triage window: its layout on a phone-sized screen, its video
controls and its Progress tab.

WHY: the reviewer uses the window over Remote Desktop from a phone, so it
must lay itself out for the phone's portrait or landscape screen when the
session changes size, show exactly the frame it names, zoom without
two-finger pinch (+ / - buttons, one-pointer drag), and show the pipeline
dashboard's tab 1 from the dashboard's own saved count, with Refresh running
the dashboard's count off the screen's thread. That its saves equal the
desktop window's is test_phone_answer_equals_desktop_answer.py. Built under
tmp_path with invented ids; no count reads a real pipeline folder.
"""
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QPushButton, QApplication

from phone_triage_support import frame_value, freeze_clock_and_name, make_bundle, point_roots_at
from mousereach.dashboard import summary as summary_mod
from mousereach.review import review_claims
from mousereach.review.phone_triage import window as window_mod
from mousereach.review.phone_triage.session import TriageSession
from mousereach.review.phone_triage.window import PhoneTriageWindow


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    queue = point_roots_at(tmp_path, monkeypatch)
    freeze_clock_and_name(monkeypatch)
    monkeypatch.setattr(window_mod, "LAYOUT_FILE", tmp_path / "phone_triage_layout.json")
    b = make_bundle(queue)
    s = TriageSession(queue)
    w = PhoneTriageWindow(s, counts_path=tmp_path / "dashboard_counts.json")
    w.resize(400, 840)
    w.show()
    w.triage.load()
    app.processEvents()
    yield w, b
    w.close()


def _next_pellet(w):
    """Leave the pellet open and show the next (the session's skip)."""
    w.session.needs_desktop(w.triage.S["segment_num"])
    w.triage.load()


def _shown_value(view):
    img = view.pix.toImage().convertToFormat(24)      # QImage.Format_Grayscale8
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes() if hasattr(img, "sizeInBytes") else img.byteCount())
    a = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width()]
    return int(a.mean())


def test_the_window_claims_the_video_and_shows_the_frame_it_names(win, app):
    w, b = win
    t = w.triage
    assert review_claims.holder(b) == review_claims.who()
    assert t.S["segment_num"] == 1 and t.cur == t.S["opening_frame"]
    assert "Segment 1</span>" in t.info.text() and "Pellet" not in t.info.text()
    for d in (1, 10, -1):
        before = t.cur
        t.step(d)
        assert t.cur == before + d
        assert abs(_shown_value(t.view) - frame_value(t.cur)) <= 4
    # tap a reach: jump to its first frame and select it
    row = next(t.reach_list.item(i) for i in range(t.reach_list.count())
               if t.reach_list.item(i).data(Qt.UserRole) == 0)
    t._reach_tapped(row)
    assert t.cur == t.S["reaches"][0]["start"] and t.selected == 0
    w.close()
    assert review_claims.holder(b) is None          # closing lets the video go


def test_it_lays_itself_out_for_portrait_and_landscape(win, app):
    w, _ = win
    t = w.triage
    assert t.split.orientation() == Qt.Vertical
    assert t.view.width() > t.view.height() * 0.5
    w.resize(840, 400)
    app.processEvents()
    assert t.split.orientation() == Qt.Horizontal
    assert t.side.width() <= 460 and t.view.height() > 300
    w.resize(400, 840)
    app.processEvents()
    assert t.split.orientation() == Qt.Vertical


def test_zoom_buttons_and_one_pointer_drag(win, app):
    w, _ = win
    v = w.triage.view
    v.reset()                                    # from 1x (it opens zoomed)
    v.zin.click()
    v.zin.click()
    assert v.s == pytest.approx(2.25) and v.zfit.text() == "2.2x"
    x0, y0 = v.tx, v.ty
    from qtpy.QtCore import QEvent, QPointF
    from qtpy.QtGui import QMouseEvent

    def mouse(kind, x, y, buttons):
        app.sendEvent(v, QMouseEvent(kind, QPointF(x, y), Qt.LeftButton, buttons,
                                     Qt.NoModifier))
    mouse(QEvent.MouseButtonPress, 100, 100, Qt.LeftButton)   # one finger, as Remote
    mouse(QEvent.MouseMove, 130, 120, Qt.LeftButton)          # Desktop passes it
    mouse(QEvent.MouseButtonRelease, 130, 120, Qt.NoButton)
    assert (v.tx, v.ty) != (x0, y0)
    assert v.tx <= 0 and v.tx >= v.width() - v.width() * v.s     # kept inside
    v.zfit.click()
    assert (v.s, v.tx, v.ty) == (1.0, 0.0, 0.0)


def _saved_count(path, label="CNT sessions"):
    files = {"20990101_ABC9901_P1": {"current_stage": "triage"}}
    focus = summary_mod.Focus(status="ok", label=label, sessions=frozenset({"20990101_ABC9901_P1"}))
    s = summary_mod.summarise(files)
    f = summary_mod.summarise_focus(files, focus, None, None)
    import time
    summary_mod.save_counts(path, time.time() - 60, {}, {
        summary_mod.filter_key(None, None): summary_mod.summary_to_dict(s),
        summary_mod.FOCUS_PREFIX + summary_mod.filter_key(None, None):
            summary_mod.summary_to_dict(f)})


def test_progress_opens_with_the_dashboards_saved_count(app, tmp_path):
    from mousereach.review.phone_triage.progress import ProgressPanel
    path = tmp_path / "dashboard_counts.json"
    p = ProgressPanel(path)
    assert p.saved is None and "No saved count" in p.status.text()
    _saved_count(path)
    p.load()
    assert p.table.rowCount() > 0 and "Saved count, as of" in p.status.text()
    assert not p.focus_check.isHidden()
    assert "CNT sessions" in p.focus_check.text()
    p.focus_check.setChecked(True)
    assert p.table.columnCount() == 3          # Where / Pellets / Videos, as tab 1


def test_refresh_runs_the_dashboards_count_off_the_screen(app, tmp_path):
    from mousereach.review.phone_triage.progress import ProgressPanel
    path = tmp_path / "dashboard_counts.json"
    p = ProgressPanel(path)
    gate, calls = threading.Event(), []

    def slow_recount(where, progress=None):
        calls.append((where, threading.current_thread().name))
        progress("Scanning Analyzed")
        gate.wait(5)
        _saved_count(where)
        return summary_mod.load_counts(where)

    p.refresh(recount=slow_recount)
    app.processEvents()
    assert p.counting and not p.refresh_btn.isEnabled()     # the screen did not wait
    gate.set()
    p._thread.join(5)
    for _ in range(20):
        app.processEvents()
    assert calls == [(path, "phone-progress-count")]
    assert not p.counting and p.saved is not None and p.table.rowCount() > 0


def test_default_count_is_the_dashboards_own():
    from mousereach.review.phone_triage import progress
    import inspect
    assert "summary_mod.recount" in inspect.getsource(progress.ProgressPanel.refresh)
    assert "load_counts" in inspect.getsource(progress.ProgressPanel.load)


def test_it_warns_then_closes_when_unused_and_lets_the_video_go(win):
    w, b = win
    from mousereach.review.phone_triage.window import IDLE_CLOSE_S
    start = max(w.last_input, w.session.last_used)
    w.idle_check(start + 60)
    assert w.tabText(0) == "Triage" and w.isVisible()
    w.idle_check(start + IDLE_CLOSE_S - 120)
    assert "closing in 2 min" in w.tabText(0)
    w.triage.toggle_play()                       # playing is use
    w.idle_check(start + IDLE_CLOSE_S + 1)
    assert w.isVisible() and w.tabText(0) == "Triage"
    w.triage.stop()
    w.idle_check(start + IDLE_CLOSE_S + 1)
    assert not w.isVisible()
    assert review_claims.holder(b) is None


def test_the_next_pellet_leaves_only_its_own_outcome_buttons(win):
    w, _ = win
    t = w.triage
    old = list(t.out_buttons.values())
    _next_pellet(w)                              # next pellet: buttons rebuilt
    inner = t.scroll.widget()
    assert all(b.isHidden() for b in old)        # none left drawn over the controls
    assert not set(old) & set(inner.findChildren(QPushButton))


def test_one_phone_screen_holds_everything_needed_to_answer(win, app):
    w, _ = win
    t = w.triage
    w.resize(923, 2000)                          # the owner's phone session
    app.processEvents()
    assert t.scroll.verticalScrollBar().maximum() == 0          # nothing to scroll to
    bottom = w.height()
    needed = [t.play_btn, t.rev_btn, t.speed_btn, t.seg_start_btn, t.prev_reach_btn,
              t.next_reach_btn, t.seg_end_btn, t.did_btn, t.start_btn, t.end_btn, t.add_btn,
              t.reseg_btn, t.save_btn, *t.out_buttons.values()]
    for b in needed:
        y = b.mapTo(w, b.rect().bottomLeft()).y()
        assert 0 < y <= bottom, b.text()
    assert w._f > 17                             # text grows to read on the phone
    row = round(w._f * 2.5)
    assert t.reach_list.height() > 4 * row       # the reach list takes the spare room
    gap = t.save_btn.mapTo(w, t.save_btn.rect().topLeft()).y() - \
        t.notes.mapTo(w, t.notes.rect().bottomLeft()).y()
    assert gap < 60                              # no empty area below the notes
    assert abs(t.view.height() - 0.21 * w.height()) < 60     # the default video share


def test_an_earlier_answer_is_one_tap_away_not_on_screen(win, monkeypatch):
    w, _ = win
    t = w.triage
    w.session.restore_notes = ["Pellet 3: an answer given before a re-cut ..."]
    t.load()
    assert "Earlier" not in t.sugg.text() and not t.earlier_btn.isHidden()
    told = []
    monkeypatch.setattr(t, "_tell", told.append)
    t.earlier_btn.click()
    assert told and "before a re-cut" in told[0]


def test_lists_scroll_by_finger_and_the_window_stays_above_the_taskbar(win, app):
    from qtpy.QtWidgets import QScroller
    w, _ = win
    t = w.triage
    for area in (t.scroll, t.reach_list):
        assert QScroller.hasScroller(area.viewport())
    w.fill_screen()
    app.processEvents()
    assert w.geometry() == w.windowHandle().screen().availableGeometry()


def test_the_divider_shrinks_the_video_never_the_controls_and_is_remembered(win, app, tmp_path):
    w, _ = win
    t = w.triage
    w.resize(923, 2000)
    app.processEvents()
    assert t.split.handleWidth() >= 30
    full = t.view.height()
    handle = t.split.handle(1)                   # dragged as a mouse, as Remote Desktop sends it
    from qtpy.QtCore import QEvent, QPointF
    from qtpy.QtGui import QMouseEvent
    for kind, y, btn in ((QEvent.MouseButtonPress, 10, Qt.LeftButton),
                         (QEvent.MouseMove, -700, Qt.LeftButton),
                         (QEvent.MouseButtonRelease, -700, Qt.NoButton)):
        app.sendEvent(handle, QMouseEvent(kind, QPointF(10, y), Qt.LeftButton, btn, Qt.NoModifier))
    app.processEvents()
    assert t.view.height() < full - 300          # the video shrank
    t.split.moveSplitter(5000, 1)                # dragging down cannot squeeze the controls
    assert t.side.height() >= t.side.minimumHeight()
    t.split.moveSplitter(1000, 1)
    t._divider_moved(1000, 1)
    saved = json.loads((tmp_path / "phone_triage_layout.json").read_text())
    assert 0 < saved["portrait"] < 1
    again = PhoneTriageWindow(w.session, counts_path=tmp_path / "c.json")   # next session
    again.resize(923, 2000)
    again.show()
    app.processEvents()
    assert abs(again.triage.view.height() - t.view.height()) <= 2
    again.close()


def test_the_view_opens_zoomed_on_the_pillar_row_and_keeps_his_zoom(win, app, tmp_path):
    w, _ = win
    t, v = w.triage, w.triage.view
    w.resize(923, 2000)
    app.processEvents()
    t.load()
    assert v.s == pytest.approx(window_mod.DEFAULT_VIEW["zoom"])
    st = v.view_state()
    assert st["fy"] > 0.6                        # the pillar row, low in the frame
    v.zout.click()                               # he zooms out a step
    saved = json.loads((tmp_path / "phone_triage_layout.json").read_text())
    assert saved["view_portrait"]["zoom"] == pytest.approx(4.7 / 1.5, abs=0.01)
    _next_pellet(w)                              # next pellet: his zoom again
    assert v.s == pytest.approx(4.7 / 1.5, abs=0.01)


def test_hundred_steps_segment_ends_and_reach_jumps(win):
    w, _ = win
    t = w.triage
    S = t.S
    t.jump_edge("start")
    assert t.cur == S["start_frame"]
    t.step(100)
    assert t.cur == min(S["end_frame"], S["start_frame"] + 100)
    t.seg_end_btn.click()
    assert t.cur == S["end_frame"]
    t.step(-100)
    assert t.cur == max(S["start_frame"], S["end_frame"] - 100)
    t.outcome, t.selected = None, None           # no outcome yet: reaches can be chosen
    # In time order, whatever the list's order: never backwards on "next".
    S["reaches"] = list(reversed(S["reaches"]))  # a list not in time order
    by_time = sorted(S["reaches"], key=lambda r: r["start"])
    t.jump_edge("start")
    seen = []
    for _ in by_time:
        before = t.cur
        t.next_reach_btn.click()
        start = {r["index"]: r["start"] for r in S["reaches"]}[t.selected]
        assert t.cur > before and t.cur == start
        seen.append(t.selected)
    assert seen == [r["index"] for r in by_time]
    last = t.cur
    t.next_reach_btn.click()                     # none later: stays
    assert t.cur == last
    if len(by_time) > 1:
        t.prev_reach_btn.click()
        assert t.selected == by_time[-2]["index"] and t.cur == by_time[-2]["start"]


def test_send_for_resegmentation_is_the_desktops_escalate(win, monkeypatch):
    w, b = win
    t = w.triage
    from mousereach.review import causal_review_widget as desk
    from mousereach.watcher import review_gate
    from mousereach.review.phone_triage import session as session_mod
    assert not hasattr(t, "needs_btn") and t.reseg_btn.text() == "Send for resegmentation"
    # The desktop's own database opener and move, recorded (no live database).
    monkeypatch.setattr(desk.CausalReviewWidget, "_watcher_db_for_move",
                        staticmethod(lambda: ("DB", "")))
    moved = []
    monkeypatch.setattr(review_gate, "escalate_to_deep_review",
                        lambda vid, bundle, reason, db=None, report=None:
                        moved.append((vid, Path(bundle), reason, db)))
    told = []
    monkeypatch.setattr(t, "_tell", told.append)
    t.notes.setPlainText("cut 3 is a tray late")
    t.reseg_btn.click()
    stem = b.name
    assert moved == [(stem, b, review_gate.ESCALATED_FOR_SEGMENTATION
                      + " -- cut 3 is a tray late", "DB")]
    assert told and "moved to the re-segmentation queue" in told[0]
    # saved first, as the desktop saves before it moves: the note on the pellet
    review = json.loads((b / ("%s_causal_review.json" % stem)).read_text(encoding="utf-8"))
    assert "cut 3 is a tray late" in json.dumps(review)
    assert review_claims.holder(b) is None       # let go
    assert w.session.bundle is None or w.session.bundle != b
    src = __import__("inspect").getsource(session_mod.TriageSession.send_for_resegmentation)
    assert "escalate_to_deep_review(" in src and "_watcher_db_for_move()" in src


def test_double_tap_marks_and_unmarks_the_reach_that_did_it(win, app):
    from qtpy.QtTest import QTest
    w, _ = win
    t = w.triage
    w.resize(923, 2000)
    app.processEvents()
    t.outcome, t.causal, t.bounds, t.selected = None, None, None, None
    t._render_reaches()

    def row(key):
        lst = t.reach_list
        return next(lst.item(i) for i in range(lst.count())
                    if lst.item(i).data(Qt.UserRole) == key)

    def double_tap(key):                         # as Remote Desktop sends it: a double-click
        lst = t.reach_list
        lst.scrollToItem(row(key))
        app.processEvents()
        at = lst.visualItemRect(row(key)).center()
        QTest.mouseClick(lst.viewport(), Qt.LeftButton, Qt.NoModifier, at)   # first tap:
        app.processEvents()                                                  # list rebuilt
        QTest.mouseDClick(lst.viewport(), Qt.LeftButton, Qt.NoModifier, at)
        app.processEvents()

    double_tap(0)
    assert t.causal == {"index": 0} and t.selected == 0
    assert t.bounds == {"start": t.S["reaches"][0]["start"], "end": t.S["reaches"][0]["end"]}
    assert "DID IT" in row(0).text()
    double_tap(0)                                # the marked one again: unmarked
    assert t.causal is None and t.bounds is None
    assert t.bounds_label.text() == "No reach named."
    assert "DID IT" not in row(0).text()
    double_tap("none")                           # the "No reach" row: no change
    assert t.causal is None
    t.pick_outcome("untouched")                  # an outcome with no reach: nothing
    t._reach_double_tapped(row(0))
    assert t.causal is None


def test_play_speeds_and_reverse_are_the_desktop_windows(win):
    from pathlib import Path
    w, _ = win
    t = w.triage
    desktop = (Path(window_mod.__file__).parents[1] / "causal_review_widget.py").read_text(
        encoding="utf-8")
    assert "for speed in [0.25, 0.5, 1, 2, 4, 8]" in desktop
    assert window_mod.SPEEDS == (0.25, 0.5, 1, 2, 4, 8)
    labels = []
    for _ in window_mod.SPEEDS:
        labels.append(t.speed_btn.text())
        t.speed_btn.click()
    assert labels == ["1x", "2x", "4x", "8x", "0.25x", "0.5x"] and t.speed == 1
    t.speed_btn.click()                          # 2x
    fps = t.S["fps"]
    mid = (t.S["start_frame"] + t.S["end_frame"]) // 2
    t.show_frame(mid)
    t.rev_btn.click()
    assert t.play_timer.isActive() and t.rev_btn.text() == "Pause"
    assert t.play_timer.interval() == int(1000 / (fps * 2))
    t._play_step()
    assert t.cur == mid - 2                      # backwards, int(speed) frames a picture
    t.play_btn.click()                           # either button stops a play
    assert not t.play_timer.isActive() and t.rev_btn.text() == "Rev"
    t.jump_edge("start")
    t.toggle_play(-1)
    t._play_step()                               # stops at the segment's first frame
    assert not t.play_timer.isActive() and t.cur == t.S["start_frame"]


def test_the_group_picker_offers_the_command_lines_groups(win, monkeypatch):
    w, b = win
    from mousereach.review import queue_groups
    monkeypatch.setattr(queue_groups, "shortcut_groups", lambda: ["ABC", "XYZ"])
    choices = window_mod.group_choices()
    assert choices[0][1] is None and [v for _, v in choices[1:]] == ["ABC", "XYZ"]
    own = sorted(queue_groups.group_labels(b.name))[0]     # a group this video is in
    p = window_mod.GroupPicker(choices, None, w.session.pending_dir, w)
    p.choose("XYZ")                              # no XYZ video here: refused
    assert not p.picked and "no XYZ videos" in p.why.text()
    p.choose(own)
    assert p.picked and p.chosen == own
    w.set_group("XYZ")
    assert review_claims.holder(b) is None       # the open video was let go
    assert w.triage.S["done"] and "XYZ" in w.triage.sugg.text()
    assert w.group_btn.text() == "Group: XYZ"
    w.set_group(own)
    assert w.triage.S["segment_num"] == 1 and review_claims.holder(b) == review_claims.who()
    w.set_group(None)
    assert w.group_btn.text() == "Group: all" and w.session.group is None


def test_started_without_a_group_it_asks_first(app, tmp_path, monkeypatch):
    queue = point_roots_at(tmp_path, monkeypatch)
    freeze_clock_and_name(monkeypatch)
    monkeypatch.setattr(window_mod, "LAYOUT_FILE", tmp_path / "phone_triage_layout.json")
    make_bundle(queue)
    asked = []
    monkeypatch.setattr(PhoneTriageWindow, "choose_group", lambda self: asked.append(1))
    w = PhoneTriageWindow(TriageSession(queue), counts_path=tmp_path / "c.json",
                          ask_group=True)
    for _ in range(3):
        app.processEvents()
    assert asked and w.triage.S is None          # nothing opened before he chose
    w.close()
    src = __import__("inspect").getsource(window_mod.main)
    assert "ask_group=group is None" in src      # only a start without --group asks

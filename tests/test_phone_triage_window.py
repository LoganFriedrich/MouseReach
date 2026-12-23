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
import os
import subprocess
import sys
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
    assert t.cur == t.S["reaches"][0]["start"] - 2 and t.selected == 0
    w.close()
    assert review_claims.holder(b) is None          # closing lets the video go


@pytest.mark.parametrize("how", ["untouched", "no_reach_row"])
def test_answering_that_nothing_did_it_jumps_to_the_segments_end(win, app, how):
    w, _ = win
    t = w.triage
    assert t.cur != t.S["end_frame"] - 30
    t.toggle_play()
    if how == "untouched":
        t.out_buttons["untouched"].click()
        assert t.outcome == "untouched"
    else:
        row = next(t.reach_list.item(i) for i in range(t.reach_list.count())
                   if t.reach_list.item(i).data(Qt.UserRole) == "none")
        t._reach_tapped(row)
    assert t.cur == t.S["end_frame"] - 30 and t.selected == "none"
    assert abs(_shown_value(t.view) - frame_value(t.cur)) <= 4
    assert not t.play_timer.isActive() and t.play_btn.text() == "Play"


def test_another_outcome_leaves_the_video_where_it_is(win, app):
    t = win[0].triage
    before = t.cur
    t.out_buttons["retrieved"].click()
    assert t.cur == before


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
    assert p.focus_box.isHidden()                     # no focus list: no box
    _saved_count(path)
    p.load()
    assert p.table.rowCount() > 0 and "Saved count, as of" in p.status.text()
    assert not p.focus_check.isHidden()
    assert "CNT sessions" in p.focus_check.text()
    assert not p.focus_box.isHidden()                 # on show without the tick
    assert p.focus_box.text().splitlines()[0] == "CNT sessions"
    assert "Waiting for triage: 20 pellets, 1 videos" in p.focus_box.text()
    assert "Waiting for resegmentation: 0 pellets, 0 videos" in p.focus_box.text()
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
    video = [t.play_btn, t.back100_btn, t.back1_btn, t.fwd1_btn]
    reach = [t.did_btn, t.add_btn, t.start_btn, t.end_btn]
    outs = list(t.out_buttons.values())
    finish = [t.reseg_btn, t.save_btn]
    for b in video + reach + outs + finish:
        y = b.mapTo(w, b.rect().bottomLeft()).y()
        assert 0 < y <= bottom, b.text()
    assert w._f > 17                             # text grows to read on the phone
    row = round(w._f * 2.5)
    assert t.reach_list.height() > 4 * row       # the reach list takes the spare room
    assert t.view.height() > 0.5 * w.height()    # the video takes what the buttons leave
    touch = window_mod.grid_button_px(w._f)
    for b in video + reach + outs:
        assert b.height() <= touch + 4, b.text()             # buttons at the touch minimum
    assert t.notes.height() <= touch + 4

    def box(b):
        p = b.mapTo(w, b.rect().topLeft())
        return p.x(), p.y(), b.width(), b.height()

    # Right hand: the reach list on the left, every button right of it.
    lst_x, lst_y, lst_w, _ = box(t.reach_list)
    for b in video + reach + outs + finish:
        x, y, bw, bh = box(b)
        assert x >= lst_x + lst_w, b.text()
        assert bh >= 70, b.text()                            # a touch minimum
    # Grouped by kind, top to bottom; the most used lowest, under the thumb.
    low = lambda bs: max(box(b)[1] + box(b)[3] for b in bs)
    high = lambda bs: min(box(b)[1] for b in bs)
    assert low(video) < high(reach) and low(reach) < high(outs) and low(outs) < high(finish)
    assert box(t.save_btn)[1] == max(box(b)[1] for b in video + reach + outs + finish)
    assert box(t.back100_btn)[0] < box(t.play_btn)[0]          # -100 left, Play right
    abnormal = t.out_buttons["abnormal"]
    assert abs(box(t.notes)[1] - box(abnormal)[1]) <= 8        # notes beside Abnormal,
    assert box(t.notes)[0] > box(abnormal)[0]                  # in the free outcome cell
    assert box(t.reseg_btn)[1] == box(t.save_btn)[1]           # Resegment beside Save + Next,
    assert box(t.reseg_btn)[0] < box(t.save_btn)[0]            # Save + Next on the right
    assert t.save_btn.height() > 1.4 * touch                   # the tall one
    assert w.height() - low([t.save_btn]) < 30                 # at the very bottom


def test_his_phone_fits_without_scrolling_the_controls(win, app, monkeypatch):
    """His phone: 923 x 1950 free above the taskbar, a split saved under the
    old key (the thin strip, not used now), a pellet whose algorithm line
    wraps. Nothing scrolls but the reach list; the video takes all the height
    the controls leave; if they need more, the video gives way, never them."""
    w, _ = win
    t = w.triage
    real = w.session.state

    def long_reason():
        st = real()
        if not st.get("done"):
            st["flag_reason"] = ("pellet track lost for 40 frames near the pillar; "
                                 "outcome step could not settle it; bench score disagrees")
            st["earlier"] = st.get("earlier") or {"note": "an earlier answer"}
        return st

    monkeypatch.setattr(w.session, "state", long_reason)
    t.layout_saved["portrait"] = 0.237
    w.resize(923, 1950)
    t.load()                                     # the split is fitted after a load too
    for _ in range(5):
        app.processEvents()
    assert t.scroll.verticalScrollBar().maximum() == 0
    bottom = t.save_btn.mapTo(w, t.save_btn.rect().bottomLeft()).y()
    assert bottom <= w.height()
    assert t.info.mapTo(w, t.info.rect().topLeft()).y() > t.view.mapTo(w, t.view.rect().bottomLeft()).y()
    assert t.view.height() > 0.45 * w.height()                 # not the old 0.237
    assert t.side.height() <= t.side.minimumHeight() + 2        # controls get just their need
    assert t.save_btn.height() > t.notes.height()              # Save + Next the tall one
    assert t.reseg_btn.height() >= 70 and t.notes.height() >= 70
    w.resize(923, 1100)                          # far too short for his split
    for _ in range(5):
        app.processEvents()
    assert t.scroll.verticalScrollBar().maximum() == 0          # the video gave way
    assert t.view.height() < 0.237 * 1100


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
    assert t.split.handleWidth() >= 20        # thin, still a finger-wide grip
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
    assert 0 < saved["portrait_video"] < 1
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
    z = window_mod.DEFAULT_VIEW["zoom"] * 1.5
    v.zin.click()                                # he zooms in a step
    saved = json.loads((tmp_path / "phone_triage_layout.json").read_text())
    assert saved["view_portrait_video"]["zoom"] == pytest.approx(z, abs=0.01)
    _next_pellet(w)                              # next pellet: his zoom again
    assert v.s == pytest.approx(z, abs=0.01)


def test_a_zoom_saved_for_the_old_thin_strip_keeps_its_picture_size(win, app):
    """A zoom saved when the portrait video was a thin strip (the old keys)
    opens at the same picture size in the taller video, so he sees more of the
    mouse, not a closer crop; the old split is not used."""
    w, _ = win
    t, v = w.triage, w.triage.view
    t.layout_saved.update({"portrait": 0.1135,
                           "view_portrait": {"zoom": 5.395, "fx": 0.32, "fy": 0.81}})
    w.resize(923, 1950)
    app.processEvents()
    t.load()
    app.processEvents()
    strip = 0.1135 * (t.height() - window_mod.HANDLE_PX)
    assert v.s * v.fit_scale() == pytest.approx(5.395 * v.fit_scale(h=strip), rel=0.02)
    assert t.view.height() > 0.45 * w.height()


def test_send_for_resegmentation_is_the_desktops_escalate(win, monkeypatch):
    w, b = win
    t = w.triage
    from mousereach.review import causal_review_widget as desk
    from mousereach.watcher import review_gate
    from mousereach.review.phone_triage import session as session_mod
    assert not hasattr(t, "needs_btn")
    assert t.reseg_btn.text() == "Resegment"
    # The desktop's own database opener and move, recorded (no live database).
    monkeypatch.setattr(desk.CausalReviewWidget, "_watcher_db_for_move",
                        staticmethod(lambda: ("DB", "")))
    moved = []
    monkeypatch.setattr(review_gate, "escalate_to_deep_review",
                        lambda vid, bundle, reason, db=None, report=None:
                        moved.append((vid, Path(bundle), reason, db)))
    told = []
    monkeypatch.setattr(t, "_tell", told.append)
    monkeypatch.setattr(t, "_confirm", lambda text: True)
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


_OWN_PROCESS = "PHONE_TRIAGE_OWN_PROCESS"


def test_double_tap_marks_and_unmarks_the_reach_that_did_it(request, tmp_path):
    """Runs itself in a process of its own. WHY: a mouse press on a
    finger-scrolled list, in a process where earlier tests have built other
    such windows, ends in an access violation inside Qt's scroller (no Python
    error, the whole run dies), on some runs and not others. The app has one
    window in its process, and there the same presses do not."""
    if os.environ.get(_OWN_PROCESS):
        _double_tap(*request.getfixturevalue("win"), request.getfixturevalue("app"))
        return
    test = "%s::%s" % (Path(__file__), request.node.name)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", test, "-q", "--basetemp", str(tmp_path / "bt")],
        cwd=str(Path(__file__).resolve().parent.parent), capture_output=True, text=True,
        env=dict(os.environ, **{_OWN_PROCESS: "1"}), timeout=300)
    assert proc.returncode == 0 and "1 passed" in proc.stdout, (
        proc.stdout[-3000:] + proc.stderr[-2000:])


def _double_tap(w, _bundle, app):
    from qtpy.QtTest import QTest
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


def test_video_has_four_buttons_and_plays_at_a_quarter_speed(win):
    w, _ = win
    t = w.triage
    video = [t.play_btn, t.back100_btn, t.back1_btn, t.fwd1_btn]
    assert [b.text() for b in video] == ["Play", "-100", "-1", "+1"]
    for gone in ("rev_btn", "speed_btn", "seg_start_btn", "seg_end_btn",
                 "prev_reach_btn", "next_reach_btn", "SPEEDS"):
        assert not hasattr(t, gone) and not hasattr(window_mod, gone)
    S = t.S
    mid = (S["start_frame"] + S["end_frame"]) // 2
    t.show_frame(mid)
    t.fwd1_btn.click()
    assert t.cur == mid + 1
    t.back1_btn.click()
    t.back100_btn.click()
    assert t.cur == max(S["start_frame"], mid - 100)
    t.show_frame(mid)
    t.play_btn.click()
    assert t.play_timer.isActive() and t.play_btn.text() == "Pause"
    assert t.play_timer.interval() == int(1000 / (S["fps"] * 0.25))
    t._play_step()
    assert t.cur == mid + 1                      # one frame a picture, forward
    t.play_btn.click()                           # the same button pauses
    assert not t.play_timer.isActive() and t.play_btn.text() == "Play"
    t.show_frame(S["end_frame"])
    t.toggle_play()
    t._play_step()                               # stops at the segment's last frame
    assert not t.play_timer.isActive() and t.cur == S["end_frame"]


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


def test_resegment_asks_are_you_sure_and_only_yes_escalates(win, monkeypatch):
    """Resegment opens "Are you sure?" with big Yes / Cancel buttons; Cancel
    (or closing the question) leaves the video where it is, Yes escalates."""
    w, b = win
    t = w.triage
    from qtpy.QtWidgets import QMessageBox
    from mousereach.review import causal_review_widget as desk
    from mousereach.watcher import review_gate
    monkeypatch.setattr(desk.CausalReviewWidget, "_watcher_db_for_move",
                        staticmethod(lambda: ("DB", "")))
    moved = []
    monkeypatch.setattr(review_gate, "escalate_to_deep_review",
                        lambda vid, bundle, reason, db=None, report=None:
                        moved.append(vid))
    monkeypatch.setattr(t, "_tell", lambda text: None)
    seen = []

    def answer(label):
        def exec_(box):
            btns = {x.text(): x for x in box.buttons()}
            seen.append((box.text(), {k: (v.width() >= 70 or v.minimumWidth() >= 70,
                                          v.minimumHeight() >= 70)
                                      for k, v in btns.items()}))
            if label:
                btns[label].click()
            return 0
        monkeypatch.setattr(QMessageBox, "exec_", exec_)

    answer("Cancel")
    t.reseg_btn.click()
    assert moved == [] and t.S and not t.S.get("done")        # Cancel: nothing moved
    text, btns = seen[-1]
    assert "Are you sure" in text and set(btns) == {"Yes", "Cancel"}
    assert all(wide and tall for wide, tall in btns.values())  # big enough to tap
    answer(None)                                               # closed unanswered
    t.reseg_btn.click()
    assert moved == []
    answer("Yes")
    t.reseg_btn.click()
    assert moved == [b.name]                                    # Yes: escalated

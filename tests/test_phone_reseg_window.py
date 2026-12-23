"""The phone re-segmentation window: it builds phone-shaped both ways, its
buttons do what the session does, and the pictures it keeps stay bounded.
Everything is built under tmp_path with invented ids."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

import fixseg_support as fx
from phone_triage_support import write_video
from mousereach.review import causal_review_io, hand_cuts, review_claims
from mousereach.review.phone_reseg import window as W
from mousereach.review.phone_reseg.session import ResegSession
from mousereach.review.phone_triage.frames import FrameSource

pytestmark = pytest.mark.real_full_count

STEM = "20990101_ABC9901_P1"
CUTS = [200 + 100 * i for i in range(5)]        # 200 .. 600
N = 2600


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def env(app, tmp_path, monkeypatch):
    import mousereach.watcher.work_priority as wp
    from mousereach.config import Paths
    for mod in (hand_cuts, causal_review_io):
        monkeypatch.setattr(mod, "datetime", fx.FrozenClock)
    monkeypatch.setenv("USERNAME", "person-a")
    monkeypatch.setenv("USER", "person-a")

    def no_policy():
        raise RuntimeError("tests never read the lab's policy")
    monkeypatch.setattr(wp, "load_lab_policy", no_policy)
    for name in ("ANALYZED_OUTPUT", "REVIEW_ROOT"):
        folder = tmp_path / ("empty_" + name.lower())
        folder.mkdir()
        monkeypatch.setattr(Paths, name, folder, raising=False)
    monkeypatch.setattr(causal_review_io, "_default_index_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(W, "LAYOUT_FILE", tmp_path / "layout.json")
    monkeypatch.setattr(W, "FLASH_MS", 1)
    b = fx.make_bundle(tmp_path, n_cuts=5, spacing=100, first=200, total=N,
                       human=False, candidates=False, stem=STEM)
    write_video(b / (STEM + ".mp4"), n_frames=N)
    return tmp_path, b


@pytest.fixture
def win(env, app, monkeypatch):
    root, b = env
    s = ResegSession(root / "Review" / "deep_review", override_window=30)
    w = W.PhoneResegWindow(s, counts_path=root / "counts.json")
    w.resize(400, 840)
    w.show()
    for _ in range(5):
        app.processEvents()
    p = w.panel
    now = [100.0]
    p.clock = lambda: now[0]
    p.later = lambda: now.__setitem__(0, now[0] + 1)
    p.said = []
    monkeypatch.setattr(p, "_tell", p.said.append)
    monkeypatch.setattr(p, "_confirm", lambda text: p.said.append(text) or True)
    yield w, p, b
    w.close()


def buttons(p):
    return (list(p.step_buttons.values()) +
            [p.back_btn, p.stop_btn, p.fwd_btn, p.here_btn, p.last_btn, p.next_btn,
             p.right_btn, p.remove_btn, p.undo_btn, p.clear_btn, p.notes_btn,
             p.problem_btn, p.skip_btn, p.save_btn])


@pytest.mark.parametrize("size", [(400, 840), (840, 400)])
def test_builds_in_both_shapes_with_finger_sized_buttons(win, app, size):
    w, p, _ = win
    w.resize(*size)
    for _ in range(5):
        app.processEvents()
    wide = size[0] > size[1]
    assert p.split.orientation() == (Qt.Horizontal if wide else Qt.Vertical)
    touch = W.grid_button_px(w._f)
    for b in buttons(p):
        assert b.height() >= touch, b.text()
        assert b.width() >= 44, b.text()
    assert p.here_btn.height() == max(b.height() for b in buttons(p))
    assert len(p.pills) == 21
    assert all(b.height() >= 44 for b in p.pills)
    assert p.view.width() >= 80 and p.view.height() >= 80
    assert [w.tabText(0), w.tabText(1)] == ["Re-seg", "Progress"]


def test_boundary_here_places_once_and_jumps_before_the_next(win):
    w, p, b = win
    p.show_frame(900)
    p.here_btn.click()
    p.here_btn.click()                          # within 400 ms: a lagging double tap
    s = p.session
    assert s.kept_frames() == CUTS + [900]
    assert "added boundary 6 here" == p.message.text()
    assert p.cur == s.predicted_next(900) - 20 == 980
    assert "(saved)" in p.name_label.text()
    draft = json.loads((b / (STEM + "_cuts_unfinished.json")).read_text())
    assert 900 in draft["boundaries"]


def test_here_near_a_boundary_moves_it(win):
    w, p, _ = win
    p.show_frame(310)
    p.boundary_here()
    assert p.session.kept_frames() == [200, 310, 400, 500, 600]
    assert p.message.text() == "moved boundary 2 here"


def test_remove_only_near_a_boundary_then_undo(win):
    w, p, _ = win
    p.show_frame(350)
    assert not p.remove_btn.isEnabled()
    p.show_frame(410)
    assert p.remove_btn.isEnabled()
    p.remove_btn.click()
    assert p.session.kept_frames() == [200, 300, 500, 600] and p.cur == 410
    p.later()
    p.show_frame(1200)
    p.undo_btn.click()
    assert p.session.kept_frames() == CUTS and p.cur == 410


def test_this_one_is_right_only_on_an_unjudged_algorithm_boundary(win):
    w, p, _ = win
    p.show_frame(301)
    assert not p.right_btn.isVisible()
    p.show_frame(300)
    assert p.right_btn.isVisible()
    p.right_btn.click()
    assert p.session.counts()["uncalled"] == 4
    assert p.cur == p.session.predicted_next(300) - 20
    p.show_frame(300)
    assert not p.right_btn.isVisible()


def test_clear_all_asks_first(win, monkeypatch):
    w, p, _ = win
    monkeypatch.setattr(p, "_confirm", lambda text: False)
    p.clear_btn.click()
    assert p.session.kept_frames() == CUTS
    asked = []
    monkeypatch.setattr(p, "_confirm", lambda text: asked.append(text) or True)
    p.later()
    p.clear_btn.click()
    assert asked == ["Remove all 5 boundaries? Undo brings them back."]
    assert p.session.kept_frames() == []
    assert all(b.property("state") == "hollow" for b in p.pills)


def test_pills_show_state_and_jump(win):
    w, p, _ = win
    p.show_frame(300)
    p.this_is_right()
    p.show_frame(850)
    p.boundary_here()                           # leaves a long stretch before it
    states = [b.property("state") for b in p.pills]
    assert states[:6] == ["grey", "green", "grey", "grey", "grey", "green"]
    assert set(states[6:]) == {"hollow"} and not p.pills[6].isEnabled()
    assert p.pills[5].property("odd") and not p.pills[1].property("odd")
    p.pills[3].click()
    assert p.cur == 500 and p.status.text().startswith("Boundary 4 of 21 | frame 500")
    p.show_frame(850)
    assert "color:#ff5a4f" in p.status.text()


def test_steps_back_and_next(win):
    w, p, _ = win
    p.show_frame(300)
    p.step_buttons[10].click()
    p.step_buttons[-1].click()
    assert p.cur == 309
    assert p.step_buttons[1].autoRepeat()
    p.last_btn.click()
    assert p.cur == 300
    p.next_btn.click()
    assert p.cur == 400
    p.show_frame(600)
    p.next_btn.click()
    assert p.cur == p.session.predicted_next(600) - 20
    p.play(-1)
    before = p.cur
    p._play_step()
    assert p.cur == before - 1
    p.stop_btn.click()
    assert not p.play_timer.isActive()


def test_save_is_stopped_while_boundaries_are_unjudged(win):
    w, p, b = win
    p.save_btn.click()
    assert p.said and "have not been accepted or moved" in p.said[0]
    assert p.opened == STEM and not (b / (STEM + "_deep_review_cleared.json")).exists()


def test_short_video_saved_unfinished(win, monkeypatch):
    w, p, b = win
    for f in CUTS:
        p.later()
        p.show_frame(f)
        p.this_is_right()
    monkeypatch.setattr(p, "_ask_all_there_is", lambda: ("unfinished", None))
    p.later()
    p.save_btn.click()
    assert p.session.saved_here == 1
    assert any("unfinished" in t.lower() for t in p.said)
    assert p.opened is None and "Nothing more in the queue" in p.status.text()
    assert review_claims.holder(b) is None


def test_short_video_that_is_all_there_is_saves(win, monkeypatch):
    w, p, b = win
    for f in CUTS:
        p.later()
        p.show_frame(f)
        p.this_is_right()
    monkeypatch.setattr(p, "_ask_all_there_is", lambda: ("all", "1-4"))
    p.later()
    p.save_btn.click()
    seg = json.loads((b / (STEM + "_segments.json")).read_text())
    assert seg["boundary_source"] == "human" and p.opened is None


def test_an_unfinished_draft_is_said(env, app):
    root, _ = env
    s = ResegSession(root / "Review" / "deep_review")
    assert s.next_video()
    assert s.place_here(900)["ok"]
    s.release()
    w = W.PhoneResegWindow(ResegSession(root / "Review" / "deep_review"),
                           counts_path=root / "counts.json")
    app.processEvents()
    assert "continuing unfinished work" in w.panel.message.text()
    w.close()


def test_idle_close_lets_the_video_go(win):
    w, p, b = win
    start = max(w.last_input, w.session.last_used)
    w.idle_check(start + 26 * 60)
    assert "closing in" in w.tabText(0)
    w.idle_check(start + 31 * 60)
    assert not w.isVisible() and review_claims.holder(b) is None and p.frames is None


def test_windows_of_pictures_never_exceed_the_cap(tmp_path):
    video = write_video(tmp_path / "v.mp4", n_frames=N)
    src = FrameSource(video, max_pictures=W.MAX_PICTURES)
    try:
        import time
        for centre in (100, 900, 1700, 2500, 300):
            src.prefetch([(centre, W.NEAR), (centre + 700, W.AHEAD)])
            src.picture(min(N - 1, centre + 5))
            end = time.time() + 30
            while src.held() < 401 and time.time() < end:
                time.sleep(0.02)
            assert src.held() <= W.MAX_PICTURES
        src.prefetch([(1000, 5000)])            # a window wider than the cap
        time.sleep(0.5)
        assert src.held() <= W.MAX_PICTURES
    finally:
        src.close()


def test_command_is_declared_and_the_slit_needs_a_pose(tmp_path):
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^mousereach-phone-reseg\s*=\s*"([^"]+)"', text, re.M)
    assert m and m.group(1) == "mousereach.review.phone_reseg.window:main"
    assert W.slit_x_of(tmp_path, STEM, None) is None


def test_on_a_phone_screen_everything_fits_and_the_video_takes_the_rest(win, app):
    w, p, _ = win
    w.resize(923, 1950)
    for _ in range(8):
        app.processEvents()
    assert p.scroll.verticalScrollBar().maximum() == 0
    assert p.view.height() > 0.4 * w.height()


def test_on_a_phone_held_sideways_nothing_scrolls(win, app):
    w, p, _ = win
    w.resize(1950, 923)
    for _ in range(8):
        app.processEvents()
    assert p.split.orientation() == Qt.Horizontal
    assert p.scroll.verticalScrollBar().maximum() == 0

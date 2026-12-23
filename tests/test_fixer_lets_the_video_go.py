"""The re-segmentation window holds no video file it is done with: an open file
cannot be moved on Windows, so the watcher could not take the video back. Built
under tmp_path with tiny generated videos and invented ids."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("qtpy")

import fixseg_support as fx
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QDockWidget, QMainWindow

import mousereach.review.fix_segmentation_widget as fsw

pytestmark = pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the move")

A, B = "20990101_ABC9901_P1", "20990101_ABC9902_P1"


class _Viewer(fx.Viewer):
    """The stand-in viewer, able to hold a video layer."""

    def add_image(self, data, name="", rgb=True):
        layer = SimpleNamespace(data=data, name=name, visible=True)
        self.layers.append(layer)
        return layer


def _video(bundle):
    path = bundle / ("%s.mp4" % bundle.name)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (16, 16))
    for i in range(5):
        out.write(np.full((16, 16, 3), i * 40, np.uint8))
    out.release()
    return path


@pytest.fixture
def open_panel(tmp_path, monkeypatch):
    """(panel, its video file), the file read and therefore held; a second
    video waits when asked for."""
    monkeypatch.setattr(fx, "Viewer", _Viewer)
    monkeypatch.setattr("mousereach.review.keyboard.review_keys_on_layer", lambda *a: None)
    monkeypatch.setattr(fsw, "review_keys_on_layer", lambda *a: None)
    made = []

    def build(second=False, second_has_video=True):
        if second:
            other = fx.make_bundle(tmp_path, n_cuts=4, stem=B)
            if second_has_video:
                _video(other)
        real = fx.make_bundle

        def with_video(root, **kw):
            b = real(root, **kw)
            _video(b)
            return b
        monkeypatch.setattr(fx, "make_bundle", with_video)
        _, _, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=4, human=False)
        made.append(p)
        assert p.video_stem == A
        mp4 = p.seg_path.parent / ("%s.mp4" % A)
        _read(p, 1)
        with pytest.raises(OSError):
            os.rename(mp4, mp4.with_suffix(".moved"))
        return p, mp4

    yield build
    for p in made:
        p.close()


def _read(p, frame):
    return p._video_layer.data[frame]


def _assert_free(mp4):
    moved = mp4.with_suffix(".moved")
    os.rename(mp4, moved)
    os.rename(moved, mp4)


def test_the_file_is_free_when_the_queue_is_finished(open_panel):
    p, mp4 = open_panel()
    for _ in range(4):
        fx.button(p, "Yes").click()
    p._save()
    assert p.gw_plain.text() == fsw.QUEUE_DONE_LINE and not p._video_layer.visible
    _read(p, 3)                      # a late redraw does not take the file again
    _assert_free(mp4)


@pytest.mark.parametrize("has_video", [True, False])
def test_the_file_is_free_after_going_to_the_next_video(open_panel, has_video):
    p, mp4 = open_panel(second=True, second_has_video=has_video)
    p._skip()
    assert p.video_stem == B and p._video_layer.visible is has_video
    _assert_free(mp4)


def test_the_file_is_free_when_the_window_holding_the_panel_is_closed(open_panel):
    p, mp4 = open_panel()
    window = QMainWindow()
    dock = QDockWidget()
    dock.setWidget(p)
    window.addDockWidget(Qt.RightDockWidgetArea, dock)
    window.show()
    window.close()                   # the docked panel gets no closeEvent
    _assert_free(mp4)
    p.setParent(None)                # or Qt deletes it with the dock


def test_after_thirty_idle_minutes_the_file_is_let_go_and_nothing_is_lost(open_panel):
    p, mp4 = open_panel()
    fx.button(p, "Yes").click()
    _read(p, 2)
    p.idle_check(now=time.time() + fsw.IDLE_CLOSE_S - 60)
    assert p.paused_button.isHidden()
    p.idle_check(now=time.time() + fsw.IDLE_CLOSE_S + 1)
    assert not p.paused_button.isHidden() and p.paused_button.text() == fsw.PAUSED_TEXT
    _assert_free(mp4)
    from qtpy.QtTest import QTest
    QTest.mouseClick(p.paused_button, Qt.LeftButton)
    assert p.paused_button.isHidden()
    assert len(p._calls) == 1 and p.video_stem == A
    assert _read(p, 4).any()         # and the video is read again

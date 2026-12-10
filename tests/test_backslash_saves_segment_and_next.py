"""The backslash key presses "Save Segment + Next" in the review tool.

WHY: a reviewer answers a segment and moves on many times a session; the key
saves reaching for the button. It does exactly what a click does, nothing
while the button is disabled, and like the tool's other keys it never fires
from text typed in the panel (the notes box keeps its own text; the dock guard
keeps typing keys away from the video's keys) and still works when the dots
layer is selected. napari names the key "\\" ("Backslash" is not a name it
knows: it binds nothing).
"""
import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QShowEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QPushButton

napari = pytest.importorskip("napari")


@pytest.fixture(scope="module")
def viewer():
    # As in test_typing_never_runs_video_keys: one viewer, never closed (a
    # machine without an OpenGL screen cannot draw a layer removal).
    yield napari.Viewer(show=False)


@pytest.fixture
def tool(viewer):
    """The real triage widget, docked, with a dots layer added and selected the
    way the tool adds one; clicks on "Save Segment + Next" are counted instead
    of saving anything."""
    from mousereach.review.causal_review_widget import CausalReviewWidget
    from mousereach.review.keyboard import review_keys_on_layer
    w = CausalReviewWidget(viewer, triage_only=True)
    dock = viewer.window.add_dock_widget(w, area="right")
    w.showEvent(QShowEvent())
    dots = viewer.add_points(np.array([[0, 5, 5], [0, 6, 6]]), name="DLC Points")
    review_keys_on_layer(dots, w._review_keys)
    btn = w._save_advance_btn
    # The slot connected at build time saves; disconnect it so a click only counts.
    btn.clicked.disconnect()
    clicks = []
    btn.clicked.connect(lambda *_: clicks.append(1))
    yield w, dots, btn, clicks
    viewer.window.remove_dock_widget(dock)


def test_napari_names_the_key_backslash():
    from app_model.types import KeyBinding
    assert str(KeyBinding.from_str("\\")) == "\\"
    assert not str(KeyBinding.from_str("Backslash"))      # not a key name


def test_backslash_on_the_video_clicks_save_and_next(tool, viewer):
    w, dots, btn, clicks = tool
    btn.setEnabled(True)
    viewer.layers.selection.active = dots              # a layer is selected
    viewer.window._qt_viewer._key_map_handler.press_key("\\")
    assert clicks == [1]
    assert len(dots.data) == 2 and str(dots.mode) == "pan_zoom"


def test_backslash_on_the_canvas_clicks_save_and_next(tool, viewer):
    w, dots, btn, clicks = tool
    btn.setEnabled(True)
    viewer.layers.selection.active = dots
    QTest.keyClick(viewer.window._qt_viewer.canvas.native, Qt.Key_Backslash)
    assert clicks == [1]


def test_backslash_does_nothing_while_the_button_is_disabled(tool, viewer):
    w, dots, btn, clicks = tool
    btn.setEnabled(False)
    viewer.layers.selection.active = dots
    viewer.window._qt_viewer._key_map_handler.press_key("\\")
    assert clicks == []


def test_backslash_typed_in_the_panel_does_nothing(tool):
    from mousereach.review.causal_review_widget import _NotesTextEdit
    w, dots, btn, clicks = tool
    btn.setEnabled(True)
    notes, other = _NotesTextEdit(), QPushButton("Use current frame")
    w.layout().addWidget(notes)
    w.layout().addWidget(other)
    QTest.keyClick(notes, Qt.Key_Backslash, Qt.NoModifier)
    QTest.keyClicks(notes, "a\\b")
    assert clicks == []
    assert "\\" in notes.toPlainText()                 # the notes keep what is typed
    QTest.keyClick(other, Qt.Key_Backslash)
    assert clicks == []


def test_the_button_shows_its_key(tool):
    _, _, btn, _ = tool
    assert "\\" in btn.toolTip()

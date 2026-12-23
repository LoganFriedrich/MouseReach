"""The cropping window's "Check camera alignment..." button.

The check itself lives in MouseCam (the camera tool). MouseReach only offers
it: the button opens MouseCam's window when MouseCam is installed in this
environment and says in plain words how to get it when it is not. MouseCam's
picture layout must be the one recordings are cut by here.
"""
import sys
import types

import pytest

pytest.importorskip("qtpy")


@pytest.fixture
def widget():
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.video_prep.widget import VideoPrepWidget
    w = VideoPrepWidget(None)            # the viewer is not used by the button
    yield w
    w.close()
    app.processEvents()


def test_without_mousecam_the_button_says_how_to_get_it(widget, monkeypatch):
    from mousereach.video_prep import widget as module
    for name in [n for n in sys.modules if n == "mousecam" or n.startswith("mousecam.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mousecam", None)      # importing it now fails
    said = []
    monkeypatch.setattr(module.QMessageBox, "information",
                        lambda parent, title, text: said.append((title, text)))
    widget.alignment_btn.click()
    assert len(said) == 1
    title, text = said[0]
    assert title == "Check camera alignment"
    assert "MouseCam" in text and "pip install" in text
    assert "mousecam-check-box-alignment --window" in text
    text.encode("ascii")


def test_with_mousecam_the_button_opens_its_window(widget, monkeypatch):
    opened = []

    class AlignmentDialog:
        def __init__(self, parent=None):
            self.parent = parent

        def exec_(self):
            opened.append(self.parent)

    package = types.ModuleType("mousecam")
    package.__path__ = []
    alignment = types.ModuleType("mousecam.alignment")
    alignment.__path__ = []
    dialog = types.ModuleType("mousecam.alignment.dialog")
    dialog.AlignmentDialog = AlignmentDialog
    monkeypatch.setitem(sys.modules, "mousecam", package)
    monkeypatch.setitem(sys.modules, "mousecam.alignment", alignment)
    monkeypatch.setitem(sys.modules, "mousecam.alignment.dialog", dialog)
    widget.alignment_btn.click()
    assert opened == [widget]


def test_mousecams_picture_layout_is_the_one_recordings_are_cut_by():
    """Only when MouseCam is installed here: its eight boxes are the cutter's."""
    box_alignment = pytest.importorskip("mousecam.alignment.box_alignment")
    from mousereach.config import CropSettings
    assert box_alignment.frame_size() == (CropSettings.COLLAGE_WIDTH,
                                          CropSettings.COLLAGE_HEIGHT)
    assert box_alignment.tile_boxes() == [(x, y, w, h)
                                          for (w, h, x, y) in CropSettings.CROP_COORDS]

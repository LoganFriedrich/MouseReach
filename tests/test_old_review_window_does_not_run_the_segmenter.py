"""The old per-step review window never runs the segmenter on the window's own thread.

The segmenter takes minutes. Run inside the window it froze the screen for all of them, and a person's marks made meanwhile could not be told from the new cuts. When a
video has no segments file the window now says which tool cuts it (the segmentation step: "Run chosen videos..." or mousereach-segment) and shows no cuts and
keeps its saving buttons off. A video that HAS a segments file loads it as before.

The window's method is called on a stand-in for the window (no screen is opened); the segmenter is replaced by a call that fails the test.
"""
import json
from types import SimpleNamespace

import pytest

import mousereach.segmentation.review_widget as rw
from mousereach.segmentation.core import engine

STEM = "20990101_ABC9901_P1"


class _Label:
    def __init__(self):
        self.text = ""

    def setText(self, t):
        self.text = t


def _window(folder):
    w = SimpleNamespace(video_path=folder / ("%s.mp4" % STEM), dlc_path=folder / ("%sDLC_x.h5" % STEM), n_frames=44000, status_label=_Label(),
                        boundaries=[], anomalies=[], anomaly_annotations={}, bounds_listed=0, anomalies_listed=0)
    w._update_bounds_list = lambda: setattr(w, "bounds_listed", w.bounds_listed + 1)
    w._update_anomaly_list = lambda: setattr(w, "anomalies_listed", w.anomalies_listed + 1)
    return w


def test_a_video_without_a_segments_file_is_not_cut_inside_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "run_segmenter", lambda *a, **k: pytest.fail("the segmenter ran on the window's thread"))
    monkeypatch.setattr(engine, "compute", lambda *a, **k: pytest.fail("the segmenter ran on the window's thread"))
    shown = []
    import napari.utils.notifications as notes
    monkeypatch.setattr(notes, "show_warning", lambda m: shown.append(m))
    w = _window(tmp_path)
    rw.BoundaryReviewWidget._load_algorithm_boundaries(w)
    assert shown and "Run chosen videos" in shown[0] and "mousereach-segment" in shown[0] and "nothing can be saved" in shown[0]     # names the tool that does it
    # no invented cuts: evenly spaced ones would be saved as a person's; the window opens empty and says the saving buttons stay off
    assert w.boundaries == [] and w._cuts_missing is True and w.bounds_listed == 1


def test_a_video_with_a_segments_file_loads_it_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "run_segmenter", lambda *a, **k: pytest.fail("the segmenter ran on the window's thread"))
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 1800, 3600], "segmenter_version": "3.0.0", "overall_confidence": 0.9}), encoding="utf-8")
    w = _window(tmp_path)
    rw.BoundaryReviewWidget._load_algorithm_boundaries(w)
    assert w.boundaries == [10, 1800, 3600] and "v3.0.0" in w.status_label.text and w._cuts_missing is False

"""A person may add a cut close to another one, and is told what happened.

The tool used to refuse any cut within 30 frames of an existing one, with the
reason only on the bottom line, and that line stayed on for the next video.
"""
import json

import pytest

pytest.importorskip("napari")
import fixseg_support as fx
from mousereach.review import fix_segmentation_widget as W

CUTS = dict(n_cuts=4, human=False, reason="segmentation: cuts wrong",
            cand_frames=(100, 190, 2010, 3800, 5600))


def _panel(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "ADD_DELAY_MS", 0)
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, **CUTS)
    assert p.boundaries == [201, 2001, 3801, 5601]
    return viewer, p


def _answer_all(p):
    for _ in range(len(p.boundaries)):
        fx.button(p, "Yes").click()


@pytest.mark.parametrize("frame", [5618, 5602, 5601 + 1846])
def test_the_add_button_adds_at_any_frame_that_is_not_already_a_cut(tmp_path, monkeypatch, frame):
    viewer, p = _panel(tmp_path, monkeypatch)
    _answer_all(p)
    viewer.step[0] = frame
    p.add_button.click()
    assert p.boundaries == [201, 2001, 3801, 5601, frame]
    assert "Added a cut at frame %d" % frame in p.gw_status.text()   # beside the button


def test_the_very_same_frame_is_refused_beside_the_button(tmp_path, monkeypatch):
    viewer, p = _panel(tmp_path, monkeypatch)
    _answer_all(p)
    viewer.step[0] = 5601
    p.add_button.click()
    assert p.boundaries == [201, 2001, 3801, 5601]
    assert p.gw_status.text() == "There is already a cut at frame 5601."


def test_dropping_removes_only_the_nearest_cut(tmp_path, monkeypatch):
    viewer, p = _panel(tmp_path, monkeypatch)
    viewer.step[0] = 2018
    p._add_here()
    row = [i for i, c in enumerate(p._cand_rows) if int(c["frame"]) == 2010][0]
    p.cand_table.selectRow(row)
    p._drop_selected()
    assert p.boundaries == [201, 2001, 3801, 5601]


def test_what_an_edit_said_is_gone_when_the_next_video_loads(tmp_path, monkeypatch):
    viewer, p = _panel(tmp_path, monkeypatch)
    viewer.step[0] = 201
    p._add_here()
    assert p.status.text() == "There is already a cut at frame 201."
    p._load_bundle(p.seg_path.parent)
    assert "already a cut" not in p.status.text() + p.gw_status.text()


@pytest.mark.parametrize("yes", [False, True])
def test_saving_two_cuts_almost_on_one_frame_asks_first(tmp_path, monkeypatch, yes):
    viewer, p = _panel(tmp_path, monkeypatch)
    _answer_all(p)
    viewer.step[0] = 5602
    p.add_button.click()
    asked = []
    box = W.QMessageBox
    monkeypatch.setattr(box, "question",
                        lambda *a, **k: asked.append(a[2]) or (box.Yes if yes else box.No))
    path = p.seg_path
    p._save()
    assert len(asked) == 1 and "5601 and 5602" in asked[0]
    saved = json.loads(path.read_text(encoding="utf-8"))["boundaries"]
    assert (5602 in saved) is yes


def test_every_cut_is_in_the_list_and_can_be_dropped_when_there_are_no_candidates(tmp_path, monkeypatch):
    viewer, p = _panel(tmp_path, monkeypatch)
    p.candidates = []
    p._refresh_candidates()
    t = p.cand_table
    assert [(t.item(i, 0).text(), t.item(i, 1).text()) for i in range(t.rowCount())] == [
        ("yes", str(b)) for b in p.boundaries]
    t.selectRow(1)
    p._drop_selected()
    assert p.boundaries == [201, 3801, 5601] and t.rowCount() == 3

"""The re-segmentation and triage windows: the list of cuts in sight, the next
video after a save, unfinished cuts, notes on a video, and windows and buttons
a person can see."""
import json

import pytest

pytest.importorskip("napari")
import fixseg_support as fx
from mousereach.review import causal_review_io, filming_problem as fp
from mousereach.review import filming_problem_dialog as D
from mousereach.review import fix_segmentation_widget as W
from mousereach.review.resegmented import needs_recut

pytestmark = pytest.mark.real_full_count
OTHER = "20990102_ABC9902_P1"


@pytest.fixture(autouse=True)
def _records(tmp_path, monkeypatch):
    monkeypatch.setattr(causal_review_io, "_default_index_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(causal_review_io, "durable_review_path",
                        lambda stem: tmp_path / "lasting" / ("%s_causal_review.json" % stem))


def _panel(tmp_path, monkeypatch, n=9, **kw):
    kw.setdefault("reason", "segmentation: cuts wrong")
    return fx.build_panel(tmp_path, monkeypatch, n_cuts=n, human=False, **kw)


def _reopen(p, b):
    p._load_bundle(b)


def test_the_cuts_are_listed_without_opening_anything(tmp_path, monkeypatch):
    _, viewer, p = _panel(tmp_path, monkeypatch, 21)
    assert not p.more_section.is_expanded() and p.cut_list.isVisibleTo(p)
    assert p.cut_list.rowCount() == 21 and p.cut_list.item(1, 1).text() == "2001"
    fx.button(p, "Yes").click()
    assert p.cut_list.item(0, 3).text() == "yes"
    assert [i.row() for i in p.cut_list.selectionModel().selectedRows()] == [1]
    p._go_to_cut(5)
    assert viewer.step[0] == p.boundaries[5] and "Boundary 6 of 21" in p.gw_plain.text()


def test_unfinished_cuts_are_kept_and_never_taken_as_cut(tmp_path, monkeypatch):
    _, _, p = _panel(tmp_path, monkeypatch, 9)
    b, path = p.seg_path.parent, p.seg_path
    before = path.read_bytes()
    for _ in range(9):
        fx.button(p, "Yes").click()
    told = []
    monkeypatch.setattr(W.QMessageBox, "information", lambda *a, **k: told.append(a[2]))

    def person(parent, *a):
        d = D.AllThereIsDialog(None, *a)
        d.later.click()
        assert d.unfinished
        return D.UNFINISHED
    monkeypatch.setattr(D, "ask_all_there_is", person)
    p._save()
    assert "NOT cut yet" in told[0] and "9 of 21" in told[0]
    assert path.read_bytes() == before
    assert not list(b.glob("*_cleared.json")) and needs_recut(b, fx.STEM)[0]
    _reopen(p, b)
    assert p.gw_plain.text() == "9 of 21 boundaries set. Add the next one?"
    assert p.gw_status.text() == "Unfinished work loaded: 9 of 21 boundaries."
    assert len(p._calls) == 9
    # Finishing it forgets the unfinished copy.
    for i in range(12):
        p._add_cut(max(p.boundaries) + 1800)
    p._save()
    assert len(json.loads(path.read_text(encoding="utf-8"))["boundaries"]) == 21
    assert not list(b.glob("*_cuts_unfinished.json"))


def test_the_queue_finishing_takes_the_last_video_off_the_screen(tmp_path, monkeypatch):
    _, _, p = _panel(tmp_path, monkeypatch, 21)
    for _ in range(21):
        fx.button(p, "Yes").click()
    p._save()
    assert p.header.text() == "Queue finished." and p.video_stem is None
    assert p.gw_plain.text() == W.QUEUE_DONE_LINE and p.cut_list.rowCount() == 0
    assert not any(w.isVisibleTo(p) for w in p._answer_widgets + [p.add_button])


def test_save_on_a_video_that_has_left_the_queue_loads_the_next(tmp_path, monkeypatch):
    fx.make_bundle(tmp_path, stem=OTHER)
    _, _, p = _panel(tmp_path, monkeypatch, 21)
    import shutil
    p._queue = [p.seg_path.parent, p.seg_path.parent.parent / OTHER]
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *a, **k: None)
    shutil.rmtree(p.seg_path.parent)
    p._save()
    assert p.video_stem == OTHER


def test_a_note_is_kept_with_the_review_and_shown_again(tmp_path, monkeypatch):
    fx.make_bundle(tmp_path, stem=OTHER)
    _, _, p = _panel(tmp_path, monkeypatch, 9)
    b, stem = p.seg_path.parent, p.video_stem
    before = p.seg_path.read_bytes()
    p._queue = [b, b.parent / OTHER]
    p.notes_edit.setPlainText("tray stuck after nine")
    fx.button(p, "Skip this video").click()
    assert p.video_stem == OTHER and p.notes_edit.toPlainText() == ""
    assert not p.earlier_notes.isVisibleTo(p)
    assert (b / ("%s_segments.json" % stem)).read_bytes() == before
    _reopen(p, b)
    assert p.earlier_notes.text() == "Note: tray stuck after nine"
    p.notes_edit.setPlainText("second look")
    p._keep_note()
    for copy in (b / ("%s_causal_review.json" % stem),
                 tmp_path / "lasting" / ("%s_causal_review.json" % stem)):
        doc = json.loads(copy.read_text(encoding="utf-8"))
        assert [r["notes"] for r in doc[causal_review_io.UNMATCHED_ANSWERS_KEY]] == [
            "tray stuck after nine", "second look"]
        assert not any(causal_review_io.is_answered(r) for r in doc["segments"])
    # A later save of the review never drops it.
    fp.save_answers(b, stem, json.loads(p.seg_path.read_text(encoding="utf-8")),
                    fp.ONLY, [1], "x")
    assert "second look" in " ".join(W.video_notes(b, stem))
    assert needs_recut(b, stem)[0]


def test_the_problem_window_stays_on_the_screen(monkeypatch):
    from qtpy.QtCore import QRect
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(fp, "picture", lambda stem, frame=0: None)
    screen = QRect(0, 0, 1280, 680)
    monkeypatch.setattr(D.ProblemDialog, "_screen_area", lambda self: screen)
    d = D.ProblemDialog(None, "v", [1, 100, 200], ["20990101_ABC%d_P1" % i for i in range(2, 9)],
                        "t")
    d.show()
    d.move(400, 130)                      # where it sits when it opens small
    d._rows[fp.ENDED_EARLY][0].setChecked(True)
    app.processEvents()
    assert screen.contains(d.geometry())
    assert d.pictures.isVisibleTo(d)
    assert d.ok.isVisibleTo(d)
    d.close()


def test_buttons_under_more_say_why_they_did_nothing(tmp_path, monkeypatch):
    _, _, p = _panel(tmp_path, monkeypatch, 9)
    for press in (p._use_selected, p._drop_selected):
        p.gw_status.setText("")
        press()
        assert p.gw_status.text() == "Click a row in the table under More first."

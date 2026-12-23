"""20 segments have 21 boundaries: the last one ends segment 20, where the
tray moves out to the right. The re-segmentation tool used to call a video
with 20 of them finished."""
import json

import pytest

pytest.importorskip("napari")
import fixseg_support as fx
from mousereach.review import filming_problem as fp
from mousereach.review import fix_segmentation_widget as W

pytestmark = pytest.mark.real_full_count


def _answered(tmp_path, monkeypatch, n):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=n, human=False,
                                    reason="segmentation: cuts wrong")
    for _ in range(n):
        fx.button(p, "Yes").click()
    said = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    return viewer, p, said


def test_twenty_is_one_short_until_the_end_of_segment_20_is_added(tmp_path, monkeypatch):
    viewer, p, said = _answered(tmp_path, monkeypatch, 20)
    assert p.gw_plain.text() == "20 of 21 boundaries set. Add the next one?"
    path, before = p.seg_path, p.seg_path.read_bytes()
    from mousereach.review import filming_problem_dialog as D
    asked = []
    monkeypatch.setattr(D, "ask_all_there_is", lambda *a: asked.append(a))    # "No, go back"
    p._save()
    assert len(asked) == 1 and path.read_bytes() == before
    assert p.status.text() == "Not saved: 20 of 21 boundaries."
    viewer.step[0] = max(p.boundaries) + 1838
    p.add_button.click()
    assert p.gw_plain.text() == "All 21 boundaries set. Press Save these cuts."
    assert not p.all_there_is_button.isVisibleTo(p)
    p._save()
    assert len(asked) == 1 and said == []
    assert len(json.loads(path.read_text(encoding="utf-8"))["boundaries"]) == 21


def test_an_extra_boundary_is_not_saved(tmp_path, monkeypatch):
    viewer, p, said = _answered(tmp_path, monkeypatch, 22)
    assert "Remove the extra" in p.gw_plain.text()
    before = p.seg_path.read_bytes()
    p._save()
    assert len(said) == 1 and "extra one" in said[0] and p.seg_path.read_bytes() == before


def test_a_filming_problem_explains_a_short_count(tmp_path, monkeypatch):
    from mousereach.review import causal_review_io
    monkeypatch.setattr(causal_review_io, "_default_index_dir", lambda: tmp_path / "records")
    viewer, p, said = _answered(tmp_path, monkeypatch, 20)
    path = p.seg_path
    p._problem = fp.record("started_late", "2", "", "tester",
                           fp.plan(p.boundaries, "started_late", "2"))
    p._save()
    assert said == []
    assert len(json.loads(path.read_text(encoding="utf-8"))["boundaries"]) == 21


def _dialog(cuts, n_frames, suggested=None):
    from mousereach.review.filming_problem_dialog import AllThereIsDialog
    return AllThereIsDialog(None, cuts, n_frames, "tester", suggested)


NINE = [581, 2412, 4244, 6083, 7917, 9754, 11590, 13425, 13810]


@pytest.mark.parametrize("typed, placeholders", [(None, 0), ("2-9", 1)])
def test_all_the_video_has_is_said_under_add_and_saved(tmp_path, monkeypatch, typed, placeholders):
    from mousereach.review import causal_review_io, filming_problem_dialog as D
    from mousereach.review.causal_review_io import cuts_taken_as_made, load_causal_review
    monkeypatch.setattr(causal_review_io, "_default_index_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(fp, "same_recording", lambda stem: ["other"])
    told = []
    monkeypatch.setattr(fp, "apply_to_recording", lambda *a, **k: told.append(a))
    _, p, said = _answered(tmp_path, monkeypatch, 9)
    path, stem, cuts = p.seg_path, p.video_stem, list(p.boundaries)

    def person(parent, *a):
        d = D.AllThereIsDialog(None, *a)
        if typed:
            d.field.setText(typed)
        assert d.ok.isEnabled()
        return d.answer
    monkeypatch.setattr(D, "ask_all_there_is", person)
    assert p.all_there_is_button.isVisibleTo(p)
    p.all_there_is_button.click()
    assert said == [] and told[0][2] == ["other"]
    seg = json.loads(path.read_text(encoding="utf-8"))
    assert len(seg["boundaries"]) == 9 + placeholders and seg["boundaries"][-9:] == cuts
    assert seg[fp.KEY]["pellets"] == (typed or "1-8")
    assert cuts_taken_as_made(seg)              # no later step sends it back for its count
    assert (path.parent / ("%s_deep_review_cleared.json" % stem)).exists()
    if typed:
        _, by = load_causal_review(stem, path.parent)
        assert by[1]["human"]["outcome"] == "no_pellet"


def test_the_window_counts_the_segments_and_says_which_are_not_there():
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    d = _dialog(NINE, 13811)
    assert d.field.text() == "1-8" and d.ok.isEnabled() and not d.check.text()
    assert "no segment 9, 10" in d.says.text()
    d.field.setText("2-9")
    assert d.ok.isEnabled() and "no segment 1, 10" in d.says.text()
    d.field.setText("2-8")
    assert not d.ok.isEnabled() and "7 segment(s), but the boundaries make 8" in d.says.text()
    # A boundary that looks forgotten is named.
    assert "4244 to 7917" in _dialog([b for b in NINE if b != 6083], 13811).check.text()
    assert "goes on after" in _dialog(NINE[:-1], 37000).check.text()
    # The numbers given for another video of the recording come first.
    assert _dialog(NINE, 13811, {"kind": fp.ONLY, "pellets": "2-9"}).field.text() == "2-9"
    assert _dialog(NINE, 13811, {"kind": fp.STARTED_LATE, "pellets": "3"}).field.text() == "3-10"


def _cuts(n):
    return [201 + i * 1800 for i in range(n)]


def test_the_one_check_for_a_finished_set():
    from mousereach.review.hand_cuts import finished_cuts
    assert finished_cuts(_cuts(21)) == (_cuts(21), None)
    for n in (9, 20, 22):
        with pytest.raises(fp.ProblemError, match="21 boundaries"):
            finished_cuts(_cuts(n))
    # A suggestion from another video is not an answer for this one.
    with pytest.raises(fp.ProblemError):
        finished_cuts(_cuts(9), {"kind": fp.ONLY, "pellets": "1-8", "from_video": "x"})
    to_write, doc = finished_cuts(_cuts(9), fp.record(fp.ONLY, "1-8", "", "tester"))
    assert to_write == _cuts(9) and doc["pellets"] == "1-8"
    to_write, _ = finished_cuts(_cuts(20), fp.record(fp.STARTED_LATE, "2", "", "tester"))
    assert len(to_write) == 21
    # "Started late" does not say the video stops early: half the tray is not finished.
    with pytest.raises(fp.ProblemError, match="not segment 20"):
        finished_cuts(_cuts(9), fp.record(fp.STARTED_LATE, "2", "", "tester"))
    with pytest.raises(fp.ProblemError, match="not segment 20"):
        finished_cuts(_cuts(9), fp.record(fp.MISSING, "3", "", "tester"))
    assert len(finished_cuts(_cuts(20), fp.record(fp.MISSING, "20", "", "tester"))[0]) == 20


def test_a_saved_short_set_is_not_released_and_stays_listed(tmp_path, monkeypatch):
    """Twenty cuts saved by an older tool, or by any other editor: no way out
    takes them as finished."""
    from mousereach.review.hand_cuts import release_after_hand_cuts
    from mousereach.review.resegmented import needs_recut, resegmented_since_entry
    b = fx.make_bundle(tmp_path, n_cuts=20, calls_for=20, reason="segmentation: cuts wrong")
    seg_path = b / ("%s_segments.json" % fx.STEM)
    seg = json.loads(seg_path.read_text(encoding="utf-8"))
    seg["corrected_at"] = "2099-01-02T10:00:00"
    seg_path.write_text(json.dumps(seg), encoding="utf-8")
    ok, why = resegmented_since_entry(b, fx.STEM)
    assert not ok and "21 boundaries" in why
    assert needs_recut(b, fx.STEM)[0]
    assert "NOT released" in release_after_hand_cuts(b, fx.STEM)
    assert not (b / ("%s_deep_review_cleared.json" % fx.STEM)).exists()
    # The same file with the person's answer of what the video has is finished.
    seg[fp.KEY] = fp.record(fp.ONLY, "1-19", "", "tester")
    seg_path.write_text(json.dumps(seg), encoding="utf-8")
    assert resegmented_since_entry(b, fx.STEM)[0]

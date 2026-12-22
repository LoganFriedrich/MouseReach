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
    p._save()
    assert len(said) == 1 and "end of segment 20" in said[0] and "missing one" in said[0]
    assert path.read_bytes() == before
    viewer.step[0] = max(p.boundaries) + 1838
    p.add_button.click()
    assert p.gw_plain.text() == "All 21 boundaries set. Press Save these cuts."
    p._save()
    assert len(said) == 1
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

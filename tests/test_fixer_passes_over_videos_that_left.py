"""The re-segmentation tool makes its list when it opens. A video that has
left the queue since then is passed over, never opened as an empty video."""
import shutil

import pytest

pytest.importorskip("napari")
from fixseg_support import build_panel, make_bundle  # noqa: E402

A, GONE, CUT, LAST = ("20250101_CNT0101_P1", "20250102_CNT0102_P1",
                      "20250103_CNT0103_P1", "20250104_CNT0104_P1")


@pytest.fixture
def panel(tmp_path, monkeypatch):
    for stem in (GONE, CUT, LAST):
        make_bundle(tmp_path, stem=stem)
    _, _, p = build_panel(tmp_path, monkeypatch, stem=A)
    root = tmp_path / "Review" / "deep_review"
    p._queue = [root / s for s in (A, GONE, CUT, LAST)]
    p._load_bundle(root / A)
    return p, root


def _leave(root, monkeypatch):
    shutil.rmtree(root / GONE)
    import mousereach.review.resegmented as r
    real = r.needs_recut
    monkeypatch.setattr(r, "needs_recut", lambda b, stem, *a, **k: (
        (False, "already cut") if stem == CUT else real(b, stem, *a, **k)))


def test_next_video_passes_over_the_ones_that_left(panel, monkeypatch):
    p, root = panel
    _leave(root, monkeypatch)
    p._next_video()
    assert p.video_stem == LAST
    assert not p._uncut
    assert [b.name for b in p._queue] == [LAST]
    assert not (root / GONE).exists()


def test_the_queue_is_finished_when_all_the_others_left(panel, monkeypatch):
    p, root = panel
    _leave(root, monkeypatch)
    shutil.rmtree(root / LAST)
    p._next_video()
    assert p._queue == []
    assert "Queue finished" in p.header.text()


def test_a_video_still_waiting_without_a_segments_file_is_opened(panel):
    p, root = panel
    (root / GONE / ("%s_segments.json" % GONE)).unlink()
    p._next_video()
    assert p.video_stem == GONE
    assert p._uncut

"""A finished video the watcher cannot take back because its file is open is
listed where the queue windows show it, and the line goes away once it has
returned. Invented ids, scratch folders only."""
import json
import os

import pytest

import mousereach.watcher.review_return as rr
from test_review_return_safety import FakeDB, _wire
from test_return_when_video_is_held_open import held

STEM = "20990101_PRJ0118_P1"

pytestmark = pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the move")


def test_an_open_video_is_listed_until_the_video_is_taken_back(tmp_path, monkeypatch):
    triage, _ = _wire(monkeypatch, tmp_path)
    from mousereach.review import causal_review_io as cio
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp_path / "review_records")
    monkeypatch.setattr(rr.Paths, "NAS_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(rr, "_return_retry_after", {})
    bundle = triage / STEM
    bundle.mkdir()
    (bundle / f"{STEM}.mp4").write_bytes(b"video")
    (bundle / f"{STEM}DLC_model.h5").write_bytes(b"pose")
    (bundle / f"{STEM}_segments.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rr, "_resolve_inputs", lambda *a, **k: (
        bundle / f"{STEM}.mp4", bundle / f"{STEM}DLC_model.h5"))

    def listed():
        from mousereach.watcher.attention import read_items
        return [i for i in read_items(tmp_path) if i.get("kind") == "return_blocked"]

    proc, db = tmp_path / "proc", FakeDB()
    # A held video whose copy cannot be proven complete: one that can goes back
    # from the copy (test_return_when_video_is_held_open).
    proven = rr._video_copy_stands
    monkeypatch.setattr(rr, "_video_copy_stands", lambda *a, **k: False)
    with held(bundle / f"{STEM}.mp4"):                    # a window holds the video
        assert not rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")
    (item,) = listed()
    assert item["needs_person"] and "video file is open in a review window" in item["says"]
    assert (bundle / f"{STEM}.mp4").is_file() and rr._return_backing_off(STEM)

    from mousereach.watcher.attention_actions import actions_for
    assert [k for k, _, _ in actions_for(item)] == ["note:wait"]
    pytest.importorskip("napari")
    from mousereach.review.queue_launcher_widget import ReviewQueuesWidget
    assert item["says"] in [r.get("says") for r in ReviewQueuesWidget._left_items()]

    rr._return_retry_after.clear()
    monkeypatch.setattr(rr, "_video_copy_stands", proven)
    assert rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")
    assert listed() == []

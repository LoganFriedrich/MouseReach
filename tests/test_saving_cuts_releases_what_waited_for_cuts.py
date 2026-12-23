"""Saving a video's cuts releases it when its cuts are what it waited for --
told by where it is held, not by the words of the routing reason -- and leaves
it held when it is held for something else. Invented ids, scratch folders only."""
import json

import pytest

from mousereach.review.hand_cuts import is_released, release_after_hand_cuts
from mousereach.review.release_cli import classify_queue

STEM = "20990101_ABC9901_P1"
CUTS = list(range(100, 2200, 100))          # 21 cuts: a finished set
FLAG = "reviewer flagged session 20990101_ABC9901"


@pytest.fixture
def queue(tmp_path, monkeypatch):
    from mousereach.config import Paths
    q = tmp_path / "deep"
    monkeypatch.setattr(Paths, "DEEP_REVIEW", q, raising=False)
    return q


def _bundle(queue, reason, step):
    b = queue / STEM
    b.mkdir(parents=True)
    record = {"routed_at": "2099-01-10T09:00:00", "routed_reason": reason}
    if step:
        record["held_at_step"] = step
    (b / f"{STEM}_routing.json").write_text(json.dumps(record), encoding="utf-8")
    (b / f"{STEM}_segments.json").write_text(json.dumps(
        {"boundaries": CUTS, "boundary_source": "human",
         "corrected_at": "2099-01-11T09:00:00",
         "boundary_calls": [{"frame": f, "action": "accepted"} for f in CUTS]}),
        encoding="utf-8")
    return b


@pytest.mark.parametrize("reason, step", [
    ("the filed boundaries were judged factually wrong", "segmentation"),
    ("pellet numbers look off by one", "segmentation"),
    (FLAG, None),                                  # an older record: no step, but in the queue
    (FLAG + " -- a boundary is in the wrong place", None),
    ("reviewer escalated from triage: bad segmentation", "segmentation"),
])
def test_saved_cuts_release_a_video_that_waited_for_its_cuts(queue, reason, step):
    b = _bundle(queue, reason, step)
    assert [s for s, _ in classify_queue(queue)["fixed_release"]] == [STEM]
    assert "Released" in release_after_hand_cuts(b, STEM)
    assert is_released(b, STEM)


@pytest.mark.parametrize("reason, step", [
    ("qc_needs_review", "segmentation"),
    ("qc_needs_review", None),
    ("triage_failed: the automatic quality check could not run on this video", "segmentation"),
    (FLAG + " -- video frozen between segments 14 and 18", None),
    ("the video is frozen halfway through", "segmentation"),
    ("staged for review", "segmentation"),
    ("", "segmentation"),
])
def test_saved_cuts_leave_a_video_held_for_something_else(queue, reason, step):
    b = _bundle(queue, reason, step)
    assert [s for s, _ in classify_queue(queue)["fixed_held"]] == [STEM]
    assert "NOT auto-released" in release_after_hand_cuts(b, STEM)
    assert not is_released(b, STEM)

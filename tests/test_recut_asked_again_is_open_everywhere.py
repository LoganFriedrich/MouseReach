"""A pellet a re-cut sends back to be asked again is open for every reader, and
one answer closes it.

WHY: an answer set aside by an earlier re-cut sits on a pellet that also holds a
newer answer, itself given before the last re-cut on the stretch as it was then
(a few frames off the pellet's own). The review gate asked that pellet while the
open-pellet count called it answered:
the return scan took the video back, the gate sent it to triage again, without
end, and neither review window offered it. Confirming the same answer also has
to end the question. (An applied answer on exactly the pellet's own frames that
agrees with the one aside is not asked at all:
test_answer_on_current_frames_is_not_asked_again.)

Built under tmp_path with invented ids.
"""
import json
from contextlib import contextmanager

import pytest

from phone_triage_support import (STEM, freeze_clock_and_name, make_bundle,
                                  point_roots_at)
from mousereach.review import causal_review_io as io
from mousereach.review import review_claims
from mousereach.review import triage_answers as ta
from mousereach.review.phone_triage.session import TriageSession
from mousereach.review.triage_status import triage_status
from mousereach.watcher.review_gate import recut_voided_open

# Before the save time freeze_clock_and_name fixes.
BEFORE, CUT_AT = "2099-01-01T09:00:00", "2099-01-01T10:00:00"
SPANS = {1: (50, 149), 2: (150, 249)}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    freeze_clock_and_name(monkeypatch)
    return point_roots_at(tmp_path, monkeypatch)


def _rec(num, span, outcome="untouched"):
    return {"segment_num": num, "pellet_num": num, "reviewer": "reviewer-b",
            "reviewed_at": BEFORE, "segment_span": {"start": span[0], "end": span[1]},
            "human": {"outcome": outcome, "causal_reach": None},
            "answers": {}, "notes": ""}


def _bundle(queue, asked=(1,)):
    """Pellets ``asked`` hold an answer given on the cuts the last re-cut
    replaced (two frames off, so it is applied as the same presentation) and,
    kept aside, the same answer given on still older cuts."""
    b = make_bundle(queue)
    (b / f"{STEM}_segments.json").write_text(json.dumps({
        "video_name": STEM, "boundaries": [50, 150, 250, 350],
        "boundary_source": "human", "corrected_at": CUT_AT,
        "algo_boundaries": [48, 148, 248, 350]}), encoding="utf-8")
    (b / f"{STEM}_pellet_outcomes.json").write_text(json.dumps({
        "video_name": STEM, "segments": [
            {"segment_num": n, "outcome": "untouched",
             "flagged_for_review": n in asked,
             "flag_reason": "answered_before_recut" if n in asked else None}
            for n in (1, 2, 3)]}), encoding="utf-8")
    (b / f"{STEM}_causal_review.json").write_text(json.dumps({
        "type": "causal_review", "video_stem": STEM, "reviewer": "reviewer-b",
        "reviewed_at": BEFORE,
        "segments": [_rec(n, (SPANS[n][0] - 2, SPANS[n][1] - 2)) for n in asked],
        "unmatched_answers": [_rec(n, (SPANS[n][0] - 5, SPANS[n][1] - 5)) for n in asked]}),
        encoding="utf-8")
    return b


def _open_now(b):
    return sorted(triage_status(b, STEM).unresolved)


def test_the_open_count_agrees_with_the_gate(queue):
    b = _bundle(queue)
    assert sorted(recut_voided_open(STEM, b)) == [1]
    assert _open_now(b) == [1]
    assert not triage_status(b, STEM).fully_resolved      # the scan keeps it
    assert ta.triage_bundle_eligible(b)                   # and it is offered


def test_confirming_the_same_answer_on_the_phone_ends_the_question(queue):
    b = _bundle(queue)
    s = TriageSession(queue)
    st = s.state()
    assert (st["segment_num"], st["pellet_count"]) == (1, 1)
    s.answer(1, "untouched", None, None, "")
    s.release()
    assert recut_voided_open(STEM, b) == set()
    assert _open_now(b) == []
    assert not ta.triage_bundle_eligible(b)


def test_one_answer_leaves_the_other_asked_pellet_open(queue):
    b = _bundle(queue, asked=(1, 2))
    s = TriageSession(queue)
    assert s.state()["pellet_count"] == 2
    s.answer(1, "untouched", None, None, "")
    s.release()
    assert _open_now(b) == [2]
    saved = {r["segment_num"]: r for r in json.loads(
        (b / f"{STEM}_causal_review.json").read_text(encoding="utf-8"))["segments"]}
    assert saved[1]["reviewed_at"] > CUT_AT
    assert (saved[2]["reviewer"], saved[2]["reviewed_at"]) == ("reviewer-b", BEFORE)


def test_an_answered_pellet_no_recut_sent_back_stays_answered(queue):
    b = _bundle(queue)
    doc = json.loads((b / f"{STEM}_causal_review.json").read_text(encoding="utf-8"))
    del doc["unmatched_answers"]
    (b / f"{STEM}_causal_review.json").write_text(json.dumps(doc), encoding="utf-8")
    assert recut_voided_open(STEM, b) == set()
    assert _open_now(b) == []


@pytest.fixture(scope="module")
def viewer():
    # As in test_phone_answer_equals_desktop_answer: one viewer, never closed.
    napari = pytest.importorskip("napari")
    yield napari.Viewer(show=False)


@contextmanager
def _window(viewer, b):
    from qtpy.QtGui import QShowEvent
    from mousereach.review.causal_review_widget import CausalReviewWidget
    w = CausalReviewWidget(viewer, triage_only=True)
    dock = viewer.window.add_dock_widget(w, area="right")
    try:
        w.showEvent(QShowEvent())
        w.load_from_manifest(json.loads(
            io.bundle_manifest_path(b).read_text(encoding="utf-8")), b)
        yield w
    finally:
        w._release_video_file()
        review_claims.release(b)
        viewer.window.remove_dock_widget(dock)


def test_the_window_walks_it_and_saving_the_pellet_ends_the_question(viewer, queue):
    b = _bundle(queue)
    with _window(viewer, b) as w:
        assert [w._segment_list[i]["segment_num"] for i in w._visible_indices()] == [1]
        w._save_segment_and_advance()          # nothing changed on the panel
        w._save_review()
    assert _open_now(b) == []


def test_saving_the_whole_review_without_saving_the_pellet_leaves_it_open(viewer, queue):
    b = _bundle(queue)
    with _window(viewer, b) as w:
        w._save_review()                       # shown, never saved as a pellet
    assert _open_now(b) == [1]

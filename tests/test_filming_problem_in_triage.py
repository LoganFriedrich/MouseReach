"""Pressing "Bad video, or a segment is missing" in the triage window: pellets that
cannot be used are answered on the spot, a problem that changes the pellets'
numbers goes to re-segmentation with the answer waiting there, and a video
that cannot be used leaves the queue whole. Built under tmp_path."""
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from phone_triage_support import BOUNDARIES, STEM, freeze_clock_and_name, make_bundle, point_roots_at
from mousereach.review import filming_problem as fp
from mousereach.review import filming_problem_dialog as dialog


@pytest.fixture
def queue(tmp_path, monkeypatch):
    freeze_clock_and_name(monkeypatch)
    return point_roots_at(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def viewer():
    # As in test_phone_answer_equals_desktop_answer: one viewer, never closed.
    napari = pytest.importorskip("napari")
    yield napari.Viewer(show=False)


@contextmanager
def _open(viewer, b, monkeypatch, kind, pellets, note):
    """The window on bundle ``b``, its question answered with ``kind``."""
    from qtpy.QtGui import QShowEvent
    from mousereach.review import review_claims
    from mousereach.review.causal_review_io import bundle_manifest_path
    from mousereach.review.causal_review_widget import CausalReviewWidget
    doc = fp.record(kind, pellets, note, "tester", None if kind == fp.UNUSABLE
                    else fp.plan(BOUNDARIES, kind, pellets))
    monkeypatch.setattr(dialog, "ask", lambda *a, **k: (doc, False, []))
    # Never the real watcher database.
    monkeypatch.setattr(CausalReviewWidget, "_watcher_db_for_move", lambda self: (None, None))
    w = CausalReviewWidget(viewer, triage_only=True)
    dock = viewer.window.add_dock_widget(w, area="right")
    try:
        w.showEvent(QShowEvent())
        w.load_from_manifest(json.loads(bundle_manifest_path(b).read_text(encoding="utf-8")), b)
        yield w
    finally:
        w._release_video_file()
        review_claims.release(b)
        viewer.window.remove_dock_widget(dock)


def test_an_unusable_pellet_is_answered_and_the_others_stay_open(viewer, queue, monkeypatch):
    b = make_bundle(queue)
    with _open(viewer, b, monkeypatch, "only", [1, 3], "tray stuck") as w:
        w._problem_btn.click()
        saved = {r["segment_num"]: r for r in json.loads(
            (b / f"{STEM}_causal_review.json").read_text(encoding="utf-8"))["segments"]}
        assert saved[2]["human"]["outcome"] == "no_pellet"
        assert (saved.get(1) or {}).get("human", {}).get("outcome") != "no_pellet"
        assert w._segment_list[w._current_seg_idx]["segment_num"] == 1


def test_a_late_start_waits_in_re_segmentation(viewer, queue, monkeypatch):
    from mousereach.review.causal_review_widget import CausalReviewWidget
    b = make_bundle(queue)
    sent = []
    monkeypatch.setattr(CausalReviewWidget, "_escalate_to_deep_review",
                        lambda self, why="": sent.append(why))
    with _open(viewer, b, monkeypatch, "started_late", [2], "") as w:
        w._problem_btn.click()
        assert len(sent) == 1 and sent[0]
        assert fp.suggestion(b, STEM)["kind"] == "started_late"
        assert not (b / f"{STEM}_causal_review.json").exists()


def test_an_unusable_video_leaves_the_queue_whole(viewer, queue, monkeypatch):
    b = make_bundle(queue)
    before = {p.name for p in b.iterdir()}
    with _open(viewer, b, monkeypatch, fp.UNUSABLE, [], "camera failed") as w:
        w._problem_btn.click()
        assert not b.exists()
        there = fp._problematic() / STEM
        assert before <= {p.name for p in there.iterdir()}
        assert "camera failed" in fp.set_aside_reason(STEM)

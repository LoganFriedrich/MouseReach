"""The intake limit (watcher.max_local_pending) counts only the videos intake
brought in that wait for the pipeline.

A video taken back from a review queue, ordered re-run from a step (both carry
a resume_stage) or a filed video's re-run (a reprocess_scope) sits in
'processing' too, but it did not come in through intake. Counted, a batch of
them held every new recording back at the gate. Built under tmp_path with
invented ids; nothing outside it is read or written.
"""
from types import SimpleNamespace

import pytest

from mousereach.watcher.db import WatcherDB
from mousereach.watcher.orchestrator import ProcessingOrchestrator

NEW = "20990101_ABC9901_P1"


def _row_to(db, vid, state):
    db.register_video(video_id=vid, source_path="x")
    for st in ("validated", "dlc_queued", "dlc_running", "dlc_complete", "processing"):
        db.update_state(vid, st)
        if st == state:
            break


@pytest.fixture
def server(tmp_path, monkeypatch):
    from mousereach.watcher import work_priority as wp
    monkeypatch.setattr(wp, "read_lab_priority", lambda *a, **k: None)
    wp.invalidate_lab_policy()
    o = ProcessingOrchestrator.__new__(ProcessingOrchestrator)
    o.db = WatcherDB(db_path=tmp_path / "w.db")
    o.processing_dir = tmp_path / "Processing"
    o.processing_dir.mkdir()
    o.config = SimpleNamespace(max_local_pending=2, also_process=False,
                               work_priority=None, max_retries=3)
    o._get_priority_animal = lambda: None
    o._archive_reachable = lambda: True
    o._held_elsewhere_active = lambda vid: False
    # The pipeline bucket would pick the waiting rows first; the gate is what
    # is under test, so the rows already here are not offered to it.
    o._waiting_for_hand_scores = lambda vid: False
    o._route_refused_waiting = lambda vid: False
    _row_to(o.db, NEW, "dlc_complete")
    yield o
    wp.invalidate_lab_policy()


_next = [10]


def _waiting(o, n, **fields):
    ids = []
    for _ in range(n):
        _next[0] += 1
        vid = "20990102_ABC%04d_P1" % _next[0]
        _row_to(o.db, vid, "processing")
        if fields:
            o.db.set_fields(vid, **fields)
        ids.append(vid)
    return ids


def _gate_open(o):
    """True when the intake bucket would take NEW in now (the count is below
    the limit): ask the count the gate uses directly."""
    rows = o.db.get_videos_in_state("processing")
    return sum(1 for v in rows if o._counts_against_intake(v)) < o.config.max_local_pending


def test_without_reruns_the_count_is_what_it_was(server):
    """Two ordinary intake rows fill the two slots, as before."""
    _waiting(server, 1)
    assert _gate_open(server)
    _waiting(server, 1)
    assert not _gate_open(server)


def test_review_returns_do_not_fill_the_gate(server):
    _waiting(server, 5, resume_stage="reach")
    assert _gate_open(server)


def test_ordered_reruns_from_segmentation_do_not_fill_the_gate(server):
    _waiting(server, 5, resume_stage="segmentation")
    assert _gate_open(server)


def test_filed_video_reruns_do_not_fill_the_gate(server):
    _waiting(server, 3, reprocess_scope="kinematics")
    assert _gate_open(server)


def test_intake_rows_still_count_beside_reruns(server):
    _waiting(server, 4, resume_stage="reach")
    _waiting(server, 1)
    assert _gate_open(server)                 # 1 intake row of 2
    vid = "20990103_ABC9999_P1"
    _row_to(server.db, vid, "processing")
    assert not _gate_open(server)             # 2 intake rows of 2


def test_new_recording_is_taken_in_while_reruns_wait(server, monkeypatch):
    """The whole pick: with ten re-runs waiting, intake still offers NEW once
    the pipeline bucket has nothing it may take now."""
    _waiting(server, 10, resume_stage="segmentation")
    # Every waiting re-run is held by a lane, so the pipeline bucket is empty
    # and the intake bucket is the one that answers.
    held = {v["video_id"] for v in server.db.get_videos_in_state("processing")}
    monkeypatch.setattr(server, "_held_by_lanes", lambda: held)
    work = server._select_work_item(admit_deferred=True)
    assert work is not None and work["type"] == "intake" and work["id"] == NEW


def test_before_the_change_the_same_reruns_blocked_intake(server, monkeypatch):
    """The same situation with re-runs counted (the old rule) gives no intake:
    the test above is not passing by accident."""
    _waiting(server, 10, resume_stage="segmentation")
    held = {v["video_id"] for v in server.db.get_videos_in_state("processing")}
    monkeypatch.setattr(server, "_held_by_lanes", lambda: held)
    monkeypatch.setattr(server, "_counts_against_intake", lambda row: True)
    assert server._select_work_item(admit_deferred=True) is None


def test_hand_score_and_refused_route_holds_still_do_not_count(server, monkeypatch):
    ids = _waiting(server, 2)
    monkeypatch.setattr(server, "_held_for_hand_scores", lambda vid: vid == ids[0])
    monkeypatch.setattr(server, "_held_for_refused_route", lambda vid: vid == ids[1])
    assert _gate_open(server)

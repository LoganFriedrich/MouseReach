"""A failed video's retry changes the row only when the item really starts.

WHY: the work loop asks the stop flag and the pause once more AFTER the pick.
An item not started then must stay exactly as it was. The retry bucket used
to set the row to 'processing' and write a 'retry started' log row while it
was being picked, so a retry picked just before a stop held an intake slot
until the next start, and a dry run's pick wrote to the database
(ProcessingOrchestrator._start_picked_item).

Built under tmp_path with invented ids; no real folder or database.
"""
from types import SimpleNamespace

import pytest

from mousereach.watcher.db import WatcherDB
from mousereach.watcher.orchestrator import ProcessingOrchestrator

VID = "20990101_ABC0401_P1"
OTHER = "20990101_ABC0402_P1"


@pytest.fixture
def orch(tmp_path):
    proc = tmp_path / "Processing"
    proc.mkdir()
    o = object.__new__(ProcessingOrchestrator)
    o.config = SimpleNamespace(max_retries=3, max_local_pending=2,
                               also_process=False, work_priority=None,
                               poll_interval_seconds=0, drain_seconds=0,
                               pipeline_lanes=1)
    o.db = WatcherDB(tmp_path / "w.db")
    o.processing_dir = proc
    o.staging_dir = None
    o.hostname = "NODE-T"
    o._score_waits = {}
    o._archive_backoff = {}
    o._get_priority_animal = lambda: None
    return o


def _failed_once(o, vid=VID):
    o.db.register_video(video_id=vid, source_path="x")
    o.db.force_state(vid, "processing", reason="test")
    o.db.mark_failed(vid, "segmentation failed: boom")
    o.db.set_fields(vid, last_error_at=None)          # its wait is over
    for n in (f"{vid}.mp4", f"{vid}DLC_resnet50_TestOct1shuffle1_1000.h5"):
        (o.processing_dir / n).write_text("x", encoding="utf-8")


def _retry_log_rows(o, vid=VID):
    return [r for r in o.db.get_recent_log(limit=1000)
            if r.get("video_id") == vid and r.get("step") == "retry"]


def test_picking_a_retry_writes_nothing(orch):
    _failed_once(orch)
    work = orch._select_work_item()
    assert work and work["type"] == "pipeline" and work["id"] == VID
    assert work.get("retry_note")
    row = orch.db.get_video(VID)
    assert row["state"] == "failed"
    assert row["error_count"] == 1
    assert _retry_log_rows(orch) == []


def test_starting_the_item_starts_the_retry_once(orch):
    _failed_once(orch)
    work = orch._select_work_item()
    orch._start_picked_item(work)
    assert orch.db.get_video(VID)["state"] == "processing"
    assert "retry_note" not in work
    assert len(_retry_log_rows(orch)) == 1
    orch._start_picked_item(work)                     # a second call does nothing
    assert len(_retry_log_rows(orch)) == 1


def test_starting_any_other_item_changes_no_row(orch):
    _failed_once(orch, OTHER)
    orch.db.register_video(video_id=VID, source_path="x")
    orch._start_picked_item({"type": "intake", "id": VID, "data": {}})
    assert orch.db.get_video(VID)["state"] == "discovered"
    assert orch.db.get_video(OTHER)["state"] == "failed"


def test_the_one_item_path_starts_the_retry_before_the_handler(orch, monkeypatch):
    """_run_work_item (the first item after a scan, and every drain item)
    starts the retry first, so the handler sees the row in 'processing'."""
    _failed_once(orch)
    seen = []
    monkeypatch.setattr(orch, "_dispatch_guarded",
                        lambda w: seen.append(orch.db.get_video(w["id"])["state"]) or True)
    monkeypatch.setattr(orch, "_begin_work", lambda w: None, raising=False)
    monkeypatch.setattr(orch, "_end_work", lambda w, a: None, raising=False)
    from mousereach.watcher.cycle_timer import CycleTimer
    orch._cycle = CycleTimer()
    work = orch._select_work_item()
    orch._run_work_item(work)
    assert seen == ["processing"]
    assert len(_retry_log_rows(orch)) == 1


def test_a_retry_picked_and_not_started_is_picked_again(orch):
    """Picked, then a stop: nothing ran. The next start picks it again with
    the same attempt number."""
    _failed_once(orch)
    first = orch._select_work_item()
    again = orch._select_work_item()
    assert again and again["id"] == VID
    assert again["retry_note"] == first["retry_note"]

"""A video that failed for a machine reason with no files on this machine is
taken in again from the posed folder: a few times, with a growing wait, then
it stays 'failed' and the status says no automatic try is left.

WHY: the failed-video retry runs only a row whose video and pose are in the
processing folder. A video that failed before or while it was taken in (its
pose missing here, an error during the copy) has no files there, so it stayed
'failed' for good although its posed copy was in the posed folder all along
(orchestrator.ProcessingOrchestrator._failed_intake_due,
state.WatcherStateManager.discover_dlc_staged).

tmp_path only; Paths is patched.
"""
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from mousereach.watcher import repose
from mousereach.watcher import orchestrator as orch
from mousereach.watcher.db import RETRY_WAIT_CAP_S, WatcherDB, retry_wait_seconds
from mousereach.watcher.state import WatcherStateManager

VID = "20990101_ABC0501_P1"
POSE = f"{VID}DLC_resnet50_TestOct1shuffle1_1000.h5"


@pytest.fixture
def env(tmp_path, monkeypatch):
    from mousereach.config import Paths
    nas = tmp_path / "nas"
    work = tmp_path / "work"
    dirs = {"NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed",
            "DLC_STAGING": nas / "Processing" / "Posed",
            "PROCESSING_ROOT": work, "PROCESSING": work / "Processing",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review"}
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, d, raising=False)
    monkeypatch.setattr(repose, "declared_scorer", lambda: "")
    db = WatcherDB(db_path=tmp_path / "w.db")
    cfg = SimpleNamespace(stability_wait_seconds=0, max_retries=3)
    state = WatcherStateManager(db, cfg)
    o = object.__new__(orch.ProcessingOrchestrator)
    o.db = db
    o.config = cfg
    o.hostname = "SERVER"
    o.staging_dir = Paths.DLC_STAGING
    o.processing_dir = Paths.PROCESSING
    state.failed_intake_due = o._failed_intake_due
    return SimpleNamespace(Paths=Paths, db=db, state=state, orch=o)


def _posed(env):
    (env.Paths.DLC_STAGING / f"{VID}.mp4").write_bytes(b"v")
    (env.Paths.DLC_STAGING / POSE).write_bytes(b"p")


def _failed(env, times=1, ago_s=None, **fields):
    env.db.register_video(VID, str(env.Paths.DLC_STAGING / f"{VID}.mp4"))
    env.db.force_state(VID, "processing", reason="test")
    for _ in range(times):
        env.db.mark_failed(VID, f"DLC h5 not found for {VID}")
    when = None if ago_s is None else (datetime.now() - timedelta(seconds=ago_s)).isoformat()
    env.db.set_fields(VID, last_error_at=when, **fields)


def test_the_wait_grows_and_has_a_cap():
    assert retry_wait_seconds(0) == 3600
    assert retry_wait_seconds(1) == 3600
    assert retry_wait_seconds(2) == 7200
    assert retry_wait_seconds(3) == 14400
    assert retry_wait_seconds(50) == RETRY_WAIT_CAP_S
    assert retry_wait_seconds("x") == 3600


def test_a_failed_video_with_no_files_here_is_taken_in_again(env):
    _posed(env)
    _failed(env, times=1, ago_s=3700)
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == [VID]
    row = env.db.get_video(VID)
    assert row["state"] == "dlc_complete"
    assert row["error_count"] == 1                   # the tries stay counted
    assert row["error_message"] is None
    assert row["dlc_output_path"] == str(env.Paths.DLC_STAGING / POSE)


def test_not_before_its_wait_is_over(env):
    _posed(env)
    _failed(env, times=2, ago_s=3700)                # the second wait is two hours
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"
    env.db.set_fields(VID, last_error_at=(datetime.now() - timedelta(seconds=7300)).isoformat())
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == [VID]


def test_not_after_its_last_try(env):
    _posed(env)
    _failed(env, times=3, ago_s=10 ** 6)
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


def test_not_when_its_posed_files_are_gone(env):
    _failed(env, times=1, ago_s=10 ** 6)
    (env.Paths.DLC_STAGING / POSE).write_bytes(b"p")  # the pose, not the video
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


def test_not_when_its_files_are_here_the_failed_retry_runs_it(env):
    _posed(env)
    _failed(env, times=1, ago_s=10 ** 6)
    (env.Paths.PROCESSING / f"{VID}.mp4").write_bytes(b"v")
    (env.Paths.PROCESSING / POSE).write_bytes(b"p")
    env.db.set_fields(VID, dlc_output_path=str(env.Paths.PROCESSING / POSE))
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"
    assert env.orch._failed_retry_due(env.db.get_video(VID))


@pytest.mark.parametrize("fields", [
    {"resume_stage": "outcomes"},                    # back from review
    {"processing_completed_at": "2099-01-01T00:00:00"},  # analysed once already
])
def test_not_a_row_that_is_not_a_first_pass(env, fields):
    _posed(env)
    _failed(env, times=1, ago_s=10 ** 6, **fields)
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


def test_not_a_filed_videos_rerun(env):
    _posed(env)
    env.db.register_video(VID, "x")
    env.db.force_state(VID, "processing", reason="test")
    env.db.update_state(VID, "processed")
    env.db.update_state(VID, "archiving")
    env.db.update_state(VID, "archived")
    env.db.force_state(VID, "outdated", reason="test", reprocess_scope="kinematics")
    env.db.force_state(VID, "processing", reason="test re-run")
    env.db.mark_failed(VID, "boom")
    env.db.set_fields(VID, last_error_at=None)
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


def test_not_a_row_routed_to_review_in_this_round(env):
    _posed(env)
    _failed(env, times=1, ago_s=10 ** 6, held_at_step="outcome")
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


@pytest.mark.parametrize("queue", ["TRIAGE_REVIEW", "DEEP_REVIEW"])
def test_not_while_its_bundle_is_in_a_review_queue(env, queue):
    # A route into a queue that failed after the files had moved: the row is
    # 'failed' with nothing here, the posed copy is still there, and the
    # bundle a person may work in is in the queue. Taking it in again would
    # analyse it a second time beside that bundle.
    _posed(env)
    _failed(env, times=1, ago_s=10 ** 6)
    bundle = getattr(env.Paths, queue) / VID
    bundle.mkdir(parents=True)
    (bundle / f"{VID}.mp4").write_bytes(b"v")
    (bundle / POSE).write_bytes(b"p")
    (bundle / f"{VID}_segments.json").write_text("{}")
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"
    # Once the queue folder is gone, it is taken in as usual.
    import shutil
    shutil.rmtree(bundle)
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == [VID]


def test_another_role_leaves_failed_rows_alone(env):
    _posed(env)
    _failed(env, times=1, ago_s=10 ** 6)
    env.state.failed_intake_due = None
    assert env.state.discover_dlc_staged(env.Paths.DLC_STAGING) == []
    assert env.db.get_video(VID)["state"] == "failed"


def test_the_failed_retry_waits_longer_after_each_failure(env):
    _failed(env, times=2, ago_s=3700)
    (env.Paths.PROCESSING / f"{VID}.mp4").write_bytes(b"v")
    (env.Paths.PROCESSING / POSE).write_bytes(b"p")
    env.db.set_fields(VID, dlc_output_path=str(env.Paths.PROCESSING / POSE))
    assert not env.orch._failed_retry_due(env.db.get_video(VID))
    env.db.set_fields(VID, last_error_at=(datetime.now() - timedelta(seconds=7300)).isoformat())
    assert env.orch._failed_retry_due(env.db.get_video(VID))


def test_the_status_says_which_failed_videos_have_tries_left(env, monkeypatch, capsys):
    import mousereach.config as config
    import mousereach.watcher.cli as cli
    monkeypatch.setattr(config.WatcherConfig, "load",
                        classmethod(lambda cls: SimpleNamespace(max_retries=3)))
    _failed(env, times=1, ago_s=0)
    other = "20990101_ABC0502_P1"
    env.db.register_video(other, "x")
    env.db.force_state(other, "processing", reason="test")
    for _ in range(3):
        env.db.mark_failed(other, "boom")
    cli._print_held_and_failed(env.db)
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Failed (2) -- 1 with automatic tries left" in out
    line = [l for l in out.splitlines() if VID in l][0]
    assert "tried again by itself" in line
    line = [l for l in out.splitlines() if other in l][0]
    assert "no automatic tries left" in line

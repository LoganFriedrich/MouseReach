"""A single machine that does everything poses first, helps the pipeline when it
has nothing to pose, then idles -- and can run beside other pipeline machines
without two of them taking the same video.

WHY: the machine with the graphics card is the only one that can pose, so
pipeline work must never hold posing back; and posed videos and review queues
are shared places, claimed only by whoever is working an item.

Two "machines" here are two orchestrators with their own databases and local
folders, sharing one posed folder, one review root and one status folder, all
under tmp_path. Handlers are built without the constructor.
"""
import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

import mousereach.watcher.orchestrator as orch
import mousereach.watcher.repose as repose
import mousereach.watcher.review_gate as rg
import mousereach.watcher.review_return as rr
from mousereach.watcher import claim_marker, node_status
from mousereach.watcher.db import WatcherDB, retry_wait_seconds
from mousereach.watcher.orchestrator import DLCOrchestrator, ProcessingOrchestrator
from mousereach.watcher.pose_first import PIPELINE, POSING, PoseFirst
from mousereach.watcher.state import WatcherStateManager

POSE = "DLC_resnet101_MPSAOct27shuffle3_100000"
VIDS = [f"20250101_CNT01{i:02d}_P1" for i in range(1, 8)]
V1 = VIDS[0]


@pytest.fixture
def share(tmp_path, monkeypatch):
    nas = tmp_path / "share"
    dirs = {
        "NAS_ROOT": nas,
        "DLC_STAGING": nas / "Processing" / "Posed",
        "REVIEW_ROOT": nas / "Processing" / "Review",
        "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
        "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
        "SINGLE_ANIMAL_OUTPUT": nas / "Unanalyzed" / "Single_Animal",
        "ANALYZED_OUTPUT": nas / "Analyzed",
        "PROCESSING_ROOT": tmp_path / "local",
        "DLC_QUEUE": tmp_path / "local" / "DLC_Queue",
        "PROCESSING": tmp_path / "local" / "Processing",
    }
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(orch.Paths, name, d, raising=False)
    status = nas / "Processing" / ".node_status"
    status.mkdir()
    monkeypatch.setattr(repose, "declared_scorer", lambda: POSE)
    from mousereach.review import causal_review_io as cio
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp_path / "records")
    return SimpleNamespace(tmp=tmp_path, status=status,
                           **{k.lower(): v for k, v in dirs.items()})


def _config(**kw):
    d = dict(also_process=False, max_retries=3, max_local_pending=2,
             work_priority=None, pipeline_lanes=1)
    d.update(kw)
    return SimpleNamespace(**d)


def _machine(cls, name, share):
    node = object.__new__(cls)
    node.hostname = name
    node.db = WatcherDB(db_path=share.tmp / f"{name}_{cls.__name__}.db")
    node.config = _config()
    node.staging_dir = share.dlc_staging
    node.processing_dir = share.tmp / name / "Processing"
    node.processing_dir.mkdir(parents=True, exist_ok=True)
    node._sync_to_connectome = lambda *a, **k: None
    node._backup_local_db = lambda: None
    if cls is ProcessingOrchestrator:
        node.state = WatcherStateManager(node.db, node.config)
    return node


def _report(share, host, age_s=0.0):
    p = share.status / f"{host}.json"
    p.write_text("{}", encoding="ascii")
    t = time.time() - age_s
    os.utime(p, (t, t))


def _post(share, vid):
    """A pose another PC put in the posed folder."""
    (share.dlc_staging / f"{vid}.mp4").write_bytes(b"video")
    (share.dlc_staging / f"{vid}{POSE}.h5").write_bytes(b"pose")


def _queue(node, share, vid):
    f = share.dlc_queue / f"{vid}.mp4"
    f.write_bytes(b"video")
    node.db.register_video(video_id=vid, source_path=str(f), current_path=str(f))
    node.db.force_state(vid, "dlc_queued", reason="test", current_path=str(f))


def _pose_done(node, gate_work):
    node.db.force_state(gate_work["id"], "archived", reason="test: posed")
    node._tell_pose_first(gate_work, True)


def _take(node):
    """One pipeline pick and, for an intake, the real intake."""
    work = node._get_next_work_item()
    if work and work["type"] == "intake":
        ok = node._intake_from_staging(work)
        node._tell_pose_first(work, ok)
    elif work and work["type"] == "pipeline":
        node.db.force_state(work["id"], "archived", reason="test: ran and filed")
    return work


# ------------------------------------------------------------ (a) the order

def test_pose_first_then_a_bounded_batch_then_idle(share, caplog):
    pose = _machine(DLCOrchestrator, "BOTH", share)
    proc = _machine(ProcessingOrchestrator, "BOTH", share)
    gate = PoseFirst(batch=2)
    pose.pose_first, pose.pose_first_side = gate, POSING
    proc.pose_first, proc.pose_first_side = gate, PIPELINE
    for vid in VIDS[1:6]:
        _post(share, vid)
    proc.state.discover_dlc_staged(share.dlc_staging)

    # before the posing half has looked, nothing is taken
    assert proc._get_next_work_item() is None
    # something to pose: the pipeline takes nothing
    _queue(pose, share, V1)
    posing = pose._get_next_work_item()
    assert posing["type"] == "single_dlc"
    assert proc._get_next_work_item() is None
    _pose_done(pose, posing)

    # nothing to pose: a batch of two new videos, each run through
    assert pose._get_next_work_item() is None
    done = [_take(proc) for _ in range(4)]
    assert [w["type"] for w in done] == ["intake", "intake", "pipeline", "pipeline"]
    # batch done: nothing new until the posing half has looked again
    assert _take(proc) is None
    assert pose._get_next_work_item() is None
    assert _take(proc)["type"] == "intake"

    # a video to pose arrives mid-batch: the one in hand is finished, no new one
    _queue(pose, share, VIDS[6])
    posing = pose._get_next_work_item()
    assert posing["id"] == VIDS[6]
    assert _take(proc)["type"] == "pipeline"
    assert _take(proc) is None
    assert len(proc.db.get_videos_in_state("dlc_complete")) == 2
    _pose_done(pose, posing)

    with caplog.at_level(logging.INFO, logger="mousereach.watcher.pose_first"):
        for _ in range(8):
            if pose._get_next_work_item() is None:
                _take(proc)
    assert not proc.db.get_videos_in_state("dlc_complete")
    assert sum("Idle: nothing to pose" in r.message for r in caplog.records) == 1
    assert gate.idle_since


def test_idle_is_repeated_at_the_slow_interval_and_shown_in_the_status(share, caplog):
    now = [0.0]
    gate = PoseFirst(batch=2, clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger="mousereach.watcher.pose_first"):
        for t in (0, 30, 60, 1900, 1930):
            now[0] = t
            gate.pose_picked(None)
            gate.pipeline_picked(None)
    said = [r.message for r in caplog.records]
    assert len(said) == 2 and said[1].startswith("Still idle")

    posing = gate.merged_report(POSING, {"doing": None, "done_last_hour": 1})
    assert posing["idle_since"]
    node_status.write(share.nas_root, node_status.WORKING, hostname="BOTH", extra=posing)
    assert "idle since" in node_status.describe(share.nas_root)
    # one status file for the machine: a half with work shows through the other
    busy = {"doing": {"type": "intake", "id": V1, "since": "now"}, "done_last_hour": 2}
    gate.merged_report(PIPELINE, busy)
    merged = gate.merged_report(POSING, {"doing": None, "done_last_hour": 1})
    assert merged["doing"]["id"] == V1 and merged["done_last_hour"] == 3


def test_a_pose_item_that_cannot_start_does_not_hold_the_pipeline(share):
    pose = _machine(DLCOrchestrator, "BOTH", share)
    gate = PoseFirst(batch=2)
    pose.pose_first, pose.pose_first_side = gate, POSING
    _queue(pose, share, V1)
    work = pose._get_next_work_item()
    assert gate.room() == 0
    pose._tell_pose_first(work, False)          # declined, row left as it was
    assert gate.room() == 2
    pose._get_next_work_item()                  # picked again: still not work
    assert gate.room() == 2


def test_a_posing_half_that_ended_does_not_hold_the_pipeline():
    gate = PoseFirst(batch=1)
    assert gate.room() == 0
    gate.pose_gone()
    assert gate.room() == 1


# ------------------------------------------------------------ (b) backoff

def _age_error(db, vid, seconds):
    conn = db._get_connection()
    try:
        conn.execute("UPDATE videos SET last_error_at=? WHERE video_id=?",
                     ((datetime.now() - timedelta(seconds=seconds)).isoformat(), vid))
        conn.commit()
    finally:
        conn.close()


def test_the_wait_doubles_and_is_capped():
    waits = [retry_wait_seconds(n) for n in range(1, 8)]
    assert waits == [3600, 7200, 14400, 28800, 28800, 28800, 28800]


def test_a_failed_pose_waits_longer_each_time_and_survives_a_restart(share):
    pose = _machine(DLCOrchestrator, "BOTH", share)
    pose.config.max_retries = 3
    gate = PoseFirst(batch=2)
    pose.pose_first, pose.pose_first_side = gate, POSING
    _queue(pose, share, V1)
    for failures, wait in ((1, 3600), (2, 7200)):
        pose.db.mark_failed(V1, "DLC failed")
        # not offered, and not pose work: the pipeline may run
        _age_error(pose.db, V1, wait - 60)
        pose.db = WatcherDB(db_path=pose.db.db_path)        # a restart
        assert pose._get_next_work_item() is None, failures
        assert gate.room() == 2
        _age_error(pose.db, V1, wait + 60)
        work = pose._get_next_work_item()
        assert (work["type"], work["id"]) == ("single_dlc", V1), failures
        assert pose.db.get_video(V1)["error_count"] == failures
    pose.db.mark_failed(V1, "DLC failed")                   # the third: no more
    _age_error(pose.db, V1, 10 * 86400)
    assert pose._get_next_work_item() is None
    assert pose.db.get_video(V1)["state"] == "failed"


# ------------------------------------------------ (c) two pipeline machines

def _pipeline_pair(share):
    a = _machine(ProcessingOrchestrator, "NODE-A", share)
    b = _machine(ProcessingOrchestrator, "NODE-B", share)
    _report(share, "NODE-A"), _report(share, "NODE-B")
    return a, b


def test_two_machines_never_take_the_same_posed_video(share):
    a, b = _pipeline_pair(share)
    _post(share, V1)
    for node in (a, b):
        node.state.discover_dlc_staged(share.dlc_staging)
    wa, wb = a._get_next_work_item(), b._get_next_work_item()
    assert wa["id"] == wb["id"] == V1            # both want it at once
    assert a._intake_from_staging(wa) is not False
    assert b._intake_from_staging(wb) is False
    assert not (b.processing_dir / f"{V1}.mp4").exists()
    assert b._get_next_work_item() is None


def test_a_stopped_machines_posed_claim_is_recovered(share):
    a, b = _pipeline_pair(share)
    _post(share, V1)
    for node in (a, b):
        node.state.discover_dlc_staged(share.dlc_staging)
    a._intake_from_staging(a._get_next_work_item())
    _report(share, "NODE-A", age_s=claim_marker.GONE_AFTER_S + 600)
    _report(share, "NODE-B")
    assert b._intake_from_staging(b._get_next_work_item()) is not False
    assert (b.processing_dir / f"{V1}.mp4").exists()


def _finished_review(share, stem):
    """A triage bundle whose one question a person has answered."""
    bundle = share.triage_review / stem
    bundle.mkdir(parents=True)
    files = {
        "_segments.json": {"overall_confidence": 0.0, "boundaries": []},
        "_pellet_outcomes.json": {"segments": [{"segment_num": 3, "outcome": "triaged"}]},
        "_deep_review_cleared.json": {"cleared_by": "tester"},
        "_causal_review.json": {"segments": [
            {"segment_num": 3, "human": {"outcome": "untouched"},
             "answers": {"reviewed": True}}]},
    }
    for suffix, body in files.items():
        (bundle / f"{stem}{suffix}").write_text(json.dumps(body), encoding="utf-8")
    (bundle / f"{stem}.mp4").write_bytes(b"video")
    (bundle / f"{stem}{POSE}.h5").write_bytes(b"pose")
    return bundle


def _scan(node, monkeypatch):
    """The real review return, run as ``node``'s machine."""
    monkeypatch.setattr(rr.socket, "gethostname", lambda: node.hostname)
    rr.forget_return_backoffs()
    return rr.scan_review_queues(node.db, node.processing_dir)


def test_two_machines_never_take_the_same_finished_review(share, monkeypatch):
    a, b = _pipeline_pair(share)
    bundle = _finished_review(share, V1)
    # A is in the middle of taking it: B leaves it alone
    monkeypatch.setattr(rr.socket, "gethostname", lambda: "NODE-A")
    claims = share.review_root / ".return_claims"
    assert claim_marker.take(claims, V1, "NODE-A", suffix=".claim")
    assert _scan(b, monkeypatch)["triage_returned"] == 0
    assert bundle.exists()
    # A stops reporting: B recovers the claim and takes the review
    _report(share, "NODE-A", age_s=claim_marker.GONE_AFTER_S + 600)
    _report(share, "NODE-B")
    assert _scan(b, monkeypatch)["triage_returned"] == 1
    assert (b.processing_dir / f"{V1}.mp4").exists()
    assert _scan(a, monkeypatch)["triage_returned"] == 0
    assert not list(a.processing_dir.iterdir())


# ----------------------------- (d) a video another PC posed

def test_a_both_role_pc_takes_a_video_another_pc_posed(share):
    pose = _machine(DLCOrchestrator, "BOTH", share)
    proc = _machine(ProcessingOrchestrator, "BOTH", share)
    gate = PoseFirst(batch=2)
    pose.pose_first, pose.pose_first_side = gate, POSING
    proc.pose_first, proc.pose_first_side = gate, PIPELINE
    _post(share, V1)                        # this PC has never heard of it
    proc.state.discover_dlc_staged(share.dlc_staging)
    assert pose._get_next_work_item() is None
    assert _take(proc)["type"] == "intake"
    assert proc.db.get_video(V1)["state"] == "processing"
    assert (proc.processing_dir / f"{V1}.mp4").exists()


# ------------------------------------------- (e) shared queues, held by nobody

def test_review_queues_are_the_shared_folders_not_the_local_root(tmp_path):
    """The real settings of a PC whose working folder is local."""
    import subprocess
    import sys
    home = tmp_path / "home"
    (home / ".mousereach").mkdir(parents=True)
    local, nas = tmp_path / "local", tmp_path / "nas"
    (home / ".mousereach" / "config.json").write_text(json.dumps(
        {"processing_root": str(local), "nas_root": str(nas)}), encoding="utf-8")
    env = dict(os.environ, USERPROFILE=str(home), HOME=str(home))
    out = subprocess.run(
        [sys.executable, "-c",
         "from mousereach.config import Paths as P;"
         "print(P.TRIAGE_REVIEW);print(P.DEEP_REVIEW);print(P.REVIEW_ROOT)"],
        env=env, capture_output=True, text=True, check=True).stdout.split("\n")
    review = nas / "Processing" / "Review"
    assert [Path(p) for p in out[:3]] == [review / "triage", review / "deep_review", review]


def test_another_machine_takes_back_and_files_a_video_the_first_routed(share, monkeypatch):
    a, b = _pipeline_pair(share)
    _post(share, V1)
    for node in (a, b):
        node.state.discover_dlc_staged(share.dlc_staging)
    a._intake_from_staging(a._get_next_work_item())
    claims = share.dlc_staging / ".claims"

    # A sends it to the shared triage queue
    rg.route_to_queue(V1, a.processing_dir, share.triage_review, reason="test",
                      db=a.db, db_state="triage")
    assert (share.triage_review / V1 / f"{V1}.mp4").exists()
    assert not (share.tmp / "local" / "Review").exists()
    assert not (share.tmp / "NODE-A" / "Review").exists()
    assert not list(a.processing_dir.glob(f"{V1}*"))     # no working copy left
    a._sweep_posed_claims()
    assert claim_marker.holder(claims, V1, ".claimed") is None   # held by nobody

    # a person finishes the review; B takes it back
    bundle = share.triage_review / V1
    for suffix, body in (
            ("_segments.json", {"overall_confidence": 0.0, "boundaries": []}),
            ("_pellet_outcomes.json",
             {"segments": [{"segment_num": 3, "outcome": "triaged"}]}),
            ("_deep_review_cleared.json", {"cleared_by": "tester"}),
            ("_causal_review.json", {"segments": [
                {"segment_num": 3, "human": {"outcome": "untouched"},
                 "answers": {"reviewed": True}}]})):
        (bundle / f"{V1}{suffix}").write_text(json.dumps(body), encoding="utf-8")
    assert _scan(b, monkeypatch)["triage_returned"] == 1
    assert claim_marker.holder(claims, V1, ".claimed") == "NODE-B"
    work = b._get_next_work_item()
    assert (work["type"], work["id"]) == ("pipeline", V1)

    # A's stale 'triage' row neither blocks B nor makes A take it again
    a._posed_claim_swept = None
    a._sweep_posed_claims()
    assert claim_marker.holder(claims, V1, ".claimed") == "NODE-B"
    a.state.discover_dlc_staged(share.dlc_staging)
    assert a._get_next_work_item() is None

    # B files it (the analysis and filing steps themselves are not run here)
    b.db.force_state(V1, "archived", reason="test: filed")
    for f in share.dlc_staging.glob(f"{V1}*"):
        f.unlink()
    b._release_claim(V1)
    a._posed_claim_swept = None
    a._sweep_posed_claims()
    a.state.discover_dlc_staged(share.dlc_staging)
    assert a._get_next_work_item() is None
    assert a.db.get_video(V1)["state"] == "triage"


def test_the_automatic_watcher_gives_both_halves_one_order_of_work(tmp_path, monkeypatch):
    import threading
    import mousereach.config as mr_config
    from mousereach.watcher.standalone import StandaloneOrchestrator
    monkeypatch.setattr(mr_config, "require_processing_root", lambda: tmp_path)
    seen = {}

    class Half:
        working_dir = None

        def __init__(self, name):
            self.name = name

        def run(self, evt):
            seen[self.name] = (self.pose_first, self.pose_first_side)

    monkeypatch.setattr(orch, "DLCOrchestrator", lambda c, d: Half("posing"))
    monkeypatch.setattr(orch, "ProcessingOrchestrator", lambda c, d: Half("processing"))
    cfg = mr_config.WatcherConfig({"mode": "standalone", "idle_pipeline_batch": 7})
    StandaloneOrchestrator(cfg, object(), posing_db=object()).run(threading.Event())
    assert seen["posing"][0] is seen["processing"][0]
    assert seen["posing"][0].batch == 7
    assert (seen["posing"][1], seen["processing"][1]) == (POSING, PIPELINE)

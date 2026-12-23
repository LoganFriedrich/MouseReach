"""The stop flag is honoured inside the long scans, not only between cycles.

WHY: the watcher looked at watcher_stop.flag once per cycle. The first cycle
after a start (the version scan, the posed-folder intake with its claims, and
the review return over a queue of thousands of bundles) took about an hour, so
a stop asked for during it was seen about an hour later; and a stop seen
part-way through the scans still started the next work item, which ran to its
end first.

WHAT MUST HOLD (the return scan's own stop tests are in
test_review_status_cache_on_disk.py):
  * the loop starts no work item after a stop that was asked for during its
    scans, and exits through its normal path;
  * the version scan, the posed-folder intake and the claim sweep each end
    between two of their items -- never inside one -- and what they did not
    reach is reached by the next scan;
  * what a partly done scan knows is never used as if it were the whole:
    no list of "filed videos with no manifest" is written from it;
  * the scan phase ends between its steps, and passes the stop question and the
    cache file to the review return.

tmp_path only, invented ids.
"""
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

import mousereach.watcher.orchestrator as orch
import mousereach.watcher.reprocessor as rp
from mousereach.config import Paths
from mousereach.watcher import claim_marker
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.orchestrator import DLCOrchestrator, ProcessingOrchestrator
from mousereach.watcher.state import WatcherStateManager

from test_version_scan_cache_on_disk import _set_up, STEM, STEM_B
from test_reprocessor_archive_skip import StubDB
from test_singles_intake_claim import env as singles_env  # noqa: F401


# ------------------------------------------------------------------ the loop

class _Stub:
    def __init__(self):
        self.db = SimpleNamespace()
        self.config = SimpleNamespace(poll_interval_seconds=0.01)
        self.worked = 0
        self.scanned = 0

    def shutdown(self):
        pass


def _loop_node(tmp_path, monkeypatch, cls=DLCOrchestrator):
    o = object.__new__(cls)
    stub = _Stub()
    o.db, o.config, o.shutdown = stub.db, stub.config, stub.shutdown
    o._stub = stub
    monkeypatch.setattr(orch, "require_processing_root", lambda: tmp_path)
    o._reclaim_orphaned_work = lambda: {}
    o._maybe_review_reprocess_scan = lambda *a, **k: None

    def get_next():
        stub.worked += 1
        return None
    o._get_next_work_item = get_next
    return o


def test_no_work_item_is_started_after_a_stop_asked_for_during_the_scans(
        tmp_path, monkeypatch):
    o = _loop_node(tmp_path, monkeypatch)

    def scan_that_is_asked_to_stop():
        o._stub.scanned += 1
        (tmp_path / "watcher_stop.flag").write_text("stop", encoding="ascii")
    o._scan_phase = scan_that_is_asked_to_stop

    finished = []
    t = threading.Thread(target=lambda: (o.run(threading.Event()), finished.append(1)))
    t.start()
    t.join(10)

    assert finished == [1], "the loop did not exit"
    assert o._stub.scanned == 1
    assert o._stub.worked == 0, "an item was started after the stop was asked for"


def test_a_loop_nobody_stops_still_works_after_its_scans(tmp_path, monkeypatch):
    o = _loop_node(tmp_path, monkeypatch)
    ev = threading.Event()
    o._scan_phase = lambda: None
    inner = o._get_next_work_item

    def one_item():
        inner()
        ev.set()
    o._get_next_work_item = one_item
    o.run(ev)
    assert o._stub.worked == 1


def test_the_same_loop_serves_the_processing_role(tmp_path, monkeypatch):
    o = _loop_node(tmp_path, monkeypatch, ProcessingOrchestrator)
    (tmp_path / "watcher_stop.flag").write_text("stop", encoding="ascii")
    o._scan_phase = lambda: None
    o.run(threading.Event())
    assert o._stub.worked == 0


# ------------------------------------------------------------------ the version scan

def _stops_after(n):
    asked = []

    def should_stop():
        asked.append(1)
        return len(asked) > n
    return should_stop


def test_the_version_scan_ends_between_two_videos_and_the_next_scan_goes_on(
        tmp_path, monkeypatch):
    stems = [f"20240101_ABC01{n:02d}_P1" for n in range(5)]
    (tmp_path / "local").mkdir()
    coh, hashed, opened = _set_up(tmp_path, monkeypatch, stems=stems)
    cache = tmp_path / "local" / "cache.json"

    db = StubDB(rows=stems, archived=stems)
    sc = rp.ReprocessingScanner(db, tmp_path, cache_path=cache)
    summary = sc.scan(mark_outdated=True, adopt_orphans=False, should_stop=_stops_after(2))

    assert summary["stopped"] is True
    assert summary["scanned"] == 2, "two videos were looked at, then it ended"
    assert summary["no_manifest_listed"] is False, "a list of the whole archive must not be made"
    assert len(opened) == 2 and cache.is_file(), "what was read is kept"

    db2 = StubDB(rows=stems, archived=stems)
    again = rp.ReprocessingScanner(db2, tmp_path, cache_path=cache).scan(
        mark_outdated=True, adopt_orphans=False)
    assert "stopped" not in again and again["scanned"] == 5 and again["current"] == 5
    assert len(opened) == 5, "only the three videos not reached were read"


def test_a_scan_that_is_not_asked_to_stop_is_what_it_was(tmp_path, monkeypatch):
    (tmp_path / "local").mkdir()
    _set_up(tmp_path, monkeypatch, stems=(STEM, STEM_B))
    sc = rp.ReprocessingScanner(StubDB(rows=(STEM, STEM_B), archived=(STEM, STEM_B)), tmp_path)
    plain = sc.scan(mark_outdated=True, adopt_orphans=False)
    never = rp.ReprocessingScanner(StubDB(rows=(STEM, STEM_B), archived=(STEM, STEM_B)),
                                   tmp_path).scan(mark_outdated=True, adopt_orphans=False,
                                                  should_stop=lambda: False)
    assert plain == never and "stopped" not in plain


def test_the_watcher_writes_nothing_from_a_part_of_the_version_scan(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    monkeypatch.setattr(Paths, "NAS_ROOT", nas)
    o = ProcessingOrchestrator.__new__(ProcessingOrchestrator)
    o.hostname = "node-a"
    o.config = SimpleNamespace(reprocess_scan_interval_seconds=0)
    asked = {}
    o._reprocess_scanner = SimpleNamespace(scan=lambda **k: asked.update(k) or {
        "stopped": True, "scanned": 2, "outdated": 0, "no_manifest": 1,
        "no_manifest_videos": ["20990101_ABC0101_P1"], "no_manifest_listed": True})
    published, written = [], []
    o._publish_repose_requests = lambda: published.append(1)
    o._write_failed_rerun_attention = lambda: written.append(1)
    o._write_no_manifest_attention = lambda s: written.append(s)
    o._stop_requested = lambda: True

    o._maybe_review_reprocess_scan(force=True)

    assert asked["should_stop"] == o._stop_requested
    assert published == [] and written == []


# ------------------------------------------------------------------ the posed-folder intake

def test_the_posed_folder_intake_ends_between_two_videos(singles_env):
    env = singles_env
    vids = [f"20240101_ABC02{n:02d}_P1" for n in range(4)]
    from test_singles_intake_claim import POSE
    for v in vids:
        (env.dlc_staging / f"{v}.mp4").write_bytes(b"video")
        (env.dlc_staging / f"{v}{POSE}.h5").write_bytes(b"pose")
        (env.triage_review / v).mkdir()
        (env.triage_review / v / f"{v}_segments.json").write_text("{}")
    db = WatcherDB(db_path=env.tmp / "server.db")
    state = WatcherStateManager(db, SimpleNamespace(stability_wait_seconds=0))

    state.discover_dlc_staged(env.dlc_staging, should_stop=_stops_after(2))
    known = [v for v in vids if db.get_video(v) is not None]
    assert len(known) == 2, "two videos were taken in, then it ended"
    for v in known:
        assert db.get_video(v)["state"] == "triage", "a video it began is finished"

    state.discover_dlc_staged(env.dlc_staging)
    assert all(db.get_video(v)["state"] == "triage" for v in vids), "the next scan goes on"


# ------------------------------------------------------------------ the claim sweep

def test_the_claim_sweep_ends_between_two_claims(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    posed = nas / "Processing" / "Posed"
    status = nas / "Processing" / ".node_status"
    posed.mkdir(parents=True)
    status.mkdir(parents=True)
    monkeypatch.setattr(Paths, "NAS_ROOT", nas)
    vids = [f"20250101_CNT01{n:02d}_P1" for n in range(5)]
    node = object.__new__(ProcessingOrchestrator)
    node.hostname = "NODE-A"
    node.staging_dir = posed
    node.processing_dir = tmp_path / "local"
    node.db = mock.Mock()
    node.db.states_of.side_effect = lambda ids: {v: ("processing", "") for v in ids}
    (status / "NODE-A.json").write_text("{}", encoding="ascii")
    for v in vids:
        (posed / f"{v}.mp4").write_bytes(b"v")
    asked = []

    def stop():
        asked.append(1)
        return len(asked) > 2
    node._stop_requested = stop

    claimed, _ = node._sweep_posed_claims()

    assert claimed == 2
    held = [v for v in vids if claim_marker.holder(posed / ".claims", v, ".claimed")]
    assert len(held) == 2, "two claims were made whole, then it ended"

    node._stop_requested = lambda: False
    node._posed_claim_swept -= node._POSED_CLAIM_SWEEP_S + 1
    assert node._sweep_posed_claims()[0] == 3, "the next sweep makes the rest"


# ------------------------------------------------------------------ the scan phase

def _scan_node(tmp_path, monkeypatch, stop_at=None):
    """The processing server's scan phase with every step recorded."""
    o = object.__new__(ProcessingOrchestrator)
    steps = []
    now = time.monotonic()
    state = {"stop": False}
    o.staging_dir = tmp_path / "Posed"
    o.staging_dir.mkdir(exist_ok=True)
    o.processing_dir = tmp_path / "Processing"
    o.hostname = "HOST"
    o.db = SimpleNamespace(get_video=lambda v: None, states_of=lambda names: {})
    local = tmp_path / "local"
    local.mkdir(exist_ok=True)
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", local, raising=False)
    monkeypatch.setattr(orch, "require_processing_root", lambda: local)
    (tmp_path / "nas").mkdir(exist_ok=True)
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path / "nas", raising=False)
    monkeypatch.setattr(Paths, "ANALYZED_OUTPUT", tmp_path / "Analyzed", raising=False)
    # The review return's pace lists the queues (and may probe them): scratch ones.
    for q in ("TRIAGE_REVIEW", "DEEP_REVIEW"):
        (tmp_path / q).mkdir(exist_ok=True)
        monkeypatch.setattr(Paths, q, tmp_path / q, raising=False)
    import mousereach.watcher.review_return_pace as rp
    monkeypatch.setattr(rp, "_fresh_listing", {})
    monkeypatch.setattr(rp, "PROBE_WAIT_S", 0.0)

    def step(name):
        def run(*a, **k):
            steps.append(name)
            if name == stop_at:
                state["stop"] = True
            return [] if name == "discover" else None
        return run
    o._sweep_posed_claims = step("claims")
    o._rescue_misfiled_singles = step("misfiled")
    o._maybe_clear_finished_parked = step("parked")
    o.state = SimpleNamespace(discover_dlc_staged=step("discover"))
    o._stop_requested = lambda: state["stop"]
    for k, v in {"_last_review_return_mono": 0.0, "_review_return_min_s": 0,
                 "_last_shared_record_mono": now, "_shared_record_min_s": 1e9,
                 "_last_retire_mono": now, "_retire_min_s": 1e9}.items():
        setattr(o, k, v)
    import mousereach.watcher.review_return as rr
    monkeypatch.setattr(rr, "scan_review_queues",
                        lambda db, d, **k: steps.append(("review", sorted(k))) or {})
    return o, steps


def test_a_scan_phase_nobody_stops_runs_every_step_and_hands_the_review_return_its_arguments(
        tmp_path, monkeypatch):
    o, steps = _scan_node(tmp_path, monkeypatch)
    o._scan_phase()
    assert steps[:2] == ["claims", "parked"] or "claims" in steps
    assert "discover" in steps
    review = [s for s in steps if isinstance(s, tuple)]
    assert review == [("review", ["cache_path", "report", "should_stop", "visit"])]


@pytest.mark.parametrize("stop_at, must_not_run", [
    ("claims", {"discover", "review"}),
    ("parked", {"discover", "review"}),
    ("discover", {"review"}),
])
def test_a_stop_ends_the_scan_phase_between_its_steps(tmp_path, monkeypatch, stop_at,
                                                      must_not_run):
    o, steps = _scan_node(tmp_path, monkeypatch, stop_at=stop_at)
    o._scan_phase()
    ran = {s if isinstance(s, str) else s[0] for s in steps}
    assert stop_at in ran
    assert not (ran & must_not_run), ran


def test_the_scan_phase_asks_the_return_scan_to_use_the_cache_and_to_stop(
        tmp_path, monkeypatch):
    import mousereach.watcher.review_return as rr
    o, steps = _scan_node(tmp_path, monkeypatch)
    seen = {}
    monkeypatch.setattr(rr, "scan_review_queues", lambda db, d, **k: seen.update(k) or {})
    o._scan_phase()
    assert seen["cache_path"] == tmp_path / "local" / rr.STATUS_CACHE_FILE
    assert seen["should_stop"] == o._stop_requested


def test_a_stop_asked_for_while_the_item_was_being_picked_starts_nothing(
        tmp_path, monkeypatch):
    o = _loop_node(tmp_path, monkeypatch)
    o._scan_phase = lambda: None
    started = []

    def pick():
        # a slow pick: the flag appears while it runs
        (tmp_path / "watcher_stop.flag").write_text("stop", encoding="ascii")
        return {"id": "V", "type": "video"}
    o._get_next_work_item = pick
    o._is_paused = lambda: False
    o._begin_work = lambda w: started.append("begin")
    o._dispatch_guarded = lambda w: started.append("dispatch") or True
    o._end_work = lambda w, ok: started.append("end")

    t = threading.Thread(target=lambda: o.run(threading.Event()))
    t.start()
    t.join(10)

    assert not t.is_alive(), "the loop did not exit"
    assert started == [], "the picked item was started after a stop was asked for"

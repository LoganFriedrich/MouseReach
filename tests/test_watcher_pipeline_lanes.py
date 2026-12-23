"""Pipeline lanes: a drain runs up to watcher.pipeline_lanes videos at once.

WHY: the processing watcher's drain did one video after another in its own
process while the machine's other cores waited (watcher/lanes.py says more).
With N lanes, N worker processes take the drain's 'pipeline' and 'archive'
items; the watcher keeps the pick, the scan, intake and its in-memory notes.

Pinned here, with real lane PROCESSES (spawn), the real drain and the real
local database; only the two handlers (the analysis and the filing) are stood
in, the same stand-ins in the test process and in every lane
(tests/lanes_support.py):

  * the setting: read as a whole number 1..16, anything else is 1, said;
  * 1 lane is the drain as it was: no lane process, every item in the
    watcher's own process, every pick as before;
  * the same videos give the SAME files, byte for byte, and the same states,
    whether drained one at a time or in lanes;
  * no video is ever in two places: a video a lane holds is never picked
    again, and no analysis of one video ever overlaps another of it;
  * a stop asked for during a laned drain: no new item starts, the items in
    hand finish, the rest stay as they were, and the drain ends within seconds;
  * a lane that dies mid-item: its video is put back and left out of the rest
    of that drain, the other lanes go on, it is said as an ERROR; a second
    death on the same video marks it failed;
  * a lane that cannot start: lanes are switched off, said as an ERROR, and
    every item runs in the watcher's own process;
  * nothing a lane does touches this machine's real folders (the test guard
    is installed in every lane and its records come back with each item).

Video ids are invented.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

import lanes_support
import real_root_guard

VIDS = ["20200101_CNT99%02d_P1" % i for i in range(1, 7)]
POSE_SUFFIX = "DLC_resnet50_testShuffle1_1000.h5"


def _marks(local):
    """{video: [(event, pid, ns), ...]} from the stand-ins' marks."""
    out = {}
    d = local / "marks"
    for p in d.iterdir() if d.exists() else ():
        parts = p.name.split(".")
        if len(parts) == 4 and parts[1] in ("start", "end"):
            out.setdefault(parts[0], []).append((parts[1], int(parts[2]), int(parts[3])))
    return out


def _tree(root):
    """{relative path: bytes} of every file under root."""
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def lane_world(tmp_path, monkeypatch, caplog):
    """make(name, lanes, videos, slow=(), crash=(), triage=(), setup=None) ->
    (orch, db, local, nas): a ProcessingOrchestrator over its own folders under
    tmp_path/name, its rows in 'processing', its lanes guarded."""
    from mousereach import config
    from mousereach.config import Paths, WatcherConfig
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.db import WatcherDB
    from mousereach.watcher.cycle_timer import CycleTimer

    caplog.set_level(logging.INFO)
    PO = orch_mod.ProcessingOrchestrator
    monkeypatch.setattr(PO, "_run_pipeline", lanes_support.stand_in_pipeline)
    monkeypatch.setattr(PO, "_archive_to_nas", lanes_support.stand_in_archive)
    spec = lanes_support.guard_spec(real_root_guard.GUARD)
    made = []

    def make(name, lanes, videos, slow=(), crash=(), triage=(), setup=None):
        base = tmp_path / name
        local, nas = base / "local", base / "nas"
        layout = {
            "PROCESSING_ROOT": local, "PROCESSING": local / "Processing",
            "DLC_QUEUE": local / "DLC_Queue", "PERFORMANCE_LOGS": local / "performance_logs",
            "NAS_ROOT": nas, "DLC_STAGING": nas / "Processing" / "Posed",
            "ANALYZED_OUTPUT": nas / "Analyzed", "REVIEW_ROOT": nas / "Processing" / "Review",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
            "FAILED": nas / "Processing" / "Failed",
        }
        # Every folder the config names, here: a lane is given ALL of them
        # (lanes.paths_snapshot), so none may still name a real place.
        for attr in dir(Paths):
            if attr.isupper() and isinstance(getattr(Paths, attr), Path):
                monkeypatch.setattr(Paths, attr, layout.get(attr, base / "other" / attr))
        for attr, d in layout.items():
            monkeypatch.setattr(Paths, attr, d, raising=False)
            d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, "PROCESSING_ROOT", local)
        monkeypatch.setattr(config, "NAS_DRIVE", nas)
        (local / "marks").mkdir()
        proc = local / "Processing"
        cfg = WatcherConfig({"mode": "processing_server", "db_path": str(local / "watcher.db"),
                             "pipeline_lanes": lanes, "drain_seconds": 900})
        db = WatcherDB(local / "watcher.db")
        for v in videos:
            (proc / f"{v}.mp4").write_bytes(b"video " + v.encode())
            (proc / f"{v}{POSE_SUFFIX}").write_bytes(("pose of %s " % v).encode() * 40)
            db.register_video(v, source_path=str(proc / f"{v}.mp4"))
            db.force_state(v, "processing", reason="test fixture",
                           dlc_output_path=str(proc / f"{v}{POSE_SUFFIX}"),
                           current_path=str(proc / f"{v}.mp4"))
        for kind, which in (("slow", slow), ("crash", crash), ("triage", triage)):
            for v in which:
                (local / "marks" / f"{v}.{kind}").touch()
        orch = PO(cfg, db)
        orch._cycle = CycleTimer()
        orch._lane_worker_setup = setup or lanes_support.setup_for(
            spec, index_dir=str(base / "index"), handlers=True)
        orch._lane_after_item = lanes_support.after_item
        orch.lane_guard_hits = []
        real_event = orch._lane_event

        def event(ev):
            orch.lane_guard_hits.extend(ev.get("guard_hits") or [])
            return real_event(ev)
        orch._lane_event = event
        made.append(orch)
        return orch, db, local, nas

    yield make
    for orch in made:
        pool = getattr(orch, "_lane_pool_", None)
        if pool is not None:
            pool.shutdown(wait_s=10)
        assert not orch.lane_guard_hits, (
            "a lane tried to write into this machine's REAL pipeline folders: %s"
            % orch.lane_guard_hits[:5])


def _drain_all(orch, rounds=6):
    """Drain until nothing is ready, as the loop would across cycles."""
    for _ in range(rounds):
        if orch._get_next_work_item() is None:
            return
        orch._drain_ready_work(threading.Event(), time.monotonic(), None)


def _states(db, videos):
    return {v: db.get_video(v)["state"] for v in videos}


# ---------------------------------------------------------------------------
# The setting
# ---------------------------------------------------------------------------

def test_the_setting_is_a_whole_number_within_the_bounds(caplog):
    from mousereach.config import pipeline_lanes_from, WatcherConfig, MAX_PIPELINE_LANES
    assert pipeline_lanes_from(None) == 1
    assert pipeline_lanes_from(1) == 1
    assert pipeline_lanes_from(4) == 4
    assert pipeline_lanes_from(0) == 1
    assert pipeline_lanes_from(-3) == 1
    assert pipeline_lanes_from(MAX_PIPELINE_LANES + 5) == MAX_PIPELINE_LANES
    for odd in ("4", 2.5, True, float("nan"), [2]):
        caplog.clear()
        assert pipeline_lanes_from(odd) == 1, odd
        assert "pipeline_lanes" in caplog.text, odd
    assert WatcherConfig({"pipeline_lanes": 3}).pipeline_lanes == 3
    assert WatcherConfig({}).pipeline_lanes == "auto"
    assert "pipeline_lanes" not in WatcherConfig({}).to_dict()
    assert WatcherConfig({"pipeline_lanes": 3}).to_dict()["pipeline_lanes"] == 3


# ---------------------------------------------------------------------------
# One lane: the drain as it was
# ---------------------------------------------------------------------------

def test_one_lane_is_the_drain_as_it_was(lane_world, monkeypatch):
    from mousereach.watcher.orchestrator import BaseOrchestrator
    calls = []
    real = BaseOrchestrator._drain_ready_work

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)
    monkeypatch.setattr(BaseOrchestrator, "_drain_ready_work", spy)
    orch, db, local, nas = lane_world("one", 1, VIDS[:3])
    assert orch._held_by_lanes() == set()
    _drain_all(orch)
    assert calls, "with 1 lane the drain is BaseOrchestrator's own"
    assert getattr(orch, "_lane_pool_", None) is None, "no lane process with 1 lane"
    assert set(_states(db, VIDS[:3]).values()) == {"archived"}
    pids = {pid for events in _marks(local).values() for _, pid, _ in events}
    assert pids == {os.getpid()}, "every item ran in the watcher's own process"


# ---------------------------------------------------------------------------
# The same outputs
# ---------------------------------------------------------------------------

def test_lanes_give_the_same_files_and_states_as_one_at_a_time(lane_world):
    runs = {}
    for name, lanes in (("serial", 1), ("lanes", 3)):
        orch, db, local, nas = lane_world(name, lanes, VIDS, triage=VIDS[2:3])
        _drain_all(orch)
        runs[name] = (_states(db, VIDS), _tree(nas / "Analyzed"),
                      _tree(nas / "Processing" / "Review"), _tree(local / "Processing"))
    serial, laned = runs["serial"], runs["lanes"]
    assert serial[0] == laned[0]
    assert serial[0][VIDS[2]] == "triage"
    assert {s for v, s in serial[0].items() if v != VIDS[2]} == {"archived"}
    for a, b, what in zip(serial[1:], laned[1:], ("Analyzed", "Review", "Processing")):
        assert sorted(a) == sorted(b), what
        for rel in a:
            assert a[rel] == b[rel], "%s/%s differs between serial and lanes" % (what, rel)
    assert len(serial[1]) >= 5 * len(VIDS[:2]), "the comparison saw the filed files"


# ---------------------------------------------------------------------------
# One video, one place
# ---------------------------------------------------------------------------

def test_no_video_is_ever_held_by_two_lanes(lane_world):
    orch, db, local, nas = lane_world("claims", 3, VIDS, slow=VIDS)
    _drain_all(orch)
    assert set(_states(db, VIDS).values()) == {"archived"}
    marks = _marks(local)
    intervals = []
    for v in VIDS:
        starts = [m for m in marks[v] if m[0] == "start"]
        ends = [m for m in marks[v] if m[0] == "end"]
        assert len(starts) == 1 and len(ends) == 1, (v, marks[v])
        intervals.append((starts[0][2], ends[0][2], starts[0][1], v))
    # The lanes really ran side by side, in processes other than this one.
    overlapping = [(a, b) for a in intervals for b in intervals
                   if a[3] < b[3] and a[0] < b[1] and b[0] < a[1]]
    assert overlapping, "no two analyses overlapped: the lanes did not run at once"
    assert all(a[2] != b[2] for a, b in overlapping)
    assert os.getpid() not in {i[2] for i in intervals}


def test_a_video_a_lane_holds_is_never_picked(lane_world):
    from mousereach.watcher import lanes
    orch, db, local, nas = lane_world("held", 2, VIDS[:2], slow=VIDS[:2])
    pool = orch._lane_pool()
    first = orch._get_next_work_item()
    assert orch._lane_submit(pool, first)
    assert first["id"] in orch._held_by_lanes()
    second = orch._get_next_work_item()
    assert second is not None and second["id"] != first["id"]
    assert orch._lane_submit(pool, second)
    assert orch._get_next_work_item() is None, "both videos are held: nothing to pick"
    while pool.busy():
        for ev in pool.poll(lanes.POLL_S):
            orch._lane_event(ev)
    assert orch._held_by_lanes() == set()
    assert {w["id"] for w in (first, second)} == set(VIDS[:2])


# ---------------------------------------------------------------------------
# A stop
# ---------------------------------------------------------------------------

def test_a_stop_during_a_laned_drain_starts_nothing_new_and_ends_within_seconds(
        lane_world, caplog):
    orch, db, local, nas = lane_world("stop", 2, VIDS, slow=VIDS)
    done = {}

    def run():
        t = time.monotonic()
        orch._drain_ready_work(threading.Event(), time.monotonic(), None)
        done["at"] = time.monotonic()
        done["took"] = done["at"] - t
    th = threading.Thread(target=run)
    th.start()
    deadline = time.monotonic() + 120
    while not _marks(local) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _marks(local), "no lane started an item"
    (local / "watcher_stop.flag").touch()
    asked = time.monotonic()
    th.join(timeout=60)
    assert not th.is_alive(), "the drain did not end after the stop"
    assert done["at"] - asked < 10, "the stop took %.1f s to end the drain" % (done["at"] - asked)
    assert "a stop was requested" in caplog.text
    marks = _marks(local)
    started = set(marks)
    assert 1 <= len(started) <= 2, "only the items in hand when the stop came: %s" % started
    for v in started:                          # finished, never cut off
        assert {m[0] for m in marks[v]} == {"start", "end"}
        assert db.get_video(v)["state"] in ("processed", "archived")
    for v in set(VIDS) - started:              # never started, left as they were
        assert db.get_video(v)["state"] == "processing"
        assert (local / "Processing" / f"{v}.mp4").exists()


# ---------------------------------------------------------------------------
# A lane that dies
# ---------------------------------------------------------------------------

def test_a_lane_that_dies_puts_its_video_back_and_the_others_go_on(lane_world, caplog):
    vids = VIDS[:4]
    orch, db, local, nas = lane_world("crash", 2, vids, crash=vids[:1])
    _drain_all(orch, rounds=1)
    st = _states(db, vids)
    assert st[vids[0]] == "processing", "the video whose lane died is put back"
    assert {st[v] for v in vids[1:]} == {"archived"}, "the other lanes went on"
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("ended unexpectedly" in r.getMessage() and vids[0] in r.getMessage()
               for r in errors), [r.getMessage() for r in errors]
    assert "1 lane(s) ended unexpectedly" in caplog.text
    # Left out of the rest of THAT drain; the next drain tries it again, and
    # a second death on the same video marks it failed.
    _drain_all(orch, rounds=1)
    row = db.get_video(vids[0])
    assert row["state"] == "failed"
    assert "lane" in (row.get("error_message") or "")
    # The lane was started again for later work: a fresh item still runs.
    pool = orch._lane_pool_
    assert any(l.process is not None and l.process.is_alive() for l in pool._lanes)


# ---------------------------------------------------------------------------
# A lane that cannot start
# ---------------------------------------------------------------------------

def test_lanes_that_cannot_start_are_switched_off_and_the_drain_goes_on_here(
        lane_world, caplog, monkeypatch):
    import functools
    orch, db, local, nas = lane_world(
        "nostart", 2, VIDS[:3], setup=functools.partial(lanes_support.failing_setup))
    _drain_all(orch)
    assert set(_states(db, VIDS[:3]).values()) == {"archived"}
    assert orch._pipeline_lanes() == 1
    assert any(r.levelno >= logging.ERROR and "lanes are OFF" in r.getMessage()
               for r in caplog.records)
    pids = {pid for events in _marks(local).values() for _, pid, _ in events}
    assert pids == {os.getpid()}, "after the switch-off every item ran here"

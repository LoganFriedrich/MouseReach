"""Adversarial checks of the pipeline lanes and the merged index save, written
by an independent review of feature/watcher-pipeline-lanes.

Each test is one scenario judged dangerous for the processing watcher. A test
marked xfail(strict=True) pins a DEFECT found by the review: it fails today
because the code does what the reason says; once the defect is fixed the
xfail turns into an unexpected pass and the mark must be removed.

Everything runs under tmp_path (the test guard is installed in every lane, as
in test_watcher_pipeline_lanes.py). Video ids are invented.
"""
import functools
import json
import multiprocessing
import os
import stat
import threading
import time
from pathlib import Path

import pytest

import lanes_support
import real_root_guard
from test_watcher_pipeline_lanes import lane_world, _marks  # noqa: F401 (fixture)

from mousereach.index import PipelineIndex

VIDS = ["20200101_CNT98%02d_P1" % i for i in range(1, 9)]


def _record(index, vid, stage="Processing"):
    index._ensure_loaded()
    index.record_file_created(index.root / stage / f"{vid}_segments.json")


# ---------------------------------------------------------------------------
# A stand-in analysis that sleeps as long as <marks>/<video>.sleep says
# ---------------------------------------------------------------------------

def sleeper_pipeline(self, work):
    vid = work["id"]
    marks = lanes_support.marks_dir()
    lanes_support._stamp(vid, "start")
    try:
        secs = float((marks / f"{vid}.sleep").read_text())
    except OSError:
        secs = 0.0
    time.sleep(secs)
    lanes_support._stamp(vid, "end")
    self.db.update_state(vid, "processed")
    return True


def sleeper_setup(spec, index_dir):
    lanes_support.worker_setup(spec, index_dir, handlers=True)
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    PO._run_pipeline = sleeper_pipeline


def _sleepy_world(lane_world, tmp_path, name, lanes, vids, secs):
    spec = lanes_support.guard_spec(real_root_guard.GUARD)
    setup = functools.partial(sleeper_setup, spec, str(tmp_path / name / "index"))
    orch, db, local, nas = lane_world(name, lanes, vids, setup=setup)
    for v in vids:
        (local / "marks" / f"{v}.sleep").write_text(str(secs))
    return orch, db, local, nas


def _run_drain_in_thread(orch):
    done = {}

    def run():
        orch._drain_ready_work(threading.Event(), time.monotonic(), None)
        done["at"] = time.monotonic()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, done


def _wait_for_starts(local, n, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sum(1 for ev in _marks(local).values() for e in ev if e[0] == "start") >= n:
            return True
        time.sleep(0.1)
    return False


# ---------------------------------------------------------------------------
# 1. A stop while four lanes are each 30 s into an item
# ---------------------------------------------------------------------------

def test_stop_with_four_lanes_busy_for_30_s_starts_nothing_and_ends_after_the_items(
        lane_world, tmp_path):
    orch, db, local, nas = _sleepy_world(lane_world, tmp_path, "stop4", 4, VIDS[:6], 30)
    th, done = _run_drain_in_thread(orch)
    assert _wait_for_starts(local, 4), "four lanes never started"
    (local / "watcher_stop.flag").touch()
    asked = time.monotonic()
    th.join(timeout=90)
    assert not th.is_alive(), "the drain did not end after the stop"
    took = done["at"] - asked
    assert took < 40, "the stop took %.1f s" % took
    started = {v for v, ev in _marks(local).items() if any(e[0] == "start" for e in ev)}
    assert len(started) == 4, started
    for v in set(VIDS[:6]) - started:
        assert db.get_video(v)["state"] == "processing"
    for v in started:
        assert db.get_video(v)["state"] == "processed"


# ---------------------------------------------------------------------------
# 2. A lane that hangs: does a stop still end the drain?
# ---------------------------------------------------------------------------

def test_a_hung_lane_does_not_hold_a_stopped_watcher(lane_world, tmp_path, monkeypatch):
    """Found by the review: the drain waited for every busy lane with no time
    limit, so a lane hung in an item held a stopped watcher for ever. Now a
    lane still busy lanes.STOP_WAIT_S after the stop is ended and its video
    put back as startup recovery would, without counting as a death. (The
    limit itself is minutes, above the longest live item; shortened here.)"""
    from mousereach.watcher import lanes
    monkeypatch.setattr(lanes, "STOP_WAIT_S", 5.0)
    orch, db, local, nas = _sleepy_world(lane_world, tmp_path, "hung", 2, VIDS[:1], 10 ** 6)
    th, done = _run_drain_in_thread(orch)
    assert _wait_for_starts(local, 1)
    (local / "watcher_stop.flag").touch()
    th.join(timeout=45)
    assert not th.is_alive(), "a stop with one hung lane did not end the drain in 45 s"
    assert db.get_video(VIDS[0])["state"] == "processing", "the video was not put back"
    assert not (getattr(orch, "_lane_crashes", None) or {}).get(VIDS[0])


# ---------------------------------------------------------------------------
# 3. The watcher dies (killed) while its lanes hold videos: no orphan lane
# ---------------------------------------------------------------------------

def _parent_main(base, spec, vids, pid_file):
    """Stands for the watcher process: points the config at ``base``, starts a
    LanePool of len(vids) lanes, hands each a 20 s item, then waits forever."""
    sys_path_tests = os.path.dirname(os.path.abspath(__file__))
    import sys
    if sys_path_tests not in sys.path:
        sys.path.insert(0, sys_path_tests)
    lanes_support.install_guard(spec)
    from mousereach import config
    from mousereach.config import Paths, WatcherConfig
    from mousereach.watcher import lanes
    from mousereach.watcher.db import WatcherDB
    base = Path(base)
    local, nas = base / "local", base / "nas"
    for attr in dir(Paths):
        if attr.isupper() and isinstance(getattr(Paths, attr), Path):
            setattr(Paths, attr, base / "other" / attr)
    layout = {"PROCESSING_ROOT": local, "PROCESSING": local / "Processing",
              "NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed"}
    for attr, d in layout.items():
        setattr(Paths, attr, d)
        d.mkdir(parents=True, exist_ok=True)
    config.PROCESSING_ROOT = local
    config.NAS_DRIVE = nas
    (local / "marks").mkdir(exist_ok=True)
    db = WatcherDB(local / "watcher.db")
    for v in vids:
        db.register_video(v, source_path=str(local / "Processing" / f"{v}.mp4"))
        db.force_state(v, "processing", reason="test")
        (local / "marks" / f"{v}.sleep").write_text("20")
    cfg = WatcherConfig({"mode": "processing_server", "db_path": str(local / "watcher.db"),
                         "pipeline_lanes": len(vids)})
    pool = lanes.LanePool(len(vids), {
        "paths": lanes.paths_snapshot(), "config": cfg, "db_path": str(local / "watcher.db"),
        "log_level": 20,
        "worker_setup": functools.partial(sleeper_setup, spec, str(base / "index")),
        "after_item": None})
    for v in vids:
        pool.submit({"type": "pipeline", "id": v, "data": db.get_video(v)}, {})
    Path(pid_file).write_text(json.dumps([l.process.pid for l in pool._lanes]))
    while True:
        pool.poll(1.0)


def _running(psutil, pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def test_killing_the_watcher_ends_its_lanes_before_they_finish(tmp_path):
    import psutil
    spec = lanes_support.guard_spec(real_root_guard.GUARD)
    base = tmp_path / "orphans"
    pid_file = tmp_path / "lane_pids.json"
    vids = VIDS[:3]
    ctx = multiprocessing.get_context("spawn")
    parent = ctx.Process(target=_parent_main, args=(str(base), spec, vids, str(pid_file)))
    parent.start()
    local = base / "local"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and not (
            pid_file.exists() and (local / "marks").exists()
            and sum(1 for ev in _marks(local).values() for e in ev if e[0] == "start") >= 3):
        time.sleep(0.2)
    lane_pids = json.loads(pid_file.read_text())
    assert len(lane_pids) == 3
    parent.kill()                      # TerminateProcess: no clean-up runs
    parent.join(10)
    gone_by = time.monotonic() + 10
    alive = lane_pids
    while time.monotonic() < gone_by:
        alive = [p for p in lane_pids if _running(psutil, p)]
        if not alive:
            break
        time.sleep(0.2)
    assert not alive, "lane process(es) %s outlived the killed watcher" % alive
    time.sleep(22)                     # past the items' 20 s
    ends = [v for v, ev in _marks(local).items() if any(e[0] == "end" for e in ev)]
    assert not ends, "an orphaned lane went on and finished %s" % ends


# ---------------------------------------------------------------------------
# 4. Index saves: many processes, many saves, a reader in a tight loop
# ---------------------------------------------------------------------------

def _index_writer(root, prefix, count, start, out):
    start.wait()
    failures = 0
    for i in range(count):
        index = PipelineIndex(Path(root))     # a fresh copy per save, as each step does
        index.load()
        _record(index, "%s_%03d" % (prefix, i))
        index.save()
        if index._dirty:
            failures += 1
    Path(out).write_text(str(failures))


def _unused_reader(root, stop_file, out):
    errors = 0
    reads = 0
    while not Path(stop_file).exists():
        try:
            with open(Path(root) / PipelineIndex.INDEX_FILE) as f:
                json.load(f)
            reads += 1
        except (OSError, ValueError):
            errors += 1
    Path(out).write_text(json.dumps({"reads": reads, "errors": errors}))


def test_four_processes_saving_200_times_each_lose_nothing(tmp_path):
    """Four lane-like savers, each step a fresh load and save of a 1500-video
    index. (With a fifth process reading the file in a tight loop, the same run
    did not finish in 15 minutes: each replace refused by the open reader is
    retried for ~10 s while the lock is held -- see test 6.)"""
    seed = PipelineIndex(tmp_path)
    seed.load()
    for i in range(1500):
        _record(seed, "20190101_CNT0%03d_P1" % i)
    seed.save()
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    writers = [ctx.Process(target=_index_writer,
                           args=(str(tmp_path), "20250101_CNT97%02d_P1" % n, 200, start,
                                 str(tmp_path / ("w%d.txt" % n))))
               for n in range(4)]
    for w in writers:
        w.start()
    start.set()
    for w in writers:
        w.join(900)
        assert w.exitcode == 0
    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    expected = {"20250101_CNT97%02d_P1_%03d" % (n, i) for n in range(4) for i in range(200)}
    failed_saves = sum(int((tmp_path / ("w%d.txt" % n)).read_text()) for n in range(4))
    lost = expected - set(videos)
    assert not lost, "%d of 800 entries lost (%d failed saves)" % (len(lost), failed_saves)
    assert len([v for v in videos if v.startswith("20190101_")]) == 1500
    assert not (tmp_path / "pipeline_index.json.lock").exists()


# ---------------------------------------------------------------------------
# 5. Index saves after a saver died holding the lock (a killed lane or window)
# ---------------------------------------------------------------------------

def test_a_save_after_a_saver_died_holding_the_lock_does_not_block_a_minute(tmp_path):
    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT9601_P1")
    seed.save()
    # What a saver killed between _take_lock and _release_lock leaves behind.
    (tmp_path / "pipeline_index.json.lock").write_text(json.dumps(
        {"token": "dead", "host": "x", "pid": 999999, "taken_at": "now"}))
    index = PipelineIndex(tmp_path)
    index.load()
    _record(index, "20250101_CNT9602_P1")
    t = time.monotonic()
    index.save()
    took = time.monotonic() - t
    assert took < 15, "one index save blocked %.0f s behind a dead saver's lock" % took


# ---------------------------------------------------------------------------
# 6. A saver that may not replace the file (another login) holds the lock
# ---------------------------------------------------------------------------

def test_a_saver_that_cannot_replace_the_file_does_not_hold_the_lock_for_seconds(tmp_path):
    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT9501_P1")
    seed.save()
    path = tmp_path / PipelineIndex.INDEX_FILE
    os.chmod(path, stat.S_IREAD)               # replace is refused: access denied
    try:
        index = PipelineIndex(tmp_path)
        index.load()
        _record(index, "20250101_CNT9502_P1")
        t = time.monotonic()
        index.save()
        took = time.monotonic() - t
    finally:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    assert took < 3, "a refused save held the index lock for %.1f s" % took


# ---------------------------------------------------------------------------
# 7. The local database with several writer processes
# ---------------------------------------------------------------------------

def _db_hammer(db_path, vid, count, start, out):
    import sqlite3
    from mousereach.watcher.db import WatcherDB
    db = WatcherDB(Path(db_path))
    start.wait()
    locked = 0
    worst = 0.0
    for i in range(count):
        t = time.monotonic()
        try:
            db.log_step(vid, "segmentation", "started")
            db.force_state(vid, "processed" if i % 2 else "processing", reason="test")
            db.get_videos_in_state("processing")
            db.log_step(vid, "segmentation", "completed", duration=0.1)
        except sqlite3.OperationalError as e:
            if "locked" in str(e) or "busy" in str(e):
                locked += 1
            else:
                raise
        worst = max(worst, time.monotonic() - t)
    Path(out).write_text(json.dumps({"locked": locked, "worst_s": worst}))


def test_six_writer_processes_on_the_local_database_never_see_locked(tmp_path):
    from mousereach.watcher.db import WatcherDB
    db_path = tmp_path / "watcher.db"
    db = WatcherDB(db_path)
    vids = ["20250101_CNT94%02d_P1" % n for n in range(6)]
    for v in vids:
        db.register_video(v, source_path=str(tmp_path / f"{v}.mp4"))
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    procs = [ctx.Process(target=_db_hammer,
                         args=(str(db_path), v, 300, start, str(tmp_path / f"{v}.json")))
             for v in vids]
    for p in procs:
        p.start()
    start.set()
    for p in procs:
        p.join(900)
        assert p.exitcode == 0
    res = [json.loads((tmp_path / f"{v}.json").read_text()) for v in vids]
    print("local db: %s" % res)
    assert sum(r["locked"] for r in res) == 0, res


# ---------------------------------------------------------------------------
# 8. A lane that dies twice while FILING a video
# ---------------------------------------------------------------------------

def test_a_filing_whose_lane_dies_twice_is_put_back_never_failed(tmp_path):
    """A second death during filing used to mark the video failed; the
    failed-video retry then runs the ANALYSIS again on a video half filed."""
    from mousereach.watcher.db import WatcherDB
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    db = WatcherDB(tmp_path / "watcher.db")
    vid = "20250101_CNT9301_P1"
    db.register_video(vid, source_path=str(tmp_path / f"{vid}.mp4"))
    orch = PO.__new__(PO)
    orch.db = db
    for _ in range(2):
        db.force_state(vid, "archiving", reason="test")
        orch._lane_crashed({"type": "archive", "id": vid},
                           {"lane": 1, "exitcode": 9, "pid": 1})
    assert db.get_video(vid)["state"] == "processed"
    assert orch._archive_backoff_active(vid)

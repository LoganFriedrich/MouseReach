"""Several chosen videos run through the watcher's pipeline lanes
(run_one.run_chosen_videos with lanes > 1: "Run chosen videos..." and
mousereach-run-videos --lanes).

WHY: a chosen list ran one video after another while the other cores waited.

Real lane PROCESSES (spawn), the real orchestrator and local database; only the
analysis and filing handlers are stood in (tests/lanes_support.py). Video ids
are invented.
"""
import signal
from pathlib import Path

import pytest

import lanes_support
from test_run_pipeline_tab_runs_the_watcher import tab  # noqa: F401
from test_watcher_pipeline_lanes import lane_world, _marks, VIDS  # noqa: F401

A, B, C, D, E = VIDS[:5]


@pytest.fixture
def chosen(lane_world, monkeypatch):
    """make(videos, ...) -> (db, local, nas): a processing machine whose
    settings, lock and lane set-up are the test's."""
    from mousereach import config
    from mousereach.config import WatcherConfig
    from mousereach.watcher import health, singleton
    from mousereach.watcher import orchestrator as orch_mod

    PO = orch_mod.ProcessingOrchestrator
    hits, locks = [], []

    def make(videos, lanes_in_settings=1, setup=None, **kw):
        orch, db, local, nas = lane_world("w", lanes_in_settings, videos, **kw)
        cfg = orch.config
        monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
        monkeypatch.setattr(config, "require_processing_root", lambda: local)
        monkeypatch.setattr(orch_mod, "require_processing_root", lambda: local)
        monkeypatch.setattr(singleton, "acquire_watcher_lock",
                            lambda *a, **k: locks.append("taken") or object())
        monkeypatch.setattr(singleton, "release_watcher_lock",
                            lambda h: locks.append("freed"))
        monkeypatch.setattr(health, "watcher_running", lambda: None)
        monkeypatch.setattr(PO, "_lane_worker_setup",
                            setup or orch._lane_worker_setup, raising=False)
        monkeypatch.setattr(PO, "_lane_after_item",
                            staticmethod(lanes_support.after_item), raising=False)
        real = PO._lane_event

        def event(self, ev):
            hits.extend(ev.get("guard_hits") or [])
            return real(self, ev)
        monkeypatch.setattr(PO, "_lane_event", event)
        return db, local, nas

    make.locks = locks
    yield make
    assert not hits, hits[:5]


def _run(videos, **kw):
    from mousereach.watcher.run_one import run_chosen_videos
    said = []
    res = run_chosen_videos(videos, progress=lambda st, msg: said.append((st, msg)), **kw)
    return res, said


def _by_video(res):
    return {r["video"]: r for r in res}


def test_chosen_videos_share_the_lanes_and_nothing_else_is_run(chosen, monkeypatch):
    import os
    from mousereach.watcher import orchestrator as orch_mod
    db, local, _nas = chosen([A, B, C, D, E], slow=[A, B])
    # One chosen video is still waiting to be taken in: intake stays here.
    db.force_state(C, "dlc_complete", reason="test fixture")
    took_in = []

    def intake(self, work):
        took_in.append((work["id"], os.getpid()))
        self.db.update_state(work["id"], "processing")
        return True
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_intake_from_staging", intake)

    res, said = _run([A, B, C, A.lower()], lanes=2)

    assert [r["video"] for r in res] == [A, B, C]
    assert all(r["done"] and r["state_after"] == "archived" for r in res), res
    assert took_in == [(C, os.getpid())]
    marks = _marks(local)
    assert sorted(marks) == [A, B, C]                   # D and E were not chosen
    assert {db.get_video(v)["state"] for v in (D, E)} == {"processing"}
    pids = {pid for events in marks.values() for _e, pid, _ns in events}
    assert os.getpid() not in pids and len(pids) == 2   # two lane processes
    # A and B were in the pipeline at the same time.
    span = {v: {e: ns for e, _pid, ns in marks[v]} for v in (A, B)}
    assert span[A]["start"] < span[B]["end"] and span[B]["start"] < span[A]["end"]
    assert (f"{A} pipeline", "running") in said and (f"{B} filed", "passed every check "
                                                     "and filed") in said
    # A lane's own log lines about a video arrive, under that video.
    assert any(st == f"{A} watcher" and A in msg for st, msg in said), said
    assert chosen.locks == ["taken", "freed"]           # once for the whole run


def test_one_video_refused_failed_or_held_does_not_stop_the_others(chosen):
    from mousereach.watcher.run_one import chosen_summary_line
    db, _local, _nas = chosen([A, B, C, D], crash=[B], triage=[C])
    unknown = "20200101_CNT9999_P1"
    res, _said = _run([A, B, C, unknown, D], lanes=2)
    by = _by_video(res)
    assert by[A]["done"] and by[D]["done"]
    assert by[C]["held"] == "triage"
    assert "no record" in by[unknown]["refused"]
    assert "ended unexpectedly" in by[B]["error"]
    assert chosen_summary_line(by[B]).startswith("[FAIL]")
    assert db.get_video(B)["state"] == "processing"     # put back, as the watcher does


def test_lanes_that_cannot_start_leave_the_videos_to_run_here(chosen):
    db, _local, _nas = chosen([A, B, C], setup=lanes_support.failing_setup)
    res, _said = _run([A, B, C], lanes=3)
    assert all(r["done"] for r in res), res


@pytest.mark.parametrize("how", ["stop flag", "ctrl-c"])
def test_a_stop_during_the_run_finishes_what_is_in_hand_and_starts_nothing(chosen, how):
    from mousereach.watcher.run_one import run_chosen_videos
    db, local, _nas = chosen([A, B, C, D], slow=[A, B])
    before = signal.getsignal(signal.SIGINT)

    def progress(stage, msg):
        if stage == f"{B} pipeline" and msg == "running":
            if how == "stop flag":
                (local / "watcher_stop.flag").write_text("x")
            else:
                signal.raise_signal(signal.SIGINT)

    res = _by_video(run_chosen_videos([A, B, C, D], lanes=2, progress=progress))

    assert signal.getsignal(signal.SIGINT) is before
    assert {db.get_video(v)["state"] for v in (A, B)} == {"processed"}
    assert all("stopped before its 'archive' step" in res[v]["error"] for v in (A, B)), res
    assert all(res[v]["refused"] for v in (C, D)), res
    assert sorted(_marks(local)) == [A, B]
    assert chosen.locks[-1] == "freed"


def test_the_default_is_the_setting_and_one_lane_or_one_video_is_as_before(chosen,
                                                                         monkeypatch):
    from mousereach.watcher import run_one
    chosen([A, B], lanes_in_settings=4)
    laned, serial = [], []
    monkeypatch.setattr(run_one, "_run_in_lanes",
                        lambda videos, n, progress: laned.append((list(videos), n)) or [])
    monkeypatch.setattr(run_one, "run_one_video",
                        lambda v, progress=None: serial.append(v) or {"video": v})
    run_one.run_chosen_videos([A, B])
    assert laned == [([A, B], 4)] and serial == []
    run_one.run_chosen_videos([A, B], lanes=1)
    run_one.run_chosen_videos([A])
    assert len(laned) == 1 and serial == [A, B, A]


def test_a_refusal_of_the_machine_is_said_for_every_video(chosen, monkeypatch):
    from mousereach.watcher import health
    db, local, _nas = chosen([A, B])
    monkeypatch.setattr(health, "watcher_running", lambda: 424242)
    res, _said = _run([A, B], lanes=2)
    assert all("already running" in r["refused"] for r in res), res
    assert _marks(local) == {}


def test_the_command_takes_lanes_within_the_settings_bounds(monkeypatch, capsys):
    from mousereach.watcher import run_one
    got = []
    monkeypatch.setattr(run_one, "run_chosen_videos",
                        lambda v, progress=None, lanes=None: got.append(lanes) or [])
    run_one.main(["--lanes", "3", "A.mp4", "B.mp4"])
    run_one.main(["A.mp4"])
    assert got == [3, None]
    for bad in ("0", "17", "two"):
        with pytest.raises(SystemExit):
            run_one.main(["--lanes", bad, "A.mp4"])
    assert "from 1 to 16" in capsys.readouterr().err


def test_the_window_passes_the_number_in_its_box(tab, monkeypatch):
    from mousereach.watcher import run_one
    from mousereach.pipeline.batch_widget import UnifiedPipelineWidget
    got = []
    monkeypatch.setattr(run_one, "run_chosen_videos",
                        lambda files, progress=None, lanes=None:
                        got.append((files, lanes)) or [])
    tab.cfg.pipeline_lanes = 3
    w = UnifiedPipelineWidget(None)
    try:
        assert w.lanes_box.value() == 3                  # starts at the setting
        w.lanes_box.setValue(5)
        w.run_chosen(["a.mp4", "b.mp4"])
        w._chosen_thread.join(30)
        assert got == [(["a.mp4", "b.mp4"], 5)]
    finally:
        w.close()
        tab.app.processEvents()


def test_take_back_and_posed_scan_beside_a_lane_leave_its_video_alone(chosen, monkeypatch,
                                                                     tmp_path):
    """The watcher never returns a review or scans the posed folder while a lane
    works; a chosen run does, for another chosen video. Here both happen while
    the first video is held in the middle of its analysis."""
    import shutil
    import time

    import mousereach.archive.core as ac
    import mousereach.watcher.review_return as rr
    from mousereach.config import Paths
    from mousereach.review import causal_review_io as cio
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.state import WatcherStateManager
    from test_run_chosen_takes_back_one_finished_review import triage_bundle

    db, local, _nas = chosen([A])
    proc, marks = local / "Processing", local / "marks"
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp_path / "review_records")
    monkeypatch.setattr(ac, "get_archive_destination",
                        lambda stem: Path(Paths.ANALYZED_OUTPUT) / "PRJ" / "C01")
    monkeypatch.setattr(rr, "_return_retry_after", {})
    monkeypatch.setattr(rr, "_status_cache", {})

    # B: its triage review is finished. C: waiting in the posed folder, unknown.
    bundle = triage_bundle({"roots": {"TRIAGE_REVIEW": Path(Paths.TRIAGE_REVIEW)}}, stem=B)
    pose = next(bundle.glob("*DLC*.h5")).name
    db.register_video(B, source_path=str(proc / f"{B}.mp4"))
    db.force_state(B, "triage", reason="test fixture", dlc_output_path=str(proc / pose))
    staged = Path(Paths.DLC_STAGING)
    (staged / f"{C}.mp4").write_bytes(b"video c")
    (staged / f"{C}DLC_resnet50_testShuffle1_1000.h5").write_bytes(b"pose c " * 40)
    (marks / f"{A}.hold").touch()

    def intake(self, work):
        for f in list(staged.glob(work["id"] + "*")):
            shutil.move(str(f), str(proc / f.name))
        self.db.force_state(work["id"], "processing", reason="test intake",
                            dlc_output_path=str(next(proc.glob(work["id"] + "DLC*.h5"))))
        return True
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_intake_from_staging", intake)

    def a_now():
        return (dict(db.get_video(A)), {p.name: p.read_bytes() for p in proc.glob(A + "*")})

    beside = []

    def watched(name, real):
        def call(*args, **kwargs):
            end = time.monotonic() + 60
            while not _marks(local).get(A) and time.monotonic() < end:
                time.sleep(0.05)                       # A is really being analysed
            before = a_now()
            out = real(*args, **kwargs)
            held = [e for e, _pid, _ns in _marks(local)[A]] == ["start"]
            beside.append((name, held, before == a_now()))
            if name == "posed scan":
                (marks / f"{A}.hold").unlink()
            return out
        return call

    monkeypatch.setattr(rr, "scan_review_queues",
                        watched("take back", rr.scan_review_queues))
    monkeypatch.setattr(WatcherStateManager, "discover_dlc_staged",
                        watched("posed scan", WatcherStateManager.discover_dlc_staged))

    res, _said = _run([A, B, C], lanes=2)

    assert beside == [("take back", True, True), ("posed scan", True, True)], beside
    assert all(r["done"] for r in res), res
    assert not bundle.exists()
    assert [e for e, _pid, _ns in sorted(_marks(local)[A], key=lambda m: m[2])] == ["start", "end"]

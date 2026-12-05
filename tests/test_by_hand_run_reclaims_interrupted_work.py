"""A run started by a person puts back what an interrupted run left mid-step.

WHY: a watcher sets 'archiving' while it files a video ('dlc_running' while
it poses, 'cropping' while it cuts) and nothing selects those states as work.
The put-back (_reclaim_orphaned_work) ran only when the automatic watcher
started. On a machine where nobody starts it -- everything run by hand from
the Run Pipeline tab -- a window closed part-way through filing left the video
in 'archiving' for good: "Run the pipeline now" passed it over and "Run chosen
videos" refused it as "being filed right now", which was not true.

The put-back is safe only because the one-watcher lock proves no other process
holds the row, so it runs only when the run really holds that lock.

Pinned here:
  * a chosen-video run files a video left in 'archiving';
  * one whole pass (run_once) started with the lock held does the same;
  * neither puts anything back when the lock could not be taken;
  * the hand-score holds are read once per run, not twice;
  * the words: a video left part-way is never said to be "filed right now",
    and the status command names the next press, not only a watcher start.
Video ids are invented.
"""
from pathlib import Path

import pytest

from test_run_all_steps_runs_the_watcher import env, _video_folder, V  # noqa: F401


def _left_archiving(env):
    proc = env["roots"]["PROCESSING"]
    mp4 = _video_folder(proc)
    db = env["db"]()
    db.register_video(video_id=V, source_path=str(mp4))
    db.force_state(V, "archiving", reason="test fixture: a run stopped while filing")
    return mp4


def test_a_chosen_run_files_a_video_left_part_way_through_filing(env):
    from mousereach.watcher.run_one import run_one_video
    mp4 = _left_archiving(env)
    res = run_one_video(mp4)
    assert not res.get("refused"), res
    assert env["dispatched"] == ["archive"], res
    assert res.get("done") is True
    assert env["db"]().get_video(V)["state"] == "archived"


def test_one_whole_pass_files_a_video_left_part_way_through_filing(env):
    from mousereach.config import WatcherConfig
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    _left_archiving(env)
    orch = ProcessingOrchestrator(WatcherConfig.load(), env["db"]())
    orch.watcher_lock_held = True
    orch.run_once()
    assert env["dispatched"] == ["archive"]
    assert env["db"]().get_video(V)["state"] == "archived"


def test_a_whole_pass_without_the_lock_puts_nothing_back(env):
    """The caller could not take the one-watcher lock: another process may be
    filing the video at this moment, so the row is left as it is."""
    from mousereach.config import WatcherConfig
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    _left_archiving(env)
    orch = ProcessingOrchestrator(WatcherConfig.load(), env["db"]())
    assert orch.watcher_lock_held is False       # the default: never assumed
    orch.run_once()
    assert env["dispatched"] == []
    assert env["db"]().get_video(V)["state"] == "archiving"


def test_a_chosen_run_without_the_lock_puts_nothing_back_and_says_so(env, monkeypatch):
    from mousereach.watcher import singleton
    from mousereach.watcher.run_one import run_one_video

    def _no_lock(*a, **k):
        raise singleton.LockUnavailable("no machine-wide lock on this system")
    monkeypatch.setattr(singleton, "acquire_watcher_lock", _no_lock)
    mp4 = _left_archiving(env)
    res = run_one_video(mp4)
    assert env["dispatched"] == []
    assert env["db"]().get_video(V)["state"] == "archiving"
    why = res.get("refused") or ""
    assert "being filed right now" not in why
    assert "lock" in why and "Run the pipeline now" in why


def test_the_hand_score_holds_are_read_once_per_chosen_run(env, monkeypatch):
    """_reclaim_orphaned_work restores the holds itself; the run must not
    read them a second time on top of it."""
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.run_one import run_one_video
    calls = []
    real = orch_mod.ProcessingOrchestrator._restore_score_waits

    def _counted(self):
        calls.append(1)
        return real(self)
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_restore_score_waits", _counted)
    mp4 = _left_archiving(env)
    run_one_video(mp4)
    assert len(calls) == 1


def test_the_single_machine_whole_pass_tells_both_halves_about_the_lock(monkeypatch, tmp_path):
    from test_standalone_single_machine_role import _FakeHalf, _cfg
    from mousereach.watcher import orchestrator as orch_mod
    import mousereach.config as mr_config
    log = []
    monkeypatch.setattr(orch_mod, "DLCOrchestrator",
                        lambda c, d: _FakeHalf(c, d, log, "posing"))
    monkeypatch.setattr(orch_mod, "ProcessingOrchestrator",
                        lambda c, d: _FakeHalf(c, d, log, "processing"))
    monkeypatch.setattr(mr_config, "require_processing_root", lambda: tmp_path)
    from mousereach.watcher.standalone import make_orchestrator
    orch = make_orchestrator(_cfg(), object())
    assert orch.watcher_lock_held is False
    orch.watcher_lock_held = True
    assert orch.posing.watcher_lock_held is True
    assert orch.processing.watcher_lock_held is True


def test_the_posing_half_of_a_chosen_run_puts_back_an_interrupted_pose(monkeypatch):
    """A pose a stopped run left 'dlc_running' is put back by the posing
    half's own reclaim (which stops a leftover pose worker first), and only
    when the run holds the lock."""
    from types import SimpleNamespace
    from mousereach.watcher import run_one
    from test_run_chosen_videos import _FakeDB, _FakePosing

    class _Posing(_FakePosing):
        def _reclaim_orphaned_work(self):
            self.log.append("reclaim")
            for row in self.db.rows.values():
                if row["state"] == "dlc_running":
                    row["state"] = "dlc_queued"
            return {}

    for held, expect in ((True, ["reclaim", "single_dlc", "stage_to_nas"]), (False, [])):
        log = []
        db = _FakeDB("dlc_running")
        monkeypatch.setattr(run_one, "_posing_half", lambda cfg: _Posing(db, log))
        monkeypatch.setattr(run_one, "_run_lock", object() if held else None)
        why = run_one._pose_on_this_machine("V1", SimpleNamespace(), lambda st, msg: None)
        assert log == expect
        if held:
            assert why is None
        else:
            assert why and "posed right now" not in why and "lock" in why


def test_a_chosen_recording_left_part_way_through_cutting_is_cut(tmp_path, monkeypatch):
    from mousereach.config import Paths, WatcherConfig
    from mousereach.watcher import run_one, singleton
    from test_run_chosen_videos import _FakeDB, _FakePosing
    intake = tmp_path / "Unanalyzed" / "Multi-Animal"
    intake.mkdir(parents=True)
    rec = intake / "20200101_ABC0101,ABC0102_P1.mp4"
    rec.write_bytes(b"x")
    monkeypatch.setattr(Paths, "MULTI_ANIMAL_SOURCE", intake, raising=False)
    # The watcher database is named under tmp_path (a chosen recording's run
    # settles the database question before it cuts).
    monkeypatch.setattr(WatcherConfig, "load", classmethod(
        lambda cls: WatcherConfig({"mode": "standalone",
                                   "db_path": str(tmp_path / "watcher.db")})))
    monkeypatch.setattr(singleton, "acquire_watcher_lock", lambda *a, **k: object())
    monkeypatch.setattr(singleton, "release_watcher_lock", lambda h: None)
    log = []
    db = _FakeDB("validated")
    db.collages[rec.name] = {"filename": rec.name, "state": "cropping"}

    class _Posing(_FakePosing):
        def _reclaim_orphaned_work(self):
            self.log.append("reclaim")
            for c in self.db.collages.values():
                if c["state"] == "cropping":
                    c["state"] = "stable"
            return {}

    monkeypatch.setattr(run_one, "_posing_half", lambda cfg: _Posing(db, log))
    out = run_one.cut_recording(rec)
    assert log == ["reclaim", "collage"], out
    assert not out["refused"] and len(out["children"]) == 2


def test_the_words_about_an_interrupted_run_are_true_without_a_watcher():
    from mousereach.watcher import cli, run_one
    said = run_one.state_refusal({"video_id": "X", "state": "archiving"})
    assert "being filed right now" not in said
    src = Path(cli.__file__).read_text(encoding="utf-8")
    assert "The next watcher start puts these back in the queue by itself." not in src
    status = src.split("interrupted = {s: video_states.get(s, 0)")[1][:1200]
    assert "cropping" in status                       # an interrupted cut is listed too
    assert "Run the pipeline now" in status and "Run chosen videos" in status

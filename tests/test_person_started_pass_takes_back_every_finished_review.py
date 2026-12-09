"""One press of "Run the pipeline now" takes back EVERY finished review, and
says how many.

WHY: the review return was built for a watcher that runs all day. Three of its
limits are right for that loop and wrong for a person who presses a button and
waits for the result:

  * at most ten returns per queue per scan (so a long queue never starves the
    work loop) -- a pass scanned once, so a person who had finished twelve
    reviews got ten back and no word about the other two;
  * a return refused once is not tried again for an hour in the same open
    window -- a person who had just fixed the cause pressed Run and nothing
    happened;
  * the first scan is due only when the machine's monotonic clock reads two
    minutes or more (the stamp starts at 0.0) -- on a clock that reads less,
    the pass did not scan the queues at all.

A person-started pass (run_once) now forgets the back-offs, always scans the
queues first, and after its work is done scans and works again until a scan
takes nothing back -- the cap still applies to each scan. It leaves one line
for the Run Pipeline tab: N taken back, M not finished. The automatic
watcher's loop does none of this and is unchanged (pinned at the end).
Video ids are invented.
"""
import inspect
import os
import time

import pytest

from test_run_all_steps_runs_the_watcher import env, V  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import (  # noqa: F401
    queues, deep_bundle, triage_bundle)


def _orch(env):
    from mousereach.config import WatcherConfig
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    return ProcessingOrchestrator(WatcherConfig.load(), env["db"]())


def _stems(n):
    return [f"202001{d:02d}_ABC96{d:02d}_P1" for d in range(1, n + 1)]


def test_twelve_finished_reviews_all_come_back_in_one_press(queues):
    env = queues
    stems = _stems(12)
    for s in stems:
        deep_bundle(env, s)
    orch = _orch(env)
    orch.run_once()
    db = env["db"]()
    assert [s for s in stems if (db.get_video(s) or {}).get("state") != "archived"] == []
    assert env["dispatched"].count("pipeline") == 12
    assert not any((env["roots"]["DEEP_REVIEW"] / s).exists() for s in stems)
    line = orch.pass_summary_line()
    assert "12" in line and "taken back" in line
    line.encode("ascii")


def test_the_line_counts_what_is_not_finished(queues):
    env = queues
    deep_bundle(env, _stems(1)[0])
    deep_bundle(env, "20200120_ABC9620_P1", released=False)
    triage_bundle(env, "20200121_ABC9621_P1", answered=False)
    orch = _orch(env)
    orch.run_once()
    line = orch.pass_summary_line()
    assert "1 video(s) taken back" in line and "2 not finished" in line
    assert "Review Queues" in line


def test_a_return_that_was_backing_off_is_tried_again_at_the_press(queues):
    import mousereach.watcher.review_return as rr
    env = queues
    deep_bundle(env, V)
    rr._return_failed(V)
    assert rr._return_backing_off(V)
    _orch(env).run_once()
    assert (env["db"]().get_video(V) or {}).get("state") == "archived"


def test_the_queues_are_scanned_even_when_the_machines_clock_reads_under_two_minutes(
        queues, monkeypatch):
    """The stamp of the last return scan starts at 0.0 and the scan is due
    after 120 s of it, so on a monotonic clock that reads less the first scan
    of a pass was never due."""
    from mousereach.watcher import orchestrator as orch_mod
    env = queues
    deep_bundle(env, V)
    orch = _orch(env)
    assert orch._last_review_return_mono == 0.0 and orch._review_return_min_s == 120
    started = time.monotonic()

    class _YoungClock:
        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def monotonic():
            return 30.0 + (time.monotonic() - started)
    monkeypatch.setattr(orch_mod, "time", _YoungClock())
    orch.run_once()
    assert (env["db"]().get_video(V) or {}).get("state") == "archived"


def test_a_stop_request_ends_the_repeat(queues, monkeypatch):
    """The pass asks before every round, as it asks before every item."""
    import mousereach.watcher.review_return as rr
    env = queues
    # One scan returns ten here (its time budget spent at once), so the two
    # left show whether a second scan ran.
    monkeypatch.setattr(rr, "RETURN_SECONDS_PER_SCAN", 0.0)
    for s in _stems(12):
        deep_bundle(env, s)
    orch = _orch(env)
    flag = env["tmp"] / "local" / "watcher_stop.flag"
    real = orch._dispatch_work

    def _dispatch(work):
        flag.write_text("stop", encoding="ascii")
        return real(work)
    monkeypatch.setattr(orch, "_dispatch_work", _dispatch)
    orch.run_once()
    left = [s for s in _stems(12) if (env["roots"]["DEEP_REVIEW"] / s).exists()]
    assert len(left) == 2, "a second return scan ran after the stop was requested"


def test_the_posing_program_has_no_review_line(env):
    from mousereach.watcher.orchestrator import BaseOrchestrator, DLCOrchestrator
    assert BaseOrchestrator.pass_summary_line(object.__new__(DLCOrchestrator)) is None


def test_the_single_machine_shows_its_processing_halfs_line(monkeypatch, tmp_path):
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
    assert orch.pass_summary_line() is None            # a half with no line
    orch.processing.pass_summary_line = lambda: "Review: 3 video(s) taken back"
    assert orch.pass_summary_line() == "Review: 3 video(s) taken back"


# ------------------------------------------------------------------ the tab

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from test_run_pipeline_tab_runs_the_watcher import tab, _wait  # noqa: E402,F401


def test_the_tab_shows_the_line_after_the_pass(tab, monkeypatch):
    from mousereach.watcher import orchestrator

    class _Orch:
        def __init__(self, config, db):
            pass

        def run_once(self):
            tab.ran.append("ran")

        def pass_summary_line(self):
            return "Review: 12 video(s) taken back from review, 3 not finished"

    monkeypatch.setattr(orchestrator, "ProcessingOrchestrator", _Orch)
    w = tab.widget
    w.run_btn.setEnabled(True)
    w.run_btn.click()
    assert _wait(lambda: tab.ran, tab.app)
    w._thread.join(10)
    w._refresh()
    assert "12 video(s) taken back" in w._pass_label.text()
    assert "3 not finished" in w._pass_label.text()


# ------------------------------------------------ the automatic watcher's loop

def test_the_automatic_watchers_loop_does_none_of_this():
    """run() and the scan phase never forget a back-off, never force a return
    scan and never repeat one: that is run_once's alone."""
    from mousereach.watcher.orchestrator import BaseOrchestrator, ProcessingOrchestrator
    for fn in (BaseOrchestrator.run, ProcessingOrchestrator._scan_phase):
        src = inspect.getsource(fn)
        for word in ("_person_pass", "forget_return_backoffs", "pass_summary"):
            assert word not in src, (fn.__name__, word)
    # The watcher's own scan keeps the default cap (no ``limit``) and looks at
    # no ``only``: it goes through the review return's pace
    # (review_return_pace.ReturnPacer.run), which hands the scan the cache
    # file, the stop question and its own ``visit``/``report``, nothing else.
    src = inspect.getsource(ProcessingOrchestrator._scan_phase)
    call = src[src.index("self._return_pace().run(self.db, self.processing_dir"):]
    call = call[:call.index("should_stop=self._stop_requested)")]
    assert "limit" not in call and "only" not in call
    assert "cache_path=review_status_cache_path()" in call
    from mousereach.watcher.review_return_pace import ReturnPacer
    run = inspect.getsource(ReturnPacer.run)
    call = run[run.index("scan(db, processing_dir"):]
    call = call[:call.index(")")]
    assert "limit" not in call and "only" not in call


def test_a_scan_by_the_automatic_watcher_still_honours_a_back_off(queues):
    import mousereach.watcher.review_return as rr
    env = queues
    b = deep_bundle(env, V)
    rr._return_failed(V)
    summary = rr.scan_review_queues(env["db"](), env["roots"]["PROCESSING"])
    assert summary["deep_returned"] == 0 and b.is_dir()

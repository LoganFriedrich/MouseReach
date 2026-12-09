"""A main loop that keeps failing says so, and waits longer each time.

WHY: the loop caught every error, waited 5 s and went on, still reporting
"working": a fault that repeated every turn looked like a healthy node
(orchestrator.BaseOrchestrator._note_loop_error, node_status.loop_errors_text).

tmp_path only; the loop runs with every phase stubbed.
"""
import threading
from types import SimpleNamespace

import pytest

from mousereach.watcher import node_status
from mousereach.watcher.orchestrator import ProcessingOrchestrator


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """A processing orchestrator whose loop turns are all stubbed; ``rig.turn``
    is what a turn's pick does (raise or return None), ``rig.waits`` the waits
    the loop asked for, ``rig.reports`` the status reports it wrote."""
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path / "nas", raising=False)
    o = object.__new__(ProcessingOrchestrator)
    o.config = SimpleNamespace(poll_interval_seconds=0, drain_seconds=0)
    o.hostname = "NODE-T"
    rig = SimpleNamespace(turns=[], waits=[], reports=[], done=False)

    def _stop():
        # Stop once every planned turn has been picked.
        return rig.done
    o._stop_requested = _stop
    o._start_stop_watchdog = lambda: None
    o._reclaim_orphaned_work = lambda: None
    o._write_failed_rerun_attention = lambda: None
    o._share_available = lambda: True
    o._is_paused = lambda: False
    o._maybe_send_recordings = lambda: None
    o._maybe_review_reprocess_scan = lambda: None
    o._scan_phase = lambda: None
    o.shutdown = lambda: None
    o.db = SimpleNamespace(clear_errors_on_archived=lambda: 0)
    o._drain_budget_seconds = lambda: 0.0

    def _pick():
        what = rig.turns.pop(0) if rig.turns else None
        rig.done = not rig.turns
        if isinstance(what, Exception):
            raise what
        return what
    o._get_next_work_item = _pick
    o._report_node_status = lambda state, reason=None: rig.reports.append(
        (state, reason, o._work_report().get(node_status.LOOP_ERRORS_KEY)))
    o._work_report = lambda: ({node_status.LOOP_ERRORS_KEY: dict(o._loop_errors)}
                              if getattr(o, "_loop_errors", None) else {})

    class _Event(threading.Event):
        def wait(self, timeout=None):
            rig.waits.append(timeout)
            return False
    rig.event = _Event()
    rig.orch = o

    def run(turns):
        rig.turns = list(turns)
        rig.done = False
        o.run(rig.event)
    rig.run = run
    return rig


def test_errors_in_a_row_wait_longer_and_are_reported(loop):
    loop.run([RuntimeError("boom")] * 4)
    assert loop.waits == [5.0, 10.0, 20.0, 40.0]
    errs = loop.orch._loop_errors
    assert errs["in_a_row"] == 4 and errs["last"] == "RuntimeError: boom"
    failed = [r for r in loop.reports if r[1] and "main loop failed" in r[1]]
    assert len(failed) == 4 and "4 time(s) in a row" in failed[-1][1]


def test_the_wait_has_a_cap(loop):
    loop.orch._loop_errors = {"in_a_row": 40, "last": "x", "since": "2099-01-01T00:00:00"}
    assert loop.orch._loop_error_wait_s() == loop.orch.LOOP_ERROR_WAIT_CAP_S


def test_a_turn_without_an_error_ends_the_run(loop):
    loop.run([RuntimeError("boom"), RuntimeError("boom"), None])
    assert loop.orch._loop_errors is None
    assert loop.waits[:2] == [5.0, 10.0]


def test_a_turn_cut_short_by_a_stop_keeps_the_count(loop):
    # The last error is followed only by the stop turn, which ran nothing.
    loop.run([RuntimeError("boom")])
    assert loop.orch._loop_errors["in_a_row"] == 1


def test_the_status_overview_names_a_failing_loop(tmp_path):
    nas = tmp_path / "nas"
    node_status.write(nas, node_status.WORKING, hostname="NODE-T", extra={
        "doing": None, "done_last_hour": 0,
        node_status.LOOP_ERRORS_KEY: {"in_a_row": 7, "last": "OSError: share gone",
                                      "since": "2099-01-01T10:00:00"}})
    text = node_status.describe(nas)
    text.encode("ascii")
    assert "[!] main loop failed 7 time(s) in a row since 2099-01-01T10:00:00" in text
    assert "OSError: share gone" in text


def test_a_healthy_node_has_no_such_line(tmp_path):
    nas = tmp_path / "nas"
    node_status.write(nas, node_status.WORKING, hostname="NODE-T",
                      extra={"doing": None, "done_last_hour": 0})
    assert "main loop failed" not in node_status.describe(nas)

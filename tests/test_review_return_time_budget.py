"""The review return takes back more than ten videos per scan when the
returns are quick, and stops at ten when they are slow.

WHY: ten per queue per scan was a cap on count, not on time. Quick returns
drained a queue of finished reviews ten per pass while the loop had time to
spare; slow ones were already at the most the loop should give. Now every scan
may make RETURNS_ALWAYS_PER_SCAN (10) returns whatever they take, and more
while less than RETURN_SECONDS_PER_SCAN has passed since its first return, up
to MAX_RETURNS_PER_SCAN (50) (review_return._scan_review_queues, _room).

Built on the scratch pipeline of the run-chosen tests; ids are invented.
"""
import pytest

from test_run_all_steps_runs_the_watcher import env  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import (  # noqa: F401
    deep_bundle, queues, triage_bundle)


class _DB:
    def get_video(self, vid):
        return {"video_id": vid, "state": "triage"}

    def states_of(self, ids):
        return {}


def _stems(n, code):
    return [f"2020{m:02d}{d:02d}_{code}{m:02d}{d:02d}_P1"
            for m in (1, 2, 3) for d in range(1, 29)][:n]


@pytest.fixture
def clock(monkeypatch):
    """A clock that moves only when a return is made: ``step`` seconds each."""
    import mousereach.watcher.review_return as rr
    state = {"now": 0.0, "step": 1.0}
    monkeypatch.setattr(rr, "_budget_clock", lambda: state["now"])
    returned = []

    def _ret(bundle, stem, pd, db_, reason):
        returned.append(stem)
        state["now"] += state["step"]
        return True
    monkeypatch.setattr(rr, "_return_to_processing", _ret)
    monkeypatch.setattr(rr, "repair_unfinished_routes",
                        lambda **k: {"manifests_written": 0, "route_files_finished": 0})
    state["returned"] = returned
    return state


def test_quick_returns_go_past_ten(queues, clock):
    import mousereach.watcher.review_return as rr
    for s in _stems(30, "ABC"):
        triage_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"])
    assert summary["triage_returned"] == 30 and summary["deferred"] == 0


def test_slow_returns_stop_at_ten(queues, clock):
    import mousereach.watcher.review_return as rr
    clock["step"] = rr.RETURN_SECONDS_PER_SCAN / 5      # each return takes 24 s
    for s in _stems(30, "ABC"):
        triage_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"])
    assert summary["triage_returned"] == rr.RETURNS_ALWAYS_PER_SCAN
    assert summary["deferred"] == 30 - rr.RETURNS_ALWAYS_PER_SCAN


def test_returns_in_between_stop_when_the_time_is_spent(queues, clock):
    import mousereach.watcher.review_return as rr
    clock["step"] = 10.0
    for s in _stems(30, "ABC"):
        triage_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"])
    # The first return starts the clock at 10 s; returns go on while less
    # than 120 s has passed since then, so the 13th (at 130 s) is the last.
    assert summary["triage_returned"] == 13


def test_never_more_than_the_cap(queues, clock):
    import mousereach.watcher.review_return as rr
    clock["step"] = 0.0
    for s in _stems(rr.MAX_RETURNS_PER_SCAN + 5, "ABC"):
        triage_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"])
    assert summary["triage_returned"] == rr.MAX_RETURNS_PER_SCAN
    assert summary["deferred"] == 5


def test_the_resegmentation_queue_has_its_own_budget(queues, clock):
    """Slow triage returns spend the triage budget; finished re-segmentations
    still get their ten (their own budget, as before)."""
    import mousereach.watcher.review_return as rr
    clock["step"] = rr.RETURN_SECONDS_PER_SCAN
    for s in _stems(12, "ABC"):
        triage_bundle(queues, s)
    for s in _stems(12, "DEF"):
        deep_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"])
    assert summary["triage_returned"] == rr.RETURNS_ALWAYS_PER_SCAN
    assert summary["deep_returned"] == rr.RETURNS_ALWAYS_PER_SCAN


def test_a_smaller_limit_handed_in_still_holds(queues, clock):
    import mousereach.watcher.review_return as rr
    clock["step"] = 0.0
    for s in _stems(5, "ABC"):
        triage_bundle(queues, s)
    summary = rr.scan_review_queues(_DB(), queues["roots"]["PROCESSING"], limit=2)
    assert summary["triage_returned"] == 2 and summary["deferred"] == 3

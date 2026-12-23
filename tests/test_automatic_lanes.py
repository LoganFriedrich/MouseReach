"""watcher.pipeline_lanes "auto": the watcher raises and lowers the number of
lanes that may start a video, within watcher.resource_share; a typed number is
fixed. Load readings are scripted; nothing is measured and nothing real is
touched.
"""
import pytest

from mousereach.config import (MAX_AUTO_LANES, WatcherConfig, pipeline_lanes_from,
                               validate_resource_share)
from mousereach.watcher import lanes, resource_share
from mousereach.watcher import orchestrator as o

GB = 2 ** 30


class Machine:
    def __init__(self, processors=92, total=512, available=400, cpu=10.0):
        self.now = {"cpu": cpu, "available": available * GB, "total": total * GB,
                    "processors": processors}
        self.time = 0.0

    def read(self):
        return dict(self.now)


def controller(share=75, **machine):
    m = Machine(**machine)
    return m, lanes.LaneController(share, readings=m, clock=lambda: m.time)


def look(m, c, cpu=None, available=None, times=1):
    said = []
    for _ in range(times):
        m.time += lanes.CHECK_S
        if cpu is not None:
            m.now["cpu"] = cpu
        if available is not None:
            m.now["available"] = available * GB
        said.append(c.check())
    return said


def test_the_ceiling_follows_processors_memory_and_share():
    assert lanes.lane_ceiling(92, 512 * GB, 75) == 23
    assert lanes.lane_ceiling(92, 512 * GB, 100) == 30
    assert lanes.lane_ceiling(12, 64 * GB, 75) == 3
    assert lanes.lane_ceiling(92, 16 * GB, 75) == 4          # memory limits
    assert lanes.lane_ceiling(2, 4 * GB, 10) == 1            # never below 1
    assert lanes.lane_ceiling(1000, 4096 * GB, 100) == MAX_AUTO_LANES


def test_it_starts_from_what_is_free():
    assert controller()[1].lanes == 19                       # (75-10)% of 92 / 3
    assert controller(cpu=90.0)[1].lanes == 1
    assert controller(available=135)[1].lanes == 2           # 128 GB stays free


def test_raise_needs_two_looks_and_stops_at_the_ceiling():
    m, c = controller(cpu=60.0)
    start = c.lanes
    said = look(m, c, cpu=30.0, times=2)
    assert said[0] is None and said[1] and c.lanes == start + 1
    look(m, c, times=200)
    assert c.lanes == c.ceiling == 23


def test_hold_between_the_marks_and_no_flapping():
    m, c = controller()
    start = c.lanes
    assert look(m, c, cpu=68.0, times=10) == [None] * 10
    for _ in range(10):                     # one high look, one low look, in turn
        look(m, c, cpu=95.0)
        look(m, c, cpu=20.0)
    assert c.lanes == start


def test_load_lowers_it_but_never_below_one():
    m, c = controller()
    start = c.lanes
    look(m, c, cpu=90.0, times=2)
    assert c.lanes == start - 1 and "busy" in c.reason
    look(m, c, times=200)
    assert c.lanes == 1


def test_short_memory_lowers_at_once():
    m, c = controller()
    start = c.lanes
    assert "memory is short" in look(m, c, cpu=20.0, available=100)[0]
    assert c.lanes == start - 1


def test_a_long_gap_is_not_judged():
    m, c = controller()
    start = c.lanes
    for _ in range(5):
        m.time += 100 * lanes.CHECK_S
        m.now["cpu"] = 99.0
        assert c.check() is None
    assert c.lanes == start


def test_the_allowed_processors_are_at_least_one_and_no_more_than_the_machine():
    import os
    assert 1 <= len(lanes.allowed_processors()) <= os.cpu_count()


def test_a_fixed_number_is_fixed_and_absent_is_auto(monkeypatch):
    assert WatcherConfig({}).pipeline_lanes == "auto"
    assert "pipeline_lanes" not in WatcherConfig({}).to_dict()
    assert WatcherConfig({"pipeline_lanes": 1}).to_dict()["pipeline_lanes"] == 1
    assert pipeline_lanes_from("AUTO") == "auto"
    monkeypatch.setattr(lanes, "LaneController", lambda *a, **k: pytest.fail("no controller"))
    orch = object.__new__(o.ProcessingOrchestrator)
    orch.config = WatcherConfig({"pipeline_lanes": 4})
    assert orch._pipeline_lanes() == orch._lanes_allowed() == 4


def test_auto_in_the_watcher_reports_its_count(monkeypatch):
    m = Machine(processors=12, total=64, available=60)
    real = lanes.LaneController
    monkeypatch.setattr(lanes, "LaneController",
                        lambda share: real(share, readings=m, clock=lambda: m.time))
    orch = object.__new__(o.ProcessingOrchestrator)
    orch.config = WatcherConfig({"resource_share": 100})
    assert orch._pipeline_lanes() == 4 and orch._lanes_allowed() == 3
    assert orch._work_report()["lanes"]["ceiling"] == 4
    said = resource_share.current_resource_use(orch.config)
    assert said["lanes_now"] == 3 and said["lanes_ceiling"] == 4
    assert said["allowed_processors"] == 12 and said["mode"] == "auto"
    fixed = resource_share.current_resource_use(WatcherConfig({"pipeline_lanes": 2}))
    assert fixed["mode"] == "fixed" and fixed["lanes_now"] == 2


def test_the_share_is_checked():
    assert validate_resource_share(10) == 10 and validate_resource_share("75%") == 75
    for bad in (9, 101, 50.5, True, None, "half"):
        with pytest.raises(ValueError):
            resource_share.validate_resource_share(bad)
    assert WatcherConfig({"resource_share": "x"}).resource_share == 75
    assert WatcherConfig({"resource_share": 40}).to_dict()["resource_share"] == 40

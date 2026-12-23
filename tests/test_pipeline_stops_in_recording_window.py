"""A machine that records does no pipeline work inside its recording window:
the run is stopped between two steps (by the same function that stops a crop or
a pose) and taken up later from the first step still to be done.

Built under tmp_path with invented ids; no real folder or database.
"""
import json
import threading
import time
from pathlib import Path

import pytest

from mousereach.config import WatcherConfig
from mousereach.watcher.recording_guard import RecordingGuard
from test_review_return_resumes_after_the_step import OUTPUTS, POSE, SCORER, VID, rig  # noqa: F401
from test_watcher_pipeline_lanes import VIDS, _marks, _states, lane_world  # noqa: F401


@pytest.fixture
def run(rig, monkeypatch):  # noqa: F811
    """The rig with stages that write their outputs, and a recording window
    that opens once ``opens_after`` steps have run."""
    import mousereach.assignment.run as assign
    import mousereach.outcomes.core.batch as outb
    import mousereach.pipeline.manifest as man
    import mousereach.reach.core.batch as reachb
    import mousereach.segmentation.core.batch as segb
    import mousereach.watcher.review_gate as rg

    folder, calls = rig.folder, rig.calls

    def stage(name, suffix, result):
        def fake(*a, **k):
            calls.append(name)
            key, version = OUTPUTS[suffix]
            (folder / f"{VID}{suffix}").write_text(json.dumps({key: version}), encoding="utf-8")
            return result
        return fake

    monkeypatch.setattr(segb, "process_single", stage("segmentation", "_segments.json", {"success": True}))
    monkeypatch.setattr(reachb, "process_single", stage("reach", "_reaches.json", {"total_reaches": 0}))
    monkeypatch.setattr(outb, "process_single", stage("outcome", "_pellet_outcomes.json", {"n_segments": 0}))
    monkeypatch.setattr(assign, "assign_reaches_for_video",
                        stage("assignment", "_reach_assignments.json", {}))

    def manifest(**k):
        (Path(k["processing_dir"]) / f"{k['video_id']}_processing_manifest.json").write_text(
            json.dumps({"dlc_model": {"dlc_scorer": SCORER}}), encoding="utf-8")
        return {}
    monkeypatch.setattr(man, "create_processing_manifest", manifest)
    monkeypatch.setattr(rg, "run_gate", lambda *a, **k: calls.append("gate") or rg.DECISION_TRIAGE)

    (folder / POSE).write_bytes(b"x")
    (folder / f"{VID}.mp4").write_bytes(b"x")
    rig.orch.db.force_state(VID, "processing", reason="test",
                            dlc_output_path=str(folder / POSE))

    def go(opens_after=None):
        rig.orch._recording_abort_reason = lambda: (
            "recording hours" if opens_after is not None and len(calls) >= opens_after else None)
        calls.clear()
        row = rig.orch.db.get_video(VID)
        result = rig.orch._run_pipeline({"id": VID, "data": dict(row)})
        return result, list(calls)

    return go, rig


ALL = ["segmentation", "reach", "outcome", "assignment", "triage", "hand_scores", "gate"]


def test_no_recording_window_runs_every_step_and_records_nothing(run):
    go, rig = run  # noqa: F811
    _, calls = go()
    assert calls == ALL
    assert not rig.orch.db.get_video(VID).get("resume_stage")


@pytest.mark.parametrize("opens_after,due", [(1, "reach"), (2, "outcome"),
                                              (3, "assignment"), (4, "checks")])
def test_a_stopped_run_goes_on_later_with_nothing_redone(run, opens_after, due):
    go, rig = run  # noqa: F811
    result, calls = go(opens_after)
    assert result is False and calls == ALL[:opens_after]
    row = rig.orch.db.get_video(VID)
    assert row["state"] == "processing" and row["resume_stage"] == due

    _, later = go()
    assert later == ALL[opens_after:]
    for suffix in OUTPUTS:
        assert (rig.folder / f"{VID}{suffix}").exists()


def test_a_window_already_open_starts_nothing(run):
    go, rig = run  # noqa: F811
    result, calls = go(0)
    assert result is False and calls == []
    assert not rig.orch.db.get_video(VID).get("resume_stage")


def test_stopped_twice_still_redoes_nothing(run):
    go, rig = run  # noqa: F811
    go(1)
    go(1)                                   # one more step, then the window again
    assert rig.orch.db.get_video(VID)["resume_stage"] == "outcome"
    _, later = go()
    assert later == ALL[2:]


def test_a_lane_starts_no_video_inside_the_window(lane_world, monkeypatch):  # noqa: F811
    orch, db, local, nas = lane_world("window", 2, VIDS[:3])
    monkeypatch.setattr(RecordingGuard, "reason", lambda self: "recording hours")
    orch._drain_ready_work(threading.Event(), time.monotonic(), None)
    assert _marks(local) == {}
    assert set(_states(db, VIDS[:3]).values()) == {"processing"}


def test_a_machine_without_recording_settings_never_stops(tmp_path):
    import mousereach.watcher.orchestrator as o
    orch = object.__new__(o.ProcessingOrchestrator)
    orch.config = WatcherConfig({})
    assert orch._recording_abort_reason() is None

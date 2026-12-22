"""A video whose added outcome / reach steps COULD NOT RUN is held and tried again; it is never sent to a person without them.

What is pinned:
  * the step says "wait" only for a machinery fault on a video with open pellets; a machine whose settings name no chain, a video the chain's own
    lists name, and a video with no open pellet go on as before;
  * the watcher stops such a run before the manifest, the checks and the gate, keeps the row 'processing', lists it for a person, counts it in the
    status report, does not count it against the intake limit or against watcher.max_retries, and does not pick it again before its wait is over;
  * the next try reuses the step outputs and, once the chain runs, the video goes on to the gate.

Built under tmp_path with an invented id; every stage and the chain are stand-ins, nothing here touches a live folder or database.
"""
import json

import pytest

from mousereach import added_steps
from mousereach.added_steps import runner
from mousereach.config import Paths
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.orchestrator import ProcessingOrchestrator

VID = "20990101_ABC9901_P1"
BOUNDS = [100, 1900, 3700]


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _write_open_video(d, vid=VID, open_pellets=True):
    """the files of a video with two pellets, both sent to a person (open) or both decided"""
    d.mkdir(parents=True, exist_ok=True)
    (d / ("%s_segments.json" % vid)).write_text(json.dumps({"boundaries": BOUNDS, "segmenter_version": "3.0.0"}), encoding="utf-8")
    if open_pellets:
        seg = {"outcome": "triaged", "outcome_known_frame": None, "interaction_frame": None, "stage": "stage_99_residual_triage",
               "flagged_for_review": True, "flag_reason": "fell_through_all_committing_stages"}
    else:
        seg = {"outcome": "untouched", "outcome_known_frame": 150, "interaction_frame": None, "stage": "stage_1", "flagged_for_review": False}
    (d / ("%s_pellet_outcomes.json" % vid)).write_text(json.dumps({"video_id": vid, "detector": "v6_cascade", "detector_version": "6.1.0", "segments": [
        dict(seg, segment_num=1), dict(seg, segment_num=2)]}, indent=2), encoding="utf-8")
    (d / ("%s_reach_assignments.json" % vid)).write_text(json.dumps({"video_id": vid, "detector": "assignment_v2", "version": "2.1.0", "n_reaches": 0,
                                                                    "reaches": []}, indent=2), encoding="utf-8")


def _fails(folder, vid, cfg):
    raise runner.StepsUnavailable("3 of the 164 files of the hash list differ from it: x.py (changed)")


# ---------------------------------------------------------------------------------------------------------------- the step's own answer
def test_a_machinery_fault_on_a_video_with_open_pellets_says_wait(tmp_path):
    _write_open_video(tmp_path)
    status = added_steps.run_step_status(tmp_path, VID, cfg={"chain_dir": str(tmp_path)}, run_chain=_fails)
    assert status["could_not_run"] and status["wait"] is True and status["open_pellets"] == 2
    assert "COULD NOT RUN" in status["said"]


def test_no_chain_in_the_settings_is_not_a_wait(tmp_path):
    _write_open_video(tmp_path)
    status = added_steps.run_step_status(tmp_path, VID, cfg={})          # the real runner: no chain_dir -> NotSetUp
    assert "name no frozen chain" in status["could_not_run"] and status["wait"] is False


def test_a_video_the_chains_own_lists_name_is_not_a_wait(tmp_path):
    _write_open_video(tmp_path)

    def named(folder, vid, cfg):
        raise runner.NamedInChainLists("the chain holds %s in its own per-video cache" % vid)
    status = added_steps.run_step_status(tmp_path, VID, cfg={"chain_dir": str(tmp_path)}, run_chain=named)
    assert status["could_not_run"] and status["wait"] is False


def test_the_runner_raises_the_two_kinds_that_do_not_wait(tmp_path):
    with pytest.raises(runner.NotSetUp):
        runner._chain_dir({})
    lst = tmp_path / "paths.json"
    lst.write_text(json.dumps({VID: "somewhere"}), encoding="utf-8")
    with pytest.raises(runner.NamedInChainLists):
        runner._run_once(tmp_path, VID, {"chain_dir": str(tmp_path), "cached_video_lists": [str(lst)]}, ())
    assert issubclass(runner.NotSetUp, runner.StepsUnavailable) and issubclass(runner.NamedInChainLists, runner.StepsUnavailable)


def test_a_video_with_no_open_pellet_is_not_held(tmp_path):
    _write_open_video(tmp_path, open_pellets=False)
    status = added_steps.run_step_status(tmp_path, VID, cfg={"chain_dir": str(tmp_path)}, run_chain=_fails)
    assert status["could_not_run"] is None and status["wait"] is False and status["open_pellets"] == 0


# ---------------------------------------------------------------------------------------------------------------- the watcher's hold
@pytest.fixture
def env(tmp_path, monkeypatch):
    proc = tmp_path / "Processing"
    proc.mkdir()
    monkeypatch.setattr(Paths, "TRIAGE_REVIEW", tmp_path / "Review" / "triage")
    monkeypatch.setattr(Paths, "DEEP_REVIEW", tmp_path / "Review" / "deep_review")
    monkeypatch.setattr(Paths, "REVIEW_ROOT", tmp_path / "Review")
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path / "nas", raising=False)
    o = ProcessingOrchestrator.__new__(ProcessingOrchestrator)
    o.db = WatcherDB(db_path=tmp_path / "w.db")
    o.processing_dir = proc
    o.hostname = "TEST-HOST"
    o.config = type("Cfg", (), {"max_retries": 3, "max_local_pending": 2, "min_free_gb": 0})()
    o._pose_check_before_segmentation = lambda *a, **k: True
    o._hand_score_precheck = lambda vid, d: True
    o._run_quality_triage = lambda *a, **k: "auto_approved"
    o.db.register_video(video_id=VID, source_path="x")
    for st in ("validated", "dlc_queued", "dlc_running", "dlc_complete", "processing"):
        o.db.update_state(VID, st)
    (proc / f"{VID}.mp4").write_bytes(b"video")
    pose = proc / f"{VID}DLC_resnet50_TestModelJan1shuffle1_100.h5"
    pose.write_bytes(b"pose")
    calls, gate = [], []

    def seg(dlc, *a, **k):
        calls.append("segmentation")
        return {"success": True, "n_boundaries": 3}

    def reach(dlc, seg_path, *a, **k):
        calls.append("reach")
        (proc / f"{VID}_reaches.json").write_text("{}")
        return {"total_reaches": 0}

    def outcome(dlc, seg_path, reach_path, *a, **k):
        calls.append("outcome")
        _write_open_video(proc)
        return {"n_segments": 2}

    import mousereach.segmentation.core.batch as segb
    import mousereach.reach.core.batch as reachb
    import mousereach.outcomes.core.batch as outb
    import mousereach.assignment.run as assign
    import mousereach.watcher.review_gate as rg
    _write_open_video(proc)                                  # the segments file the stand-in segmenter "wrote"
    (proc / f"{VID}_pellet_outcomes.json").unlink()
    (proc / f"{VID}_reach_assignments.json").unlink()
    monkeypatch.setattr(segb, "process_single", seg)
    monkeypatch.setattr(segb, "add_validation_status", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(reachb, "process_single", reach)
    monkeypatch.setattr(outb, "process_single", outcome)
    monkeypatch.setattr(assign, "assign_reaches_for_video", lambda folder, vid, dlc: {})

    class Stop(Exception):
        pass

    def the_gate(*a, **k):
        gate.append("gate")
        raise rg.AlreadyInQueueError("stand-in: the run reached the gate")
    monkeypatch.setattr(rg, "run_gate", the_gate)
    chain = {"fails": True}

    def run_step_status(folder, vid, cfg=None, run_chain=None):
        return real_status(folder, vid, cfg={"chain_dir": str(tmp_path), "retry_wait_minutes": 30},
                           run_chain=_fails if chain["fails"] else (lambda f, v, c: {"chain_sha256": "ab" * 32, "rows": {
                               "%s|%d" % (VID, b): {"pellet_id": "%s|%d" % (VID, b), "state": "person: outcome open"} for b in BOUNDS[:2]}}))
    real_status = added_steps.run_step_status
    monkeypatch.setattr(added_steps, "run_step_status", run_step_status)
    monkeypatch.setattr(added_steps, "settings", lambda: {"chain_dir": str(tmp_path), "retry_wait_minutes": 30})

    def run():
        row = o.db.get_video(VID)
        o._run_pipeline({"id": VID, "data": dict(row, dlc_output_path=str(pose))})
    return o, proc, calls, gate, chain, run


def test_a_failing_chain_keeps_the_video_out_of_triage_and_it_is_tried_again(env, tmp_path):
    o, proc, calls, gate, chain, run = env
    run()
    assert calls == ["segmentation", "reach", "outcome"]
    assert gate == []                                                   # stopped before the checks and the gate
    assert not (proc / f"{VID}_processing_manifest.json").exists()      # and before the manifest
    row = o.db.get_video(VID)
    assert row["state"] == "processing" and int(row["error_count"] or 0) == 0       # held, not failed: no retry spent
    assert o._held_for_added_steps(VID) and o._added_steps_waiting(VID)
    assert o._counts_against_intake(row) is False                       # it does not use an intake slot
    listed = json.loads((tmp_path / "nas" / "attention" / "TEST-HOST_added_steps.json").read_text(encoding="utf-8"))["items"]
    assert [i["video_id"] for i in listed] == [VID] and "could not run" in listed[0]["says"] and "hash list" in listed[0]["says"]
    assert listed[0]["needs_person"] is False                           # the first tries may clear by themselves
    report = o._added_steps_report()
    assert report == {"added_steps_could_not_run_last_hour": 1, "added_steps_waiting": [VID]}
    assert "hash list" in json.loads((proc / f"{VID}_pellet_outcomes.json").read_text(encoding="utf-8"))["added_steps_could_not_run"]["cause"]

    # the pipeline pool leaves it alone until its wait is over
    o._held_by_lanes = lambda: set()
    o._get_priority_animal = lambda: None
    o._archive_backoff_active = lambda vid: False
    o._held_elsewhere_active = lambda vid: False
    o._pick_from_pool = lambda videos, *a, **k: (videos[0] if videos else None)
    assert o._select_work_item() is None
    o._added_steps_waits[VID]["retry_at"] = 0                           # the wait is over
    assert o._select_work_item()["id"] == VID

    # the second try fails too: the earlier steps are reused, the count grows, still no gate
    del calls[:]
    run()
    assert calls == [] and gate == []
    assert o._added_steps_waits[VID]["tries"] == 2 and o._added_steps_report()["added_steps_could_not_run_last_hour"] == 2

    # the chain is fixed: the next try runs it and the video goes on to the gate
    chain["fails"] = False
    o._added_steps_waits[VID]["retry_at"] = 0
    run()
    assert calls == [] and gate == ["gate"]
    assert not o._held_for_added_steps(VID)
    assert json.loads((tmp_path / "nas" / "attention" / "TEST-HOST_added_steps.json").read_text(encoding="utf-8"))["items"] == []
    assert added_steps.already_ran(proc, VID)


def test_a_hold_that_lasts_is_listed_as_needing_a_person(env, tmp_path):
    o, proc, calls, gate, chain, run = env
    for _ in range(3):
        run()
    listed = json.loads((tmp_path / "nas" / "attention" / "TEST-HOST_added_steps.json").read_text(encoding="utf-8"))["items"]
    assert listed[0]["tries"] == 3 and listed[0]["needs_person"] is True
    assert int(o.db.get_video(VID)["error_count"] or 0) == 0            # however often: never a failure of the video


def test_a_held_video_that_left_processing_is_dropped_from_the_report(env):
    o, proc, calls, gate, chain, run = env
    run()
    o.db.mark_failed(VID, "something else")
    o._added_steps_pruned_at = -1e9
    assert o._added_steps_report()["added_steps_waiting"] == []


def test_the_retry_wait_is_the_lab_setting(env, monkeypatch):
    o = env[0]
    assert o._added_steps_retry_s() == 1800.0
    monkeypatch.setattr(added_steps, "settings", lambda: {"retry_wait_minutes": 5})
    assert o._added_steps_retry_s() == 300.0
    monkeypatch.setattr(added_steps, "settings", lambda: {})
    assert o._added_steps_retry_s() == 1800.0

"""The pipeline a graphics-card node runs when it also analyses (DLCOrchestrator._run_local_pipeline) runs the processing server's
steps after reach assignment: the checkers' answers, then the added outcome and reach steps, both through the one method the
server calls (_steps_after_assignment), on the node's own processing folder, before the manifest, the checks and the gate.

Every algorithm step, the writer of the checkers' answers and the added steps are stand-ins that record their call; no checker and
no frozen chain is ever run. Everything lives under tmp_path (the fixture of test_gpu_node_guards_orchestrator.py).
"""
import inspect

import pytest

from test_gpu_node_guards_orchestrator import env, KID1, POSE, _row, _log  # noqa: F401

import mousereach.added_steps as added_steps
import mousereach.checker_answers as checker_answers
import mousereach.watcher.orchestrator as orch
from mousereach.watcher.orchestrator import DLCOrchestrator, ProcessingOrchestrator


@pytest.fixture
def node(env, monkeypatch):
    """a node whose analysis steps are stand-ins, ready to run its local pipeline to the gate"""
    import mousereach.segmentation.core.batch as segb
    import mousereach.reach.core.batch as reachb
    import mousereach.outcomes.core.batch as outb
    import mousereach.assignment.run as assign
    import mousereach.pipeline.manifest as manifest
    import mousereach.watcher.review_gate as rg

    pose = env.dlc_queue / f"{KID1}{POSE}.h5"
    pose.write_bytes(b"this node's pose")
    mp4 = env.dlc_queue / f"{KID1}.mp4"
    mp4.write_bytes(b"this node's video")
    calls = []

    def seg(dlc_path):
        (env.processing / f"{KID1}_segments.json").write_text("{}", encoding="utf-8")
        calls.append("segmentation")
        return {"success": True, "n_boundaries": 21}
    monkeypatch.setattr(segb, "process_single", seg)
    monkeypatch.setattr(reachb, "process_single", lambda *a: calls.append("reach") or {"total_reaches": 1})
    monkeypatch.setattr(outb, "process_single", lambda *a: calls.append("outcome") or {"n_segments": 20})
    monkeypatch.setattr(assign, "assign_reaches_for_video", lambda *a: calls.append("assignment") or {})
    monkeypatch.setattr(manifest, "create_processing_manifest", lambda **k: calls.append("manifest") or {})

    def checkers(folder, video_id):
        calls.append(("checker_answers", folder, video_id))
        return {"said": "checkers said", "could_not_run": None}
    monkeypatch.setattr(checker_answers, "ordered_for", lambda *a: False)
    monkeypatch.setattr(checker_answers, "run_step_status", checkers)

    def steps(folder, video_id, **k):
        calls.append(("added_steps", folder, video_id))
        return {"said": "steps said", "could_not_run": None}
    monkeypatch.setattr(added_steps, "already_ran", lambda *a: True)      # no video fetch, no chain
    monkeypatch.setattr(added_steps, "run_step_status", steps)

    monkeypatch.setattr(rg, "run_gate", lambda *a, **k: calls.append("gate") or "held")
    env.o._pose_check_before_segmentation = lambda *a, **k: True
    env.o._retire_claim_after_hold = lambda *a, **k: None
    env.o._run_quality_triage = lambda *a, **k: calls.append("triage") or "auto_approved"
    env.o._hand_score_precheck = lambda *a, **k: True
    env.row = {**_row(env, KID1, "dlc_complete", mp4), "dlc_output_path": str(pose)}
    env.calls = calls
    return env


def _run(env):
    return env.o._run_local_pipeline({"id": KID1, "data": env.row})


def test_the_node_runs_the_checkers_answers_and_the_added_steps_after_assignment(node):
    assert _run(node) is True
    assert node.calls == ["segmentation", "reach", "outcome", "assignment",
                          ("checker_answers", node.processing, KID1), ("added_steps", node.processing, KID1),
                          "manifest", "triage", "gate"]
    assert _log(node, KID1, "checker_answers") == [("completed", "checkers said")]
    assert _log(node, KID1, "added_steps") == [("completed", "steps said")]


def test_steps_that_could_not_run_never_fail_the_video_on_a_node(node, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no chain on this node")
    monkeypatch.setattr(added_steps, "run_step_status", boom)
    assert _run(node) is True
    assert node.calls[-1] == "gate"
    assert [s for s, _ in _log(node, KID1, "added_steps")] == ["failed"]
    assert node.db.get_video(KID1)["state"] != "failed"


def test_the_added_steps_open_pellet_video_fetch_works_without_a_processing_dir(node, monkeypatch):
    """a pose node has no self.processing_dir: the look for the video beside the pose is given the folder"""
    monkeypatch.setattr(added_steps, "already_ran", lambda *a: False)
    monkeypatch.setattr(added_steps, "enabled_for", lambda *a: True)
    monkeypatch.setattr(added_steps, "open_pellets", lambda *a: 1)
    assert _run(node) is True
    assert _log(node, KID1, "added_steps") == [("started", None), ("completed", "steps said")]


def test_a_video_the_quality_check_started_over_never_meets_the_gate(node):
    node.o._run_quality_triage = lambda *a, **k: orch.QC_RESTARTED
    assert _run(node) is True
    assert "gate" not in node.calls


def test_both_roles_call_the_one_method():
    for run in (DLCOrchestrator._run_local_pipeline, ProcessingOrchestrator._run_pipeline):
        assert "self._steps_after_assignment(" in inspect.getsource(run)
    for name in ("_steps_after_assignment", "_checker_answers", "_added_steps", "_video_beside_pose"):
        assert getattr(DLCOrchestrator, name) is getattr(ProcessingOrchestrator, name)

"""The pipeline a graphics-card node runs when it also analyses (DLCOrchestrator._run_local_pipeline) treats a segmentation result the way the processing server's does:
a step that broke is a failed row the watcher retries (never a queue entry), a video the segmenter left to a person goes whole to the re-segmentation queue, and a normal
run asks for the selected segmenter (the tray-chain one) while a video carrying the re-run marker names it.

The segmentation step is replaced by a stand-in that returns a result (or the real step is run with the segmenter call recorded); the review routing is recorded, never
run. Everything lives under tmp_path (the fixture of test_gpu_node_guards_orchestrator.py).
"""
import pytest

from test_gpu_node_guards_orchestrator import env, KID1, POSE, _row  # noqa: F401

import mousereach.watcher.orchestrator as orch
from mousereach.segmentation.core import batch, engine

real_process_single = batch.process_single


@pytest.fixture
def node(env, monkeypatch):
    """a node with a pose and a video of its own, ready to run its local pipeline up to segmentation"""
    pose = env.dlc_queue / f"{KID1}{POSE}.h5"
    pose.write_bytes(b"this node's pose")
    mp4 = env.dlc_queue / f"{KID1}.mp4"
    mp4.write_bytes(b"this node's video")
    env.o._pose_check_before_segmentation = lambda *a, **k: True
    env.o._retire_claim_after_hold = lambda *a, **k: None
    routed = []
    import mousereach.watcher.review_gate as rg
    monkeypatch.setattr(rg, "route_deep_review", lambda vid, folder, reason, **k: routed.append(reason))
    row = _row(env, KID1, "dlc_complete", mp4)
    env.row = {**row, "dlc_output_path": str(pose)}
    env.routed = routed
    env.pose = pose
    return env


def _run(env):
    return env.o._run_local_pipeline({"id": KID1, "data": env.row})


def test_a_step_that_broke_is_a_failed_row_and_reaches_no_queue(node, monkeypatch):
    import mousereach.segmentation.core.batch as segb
    monkeypatch.setattr(segb, "process_single", lambda *a, **k: {"success": False, "error": "the worker ran out of time", "error_kind": "infrastructure"})
    assert _run(node) is False
    assert node.routed == []
    row = node.db.get_video(KID1)
    assert row["state"] == "failed" and "could not run" in row["error_message"]


def test_a_video_the_segmenter_left_to_a_person_goes_whole_to_the_resegmentation_queue(node, monkeypatch):
    import mousereach.segmentation.core.batch as segb
    monkeypatch.setattr(segb, "process_single", lambda *a, **k: {"success": False, "error": "the segmenter left it to a person: boundary 7", "error_kind": "to_a_person"})
    assert _run(node) is True
    assert len(node.routed) == 1 and node.routed[0].startswith("segmentation_failed: ")
    assert node.db.get_video(KID1)["state"] != "failed"


@pytest.fixture
def real_step(node, monkeypatch):
    """the real segmentation step; the segmenter call is recorded and ends as a broken step, so nothing after it runs"""
    import mousereach.segmentation.core.batch as segb
    monkeypatch.setattr(segb, "process_single", real_process_single)
    seen = []

    def run_segmenter(dlc_path, video_path=None, progress=None, use_precomputed=True, algorithm=None):
        seen.append(algorithm)
        raise engine.SegmenterUnavailable("stopped by the test")
    monkeypatch.setattr(engine, "run_segmenter", run_segmenter)
    monkeypatch.delenv("MOUSEREACH_SEGMENTER", raising=False)
    monkeypatch.setattr(engine, "settings", lambda: {})
    node.seen = seen
    return node


def test_a_normal_run_on_a_node_asks_for_the_selected_segmenter(real_step):
    assert _run(real_step) is False
    assert real_step.seen == [None]                                   # no algorithm named: the selected one, the tray-chain segmenter unless a setting says otherwise
    assert real_step.db.get_video(KID1)["state"] == "failed" and real_step.routed == []


def test_a_node_names_the_tray_chain_segmenter_for_a_video_that_carries_the_rerun_marker(real_step):
    (real_step.processing / ("%s%s" % (KID1, batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")
    assert _run(real_step) is False
    assert real_step.seen == ["tray_chain"]

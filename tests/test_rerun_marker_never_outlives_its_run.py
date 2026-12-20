"""The re-run marker never leaves Processing with its video, and no exit path leaves one behind except while the run is still to be retried.

A marker was left behind in four ways: the segmenter placing fewer than two cuts returned before the marker was dealt with, so it travelled into the re-segmentation queue's
bundle and, after a person's work, into Analyzed; an ordinary review return carried a marker found in a bundle back into Processing, where it sent the next ordinary run
of the video through a re-run's rules; a marker left in Processing from an earlier attempt blocked a second take-back (an unlisted file name counts as a person's file, and a return
never replaces a person's file); and the paths that end a run without a cut of the segmenter (a tray that is not cut, a person's cuts, ground truth) are only right if they say so.

Built under tmp_path with invented ids; both segmenters are stood in (a real video is never read), and nothing here touches a live folder or database.
"""
import json

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine
from mousereach.pipeline import fsutil
from mousereach.watcher import rerun_from_segmentation as rr

from test_tray_chain_segmenter_is_the_default import both, _no_settings_no_index, _marker  # noqa: F401  (fixtures and helpers)
from test_rerun_keeps_its_trial_cuts import trial_rig, _declaration_is_not_read, RIG_VID, rig  # noqa: F401  (the watcher's pipeline with the real segmentation step)
from test_run_all_steps_runs_the_watcher import env, V  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, _row, _files  # noqa: F401


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


# ---------------------------------------------------------------- the segmenter places fewer than two cuts

def test_a_segmenter_that_places_fewer_than_two_cuts_leaves_the_video_to_a_person_and_the_marker_for_its_route(both, monkeypatch):
    marker = _marker(both.dir)
    monkeypatch.setattr(engine, "compute", lambda *a, **k: make_result(n_presented=0, fewer=True))
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_TO_A_PERSON
    assert marker.exists()                                        # the video is not routed yet: its run is still to end (or to be retried)


def test_that_video_goes_to_the_resegmentation_queue_without_the_marker_and_the_marker_is_gone_from_processing(trial_rig, monkeypatch):
    import mousereach.watcher.review_gate as rg
    from mousereach.watcher.review_routing import move_video_bundle
    t = trial_rig
    deep = t.folder.parent / "deep_review"
    routed = []

    def route(video_id, processing_dir, reason, db=None, extra_sources=None, **k):
        routed.append(reason)
        return move_video_bundle(video_id, processing_dir, deep, reason, extra_sources=extra_sources)
    monkeypatch.setattr(rg, "route_deep_review", route)
    monkeypatch.setattr(engine, "compute", lambda *a, **k: make_result(stem=RIG_VID, n_presented=0, fewer=True))
    t.go()
    assert len(routed) == 1 and "segmenter left it to a person" in routed[0]
    assert not t.marker.exists()
    assert not (deep / RIG_VID / t.marker.name).exists()
    assert (deep / RIG_VID / ("%s.mp4" % RIG_VID)).is_file()


# ---------------------------------------------------------------- a marker is never carried back out of a bundle by an ordinary return

def test_an_ordinary_review_return_does_not_carry_a_marker_found_in_the_bundle_back_into_processing(queues, monkeypatch):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = triage_bundle(env)
    (b / ("%s%s" % (V, fsutil.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")        # a bundle made before this was fixed can hold one
    _row(env, V, "triage")
    res = run_one_video(V)
    assert res.get("done") is True and not b.exists(), res
    proc = env["roots"]["PROCESSING"]
    assert not (proc / ("%s%s" % (V, fsutil.RERUN_MARKER_SUFFIX))).exists()


# ---------------------------------------------------------------- a stale marker in Processing does not block a new take-back

def test_a_marker_left_in_processing_by_an_earlier_attempt_does_not_block_a_new_take_back_and_is_replaced(queues, monkeypatch):
    env = queues
    proc = env["roots"]["PROCESSING"]
    stale = proc / ("%s%s" % (V, rr.MARKER_SUFFIX))
    stale.write_text(json.dumps({"requested_by": "an earlier attempt", batch.RERUN_CUTS_WRITTEN_KEY: "2000-01-01T00:00:00"}), encoding="utf-8")
    seen = {}
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO

    def _pipeline(self, work):
        seen["marker"] = json.loads(stale.read_text(encoding="utf-8"))
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    b = triage_bundle(env)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert [o["did"] for o in out] == ["taken back and run by hand"], out
    assert not b.exists()
    assert "an earlier attempt" not in json.dumps(seen["marker"])             # the new take-back's marker, not the stale one
    assert batch.RERUN_CUTS_WRITTEN_KEY not in seen["marker"] and seen["marker"].get("requested_at")


# ---------------------------------------------------------------- the other ways a run ends or goes on

def test_a_tray_that_is_not_cut_ends_the_marker(tmp_path, monkeypatch):
    from segswitch_support import write_pose, write_video
    monkeypatch.setattr(engine, "settings", lambda: {})
    stem = "20990101_ABC9901_E1"                                   # an Easy tray: never segmented
    pose = write_pose(tmp_path, stem=stem)
    write_video(tmp_path, stem=stem)
    marker = tmp_path / ("%s%s" % (stem, batch.RERUN_MARKER_SUFFIX))
    marker.write_text("{}", encoding="utf-8")
    out = batch.process_single(pose)
    assert out["success"] is True and not marker.exists()


def test_cuts_a_person_set_in_the_ground_truth_tool_end_the_marker(both, monkeypatch):
    marker = _marker(both.dir)
    monkeypatch.setattr(batch, "_ground_truth_cuts", lambda output_path, video_id: {"video_name": video_id, "status": "good", "n_boundaries": 21, "interval_cv": 0.0,
                                                                                       "anomalies": [], "output_file": str(output_path), "success": True,
                                                                                       "preserved_human_boundaries": True, "applied_ground_truth_cuts": True})
    out = batch.process_single(both.pose)
    assert out["applied_ground_truth_cuts"] is True and not marker.exists()


def test_a_step_that_broke_keeps_the_marker_for_the_retry(both, monkeypatch):
    marker = _marker(both.dir)

    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the worker ran out of time")
    monkeypatch.setattr(engine, "compute", broken)
    assert batch.process_single(both.pose)["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert marker.exists()


def test_a_marker_is_a_machine_file_never_a_persons(tmp_path):
    from mousereach.watcher.review_routing import is_machine_output, is_person_file
    p = tmp_path / ("%s%s" % (STEM, fsutil.RERUN_MARKER_SUFFIX))
    p.write_text("{}", encoding="utf-8")
    assert is_machine_output(STEM, p.name) and not is_person_file(p, STEM)

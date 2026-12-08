"""The new segmenter (tray-chain, 3.0.0) is a TRIAL. The current one (2.2.4, "multi") is the segmenter everywhere; the trial runs only inside a person-ordered re-run
from segmentation, or where a setting or the environment variable asks for it.

Built under tmp_path with invented ids; both segmenters are stood in (a real video is never read), and nothing here touches a live folder or database.
"""
import json
import sys

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine
from mousereach.segmentation.core.segmenter_robust import SegmentationDiagnostics
from mousereach.pipeline import versions

CUTS = [100 + 1800 * j for j in range(21)]
real_process_single = batch.process_single          # the watcher's rig replaces batch.process_single with a recorder: this is the real one


@pytest.fixture(autouse=True)
def _no_settings_no_index(monkeypatch):
    monkeypatch.delenv("MOUSEREACH_SEGMENTER", raising=False)
    monkeypatch.setattr(engine, "settings", lambda: {})
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _diag(stem):
    return SegmentationDiagnostics(video_name=stem, total_frames=40000, fps=60.0, box_center=0.0, boxl_std=0.0, boxr_std=0.0, reference_quality="good",
                                   sabl_coverage=1.0, sabr_coverage=1.0, satl_coverage=1.0, satr_coverage=1.0, n_primary_candidates=21, n_secondary_candidates=0,
                                   n_fallback_candidates=0, boundaries=[], boundary_methods=[], boundary_confidences=[1.0], anomalies=[], interval_mean=1800.0,
                                   interval_std=0.0, interval_cv=0.0)


@pytest.fixture
def both(tmp_path, monkeypatch):
    """the two segmenters stood in, each recording that it ran; a pose file and a video in tmp_path"""
    from mousereach.segmentation.core import segmenter_multi
    ran = []
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", lambda p: (ran.append("multi"), (CUTS, _diag(STEM)))[1])

    def trial(video_path, pose_path, cfg=None, progress=None):
        ran.append("trial")
        return make_result()
    monkeypatch.setattr(engine, "compute", trial)
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    return type("Both", (), {"ran": ran, "pose": pose, "mp4": mp4, "dir": tmp_path})


def _segments(folder, stem=STEM):
    return json.loads((folder / ("%s_segments.json" % stem)).read_text(encoding="utf-8"))


def _marker(folder, stem=STEM):
    p = folder / ("%s%s" % (stem, batch.RERUN_MARKER_SUFFIX))
    p.write_text("{}", encoding="utf-8")
    return p


# ---------------------------------------------------------------- the current segmenter is the default everywhere

def test_the_default_segmenter_is_the_current_one_and_the_tool_declares_2_2_4(monkeypatch):
    assert engine.selected_algorithm() == "multi" and engine.segmenter_version() == "2.2.4"
    assert versions.code_stamped_versions()["segmenter"] == "2.2.4"
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")                 # even where the trial is selected the tool's own declared version is the current one
    assert engine.selected_algorithm() == "tray_chain"
    assert versions.code_stamped_versions()["segmenter"] == "2.2.4"


def test_a_normal_by_hand_run_cuts_with_the_current_segmenter(both):
    out = batch.process_single(both.pose)
    assert out["success"] is True and both.ran == ["multi"]
    seg = _segments(both.dir)
    assert seg["segmenter_version"] == "2.2.4" and "segmenter_trial" not in seg and "boundary_decisions" not in seg


def test_the_batch_command_run_by_hand_cuts_with_the_current_segmenter(both, tmp_path):
    out = batch.process_batch(tmp_path, output_dir=tmp_path / "out", verbose=False)
    assert out["total"] == 1 and both.ran == ["multi"]


from test_stager_routes_through_the_watcher import stager, V as STAGER_V  # noqa: E402,F401  (fixture: the review stager with every algorithm a stand-in)


def test_the_stager_asks_for_the_selected_segmenter_which_is_the_current_one(stager, monkeypatch):
    from types import SimpleNamespace
    asked = []
    monkeypatch.setattr(engine, "run_segmenter", lambda h5, mp4=None, **k: asked.append(k) or SimpleNamespace(boundaries=[0, 100, 200], to_a_person=[]))
    s = stager
    s["staging"].stage_video(STAGER_V, connectome_root=s["root"], pending_dir=s["triage"], verbose=False)
    assert asked == [{}]                                           # it names no algorithm: the one selected, the current segmenter unless a setting says otherwise


def test_a_setting_or_the_environment_variable_can_select_the_trial(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")
    assert batch.process_single(both.pose)["success"] is True
    assert both.ran == ["trial"] and _segments(both.dir)["segmenter_version"] == "3.0.0"
    monkeypatch.delenv("MOUSEREACH_SEGMENTER")
    monkeypatch.setattr(engine, "settings", lambda: {"algorithm": "tray_chain"})
    both.ran.clear()
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["trial"]


# ---------------------------------------------------------------- the re-run route uses the trial, and the next run does not

def test_the_rerun_marker_selects_the_trial_for_that_video_only(both, monkeypatch):
    marker = _marker(both.dir)
    out = batch.process_single(both.pose)
    assert out["success"] is True and both.ran == ["trial"]
    assert marker.exists()                                         # it stays until the run has ended (test_rerun_keeps_its_trial_cuts.py)
    other = write_pose(both.dir, stem="20990101_ABC9902_P1")       # another video of the same folder carries no marker: an ordinary run
    write_video(both.dir, stem="20990101_ABC9902_P1")
    out = batch.process_single(other)
    assert out["success"] is True and both.ran == ["trial", "multi"]
    assert _segments(both.dir, "20990101_ABC9902_P1")["segmenter_version"] == "2.2.4"
    assert _segments(both.dir)["segmenter_version"] == "3.0.0"     # and the first video's trial cuts were not touched by it


def test_the_marker_overrides_a_setting_that_names_the_current_segmenter(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    _marker(both.dir)
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["trial"]


def test_a_broken_trial_keeps_the_marker_so_the_retry_is_the_trial_again(both, monkeypatch):
    marker = _marker(both.dir)

    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the worker ran out of time")
    monkeypatch.setattr(engine, "compute", broken)
    out = batch.process_single(both.pose)
    assert out["error_kind"] == batch.ERROR_INFRASTRUCTURE and marker.exists() and both.ran == []


def test_a_trial_cut_is_labelled_in_its_segments_file(both):
    _marker(both.dir)
    batch.process_single(both.pose)
    seg = _segments(both.dir)
    assert seg["segmenter_version"] == "3.0.0" and seg["segmenter_algorithm"].startswith("tray_chain")
    assert seg["segmenter_trial"] is True and seg["boundary_decisions"]


def test_a_trial_cut_is_labelled_in_the_manifest_and_a_normal_one_is_not(both, monkeypatch, tmp_path):
    from mousereach.pipeline import manifest
    monkeypatch.setattr(manifest, "extract_dlc_model_info", lambda p: {"dlc_scorer": "X"})
    import mousereach.pipeline.version_index as vi
    monkeypatch.setattr(vi, "VersionIndex", lambda *a, **k: type("V", (), {"upsert_from_manifest": lambda *a, **k: None})())
    marker = _marker(both.dir)
    batch.process_single(both.pose)
    man = manifest.create_processing_manifest(STEM, both.dir, dlc_path=both.pose)
    assert man["pipeline_versions"]["segmenter"] == "3.0.0"
    assert man["segmenter_trial"] is True and man["segmenter_algorithm"].startswith("tray_chain")
    marker.unlink()                                                 # the run has ended; the video's trial cuts are replaced by an ordinary run's
    (both.dir / ("%s_segments.json" % STEM)).unlink()
    batch.process_single(both.pose)                                 # the next run is an ordinary one
    man = manifest.create_processing_manifest(STEM, both.dir, dlc_path=both.pose)
    assert man["pipeline_versions"]["segmenter"] == "2.2.4"
    assert "segmenter_trial" not in man and "segmenter_algorithm" not in man


def test_a_persons_cuts_are_not_cut_again_and_the_marker_goes(both):
    marker = _marker(both.dir)
    (both.dir / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 2000, 3900], "boundary_source": "human"}), encoding="utf-8")
    assert batch.process_single(both.pose)["preserved_human_boundaries"] is True
    assert both.ran == [] and not marker.exists()


# ---------------------------------------------------------------- the watcher's pipeline: the same two answers

from test_filed_rerun_skips_checks import VID as RIG_VID, rig  # noqa: E402,F401  (fixture: the watcher's pipeline with every step a recorder)


@pytest.fixture
def asked(rig, monkeypatch):
    """the watcher's pipeline with the REAL segmentation step, whose segmenter call is recorded (and ends as a broken step, so nothing after it runs)"""
    import mousereach.segmentation.core.batch as segb
    monkeypatch.setattr(segb, "process_single", real_process_single)
    seen = []

    def run_segmenter(dlc_path, video_path=None, progress=None, use_precomputed=True, algorithm=None):
        seen.append(algorithm)
        raise engine.SegmenterUnavailable("stopped by the test")
    monkeypatch.setattr(engine, "run_segmenter", run_segmenter)
    return seen


def test_a_normal_watcher_run_asks_for_the_current_segmenter(rig, asked):
    rig.run(None)
    assert asked == [None]                                        # no algorithm named: the selected one, which is the current segmenter


def test_the_watcher_runs_the_trial_for_a_video_that_carries_the_rerun_marker(rig, asked):
    (rig.folder / ("%s%s" % (RIG_VID, batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")
    rig.run(None)
    assert asked == ["tray_chain"]


def test_a_normal_run_does_not_need_the_video_before_segmentation(rig, asked, monkeypatch):
    from mousereach.watcher import orchestrator as o
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: None)
    rig.run(None)
    assert asked == [None]                                        # the current segmenter reads the pose only: nothing was parked for a missing video
    assert rig.orch.db.get_video(RIG_VID)["state"] != "unresolvable"


def test_the_trial_run_with_no_video_on_the_node_is_unresolvable_before_segmentation(rig, asked, monkeypatch):
    from mousereach.watcher import orchestrator as o
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    (rig.folder / ("%s%s" % (RIG_VID, batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: None)
    rig.run(None)
    assert asked == [] and rig.orch.db.get_video(RIG_VID)["state"] == "unresolvable"


# ---------------------------------------------------------------- nothing else reaches the trial

def test_the_tool_cannot_declare_the_trial_version(monkeypatch):
    assert not hasattr(versions, "declare_segmenter_version")
    assert not hasattr(engine, "COMPATIBLE_SEGMENTER_VERSIONS")
    from mousereach.watcher import cli
    monkeypatch.setattr(sys, "argv", ["mousereach-version-check", "--declare-segmenter"])
    with pytest.raises(SystemExit) as e:
        cli.main_version_check()
    assert e.value.code == 2                                       # an option the command does not list stops it before it does anything


def test_the_worker_and_the_precomputed_records_are_reached_only_through_the_trial(both, monkeypatch, tmp_path):
    # the current segmenter never looks at the precomputed folder or starts a worker
    from mousereach.segmentation.core import records
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(tmp_path / "records")})
    monkeypatch.setattr(records, "lookup", lambda *a, **k: pytest.fail("a precomputed record was looked up for the current segmenter"))
    monkeypatch.setattr(engine, "run_in_worker", lambda *a, **k: pytest.fail("the worker was started for the current segmenter"))
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["multi"]

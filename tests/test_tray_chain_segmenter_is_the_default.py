"""The tray-chain segmenter (3.0.0) is the tool's segmenter: every video the pipeline processes is cut by it, with no marker and no setting, and its version is the
one the tool declares. The previous segmenter (2.2.4, "multi") is kept in the code and runs only where a setting or the environment variable names it.

Segments files of earlier runs are still read: one that carries ``segmenter_trial: true`` (written while the tray-chain segmenter ran on ordered re-runs only) is a
cut of this same segmenter; one of version 2.2.x is a cut of the previous segmenter.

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
    """the two segmenters stood in, each recording that it ran ("tray_chain": the tool's segmenter, "multi": the previous one); a pose file and a video in tmp_path"""
    from mousereach.segmentation.core import segmenter_multi
    ran = []
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", lambda p: (ran.append("multi"), (CUTS, _diag(STEM)))[1])

    def tray_chain(video_path, pose_path, cfg=None, progress=None):
        ran.append("tray_chain")
        return make_result()
    monkeypatch.setattr(engine, "compute", tray_chain)
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    return type("Both", (), {"ran": ran, "pose": pose, "mp4": mp4, "dir": tmp_path})


def _segments(folder, stem=STEM):
    return json.loads((folder / ("%s_segments.json" % stem)).read_text(encoding="utf-8"))


def _marker(folder, stem=STEM):
    p = folder / ("%s%s" % (stem, batch.RERUN_MARKER_SUFFIX))
    p.write_text("{}", encoding="utf-8")
    return p


# ---------------------------------------------------------------- the tray-chain segmenter is the default everywhere, and the declared version

def test_the_default_segmenter_is_the_tray_chain_one_and_the_tool_declares_3_0_0(monkeypatch):
    assert engine.DEFAULT_ALGORITHM == "tray_chain"
    assert engine.selected_algorithm() == "tray_chain" and engine.segmenter_version() == "3.0.0"
    assert versions.code_stamped_versions()["segmenter"] == "3.0.0"
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")                      # where one machine goes back to the previous segmenter, the tool's declared version stays
    assert engine.selected_algorithm() == "multi" and engine.segmenter_version() == "2.2.4"
    assert versions.code_stamped_versions()["segmenter"] == "3.0.0"


def test_a_normal_by_hand_run_cuts_with_the_tray_chain_segmenter_and_needs_no_marker(both):
    out = batch.process_single(both.pose)
    assert out["success"] is True and both.ran == ["tray_chain"]
    assert not (both.dir / ("%s%s" % (STEM, batch.RERUN_MARKER_SUFFIX))).exists()
    seg = _segments(both.dir)
    assert seg["segmenter_version"] == "3.0.0" and seg["segmenter_algorithm"].startswith("tray_chain") and seg["boundary_decisions"]


def test_the_batch_command_run_by_hand_cuts_with_the_tray_chain_segmenter(both, tmp_path):
    out = batch.process_batch(tmp_path, output_dir=tmp_path / "out", verbose=False)
    assert out["total"] == 1 and both.ran == ["tray_chain"]


from test_stager_routes_through_the_watcher import stager, V as STAGER_V  # noqa: E402,F401  (fixture: the review stager with every algorithm a stand-in)


def test_the_stager_asks_for_the_selected_segmenter(stager, monkeypatch):
    from types import SimpleNamespace
    asked = []
    monkeypatch.setattr(engine, "run_segmenter", lambda h5, mp4=None, **k: asked.append(k) or SimpleNamespace(boundaries=[0, 100, 200], to_a_person=[]))
    s = stager
    s["staging"].stage_video(STAGER_V, connectome_root=s["root"], pending_dir=s["triage"], verbose=False)
    assert asked == [{}]                                           # it names no algorithm: the one selected, the tray-chain segmenter unless a setting says otherwise


def test_the_previous_segmenter_is_reached_only_by_a_setting_or_the_environment_variable(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    assert batch.process_single(both.pose)["success"] is True
    seg = _segments(both.dir)
    assert both.ran == ["multi"] and seg["segmenter_version"] == "2.2.4" and "boundary_decisions" not in seg
    monkeypatch.delenv("MOUSEREACH_SEGMENTER")
    monkeypatch.setattr(engine, "settings", lambda: {"algorithm": "multi"})
    both.ran.clear()
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["multi"]
    monkeypatch.setattr(engine, "settings", lambda: {})             # the setting gone: the tool's segmenter again
    both.ran.clear()
    (both.dir / ("%s_segments.json" % STEM)).unlink()
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["tray_chain"]


def test_the_previous_segmenters_code_is_still_in_the_tool():
    from mousereach.segmentation.core import segmenter_multi
    assert segmenter_multi.SEGMENTER_VERSION == "2.2.4" and callable(segmenter_multi.segment_video_multi)
    assert engine.ALGORITHMS == ("tray_chain", "multi") and engine.segmenter_version("multi") == "2.2.4"


# ---------------------------------------------------------------- an ordered re-run is the same segmenter, whatever a setting says

def test_a_video_with_the_rerun_marker_and_one_without_are_cut_by_the_same_segmenter(both, monkeypatch):
    marker = _marker(both.dir)
    out = batch.process_single(both.pose)
    assert out["success"] is True and both.ran == ["tray_chain"]
    assert marker.exists()                                         # it stays until the run has ended (test_rerun_keeps_its_trial_cuts.py)
    other = write_pose(both.dir, stem="20990101_ABC9902_P1")       # another video of the same folder carries no marker: an ordinary run
    write_video(both.dir, stem="20990101_ABC9902_P1")
    out = batch.process_single(other)
    assert out["success"] is True and both.ran == ["tray_chain", "tray_chain"]
    assert _segments(both.dir, "20990101_ABC9902_P1")["segmenter_version"] == "3.0.0"
    assert _segments(both.dir)["segmenter_version"] == "3.0.0"


def test_the_marker_overrides_a_setting_that_names_the_previous_segmenter(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    _marker(both.dir)
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["tray_chain"]


def test_a_broken_segmenter_keeps_the_marker_so_the_retry_cuts_again(both, monkeypatch):
    marker = _marker(both.dir)

    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the worker ran out of time")
    monkeypatch.setattr(engine, "compute", broken)
    out = batch.process_single(both.pose)
    assert out["error_kind"] == batch.ERROR_INFRASTRUCTURE and marker.exists() and both.ran == []


# ---------------------------------------------------------------- what a segments file says, and how earlier files are read

def test_a_new_cut_names_its_version_and_algorithm_and_is_not_called_a_trial(both):
    batch.process_single(both.pose)
    seg = _segments(both.dir)
    assert seg["segmenter_version"] == "3.0.0" and seg["segmenter_algorithm"].startswith("tray_chain")
    assert "segmenter_trial" not in seg and seg["boundary_decisions"]
    assert engine.is_tray_chain_cut(seg)


@pytest.mark.parametrize("doc, is_it", [
    ({"segmenter_trial": True, "segmenter_version": "3.0.0", "segmenter_algorithm": "tray_chain_v57a"}, True),     # written while it ran on ordered re-runs only
    ({"segmenter_trial": True, "segmenter_version": "3.0.0"}, True),
    ({"segmenter_version": "3.0.0", "segmenter_algorithm": "tray_chain_v57a"}, True),                              # written now
    ({"segmenter_version": "2.2.4", "segmenter_algorithm": "multi_proposer"}, False),                              # the previous segmenter's cut
    ({"segmenter_version": "2.2.3"}, False),
    ({"segmenter_trial": False, "segmenter_version": "2.2.4"}, False),
    (None, False), ([1, 2], False),
])
def test_a_file_marked_as_a_trial_cut_reads_as_this_segmenters_cut_and_a_2_2_x_file_as_the_previous_ones(doc, is_it):
    assert engine.is_tray_chain_cut(doc) is is_it


@pytest.mark.parametrize("have", ["3.0.0", "2.2.4", "2.2.3"])
def test_cuts_of_either_segmenter_stay_acceptable_once_3_0_0_is_declared(have):
    """the floor did not rise with the declared version: an existing 2.2.x cut is not a reason to cut a video again"""
    declared = {"versions": {"segmenter": "3.0.0"}}
    assert versions.version_acceptable(declared, "segmenter", have)
    assert versions.floor_of(declared, "segmenter") == "2.2.3"


def test_the_manifest_names_the_segmenter_that_cut_the_video(both, monkeypatch, tmp_path):
    from mousereach.pipeline import manifest
    monkeypatch.setattr(manifest, "extract_dlc_model_info", lambda p: {"dlc_scorer": "X"})
    import mousereach.pipeline.version_index as vi
    monkeypatch.setattr(vi, "VersionIndex", lambda *a, **k: type("V", (), {"upsert_from_manifest": lambda *a, **k: None})())
    batch.process_single(both.pose)
    man = manifest.create_processing_manifest(STEM, both.dir, dlc_path=both.pose)
    assert man["pipeline_versions"]["segmenter"] == "3.0.0"
    assert man["segmenter_algorithm"].startswith("tray_chain") and "segmenter_trial" not in man
    seg_path = both.dir / ("%s_segments.json" % STEM)               # a file of an ordered re-run before the change: its key is carried as it stands
    seg = _segments(both.dir)
    seg["segmenter_trial"] = True
    seg_path.write_text(json.dumps(seg), encoding="utf-8")
    man = manifest.create_processing_manifest(STEM, both.dir, dlc_path=both.pose)
    assert man["segmenter_trial"] is True and man["pipeline_versions"]["segmenter"] == "3.0.0"
    seg_path.unlink()                                               # the previous segmenter, by its setting
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    batch.process_single(both.pose)
    man = manifest.create_processing_manifest(STEM, both.dir, dlc_path=both.pose)
    assert man["pipeline_versions"]["segmenter"] == "2.2.4" and "segmenter_trial" not in man


def test_a_persons_cuts_are_not_cut_again_and_the_marker_goes(both):
    marker = _marker(both.dir)
    (both.dir / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 2000, 3900], "boundary_source": "human"}), encoding="utf-8")
    assert batch.process_single(both.pose)["preserved_human_boundaries"] is True
    assert both.ran == [] and not marker.exists()


def test_a_persons_cuts_are_not_cut_again_on_an_ordinary_run_either(both):
    (both.dir / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 2000, 3900], "boundary_source": "human"}), encoding="utf-8")
    assert batch.process_single(both.pose)["preserved_human_boundaries"] is True and both.ran == []


# ---------------------------------------------------------------- the watcher's pipeline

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


def test_a_normal_watcher_run_asks_for_the_selected_segmenter_which_is_the_tray_chain_one(rig, asked):
    rig.run(None)
    assert asked == [None] and engine.selected_algorithm() == "tray_chain"   # no algorithm named: the selected one


def test_the_watcher_names_the_tray_chain_segmenter_for_a_video_that_carries_the_rerun_marker(rig, asked):
    (rig.folder / ("%s%s" % (RIG_VID, batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")
    rig.run(None)
    assert asked == ["tray_chain"]


def test_a_normal_run_with_no_video_on_the_node_is_unresolvable_before_segmentation(rig, asked, monkeypatch):
    """the segmenter reads the video: a normal run without it is parked as a file that is not here, never a failed step or a question for a person"""
    from mousereach.watcher import orchestrator as o
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: None)
    rig.run(None)
    assert asked == [] and rig.orch.db.get_video(RIG_VID)["state"] == "unresolvable"


def test_a_run_of_the_previous_segmenter_does_not_need_the_video_before_segmentation(rig, asked, monkeypatch):
    from mousereach.watcher import orchestrator as o
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: None)
    rig.run(None)
    assert asked == [None]                                        # the previous segmenter reads the pose only: nothing was parked for a missing video
    assert rig.orch.db.get_video(RIG_VID)["state"] != "unresolvable"


# ---------------------------------------------------------------- the declared version is the code's, not a command's

def test_no_command_declares_a_segmenter_version(monkeypatch):
    assert not hasattr(versions, "declare_segmenter_version")
    assert not hasattr(engine, "COMPATIBLE_SEGMENTER_VERSIONS")
    from mousereach.watcher import cli
    monkeypatch.setattr(sys, "argv", ["mousereach-version-check", "--declare-segmenter"])
    with pytest.raises(SystemExit) as e:
        cli.main_version_check()
    assert e.value.code == 2                                       # an option the command does not list stops it before it does anything


def test_the_worker_and_the_precomputed_records_are_not_reached_by_the_previous_segmenter(both, monkeypatch, tmp_path):
    from mousereach.segmentation.core import records
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(tmp_path / "records")})
    monkeypatch.setattr(records, "lookup", lambda *a, **k: pytest.fail("a precomputed record was looked up for the previous segmenter"))
    monkeypatch.setattr(engine, "run_in_worker", lambda *a, **k: pytest.fail("the worker was started for the previous segmenter"))
    assert batch.process_single(both.pose)["success"] is True and both.ran == ["multi"]

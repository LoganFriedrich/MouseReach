"""A video a person ordered re-run from segmentation keeps the cuts of that run for the rest of it, and its re-run marker stays until the run has ended.

The marker marks a person's order. (1) Cuts of the run that are already written -- the tray-chain segmenter's (engine.is_tray_chain_cut), at or above the segmenter's
number, with the marker saying they are written -- are kept on any later pass of the step: a retry, a restart, a restored hold, like any acceptable existing
segmentation. (2) The marker stays with the video until the run has reached its end state: filed, or back in a review queue (the re-segmentation queue included). It
never goes into the queue's bundle or into the filed folder. Where a setting names the previous segmenter, it never cuts over the tray-chain segmenter's cuts.
(The file's name and the word "tray_chain" in a few internal names date from when the tray-chain segmenter ran on ordered re-runs only.)

Built under tmp_path with invented ids; both segmenters are stood in (a real video is never read), and nothing here touches a live folder or database.
"""
import json

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine
from mousereach.pipeline import fsutil

from test_tray_chain_segmenter_is_the_default import both, _no_settings_no_index, _marker, _segments, real_process_single  # noqa: F401  (fixtures and helpers)
from test_filed_rerun_skips_checks import VID as RIG_VID, rig  # noqa: F401  (fixture: the watcher's pipeline with every step a recorder)


@pytest.fixture(autouse=True)
def _declaration_is_not_read(monkeypatch):
    """the declared minimum versions come from the lab's declaration file: never read here (the floor then is the tool's own default, 2.2.3)"""
    monkeypatch.setattr(batch, "_declared_versions", lambda: {})


def _seg_bytes(folder, stem=STEM):
    return (folder / ("%s_segments.json" % stem)).read_bytes()


def _marker_doc(folder, stem=STEM):
    return json.loads((folder / ("%s%s" % (stem, batch.RERUN_MARKER_SUFFIX))).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the step itself

def test_the_marker_stays_after_the_segmenter_has_cut_and_says_the_cuts_are_written(both):
    marker = _marker(both.dir)
    assert batch.process_single(both.pose)["success"] is True
    assert both.ran == ["tray_chain"] and marker.exists()
    assert batch.RERUN_CUTS_WRITTEN_KEY in _marker_doc(both.dir)


def test_a_later_pass_of_the_same_run_keeps_the_cuts_and_nothing_cuts_again(both):
    _marker(both.dir)
    batch.process_single(both.pose)
    before = _seg_bytes(both.dir)
    for _ in range(2):                                             # a retry, and a retry of that
        out = batch.process_single(both.pose)
        assert out["success"] is True and out["status"] in ("good", "warning")
    assert both.ran == ["tray_chain"]                                   # not cut again by anything
    assert _seg_bytes(both.dir) == before
    seg = _segments(both.dir)
    assert seg["segmenter_version"] == "3.0.0" and engine.is_tray_chain_cut(seg) and "segmenter_trial" not in seg


def test_the_previous_segmenter_never_cuts_over_tray_chain_cuts_even_when_the_marker_is_gone(both, monkeypatch):
    marker = _marker(both.dir)
    batch.process_single(both.pose)
    marker.unlink()                                                # a route took it, then was refused, or a person removed it
    before = _seg_bytes(both.dir)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")           # this machine was set back to the previous segmenter
    out = batch.process_single(both.pose)
    assert out["success"] is True and both.ran == ["tray_chain"] and _seg_bytes(both.dir) == before        # the previous segmenter did not cut over them


def test_the_previous_segmenter_keeps_cuts_that_carry_the_key_of_the_earlier_ordered_reruns(both, monkeypatch):
    batch.process_single(both.pose)
    path = both.dir / ("%s_segments.json" % STEM)
    seg = _segments(both.dir)
    seg["segmenter_trial"] = True                                  # as a file written before the tray-chain segmenter became the default
    seg.pop("segmenter_algorithm")
    path.write_text(json.dumps(seg), encoding="utf-8")
    before = _seg_bytes(both.dir)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    assert batch.process_single(both.pose)["success"] is True
    assert both.ran == ["tray_chain"] and _seg_bytes(both.dir) == before


def test_on_an_ordinary_run_a_video_with_no_marker_is_cut_whenever_the_step_is_asked_to_run(both, monkeypatch):
    marker = _marker(both.dir)
    batch.process_single(both.pose)
    marker.unlink()
    batch.process_single(both.pose)                                # no marker: an ordinary run of the step, which cuts as a step always did
    assert both.ran == ["tray_chain", "tray_chain"]


def test_a_marker_that_says_its_cuts_are_written_keeps_them_on_every_later_pass(both, monkeypatch):
    _marker(both.dir)
    batch.process_single(both.pose)
    batch.process_single(both.pose)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")           # whatever a setting names meanwhile
    batch.process_single(both.pose)
    assert both.ran == ["tray_chain"]


def test_the_kept_cuts_give_the_verdict_the_first_pass_gave(both, monkeypatch):
    monkeypatch.setattr(engine, "compute", lambda *a, **k: (both.ran.append("tray_chain"), make_result(undecided=(7,)))[1])
    _marker(both.dir)
    first = batch.process_single(both.pose)
    assert first["success"] is False and first["error_kind"] == batch.ERROR_TO_A_PERSON
    before = _seg_bytes(both.dir)
    again = batch.process_single(both.pose)
    assert again["success"] is False and again["error_kind"] == batch.ERROR_TO_A_PERSON      # undecided cuts never flow on as a success
    assert again["to_a_person"] == first["to_a_person"] and again["error"] == first["error"]
    assert both.ran == ["tray_chain"] and _seg_bytes(both.dir) == before


def test_a_new_person_ordered_rerun_of_a_video_already_cut_cuts_it_again(both):
    _marker(both.dir)
    batch.process_single(both.pose)
    (both.dir / ("%s%s" % (STEM, batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")     # the second take-back writes a fresh marker
    batch.process_single(both.pose)
    assert both.ran == ["tray_chain", "tray_chain"]


def test_cuts_below_the_declared_minimum_are_not_kept(both, monkeypatch):
    marker = _marker(both.dir)
    batch.process_single(both.pose)
    marker.unlink()
    monkeypatch.setattr(batch, "_declared_versions", lambda: {"minimum_versions": {"segmenter": "3.1.0"}})
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    batch.process_single(both.pose)
    assert both.ran == ["tray_chain", "multi"]                          # older than what is accepted is redone, as for any step, by the segmenter of the run


def test_a_persons_cuts_and_an_easy_tray_still_end_the_marker(both, tmp_path):
    marker = _marker(both.dir)
    (both.dir / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 2000, 3900], "boundary_source": "human"}), encoding="utf-8")
    assert batch.process_single(both.pose)["preserved_human_boundaries"] is True
    assert both.ran == [] and not marker.exists()


# ---------------------------------------------------------------- the watcher's pipeline: a retry, a restart, a restored hold

def _what_the_cut_wrote(path):
    """the cut's own record in a segments file (the steps after it add their own keys to the file, e.g. the quality verdict)"""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {k: doc.get(k) for k in ("boundaries", "segmented_at", "segmenter_version", "segmenter_algorithm", "segmenter_trial", "boundary_decisions")}


@pytest.fixture
def trial_rig(rig, monkeypatch):
    """the watcher's pipeline (every step after segmentation a recorder) with the REAL segmentation step and a stand-in tray-chain segmenter, for a video the take-back has set to
    start at segmentation: the row's resume_stage is 'segmentation' and the marker is in the processing folder, as rerun_from_segmentation.take_back leaves them"""
    import mousereach.segmentation.core.batch as segb
    import mousereach.reach.core.batch as reachb
    import mousereach.watcher.orchestrator as o
    monkeypatch.setattr(segb, "process_single", real_process_single)
    pose = write_pose(rig.folder, stem=RIG_VID)
    monkeypatch.setattr(o, "resolve_pose_input", lambda *a, **k: pose)
    import mousereach.pipeline.versions as pv
    monkeypatch.setattr(pv, "get_current_versions", lambda *a, **k: {})            # the declaration file is never read here
    ran = []
    monkeypatch.setattr(engine, "compute", lambda *a, **k: (ran.append("tray_chain"), make_result(stem=RIG_VID))[1])
    from mousereach.segmentation.core import segmenter_multi
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", lambda p: pytest.fail("the previous segmenter cut a video of a re-run"))
    marker = rig.folder / ("%s%s" % (RIG_VID, batch.RERUN_MARKER_SUFFIX))
    marker.write_text(json.dumps({"what": "re-run from the segmentation step, started by a person"}), encoding="utf-8")
    rig.orch.db.force_state(RIG_VID, "processing", reason="take-back", resume_stage="segmentation")
    reach = {"fail": [RuntimeError("reach detection broke")]}

    def reach_step(*a, **k):
        rig.calls.append("reach")
        if reach["fail"]:
            raise reach["fail"].pop(0)
        return {"total_reaches": 0}
    monkeypatch.setattr(reachb, "process_single", reach_step)

    def go(orch=None):
        orch = orch or rig.orch
        orch._run_pipeline({"id": RIG_VID, "data": {"video_id": RIG_VID, "dlc_output_path": str(pose)}})
    return type("TrialRig", (), {"rig": rig, "ran": ran, "marker": marker, "reach": reach, "go": staticmethod(go), "folder": rig.folder,
                                 "seg": staticmethod(lambda: _what_the_cut_wrote(rig.folder / ("%s_segments.json" % RIG_VID)))})


def test_a_failure_at_reach_detection_then_a_retry_keeps_the_cuts_of_the_run(trial_rig):
    t = trial_rig
    with pytest.raises(RuntimeError):
        t.go()
    row = t.rig.orch.db.get_video(RIG_VID)
    assert row["state"] == "failed" and row["resume_stage"] == "segmentation"      # what the watcher's failed-video retry meets
    assert t.ran == ["tray_chain"] and t.marker.exists()
    cuts = t.seg()
    assert cuts["segmenter_version"] == "3.0.0" and cuts["segmenter_algorithm"].startswith("tray_chain")
    t.rig.orch.db.force_state(RIG_VID, "processing", reason="retry")                # the retry
    t.go()
    assert t.ran == ["tray_chain"]                                                       # not cut again by anything
    assert t.seg() == cuts
    assert "reach" in t.rig.calls and "gate" in t.rig.calls                         # the run went on, to the checks
    assert t.marker.exists()                                                        # the run has not ended: it is held for its hand scores in Processing


def test_a_retry_whose_row_no_longer_names_a_resume_point_keeps_the_cuts_of_the_run_too(trial_rig):
    t = trial_rig
    with pytest.raises(RuntimeError):
        t.go()
    cuts = t.seg()
    t.rig.orch.db.force_state(RIG_VID, "processing", reason="a stale-outputs gate or a reset cleared the resume point", resume_stage=None)
    assert t.rig.orch.db.get_video(RIG_VID)["resume_stage"] is None
    t.go()                                                                          # starts at segmentation, as a fresh run does
    assert t.ran == ["tray_chain"] and t.seg() == cuts


def test_a_watcher_that_stopped_mid_run_keeps_the_cuts_of_the_run_when_it_starts_again(trial_rig):
    t = trial_rig
    t.reach["fail"][:] = [KeyboardInterrupt()]                                      # the process is ended while reach detection runs: nothing marks the row failed
    with pytest.raises(KeyboardInterrupt):
        t.go()
    assert t.ran == ["tray_chain"]
    cuts = t.seg()
    import mousereach.watcher.orchestrator as o
    from mousereach.watcher.db import WatcherDB
    restarted = object.__new__(o.ProcessingOrchestrator)                            # a new process: nothing remembered
    restarted.db, restarted.processing_dir, restarted.hostname, restarted._score_waits = t.rig.orch.db, t.folder, "HOST", {}
    restarted._hand_score_precheck = lambda video_id, folder_: (t.rig.calls.append("hand_scores"), True)[1]
    restarted._restore_filed_after_failed_rerun = t.rig.orch._restore_filed_after_failed_rerun
    t.go(restarted)
    assert t.ran == ["tray_chain"] and t.seg() == cuts
    assert "reach" in t.rig.calls and t.marker.exists()


def test_a_hold_restored_after_a_restart_keeps_the_cuts_of_the_run(trial_rig):
    t = trial_rig
    t.reach["fail"].clear()
    t.go()                                                                           # the whole run: held for its hand scores in Processing
    assert t.ran == ["tray_chain"] and "hand_scores" in t.rig.calls
    cuts = t.seg()
    t.rig.orch._score_waits = {RIG_VID: {"restored": True}}                          # what the watcher rebuilds from its list of holds after a restart
    t.rig.calls.clear()
    t.go()
    assert t.ran == ["tray_chain"] and t.seg() == cuts
    assert t.marker.exists()


# ---------------------------------------------------------------- the marker is gone at each end state, and never travels

def _processing_with_marker(tmp_path, stem=STEM):
    proc = tmp_path / "Processing"
    proc.mkdir(parents=True, exist_ok=True)
    for name in (".mp4", "DLC_resnet50_x.h5", "_segments.json", "_reaches.json", "_pellet_outcomes.json", "_features.json", "_processing_manifest.json"):
        (proc / (stem + name)).write_bytes(b"x")
    marker = proc / (stem + batch.RERUN_MARKER_SUFFIX)
    marker.write_text("{}", encoding="utf-8")
    return proc, marker


@pytest.mark.parametrize("queue", ["triage", "deep_review"])
def test_the_marker_is_gone_when_the_video_is_back_in_a_review_queue_and_is_not_in_the_bundle(tmp_path, queue):
    from mousereach.watcher.review_routing import move_video_bundle
    proc, marker = _processing_with_marker(tmp_path)
    bundle, moved = move_video_bundle(STEM, proc, tmp_path / "Review" / queue, "segmentation_failed: the segmenter left it to a person")
    assert not marker.exists()
    assert not (bundle / marker.name).exists() and marker.name not in moved
    assert (bundle / ("%s_segments.json" % STEM)).is_file()                                  # the video's files did go


def test_the_marker_is_gone_when_the_video_turns_out_to_be_in_deep_review_already(tmp_path, monkeypatch):
    from mousereach.config import Paths
    from mousereach.watcher.review_gate import discard_run_outputs
    for name, value in (("NAS_ROOT", tmp_path), ("PROCESSING_ROOT", tmp_path / "proc_root"), ("REVIEW_ROOT", tmp_path / "Review"),
                        ("TRIAGE_REVIEW", tmp_path / "Review" / "triage"), ("DEEP_REVIEW", tmp_path / "Review" / "deep_review")):
        monkeypatch.setattr(Paths, name, value, raising=False)         # nothing of this machine's real folders is touched
    proc, marker = _processing_with_marker(tmp_path)
    deep = tmp_path / "Review" / "deep_review" / STEM
    deep.mkdir(parents=True)
    discard_run_outputs(STEM, proc, deep)                                                    # the run's files are taken out of Processing: its run is over
    assert not marker.exists()


def test_the_marker_is_gone_when_the_video_is_filed_and_is_not_in_the_filed_folder(tmp_path, monkeypatch):
    import mousereach.archive.core as core
    import mousereach.archive.supersede as supersede
    import mousereach.index as index_pkg
    proc, marker = _processing_with_marker(tmp_path)
    dest = tmp_path / "Analyzed" / "CNT01"
    dest.mkdir(parents=True)
    monkeypatch.setattr(core, "get_archive_destination", lambda vid: dest)
    monkeypatch.setattr(supersede, "supersede_video_outputs", lambda *a, **k: {"algo": [], "pose": [], "failed": [], "human_cuts_kept": []})
    monkeypatch.setattr(index_pkg, "PipelineIndex", type("_NoIndex", (), {"load": lambda s: None, "remove_video": lambda s, v: None, "save": lambda s: None}))
    r = core.archive_video(STEM, dry_run=False, verbose=False, skip_ready_check=True, source_dir=proc)
    assert r["success"], r
    assert not marker.exists() and not (dest / marker.name).exists()
    assert (dest / ("%s_features.json" % STEM)).is_file()


def test_a_filing_that_finds_no_files_left_leaves_no_marker_either(tmp_path, monkeypatch):
    import mousereach.archive.core as core
    proc = tmp_path / "Processing"
    proc.mkdir()
    marker = proc / (STEM + batch.RERUN_MARKER_SUFFIX)
    marker.write_text("{}", encoding="utf-8")                                               # an earlier attempt filed the files; the marker was all that was left
    monkeypatch.setattr(core, "get_archive_destination", lambda vid: tmp_path / "Analyzed")
    r = core.archive_video(STEM, dry_run=False, verbose=False, skip_ready_check=True, source_dir=proc)
    assert r["error"] == "No files found in Processing/" and not marker.exists()


def test_a_dry_run_of_the_filing_leaves_the_marker(tmp_path, monkeypatch):
    import mousereach.archive.core as core
    proc, marker = _processing_with_marker(tmp_path)
    monkeypatch.setattr(core, "get_archive_destination", lambda vid: tmp_path / "Analyzed")
    r = core.archive_video(STEM, dry_run=True, verbose=False, skip_ready_check=True, source_dir=proc)
    assert r["success"] and marker.exists() and marker.name not in r["files_moved"]

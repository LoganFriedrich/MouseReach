"""The tray-chain segmenter, the tool's segmenter, behind one seam (segmentation/core/engine.py) for every caller, and what comes out of it.

It is the default (test_tray_chain_segmenter_is_the_default.py); the environment variable names it here all the same. Everything is built under
tmp_path with invented ids; the segmenter itself is replaced by a stub result (a real video is never read), and no live folder or database is touched.
"""
import json
import subprocess
import sys

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine

SCHEMA_KEYS = {"segmenter_version", "needs_human", "candidates", "segmenter_algorithm", "segmented_at", "video_name", "total_frames", "fps", "boundaries",
               "reference_quality", "sa_coverage", "detection", "intervals", "anomalies", "anomaly_details", "anomaly_summary", "boundary_flags", "overall_confidence"}


@pytest.fixture(autouse=True)
def _no_settings_no_index(monkeypatch):
    """no person's or lab's settings file is read, and the pipeline index is never written; the tray-chain segmenter is named by the environment variable"""
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")
    monkeypatch.setattr(engine, "settings", lambda: {})
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _video(tmp_path):
    return write_pose(tmp_path), write_video(tmp_path)


def _segments(tmp_path):
    return json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))


def _stub_segmenter(monkeypatch, result):
    seen = []

    def compute(video_path, pose_path, cfg=None, progress=None):
        seen.append((str(video_path), str(pose_path)))
        return result
    monkeypatch.setattr(engine, "compute", compute)
    return seen


# ---------------------------------------------------------------- a full tray the segmenter decided

def test_a_full_tray_is_cut_stamped_3_0_0_and_keeps_the_schema(tmp_path, monkeypatch):
    pose, mp4 = _video(tmp_path)
    seen = _stub_segmenter(monkeypatch, make_result())
    out = batch.process_single(pose)
    assert out["success"] is True and out["status"] in ("good", "warning") and out["n_boundaries"] == 21
    assert seen == [(str(mp4), str(pose))]                    # the mp4 beside the pose is what the segmenter reads
    seg = _segments(tmp_path)
    assert SCHEMA_KEYS <= set(seg)                            # every key an older reader knows
    assert seg["segmenter_version"] == "3.0.0" and seg["segmenter_algorithm"].startswith("tray_chain") and "segmenter_trial" not in seg
    assert len(seg["boundaries"]) == 21 and seg["boundaries"] == sorted(set(seg["boundaries"]))
    assert seg["needs_human"] == []
    # what the new segmenter knows, under keys of its own: per boundary decided or left to a person, why, the rule, the pellet read
    dec = seg["boundary_decisions"]
    assert len(dec) == 21 and all(d["decided"] for d in dec)
    assert dec[0]["pellet"] == 1 and dec[0]["rule"] == "1_clean_pass" and "tray number" in dec[0]["reason"]
    assert seg["segmenter_detail"]["fewer_presentations"] is False and seg["segmenter_detail"]["n_decided_pellets"] == 20


# ---------------------------------------------------------------- left to a person: the WHOLE video, with its cuts

def test_a_boundary_left_to_a_person_goes_whole_with_the_placed_cuts_marked(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    _stub_segmenter(monkeypatch, make_result(undecided=(7,)))
    out = batch.process_single(pose)
    # not a success of the step, and told apart from a broken step by a fact
    assert out["success"] is False and out["error_kind"] == batch.ERROR_TO_A_PERSON
    assert "boundary" in out["error"] and out["to_a_person"]
    from mousereach.watcher.orchestrator import segmentation_could_not_run
    assert segmentation_could_not_run(out["error"], pose, out) is False        # -> the re-segmentation queue
    seg = _segments(tmp_path)                                                   # the file is written: the cuts it placed are pre-filled
    assert len(seg["boundaries"]) == 21
    marks = {d["frame"]: d for d in seg["boundary_decisions"]}
    doubtful = [f for f, d in marks.items() if not d["decided"]]
    assert doubtful == [100 + 1800 * 7]
    assert seg["needs_human"] and seg["boundary_flags"]
    assert any(v["needs_check"] for v in seg["boundary_flags"].values())
    from mousereach.review.resegmented import doubtful_frames
    assert doubtful_frames(seg) == doubtful


def test_fewer_presentations_than_a_full_tray_goes_whole_without_padding(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    _stub_segmenter(monkeypatch, make_result(n_presented=16, fewer=True))
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_TO_A_PERSON
    assert any("fewer than a full tray" in s for s in out["to_a_person"])
    seg = _segments(tmp_path)
    assert len(seg["boundaries"]) == 17                       # 16 presentations and the closing cut: nothing invented to reach 21
    assert seg["segmenter_detail"]["fewer_presentations"] is True and seg["segmenter_detail"]["pellets_presented"] == 16
    assert all(d["decided"] for d in seg["boundary_decisions"])


def test_nothing_placed_writes_no_file_and_still_goes_to_a_person(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    r = make_result(n_presented=0, fewer=False)
    r.boundaries = []
    _stub_segmenter(monkeypatch, r)
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_TO_A_PERSON
    assert not (tmp_path / ("%s_segments.json" % STEM)).exists()     # the fixer lists a bundle with no segments file and cuts it by hand


# ---------------------------------------------------------------- a broken step fails and retries

def test_a_step_that_broke_is_an_infrastructure_failure_and_never_a_queue_entry(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)

    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the segmenter worker ran past its time limit")
    monkeypatch.setattr(engine, "compute", broken)
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert not (tmp_path / ("%s_segments.json" % STEM)).exists()
    from mousereach.watcher.orchestrator import segmentation_could_not_run
    assert segmentation_could_not_run(out["error"], pose, out) is True          # -> a failed row; the watcher's retry runs it again


def test_a_missing_video_is_infrastructure(tmp_path, monkeypatch):
    pose = write_pose(tmp_path)                                                 # no mp4 beside it
    _stub_segmenter(monkeypatch, make_result())
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE and "video" in out["error"]


def test_an_unreadable_pose_file_is_infrastructure(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    _stub_segmenter(monkeypatch, make_result())
    pose.write_bytes(b"damaged")
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE


def test_the_decision_rests_on_the_fact_not_on_error_text():
    from mousereach.watcher.orchestrator import segmentation_could_not_run
    # an error text that looks like a file fault, but the segmenter ran and left it to a person
    assert segmentation_could_not_run("No such file or directory", None, {"error_kind": "to_a_person"}) is False
    # an error text with no file words, but the step broke
    assert segmentation_could_not_run("weights have the wrong shape", None, {"error_kind": "infrastructure"}) is True


@pytest.mark.parametrize("kind,routed,state", [("to_a_person", True, None), ("infrastructure", False, "failed")])
def test_the_servers_pipeline_hands_the_result_to_that_decision(rig, monkeypatch, kind, routed, state):
    """a video the segmenter left to a person goes whole to the re-segmentation queue; a step that broke is marked failed (the watcher retries it) and reaches no queue"""
    import mousereach.segmentation.core.batch as segb
    import mousereach.watcher.review_gate as rg
    sent = []
    monkeypatch.setattr(segb, "process_single", lambda *a, **k: {"success": False, "error": "the segmenter said so", "error_kind": kind})
    monkeypatch.setattr(rg, "route_deep_review", lambda vid, folder, reason, **k: sent.append(reason))
    calls = rig.run(None)
    assert calls == []                                           # nothing after segmentation ran
    assert bool(sent) is routed and (not sent or sent[0].startswith("segmentation_failed: "))
    if state:
        row = rig.orch.db.get_video(RIG_VID)
        assert row["state"] == state and "could not run" in row["error_message"]


# ---------------------------------------------------------------- the tray-chain segmenter is the default; the previous one needs an explicit setting

def test_the_default_is_the_tray_chain_segmenter_and_the_previous_one_needs_an_explicit_selection(monkeypatch):
    monkeypatch.delenv("MOUSEREACH_SEGMENTER")
    assert engine.selected_algorithm() == "tray_chain" and engine.segmenter_version() == "3.0.0"
    monkeypatch.setattr(engine, "settings", lambda: {"algorithm": "multi"})
    assert engine.selected_algorithm() == "multi" and engine.segmenter_version() == "2.2.4"
    monkeypatch.setattr(engine, "settings", lambda: {"algorithm": "somethingelse"})
    with pytest.raises(engine.SegmenterUnavailable):
        engine.selected_algorithm()


def test_the_previous_segmenter_runs_where_the_setting_names_it(tmp_path, monkeypatch):
    pose = write_pose(tmp_path)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    from mousereach.segmentation.core import segmenter_multi
    from mousereach.segmentation.core.segmenter_robust import SegmentationDiagnostics
    diag = SegmentationDiagnostics(video_name=pose.stem, total_frames=40000, fps=60.0, box_center=0.0, boxl_std=0.0, boxr_std=0.0, reference_quality="good",
                                   sabl_coverage=1.0, sabr_coverage=1.0, satl_coverage=1.0, satr_coverage=1.0, n_primary_candidates=21, n_secondary_candidates=0,
                                   n_fallback_candidates=0, boundaries=[], boundary_methods=[], boundary_confidences=[1.0], anomalies=[], interval_mean=1800.0,
                                   interval_std=0.0, interval_cv=0.0)
    cuts = [100 + 1800 * j for j in range(21)]
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", lambda p: (cuts, diag))
    out = batch.process_single(pose)                               # no mp4 beside the pose: the previous segmenter never read the video
    assert out["success"] is True
    seg = _segments(tmp_path)
    assert seg["segmenter_version"] == "2.2.4" and "boundary_decisions" not in seg and "segmenter_trial" not in seg


# ---------------------------------------------------------------- what the segmentation step has always kept

def test_a_persons_cuts_are_never_re_cut(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [10, 2000, 3900], "boundary_source": "human"}), encoding="utf-8")

    def never(*a, **k):
        raise AssertionError("the segmenter ran over a person's cuts")
    monkeypatch.setattr(engine, "compute", never)
    out = batch.process_single(pose)
    assert out["success"] is True and out["preserved_human_boundaries"] is True
    assert _segments(tmp_path)["boundaries"] == [10, 2000, 3900]


def test_an_easy_or_flat_tray_is_one_span_that_carries_the_tools_segmenter_version(tmp_path, monkeypatch):
    stem = "20990101_ABC9901_E1"
    pose = write_pose(tmp_path, stem)

    def never(*a, **k):
        raise AssertionError("an Easy tray was segmented")
    monkeypatch.setattr(engine, "compute", never)
    out = batch.process_single(pose)
    assert out["success"] is True and out["n_boundaries"] == 1
    doc = json.loads((tmp_path / ("%s_segments.json" % stem)).read_text(encoding="utf-8"))
    assert doc["segmenter_version"] == "3.0.0" and doc["boundaries"] == [0]


# ---------------------------------------------------------------- the worker keeps the heavy libraries out of the watcher

def test_importing_the_step_does_not_load_the_number_reader_libraries():
    code = "import sys; import mousereach.segmentation.core.batch, mousereach.segmentation.core.engine; print('torch' in sys.modules, 'cv2' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.split() == ["False", "False"], out.stdout + out.stderr


# ---------------------------------------------------------------- one function for every caller

def test_the_segmentation_step_cuts_through_the_one_function(tmp_path, monkeypatch):
    pose, _ = _video(tmp_path)
    asked = []

    def run_segmenter(dlc_path, video_path=None, **k):
        asked.append((str(dlc_path), video_path))
        raise engine.SegmenterUnavailable("stopped by the test")
    monkeypatch.setattr(engine, "run_segmenter", run_segmenter)
    out = batch.process_single(pose)
    assert asked == [(str(pose), None)] and out["error_kind"] == batch.ERROR_INFRASTRUCTURE      # the step asked the one function, and what it raised is a broken step


def test_the_current_segmenter_is_not_called_where_the_trial_is_selected(tmp_path, monkeypatch):
    """where the trial is selected, neither the step nor the stager reaches the multi-proposer segmenter"""
    from mousereach.segmentation.core import segmenter_multi
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", lambda *a, **k: pytest.fail("the older segmenter ran without being selected"))
    _stub_segmenter(monkeypatch, make_result())
    pose, _ = _video(tmp_path)
    assert batch.process_single(pose)["success"] is True


from test_stager_routes_through_the_watcher import stager, V as STAGER_V  # noqa: E402,F401  (fixture: the review stager with every algorithm a stand-in)


def test_the_stager_cuts_through_the_one_function(stager, monkeypatch):
    from types import SimpleNamespace
    asked = []
    monkeypatch.setattr(engine, "run_segmenter", lambda h5, mp4=None, **k: asked.append(str(h5)) or SimpleNamespace(boundaries=[0, 100, 200], to_a_person=[]))
    s = stager
    s["staging"].stage_video(STAGER_V, connectome_root=s["root"], pending_dir=s["triage"], verbose=False)
    assert len(asked) == 1 and STAGER_V in asked[0]


def test_the_stager_stamps_the_version_that_runs():
    import mousereach.review.staging as staging
    man = staging._build_manifest(stem=STEM, mp4=__import__("pathlib").Path("a.mp4"), h5=__import__("pathlib").Path("a.h5"), seg_doc={"segmenter_version": "x"},
                                  reach_doc={}, outcome_result={}, assign_result={})
    assert man["provenance"]["segmenter_version"] == "3.0.0"                      # the stager stamps the version of the segmenter selected, as it runs it


# ---------------------------------------------------------------- the video the segmenter reads is beside the pose

from test_filed_rerun_skips_checks import VID as RIG_VID, rig  # noqa: E402,F401  (fixture: the watcher's pipeline with every step a recorder)


def test_a_pillar_video_with_no_video_on_the_node_is_unresolvable_before_segmentation(rig, monkeypatch):
    from mousereach.watcher import orchestrator as o
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: None)
    calls = rig.run(None)
    assert calls == []                                          # no step ran: not segmentation, not anything after it
    row = rig.orch.db.get_video(RIG_VID)
    assert row["state"] == "unresolvable"                       # a file that is not here: not a failed step, not a question for a person


def test_the_video_is_fetched_beside_the_pose_before_segmentation(rig, tmp_path, monkeypatch):
    from mousereach.watcher import orchestrator as o
    (rig.folder / ("%s.mp4" % RIG_VID)).unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ("%s.mp4" % RIG_VID)).write_bytes(b"x")
    monkeypatch.setattr(o, "locate_video_file", lambda *a, **k: elsewhere / ("%s.mp4" % RIG_VID))
    calls = rig.run(None)
    assert calls[0] == "segmentation" and (rig.folder / ("%s.mp4" % RIG_VID)).is_file()


def test_bring_current_gives_the_segmenter_the_video_it_found(tmp_path, monkeypatch):
    """the work folder of a bring-current run holds only the pose: the video is handed to the segmentation step by name"""
    from mousereach.pipeline import reprocess_to_current as rtc
    import mousereach.segmentation.core.batch as segb
    import mousereach.reach.core.batch as reach_batch
    filed = tmp_path / "Analyzed" / "PRJ" / "C01"
    filed.mkdir(parents=True)
    mp4 = write_video(filed)
    pose = write_pose(tmp_path / "pose") if (tmp_path / "pose").mkdir() is None else None
    asked = []

    def seg(dlc_path, output_dir=None, previous_cuts=None, video_path=None):
        asked.append(video_path)
        raise RuntimeError("stopped by the test after segmentation")
    monkeypatch.setattr(segb, "process_single", seg)
    monkeypatch.setattr(reach_batch, "process_single", lambda *a, **k: None)
    out = rtc.reprocess_video_to_current(STEM, pose, video_file=mp4, work_dir=tmp_path / "work", finalize=False, skip_if_current=False)
    assert asked == [mp4] and "stopped by the test" in (out.get("error") or ""), out


def test_an_exception_of_the_older_segmenter_is_still_judged_on_the_facts_it_always_was(tmp_path, monkeypatch):
    """only a failure the tray-chain seam or a file system names as a broken step carries error_kind; the older segmenter's own exceptions fall through to
    orchestrator.segmentation_could_not_run's earlier checks (a readable pose and an error that names no file fault: a decision about the video)"""
    pose = write_pose(tmp_path)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    from mousereach.segmentation.core import segmenter_multi

    def over_long(p):
        raise ValueError("recording too long to segment")
    monkeypatch.setattr(segmenter_multi, "segment_video_multi", over_long)
    out = batch.process_single(pose)
    assert out["success"] is False and "error_kind" not in out
    from mousereach.watcher.orchestrator import segmentation_could_not_run
    assert segmentation_could_not_run(out["error"], pose, out) is False        # readable pose, no file fault in the words: it goes to a person, as before

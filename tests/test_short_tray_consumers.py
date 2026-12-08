"""A tray that stopped early (fewer than 20 presentations) is handled without padding or crashing by everything that used to assume 21 boundaries / 20 pellets.

Item 1 of the switch. A short tray the segmenter finds goes whole to the re-segmentation queue (test_segmenter_switch_seam.py), so a machine-cut short file never
reaches the steps after segmentation; a PERSON's cuts on it (hand-cut short trays exist) do, and so does the old review window that opens a segments file. Built under
tmp_path with invented ids.
"""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

from mousereach.pipeline import triage as ptriage

STEM = "20990101_ABC9901_P1"
SHORT = [100 + 1800 * j for j in range(17)]        # 16 presentations and the closing cut


def _folder(tmp_path, seg):
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps(seg), encoding="utf-8")
    (tmp_path / ("%s_reaches.json" % STEM)).write_text("{}", encoding="utf-8")
    (tmp_path / ("%s_pellet_outcomes.json" % STEM)).write_text("{}", encoding="utf-8")
    return tmp_path


def _count_flags(flags):
    return [f for f in flags if "boundary count" in f.description]


def test_a_persons_short_cuts_are_taken_as_made_by_the_quality_check(tmp_path):
    # pipeline/triage.py:check_structural -- exempt for cuts a person made or confirmed
    d = _folder(tmp_path, {"boundaries": SHORT, "boundary_source": "human"})
    assert _count_flags(ptriage.check_structural(STEM, d)) == []
    d2 = _folder(tmp_path / "c", {"boundaries": SHORT, "cuts_confirmed": {"by": "someone", "at": "x", "note": ""}}) if (tmp_path / "c").mkdir() is None else None
    assert _count_flags(ptriage.check_structural(STEM, d2)) == []


def test_a_machines_short_cuts_are_still_a_critical_flag_so_they_never_pass_unseen(tmp_path):
    # the segmenter never files one (it sends it to a person); an older or foreign file with 17 machine cuts is flagged, not waved through
    d = _folder(tmp_path, {"boundaries": SHORT})
    flags = _count_flags(ptriage.check_structural(STEM, d))
    assert len(flags) == 1 and flags[0].severity == "critical"


def test_the_old_review_window_does_not_pad_or_cut_a_short_file(tmp_path, monkeypatch):
    # segmentation/review_widget.py:_load_algorithm_boundaries (it padded to 21 and cut to 21)
    from mousereach.segmentation.review_widget import BoundaryReviewWidget
    import mousereach.pipeline.versions as versions
    monkeypatch.setattr(versions, "get_current_versions", lambda *a, **k: {})        # a file older than the running segmenter makes the window read the declaration: not the real one
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"segmenter_version": "3.0.0", "boundaries": SHORT, "anomalies": [], "overall_confidence": 1.0}), encoding="utf-8")

    class _L:
        t = ""
        def setText(self, t): self.t = t

    stub = SimpleNamespace(video_path=tmp_path / ("%s.mp4" % STEM), dlc_path=None, status_label=_L(), n_frames=40000, _using_ground_truth=False,
                           _update_bounds_list=lambda: None, _update_anomaly_list=lambda: None)
    BoundaryReviewWidget._load_algorithm_boundaries(stub)
    assert stub.boundaries == SHORT and len(stub.boundaries) == 17
    # a file longer than 21 is not cut either
    long = [100 + 1800 * j for j in range(23)]
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"segmenter_version": "3.0.0", "boundaries": long}), encoding="utf-8")
    BoundaryReviewWidget._load_algorithm_boundaries(stub)
    assert stub.boundaries == long
    # the window no longer names the count in its code either (the check the first version of this test made, kept)
    src = inspect.getsource(BoundaryReviewWidget)
    assert "[:21]" not in src and "< 21" not in src and "current_boundary_idx < 20" not in src


def test_the_old_review_windows_labels_follow_the_count(tmp_path):
    from mousereach.segmentation.review_widget import BoundaryReviewWidget

    class _L:
        t = ""
        def setText(self, t): self.t = t

    stub = SimpleNamespace(boundaries=SHORT, current_boundary_idx=16, current_bound_label=_L(), bounds_list=SimpleNamespace(setCurrentRow=lambda i: None))
    BoundaryReviewWidget._update_current_boundary_display(stub)
    assert stub.current_bound_label.t.startswith("Boundary 17/17") and "garbage_post" in stub.current_bound_label.t
    stub.current_boundary_idx = 16
    jumped = []
    stub2 = SimpleNamespace(boundaries=SHORT, current_boundary_idx=16, _update_current_boundary_display=lambda: None, _jump_to_current_boundary=lambda: jumped.append(1))
    BoundaryReviewWidget._next_boundary(stub2)
    assert stub2.current_boundary_idx == 16 and jumped == []           # at the last cut of a short file: no step past it


def test_readers_of_the_segments_file_number_pellets_by_position_without_a_fixed_count():
    from mousereach.review import causal_review_io as io
    segs = io.segments_from_segmentation({"boundaries": SHORT})
    assert len(segs) == 16 and [s["segment_num"] for s in segs] == list(range(1, 17))      # 16 pellets: no pellets 17-20 are made up
    assert segs[-1]["end_frame"] == SHORT[-1] - 1


from test_filed_rerun_skips_checks import rig  # noqa: E402,F401  (fixture: the watcher's pipeline with every step a recorder)


def test_the_orchestrator_does_not_name_the_deprecated_segmentation_triage():
    # the check the first version of this test made, kept beside the run below: nothing in the watcher imports the deprecated segmentation triage command
    import mousereach.watcher.orchestrator as orch
    text = inspect.getsource(orch)
    assert "segmentation.core.triage" not in text and "classify_segments" not in text


def test_the_other_places_that_name_20_or_21_are_not_on_the_pipeline_path(rig, monkeypatch):
    """pipeline/triage.py is the one check the watcher runs on the count (above). The others name the count in code that the pipeline does not run:"""
    import mousereach.reach.core.triage as rt
    import mousereach.outcomes.core.triage as ot
    import mousereach.segmentation.core.triage as st
    assert (rt.EXPECTED_SEGMENTS_MIN, ot.EXPECTED_SEGMENTS_MIN) == (20, 20)       # flag text only, in the deprecated triage commands (mousereach-triage-reaches/-outcomes)
    # the segmentation triage command is not called by the watcher: a whole run of the watcher's pipeline never reaches it
    for module, name in ((st, "classify_segments"), (rt, "classify_segments") if hasattr(rt, "classify_segments") else (st, "classify_segments")):
        monkeypatch.setattr(module, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("the deprecated triage command ran on the pipeline path")))
    calls = rig.run(None)
    assert calls[:4] == ["segmentation", "reach", "outcome", "assignment"] and "gate" in calls
    assert callable(st.classify_segments)

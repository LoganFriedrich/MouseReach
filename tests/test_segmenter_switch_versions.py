"""Version 3.0.0: the version scan leaves filed and queued videos alone, and a review return does not re-cut a video that was already segmented.

Item 5 of the switch. Built under tmp_path with invented ids; the shared version index and the saved reviews are replaced as in test_version_scan_start_stage.py.
"""
import json
from types import SimpleNamespace

import pytest

import mousereach.review.causal_review_io as crio
from mousereach.pipeline import versions
from mousereach.segmentation.core import engine
from mousereach.watcher.reprocessor import ReprocessingScanner
from mousereach.watcher.resume_point import current_start, restored_hold_start

SCORER = "DLC_resnet50_TestModelshuffle1_100"
STEM = "20990101_ABC0101_P1"
OTHER = "20990101_ABC0102_P1"
# the declaration AFTER the switch: the segmenter is 3.0.0 and the file lists no compatible version (the code itself guarantees 2.2.3 / 2.2.4)
DECLARED = {"segmenter": "3.0.0", "reach_detector": "8.1.0", "outcome_detector": "6.1.0", "assignment": "2.1.0", "kinematic_extractor": "2.6.0", "dlc_scorer": SCORER}
OLD = {"segmenter": "2.2.4", "reach_detector": "8.1.0", "outcome_detector": "6.1.0", "assignment": "2.1.0", "kinematic_extractor": "2.6.0"}


def test_the_running_code_stamps_3_0_0_and_the_declaration_check_sees_it():
    assert versions.code_stamped_versions()["segmenter"] == "3.0.0"
    assert [d for d in versions.declaration_drift({"versions": dict(DECLARED)}) if d[0] == "segmenter"] == []
    drift = [d for d in versions.declaration_drift({"versions": dict(DECLARED, segmenter="2.2.4")}) if d[0] == "segmenter"]
    assert drift == [("segmenter", "2.2.4", "3.0.0")]          # a declaration left behind is told, not hidden


def test_the_version_the_old_segmenter_stamps_is_still_what_it_says(monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    assert versions.code_stamped_versions()["segmenter"] == "2.2.4"


def test_the_declaration_can_add_compatible_versions_without_losing_any(tmp_path):
    (tmp_path / "pipeline_versions.json").write_text(json.dumps({"versions": {"segmenter": "2.2.4"}, "compatible_versions": {"segmenter": ["2.2.3"], "reach_detector": ["8.0.0"]}}))
    out = versions.update_current_versions({"segmenter": "3.0.0"}, nas_root=tmp_path, notes="the tray-chain segmenter", compatible={"segmenter": ["2.2.3", "2.2.4"]})
    assert out["versions"]["segmenter"] == "3.0.0"
    assert out["compatible_versions"] == {"segmenter": ["2.2.3", "2.2.4"], "reach_detector": ["8.0.0"]}


def test_the_code_guarantees_the_old_versions_even_before_the_declaration_says_so():
    assert versions.compatible_versions_of({"versions": DECLARED}, "segmenter") >= {"2.2.3", "2.2.4"}
    assert versions.compatible_versions_of({"versions": DECLARED}, "reach_detector") == set()
    assert versions.compatible_versions_of({"compatible_versions": {"reach_detector": ["8.0.0"]}}, "reach_detector") == {"8.0.0"}
    assert set(engine.COMPATIBLE_SEGMENTER_VERSIONS) == {"2.2.3", "2.2.4"}


def test_an_older_segmenters_manifest_still_counts_as_current(tmp_path):
    man = {"pipeline_versions": OLD, "dlc_model": {"dlc_scorer": SCORER}}
    r = versions.compare_manifest_to_current(man, {"versions": DECLARED})
    assert r["is_current"] and r["compat_used"] == ["segmenter"] and r["stale_components"] == []
    older = versions.compare_manifest_to_current({"pipeline_versions": dict(OLD, segmenter="2.1.3"), "dlc_model": {"dlc_scorer": SCORER}}, {"versions": DECLARED})
    assert "segmenter" in older["stale_components"]            # a version nobody declared compatible is not hidden


# ---------------------------------------------------------------- a review return does not re-cut

def _folder(tmp_path, seg_version, human=False):
    d = tmp_path / "Processing"
    d.mkdir()
    seg = {"segmenter_version": seg_version, "boundaries": [10, 1800, 3600]}
    if human:
        seg["boundary_source"] = "human"
    (d / ("%s_segments.json" % STEM)).write_text(json.dumps(seg))
    (d / ("%s_reaches.json" % STEM)).write_text(json.dumps({"detector_version": "8.1.0"}))
    (d / ("%s_pellet_outcomes.json" % STEM)).write_text(json.dumps({"detector_version": "6.1.0"}))
    (d / ("%s_reach_assignments.json" % STEM)).write_text(json.dumps({"version": "2.1.0"}))
    (d / ("%s_processing_manifest.json" % STEM)).write_text(json.dumps({"dlc_model": {"dlc_scorer": SCORER}}))
    return d


def test_a_triage_return_with_the_old_cuts_resumes_at_the_checks_and_keeps_them(tmp_path):
    d = _folder(tmp_path, "2.2.4")
    declared = {"versions": DECLARED}                          # no compatible_versions in the file at all
    assert current_start(d, STEM, "checks", declared, SCORER)[0] == "checks"
    assert restored_hold_start(d, STEM, declared, SCORER, versions.code_stamped_versions())[0] == "checks"
    # and 2.2.3 the same; an unknown older version is re-cut, as before
    d3 = _folder(tmp_path / "x", "2.2.3") if (tmp_path / "x").mkdir() is None else None
    assert current_start(d3, STEM, "checks", declared, SCORER)[0] == "checks"
    d1 = _folder(tmp_path / "y", "2.1.3") if (tmp_path / "y").mkdir() is None else None
    assert current_start(d1, STEM, "checks", declared, SCORER)[0] == "segmentation"


def test_a_new_cut_of_the_tray_chain_is_current_too(tmp_path):
    d = _folder(tmp_path, "3.0.0")
    assert current_start(d, STEM, "checks", {"versions": DECLARED}, SCORER)[0] == "checks"


# ---------------------------------------------------------------- the scan

class DB:
    """the watcher rows the scan reads: filed ('archived'), and videos in a queue or mid-step"""

    def __init__(self, rows):
        self.rows = dict(rows)
        self.marks = {}

    def get_videos_in_state(self, state):
        return [{"video_id": s} for s, st in self.rows.items() if st == state]

    def _get_connection(self):
        raise RuntimeError("no db in this test")

    def force_state(self, vid, state, reason=None, **kw):
        self.rows[vid] = state
        self.marks[vid] = kw.get("reprocess_scope")

    def update_state(self, vid, state, **kw):
        self.force_state(vid, state, **kw)

    def set_fields(self, vid, **kw):
        self.marks[vid] = kw.get("reprocess_scope")


@pytest.fixture
def nas(tmp_path, monkeypatch):
    import mousereach.config as config
    monkeypatch.setattr(config, "filing_rules", lambda: {"ABC": {"folder": "Project_A", "cohort_folder": "{CODE}{NN}"}})
    root = tmp_path / "nas"
    cohort = root / "Analyzed" / "Project_A" / "ABC01"
    cohort.mkdir(parents=True)
    (root / "pipeline_versions.json").write_text(json.dumps({"versions": DECLARED}), encoding="utf-8")
    monkeypatch.setattr(versions, "_last_good_file", lambda: None)       # the scan keeps a local copy of the declaration: not in this machine's real folder
    import mousereach.pipeline.version_index as vi
    monkeypatch.setattr(vi, "VersionIndex", lambda *a, **k: SimpleNamespace(upsert_from_manifest=lambda *a, **k: None))
    monkeypatch.setattr(crio, "review_path_index", lambda stems: {})
    monkeypatch.setattr(crio, "resolve_review_path", lambda *a, **k: None)
    return root, cohort


def _filed(cohort, stem, seg_version):
    m = {"video_stem": stem, "created_at": "2099-01-01T10:00:00", "dlc_model": {"dlc_scorer": SCORER}, "pipeline_versions": dict(OLD, segmenter=seg_version)}
    (cohort / ("%s_processing_manifest.json" % stem)).write_text(json.dumps(m), encoding="utf-8")
    (cohort / ("%s_features.json" % stem)).write_text("{}", encoding="utf-8")
    (cohort / ("%s.mp4" % stem)).write_bytes(b"x")


def test_the_scan_leaves_filed_and_queued_videos_alone_after_the_change(nas):
    root, cohort = nas
    _filed(cohort, STEM, "2.2.4")                     # filed by the old segmenter
    _filed(cohort, OTHER, "2.1.3")                    # filed by one even older: not declared compatible, and still not re-run (filed is final)
    db = DB({STEM: "archived", OTHER: "archived", "20990101_ABC0103_P1": "triage", "20990101_ABC0104_P1": "deep_review", "20990101_ABC0105_P1": "processing",
             "20990101_ABC0106_P1": "failed"})
    before = dict(db.rows)
    summary = ReprocessingScanner(db, root).scan(mark_outdated=True, adopt_orphans=False)
    assert db.marks == {}                             # no video was marked for a re-run
    assert db.rows == before                          # no row moved: filed stay filed, queued stay queued
    assert not summary.get("outdated_videos")

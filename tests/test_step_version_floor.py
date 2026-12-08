"""One number per step decides whether an existing output is kept: at least the number, kept; older (or no readable version), redone.

The number is ``minimum_versions`` beside ``versions`` in pipeline_versions.json; where a step has none, the oldest version the rules before it accepted (a fixed number
in the code: pipeline.versions.DEFAULT_MINIMUM_VERSIONS, the segmenter's 2.2.3). It does NOT rise when the declared current version is bumped. There is no list of
rejected versions. Built under tmp_path with invented ids.
"""
import json

import pytest

from mousereach.pipeline import versions as v
from mousereach.watcher.resume_point import current_start, restored_hold_start

SCORER = "DLC_resnet50_TestModelshuffle1_100"
STEM = "20990101_ABC0101_P1"
DECLARED = {"segmenter": "2.2.4", "reach_detector": "8.1.0", "outcome_detector": "6.1.0", "assignment": "2.1.0", "kinematic_extractor": "2.6.0", "dlc_scorer": SCORER}


# ---------------------------------------------------------------- reading a version

@pytest.mark.parametrize("text,numbers", [("2.2.4", (2, 2, 4)), ("v2.2.4", (2, 2, 4)), ("3.0.0-trial", (3, 0, 0)), ("2.17.0-dev", (2, 17, 0)), ("3.0", (3, 0)),
                                           (" 2.2.10 ", (2, 2, 10)), ("3.0.0+build5", (3, 0, 0))])
def test_a_version_reads_by_its_numbers_and_a_suffix_does_not_count(text, numbers):
    assert v.parse_version(text) == numbers


@pytest.mark.parametrize("text", ["9", "2.2.4garbage", "", None, "unknown", "not_run", "2.2.", "2..4", ".2.4", "two.two", "2.2.4 beta", "-dev", "2.2.4-"])
def test_a_string_that_is_not_a_version_does_not_read_as_one(text):
    assert v.parse_version(text) is None


def test_versions_compare_as_versions_not_as_text():
    assert v.compare_versions("2.2.10", "2.2.4") == 1 and v.compare_versions("3.0.0-trial", "3.0.0") == 0 and v.compare_versions("2.2.3", "2.2.4") == -1
    assert v.compare_versions("9", "2.2.4") is None and v.compare_versions("2.2.4", "2.2.4garbage") is None


def test_every_version_the_code_stamps_reads():
    for stage, stamped in v.code_stamped_versions().items():
        assert v.parse_version(stamped) is not None, (stage, stamped)
    assert v.parse_version(v.DEFAULT_MINIMUM_VERSIONS["segmenter"]) == (2, 2, 3)
    assert all(v.parse_version(n) is not None for n in v.DEFAULT_MINIMUM_VERSIONS.values())


# ---------------------------------------------------------------- the number

def test_with_no_minimum_the_floor_is_the_fixed_number_of_the_code():
    decl = {"versions": dict(DECLARED)}
    assert v.floor_of(decl, "segmenter") == "2.2.3"
    assert v.version_acceptable(decl, "segmenter", "2.2.3") and v.version_acceptable(decl, "segmenter", "2.2.4") and v.version_acceptable(decl, "segmenter", "3.0.0")
    assert not v.version_acceptable(decl, "segmenter", "2.2.2") and not v.version_acceptable(decl, "segmenter", "2.1.3")


def test_the_floor_does_not_rise_when_the_declared_version_is_bumped():
    for bumped in ("2.3.0", "3.0.0", "9.9.9"):
        decl = {"versions": dict(DECLARED, segmenter=bumped)}
        assert v.floor_of(decl, "segmenter") == "2.2.3"
        assert v.version_acceptable(decl, "segmenter", "2.2.4")                  # a cut made yesterday is still kept after the file says 9.9.9
    decl = {"versions": dict(DECLARED, reach_detector="9.0.0")}
    assert v.version_acceptable(decl, "reach_detector", "8.1.0")


def test_a_minimum_in_the_declaration_is_the_floor():
    decl = {"versions": dict(DECLARED), "minimum_versions": {"segmenter": "2.2.4", "reach_detector": "8.2.0"}}
    assert v.floor_of(decl, "segmenter") == "2.2.4"
    assert not v.version_acceptable(decl, "segmenter", "2.2.3") and v.version_acceptable(decl, "segmenter", "2.2.4") and v.version_acceptable(decl, "segmenter", "3.0.0-trial")
    assert not v.version_acceptable(decl, "reach_detector", "8.1.0") and v.version_acceptable(decl, "reach_detector", "8.2.0")
    # a minimum that is not a version is no minimum: the fixed number holds
    assert v.floor_of({"minimum_versions": {"segmenter": "banana"}}, "segmenter") == "2.2.3"


def test_an_output_with_no_readable_version_is_older_than_the_floor_whatever_the_declaration_says():
    for decl in ({"versions": dict(DECLARED)}, {"versions": {}}, {}, None, {"versions": {"reach_detector": "8.1.0"}}):
        for bad in ("", None, "unknown", "not_run", "9", "2.2.4garbage", "error_reading"):
            assert not v.version_acceptable(decl, "segmenter", bad), (decl, bad)
            assert not v.version_acceptable(decl, "reach_detector", bad), (decl, bad)


def test_there_is_no_list_of_rejected_versions():
    decl = {"versions": dict(DECLARED), "rejected_versions": {"segmenter": ["2.2.4", "3.0.0"]}}
    assert v.version_acceptable(decl, "segmenter", "2.2.4") and v.version_acceptable(decl, "segmenter", "3.0.0")       # a leftover entry in a file does nothing
    assert not hasattr(v, "rejected_versions_of")


def test_a_suffix_compares_by_its_numbers():
    decl = {"versions": dict(DECLARED)}
    assert v.version_acceptable(decl, "segmenter", "3.0.0-trial") and v.version_acceptable(decl, "segmenter", "2.2.3-dev")
    assert not v.version_acceptable(decl, "segmenter", "2.2.2-dev")


# ---------------------------------------------------------------- the manifest comparison (the scans, reconcile, the version index, the dashboard)

def _manifest(**stages):
    base = {"segmenter": "2.2.4", "reach_detector": "8.1.0", "outcome_detector": "6.1.0", "assignment": "2.1.0", "kinematic_extractor": "2.6.0"}
    base.update(stages)
    return {"pipeline_versions": base, "dlc_model": {"dlc_scorer": SCORER}}


def test_a_manifest_at_or_above_the_floor_is_current_and_below_it_is_stale():
    decl = {"versions": dict(DECLARED, segmenter="3.0.0")}                      # a declaration bumped past everything made so far
    assert v.compare_manifest_to_current(_manifest(), decl)["is_current"]
    assert v.compare_manifest_to_current(_manifest(segmenter="2.2.3"), decl)["is_current"]
    old = v.compare_manifest_to_current(_manifest(segmenter="2.2.2"), decl)
    assert not old["is_current"] and old["stale_components"] == ["segmenter"]
    assert v.compare_manifest_to_current(_manifest(segmenter="3.0.0-trial"), decl)["is_current"]


def test_a_stage_the_declaration_has_no_entry_for_is_still_held_to_its_floor():
    decl = {"versions": {"dlc_scorer": SCORER, "kinematic_extractor": "2.6.0"}}     # no segmenter, reach, outcome or assignment entry
    assert v.compare_manifest_to_current(_manifest(), decl)["is_current"]
    old = v.compare_manifest_to_current(_manifest(segmenter="2.1.3", reach_detector="7.0.0"), decl)
    assert sorted(old["stale_components"]) == ["reach_detector", "segmenter"]
    nothing = v.compare_manifest_to_current(_manifest(segmenter="unknown"), decl)
    assert nothing["unrecorded_components"] == ["segmenter"] and not nothing["is_current"]
    odd = v.compare_manifest_to_current(_manifest(segmenter="9"), decl)
    assert odd["stale_components"] == ["segmenter"]
    assert v.compare_manifest_to_current(_manifest(), decl)["compat_used"] == []          # nothing declared, so nothing differs from a declared version


def test_the_kinematics_of_a_filed_video_are_judged_as_they_always_were():
    """pinned before the rule was simplified: the extractor is recalculated on a bump of the declared extractor version (filed videos: kinematics only)"""
    decl = {"versions": dict(DECLARED, kinematic_extractor="2.7.0")}
    out = v.compare_manifest_to_current(_manifest(kinematic_extractor="2.6.0"), decl)
    assert out["stale_components"] == ["kinematic_extractor"] and not out["is_current"]
    assert v.compare_manifest_to_current(_manifest(kinematic_extractor="2.7.0"), decl)["is_current"]
    listed = dict(decl, compatible_versions={"kinematic_extractor": ["2.6.0"]})
    out = v.compare_manifest_to_current(_manifest(kinematic_extractor="2.6.0"), listed)
    assert out["is_current"] and out["compat_used"] == ["kinematic_extractor"]


def test_what_is_kept_only_above_the_floor_is_told_apart_from_the_declared_version():
    decl = {"versions": dict(DECLARED, segmenter="3.0.0")}
    out = v.compare_manifest_to_current(_manifest(segmenter="2.2.4"), decl)
    assert out["is_current"] and out["compat_used"] == ["segmenter"]            # kept, but not the declared version: the scan's two-way door leaves a hand-mark alone


# ---------------------------------------------------------------- a returning, restored or resuming video

def _folder(tmp_path, seg_version, reach="8.1.0", outcome="6.1.0", assign="2.1.0", seg_extra=None):
    d = tmp_path / "Processing"
    d.mkdir(exist_ok=True)
    seg = {"boundaries": [10, 1800, 3600]}
    if seg_version is not None:
        seg["segmenter_version"] = seg_version
    seg.update(seg_extra or {})
    (d / ("%s_segments.json" % STEM)).write_text(json.dumps(seg))
    (d / ("%s_reaches.json" % STEM)).write_text(json.dumps({"detector_version": reach}))
    (d / ("%s_pellet_outcomes.json" % STEM)).write_text(json.dumps({"detector_version": outcome}))
    (d / ("%s_reach_assignments.json" % STEM)).write_text(json.dumps({"version": assign}))
    (d / ("%s_processing_manifest.json" % STEM)).write_text(json.dumps({"dlc_model": {"dlc_scorer": SCORER}}))
    return d


def test_a_resuming_video_keeps_what_is_at_or_above_the_floor_though_the_declaration_moved_on(tmp_path):
    decl = {"versions": dict(DECLARED, segmenter="9.9.9", reach_detector="9.0.0")}
    d = _folder(tmp_path, "2.2.4")
    assert current_start(d, STEM, "checks", decl, SCORER)[0] == "checks"
    assert restored_hold_start(d, STEM, decl, SCORER)[0] == "checks"


def test_a_resuming_video_redoes_the_step_whose_output_is_older_than_the_floor(tmp_path):
    decl = {"versions": dict(DECLARED)}
    assert current_start(_folder(tmp_path, "2.2.2"), STEM, "checks", decl, SCORER) [0] == "segmentation"
    d2 = tmp_path / "r"
    d2.mkdir()
    assert current_start(_folder(d2, "2.2.4", reach="7.9.0"), STEM, "checks", decl, SCORER)[0] == "reach"


def test_an_output_with_no_version_is_redone_even_when_the_declaration_names_no_version_for_the_step(tmp_path):
    decl = {"versions": {"dlc_scorer": SCORER, "kinematic_extractor": "2.6.0"}}
    assert current_start(_folder(tmp_path, None), STEM, "checks", decl, SCORER)[0] == "segmentation"
    d2 = tmp_path / "x"
    d2.mkdir()
    assert current_start(_folder(d2, "banana"), STEM, "checks", decl, SCORER)[0] == "segmentation"
    d3 = tmp_path / "y"
    d3.mkdir()
    assert restored_hold_start(_folder(d3, "2.2.4", outcome=""), STEM, decl, SCORER)[0] == "outcome"


def test_a_restored_hold_asks_the_number_of_the_step_and_not_the_version_the_running_code_stamps(tmp_path):
    decl = {"versions": dict(DECLARED)}
    d = _folder(tmp_path, "2.2.3")                                              # older than what the code stamps (2.2.4), at the number
    assert restored_hold_start(d, STEM, decl, SCORER)[0] == "checks"
    assert v.code_stamped_versions()["segmenter"] == "2.2.4"
    raised = {"versions": dict(DECLARED), "minimum_versions": {"segmenter": "2.2.4"}}
    assert restored_hold_start(d, STEM, raised, SCORER)[0] == "segmentation"    # only the number being raised redoes it


def test_the_placeholder_a_failed_assignment_leaves_is_still_reused(tmp_path):
    from mousereach.watcher.review_gate import ASSIGNMENT_FAILED_KEY
    d = _folder(tmp_path, "2.2.4")
    (d / ("%s_reach_assignments.json" % STEM)).write_text(json.dumps({ASSIGNMENT_FAILED_KEY: "why"}))
    assert current_start(d, STEM, "checks", {"versions": dict(DECLARED)}, SCORER)[0] == "checks"


# ---------------------------------------------------------------- the fingerprint of a failed filed re-run

def test_raising_a_minimum_changes_what_a_failed_rerun_was_attempted_against_and_leaving_it_out_changes_nothing():
    from mousereach.watcher.reprocessor import failed_rerun_stamp
    base = {"versions": dict(DECLARED), "compatible_versions": {"segmenter": ["2.2.3"]}}
    assert failed_rerun_stamp(base) == failed_rerun_stamp(dict(base))                                  # unchanged declaration: the same fingerprint
    raised = dict(base, minimum_versions={"segmenter": "2.2.4"})
    assert failed_rerun_stamp(raised) != failed_rerun_stamp(base)                                      # the number moved: the scan may offer the re-run again
    assert failed_rerun_stamp(dict(base, minimum_versions={})) == failed_rerun_stamp(base)             # an empty entry is no entry

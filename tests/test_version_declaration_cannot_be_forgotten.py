"""An output is kept when its version is AT LEAST the step's floor and not rejected; only an older (or rejected, or unreadable) one is redone.

The rule (pipeline.versions.version_acceptable, asked by the resume rules, a review return, a restored hold and the manifest comparison of the version scan): no match
with the declared current version is needed, so code newer than the declaration file knows is always accepted and a declaration left at the old segmenter version re-cuts
nothing. The floor is declared beside the current versions (``minimum_versions``); where none is, it is the oldest version the earlier rules accepted for the step (for the
segmenter 2.2.3) and it never rises by itself when the code's version does. ``rejected_versions`` names a version whose outputs are redone though they are above the floor.
Versions compare as versions. A filed video stays final: nothing here re-runs it. Declaring the version with ``mousereach-version-check --declare-segmenter`` is housekeeping.

Built under tmp_path with invented ids.
"""
import json
import sys

import pytest

import mousereach.review.causal_review_io as crio
from mousereach.pipeline import versions
from mousereach.segmentation.core import engine
from mousereach.watcher.reprocessor import ReprocessingScanner
from mousereach.watcher.resume_point import current_start, restored_hold_start

from test_segmenter_switch_versions import _folder, _filed, DB, nas, SCORER, STEM, OTHER, DECLARED  # noqa: F401

# the declaration as it stands before anyone edits it: the old segmenter, one compatible version
STALE = {"versions": dict(DECLARED, segmenter="2.2.4"), "compatible_versions": {"segmenter": ["2.2.3"]}}
NEW = {"versions": dict(DECLARED)}                       # the declaration after: 3.0.0, nothing else said


# ---------------------------------------------------------------- versions compare as versions

def test_versions_compare_by_number_not_by_text():
    cmp = versions.compare_versions
    assert cmp("3.0.0", "2.2.10") == 1 and cmp("2.2.10", "2.2.4") == 1 and cmp("2.2.4", "2.2.10") == -1       # as strings 2.2.4 would come after 2.2.10
    assert cmp("2.2.4", "2.2.4") == 0 and cmp("3.0", "3.0.0") == 0 and cmp("v3.0.0", "3.0.0") == 0
    assert cmp("2.17.0-dev", "2.17.0") == 0 and cmp("2.17.1-dev", "2.17.0") == 1 and cmp("2.16.9-rc1", "2.17.0") == -1       # a suffix compares by its numeric part
    assert cmp("unknown", "2.2.4") is None and cmp("", "2.2.4") is None and cmp(None, "2.2.4") is None


@pytest.mark.parametrize("have,ok", [("3.0.0", True), ("3.1.0", True), ("2.2.10", True), ("2.2.4", True), ("2.2.3", True), ("2.2.2", False), ("2.1.3", False),
                                     ("", False), ("not a version", False), (None, False)])
def test_the_segmenters_default_floor_is_2_2_3_whatever_the_declaration_says(have, ok):
    for declared in (STALE, NEW, {"versions": {"segmenter": "2.2.4"}}):
        assert versions.version_acceptable(declared, "segmenter", have) is ok


def test_a_step_with_no_floor_declared_has_the_oldest_version_the_earlier_rules_accepted():
    declared = {"versions": {"reach_detector": "8.1.0", "outcome_detector": "6.1.0"}, "compatible_versions": {"outcome_detector": ["6.0.0"]}}
    assert versions.floor_of(declared, "reach_detector") == "8.1.0" and versions.floor_of(declared, "outcome_detector") == "6.0.0"
    assert versions.version_acceptable(declared, "reach_detector", "8.2.0")            # newer than the declaration knows: kept
    assert not versions.version_acceptable(declared, "reach_detector", "8.0.9")        # older than the floor: redone
    assert versions.version_acceptable(declared, "outcome_detector", "6.0.0") and not versions.version_acceptable(declared, "outcome_detector", "5.9.9")


def test_a_declared_floor_wins_and_the_floor_does_not_rise_with_the_code(monkeypatch):
    declared = dict(NEW, minimum_versions={"segmenter": "2.2.4"})
    assert versions.floor_of(declared, "segmenter") == "2.2.4"
    assert not versions.version_acceptable(declared, "segmenter", "2.2.3") and versions.version_acceptable(declared, "segmenter", "2.2.4")
    monkeypatch.setattr(engine, "TRAY_CHAIN_VERSION", "9.9.9")                          # the code moves on; the floor stays where the lab put it
    assert versions.floor_of(NEW, "segmenter") == "2.2.3" and versions.floor_of(declared, "segmenter") == "2.2.4"


def test_a_rejected_version_is_redone_though_it_is_above_the_floor():
    declared = dict(NEW, rejected_versions={"segmenter": ["3.0.1"]})
    assert versions.version_acceptable(declared, "segmenter", "3.0.0") and versions.version_acceptable(declared, "segmenter", "3.0.2")
    assert not versions.version_acceptable(declared, "segmenter", "3.0.1") and not versions.version_acceptable(declared, "segmenter", "v3.0.1-dev")


def test_an_existing_compatible_versions_entry_is_still_read():
    declared = {"versions": {"reach_detector": "8.1.0"}, "compatible_versions": {"reach_detector": ["7.5.0"]}}
    assert versions.version_acceptable(declared, "reach_detector", "7.5.0")


def test_nothing_declared_for_a_step_holds_it_to_nothing_but_being_a_version():
    assert versions.version_acceptable({}, "reach_detector", "1.0.0") and not versions.version_acceptable({}, "reach_detector", "")


# ---------------------------------------------------------------- the resume rules

def test_a_3_0_0_video_returning_from_review_is_not_re_cut_and_keeps_its_answers_when_the_declaration_still_says_2_2_4(tmp_path):
    d = _folder(tmp_path, "3.0.0")
    seg = d / ("%s_segments.json" % STEM)
    review = {"video_stem": STEM, "reviewed_at": "2099-01-02T09:00:00", "segments": [
        {"segment_num": 1, "segment_span": {"start": 10, "end": 1799}, "reviewer": "reviewer_a", "reviewed_at": "2099-01-02T09:00:00",
         "human": {"outcome": "untouched", "causal_reach": None}, "answers": {}}]}
    (d / ("%s_causal_review.json" % STEM)).write_text(json.dumps(review), encoding="utf-8")
    before = seg.read_bytes()
    assert current_start(d, STEM, "checks", STALE, SCORER)[0] == "checks"                  # no step is re-run, least of all the segmenter
    assert restored_hold_start(d, STEM, STALE, SCORER, versions.code_stamped_versions())[0] == "checks"
    assert seg.read_bytes() == before
    cur = crio.segments_from_segmentation(json.loads(seg.read_text(encoding="utf-8")))
    assert crio.answered_segments(review, cur) == {1}                                       # and the answer is still the pellet's


@pytest.mark.parametrize("cut_by", ["2.2.3", "2.2.4", "2.2.10", "3.0.0", "3.4.1"])
def test_a_queued_video_cut_by_any_version_from_the_floor_up_is_not_re_cut_after_the_declaration_says_3_0_0(tmp_path, cut_by):
    d = _folder(tmp_path, cut_by)
    assert current_start(d, STEM, "checks", NEW, SCORER)[0] == "checks"
    assert restored_hold_start(d, STEM, NEW, SCORER, versions.code_stamped_versions())[0] == "checks"


@pytest.mark.parametrize("cut_by", ["2.2.2", "2.1.3", "", "garbage"])
def test_an_output_older_than_the_floor_or_unreadable_is_redone(tmp_path, cut_by):
    d = _folder(tmp_path, cut_by)
    start, why = current_start(d, STEM, "checks", NEW, SCORER)
    assert start == "segmentation" and "below what is accepted" in why


def test_a_rejected_newer_version_is_redone(tmp_path):
    declared = dict(NEW, rejected_versions={"segmenter": ["3.0.0"]})
    assert current_start(_folder(tmp_path, "3.0.0"), STEM, "checks", declared, SCORER)[0] == "segmentation"
    ok = tmp_path / "ok"
    ok.mkdir()
    assert current_start(_folder(ok, "3.0.1"), STEM, "checks", declared, SCORER)[0] == "checks"


def test_a_later_step_on_a_newer_version_than_declared_is_kept_and_an_older_one_redone(tmp_path):
    d = _folder(tmp_path, "3.0.0")
    (d / ("%s_reaches.json" % STEM)).write_text(json.dumps({"detector_version": "8.2.0"}))      # declared 8.1.0
    assert current_start(d, STEM, "checks", NEW, SCORER)[0] == "checks"
    (d / ("%s_reaches.json" % STEM)).write_text(json.dumps({"detector_version": "8.0.0"}))
    assert current_start(d, STEM, "checks", NEW, SCORER)[0] == "reach"


# ---------------------------------------------------------------- the version scan's comparison

def test_the_manifest_comparison_follows_the_same_floor():
    def cmp(seg, declared=STALE, **extra):
        man = {"pipeline_versions": dict(DECLARED, segmenter=seg, **extra), "dlc_model": {"dlc_scorer": SCORER}}
        return versions.compare_manifest_to_current(man, declared)
    assert cmp("3.0.0")["is_current"] and cmp("3.0.0")["compat_used"] == ["segmenter"]      # newer than the declaration knows
    assert cmp("2.2.4", NEW)["is_current"] and cmp("2.2.3", NEW)["is_current"]               # older than the declaration, at the floor
    assert cmp("2.2.2", NEW)["stale_components"] == ["segmenter"]                            # below it
    assert cmp("3.0.0", dict(NEW, rejected_versions={"segmenter": ["3.0.0"]}))["stale_components"] == ["segmenter"]
    assert cmp("3.0.0", NEW, reach_detector="8.0.0")["stale_components"] == ["reach_detector"]


@pytest.mark.parametrize("seg_version", ["2.1.3", "2.2.3", "2.2.4", "3.0.0", "3.4.1", "garbage"])
@pytest.mark.parametrize("rejected", [False, True])
def test_a_filed_video_on_any_version_is_left_untouched(nas, seg_version, rejected):
    root, cohort = nas
    if rejected:
        (root / "pipeline_versions.json").write_text(json.dumps(dict(NEW, rejected_versions={"segmenter": [seg_version]})), encoding="utf-8")
    _filed(cohort, STEM, seg_version)
    db = DB({STEM: "archived", OTHER: "triage"})
    before = dict(db.rows)
    summary = ReprocessingScanner(db, root).scan(mark_outdated=True, adopt_orphans=False)
    assert db.marks == {} and db.rows == before and not summary.get("outdated_videos")      # filed is final: no version rule re-runs it


# ---------------------------------------------------------------- the explicit command

def _declaration(root, doc):
    (root / "pipeline_versions.json").write_text(json.dumps(doc), encoding="utf-8")
    return root / "pipeline_versions.json"


def test_declaring_the_segmenter_is_one_call_that_adds_the_versions_the_code_guarantees(tmp_path):
    path = _declaration(tmp_path, STALE)
    out = versions.declare_segmenter_version(nas_root=tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert out["versions"]["segmenter"] == doc["versions"]["segmenter"] == "3.0.0"
    assert doc["compatible_versions"]["segmenter"] == ["2.2.3", "2.2.4"]
    assert {k: v for k, v in doc["versions"].items() if k != "segmenter"} == {k: v for k, v in STALE["versions"].items() if k != "segmenter"}   # nothing else is declared
    assert versions.declaration_drift(doc) == []


def test_the_command_does_it_and_says_so(tmp_path, monkeypatch, capsys):
    from mousereach.config import Paths
    from mousereach.watcher import cli
    path = _declaration(tmp_path, STALE)
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(sys, "argv", ["mousereach-version-check", "--declare-segmenter"])
    cli.main_version_check()
    assert json.loads(path.read_text(encoding="utf-8"))["versions"]["segmenter"] == "3.0.0"
    assert "3.0.0" in capsys.readouterr().out


def test_a_declaration_that_cannot_be_written_is_said_not_swallowed(tmp_path, monkeypatch, capsys):
    from mousereach.config import Paths
    from mousereach.watcher import cli
    not_a_folder = tmp_path / "a_file"
    not_a_folder.write_text("x", encoding="utf-8")                 # the root is a file: nothing can be written under it
    monkeypatch.setattr(Paths, "NAS_ROOT", not_a_folder, raising=False)
    monkeypatch.setattr(sys, "argv", ["mousereach-version-check", "--declare-segmenter"])
    with pytest.raises(SystemExit) as e:
        cli.main_version_check()
    assert e.value.code == 1 and "ERROR" in capsys.readouterr().err

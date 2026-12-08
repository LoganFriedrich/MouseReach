"""The data-side declaration (pipeline_versions.json) can be left at the old segmenter version without anything being re-cut.

The code itself treats its own segmenter version as current and 2.2.3 / 2.2.4 as compatible, so a return from review or a restored hold never re-cuts a video cut by
3.0.0 -- whatever the declaration file still says. Declaring the new version is one explicit command (``mousereach-version-check --declare-segmenter``), which reuses
update_current_versions with ``compatible=``.

Built under tmp_path with invented ids.
"""
import json
import sys

import pytest

import mousereach.review.causal_review_io as crio
from mousereach.pipeline import versions
from mousereach.segmentation.core import engine
from mousereach.watcher.resume_point import current_start, restored_hold_start

from test_segmenter_switch_versions import _folder, SCORER, STEM, DECLARED

# the declaration as it stands before anyone edits it: the old segmenter, one compatible version
STALE = {"versions": dict(DECLARED, segmenter="2.2.4"), "compatible_versions": {"segmenter": ["2.2.3"]}}


def test_the_code_counts_its_own_version_as_current_beside_a_stale_declaration():
    assert versions.compatible_versions_of(STALE, "segmenter") >= {"2.2.3", "2.2.4", engine.segmenter_version()}
    assert engine.segmenter_version() == "3.0.0" and "3.0.0" in versions.compatible_versions_of(STALE, "segmenter")


def test_the_older_segmenter_still_counts_when_it_is_the_one_selected(monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    assert versions.compatible_versions_of({"versions": {"segmenter": "3.0.0"}}, "segmenter") >= {"2.2.3", "2.2.4"}


def test_no_other_component_gets_a_version_for_free():
    assert versions.compatible_versions_of(STALE, "reach_detector") == set()


def test_a_3_0_0_video_returning_from_review_is_not_re_cut_and_keeps_its_answers(tmp_path):
    d = _folder(tmp_path, "3.0.0")
    seg = d / ("%s_segments.json" % STEM)
    review = {"video_stem": STEM, "reviewed_at": "2099-01-02T09:00:00", "segments": [
        {"segment_num": 1, "segment_span": {"start": 10, "end": 1799}, "reviewer": "reviewer_a", "reviewed_at": "2099-01-02T09:00:00",
         "human": {"outcome": "untouched", "causal_reach": None}, "answers": {}}]}
    (d / ("%s_causal_review.json" % STEM)).write_text(json.dumps(review), encoding="utf-8")
    before = seg.read_bytes()
    assert current_start(d, STEM, "checks", STALE, SCORER)[0] == "checks"                  # no step is re-run, least of all the segmenter
    assert restored_hold_start(d, STEM, STALE, SCORER, versions.code_stamped_versions())[0] == "checks"
    assert seg.read_bytes() == before                                                      # the cuts are the file they were
    cur = crio.segments_from_segmentation(json.loads(seg.read_text(encoding="utf-8")))
    assert crio.answered_segments(review, cur) == {1}                                       # and the answer is still the pellet's


def test_a_file_cut_by_an_older_unlisted_segmenter_is_still_re_cut(tmp_path):
    d = _folder(tmp_path, "2.1.3")
    assert current_start(d, STEM, "checks", STALE, SCORER)[0] == "segmentation"


def test_the_manifest_of_a_3_0_0_video_compares_current_against_the_stale_declaration():
    man = {"pipeline_versions": dict(DECLARED, segmenter="3.0.0"), "dlc_model": {"dlc_scorer": SCORER}}
    r = versions.compare_manifest_to_current(man, STALE)
    assert r["is_current"] and r["stale_components"] == [] and r["compat_used"] == ["segmenter"]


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

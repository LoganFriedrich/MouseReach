"""tools/check_segmenter_golden.py: the golden check script sorts a result against its reference as identical / proof route only / different / failed.

WHY: the script is how a change to the tray-chain segmenter is proven to change nothing it should not; its verdicts are what a person reads. The comparison is checked here on
made-up results; nothing is run on a video.
"""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "check_segmenter_golden.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("check_segmenter_golden", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record():
    return dict(video="v", n_frames=1000, seconds=1.0, n_boundaries=3, n_decided=2, fewer_presentations=False, closing=[2, 900],
                boundaries=[[0, 100, 1, True, "1_clean_pass"], [1, 500, 2, True, "1_clean_pass"], [2, 900, None, True, "1_clean_pass"]],
                pellets=[dict(number=1, decided=True, start=100, end=500, proof="read", step=1), dict(number=2, decided=True, start=500, end=900, proof="read", step=1)])


def test_equal_results_are_identical(tool):
    assert tool.compare(_record(), _record()) == ("identical", [])


def test_a_reference_without_a_field_does_not_compare_it(tool):
    ref = {"boundaries": _record()["boundaries"]}
    rec = _record()
    rec["pellets"][0]["proof"] = "neighbours"
    assert tool.compare(rec, ref) == ("identical", [])


def test_only_the_proof_route_differing_is_said_so(tool):
    rec = _record()
    rec["pellets"][1].update(proof="neighbours", step=7)
    cat, diffs = tool.compare(rec, _record())
    assert cat == "proof route only" and len(diffs) == 2


def test_the_rule_that_placed_a_cut_is_not_a_changed_boundary(tool):
    rec = _record()
    rec["boundaries"][1][4] = "17_pixel_wall_passage"
    assert tool.compare(rec, _record())[0] == "rule only"


@pytest.mark.parametrize("change", ["frame", "pellet", "decided", "closing", "fewer", "n_decided", "missing", "extra", "span"])
def test_a_changed_boundary_pellet_or_status_is_different(tool, change):
    rec = _record()
    if change == "frame":
        rec["boundaries"][1][1] = 501
    elif change == "pellet":
        rec["boundaries"][1][2] = 3
    elif change == "decided":
        rec["boundaries"][1][3] = False
    elif change == "closing":
        rec["closing"] = None
    elif change == "fewer":
        rec["fewer_presentations"] = True
    elif change == "n_decided":
        rec["n_decided"] = 1
    elif change == "missing":
        del rec["boundaries"][1]
    elif change == "extra":
        rec["boundaries"].append([3, 950, None, False, ""])
    elif change == "span":
        rec["pellets"][1]["end"] = 901
    cat, diffs = tool.compare(rec, _record())
    assert cat == "different" and diffs


def test_the_script_compares_stored_results_without_running_anything(tool, tmp_path, capsys):
    ref, out = tmp_path / "ref", tmp_path / "out"
    ref.mkdir()
    out.mkdir()
    for vid in ("a1", "b2", "c3"):
        (ref / (vid + ".json")).write_text(json.dumps(_record()), encoding="utf-8")
    (out / "a1.json").write_text(json.dumps(_record()), encoding="utf-8")
    bad = _record()
    bad["boundaries"][0][1] = 99
    (out / "b2.json").write_text(json.dumps(bad), encoding="utf-8")
    code = tool.main(["--reference", str(ref), "--out", str(out), "--compare-only"])
    text = capsys.readouterr().out
    assert code == 1
    assert "a1 IDENTICAL" in text and "b2 DIFFERENT" in text and "c3 FAILED" in text
    assert "videos 3: identical 1, proof route only 0, rule only 0, different 1, failed 1" in text
    assert text.isascii()
    # a shard takes every N-th video
    assert tool.main(["--reference", str(ref), "--out", str(out), "--compare-only", "--shard", "0/3"]) == 0
    assert "videos 1:" in capsys.readouterr().out


def test_a_result_record_has_the_fields_the_reference_format_names(tool):
    from mousereach.segmentation.v3 import Boundary, Pellet, SegmentResult
    res = SegmentResult(boundaries=[Boundary(0, 100, 1, True, "why", "1_clean_pass"), Boundary(1, 500, None, True, "why", "1_clean_pass")],
                        closing_boundary=Boundary(1, 500, None, True, "why", "1_clean_pass"), fewer_presentations=False, n_decided_pellets=1,
                        pellets=[Pellet(1, True, 100, 500, "why", "a", "b", "read", 1)], n_frames=900, video_id="v")
    rec = tool.result_record(res, 2.04)
    assert rec["boundaries"] == [[0, 100, 1, True, "1_clean_pass"], [1, 500, None, True, "1_clean_pass"]] and rec["closing"] == [1, 500]
    assert rec["pellets"] == [dict(number=1, decided=True, start=100, end=500, proof="read", step=1)]
    assert json.loads(json.dumps(rec)) == rec

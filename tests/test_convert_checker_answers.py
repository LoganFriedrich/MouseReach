"""checker answers written the old way are converted to triage answers decided by the checkers."""
import hashlib
import json
from pathlib import Path

import pytest

from checker_answers_support import write_old_way, scratch_roots, S, docs, make_video, segment
from mousereach.checker_answers import convert
from mousereach.review import causal_review_io as io
from mousereach.review import triage_answers as ta

LABEL = ta.CHECKER_LABEL


@pytest.fixture
def records_root(tmp_path, monkeypatch):
    return scratch_roots(tmp_path, monkeypatch)


def _video(tmp_path):
    folder = make_video(tmp_path / "triage" / S)
    original = docs(folder)
    write_old_way(folder, 1, "untouched", None)
    write_old_way(folder, 2, "retrieved", [2000, 2015])
    return folder, original


def _hashes(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(root).rglob("*") if p.is_file()}


def _convert(folder, dry_run=False, where="the triage queue"):
    return convert.convert_video(S, dry_run=dry_run, places=[(where, folder)])


def test_a_dry_run_writes_nothing(tmp_path, records_root):
    folder, _ = _video(tmp_path)
    before = _hashes(tmp_path)
    rec = _convert(folder, dry_run=True)
    assert rec["converted"] == [1, 2] and _hashes(tmp_path) == before


def test_converted_to_a_record_and_the_algorithms_call_is_back(tmp_path, records_root):
    folder, original = _video(tmp_path)
    rec = _convert(folder)
    assert rec["converted"] == [1, 2] and rec["set_aside"] == [] and rec["kept_in"] and not rec["needs_results_rerun"]
    assert docs(folder) == original
    review = json.loads((folder / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    r2 = [r for r in review["segments"] if r["segment_num"] == 2][0]
    assert r2["reviewer"] == LABEL and r2["human"]["outcome"] == "retrieved"
    assert [c["call"] for c in r2["human"]["reach_calls"]] == ["causal", "miss"]
    assert (records_root / "reviews" / ("%s_causal_review.json" % S)).is_file()
    after = _hashes(tmp_path)
    again = _convert(folder)
    assert again["converted"] == [] and again["already"] == [1, 2] and _hashes(tmp_path) == after


def test_a_persons_answer_sets_the_segment_aside_and_leaves_its_block(tmp_path, records_root):
    folder, _ = _video(tmp_path)
    plain = make_video(tmp_path / "plain" / S)
    ta.save_answers(S, plain, [{"segment_num": 2, "outcome": "displaced_sa", "reach": (2300, 2310)}], answerer="a_person")
    (folder / ("%s_causal_review.json" % S)).write_bytes((plain / ("%s_causal_review.json" % S)).read_bytes())
    rec = _convert(folder)
    assert rec["converted"] == [1]
    assert [(x["segment_num"], x["why"]) for x in rec["set_aside"]] == [(2, ta.WHY_PERSON)]
    assert segment(folder, 2)["checkers"] and "checkers" not in segment(folder, 1)


def test_a_reach_that_is_gone_sets_the_segment_aside(tmp_path, records_root):
    folder = make_video(tmp_path / "triage" / S)
    write_old_way(folder, 2, "retrieved", [2001, 2015])
    rec = _convert(folder)
    assert rec["converted"] == [] and rec["set_aside"][0]["why"] == ta.WHY_REACH and segment(folder, 2)["checkers"]


def test_a_filed_video_is_listed_as_needing_its_results_step(tmp_path, records_root):
    folder, _ = _video(tmp_path)
    res = _convert(folder, where="filed")
    assert res["needs_results_rerun"]


def test_converted_answer_reads_as_decided_by_the_checkers_downstream(tmp_path, records_root):
    folder, _ = _video(tmp_path)
    _convert(folder)
    review = json.loads((folder / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    recs = {r["segment_num"]: r for r in review["segments"]}
    out = io.apply_review_overrides(docs(folder)[0], recs)
    seg = out["segments"][1]
    assert seg["outcome_source"] == "human_review" and seg["reviewed_by"] == LABEL

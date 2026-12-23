"""triage_answers.save_answers: answers given without a window are saved exactly as a person's, apart from the name."""
import hashlib
import json
from pathlib import Path

import pytest

from checker_answers_support import BOUNDS, S, make_video
from mousereach.review import causal_review_io as io
from mousereach.review import triage_answers as ta

LABEL = ta.CHECKER_LABEL


@pytest.fixture
def records_root(tmp_path, monkeypatch):
    """the lasting review copies and the index go to a temp folder"""
    root = tmp_path / "records"
    monkeypatch.setattr(io, "_default_index_dir", lambda: root)
    monkeypatch.setattr(io, "durable_review_dir", lambda: root / "reviews")
    return root


def _video(tmp_path, name="triage"):
    return make_video(tmp_path / name / S)


def _span(n):
    return (BOUNDS[n - 1], BOUNDS[n] - 1)


ANSWERS = [{"frames": _span(1), "outcome": "untouched", "reach": None},
           {"segment_num": 2, "outcome": "retrieved", "reach": (2000, 2015)},
           {"segment_num": 4, "outcome": "displaced_sa", "reach": (5700, 5712)}]


def _hashes(*roots):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for r in roots if r.exists()
            for p in Path(r).rglob("*") if p.is_file()}


def _review(folder):
    return json.loads((folder / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))


def _rec(folder, n):
    return [r for r in _review(folder)["segments"] if r["segment_num"] == n][0]


def test_review_file_lasting_copy_index_and_reach_calls(tmp_path, records_root):
    folder = _video(tmp_path)
    res = ta.save_answers(S, folder, ANSWERS, answerer=LABEL)
    assert res["could_not_run"] is None and res["set_aside"] == []
    assert [x["segment_num"] for x in res["saved"]] == [1, 2, 4]
    assert (records_root / "reviews" / ("%s_causal_review.json" % S)).is_file()
    index = json.loads((records_root / "causal_review_index.json").read_text(encoding="utf-8"))
    assert index["entries"]["%s__seg2" % S]["reviewer"] == LABEL
    rec = _rec(folder, 2)
    assert rec["reviewer"] == LABEL
    assert [(c["start"], c["call"]) for c in rec["human"]["reach_calls"]] == [(2000, "causal"), (2300, "miss")]
    assert [c["call"] for c in _rec(folder, 1)["human"]["reach_calls"]] == ["miss", "miss"]
    assert _rec(folder, 3)["answers"] == {"reviewed": False}


def test_same_record_as_a_persons_apart_from_name_and_time(tmp_path, records_root, monkeypatch):
    from mousereach.review.phone_triage.session import TriageSession   # noqa: F401  (the window's path is write_review below)
    checker = _video(tmp_path, "a")
    ta.save_answers(S, checker, ANSWERS[1:2], answerer=LABEL)
    mine = dict(_rec(checker, 2))
    monkeypatch.setattr(io, "durable_review_dir", lambda: tmp_path / "other" / "reviews")
    monkeypatch.setattr(io, "_default_index_dir", lambda: tmp_path / "other")
    person = _video(tmp_path, "b")
    algo = ta.load_algo_files(person, S)
    segs, _ = ta.build_segment_list(algo["segments"], algo["reaches"], algo["outcomes"], algo["assignments"])
    seg = segs[1]
    kind, cands = ta.segment_triage(seg, None)
    pick = ta.reach_choices(seg, None).ordered[0]
    pick = {"start": pick["start"], "end": pick["end"], "reach_id": pick["reach_id"]}
    rec = ta.triage_record(seg, kind, outcome_text="retrieved", reach_pick=pick, abnormal_ranges=[], notes="",
                           bounds={"start": pick["start"], "end": pick["end"]})
    ta.write_review(S, person, person, segs, {2: rec}, segments_data=algo["segments"])
    theirs = dict(_rec(person, 2))
    for r in (mine, theirs):
        r.pop("reviewer"), r.pop("reviewed_at")
    assert mine == theirs


def test_dry_run_writes_nothing(tmp_path, records_root):
    folder = _video(tmp_path)
    before = _hashes(tmp_path)
    res = ta.save_answers(S, folder, ANSWERS, answerer=LABEL, dry_run=True)
    assert len(res["saved"]) == 3 and res["path"] is None
    assert _hashes(tmp_path) == before


def test_a_persons_answer_is_never_written_over_and_the_others_are_saved(tmp_path, records_root):
    folder = _video(tmp_path)
    ta.save_answers(S, folder, [{"segment_num": 2, "outcome": "displaced_sa", "reach": (2300, 2310)}], answerer="a_person")
    res = ta.save_answers(S, folder, ANSWERS, answerer=LABEL)
    assert [x["segment_num"] for x in res["saved"]] == [1, 4]
    assert [(x["segment_num"], x["why"]) for x in res["set_aside"]] == [(2, ta.WHY_PERSON)]
    assert _rec(folder, 2)["reviewer"] == "a_person" and _rec(folder, 2)["human"]["outcome"] == "displaced_sa"


def test_the_checkers_may_replace_their_own_answer_and_the_same_answer_changes_nothing(tmp_path, records_root):
    folder = _video(tmp_path)
    ta.save_answers(S, folder, ANSWERS, answerer=LABEL)
    before = _hashes(tmp_path)
    again = ta.save_answers(S, folder, ANSWERS, answerer=LABEL)
    assert again["saved"] == [] and len(again["unchanged"]) == 3 and _hashes(tmp_path) == before
    res = ta.save_answers(S, folder, [{"segment_num": 2, "outcome": "displaced_sa", "reach": (2300, 2310)}], answerer=LABEL)
    assert [x["segment_num"] for x in res["saved"]] == [2]
    assert _rec(folder, 2)["human"]["outcome"] == "displaced_sa" and _rec(folder, 2)["reviewer"] == LABEL


@pytest.mark.parametrize("answer,why", [
    ({"frames": (1900, 3000), "outcome": "untouched", "reach": None}, ta.WHY_FRAMES),
    ({"segment_num": 2, "outcome": "retrieved", "reach": (2001, 2015)}, ta.WHY_REACH),
    ({"segment_num": 2, "outcome": "retrieved", "reach": None}, ta.WHY_REACH),
    ({"segment_num": 2, "outcome": "untouched", "reach": (2000, 2015)}, ta.WHY_REACH),
])
def test_an_answer_that_does_not_fit_is_set_aside(tmp_path, records_root, answer, why):
    folder = _video(tmp_path)
    res = ta.save_answers(S, folder, [answer], answerer=LABEL)
    assert [x["why"] for x in res["set_aside"]] == [why] and res["saved"] == []
    assert not (folder / ("%s_causal_review.json" % S)).exists()

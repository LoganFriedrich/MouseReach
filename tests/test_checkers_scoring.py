"""The checkers' scoring rule gives what the pilot's own scripts gave on the recorded gate, and holds at its edges."""
import random

import pytest

from mousereach.checkers import scoring
from checkers_support import FIX


def _b(x):
    return str(x) == "True"


@pytest.mark.parametrize("name", sorted(FIX["batches"]))
def test_first_stage_scores_as_the_pilot_scored(name):
    fb = FIX["batches"][name]
    sc = scoring.score(fb["key"], [fb["answers"][w] for w in ("W1", "W2", "W3")])
    assert len(sc["rows"]) == len(fb["scored"]) == 16
    for row, old in zip(sc["rows"], fb["scored"]):
        assert row["item"] == old["item"] and row["kind"] == old["kind"]
        assert row["unanimous"] == _b(old["unanimous"]), old
        assert row["outcome"] == old["outcome"] and row["reach"] == old["reach"]
        assert ("" if row["reach_start"] is None else str(row["reach_start"])) == old["reach_start"].split(".")[0]
        assert ("" if row["reach_end"] is None else str(row["reach_end"])) == old["reach_end"].split(".")[0]
        assert row["says"] == [old["W1"], old["W2"], old["W3"]]
        assert row["batch_passed"] == _b(old["batch_passed"]) and row["answered"] == _b(old["answered"])


def test_the_gate_as_measured_five_passed_forty_controls_agree_thirty_nine_answered():
    passed = answered = un = agree = 0
    for fb in FIX["batches"].values():
        sc = scoring.score(fb["key"], [fb["answers"][w] for w in ("W1", "W2", "W3")])
        passed += sc["passed"]
        answered += sum(r["answered"] for r in sc["rows"])
        u, a = scoring.control_agreement(sc["rows"], fb["key"])
        un, agree = un + u, agree + a
    assert (passed, un, agree, answered) == (5, 40, 40, 39)


def test_second_stage_scores_as_the_pilot_scored():
    fb = FIX["stage2"]["b09001"]
    sc = scoring.score(fb["key"], [fb["answers"][w] for w in ("S1", "S2")])
    for row, old in zip(sc["rows"], fb["scored"]):
        assert row["unanimous"] == _b(old["agreed"]) and row["outcome"] == old["outcome"] and row["reach"] == old["reach"]
        assert row["says"] == [old["S1"], old["S2"]]
        assert row["batch_passed"] == _b(old["batch_passed"]) and row["answered"] == _b(old["answered"])


def _key():
    return [dict(item="C01", kind="control", truth_outcome="retrieved", truth_reach="R2", reaches=[[10, 20], [30, 40]]),
            dict(item="C02", kind="case", truth_outcome="", truth_reach="", reaches=[[10, 20], [30, 40]])]


def _ans(c1, c2):
    f = lambda t: {"outcome": t[0], "causal_reach": t[1], "reason": "x"}
    return {"C01": f(c1), "C02": f(c2)}


def test_one_wrong_control_by_one_checker_fails_the_batch_and_nothing_is_answered():
    good, bad = ("retrieved", "R2"), ("retrieved", "R1")
    sc = scoring.score(_key(), [_ans(good, ("displaced", "r1")), _ans(good, ("Displaced_sa", "R1")), _ans(bad, ("displaced", "R1"))])
    assert sc["passed"] is False
    assert [r["answered"] for r in sc["rows"]] == [False, False]
    assert scoring.disputed(sc["rows"]) == []                    # a failed batch gives nothing, not even a dispute


def test_unanimous_needs_a_listed_reach_and_never_counts_cannot_tell():
    good = ("retrieved", "R2")
    for case in (("displaced", "R9"), ("cannot tell", "cannot tell"), ("retrieved", "cannot tell")):
        sc = scoring.score(_key(), [_ans(good, case)] * 3)
        assert sc["passed"] and not sc["rows"][1]["unanimous"] and not sc["rows"][1]["answered"]
        assert [r["item"] for r in scoring.disputed(sc["rows"])] == ["C02"]
    sc = scoring.score(_key(), [_ans(good, ("untouched", "R1"))] * 3)       # untouched: the reach is none whatever was written
    assert sc["rows"][1]["answered"] and sc["rows"][1]["reach"] == "none" and sc["rows"][1]["reach_start"] is None


def test_a_missing_row_is_never_scored():
    a = _ans(("retrieved", "R2"), ("displaced", "R1"))
    short = {"C01": a["C01"]}
    with pytest.raises(scoring.MissingAnswers) as e:
        scoring.score(_key(), [a, short, a])
    assert e.value.missing == {2: ["C02"]}


def test_dispute_text_names_two_candidates_and_never_who_said_what():
    k = dict(_key()[0])
    words = scoring.dispute_text(k, ["retrieved/R2", "retrieved/R2", "cannot tell/cannot tell"], random.Random(1))
    assert words.startswith("candidate outcomes: ") and " or " in words.split(";")[0] and "R1 or R2" in words
    assert "W1" not in words and "checker" not in words


def test_answer_rows_carry_the_columns_the_checker_answers_writer_reads():
    fb = FIX["batches"]["b00006"]
    sc = scoring.score(fb["key"], [fb["answers"][w] for w in ("W1", "W2", "W3")])
    rows = scoring.answer_rows("b00006", fb["key"], sc["rows"], scoring.STAGE_THREE)
    need = ("video", "seg_start", "seg_end", "kind", "batch", "outcome", "reach", "reach_start", "reach_end", "batch_passed", "answered")
    assert all(c in rows[0] for c in need)
    case = next(r for r in rows if r["kind"] == "case" and r["outcome"] != "untouched")
    assert case["stage"] == "three agreed" and case["unanimous"] is True and case["agreed"] == "" and case["reach_start"] != ""

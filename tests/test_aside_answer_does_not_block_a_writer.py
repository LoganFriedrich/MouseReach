"""A person's answer keeps a writer off a pellet exactly where the queue applies it.

WHY: after a re-cut an answer given on a stretch that is no pellet of the new
cuts (here: one old stretch, now two pellets) is applied nowhere; it stays in
the review file and its pellet is asked again. The writer of answers given
without a window (triage_answers.save_answers) looked for any person's answer
whose frames touch the pellet and refused it. The pellet was open and could not
be written: the answer was void for the queue and binding for the writer. Both
now ask the same test (causal_review_io.applied_answers).

Built under tmp_path with invented ids.
"""
import json

import pytest

from checker_answers_support import BOUNDS, S, make_video, scratch_roots
from mousereach.review import causal_review_io as io
from mousereach.review import triage_answers as ta
from mousereach.review.triage_status import triage_status

LABEL = ta.CHECKER_LABEL
# Both before the save, which carries the time it is made.
BEFORE, CUT_AT = "2020-01-01T09:00:00", "2020-01-02T09:00:00"
# The cuts a person saved at CUT_AT replaced these: pellets 1 and 2 were one stretch.
REPLACED = [BOUNDS[0]] + BOUNDS[2:]
OLD_STRETCH = (BOUNDS[0], BOUNDS[2] - 1)


@pytest.fixture
def records_root(tmp_path, monkeypatch):
    return scratch_roots(tmp_path, monkeypatch)


def _video(tmp_path):
    return make_video(tmp_path / "triage" / S, segmenter={
        "boundary_source": "human", "corrected_at": CUT_AT, "algo_boundaries": REPLACED})


def _rec(num, span, outcome="untouched", reach=None, when=BEFORE):
    return {"segment_num": num, "pellet_num": num, "reviewer": "reviewer-a", "reviewed_at": when,
            "segment_span": {"start": span[0], "end": span[1]},
            "human": {"outcome": outcome, "causal_reach": None if reach is None else
                      {"start": reach[0], "end": reach[1], "reach_id": 1}},
            "answers": {"reviewed": True}, "notes": ""}


def _write_review(folder, segments=(), aside=()):
    (folder / ("%s_causal_review.json" % S)).write_text(json.dumps({
        "type": "causal_review", "video_stem": S, "reviewer": "reviewer-a", "reviewed_at": BEFORE,
        "segments": list(segments), "unmatched_answers": list(aside)}), encoding="utf-8")


def _review(folder):
    return json.loads((folder / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))


def _open(folder):
    return sorted(triage_status(folder, S).unresolved)


def _asked(folder):
    seg = json.loads((folder / ("%s_segments.json" % S)).read_text(encoding="utf-8"))
    doc = io.effective_review(S, io.review_dirs(S, folder), seg)
    return io.recut_voided_segments(doc, io.segments_from_segmentation(seg), human_segmentation=True)


CHECKER_2 = [{"segment_num": 2, "outcome": "retrieved", "reach": (2000, 2015)}]


@pytest.mark.parametrize("kept_in", ["segments", "unmatched_answers"])
def test_an_answer_on_a_stretch_since_split_leaves_the_pellet_open_and_writable(tmp_path, records_root, kept_in):
    folder = _video(tmp_path)
    old = _rec(1, OLD_STRETCH)
    _write_review(folder, **({"segments": [old]} if kept_in == "segments" else {"aside": [old]}))
    assert _asked(folder) == {1, 2} and {1, 2} <= set(_open(folder))      # void for the queue

    res = ta.save_answers(S, folder, CHECKER_2, answerer=LABEL)
    assert res["could_not_run"] is None and res["set_aside"] == []
    assert [x["segment_num"] for x in res["saved"]] == [2]                # and not binding for the writer

    doc = _review(folder)
    new = [r for r in doc["segments"] if r["segment_num"] == 2][0]
    assert (new["reviewer"], new["human"]["outcome"]) == (LABEL, "retrieved")
    assert new["segment_span"] == {"start": BOUNDS[1], "end": BOUNDS[2] - 1}
    kept = [r for r in doc["unmatched_answers"] if r["segment_span"] == {"start": OLD_STRETCH[0], "end": OLD_STRETCH[1]}]
    assert len(kept) == 1                                                 # the person's answer stays on record
    assert (kept[0]["reviewer"], kept[0]["reviewed_at"], kept[0]["human"]["outcome"]) == ("reviewer-a", BEFORE, "untouched")
    lasting = json.loads((records_root / "reviews" / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    assert any(r["segment_span"] == kept[0]["segment_span"] for r in lasting["unmatched_answers"])
    assert 2 not in _open(folder) and 1 in _open(folder)                  # pellet 2 is answered, pellet 1 still asked
    assert _asked(folder) == {1}


def test_an_answer_applied_on_the_pellets_current_frames_is_not_open_and_refuses_the_checkers(tmp_path, records_root):
    folder = _video(tmp_path)
    span = (BOUNDS[1], BOUNDS[2] - 1)
    _write_review(folder, segments=[_rec(2, span, "displaced_sa", (2300, 2310))])
    assert _asked(folder) == set() and 2 not in _open(folder)
    before = (folder / ("%s_causal_review.json" % S)).read_bytes()
    res = ta.save_answers(S, folder, CHECKER_2, answerer=LABEL)
    assert res["saved"] == []
    assert [(x["segment_num"], x["why"]) for x in res["set_aside"]] == [(2, ta.WHY_PERSON)]
    assert (folder / ("%s_causal_review.json" % S)).read_bytes() == before


def test_an_agreeing_aside_answer_is_still_not_asked_and_the_applied_one_still_refuses(tmp_path, records_root):
    folder = _video(tmp_path)
    span = (BOUNDS[1], BOUNDS[2] - 1)
    _write_review(folder, segments=[_rec(2, span, "displaced_sa", (2300, 2310))],
                  aside=[_rec(2, (span[0] + 3, span[1] - 2), "displaced_sa", (2300, 2310), when="2019-12-01T09:00:00")])
    assert _asked(folder) == set() and 2 not in _open(folder)
    res = ta.save_answers(S, folder, CHECKER_2, answerer=LABEL)
    assert res["saved"] == [] and [x["why"] for x in res["set_aside"]] == [ta.WHY_PERSON]


def test_a_note_or_an_open_recheck_on_the_frames_still_keeps_the_checkers_off(tmp_path, records_root):
    folder = _video(tmp_path)
    span = (BOUNDS[1], BOUNDS[2] - 1)
    note = {"segment_num": 2, "segment_span": {"start": span[0], "end": span[1]}, "notes": "tail through the slit",
            "answers": {"reviewed": False}}
    _write_review(folder, segments=[note])
    res = ta.save_answers(S, folder, CHECKER_2, answerer=LABEL)
    assert res["saved"] == [] and [x["why"] for x in res["set_aside"]] == [ta.WHY_PERSON]

"""The checkers' answers for one video saved as triage answers, decided by the checkers (mousereach/checker_answers/apply.py).

What is pinned: only an agreed answer of a passed batch is saved, by the triage window's own save and under that name; each segment is saved or NOT
WRITTEN by itself; a person's word is never written over (an answer applied to no segment stays on record beside the new one); no algorithm file changes; the gate counts the answer; a leftover run marker is honoured;
files written the old way keep their reaches through a later assignment pass. The save itself is pinned in test_save_answers.py, the conversion of old
files in test_convert_checker_answers.py, the take-back in test_checker_answers_take_back.py.

Built under tmp_path with invented ids; nothing here touches a live folder or database.
"""
import hashlib
import json

import pytest

from mousereach import checker_answers
from mousereach.checker_answers import answers, apply
from mousereach.pipeline import fsutil

from checker_answers_support import (S, answer, docs, labels, make_video, marker_for, scratch_roots, write_old_way, write_table)


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


@pytest.fixture
def video(tmp_path, monkeypatch):
    scratch_roots(tmp_path, monkeypatch)
    return make_video(tmp_path / "proc")


def _open(folder):
    from mousereach.review.triage_status import triage_status
    return sorted(triage_status(folder, S).unresolved)


def _save(video, tmp_path, rows, stage=1, dry_run=False):
    table = write_table(tmp_path / "run" / "answers_all.csv", rows, stage=stage)
    return apply.save_rows(video, S, answers.load(table)["by_video"].get(S, []), dry_run=dry_run)


def _records(video):
    doc = json.loads((video / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    return {r["segment_num"]: r for r in doc["segments"] if r.get("reviewer")}


def _why(res):
    return {(x["seg_start"], x["why"]) for x in res["not_written"]}


def _review(video, *records):
    (video / ("%s_causal_review.json" % S)).write_text(json.dumps({"video_name": S, "segments": list(records)}), encoding="utf-8")


def test_agreed_answers_are_saved_as_triage_answers_and_no_algorithm_file_changes(video, tmp_path):
    algo = {p.name: p.read_bytes() for p in video.iterdir()}
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert [(w["segment_num"], w["outcome"], w["reach"]) for w in res["write"]] == [(1, "displaced_sa", [400, 412]), (3, "untouched", None)]
    assert res["not_written"] == [] and res["could_not_run"] is None
    recs = _records(video)
    assert {r["reviewer"] for r in recs.values()} == {"decided by the checkers"} and sorted(recs) == [1, 3]
    assert [(c["start"], c["call"]) for c in recs[1]["human"]["reach_calls"]] == [(200, "miss"), (400, "causal")]
    assert {n: (video / n).read_bytes() for n in algo} == algo
    assert _open(video) == [2, 4]


def test_a_dry_run_writes_nothing(video, tmp_path):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    assert len(_save(video, tmp_path, [answer(1, "retrieved", (200, 210))], dry_run=True)["write"]) == 1
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before


@pytest.mark.parametrize("row, why", [
    (dict(kind="control"), answers.WHY_CONTROL),
    (dict(passed=False), answers.WHY_BATCH_FAILED),
    (dict(agreed=False), answers.WHY_CANNOT_TELL),
    (dict(answered=False), answers.WHY_CANNOT_TELL),
])
def test_a_control_a_row_of_a_failed_batch_and_a_cannot_tell_are_never_written(video, tmp_path, row, why):
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412), **row), answer(3, "untouched")])
    assert [w["segment_num"] for w in res["write"]] == [3] and _why(res) == {(100, why)} and sorted(_records(video)) == [3]


@pytest.mark.parametrize("row, why", [
    (answer(1, "cannot tell"), answers.WHY_CANNOT_TELL),
    (answer(1, "eaten", (400, 412)), answers.WHY_OUTCOME),
    (answer(1, "retrieved"), answers.WHY_ROW),
    (answer(3, "untouched", (3800, 3811)), answers.WHY_ROW),
])
def test_a_row_that_is_no_answer_is_never_written(video, tmp_path, row, why):
    res = _save(video, tmp_path, [row])
    assert res["write"] == [] and [x["why"] for x in res["not_written"]] == [why]


def test_a_second_try_after_a_failed_batch_is_the_answer_and_two_different_answers_are_none(video, tmp_path):
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412), batch="b00006", passed=False),
                                  answer(1, "retrieved", (200, 210), batch="b00041"),
                                  answer(3, "untouched", batch="b00006"), answer(3, "retrieved", (3800, 3811), batch="b00041")])
    assert [(w["segment_num"], w["outcome"]) for w in res["write"]] == [(1, "retrieved")]
    assert _why(res) == {(3700, apply.WHY_TWO_ANSWERS)}


@pytest.mark.parametrize("frames", [dict(seg_end=1899), dict(seg_end=1901), dict(seg_start=101), dict(seg_start=90, seg_end=1890)])
def test_frames_that_are_not_exactly_a_segment_set_that_answer_aside_only(video, tmp_path, frames):
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412), **frames), answer(3, "untouched")])
    assert [w["segment_num"] for w in res["write"]] == [3] and _why(res) == {(frames.get("seg_start", 100), apply.WHY_FRAMES)}


def test_a_reaches_file_out_of_step_with_the_cuts_holds_back_the_other_answers_too(video, tmp_path):
    p = video / ("%s_reaches.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["segments"][0]["end_frame"] = 1895
    p.write_text(json.dumps(doc), encoding="utf-8")
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert res["write"] == [] and _why(res) == {(100, apply.WHY_FRAMES), (3700, apply.WHY_FILES)}


@pytest.mark.parametrize("reach", [(401, 412), (400, 411), (2000, 2015), (90, 99)])
def test_a_reach_that_is_not_exactly_one_detected_reach_of_the_segment_sets_that_answer_aside(video, tmp_path, reach):
    res = _save(video, tmp_path, [answer(1, "displaced", reach), answer(3, "untouched")])
    assert [w["segment_num"] for w in res["write"]] == [3] and _why(res) == {(100, apply.WHY_REACH)}


def test_a_persons_answer_note_or_open_question_keeps_the_checkers_off_the_segment(video, tmp_path):
    _review(video, {"segment_num": 1, "segment_span": {"start": 100, "end": 1899}, "human": {"outcome": "retrieved"}, "answers": {"reviewed": True}},
            {"segment_num": 2, "segment_span": {"start": 1900, "end": 3699}, "notes": "tail through the slit", "answers": {"reviewed": False}},
            {"segment_num": 3, "segment_span": {"start": 3700, "end": 5499}, "human": {"outcome": "triaged"},
             "answers": {"reviewed": False, "recheck": {"asked_at": "2026-12-01T10:00:00"}}})
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched"),
                                  answer(4, "displaced", (5600, 5610))])
    assert [w["segment_num"] for w in res["write"]] == [4]
    assert _why(res) == {(100, apply.WHY_PERSON), (1900, apply.WHY_PERSON), (3700, apply.WHY_RECHECK)}
    doc = json.loads((video / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    assert [r for r in doc["segments"] if r["segment_num"] == 1][0]["human"]["outcome"] == "retrieved"


def test_an_earlier_answer_that_is_applied_to_no_segment_does_not_keep_the_checkers_off_and_stays_on_record(video, tmp_path):
    # An answer binds where the queue applies it (causal_review_io.applied_answers); test_aside_answer_does_not_block_a_writer says why.
    (video / ("%s_causal_review.json" % S)).write_text(json.dumps({"video_name": S, "segments": [], "unmatched_answers": [
        {"segment_num": 7, "segment_span": {"start": 1500, "end": 2500}, "human": {"outcome": "untouched"}, "answers": {"reviewed": True}}]}),
        encoding="utf-8")
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched")])
    assert [w["segment_num"] for w in res["write"]] == [1, 2, 3] and res["not_written"] == []
    doc = json.loads((video / ("%s_causal_review.json" % S)).read_text(encoding="utf-8"))
    assert [(r["segment_span"], r["human"]["outcome"]) for r in doc["unmatched_answers"]] == [({"start": 1500, "end": 2500}, "untouched")]


@pytest.mark.parametrize("where", ["outcomes", "assignments"])
def test_a_persons_mark_saved_in_the_files_is_never_written_over(video, tmp_path, where):
    name = "%s_pellet_outcomes.json" % S if where == "outcomes" else "%s_reach_assignments.json" % S
    doc = json.loads((video / name).read_text(encoding="utf-8"))
    (doc["segments"][0] if where == "outcomes" else doc["reaches"][0])["human_verified"] = True
    (video / name).write_text(json.dumps(doc), encoding="utf-8")
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert res["write"] == [] and _why(res) == {(100, apply.WHY_PERSON)}


def test_a_segment_the_pipeline_decided_since_is_no_longer_open_and_is_not_written(video, tmp_path):
    p = video / ("%s_pellet_outcomes.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["segments"][2].update(outcome="untouched", flagged_for_review=False, stage="added_steps:incell_v1")
    p.write_text(json.dumps(doc), encoding="utf-8")
    res = _save(video, tmp_path, [answer(3, "retrieved", (3800, 3811)), answer(1, "displaced", (400, 412))])
    assert [w["segment_num"] for w in res["write"]] == [1] and _why(res) == {(3700, apply.WHY_NOT_OPEN)}


def test_a_bench_question_is_answered_and_the_sheets_score_is_not_changed(video, tmp_path):
    p = video / ("%s_pellet_outcomes.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["hand_scores"] = {"pellets": {"1": 2}, "verdict": "disagrees"}
    doc["segments"][0]["flag_reason"] = "bench disagreement: the sheet says retrieved; fell_through_all_committing_stages"
    p.write_text(json.dumps(doc), encoding="utf-8")
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412), bench=True)])
    assert [w["segment_num"] for w in res["write"]] == [1] and 1 not in _open(video)
    assert docs(video)[0]["hand_scores"] == {"pellets": {"1": 2}, "verdict": "disagrees"}


def test_a_video_open_in_a_review_window_could_not_run_and_nothing_is_written(video, tmp_path, monkeypatch):
    from mousereach.review import review_claims
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "somepc/someone")
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert res["write"] == [] and "open in a review window (somepc/someone)" in res["could_not_run"]
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before


def test_a_copy_of_the_review_that_cannot_be_read_could_not_run(video, tmp_path):
    (video / ("%s_causal_review.json" % S)).write_text("{not json", encoding="utf-8")
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert res["write"] == [] and res["could_not_run"]
    assert (video / ("%s_causal_review.json" % S)).read_text(encoding="utf-8") == "{not json"


def test_answers_of_another_video_are_not_this_videos(video, tmp_path):
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412), video="20200101_ABC9902_P1")])
    assert res["n_rows"] == 0 and res["write"] == [] and not (video / ("%s_causal_review.json" % S)).exists()


def test_the_gate_lets_a_fully_answered_video_move_on(video, tmp_path):
    from mousereach.watcher.review_gate import evaluate_gate, DECISION_CLEAN
    assert evaluate_gate(S, video)[0] != DECISION_CLEAN
    res = _save(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched"),
                                  answer(4, "displaced", (5600, 5610))])
    assert len(res["write"]) == 4 and _open(video) == []
    assert evaluate_gate(S, video)[0] == DECISION_CLEAN


# ---------------------------------------------------------------- a leftover run marker, and files written the old way

def test_without_a_marker_the_step_does_nothing(video):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    assert checker_answers.run_step_status(video, S) == {"said": None, "could_not_run": None, "written": 0, "not_written": {}}
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before


def test_the_step_saves_a_leftover_markers_rows_once(video, tmp_path):
    table = write_table(tmp_path / "run" / "answers_all.csv", [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015), passed=False)])
    (video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))).write_text(json.dumps(marker_for(table)), encoding="utf-8")
    status = checker_answers.run_step_status(video, S)
    assert status["written"] == 1 and status["not_written"] == {answers.WHY_BATCH_FAILED: 1}
    saved = (video / ("%s_causal_review.json" % S)).read_bytes()
    assert checker_answers.run_step_status(video, S)["written"] == 0
    assert (video / ("%s_causal_review.json" % S)).read_bytes() == saved


def test_the_marker_is_a_run_marker_and_never_a_bundles_file(tmp_path):
    name = "%s%s" % (S, checker_answers.MARKER_SUFFIX)
    assert name == "%s_run_checker_answers.json" % S and fsutil.is_run_marker(name, S)
    assert fsutil.without_run_markers([name, "%s_segments.json" % S], S) == ["%s_segments.json" % S]
    (tmp_path / name).write_text("{}", encoding="utf-8")
    assert fsutil.remove_run_markers(tmp_path, S) == [name]


def test_a_marker_that_cannot_be_read_could_not_run_and_never_raises(video):
    (video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))).write_text("{not json", encoding="utf-8")
    status = checker_answers.run_step_status(video, S)
    assert "cannot be read" in status["could_not_run"] and status["written"] == 0


def test_a_later_pass_of_the_assignment_step_keeps_the_reaches_of_a_file_written_the_old_way(video, tmp_path):
    write_old_way(video, 1, "displaced_sa", (400, 412))
    fresh = make_video(tmp_path / "fresh")
    (video / ("%s_reach_assignments.json" % S)).write_bytes((fresh / ("%s_reach_assignments.json" % S)).read_bytes())
    said = checker_answers.run_step_status(video, S)["said"]
    assert "put back" in said and labels(video, 1) == [(200, "miss", False), (400, "causal_displaced_sa", True)]
    assert checker_answers.run_step_status(video, S)["said"] is None


# ---------------------------------------------------------------- the answers table

def test_the_table_is_read_from_a_file_or_from_a_folder_of_runs(tmp_path):
    a = write_table(tmp_path / "runs" / "sets_used" / "answers_all.csv", [answer(1, "untouched")])
    b = write_table(tmp_path / "runs" / "stage2" / "answers_all.csv", [answer(2, "retrieved", (2000, 2015), batch="b09001")], stage=2)
    one = answers.load(a)
    assert [r["stage"] for r in one["by_video"][S]] == ["three agreed"] and one["files"][0]["sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    both = answers.load(tmp_path / "runs")
    assert [(r["seg_start"], r["stage"], r["file"]) for r in both["by_video"][S]] == [(100, "three agreed", str(a)), (1900, "two stronger agreed", str(b))]
    assert answers.load(tmp_path / "runs" / "stage2")["files"][0]["path"] == str(b)


def test_a_table_of_another_shape_is_refused_whole(tmp_path):
    p = tmp_path / "answers_all.csv"
    p.write_text("video,segment,outcome\n%s,1,retrieved\n" % S, encoding="utf-8")
    with pytest.raises(ValueError, match="no column"):
        answers.load(p)
    with pytest.raises(ValueError, match="no answers_all.csv"):
        answers.load(tmp_path / "nowhere_made" if (tmp_path / "nowhere_made").mkdir() is None else None)


def test_a_row_whose_stage_cannot_be_told_is_no_answer(tmp_path):
    row = dict(answers._row({"video": S, "seg_start": "100", "seg_end": "1900", "kind": "case", "batch": "b1", "outcome": "untouched", "reach": "none",
                             "reach_start": "", "reach_end": "", "batch_passed": "True", "answered": "True"}, "f", "0" * 64))
    assert row["stage"] is None and answers.row_refusal(row)[0] == answers.WHY_NO_STAGE

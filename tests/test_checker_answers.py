"""The answers of the checkers, written into a video's own files as DECIDED BY CHECKERS (mousereach/checker_answers).

What is pinned:
  * an answer is written only when its row is a case of a passed batch on which the checkers agreed, its frames are exactly a segment of the video's
    files, its reach is exactly one detected reach of that segment (none for untouched), its outcome is one the pipeline writes, and the segment is
    still open by the tool's own rule (review/triage_status: the real one runs here);
  * a segment a person answered, marked or asks "are you sure?" about is never touched;
  * a bench / hand-score question is written like any other, its block says so, and the hand-score check leaves it alone afterwards;
  * a control row, a row of a failed batch and a "cannot tell" are never written; an answer that no longer fits its segment is set aside by itself
    and the others are written; nothing is written for a video whose own files disagree; a video open in a review window could not run; every refusal is recorded per segment (NOT WRITTEN: reason);
  * what is written is its own source: a ``checkers`` block with the stage, the batch, the answers file's sha256, the previous call, the date and
    the writer's version; never a review record, never a person's mark, no algorithm version raised, the replaced files kept;
  * the marker is a run marker, is taken once per outcomes file, and a later pass of the assignment step does not lose the reaches;
  * the written files are what a person-free pipeline expects: the gate lets a fully answered video move on, and the added steps see only what is
    still open.
How the calls read downstream is pinned in test_checker_answers_read_downstream.py, the take-back in test_checker_answers_take_back.py.

Built under tmp_path with invented ids; nothing here touches a live folder or database.
"""
import hashlib
import json

import pytest

from mousereach import added_steps, checker_answers
from mousereach.checker_answers import answers, apply
from mousereach.pipeline import fsutil

from checker_answers_support import S, BOUNDS, answer, docs, labels, make_video, marker_for, segment, write_table


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


@pytest.fixture
def video(tmp_path, monkeypatch):
    """the video's files in a scratch Processing folder; the review queues, the durable review store and the ground-truth index are scratch too"""
    import mousereach.review.causal_review_io as crio
    from mousereach.config import Paths
    review = tmp_path / "nas" / "Processing" / "Review"
    for name, p in (("REVIEW_ROOT", review), ("TRIAGE_REVIEW", review / "triage"), ("DEEP_REVIEW", review / "deep_review"),
                    ("PROCESSING", tmp_path / "proc")):
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, p, raising=False)
    monkeypatch.setattr(crio, "_GT_INDEX_CACHE", {})
    monkeypatch.setattr(crio, "_default_index_dir", lambda: tmp_path / "review_records")
    import mousereach.archive.core as ac
    monkeypatch.setattr(ac, "get_archive_destination", lambda stem: tmp_path / "nas" / "Analyzed" / "PRJ" / "C01")
    return make_video(tmp_path / "proc")


def _open(folder):
    from mousereach.review.triage_status import triage_status
    return sorted(triage_status(folder, S).unresolved)


def _write(video, tmp_path, rows, stage=1, **marker):
    table = write_table(tmp_path / "run" / "answers_all.csv", rows, stage=stage)
    return apply.write_answers(video, S, marker_for(table, **marker)), table


def _review(video, *records):
    (video / ("%s_causal_review.json" % S)).write_text(json.dumps({"video_name": S, "segments": list(records)}), encoding="utf-8")


def _why(summary):
    return {(x["seg_start"], x["why"]) for x in summary["not_written"]}


# ---------------------------------------------------------------- what is written

def test_an_agreed_answer_of_a_passed_batch_is_written_as_decided_by_checkers(video, tmp_path):
    out0, asg0 = docs(video)
    assert _open(video) == [1, 2, 3, 4]
    summary, table = _write(video, tmp_path, [answer(1, "displaced", (400, 412), label="R2"), answer(3, "untouched")])
    assert [(w["segment_num"], w["outcome"], w["reach"]) for w in summary["written"]] == [(1, "displaced_sa", [400, 412]), (3, "untouched", None)]
    assert summary["not_written"] == [] and summary["could_not_run"] is None
    s1 = segment(video, 1)
    assert (s1["outcome"], s1["flagged_for_review"], s1["stage"]) == ("displaced_sa", False, "checkers:three_agreed") and "flag_reason" not in s1
    block = s1["checkers"]
    assert block["decided_by"] == "decided by the checkers" and block["stage"] == "three agreed" and block["batch"] == "b00006" and block["item"] == "C01"
    assert block["answers_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest() and block["answers_file"] == str(table)
    assert block["outcome_said"] == "displaced" and block["reach"] == [400, 412] and block["reach_label"] == "R2"
    assert block["segment_frames"] == [BOUNDS[0], BOUNDS[1]] and block["writer_version"] == checker_answers.WRITER_VERSION
    assert block["written_at"][:2] == "20"                                                       # the date
    assert block["before"]["outcome"] == "triaged" and block["before"]["flag_reason"] == "fell_through_all_committing_stages"       # the previous call
    assert [(r["start_frame"], r["label"]) for r in block["before"]["reaches"]] == [(200, "triaged"), (400, "triaged")]
    assert labels(video, 1) == [(200, "miss", False), (400, "causal_displaced_sa", True)]
    s3 = segment(video, 3)
    assert (s3["outcome"], s3["checkers"]["reach"], s3["checkers"]["reach_label"]) == ("untouched", None, None)
    assert labels(video, 3) == [(3800, "miss", False)]
    out, asg = docs(video)
    assert out["checker_answers"] is True and asg["checker_answers"] is True                    # the file-level marker
    assert all(r.get("checkers") is True for r in asg["reaches"] if r["segment_num"] in (1, 3))
    assert not any("checkers" in r for r in asg["reaches"] if r["segment_num"] in (2, 4))
    assert segment(video, 2) == [s for s in out0["segments"] if s["segment_num"] == 2][0]        # a segment with no answer is as it was
    assert _open(video) == [2, 4]                                                                # by the tool's own rule the two have left the queue


def test_no_algorithm_version_is_raised_and_the_writers_own_version_is_recorded(video, tmp_path):
    _write(video, tmp_path, [answer(1, "retrieved", (200, 210))])
    out, asg = docs(video)
    assert (out["detector_version"], asg["version"]) == ("6.1.0", "2.1.0")                       # not a call of the outcome detector or the assignment
    run = out["checker_answers_run"]
    assert run["writer_version"] == checker_answers.WRITER_VERSION and run["written"] == 1 and run["segments_written"] == [1]
    assert run["answers_files"][0]["sha256"] == segment(video, 1)["checkers"]["answers_sha256"]
    assert "added_steps_run" not in out and not added_steps.already_ran(video, S)                # nor a turn of the added steps


def test_it_is_never_a_review_record_and_never_a_persons_mark(video, tmp_path):
    from mousereach.watcher.review_routing import is_person_file
    _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert not list(video.glob("*_causal_review.json")) and not (tmp_path / "review_records").exists()
    for name in ("%s_pellet_outcomes.json" % S, "%s_reach_assignments.json" % S):
        assert not is_person_file(video / name, S)
        text = (video / name).read_text(encoding="utf-8")
        assert not any(k in text for k in ("human_verified", "human_corrected", "triage_cleared", "human_review"))


def test_the_files_replaced_are_kept_first(video, tmp_path):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    kept = tmp_path / "nas" / "Processing" / "_archived"
    assert summary["kept_in"].startswith(str(kept / "outcomes_before_checker_answers_"))
    for name in ("%s_pellet_outcomes.json" % S, "%s_reach_assignments.json" % S):
        assert (kept / summary["kept_in"].split("_archived")[1].strip("\\/") / name).read_bytes() == before[name]


def test_when_the_copy_cannot_be_kept_nothing_is_written(video, tmp_path, monkeypatch):
    import mousereach.added_steps.apply as steps_apply
    before = {p.name: p.read_bytes() for p in video.iterdir()}

    def no_room(files, seg, archive_dir=None):
        raise OSError("no room")
    monkeypatch.setattr(steps_apply, "_keep_copies", no_room)
    (video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))).write_text(json.dumps(marker_for(
        write_table(tmp_path / "run" / "answers_all.csv", [answer(1, "displaced", (400, 412))]))), encoding="utf-8")
    status = checker_answers.run_step_status(video, S)                                           # the step never raises
    assert "no room" in status["could_not_run"] and status["written"] == 0
    out, asg = docs(video)
    assert out.pop("checker_answers_could_not_run")["cause"].endswith("no room")
    assert out == json.loads(before["%s_pellet_outcomes.json" % S])
    assert (video / ("%s_reach_assignments.json" % S)).read_bytes() == before["%s_reach_assignments.json" % S]


def test_the_checkers_displaced_is_the_pipelines_displaced_sa_and_retrieved_and_untouched_are_themselves(video, tmp_path):
    _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched")])
    assert [segment(video, n)["outcome"] for n in (1, 2, 3)] == ["displaced_sa", "retrieved", "untouched"]
    assert labels(video, 2) == [(2000, "causal_retrieved", True), (2300, "miss", False)]


def test_an_interaction_frame_is_kept_only_inside_the_named_reach(video, tmp_path):
    _write(video, tmp_path, [answer(2, "retrieved", (2000, 2015)), answer(4, "displaced", (5700, 5712))])
    assert segment(video, 2)["interaction_frame"] == 2010                                        # inside 2000-2015: it stays
    assert segment(video, 4)["interaction_frame"] is None                                        # 5605 is in the other reach: never an invented frame
    assert segment(video, 4)["checkers"]["before"]["interaction_frame"] == 5605


def test_a_segment_open_only_for_its_reach_is_answered_too(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(4, "displaced", (5600, 5610))])
    assert len(summary["written"]) == 1 and labels(video, 4) == [(5600, "causal_displaced_sa", True), (5700, "miss", False)]
    assert segment(video, 4)["checkers"]["before"]["outcome"] == "displaced_sa" and 4 not in _open(video)


def test_two_stronger_checkers_agreeing_at_the_second_stage_are_recorded_as_that_stage(video, tmp_path):
    _write(video, tmp_path, [answer(1, "retrieved", (200, 210), batch="b09001")], stage=2)
    s1 = segment(video, 1)
    assert s1["checkers"]["stage"] == "two stronger agreed" and s1["stage"] == "checkers:two_stronger_agreed" and s1["checkers"]["batch"] == "b09001"


# ---------------------------------------------------------------- rows that are no answer

@pytest.mark.parametrize("row, why", [
    (dict(kind="control"), answers.WHY_CONTROL),
    (dict(passed=False), answers.WHY_BATCH_FAILED),
    (dict(agreed=False), answers.WHY_CANNOT_TELL),
    (dict(answered=False), answers.WHY_CANNOT_TELL),
])
def test_a_control_a_row_of_a_failed_batch_and_a_cannot_tell_are_never_written(video, tmp_path, row, why):
    out0, asg0 = docs(video)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), **row), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3] and _why(summary) == {(100, why)}
    assert segment(video, 1) == out0["segments"][0] and labels(video, 1) == [(200, "triaged", False), (400, "triaged", False)]
    recorded = docs(video)[0]["checker_answers_run"]["not_written"]
    assert [(x["seg_start"], x["seg_end"], x["why"]) for x in recorded] == [(100, 1900, why)] and recorded[0]["reason"]


def test_the_words_cannot_tell_as_an_outcome_are_never_written(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(1, "cannot tell")])
    assert summary["written"] == [] and _why(summary) == {(100, answers.WHY_CANNOT_TELL)}


def test_an_outcome_the_pipeline_does_not_write_is_never_written(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(1, "eaten", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, answers.WHY_OUTCOME)} and segment(video, 1)["outcome"] == "triaged"


def test_a_touched_answer_without_a_reach_and_an_untouched_one_with_a_reach_are_never_written(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(1, "retrieved"), answer(3, "untouched", (3800, 3811))])
    assert summary["written"] == [] and _why(summary) == {(100, answers.WHY_ROW), (3700, answers.WHY_ROW)}


def test_a_second_try_after_a_failed_batch_is_the_answer_and_two_different_answers_are_none(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), batch="b00006", passed=False),
                                         answer(1, "retrieved", (200, 210), batch="b00041")])
    assert [(w["segment_num"], w["outcome"], w["batch"]) for w in summary["written"]] == [(1, "retrieved", "b00041")]
    make_video(video)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), batch="b00006"), answer(1, "retrieved", (200, 210), batch="b00041"),
                                         answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3] and _why(summary) == {(100, apply.WHY_TWO_ANSWERS)}
    assert segment(video, 1)["outcome"] == "triaged"


# ---------------------------------------------------------------- answers that do not fit the video's files

@pytest.mark.parametrize("frames", [dict(seg_end=1899), dict(seg_end=1901), dict(seg_start=101), dict(seg_start=90, seg_end=1890)])
def test_an_answer_whose_frames_are_no_segment_is_set_aside_and_the_others_are_written(video, tmp_path, frames):
    out0, asg0 = docs(video)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), **frames), answer(3, "untouched")])
    assert summary["could_not_run"] is None and [w["segment_num"] for w in summary["written"]] == [3]
    assert _why(summary) == {(frames.get("seg_start", 100), apply.WHY_FRAMES)}
    assert segment(video, 1) == out0["segments"][0] and labels(video, 1) == [(200, "triaged", False), (400, "triaged", False)]
    assert 1 in _open(video) and 3 not in _open(video)          # the set-aside segment is still a person's


def test_after_a_boundary_is_added_only_the_split_segments_answer_is_set_aside(video, tmp_path):
    """The segments after the new cut are numbered one higher and are still the same footage."""
    cuts = [100, 1000, 1900, 3700, 5500, 7300]
    for name, key in (("%s_reaches.json", None), ("%s_pellet_outcomes.json", None), ("%s_reach_assignments.json", None)):
        p = video / (name % S)
        doc = json.loads(p.read_text(encoding="utf-8"))
        for rec in (doc.get("segments") or []) + (doc.get("reaches") or []):
            n = rec.get("segment_num")
            if n and n >= 2:
                rec["segment_num"] = n + 1
        if "n_segments" in doc:
            first = doc["segments"][0]
            doc["segments"][0:1] = [dict(first, end_frame=1000), dict(first, segment_num=2, start_frame=1000, reaches=[])]
            doc["n_segments"] = 5
        elif "detector_version" in doc:
            doc["segments"].insert(1, dict(doc["segments"][0], segment_num=2))
        p.write_text(json.dumps(doc), encoding="utf-8")
    p = video / ("%s_segments.json" % S)
    p.write_text(json.dumps(dict(json.loads(p.read_text(encoding="utf-8")), boundaries=cuts)), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3, 4] and _why(summary) == {(100, apply.WHY_FRAMES)}
    assert segment(video, 1)["outcome"] == "triaged" and segment(video, 3)["outcome"] == "retrieved"


def test_answers_given_on_other_cuts_altogether_write_nothing(video, tmp_path):
    before = docs(video)[1]
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), seg_start=150, seg_end=1950),
                                           answer(3, "untouched", seg_start=3750, seg_end=5550)])
    assert summary["written"] == [] and _why(summary) == {(150, apply.WHY_FRAMES), (3750, apply.WHY_FRAMES)}
    assert docs(video)[1] == before


def test_an_outcomes_file_without_the_segment_writes_nothing_for_the_video(video, tmp_path):
    p = video / ("%s_pellet_outcomes.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    del doc["segments"][0]
    p.write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_FRAMES), (3700, apply.WHY_FILES)}


def test_a_reaches_file_that_stores_the_segment_with_other_frames_does_not_fit(video, tmp_path):
    p = video / ("%s_reaches.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["segments"][0]["end_frame"] = 1895
    p.write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_FRAMES)}


def test_a_reaches_file_out_of_step_with_the_cuts_holds_back_the_other_answers_too(video, tmp_path):
    p = video / ("%s_reaches.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["segments"][0]["end_frame"] = 1895
    p.write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_FRAMES), (3700, apply.WHY_FILES)}


@pytest.mark.parametrize("reach", [(401, 412), (400, 411), (2000, 2015), (90, 99)])
def test_an_answer_naming_no_detected_reach_of_the_segment_is_set_aside_and_the_others_are_written(video, tmp_path, reach):
    """also a reach of the pellet before or after (the batches show reaches that start just before the segment)"""
    asg1 = labels(video, 1)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", reach), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3] and _why(summary) == {(100, apply.WHY_REACH)}
    assert labels(video, 1) == asg1 and segment(video, 1)["outcome"] == "triaged"


def test_two_detected_reaches_with_the_same_frames_are_not_exactly_one(video, tmp_path):
    p = video / ("%s_reach_assignments.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["reaches"].append(dict(doc["reaches"][1], reach_id=99))
    p.write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_REACH)}


# ---------------------------------------------------------------- a person's word, and what is no longer open

def test_a_segment_a_person_answered_is_never_touched_and_the_others_are_written(video, tmp_path):
    _review(video, {"segment_num": 1, "segment_span": {"start": 100, "end": 1899}, "human": {"outcome": "retrieved"}, "answers": {"reviewed": True}})
    out0, _a = docs(video)
    assert _open(video) == [2, 3, 4]
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3] and _why(summary) == {(100, apply.WHY_PERSON)}
    assert segment(video, 1) == out0["segments"][0] and labels(video, 1) == [(200, "triaged", False), (400, "triaged", False)]


def test_an_earlier_answer_a_recut_could_not_place_still_keeps_the_checkers_off_its_frames(video, tmp_path):
    (video / ("%s_causal_review.json" % S)).write_text(json.dumps({"video_name": S, "segments": [], "unmatched_answers": [
        {"segment_num": 7, "segment_span": {"start": 1500, "end": 2500}, "human": {"outcome": "untouched"}, "answers": {"reviewed": True}}]}),
        encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [3]
    assert _why(summary) == {(100, apply.WHY_PERSON), (1900, apply.WHY_PERSON)}


def test_a_persons_note_keeps_the_checkers_off_the_segment(video, tmp_path):
    _review(video, {"segment_num": 1, "segment_span": {"start": 100, "end": 1899}, "notes": "tail through the slit", "answers": {"reviewed": False}})
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_PERSON)}


def test_an_open_are_you_sure_is_never_closed_by_the_checkers(video, tmp_path):
    _review(video, {"segment_num": 1, "segment_span": {"start": 100, "end": 1899}, "human": {"outcome": "triaged"},
                    "answers": {"reviewed": False, "recheck": {"asked_at": "2026-12-01T10:00:00"}}})
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_RECHECK)} and 1 in _open(video)


@pytest.mark.parametrize("where", ["outcomes", "assignments"])
def test_a_persons_mark_saved_in_the_files_is_never_written_over(video, tmp_path, where):
    name = "%s_pellet_outcomes.json" % S if where == "outcomes" else "%s_reach_assignments.json" % S
    doc = json.loads((video / name).read_text(encoding="utf-8"))
    (doc["segments"][0] if where == "outcomes" else doc["reaches"][0])["human_verified"] = True
    (video / name).write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_PERSON)}
    assert "human_verified" in (video / name).read_text(encoding="utf-8")


def test_a_segment_the_pipeline_decided_since_is_no_longer_open_and_is_not_written(video, tmp_path):
    p = video / ("%s_pellet_outcomes.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["segments"][2].update(outcome="untouched", flagged_for_review=False, stage="added_steps:incell_v1")
    p.write_text(json.dumps(doc), encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(3, "retrieved", (3800, 3811)), answer(1, "displaced", (400, 412))])
    assert [w["segment_num"] for w in summary["written"]] == [1] and _why(summary) == {(3700, apply.WHY_NOT_OPEN)}
    assert segment(video, 3)["outcome"] == "untouched" and "checkers" not in segment(video, 3)


@pytest.mark.parametrize("how", ["flag", "row"])
def test_a_bench_or_hand_score_question_is_written_as_decided_by_checkers(video, tmp_path, how):
    p = video / ("%s_pellet_outcomes.json" % S)
    doc = json.loads(p.read_text(encoding="utf-8"))
    reason = "bench disagreement: the sheet says retrieved; fell_through_all_committing_stages"
    doc["hand_scores"] = {"pellets": {"1": 2}, "verdict": "disagrees"}
    if how == "flag":
        doc["segments"][0]["flag_reason"] = reason
    p.write_text(json.dumps(doc), encoding="utf-8")
    out0, _a = docs(video)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), bench=(how == "row")), answer(3, "untouched")])
    assert [w["segment_num"] for w in summary["written"]] == [1, 3] and not summary["not_written"]
    seg = segment(video, 1)
    assert (seg["outcome"], seg["flagged_for_review"], seg["stage"]) == ("displaced_sa", False, "checkers:three_agreed") and "flag_reason" not in seg
    assert seg["checkers"]["hand_score_question"] is True and checker_answers.decided_by_checkers(seg)
    assert seg["checkers"]["before"]["flag_reason"] == out0["segments"][0].get("flag_reason")   # the question that was open is kept
    assert not any(seg.get(k) for k in ("human_verified", "human_corrected", "triage_cleared"))    # never a person's answer
    assert "hand_score_question" not in segment(video, 3)["checkers"]
    assert docs(video)[0]["hand_scores"] == {"pellets": {"1": 2}, "verdict": "disagrees"}         # the sheet's score is not changed


def test_a_video_open_in_a_review_window_could_not_run_and_nothing_is_written(video, tmp_path, monkeypatch):
    from mousereach.review import review_claims
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "somepc/someone")
    out_path = video / ("%s_pellet_outcomes.json" % S)
    out0, asg0 = docs(video)
    mtime0 = out_path.stat().st_mtime
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and "open in a review window (somepc/someone)" in summary["could_not_run"]
    out, asg = docs(video)
    assert "review window" in out.pop("checker_answers_could_not_run")["cause"] and (out, asg) == (out0, asg0)
    assert out_path.stat().st_mtime == mtime0 and "checker_answers_run" not in out


def test_a_copy_of_the_review_that_cannot_be_read_could_not_run(video, tmp_path):
    (video / ("%s_causal_review.json" % S)).write_text("{not json", encoding="utf-8")
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412))])
    assert summary["written"] == [] and "causal_review.json could not be read" in summary["could_not_run"]
    assert segment(video, 1)["outcome"] == "triaged"                                             # what a person said in it cannot be told


def test_a_video_that_was_cut_again_on_the_way_gets_no_answer(video, tmp_path):
    out0, asg0 = docs(video)
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")], starts_at="segmentation")
    assert summary["written"] == [] and _why(summary) == {(100, apply.WHY_RECUT), (3700, apply.WHY_RECUT)}
    out, asg = docs(video)
    assert out.pop("checker_answers_run")["starts_at"] == "segmentation" and (out, asg) == (out0, asg0)


def test_answers_of_another_video_are_not_this_videos(video, tmp_path):
    summary, _t = _write(video, tmp_path, [answer(1, "displaced", (400, 412), video="20200101_ABC9902_P1")])
    assert summary["n_rows"] == 0 and summary["written"] == [] and segment(video, 1)["outcome"] == "triaged"


# ---------------------------------------------------------------- the pipeline step and its marker

def _marker(video, tmp_path, rows, **kw):
    m = video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))
    m.write_text(json.dumps(marker_for(write_table(tmp_path / "run" / "answers_all.csv", rows), **kw)), encoding="utf-8")
    return m


def test_without_a_marker_the_step_does_nothing(video):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    assert checker_answers.run_step_status(video, S) == {"said": None, "could_not_run": None, "written": 0, "not_written": {}}
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before


def test_the_step_writes_a_markers_rows_once_and_says_what_it_did(video, tmp_path):
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015), passed=False)])
    status = checker_answers.run_step_status(video, S)
    assert status["written"] == 1 and status["not_written"] == {answers.WHY_BATCH_FAILED: 1} and "1 segment(s) written as decided by checkers" in status["said"]
    record = docs(video)[0]["checker_answers_run"]
    again = checker_answers.run_step_status(video, S)                                            # a retry, a restart: the same outcomes file, the same marker
    assert again["written"] == 0 and docs(video)[0]["checker_answers_run"] == record
    assert [x["why"] for x in record["not_written"]] == [answers.WHY_BATCH_FAILED]               # not overwritten by "no longer open"


def test_the_marker_is_a_run_marker_and_never_a_bundles_file(tmp_path):
    name = "%s%s" % (S, checker_answers.MARKER_SUFFIX)
    assert name == "%s_run_checker_answers.json" % S and fsutil.is_run_marker(name, S)
    assert fsutil.without_run_markers([name, "%s_segments.json" % S], S) == ["%s_segments.json" % S]         # never carried out of Processing
    (tmp_path / name).write_text("{}", encoding="utf-8")
    assert fsutil.remove_run_markers(tmp_path, S) == [name]                                      # filed or back in a queue: the run has ended
    from mousereach.watcher.review_routing import is_machine_output
    assert is_machine_output(S, name)                                                            # a stale one never blocks a return as "a person's file"


def test_a_marker_that_cannot_be_read_could_not_run_and_never_raises(video):
    (video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))).write_text("{not json", encoding="utf-8")
    out0, asg0 = docs(video)
    status = checker_answers.run_step_status(video, S)
    assert "cannot be read" in status["could_not_run"] and status["written"] == 0
    out, asg = docs(video)
    out.pop("checker_answers_could_not_run")
    assert (out, asg) == (out0, asg0)


def test_a_later_pass_of_the_assignment_step_keeps_the_reaches_the_checkers_named(video, tmp_path):
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    checker_answers.run_step_status(video, S)
    fresh = make_video(tmp_path / "fresh")                                                       # the assignment step writes its file anew, with its own calls
    (video / ("%s_reach_assignments.json" % S)).write_bytes((fresh / ("%s_reach_assignments.json" % S)).read_bytes())
    assert _open(video) == [1, 2, 4]                                                             # until the reach is put back the pellet looks open again
    (video / ("%s%s" % (S, checker_answers.MARKER_SUFFIX))).unlink()                             # also on a pass with no marker (a return from triage)
    said = checker_answers.run_step_status(video, S)["said"]
    assert "put back" in said and labels(video, 1) == [(200, "miss", False), (400, "causal_displaced_sa", True)]
    assert docs(video)[1]["checker_answers"] is True and _open(video) == [2, 4]
    assert checker_answers.run_step_status(video, S)["said"] is None                             # already agrees: no write


def test_a_new_outcomes_file_takes_the_marker_again_and_the_rules_decide(video, tmp_path):
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412))])
    checker_answers.run_step_status(video, S)
    make_video(video)                                                                            # the outcome step ran again: a new file, no record of a run
    assert checker_answers.run_step_status(video, S)["written"] == 1 and segment(video, 1)["outcome"] == "displaced_sa"


# ---------------------------------------------------------------- what a person-free pipeline expects

def test_the_gate_lets_a_fully_answered_video_move_on(video, tmp_path):
    from mousereach.watcher.review_gate import evaluate_gate, DECISION_CLEAN
    from mousereach.review.triage_status import triage_status
    decision, _reason, _st = evaluate_gate(S, video)
    assert decision != DECISION_CLEAN                                                            # four open pellets: held for a person
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(2, "retrieved", (2000, 2015)), answer(3, "untouched"),
                              answer(4, "displaced", (5600, 5610))])
    assert checker_answers.run_step_status(video, S)["written"] == 4
    st = triage_status(video, S)
    assert st.unresolved == set() and st.triaged == set() and st.clean                           # nothing triaged is left: nothing strands in a queue
    decision, _reason, _st = evaluate_gate(S, video)
    assert decision == DECISION_CLEAN
    out, asg = docs(video)
    for n in (1, 2, 4):                                                                          # each touched pellet names exactly one causal reach
        assert sum(1 for r in asg["reaches"] if r["segment_num"] == n and r["is_causal"]) == 1
    assert all(not s["flagged_for_review"] and s["outcome"] in ("retrieved", "displaced_sa", "untouched") for s in out["segments"])


def test_a_partly_answered_video_goes_back_with_fewer_open_segments(video, tmp_path):
    from mousereach.watcher.review_gate import evaluate_gate, DECISION_CLEAN
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    checker_answers.run_step_status(video, S)
    decision, _reason, st = evaluate_gate(S, video)
    assert decision != DECISION_CLEAN and sorted(st.unresolved) == [2, 4]


def test_the_added_steps_then_see_only_what_is_still_open_and_leave_the_checkers_segments_alone(video, tmp_path, monkeypatch):
    import mousereach.added_steps.apply as steps_apply
    monkeypatch.setattr(steps_apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    _marker(video, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    checker_answers.run_step_status(video, S)
    s1 = segment(video, 1)
    assert added_steps.open_pellets(video, S) == 2
    seen = []

    def chain(folder, vid, cfg):
        seen.append(vid)
        return {"rows": {"%s|1900" % S: {"state": "freed", "outcome": "retrieved", "reach": (2300, 2310), "outcome_by": "gone_v2", "reach_by": "forest_v3"},
                         "%s|5500" % S: {"state": "person: reach open"},
                         "%s|100" % S: {"state": "freed", "outcome": "untouched", "reach": None, "outcome_by": "incell_v1", "reach_by": ""}},
                "chain_sha256": "ab" * 32}
    said = added_steps.run_step(video, S, cfg={}, run_chain=chain)
    assert "2 open pellet(s), 1 decided, 1 not sure" in said
    assert segment(video, 1) == s1 and labels(video, 1) == [(200, "miss", False), (400, "causal_displaced_sa", True)]       # the chain's row for it is not used
    assert segment(video, 2)["stage"] == "added_steps:gone_v2" and "checkers" not in segment(video, 2)                      # told apart: each its own block
    out, asg = docs(video)
    r1 = [r for r in asg["reaches"] if r["segment_num"] == 1]
    r2 = [r for r in asg["reaches"] if r["segment_num"] == 2]
    assert all(r.get("checkers") and "added_steps" not in r for r in r1) and all(r.get("added_steps") and "checkers" not in r for r in r2)
    assert checker_answers.run_step_status(video, S)["said"] is None                             # the next pass: nothing to put back ...
    added_steps.run_step(video, S, cfg={})
    assert docs(video) == (out, asg)                                                             # ... and neither changes the files again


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

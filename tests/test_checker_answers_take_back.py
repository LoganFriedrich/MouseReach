"""mousereach-rerun-from-segmentation --checker-answers: a waiting triage video goes back with its rows of the answers table, keeps its cuts, and
is not moved when nothing could be written. Built under tmp_path on the scratch pipeline of test_added_steps_take_back.py."""
import json

import checker_answers_support as cs
from mousereach import checker_answers
from mousereach.checker_answers import answers
from mousereach.watcher import rerun_from_segmentation as rr

from test_added_steps_take_back import _no_index_writes  # noqa: F401
from test_run_all_steps_runs_the_watcher import env, V  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, _row, _files  # noqa: F401


def _waiting(env, tmp_path, rows):
    b = triage_bundle(env, answered=False)
    cs.make_video(b, stem=V)
    _row(env, V, "triage")
    return b, answers.load(cs.write_table(tmp_path / "table" / "answers_all.csv", rows))


def test_the_video_goes_back_with_its_rows_and_they_are_written(queues, monkeypatch, tmp_path):
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    env = queues
    proc, seen = env["roots"]["PROCESSING"], {}

    def _pipeline(self, work):
        seen.update(resume=self.db.get_video(work["id"]).get("resume_stage"), ordered=checker_answers.ordered_for(proc, work["id"]))
        self._checker_answers(work["id"])
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    b, table = _waiting(env, tmp_path, [cs.answer(1, "retrieved", (400, 412), video=V)])
    before = _files(b)
    out = rr.rerun_from_segmentation([V], preview=True, checker_answers=table)
    assert out[0]["did"] == "would take back" and "1 would be WRITTEN" in out[0]["said"], out
    assert _files(b) == before
    out = rr.rerun_from_segmentation([V], checker_answers=table)
    assert out[0]["entry"] == rr.ENTRY_STEPS and seen == {"resume": "checks", "ordered": True}, (out, seen)
    found = [p for p in tmp_path.rglob("%s_pellet_outcomes.json" % V) if "_archived" not in p.parts]
    seg = {s["segment_num"]: s for s in json.loads(found[0].read_text(encoding="utf-8"))["segments"]}
    assert seg[1]["outcome"] == "retrieved" and checker_answers.decided_by_checkers(seg[1])
    assert seg[2]["flagged_for_review"] and not checker_answers.decided_by_checkers(seg[2])


def test_a_video_none_of_whose_rows_can_be_written_stays_in_its_queue(queues, tmp_path):
    b, table = _waiting(queues, tmp_path, [cs.answer(1, "retrieved", (401, 412), video=V)])      # not one of the segment's reaches
    before = _files(b)
    out = rr.rerun_from_segmentation([V], checker_answers=table)
    assert out[0]["did"] == "nothing to write", out
    assert _files(b) == before


def test_a_stale_answer_is_set_aside_and_named_by_the_command_and_the_lot_report(queues, monkeypatch, tmp_path):
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    env = queues

    def _pipeline(self, work):
        self._checker_answers(work["id"])
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    b, table = _waiting(env, tmp_path, [cs.answer(1, "retrieved", (400, 412), video=V),
                                        cs.answer(2, "retrieved", (2001, 2015), video=V)])     # no such reach
    out = rr.rerun_from_segmentation([V], checker_answers=table)
    said = out[0]["said"]
    assert "1 answer(s) set aside" in said and "frames 1900-3700 NOT WRITTEN" in said and "exactly one detected reach" in said
    res = rr.checker_lot_result([V], None, table)
    text = "\n".join(res["lines"])
    assert res["written"] == 1 and "answers set aside because they no longer fit" in text
    assert "%s frames 1900-3700: the reach the checkers named" % V in text

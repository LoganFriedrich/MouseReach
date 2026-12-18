"""The take-back through the added outcome and reach steps (mousereach-rerun-from-segmentation --added-steps).

One command, two entries, told apart by the bundle's own segments file: a video the trial segmenter already cut resumes at the checks with the added steps' marker
alone and is not cut again; any other is re-run from segmentation as the command always did and then passes the added steps. --preview says which and moves nothing;
the refusals are the command's own; without the flag nothing about the command changes.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py (the algorithm steps are stand-ins).
"""
import json

import pytest

from mousereach import added_steps
from mousereach.watcher import rerun_from_segmentation as rr

from test_run_all_steps_runs_the_watcher import env, V  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, _row, _files  # noqa: F401

S = "20200101_ABC9901_P1"


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _seen(env, monkeypatch):
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    seen = {}
    proc = env["roots"]["PROCESSING"]

    def _pipeline(self, work):
        row = self.db.get_video(work["id"])
        seen.update(resume=row.get("resume_stage"), seg_marker=(proc / ("%s%s" % (work["id"], rr.MARKER_SUFFIX))).is_file(),
                    steps_marker=added_steps.ordered_for(proc, work["id"]))
        env["dispatched"].append("pipeline")
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    return seen


def _trial_cut(bundle, stem=V):
    (bundle / ("%s_segments.json" % stem)).write_text(json.dumps({"overall_confidence": 1.0, "boundaries": [], "segmenter_trial": True,
                                                                  "segmenter_version": "3.0.0"}), encoding="utf-8")


def test_a_video_the_trial_segmenter_already_cut_runs_the_added_steps_only(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "taken back and run by hand" and out[0]["entry"] == rr.ENTRY_STEPS, out
    assert seen == {"resume": "checks", "seg_marker": False, "steps_marker": True}      # not cut again: its cuts, reaches, outcomes, assignments are kept
    assert "the added outcome and reach steps" in out[0]["said"]


def test_a_video_not_yet_cut_by_the_trial_segmenter_is_re_run_from_segmentation_and_then_passes_the_added_steps(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    triage_bundle(env, answered=False)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["entry"] == rr.ENTRY_SEGMENTATION
    assert seen == {"resume": "segmentation", "seg_marker": True, "steps_marker": True}


def test_without_the_flag_the_command_is_as_it_was(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert seen == {"resume": "segmentation", "seg_marker": True, "steps_marker": False} and "entry" not in out[0]


def test_preview_says_which_of_the_two_and_moves_nothing(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    _row(env, V, "triage")
    before = _files(b)
    out = rr.rerun_from_segmentation([V], preview=True, added_steps=True)
    assert out[0]["did"] == "would take back" and "FROM SEGMENTATION" in out[0]["said"] and "THEN THE ADDED OUTCOME AND REACH STEPS" in out[0]["said"]
    _trial_cut(b)
    out = rr.rerun_from_segmentation([V], preview=True, added_steps=True)
    assert out[0]["did"] == "would take back" and "ADDED OUTCOME AND REACH STEPS ONLY" in out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []


def test_the_refusals_hold_with_the_flag(queues):
    env = queues
    b = triage_bundle(env)
    _trial_cut(b)
    before = _files(b)
    _row(env, V, "crystallized")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "refused" and "crystalliz" in out[0]["said"].lower()
    assert _files(b) == before
    out = rr.rerun_from_segmentation(["20200101_ABC9909_P1"], preview=True, added_steps=True)       # a filed or unknown video is not in a queue: never taken
    assert out[0]["did"] == "refused" and "not in the triage queue" in out[0]["said"]


def test_stored_calls_are_offered_only_to_a_video_that_is_not_cut_again(queues, monkeypatch, tmp_path):
    env = queues
    proc = env["roots"]["PROCESSING"]
    seen = {}
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO

    def _pipeline(self, work):
        seen["calls_from"] = added_steps.calls_from(proc, work["id"])
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    b = triage_bundle(env, answered=False)
    _row(env, V, "triage")
    rr.rerun_from_segmentation([V], added_steps=True, calls_from=tmp_path / "calls")
    assert seen["calls_from"] is None                                   # cut again first: the stored calls were made on other cuts
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    db = env["db"]()
    db.force_state(V, "triage", reason="test fixture")
    rr.rerun_from_segmentation([V], added_steps=True, calls_from=tmp_path / "calls")
    assert seen["calls_from"] == str(tmp_path / "calls")

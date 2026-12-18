"""The take-back through the TRIAL outcome / causal-reach layer (mousereach-rerun-from-segmentation --trial-layer).

One command, two entries, told apart by the bundle's own segments file: a video the trial segmenter already cut resumes at the checks with the layer's marker
alone and is not cut again; any other is re-run from segmentation as the command always did and then passes the layer. --preview says which and moves nothing;
the refusals are the command's own; without the flag nothing about the command changes.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py (the algorithm steps are stand-ins).
"""
import json

import pytest

from mousereach import trial_layer
from mousereach.pipeline import fsutil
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
                    layer_marker=trial_layer.ordered_for(proc, work["id"]))
        env["dispatched"].append("pipeline")
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    return seen


def _trial_cut(bundle, stem=V):
    (bundle / ("%s_segments.json" % stem)).write_text(json.dumps({"overall_confidence": 1.0, "boundaries": [], "segmenter_trial": True,
                                                                  "segmenter_version": "3.0.0"}), encoding="utf-8")


def test_a_video_the_trial_segmenter_already_cut_runs_the_layer_only(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], trial_layer=True)
    assert out[0]["did"] == "taken back and run by hand" and out[0]["entry"] == rr.ENTRY_LAYER, out
    assert seen == {"resume": "checks", "seg_marker": False, "layer_marker": True}      # not cut again: its cuts, reaches, outcomes, assignments are kept
    assert "the trial layer" in out[0]["said"]


def test_a_video_not_yet_cut_by_the_trial_segmenter_is_re_run_from_segmentation_and_then_passes_the_layer(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    triage_bundle(env, answered=False)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], trial_layer=True)
    assert out[0]["entry"] == rr.ENTRY_SEGMENTATION
    assert seen == {"resume": "segmentation", "seg_marker": True, "layer_marker": True}


def test_without_the_flag_the_command_is_as_it_was(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert seen == {"resume": "segmentation", "seg_marker": True, "layer_marker": False} and "entry" not in out[0]


def test_preview_says_which_of_the_two_and_moves_nothing(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    _row(env, V, "triage")
    before = _files(b)
    out = rr.rerun_from_segmentation([V], preview=True, trial_layer=True)
    assert out[0]["did"] == "would take back" and "FROM SEGMENTATION" in out[0]["said"] and "THEN THE TRIAL LAYER" in out[0]["said"]
    _trial_cut(b)
    out = rr.rerun_from_segmentation([V], preview=True, trial_layer=True)
    assert out[0]["did"] == "would take back" and "TRIAL LAYER ONLY" in out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []


def test_the_refusals_hold_with_the_flag(queues):
    env = queues
    b = triage_bundle(env)
    _trial_cut(b)
    before = _files(b)
    _row(env, V, "crystallized")
    out = rr.rerun_from_segmentation([V], trial_layer=True)
    assert out[0]["did"] == "refused" and "crystalliz" in out[0]["said"].lower()
    assert _files(b) == before
    out = rr.rerun_from_segmentation(["20200101_ABC9909_P1"], preview=True, trial_layer=True)       # a filed or unknown video is not in a queue: never taken
    assert out[0]["did"] == "refused" and "not in the triage queue" in out[0]["said"]


def test_the_end_of_a_run_removes_the_layers_marker(tmp_path):
    m = trial_layer.marker_path(tmp_path, S)
    m.write_text("{}", encoding="utf-8")
    assert fsutil.remove_run_markers(tmp_path, S) == [m.name] and not m.exists()      # filed or back in a queue: the run has ended (fsutil.remove_run_markers)

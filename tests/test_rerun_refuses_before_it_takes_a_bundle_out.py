"""The re-run from segmentation asks every refusal BEFORE it takes a bundle out of the queue.

The machine's role, the one-watcher lock, a stop request, a running watcher, the video's state and every other refusal the chosen run would make are asked first; a
refusal leaves the bundle exactly where it was (checked by file listing, byte for byte) and the row as it was, and its words name a route that works. A failure AFTER
the take-back leaves the video recoverable: in Processing, set to start at segmentation, with its answers and the marker, for the watcher or a later run.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py.
"""
import json

import pytest

from mousereach.watcher import rerun_from_segmentation as rr

from test_run_all_steps_runs_the_watcher import env, V, POSE  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, _row, _files  # noqa: F401


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def _left_alone(env, bundle, before, state="triage"):
    assert bundle.is_dir() and _snapshot(bundle) == before            # every file of the bundle, byte for byte, and no new one (no marker)
    assert _files(env["roots"]["PROCESSING"]) == [] or all(not n.startswith(V) for n in _files(env["roots"]["PROCESSING"]))
    assert env["db"]().get_video(V)["state"] == state
    assert env["dispatched"] == []
    assert not list(env["tmp"].rglob("segmentation_before_rerun*"))   # nothing was copied away either: nothing was going to be replaced


def test_a_machine_that_is_not_the_processing_machine_refuses_before_anything_moves(queues, monkeypatch):
    from mousereach.config import WatcherConfig
    env = queues
    b = triage_bundle(env)
    before = _snapshot(b)
    _row(env, V, "triage")
    cfg = WatcherConfig({"mode": "dlc_pc", "also_process": True, "db_path": str(env["tmp"] / "local" / "watcher.db")})
    monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "processing machine" in out[0]["said"]
    assert "Run the pipeline now" in out[0]["said"] or "processing machine" in out[0]["said"]
    _left_alone(env, b, before)


def test_a_machine_that_is_not_set_up_refuses_before_anything_moves(queues, monkeypatch):
    from mousereach.config import WatcherConfig
    env = queues
    b = triage_bundle(env)
    before = _snapshot(b)
    _row(env, V, "triage")

    def broken(cls):
        raise RuntimeError("no settings file")
    monkeypatch.setattr(WatcherConfig, "load", classmethod(broken))
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "Setup" in out[0]["said"]
    _left_alone(env, b, before)


def test_a_stop_request_refuses_before_anything_moves(queues, monkeypatch):
    from mousereach.watcher import singleton
    env = queues
    b = triage_bundle(env)
    before = _snapshot(b)
    _row(env, V, "triage")
    monkeypatch.setattr(singleton, "stop_flag_left", lambda p: (p, 120.0))
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "stop request" in out[0]["said"] and "delete the file" in out[0]["said"]
    _left_alone(env, b, before)


def test_a_lock_another_run_holds_refuses_before_anything_moves(queues, monkeypatch):
    from mousereach.watcher import singleton
    env = queues
    b = triage_bundle(env)
    before = _snapshot(b)
    _row(env, V, "triage")
    monkeypatch.setattr(singleton, "acquire_watcher_lock", lambda *a, **k: None)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "already running" in out[0]["said"] and "by itself" in out[0]["said"]
    _left_alone(env, b, before)


def test_the_lock_the_check_takes_is_let_go_again(queues, monkeypatch):
    from mousereach.watcher import singleton
    env = queues
    triage_bundle(env)
    _row(env, V, "triage")
    taken, freed = [], []
    monkeypatch.setattr(singleton, "acquire_watcher_lock", lambda *a, **k: taken.append(1) or "lock")
    monkeypatch.setattr(singleton, "release_watcher_lock", lambda h: freed.append(h))
    rr.rerun_from_segmentation([V], preview=True)
    assert taken and len(freed) == len(taken)                        # a preview or a refusal leaves no lock behind


def test_a_preview_says_the_same_refusals(queues, monkeypatch):
    from mousereach.watcher import singleton
    env = queues
    b = triage_bundle(env)
    before = _snapshot(b)
    _row(env, V, "triage")
    monkeypatch.setattr(singleton, "stop_flag_left", lambda p: (p, 5.0))
    out = rr.rerun_from_segmentation([V], preview=True)
    assert out[0]["did"] == "refused"                                # "would take back" is never said for a video the run would then refuse
    _left_alone(env, b, before)


def test_with_a_watcher_running_here_the_lock_and_the_running_watcher_are_not_refusals(queues, monkeypatch):
    from mousereach.watcher import health, singleton
    env = queues
    triage_bundle(env)
    _row(env, V, "triage")
    monkeypatch.setattr(health, "watcher_running", lambda: 424242)
    monkeypatch.setattr(singleton, "acquire_watcher_lock", lambda *a, **k: None)     # the watcher holds it: that is what leaves the video for it
    assert rr.rerun_from_segmentation([V])[0]["did"] == "taken back and queued for the watcher"


# ---------------------------------------------------------------- a failure after the take-back

def _recoverable(env, state="processing"):
    proc = env["roots"]["PROCESSING"]
    row = env["db"]().get_video(V)
    assert row["state"] == state and row["resume_stage"] == "segmentation"
    for suffix in ("_segments.json", "_pellet_outcomes.json", "_causal_review.json", rr.MARKER_SUFFIX, ".mp4"):
        assert (proc / ("%s%s" % (V, suffix))).is_file(), suffix             # everything the video needs, and the person's answers, are there
    assert json.loads((proc / ("%s_causal_review.json" % V)).read_text(encoding="utf-8"))["segments"][0]["human"]["outcome"] == "untouched"


def test_a_run_refused_after_the_take_back_leaves_the_video_recoverable(queues, monkeypatch):
    from mousereach.watcher import run_one
    env = queues
    b = triage_bundle(env, answered=True)
    _row(env, V, "triage")
    monkeypatch.setattr(run_one, "run_one_video", lambda vid, progress=None: {"video": vid, "refused": "a watcher started here a moment ago", "stages": []})
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "taken back" and "waiting in Processing" in out[0]["said"] and "Run chosen videos" in out[0]["said"]
    assert not b.exists()
    _recoverable(env)


def test_a_run_that_breaks_after_the_take_back_still_says_where_the_video_is(queues, monkeypatch):
    from mousereach.watcher import run_one
    env = queues
    triage_bundle(env, answered=True)
    _row(env, V, "triage")

    def boom(vid, progress=None):
        raise OSError("the share went away")
    monkeypatch.setattr(run_one, "run_one_video", boom)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "taken back" and "share went away" in out[0]["said"] and "Processing" in out[0]["said"]   # not "not done": it was taken back
    _recoverable(env)


def test_the_step_that_broke_after_the_take_back_is_retried_not_sent_to_a_queue(queues, monkeypatch):
    # the segmenter's worker failed: the watcher's own rule (a broken step fails and is retried) applies, the video is not put back into a review queue
    from mousereach.watcher import run_one
    env = queues
    triage_bundle(env, answered=True)
    _row(env, V, "triage")

    def fail(vid, progress=None):
        env["db"]().update_state(V, "failed", error_message="the segmenter worker was killed")
        return {"video": vid, "refused": None, "error": "the segmenter worker was killed", "stages": [], "done": False}
    monkeypatch.setattr(run_one, "run_one_video", fail)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "taken back and run by hand"
    assert env["db"]().get_video(V)["state"] == "failed"                 # the state the watcher's retry picks up
    proc = env["roots"]["PROCESSING"]
    assert (proc / ("%s%s" % (V, rr.MARKER_SUFFIX))).is_file() and (proc / ("%s_causal_review.json" % V)).is_file()
    assert not list(env["roots"]["TRIAGE_REVIEW"].iterdir())

"""Re-run chosen TRIAGE videos from the segmentation step (mousereach-rerun-from-segmentation and its button).

Item 4 of the switch. It takes a video back from the triage queue the way the watcher's return scan takes a reviewed one (review_return._return_to_processing), sets
its run to start at segmentation, and runs it by hand (run_one) or leaves it for the running watcher. What happens to a person's earlier answers is pinned too:
they follow their frames onto the new cuts; one whose frames no longer fall in one stretch is kept on record and its pellet is asked again.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py (the algorithm steps are stand-ins).
"""
import json

import pytest

from mousereach.watcher import rerun_from_segmentation as rr

from test_run_all_steps_runs_the_watcher import env, V, POSE  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, deep_bundle, _row, _files  # noqa: F401


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    """save_segmentation updates the pipeline index; a test never writes this machine's real one"""
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _seen(env, monkeypatch):
    """stand the watcher's pipeline handler in with one that records what it finds in Processing and on the row"""
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    seen = {}
    proc = env["roots"]["PROCESSING"]

    def _pipeline(self, work):
        row = self.db.get_video(work["id"])
        seen.update(resume=row.get("resume_stage"), state=row.get("state"),
                    marker=(proc / ("%s%s" % (work["id"], rr.MARKER_SUFFIX))).is_file(), review=(proc / ("%s_causal_review.json" % work["id"])).is_file())
        env["dispatched"].append("pipeline")
        self.db.update_state(work["id"], "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    return seen


# ---------------------------------------------------------------- by hand: no watcher runs

def test_a_triage_video_whose_review_is_not_finished_is_taken_back_and_run_from_segmentation(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)                 # nobody has finished it: a person is asking for it, so that does not stop it
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert [o["did"] for o in out] == ["taken back and run by hand"], out
    assert not b.exists()
    assert seen["resume"] == "segmentation" and seen["state"] == "processing"       # the run starts at the first step, whatever step sent it here
    assert seen["marker"] is True                          # the segmentation step is told the earlier answers follow their frames
    assert env["dispatched"] == ["pipeline", "archive"] and out[0]["run"]["done"] is True
    assert "taken back from the triage queue" in out[0]["said"] and "filed" in out[0]["said"]


def test_the_answers_travel_back_with_the_video(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    triage_bundle(env, answered=True)
    _row(env, V, "triage")
    rr.rerun_from_segmentation([V])
    assert seen["review"] is True
    review = json.loads((env["roots"]["PROCESSING"] / ("%s_causal_review.json" % V)).read_text())
    assert review["segments"][0]["human"]["outcome"] == "untouched"                  # kept, not asked away


# ---------------------------------------------------------------- a watcher runs: queued for it

def test_with_a_watcher_running_the_video_is_taken_back_and_queued_for_it(queues, monkeypatch):
    from mousereach.watcher import health
    env = queues
    seen = _seen(env, monkeypatch)
    triage_bundle(env)
    _row(env, V, "triage")
    monkeypatch.setattr(health, "watcher_running", lambda: 424242)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "taken back and queued for the watcher" and "next pass" in out[0]["said"]
    assert env["dispatched"] == [] and seen == {}                                    # not run here: the watcher picks the row up
    row = env["db"]().get_video(V)
    assert row["state"] == "processing" and row["resume_stage"] == "segmentation"     # exactly what the watcher reads as work from segmentation
    assert (env["roots"]["PROCESSING"] / ("%s%s" % (V, rr.MARKER_SUFFIX))).is_file()


# ---------------------------------------------------------------- what is refused, and why

def test_a_crystallized_video_is_refused_and_left_where_it_is(queues):
    env = queues
    b = triage_bundle(env)
    before = _files(b)
    _row(env, V, "crystallized")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "crystalliz" in out[0]["said"].lower()
    assert _files(b) == before and env["dispatched"] == []


def test_a_video_the_watcher_is_working_on_is_refused(queues):
    env = queues
    b = triage_bundle(env)
    before = _files(b)
    _row(env, V, "processing")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "worked on" in out[0]["said"]
    assert _files(b) == before


def test_a_video_open_in_a_review_window_is_refused(queues, monkeypatch):
    from mousereach.review import review_claims
    env = queues
    b = triage_bundle(env)
    before = _files(b)
    _row(env, V, "triage")
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "a reviewer on this machine")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "review window" in out[0]["said"]
    assert _files(b) == before


def test_a_bundle_another_process_is_moving_is_refused_and_nothing_is_left_behind(queues, monkeypatch):
    import mousereach.watcher.review_return as review_return
    env = queues
    b = triage_bundle(env)
    before = _files(b)
    _row(env, V, "triage")
    monkeypatch.setattr(review_return, "_claim_return", lambda stem: False)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "could not be taken back" in out[0]["said"]
    assert _files(b) == before                                                        # not even the marker stays in the bundle
    assert env["dispatched"] == []


def test_only_a_triage_video_is_re_run_here(queues):
    env = queues
    b = deep_bundle(env)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V, "20200101_ABC9909_P1"])
    assert [o["did"] for o in out] == ["refused", "refused"]
    assert "re-segmentation queue" in out[0]["said"] and "not in the triage queue" in out[1]["said"]
    assert b.is_dir() and env["dispatched"] == []


def test_a_preview_moves_nothing(queues):
    env = queues
    b = triage_bundle(env)
    before = _files(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], preview=True)
    assert out[0]["did"] == "would take back" and _files(b) == before and env["dispatched"] == []
    assert env["db"]().get_video(V)["state"] == "triage"


def test_without_a_database_nothing_is_done_and_it_is_said(env, monkeypatch):
    from mousereach.watcher import db_location
    monkeypatch.setattr(db_location, "open_watcher_db_or_say_why", lambda: (None, "x", "There is no watcher database on this machine."))
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "no watcher database" in out[0]["said"]


# ---------------------------------------------------------------- choosing the videos, the command and the button

def test_a_list_file_gives_video_names(tmp_path):
    f = tmp_path / "videos.txt"
    f.write_text("# triage videos to redo\n%s.mp4\n\n%s,ABC,3\n\"20200101_ABC9902_P1\"\n%s\n" % (V, V, "20200101_ABC9903_P1"), encoding="utf-8-sig")
    assert rr.read_list_file(f) == [V, "20200101_ABC9902_P1", "20200101_ABC9903_P1"]


def test_a_project_names_the_triage_videos_of_that_project(queues, monkeypatch):
    env = queues
    for stem in ("20200101_ABC9901_P1", "20200101_XYZ0001_P1"):
        (env["roots"]["TRIAGE_REVIEW"] / stem).mkdir()
    import mousereach.review.queue_groups as qg
    monkeypatch.setattr(qg, "in_group", lambda stem, group: (not group) or ("_%s" % group) in stem)
    assert rr.triage_videos("ABC") == ["20200101_ABC9901_P1"]
    assert rr.triage_videos() == ["20200101_ABC9901_P1", "20200101_XYZ0001_P1"]


def test_the_command_says_for_each_video_what_it_did(queues, capsys):
    env = queues
    triage_bundle(env)
    _row(env, V, "triage")
    lst = env["tmp"] / "list.txt"
    lst.write_text("%s\n20200101_ABC9909_P1\n" % V, encoding="utf-8")
    rc = rr.main(["--list", str(lst)])
    out = capsys.readouterr().out.splitlines()
    assert rc == 1                                            # one of the two was refused
    assert out[0].startswith("[OK] ") and V in out[0] and out[1].startswith("[NOT DONE] ") and "not in the triage queue" in out[1]
    assert all(line.isascii() for line in out)
    assert rr.main([]) == 1                                   # no video named: said, not guessed


def test_the_command_and_the_button_are_one_function(monkeypatch):
    """the button's handler is called on a stand-in for the window: it hands the chosen names to rerun_from_segmentation and shows each result as summary_line says it"""
    import pathlib
    from types import SimpleNamespace
    import mousereach.pipeline.batch_widget as bw
    recs = [{"video": V, "did": "taken back and run by hand", "said": "taken back and run"}, {"video": "20990101_ABC9999_P1", "did": "refused", "said": "not in the triage queue"}]
    asked = []
    monkeypatch.setattr(rr, "rerun_from_segmentation", lambda ids, progress=None, preview=False: asked.append(list(ids)) or recs)
    shown = []

    class _Button:
        enabled = None

        def setEnabled(self, flag):
            self.enabled = flag
    fake = SimpleNamespace(_chosen_thread=None, _chosen_log=SimpleNamespace(append=shown.append), chosen_btn=_Button(), rerun_btn=_Button(),
                           _chosen_relay=SimpleNamespace(line=SimpleNamespace(emit=shown.append), done=SimpleNamespace(emit=lambda: shown.append("DONE"))))
    bw.UnifiedPipelineWidget.rerun(fake, [V, "20990101_ABC9999_P1"])
    fake._chosen_thread.join(60)
    assert asked == [[V, "20990101_ABC9999_P1"]]
    assert [rr.summary_line(r) for r in recs] == [line for line in shown if line.startswith("[")]       # the same words the command prints
    assert fake.rerun_btn.enabled is False and shown[-1] == "DONE"
    assert bw.RERUN_BUTTON_TEXT == "Re-run triage videos from segmentation..."
    toml = (pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert 'mousereach-rerun-from-segmentation = "mousereach.watcher.rerun_from_segmentation:main"' in toml


def test_it_reuses_the_returns_take_back_and_the_chosen_runs_run(queues, monkeypatch):
    from mousereach.watcher import review_return, run_one
    env = queues
    _seen(env, monkeypatch)
    triage_bundle(env)
    _row(env, V, "triage")
    took, ran = [], []
    real_take, real_run = review_return._return_to_processing, run_one.run_one_video
    monkeypatch.setattr(review_return, "_return_to_processing", lambda *a, **k: took.append((a[1], k.get("resume_from"))) or real_take(*a, **k))
    monkeypatch.setattr(run_one, "run_one_video", lambda vid, progress=None: ran.append(vid) or real_run(vid, progress=progress))
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "taken back and run by hand"
    assert took == [(V, "segmentation")] and ran == [V]           # the return scan's own take-back, resumed at the segmentation step, then the chosen run's own run
    assert rr.RESUME_AT == "segmentation"
    from mousereach.segmentation.core import batch
    assert rr.MARKER_SUFFIX == batch.RERUN_MARKER_SUFFIX


# ---------------------------------------------------------------- the segmentation step reads the marker

def test_the_segmentation_step_reads_the_marker_and_leaves_it_until_the_run_has_ended(tmp_path, monkeypatch):
    from segswitch_support import STEM, make_result, write_pose, write_video
    from mousereach.segmentation.core import batch, engine
    monkeypatch.setattr(engine, "settings", lambda: {})
    pose = write_pose(tmp_path)
    write_video(tmp_path)
    monkeypatch.setattr(engine, "compute", lambda *a, **k: make_result())
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [0, 500, 900], "segmenter_version": "2.2.4"}), encoding="utf-8")
    marker = tmp_path / ("%s%s" % (STEM, batch.RERUN_MARKER_SUFFIX))
    marker.write_text("{}", encoding="utf-8")
    out = batch.process_single(pose)
    assert out["success"] is True and marker.exists()      # not taken away with the cut: the end of the run does it (test_rerun_keeps_its_trial_cuts.py)
    doc = json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))
    assert doc["segmenter_recut_by_frames"] is True and doc["segmenter_recut_replaced"] == [0, 500, 900]
    # an ordinary run records an ordinary re-cut
    marker.unlink()
    (tmp_path / ("%s_segments.json" % STEM)).write_text(json.dumps({"boundaries": [0, 500, 900], "segmenter_version": "2.2.4"}), encoding="utf-8")
    batch.process_single(pose)
    assert "segmenter_recut_by_frames" not in json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))

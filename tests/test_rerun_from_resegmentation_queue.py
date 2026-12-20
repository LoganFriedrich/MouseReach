"""Re-run from segmentation for videos that wait in the RE-SEGMENTATION queue (mousereach-rerun-from-segmentation --from-resegmentation).

Off by default: without the flag such a video is refused as before. With it, only a video whose boundaries no person set or confirmed there and that nobody is at
work on is taken: a person's cuts, a clear, a claim, a recent change or a review copy that cannot be read keeps it in the queue, and so does a reason a new cut does
not settle or a video the tray-chain (version 3) segmenter cut already. A person's answers and notes do NOT keep it there: they are kept and put back by frame. The
reason it was in the queue (a reviewer's escalation note included) is kept in a file of its own that goes with the video wherever it ends, and the review windows
show it.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py (the algorithm steps are stand-ins).
"""
import json
import os
import time

import pytest

from mousereach.watcher import rerun_from_segmentation as rr
from mousereach.watcher.review_gate import ESCALATED_FOR_SEGMENTATION
from mousereach.watcher.review_routing import KEPT_REASON_INFIX, kept_reasons

from test_run_all_steps_runs_the_watcher import env, V, POSE  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, deep_bundle, _row, _files, _inputs  # noqa: F401

NOTE = "pellet 7 is cut in the middle of its presentation"
LONG_AGO = time.time() - 3 * 3600


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    """save_segmentation updates the pipeline index; a test never writes this machine's real one"""
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _age(bundle, when=LONG_AGO):
    for p in bundle.iterdir():
        os.utime(p, (when, when))


def reseg_bundle(env, stem=V, reason=ESCALATED_FOR_SEGMENTATION, review=None, segments=None, aged=True):
    """A re-segmentation bundle nobody has worked on: the current segmenter's cuts, a routing record, and (``review``) a review file as the Escalate button saves
    it. Its files are made old enough that no person is at work on it."""
    b = env["roots"]["DEEP_REVIEW"] / stem
    b.mkdir(parents=True)
    _inputs(b, stem)
    (b / ("%s_routing.json" % stem)).write_text(json.dumps({"routed_at": "2020-01-10T09:00:00", "routed_reason": reason, "db_state": "deep_review"}), encoding="utf-8")
    (b / ("%s_manifest.json" % stem)).write_text(json.dumps({"video_stem": stem}), encoding="utf-8")
    (b / ("%s_segments.json" % stem)).write_text(json.dumps(segments or {"boundaries": [100, 200, 300], "segmenter_version": "2.2.4"}), encoding="utf-8")
    (b / ("%s_pellet_outcomes.json" % stem)).write_text(json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}), encoding="utf-8")
    if review is not None:
        (b / ("%s_causal_review.json" % stem)).write_text(json.dumps(review), encoding="utf-8")
    if aged:
        _age(b)
    return b


def _unanswered(note=""):
    return {"segments": [{"segment_num": 3, "human": {"outcome": "triaged"}, "answers": {"reviewed": False}, "notes": note}]}


def _stand_in_pipeline(env, monkeypatch, end=None):
    """The watcher's pipeline step stood in: records what it finds; ``end`` 'resegmentation' sends the video back to the re-segmentation queue as the segmenter's
    hand-off does."""
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    seen = {}
    proc = env["roots"]["PROCESSING"]

    def _pipeline(self, work):
        vid = work["id"]
        row = self.db.get_video(vid)
        marker = proc / ("%s%s" % (vid, rr.MARKER_SUFFIX))
        from mousereach.pipeline.fsutil import files_of_video, without_run_markers
        seen.update(resume=row.get("resume_stage"), state=row.get("state"), marker=json.loads(marker.read_text()) if marker.is_file() else None,
                    kept=kept_reasons(proc, vid),
                    filed_set=[p.name for p in without_run_markers(files_of_video(proc, vid), vid)])     # what filing takes (archive.core)
        env["dispatched"].append("pipeline")
        if end == "resegmentation":
            from mousereach.watcher.review_gate import route_deep_review
            route_deep_review(vid, proc, "segmentation_failed: the segmenter left it to a person: pellet(s) 7", db=self.db)
            return False
        self.db.update_state(vid, "processed")
        return True
    monkeypatch.setattr(PO, "_run_pipeline", _pipeline)
    return seen


# ---------------------------------------------------------------- off by default

def test_without_the_flag_a_resegmentation_video_is_refused_as_before(queues):
    env = queues
    b = reseg_bundle(env, review=_unanswered())
    before = _files(b)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused"
    assert "is in the re-segmentation queue (a person cuts it there)" in out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []


def test_the_flag_does_not_add_resegmentation_videos_to_a_project(queues, monkeypatch):
    env = queues
    reseg_bundle(env)
    assert V not in rr.triage_videos(None)


# ---------------------------------------------------------------- an eligible video

def test_an_escalated_video_nobody_worked_on_is_taken_back_and_its_reason_kept(queues, monkeypatch):
    env = queues
    seen = _stand_in_pipeline(env, monkeypatch)
    reason = "%s -- %s" % (ESCALATED_FOR_SEGMENTATION, NOTE)
    b = reseg_bundle(env, reason=reason, review=_unanswered(note=NOTE))      # the Escalate button saves the note into the segment's notes too
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], from_resegmentation=True)
    assert out[0]["did"] == "taken back and run by hand", out
    assert "taken back from the re-segmentation queue" in out[0]["said"]
    assert not b.exists()
    assert seen["resume"] == "segmentation" and seen["state"] == "processing"
    assert seen["marker"]["earlier_reason"] == reason and seen["marker"]["taken_from"] == "re-segmentation queue"
    assert len(seen["kept"]) == 1 and seen["kept"][0]["routed_reason"] == reason and seen["kept"][0]["queue"] == "re-segmentation"
    assert NOTE in seen["kept"][0]["routed_reason"]
    # filing takes it with the video's files (the marker stays behind: it belongs to the run)
    assert seen["kept"][0]["file"] in seen["filed_set"] and not any(n.endswith(rr.MARKER_SUFFIX) for n in seen["filed_set"])
    assert env["dispatched"] == ["pipeline", "archive"]


def test_a_kept_note_goes_back_to_the_resegmentation_queue_and_is_shown_there(queues, monkeypatch):
    from mousereach.review.release_cli import describe_routing_reason
    env = queues
    seen = _stand_in_pipeline(env, monkeypatch, end="resegmentation")
    reason = "%s -- %s" % (ESCALATED_FOR_SEGMENTATION, NOTE)
    reseg_bundle(env, reason=reason)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], from_resegmentation=True)
    assert seen["kept"], out
    back = env["roots"]["DEEP_REVIEW"] / V
    assert back.is_dir()
    assert any(KEPT_REASON_INFIX in n for n in _files(back))
    shown = describe_routing_reason(back, V)
    assert shown.startswith("segmentation_failed: the segmenter left it to a person")      # the new reason, as it was routed
    assert NOTE in shown and "re-segmentation queue" in shown                             # and the reviewer's note, still in view


def test_a_failed_segmentation_and_cuts_too_close_are_eligible(queues):
    from mousereach.review.triage_status import SHORT_SEGMENT_REASON_START, SHORT_SEGMENT_REASON_WORDS
    env = queues
    for stem, reason in (("20200101_ABC9911_P1", "segmentation_failed"),
                         ("20200101_ABC9912_P1", SHORT_SEGMENT_REASON_START + "4 (frames 10-12, 3 frame(s))" + SHORT_SEGMENT_REASON_WORDS + " -- two cuts")):
        reseg_bundle(env, stem=stem, reason=reason)
        assert rr.resegmentation_refusal(stem) is None, stem


def test_a_preview_moves_nothing_and_says_what_would_happen(queues):
    env = queues
    b = reseg_bundle(env, review=_unanswered())
    before = _files(b)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], preview=True, from_resegmentation=True)
    assert out[0]["did"] == "would take back"
    said = out[0]["said"]
    assert "re-segmentation queue" in said and KEPT_REASON_INFIX in said and "version 3 segmenter" in said and "trial" not in said and "back to the re-segmentation queue" in said
    assert _files(b) == before and env["dispatched"] == []
    assert env["db"]().get_video(V)["state"] == "deep_review"


# ---------------------------------------------------------------- what keeps a video in the queue

def _refused_and_untouched(env, b, words):
    before = _files(b)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], from_resegmentation=True)
    assert out[0]["did"] == "refused", out
    assert "stays in the re-segmentation queue" in out[0]["said"] and words in out[0]["said"], out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []
    assert env["db"]().get_video(V)["state"] == "deep_review"


def test_a_persons_cuts_keep_it_in_the_queue(queues):
    env = queues
    b = deep_bundle(env, released=False, recut=True)
    (b / ("%s_routing.json" % V)).write_text(json.dumps({"routed_reason": ESCALATED_FOR_SEGMENTATION}), encoding="utf-8")
    _age(b)
    _refused_and_untouched(env, b, "_segments.json is a person's file")


def test_a_clear_keeps_it_in_the_queue(queues):
    env = queues
    b = reseg_bundle(env, aged=False)
    (b / ("%s_deep_review_cleared.json" % V)).write_text(json.dumps({"cleared_by": "tester"}), encoding="utf-8")
    _age(b)
    _refused_and_untouched(env, b, "_deep_review_cleared.json is a person's file")


# ---------------------------------------------------------------- answers and notes do NOT keep it in the queue
# A person's answer or note is tied to frames and says nothing about the boundaries: the video is re-cut and every answer is kept (put back by frame afterwards:
# test_rerun_answers_follow_their_frames.py).

ANSWERED = {"segments": [{"segment_num": 3, "segment_span": {"start": 300, "end": 399}, "reviewer": "reviewer_a", "reviewed_at": "2020-01-09T09:00:00",
                          "human": {"outcome": "untouched", "causal_reach": None}, "answers": {"reviewed": True}, "notes": "tail through the slit here"}]}


def _taken_back_with_its_review(env, monkeypatch, b):
    """The video is taken back and run from segmentation (the pipeline step stood in)."""
    seen = _stand_in_pipeline(env, monkeypatch)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], from_resegmentation=True)
    assert out[0]["did"] == "taken back and run by hand", out
    assert not b.exists()
    assert seen["resume"] == "segmentation"
    return out


@pytest.mark.parametrize("review", [
    ANSWERED,                                                                                                       # an answer, with a reviewer's note
    {"segments": [{"segment_num": 3, "human": {"outcome": "uncertain"}, "answers": {"reviewed": True}}]},           # an "uncertain" call
    _unanswered(note="tail through the slit here"),                                                                 # a note alone
    {"segments": [{"segment_num": 3, "human": {"outcome": "untouched"}, "answers": {"reviewed": True, "recheck": True,
                                                                                    "abnormal_ranges": [{"start_frame": 310, "end_frame": 320}]},
                   "true_segment_num": 4, "segmentation_wrong": True}]},                                            # a recheck, an ignore window, a number statement
], ids=["answer_and_note", "uncertain", "note", "other_marks"])
def test_answers_and_notes_do_not_keep_it_in_the_queue(queues, monkeypatch, review):
    env = queues
    b = reseg_bundle(env, review=review)
    assert rr.resegmentation_refusal(V) is None
    _taken_back_with_its_review(env, monkeypatch, b)
    kept = json.loads((env["roots"]["PROCESSING"] / ("%s_causal_review.json" % V)).read_text(encoding="utf-8"))
    assert kept["segments"] == review["segments"]                     # the bundle's copy travelled with the video, unchanged


def test_an_answer_only_in_the_durable_copy_does_not_keep_it_and_the_durable_copy_keeps_it(queues, monkeypatch):
    env = queues
    b = reseg_bundle(env, review=_unanswered())
    durable = env["tmp"] / "review_records" / "reviews"
    durable.mkdir(parents=True, exist_ok=True)
    rec = {"segment_num": 5, "segment_span": {"start": 500, "end": 599}, "reviewed_at": "2020-01-09T09:00:00",
           "human": {"outcome": "retrieved", "causal_reach": {"start": 540, "end": 560}}, "answers": {"reviewed": True}}
    (durable / ("%s_causal_review.json" % V)).write_text(json.dumps({"segments": [rec]}), encoding="utf-8")
    assert rr.resegmentation_refusal(V) is None
    _taken_back_with_its_review(env, monkeypatch, b)
    after = json.loads((durable / ("%s_causal_review.json" % V)).read_text(encoding="utf-8"))
    from mousereach.review.causal_review_io import is_answered
    held = [r for r in list(after.get("segments") or []) + list(after.get("unmatched_answers") or []) if is_answered(r)]
    assert any(r.get("segment_span") == rec["segment_span"] and r["human"] == rec["human"] for r in held)   # merged into, never lost


def test_the_take_back_records_the_rerun_in_the_review_and_the_segments_file(queues, monkeypatch):
    from mousereach.review.causal_review_io import ORDERED_RERUN_KEY
    env = queues
    b = reseg_bundle(env, review=ANSWERED)
    _taken_back_with_its_review(env, monkeypatch, b)
    proc = env["roots"]["PROCESSING"]
    for name in ("%s_causal_review.json" % V, "%s_segments.json" % V):
        doc = json.loads((proc / name).read_text(encoding="utf-8"))
        assert doc.get(ORDERED_RERUN_KEY), name


def test_the_preview_says_the_answers_are_kept(queues):
    env = queues
    b = reseg_bundle(env, review=ANSWERED)
    before = _files(b)
    _row(env, V, "deep_review")
    out = rr.rerun_from_segmentation([V], preview=True, from_resegmentation=True)
    assert out[0]["did"] == "would take back"
    assert "1 earlier answered pellet record(s)" in out[0]["said"] and "by their frames" in out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []


def test_a_review_copy_that_cannot_be_read_keeps_it_in_the_queue(queues):
    env = queues
    b = reseg_bundle(env, aged=False)
    (b / ("%s_causal_review.json" % V)).write_text("{not json", encoding="utf-8")
    _age(b)
    _refused_and_untouched(env, b, "cannot be read")


OPEN_RECHECK = {"segments": [{"segment_num": 3, "segment_span": {"start": 300, "end": 399}, "human": {"outcome": "retrieved", "causal_reach": None},
                              "answers": {"reviewed": False, "recheck": {"asked_at": "2020-01-09T10:00:00", "question": "sure?",
                                                                       "previous": {"human": {"outcome": "retrieved"}, "answers": {},
                                                                                    "reviewer": "reviewer_a", "reviewed_at": "2020-01-09T09:00:00"}}}}]}


def test_an_open_recheck_keeps_it_in_the_queue(queues):
    env = queues
    b = reseg_bundle(env, review=OPEN_RECHECK)
    _refused_and_untouched(env, b, "are you sure?")


def test_an_open_recheck_keeps_a_triage_video_in_triage(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    (b / ("%s_causal_review.json" % V)).write_text(json.dumps(OPEN_RECHECK), encoding="utf-8")
    before = _files(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "are you sure?" in out[0]["said"], out
    assert _files(b) == before and env["dispatched"] == []


def test_a_review_window_keeps_it_in_the_queue(queues, monkeypatch):
    from mousereach.review import review_claims
    env = queues
    b = reseg_bundle(env)
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "a reviewer on this machine")
    _refused_and_untouched(env, b, "open in a review window")


def test_a_recent_change_keeps_it_in_the_queue(queues):
    env = queues
    b = reseg_bundle(env, aged=False)
    _refused_and_untouched(env, b, "changed 0 minute(s) ago")


def test_a_video_the_segmenter_already_ran_on_stays(queues):
    env = queues
    b = reseg_bundle(env, reason="segmentation_failed: the segmenter left it to a person: pellet(s) 4")
    _refused_and_untouched(env, b, "version 3 segmenter already ran")


@pytest.mark.parametrize("label", [{"segmenter_trial": True}, {"segmenter_algorithm": "tray_chain_v57a"}])
def test_tray_chain_cuts_in_the_segments_file_keep_it_in_the_queue(queues, label):
    """whether the file carries the key of the earlier ordered re-runs or names the algorithm as files written now do"""
    env = queues
    b = reseg_bundle(env, segments=dict({"boundaries": [100, 200, 300], "segmenter_version": "3.0.0"}, **label))
    _refused_and_untouched(env, b, "version 3 segmenter's already")


@pytest.mark.parametrize("reason", ["qc_needs_review", "reviewer flagged session 20200101_ABC9901 -- odd tray",
                                    "Owner judged the filed boundaries factually wrong (boundary 4 numbered wrongly)",
                                    "segmentation: boundaries not all explicitly accepted/corrected", ""])
def test_a_reason_a_new_cut_does_not_settle_keeps_it_in_the_queue(queues, reason):
    env = queues
    b = reseg_bundle(env, reason=reason)
    _refused_and_untouched(env, b, "no reason for its stay" if not reason else "a new cut does not settle")


def test_a_second_folder_in_triage_keeps_it_in_the_queue(queues):
    env = queues
    reseg_bundle(env)
    (env["roots"]["TRIAGE_REVIEW"] / V).mkdir(parents=True)     # (a full triage bundle beside it is refused too: test_rerun_from_resegmentation_attack)
    assert "also has a folder in the triage queue" in (rr.resegmentation_refusal(V) or "")


def test_a_failed_take_back_leaves_no_kept_reason_behind(queues, monkeypatch):
    import mousereach.watcher.review_return as review_return
    env = queues
    b = reseg_bundle(env)
    before = _files(b)
    _row(env, V, "deep_review")
    monkeypatch.setattr(review_return, "_claim_return", lambda stem: False)
    out = rr.rerun_from_segmentation([V], from_resegmentation=True)
    assert out[0]["did"] == "refused" and "could not be taken back" in out[0]["said"]
    assert _files(b) == before and env["dispatched"] == []


def test_the_command_takes_the_flag(queues, capsys):
    env = queues
    reseg_bundle(env)
    _row(env, V, "deep_review")
    assert rr.main([V, "--preview"]) == 1
    assert "[NOT DONE]" in capsys.readouterr().out
    assert rr.main([V, "--preview", "--from-resegmentation"]) == 0
    assert "[PREVIEW]" in capsys.readouterr().out


def test_the_resegmentation_banner_shows_the_kept_reason(tmp_path):
    from types import SimpleNamespace
    from mousereach.review.causal_review_widget import CausalReviewWidget
    from test_resegmentation_banner_shows_every_reason import _Banner
    b = tmp_path / V
    b.mkdir()
    (b / ("%s_routing.json" % V)).write_text(json.dumps({"routed_reason": "segmentation_failed: the segmenter left it to a person: pellet(s) 7"}), encoding="utf-8")
    (b / ("%s%s20200102T090000.json" % (V, KEPT_REASON_INFIX))).write_text(json.dumps(
        {"queue": "re-segmentation", "routed_reason": "%s -- %s" % (ESCALATED_FOR_SEGMENTATION, NOTE), "taken_back_at": "2020-01-02T09:00:00"}), encoding="utf-8")
    banner = _Banner()
    CausalReviewWidget._update_routing_banner(SimpleNamespace(_routing_banner=banner, _deep_review=True, _bundle_dir=b, _video_stem=V))
    assert banner.visible is True
    assert "left it to a person" in banner.text and "Earlier:" in banner.text and NOTE in banner.text

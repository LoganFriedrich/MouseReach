"""Re-run from the re-segmentation queue, attacked: where the kept reason goes through the real movers (filing, a route into triage, the Escalate move), a
take-back that fails half-way, a video with a folder in both queues, the file server's clock, and a review window that opens during the take-back.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py.
"""
import json
import os
import time

import pytest

from mousereach.watcher import rerun_from_segmentation as rr
from mousereach.watcher.review_gate import ESCALATED_FOR_SEGMENTATION
from mousereach.watcher.review_routing import KEPT_REASON_INFIX, LEFT_NOTE

from test_run_all_steps_runs_the_watcher import env, V  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, _row, _files, _inputs  # noqa: F401
from test_rerun_from_resegmentation_queue import reseg_bundle, _unanswered, _age, _no_index_writes  # noqa: F401

NOTE = "pellet 7 is cut in the middle of its presentation"
REASON = "%s -- %s" % (ESCALATED_FOR_SEGMENTATION, NOTE)


def _kept(folder):
    return [n for n in _files(folder) if KEPT_REASON_INFIX in n]


def _take_back(env):
    _row(env, V, "deep_review")
    db = env["db"]()
    return rr.take_back(V, db, env["roots"]["PROCESSING"], from_resegmentation=True)


# ---------------------------------------------------------------- the kept reason through the real movers

def test_the_kept_reason_is_filed_by_the_real_filing(queues, tmp_path):
    from mousereach.archive.core import archive_video, get_archive_destination
    env = queues
    reseg_bundle(env, reason=REASON, review=_unanswered(note=NOTE))
    assert _take_back(env) is None
    proc = env["roots"]["PROCESSING"]
    assert len(_kept(proc)) == 1
    res = archive_video(V, source_dir=proc, skip_ready_check=True, verbose=False, archive_root=tmp_path / "Archive", update_index=False)
    assert res["success"], res
    dest = get_archive_destination(V)
    assert len(_kept(dest)) == 1 and not _kept(proc)
    assert not any(n.endswith(rr.MARKER_SUFFIX) for n in _files(dest))
    doc = json.loads((dest / _kept(dest)[0]).read_text(encoding="utf-8"))
    assert doc["routed_reason"] == REASON


def test_the_kept_reason_goes_into_triage_and_on_with_escalate(queues):
    from mousereach.watcher.review_gate import route_to_queue, escalate_to_deep_review
    from mousereach.pipeline.fsutil import remove_run_markers
    env = queues
    reseg_bundle(env, reason=REASON)
    assert _take_back(env) is None
    proc = env["roots"]["PROCESSING"]
    remove_run_markers(proc, V)                         # the watcher's end-of-run clean-up of run markers
    assert len(_kept(proc)) == 1
    tri = route_to_queue(V, proc, env["roots"]["TRIAGE_REVIEW"], reason="outcome triaged: 1 segment(s)", db=env["db"](), db_state="triage")
    assert len(_kept(tri)) == 1 and not _kept(proc)
    deep = escalate_to_deep_review(V, tri, ESCALATED_FOR_SEGMENTATION + " -- again", db=env["db"]())
    assert len(_kept(deep)) == 1
    left = env["roots"]["TRIAGE_REVIEW"] / V
    assert not left.exists() or not (left / LEFT_NOTE).exists(), "the kept reason made the triage folder a leftover for a person"


# ---------------------------------------------------------------- a take-back that fails half-way

def test_a_take_back_failing_half_way_leaves_the_bundle_whole(queues, monkeypatch):
    import mousereach.watcher.review_return as review_return
    env = queues
    b = reseg_bundle(env, reason=REASON)
    before = _files(b)
    real = review_return._safe_move
    calls = {"n": 0}

    def _drop_after_two(src, dst):
        calls["n"] += 1
        if calls["n"] == 3 and str(dst).startswith(str(env["roots"]["PROCESSING"])):
            raise OSError("the network name is no longer available")
        return real(src, dst)
    monkeypatch.setattr(review_return, "_safe_move", _drop_after_two)
    why = _take_back(env)
    assert why, "a failed take-back must say so"
    assert _files(b) == before, "the bundle is not whole again"
    assert not [n for n in _files(env["roots"]["PROCESSING"]) if n.startswith(V)]
    assert env["db"]().get_video(V)["state"] == "deep_review"


# ---------------------------------------------------------------- a folder in both queues

def test_a_video_with_a_triage_bundle_and_a_resegmentation_bundle_is_refused(queues):
    env = queues
    d = reseg_bundle(env, reason=REASON)
    t = env["roots"]["TRIAGE_REVIEW"] / V
    t.mkdir(parents=True)
    _inputs(t, V)
    (t / ("%s_routing.json" % V)).write_text(json.dumps({"routed_reason": "outcome triaged"}), encoding="utf-8")
    (t / ("%s_segments.json" % V)).write_text(json.dumps({"boundaries": [1, 2, 3]}), encoding="utf-8")
    _age(t)
    d_before, t_before = _files(d), _files(t)
    for flag in (False, True):
        _row(env, V, "deep_review")
        out = rr.rerun_from_segmentation([V], from_resegmentation=flag)
        assert out[0]["did"] == "refused", (flag, out)
        assert "re-segmentation queue" in out[0]["said"]
        assert _files(d) == d_before and _files(t) == t_before and env["dispatched"] == []


# ---------------------------------------------------------------- the file server's clock

def test_a_save_a_minute_ago_by_the_file_servers_clock_keeps_it_in_the_queue(queues, monkeypatch):
    from mousereach.review import causal_review_io as cio
    env = queues
    b = reseg_bundle(env, reason=REASON, aged=False)
    server_behind = 40 * 60                                  # the file server's clock 40 minutes behind this machine's
    monkeypatch.setattr(cio, "_share_now", lambda folder: time.time() - server_behind)
    _age(b, time.time() - server_behind - 60)                # saved one minute ago, by the file server's clock
    assert "changed" in (rr.resegmentation_refusal(V) or ""), "a save one minute old was taken for an old one"


def test_an_unreadable_file_server_clock_does_not_let_a_fresh_save_through(queues, monkeypatch):
    from mousereach.review import causal_review_io as cio
    env = queues
    reseg_bundle(env, reason=REASON, aged=False)
    monkeypatch.setattr(cio, "_share_now", lambda folder: None)
    assert rr.resegmentation_refusal(V)


# ---------------------------------------------------------------- a review window that opens during the take-back

def _other_window_claims(bundle, video_id):
    from mousereach.review import review_claims
    from mousereach.watcher import claim_marker
    d = review_claims.claims_dir(bundle)
    d.mkdir(parents=True, exist_ok=True)
    return claim_marker.take(d, video_id, "OTHERPC/other", review_claims.SUFFIX, process="123:1")


def test_a_window_that_opens_the_video_right_after_the_check_stops_the_take_back(queues, monkeypatch):
    env = queues
    b = reseg_bundle(env, reason=REASON)
    before = _files(b)
    real_refusal = rr.refusal

    def _then_a_window_opens(video_id, db, from_resegmentation=False, **kw):
        why = real_refusal(video_id, db, from_resegmentation=from_resegmentation)
        assert why is None
        assert _other_window_claims(b, video_id)            # another reviewer's window picks the video right after the eligibility check
        return why
    monkeypatch.setattr(rr, "refusal", _then_a_window_opens)
    why = _take_back(env)
    assert why and "review window" in why, why
    assert _files(b) == before


def test_a_window_cannot_pick_the_video_while_it_is_being_taken_back(queues, monkeypatch):
    env = queues
    reseg_bundle(env, reason=REASON)
    real_keep = rr._keep_copy_of_outputs
    tried = {}

    def _window_tries(bundle, video_id, processing_dir):
        tried["got"] = _other_window_claims(bundle, video_id)
        return real_keep(bundle, video_id, processing_dir)
    monkeypatch.setattr(rr, "_keep_copy_of_outputs", _window_tries)
    assert _take_back(env) is None
    assert tried["got"] is False, "a review window could claim a video in the middle of its take-back"


def test_the_take_back_leaves_no_claim_of_its_own_behind(queues):
    from mousereach.review import review_claims
    env = queues
    b = reseg_bundle(env, reason=REASON)
    assert _take_back(env) is None
    assert review_claims.holder(b) is None

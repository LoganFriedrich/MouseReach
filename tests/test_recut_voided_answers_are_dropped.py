"""After a person's re-cut, an earlier answer is never dropped: it is placed
by its frames, or its pellet is asked again.

Rule (every re-cut, every video): an answer given before the re-cut stands on
the new pellet that is the same presentation as its frames (a cut that moved
a little keeps it), wherever a save kept it -- in the pellet list or among the
unmatched answers. One that cannot be placed (no frames, a merge or split) is
kept in the file, applied nowhere, and its pellet is asked again: the gate
names it and flags it in the outcomes file, so the triage window walks it.
(The file keeps its old name; until the rule was made one, such answers were
dropped on a video never re-run by order.)

Built under tmp_path with invented ids; no real folder or configuration.
"""
import json
import os

import pytest

import mousereach.review.causal_review_io as io
import mousereach.watcher.review_gate as rg
from mousereach.review.triage_status import triaged_segments

VID = "20990101_TEST9901_P1"
CUT_AT = "2099-03-02T10:00:00"
BEFORE, AFTER = "2099-03-01T09:00:00", "2099-03-02T11:00:00"


def _rec(span, when, outcome="untouched", num=1, answered=True):
    r = {"segment_num": num, "pellet_num": num, "reviewer": "reviewer_a",
         "reviewed_at": when, "human": {"outcome": outcome, "causal_reach": None},
         "answers": {} if answered else {"reviewed": False}}
    if span:
        r["segment_span"] = {"start": span[0], "end": span[1]}
    return r


# The cuts the person replaced: pellets 950-1990, 1991-2999, 3000-3999.
REPLACED = [950, 1991, 3000, 4000]


def _current(human=True, replaced=REPLACED):
    d = {"boundaries": [1000, 2000, 3000, 4000]}
    if human:
        d.update(boundary_source="human", corrected_at=CUT_AT)
        if replaced is not None:
            d["algo_boundaries"] = replaced
    return d


def _voided(doc, human=True, replaced=REPLACED):
    seg_doc = _current(human, replaced)
    return io.recut_voided_segments(doc, io.segments_from_segmentation(seg_doc),
                                    human_segmentation=human)


# ---------------------------------------------------------------------------
# Which pellets are asked again (only answers that cannot be placed)
# ---------------------------------------------------------------------------

def test_an_answer_on_moved_cuts_is_placed_not_asked():
    # given on frames 950-1990; pellet 1 is now 1000-1999: the same presentation
    doc = {"segments": [_rec((950, 1990), BEFORE)]}
    assert _voided(doc) == set()
    current = io.segments_from_segmentation(_current())
    assert io.answered_segments(doc, current, human_segmentation=True) == {1}


def test_a_pellet_answered_again_on_the_new_cuts_is_not_asked():
    doc = {"segments": [_rec((950, 1990), BEFORE), _rec((1000, 1999), AFTER)]}
    assert _voided(doc) == set()


def test_an_unchanged_pellet_is_not_asked_again():
    # pellet 3 is 3000-3999 on the replaced cuts and on the current ones
    assert _voided({"segments": [_rec((3000, 3999), BEFORE, num=3)]}) == set()


def test_without_the_replaced_cuts_on_file_the_answer_still_follows_its_frames():
    # the answer's own frames are a current pellet: it stands there
    assert _voided({"segments": [_rec((3000, 3999), BEFORE, num=3)]}, replaced=None) == set()


def test_an_unchanged_answer_kept_only_among_the_unmatched_answers_is_placed():
    # the re-cut rule considers an aside answer again by its frames
    doc = {"segments": [], "unmatched_answers": [_rec((3000, 3999), BEFORE, num=3)]}
    assert _voided(doc) == set()
    current = io.segments_from_segmentation(_current())
    assert io.answered_segments(doc, current, human_segmentation=True) == {3}


def test_an_answer_with_no_frames_is_asked_on_its_pellet():
    assert _voided({"segments": [_rec(None, BEFORE, num=3)]}) == {3}


def test_an_answer_kept_aside_with_no_frames_is_asked_on_its_pellet():
    doc = {"segments": [], "unmatched_answers": [_rec(None, BEFORE, num=3)]}
    assert _voided(doc) == {3}


def test_a_voided_placeholder_asks_nothing():
    assert _voided({"segments": [_rec((950, 1990), BEFORE, answered=False)]}) == set()


def test_on_the_segmenters_own_cuts_nothing_is_voided_or_asked():
    assert _voided({"segments": [_rec((950, 1990), BEFORE)]}, human=False) == set()


# ---------------------------------------------------------------------------
# The gate: a placed answer holds nothing; one that cannot be placed is asked
# ---------------------------------------------------------------------------

@pytest.fixture
def run_folder(tmp_path, monkeypatch):
    """A processing folder after a re-run on cuts a person saved: the
    algorithm called every pellet without a flag, and the review holds an
    answer given on the old cuts for pellet 1 (frames moved a little)."""
    monkeypatch.setattr(io, "durable_review_dir", lambda: None)
    d = tmp_path / "work"
    d.mkdir()
    seg = dict(_current(), overall_confidence=0.9)
    (d / f"{VID}_segments.json").write_text(json.dumps(seg), encoding="utf-8")
    (d / f"{VID}_pellet_outcomes.json").write_text(json.dumps({"segments": [
        {"segment_num": n, "outcome": "retrieved"} for n in (1, 2, 3)]}),
        encoding="utf-8")
    (d / f"{VID}_causal_review.json").write_text(json.dumps({
        "video_name": VID, "reviewed_at": BEFORE,
        "segments": [_rec((950, 1990), BEFORE, outcome="untouched")]}), encoding="utf-8")
    return d


def _aside_unplaceable(folder, where=None):
    """Replace the review with one whose only answer is on pellet 3, kept
    aside by a save and carrying no frames, so it cannot be placed."""
    (where or folder).joinpath(f"{VID}_causal_review.json").write_text(json.dumps({
        "video_name": VID, "reviewed_at": BEFORE, "segments": [],
        "unmatched_answers": [_rec(None, BEFORE, num=3)]}), encoding="utf-8")


def test_the_gate_passes_a_video_whose_earlier_answer_was_placed(run_folder):
    """Pellet 1's answer follows its frames onto the new pellet 1 and the
    re-run algorithm flagged nothing: nobody is asked, the video is clean."""
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_CLEAN, reason
    assert rg.flag_recut_voided(VID, run_folder) == []


def test_a_placed_answer_settles_a_pellet_the_algorithm_flags(run_folder):
    """The re-run algorithm flags pellet 1, but the person's earlier answer
    stands there: the person's answer settles it, as on any video."""
    p = run_folder / f"{VID}_pellet_outcomes.json"
    doc = json.loads(p.read_text())
    doc["segments"][0].update(flagged_for_review=True, flag_reason="low_confidence")
    p.write_text(json.dumps(doc))
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_CLEAN, reason


def test_the_gate_sends_an_answer_it_cannot_place_to_triage(run_folder):
    _aside_unplaceable(run_folder)
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_TRIAGE, reason
    assert rg.RECUT_FLAG_REASON in reason


def test_the_gate_is_clean_once_the_pellet_is_answered_on_the_new_cuts(run_folder):
    p = run_folder / f"{VID}_causal_review.json"
    doc = json.loads(p.read_text())
    doc["segments"].append(_rec((1000, 1999), AFTER, outcome="untouched"))
    p.write_text(json.dumps(doc))
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_CLEAN, reason


def test_a_run_flags_the_pellet_to_ask_before_it_is_routed(
        run_folder, tmp_path, monkeypatch):
    """The pellet must be flagged in the outcomes file the bundle carries,
    or the triage window would not walk it and the video would come straight
    back."""
    _aside_unplaceable(run_folder)
    seen = {}

    def fake_route(video_id, folder, queue, reason, **kw):
        seen["reason"] = reason
        seen["outcomes"] = json.loads(
            (folder / f"{video_id}_pellet_outcomes.json").read_text())
        return tmp_path / "triage" / video_id

    monkeypatch.setattr(rg, "route_to_queue", fake_route)
    monkeypatch.setattr(rg.Paths, "TRIAGE_REVIEW", tmp_path / "triage", raising=False)
    monkeypatch.setattr(rg.Paths, "DEEP_REVIEW", tmp_path / "deep", raising=False)
    decision = rg.run_gate(VID, run_folder)
    assert decision == rg.DECISION_TRIAGE
    assert triaged_segments(seen["outcomes"]) == {3}
    flagged = [s for s in seen["outcomes"]["segments"] if s.get("flagged_for_review")]
    assert flagged[0]["flag_reason"] == rg.RECUT_FLAG_REASON
    # the triage window shows only what is open on the pellet, no re-cut words
    from mousereach.review.causal_review_widget import plain_flag_reason
    assert plain_flag_reason(flagged[0]["flag_reason"]) == ""


def test_a_save_after_the_recut_keeps_the_earlier_answer(
        run_folder, monkeypatch):
    """A save after the re-cut that leaves pellet 1 unanswered keeps the
    earlier answer, which still follows its frames: the gate passes the video."""
    monkeypatch.setattr(io, "durable_review_path", lambda stem: None)
    placeholder = io.build_segment_record(
        segment_num=1, pellet_num=1, algo_outcome="retrieved", algo_causal_reach=None,
        algo_interaction_frame=None, human_outcome=None, human_causal_reach=None,
        is_phantom=False, agreed=True, answers={"reviewed": False}, notes="",
        segment_span={"start": 1000, "end": 1999})
    out = io.save_causal_review(VID, run_folder, [placeholder], provenance={},
                                reviewer="reviewer_b")
    saved = json.loads(out.read_text())
    kept = [r for r in saved["segments"] + saved.get("unmatched_answers", [])
            if (r.get("human") or {}).get("outcome") == "untouched"]
    assert kept, "precondition: the earlier answer is kept"
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_CLEAN, reason


def test_an_earlier_answer_kept_among_the_unmatched_answers_is_placed():
    """Wherever a save keeps the earlier answer -- in the pellet list or among
    the unmatched answers -- it follows its frames."""
    doc = {"segments": [], "unmatched_answers": [_rec((950, 1990), BEFORE)]}
    assert _voided(doc) == set()
    current = io.segments_from_segmentation(_current())
    assert io.answered_segments(doc, current, human_segmentation=True) == {1}


# ---------------------------------------------------------------------------
# A filed video run again: the whole pipeline run, with the real gate
# ---------------------------------------------------------------------------

REAL_RUN_GATE = rg.run_gate

from test_filed_rerun_skips_checks import VID as FILED_VID, rig  # noqa: E402,F401


def test_a_filed_kinematics_rerun_never_asks_the_voided_pellet_and_files_nothing(
        rig, tmp_path, monkeypatch):
    """A filed video re-run when only a downstream calculation changed runs no
    gate and asks nobody anything (a kinematics
    recalculation never holds or re-asks). Its review holds an answer given
    before a person re-cut it: nothing is routed to triage."""
    monkeypatch.setattr(rg, "run_gate", REAL_RUN_GATE)
    monkeypatch.setattr(io, "durable_review_dir", lambda: None)
    routed = {}

    def fake_route(video_id, folder, queue, reason, **kw):
        routed.update(queue=queue, outcomes=json.loads(
            (folder / f"{video_id}_pellet_outcomes.json").read_text()))
        return tmp_path / "triage" / video_id

    monkeypatch.setattr(rg, "route_to_queue", fake_route)
    monkeypatch.setattr(rg.Paths, "TRIAGE_REVIEW", tmp_path / "triage", raising=False)
    monkeypatch.setattr(rg.Paths, "DEEP_REVIEW", tmp_path / "deep", raising=False)
    f = rig.folder
    (f / f"{FILED_VID}_segments.json").write_text(json.dumps(
        dict(_current(), overall_confidence=0.9)), encoding="utf-8")
    # The algorithm saw every pellet untouched (nothing it would triage); the
    # person had said pellet 1 was displaced, on the old cuts.
    (f / f"{FILED_VID}_pellet_outcomes.json").write_text(json.dumps({"segments": [
        {"segment_num": n, "outcome": "untouched"} for n in (1, 2, 3)]}), encoding="utf-8")
    (f / f"{FILED_VID}_causal_review.json").write_text(json.dumps({
        "video_name": FILED_VID, "reviewed_at": BEFORE,
        "segments": [_rec((950, 1990), BEFORE, outcome="displaced_sa")]}), encoding="utf-8")
    import mousereach.pipeline.pose_check as pc
    monkeypatch.setattr(pc, "check_pose", lambda *a, **k: (True, ""))
    rig.file_it()
    rig.run("kinematics")
    # Nothing was routed: no gate ran. (What the extractor does with the
    # voided answer -- refuse, so the re-run is given up and the filed results
    # stand -- is tested in test_filed_is_final.py; this rig's extractor is a
    # stand-in.)
    assert routed == {}
    assert rig.orch.db.get_video(FILED_VID)["state"] not in ("triage", "deep_review")


# ---------------------------------------------------------------------------
# Every copy of the review counts (the gate reads them merged)
# ---------------------------------------------------------------------------

@pytest.fixture
def durable(tmp_path, monkeypatch):
    store = tmp_path / "records"
    store.mkdir()
    monkeypatch.setattr(io, "durable_review_dir", lambda: store)
    monkeypatch.setattr(io, "gt_index", lambda refresh=False: {})
    return store


def test_an_answer_only_the_durable_copy_holds_is_still_asked_again(run_folder, durable):
    """The answer that cannot be placed is in the durable copy only (the
    folder's copy is a placeholder). Read from one copy, the pellet took the
    algorithm's call."""
    (run_folder / f"{VID}_causal_review.json").write_text(json.dumps({
        "video_name": VID, "reviewed_at": BEFORE,
        "segments": [_rec((1000, 1999), None, answered=False)]}), encoding="utf-8")
    _aside_unplaceable(run_folder, where=durable)
    # The folder's copy is the newer FILE, so a reader picking one copy by
    # file time sees only the placeholder.
    t = (run_folder / f"{VID}_segments.json").stat().st_mtime
    os.utime(durable / f"{VID}_causal_review.json", (t - 60, t - 60))
    os.utime(run_folder / f"{VID}_causal_review.json", (t + 60, t + 60))
    assert rg.recut_voided_open(VID, run_folder) == {3}
    decision, reason, _ = rg.evaluate_gate(VID, run_folder)
    assert decision == rg.DECISION_TRIAGE and rg.RECUT_FLAG_REASON in reason, reason


def test_a_new_answer_only_the_durable_copy_holds_ends_the_question(run_folder, durable):
    (durable / f"{VID}_causal_review.json").write_text(json.dumps({
        "video_name": VID, "reviewed_at": AFTER,
        "segments": [_rec((1000, 1999), AFTER, outcome="untouched")]}), encoding="utf-8")
    t = (run_folder / f"{VID}_segments.json").stat().st_mtime
    os.utime(durable / f"{VID}_causal_review.json", (t - 60, t - 60))
    os.utime(run_folder / f"{VID}_causal_review.json", (t + 60, t + 60))
    assert rg.recut_voided_open(VID, run_folder) == set()

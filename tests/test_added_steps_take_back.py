"""The take-back through the added outcome and reach steps (mousereach-rerun-from-segmentation --added-steps).

One command, two entries, told apart by the bundle's own segments file: a video the tray-chain (version 3) segmenter already cut resumes at the checks with the added steps' marker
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
def _chain_set_up(monkeypatch):
    """the lot's one check of the chain (rr._steps_preflight) answers "set up": no real chain is looked for"""
    monkeypatch.setattr(rr, "_steps_preflight", lambda: None)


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


def _trial_cut(bundle, stem=V, label=None):
    """a segments file of the tray-chain segmenter: by default as written while it ran on ordered re-runs only (``segmenter_trial``)"""
    (bundle / ("%s_segments.json" % stem)).write_text(json.dumps(dict({"overall_confidence": 1.0, "boundaries": [], "segmenter_version": "3.0.0"},
                                                                      **(label or {"segmenter_trial": True}))), encoding="utf-8")


def test_a_cut_written_now_without_the_earlier_key_takes_the_added_steps_only_entry_too(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    _row(env, V, "triage")
    _trial_cut(b, label={"segmenter_algorithm": "tray_chain_v57a"})
    said = rr.rerun_from_segmentation([V], preview=True, added_steps=True)[0]["said"]
    assert "ADDED STEPS ONLY" in said and "version 3 segmenter's already" in said and "trial" not in said, said
    (b / ("%s_segments.json" % V)).write_text(json.dumps({"overall_confidence": 1.0, "boundaries": [], "segmenter_version": "2.2.4",
                                                          "segmenter_algorithm": "multi_proposer"}), encoding="utf-8")       # the previous segmenter's cut
    said = rr.rerun_from_segmentation([V], preview=True, added_steps=True)[0]["said"]
    assert "FROM SEGMENTATION" in said, said


def test_a_video_the_tray_chain_segmenter_already_cut_runs_the_added_steps_only(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "taken back and run by hand" and out[0]["entry"] == rr.ENTRY_STEPS, out
    assert seen == {"resume": "checks", "seg_marker": False, "steps_marker": True}      # not cut again: its cuts, reaches, outcomes, assignments are kept
    assert "the added outcome and reach steps" in out[0]["said"]


def test_a_video_not_yet_cut_by_the_tray_chain_segmenter_is_re_run_from_segmentation_and_then_passes_the_added_steps(queues, monkeypatch):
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


# ---------------------------------------------------------------- the lot: its report, its exit code, its pause

def _outcomes(folder, stem, run=None, could=None, decided=0):
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"segments": [{"segment_num": k + 1, "outcome": "displaced_sa", "added_steps": {"reach": [1, 2]}} for k in range(decided)]}
    if run is not None:
        doc["added_steps_run"] = run
    if could is not None:
        doc["added_steps_could_not_run"] = {"cause": could, "pellets": []}
    (folder / ("%s_pellet_outcomes.json" % stem)).write_text(json.dumps(doc), encoding="utf-8")


def _lot(tmp_path):
    """four videos' files: two done (one by stored calls), one could not run, one not run yet"""
    from mousereach.added_steps import lot
    names = ["20200101_ABC990%d_P1" % k for k in range(1, 5)]
    _outcomes(tmp_path / names[0], names[0], decided=3, run={"calls": {"source": "precomputed"}, "left_with_a_person": [
        {"segment_num": 4, "kind": "not sure", "reason": "outcome open"}, {"segment_num": 5, "kind": "not sure", "reason": "floor (bench / reopened)"}]})
    _outcomes(tmp_path / names[1], names[1], decided=1, run={"calls": {"source": "computed"}, "left_with_a_person": [
        {"segment_num": 2, "kind": "not sure", "reason": "outcome open (candidates disagree)"}]})
    _outcomes(tmp_path / names[2], names[2], could="the frozen chain's folder cannot be reached (Z:\\chain)")
    _outcomes(tmp_path / names[3], names[3])
    return lot, names, (lambda v: [("the triage queue", tmp_path / v)])


def test_the_lot_report_counts_decided_not_sure_by_rule_and_could_not_run_by_cause(tmp_path):
    lot, names, places = _lot(tmp_path)
    res = lot.lot_report(names, places_of=places)
    assert (res["videos_done"], res["decided"]) == (2, 4)
    assert res["not_sure"] == {"outcome open": 2, "floor": 1}
    assert res["could_not_run"] == {"the frozen chain's folder cannot be reached (Z:\\chain)": [names[2]]} and res["not_yet"] == [names[3]]
    text = "\n".join(res["lines"])
    assert "videos run: 2 (stored calls 1, chain run 1" in text and "pellets decided: 4" in text
    assert "COULD NOT RUN (nothing judged; not done, tried again when sent again): 1" in text and names[2] in text


def test_the_command_writes_the_lot_report_and_ends_with_an_error_when_a_video_could_not_run(tmp_path, monkeypatch, capsys):
    lot, names, places = _lot(tmp_path)
    monkeypatch.setattr(lot, "_places", lambda v: places(v))
    listing = tmp_path / "lot_001.txt"
    listing.write_text("\n".join(names) + "\n", encoding="utf-8")
    assert rr.main(["--lot-report", "--list", str(listing)]) == 1
    assert "COULD NOT RUN" in capsys.readouterr().out
    assert "pellets decided: 4" in (tmp_path / "lot_001.txt.added_steps_report.txt").read_text(encoding="utf-8")
    assert (tmp_path / "lot_001.txt.could_not_run.txt").read_text(encoding="utf-8").split() == [names[2]]      # ready to be sent again
    listing.write_text("\n".join(names[:2]) + "\n", encoding="utf-8")
    assert rr.main(["--lot-report", "--list", str(listing)]) == 0                                              # every video done: no error


def test_a_lot_stops_sending_when_too_many_videos_could_not_run(tmp_path):
    from mousereach.added_steps import lot
    names = ["20200102_ABC99%02d_P1" % k for k in range(40)]
    for v in names[:4]:
        _outcomes(tmp_path / v, v, could="stage ep_0 of the chain ended with error 1")
    places = lambda v: [("Processing", tmp_path / v)]                   # noqa: E731
    assert lot.paused(names[:3], 100, places_of=places) is None                         # 3 videos, 3% of the lot: goes on
    why = lot.paused(names[:4], 100, places_of=places)
    assert "paused" in why and "4 x stage ep_0" in why                                  # more than 3 videos
    assert "paused" in lot.paused(names[:2], 20, places_of=places)                      # more than 5% of a lot of 20
    assert lot.paused(names[4:], 20, places_of=places) is None


def test_a_paused_lot_sends_no_further_video_and_says_why(queues, monkeypatch):
    env = queues
    _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    other = "20200101_ABC9908_P1"
    b2 = triage_bundle(env, stem=other, answered=False)
    _trial_cut(b2, other)
    _row(env, other, "triage")
    before = _files(b2)
    monkeypatch.setattr(rr, "_lot_paused", lambda sent, n: "the lot is paused: the added steps could not run on 4 of the 4 video(s) sent so far")
    out = rr.rerun_from_segmentation([V, other], added_steps=True)
    assert out[0]["did"].startswith("taken back") and out[1]["did"] == "not sent" and "paused" in out[1]["said"]
    assert _files(b2) == before                                         # the second video is exactly where it was


def test_a_chain_that_is_not_set_up_sends_no_video_at_all(queues, monkeypatch):
    env = queues
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _row(env, V, "triage")
    before = _files(b)
    monkeypatch.setattr(rr, "_steps_preflight", lambda: "1 of the 164 files of the hash list differ from it")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "not sent" and "hash list" in out[0]["said"] and _files(b) == before


# ---------------------------------------------------------------- a person's boundaries and a person's work go through the new-steps-only entry

def _persons_cuts(bundle, how="human", stem=V):
    doc = {"overall_confidence": 1.0, "boundaries": []}
    doc.update({"boundary_source": "human"} if how == "human" else {"cuts_confirmed": {"by": "tester", "at": "2026-12-01T10:00:00", "note": "uneven cadence"}})
    (bundle / ("%s_segments.json" % stem)).write_text(json.dumps(doc), encoding="utf-8")


def _open_recheck(bundle, stem=V):
    (bundle / ("%s_causal_review.json" % stem)).write_text(json.dumps({"segments": [
        {"segment_num": 3, "segment_span": {"start": 100, "end": 199}, "answers": {"reviewed": False, "recheck": {"asked_at": "2026-12-01T10:00:00"}}}]}),
        encoding="utf-8")


@pytest.mark.parametrize("how", ["human", "confirmed"])
def test_a_video_whose_boundaries_a_person_set_or_confirmed_runs_the_added_steps_only_and_is_not_cut_again(queues, monkeypatch, how):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _persons_cuts(b, how)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "taken back and run by hand" and out[0]["entry"] == rr.ENTRY_STEPS, out
    assert seen == {"resume": "checks", "seg_marker": False, "steps_marker": True}


def test_the_plain_command_still_refuses_a_persons_cuts(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    _persons_cuts(b)
    _row(env, V, "triage")
    before = _files(b)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "holds a person's work" in out[0]["said"] and _files(b) == before


def test_a_persons_mark_in_the_files_does_not_refuse_the_new_steps_only_entry_but_does_the_from_segmentation_entry(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    outc = b / ("%s_pellet_outcomes.json" % V)
    outc.write_text(json.dumps({"segments": [{"segment_num": 3, "outcome": "retrieved", "human_verified": True}]}), encoding="utf-8")
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V], preview=False, added_steps=True)
    assert out[0]["entry"] == rr.ENTRY_STEPS and out[0]["did"].startswith("taken back"), out
    assert "human_verified" in (env["roots"]["PROCESSING"] / ("%s_pellet_outcomes.json" % V)).read_text(encoding="utf-8")      # the person's mark travels as it was
    # neither the tray-chain segmenter's nor a person's cuts: the from-segmentation entry would replace the mark, so it refuses as before
    env2_b = triage_bundle(env, stem="20200101_ABC9902_P1", answered=False)
    (env2_b / "20200101_ABC9902_P1_pellet_outcomes.json").write_text(outc.read_text(encoding="utf-8") if outc.exists() else
                                                                      json.dumps({"segments": [{"segment_num": 3, "human_verified": True}]}), encoding="utf-8")
    _row(env, "20200101_ABC9902_P1", "triage")
    out = rr.rerun_from_segmentation(["20200101_ABC9902_P1"], added_steps=True)
    assert out[0]["did"] == "refused" and "holds a person's work" in out[0]["said"], out


def test_an_open_are_you_sure_refuses_the_re_cut_but_not_the_new_steps_only_entry(queues, monkeypatch):
    env = queues
    seen = _seen(env, monkeypatch)
    b = triage_bundle(env, answered=False)
    _trial_cut(b)
    _open_recheck(b)
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "are you sure" in out[0]["said"], out                   # the plain command, as it was
    _persons_cuts(b)
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["entry"] == rr.ENTRY_STEPS and out[0]["did"].startswith("taken back"), out


def test_someone_at_work_on_the_video_still_refuses_the_new_steps_only_entry(queues, monkeypatch):
    env = queues
    b = triage_bundle(env, answered=False)
    _persons_cuts(b)
    _row(env, V, "triage")
    from mousereach.review import review_claims
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "somepc/someone")
    before = _files(b)
    out = rr.rerun_from_segmentation([V], added_steps=True)
    assert out[0]["did"] == "refused" and "open in a review window" in out[0]["said"] and _files(b) == before


def test_preview_names_the_entry_and_why(queues):
    env = queues
    b = triage_bundle(env, answered=False)
    _row(env, V, "triage")
    for prep, entry, why in ((lambda: None, "FROM SEGMENTATION", "no person set or confirmed its boundaries"),
                             (lambda: _trial_cut(b), "ADDED STEPS ONLY", "the version 3 segmenter's already"),
                             (lambda: _persons_cuts(b, "human"), "ADDED STEPS ONLY", "set by a person"),
                             (lambda: _persons_cuts(b, "confirmed"), "ADDED STEPS ONLY", "confirmed by a person")):
        prep()
        said = rr.rerun_from_segmentation([V], preview=True, added_steps=True)[0]["said"]
        assert entry in said and why in said, said

"""The added steps of the pellet outcome algorithm and the causal reach assignment algorithm (mousereach/added_steps).

What is pinned:
  * they run in normal processing, once per outcomes file, and only when a pellet is open; the settings' switch turns them off; a take-back's marker runs
    them whatever the switch says;
  * what they write is algorithm output in the video's own outcome and assignment files, each decided pellet naming which algorithm's steps decided the
    outcome and which named the reach, the replaced files kept; never a review record; a pellet that is not open (a person answered it) is never written;
    a pellet the chain leaves open keeps its records as they were;
  * a later pass of the assignment step does not lose the reaches they named;
  * the chain and its inputs are verified against their hash lists before it runs; steps that cannot run change nothing and never fail the video.
The take-back that sends a waiting triage video through them is pinned in test_added_steps_take_back.py.

Built under tmp_path with invented ids; the chain is a stand-in (a real one is never started), and nothing here touches a live folder or database.
"""
import hashlib
import json
import sys

import pytest

from mousereach import added_steps
from mousereach.added_steps import apply, runner
from mousereach.pipeline import fsutil

S = "20200101_ABC9901_P1"
BOUNDS = [100, 1900, 3700, 5500]            # three pellets: segments 1, 2, 3


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _reach(rid, seg, s, e, label="triaged", ifr=None):
    r = {"reach_id": rid, "segment_num": seg, "start_frame": s, "end_frame": e, "label": label, "is_causal": label.startswith("causal_"),
         "segment_outcome": "triaged", "segment_ifr": ifr}
    if label == "triaged":
        r["triage_reason"] = "both_uncertain"
    return r


@pytest.fixture
def video(tmp_path, monkeypatch):
    """a video's files in a folder: pellets 1 and 2 sent to a person by today's steps, pellet 3 sent too but answered by a person (so not open)"""
    d = tmp_path / "proc"
    d.mkdir()
    (d / ("%s_segments.json" % S)).write_text(json.dumps({"boundaries": BOUNDS, "segmenter_version": "3.0.0", "segmenter_trial": True}), encoding="utf-8")
    flagged = {"outcome": "triaged", "outcome_known_frame": None, "interaction_frame": None, "stage": "stage_99_residual_triage", "flagged_for_review": True,
               "flag_reason": "fell_through_all_committing_stages"}
    (d / ("%s_pellet_outcomes.json" % S)).write_text(json.dumps({"video_id": S, "detector": "v6_cascade", "detector_version": "6.1.0", "segments": [
        dict(flagged, segment_num=1), dict(flagged, segment_num=2, interaction_frame=2010), dict(flagged, segment_num=3)]}, indent=2), encoding="utf-8")
    (d / ("%s_reach_assignments.json" % S)).write_text(json.dumps({"video_id": S, "detector": "assignment_v2", "version": "2.1.0", "n_reaches": 5, "reaches": [
        _reach(1, 1, 200, 210), _reach(2, 1, 400, 412),
        _reach(3, 2, 2000, 2015, ifr=2010), _reach(4, 2, 2300, 2310, ifr=2010),
        _reach(5, 3, 3800, 3811)]}, indent=2), encoding="utf-8")
    (d / ("%s_causal_review.json" % S)).write_text(json.dumps({"segments": [{"segment_num": 3, "human": {"outcome": "retrieved"}, "answers": {"reviewed": True}}]}),
                                                   encoding="utf-8")
    import mousereach.review.triage_status as ts
    real = ts.triaged_segments

    def status(folder, vid, *a, **k):          # the tool's own rule on the two files; pellet 3 carries a person's answer
        o = json.loads((folder / ("%s_pellet_outcomes.json" % vid)).read_text(encoding="utf-8"))
        asg = json.loads((folder / ("%s_reach_assignments.json" % vid)).read_text(encoding="utf-8"))
        return type("St", (), {"unresolved": real(o, asg) - {3}})
    monkeypatch.setattr(ts, "triage_status", status)
    return d


def _result(**rows):
    out = {}
    for frame, row in rows.items():
        pid = "%s|%s" % (S, frame[1:])
        out[pid] = dict(row, pellet_id=pid)
    return {"rows": out, "chain_sha256": "ab" * 32}


FREED_1 = {"state": "freed", "outcome": "displaced", "reach": (400, 412), "outcome_by": "incell_v1", "reach_by": "chain+forest_v3"}
OPEN_2 = {"state": "person: outcome open"}
FREED_3 = {"state": "freed", "outcome": "retrieved", "reach": (3800, 3811), "outcome_by": "gone_v2", "reach_by": "forest_v3"}


def _docs(d):
    return (json.loads((d / ("%s_pellet_outcomes.json" % S)).read_text(encoding="utf-8")),
            json.loads((d / ("%s_reach_assignments.json" % S)).read_text(encoding="utf-8")))



def _same_but_for_the_run_note(video, out0, asg0):
    out, asg = _docs(video)
    out.pop("added_steps_run", None)
    return (out, asg) == (out0, asg0)


def _marker(video):
    m = video / ("%s%s" % (S, added_steps.MARKER_SUFFIX))
    m.write_text("{}", encoding="utf-8")
    return m


# ---------------------------------------------------------------- when they run

def test_they_run_in_normal_processing_once_per_outcomes_file(video, tmp_path, monkeypatch):
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    called = []

    def chain(folder, vid, cfg):
        called.append(vid)
        return _result(f100=FREED_1, f1900=OPEN_2)
    said = added_steps.run_step(video, S, cfg={}, run_chain=chain)       # no marker, nothing set: the default is on
    assert "2 open pellet(s), 1 decided, 1 left with a person" in said
    assert added_steps.already_ran(video, S)
    added_steps.run_step(video, S, cfg={}, run_chain=chain)              # a retry, a restart, a return from triage: the same outcomes file
    assert called == [S]


def test_the_switch_turns_them_off_and_then_nothing_changes(video):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    off = {"run_in_normal_processing": False}
    assert added_steps.run_step(video, S, cfg=off, run_chain=lambda *a: pytest.fail("switched off: the chain is not called")) is None
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before


def test_a_take_backs_marker_runs_them_whatever_the_switch_says(video, tmp_path, monkeypatch):
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    _marker(video)
    called = []
    added_steps.run_step(video, S, cfg={"run_in_normal_processing": False}, run_chain=lambda f, v, c: (called.append(v), _result(f100=FREED_1))[1])
    assert called == [S] and _docs(video)[0]["segments"][0]["outcome"] == "displaced_sa"


def test_the_marker_is_a_run_marker_and_never_a_bundles_file(tmp_path):
    name = "%s%s" % (S, added_steps.MARKER_SUFFIX)
    assert fsutil.is_run_marker(name, S)
    assert fsutil.without_run_markers([name, "%s_segments.json" % S], S) == ["%s_segments.json" % S]
    (tmp_path / name).write_text("{}", encoding="utf-8")
    assert fsutil.remove_run_markers(tmp_path, S) == [name]              # filed or back in a queue: the run has ended


def test_a_video_with_no_open_pellet_is_not_given_to_the_chain(video, monkeypatch):
    import mousereach.review.triage_status as ts
    monkeypatch.setattr(ts, "triage_status", lambda *a, **k: type("St", (), {"unresolved": set()}))
    out0, asg0 = _docs(video)
    assert added_steps.run_step(video, S, cfg={}, run_chain=lambda *a: pytest.fail("no open pellet: the chain is not called")) is None
    assert _same_but_for_the_run_note(video, out0, asg0)
    assert _docs(video)[0]["added_steps_run"]["open_pellets"] == 0 and added_steps.already_ran(video, S)


def test_steps_that_cannot_run_change_nothing_and_are_tried_again_at_the_next_pass(video):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    called = []

    def chain(folder, vid, cfg):
        called.append(vid)
        raise runner.StepsUnavailable("3 of the 164 files of the hash list differ from it")
    said = added_steps.run_step(video, S, cfg={}, run_chain=chain)
    assert "could not run, the video goes on as without them" in said and "hash list" in said
    assert {p.name: p.read_bytes() for p in video.iterdir()} == before   # exactly as without the steps
    added_steps.run_step(video, S, cfg={}, run_chain=chain)
    assert called == [S, S]


# ---------------------------------------------------------------- what they write

def test_a_decided_pellet_becomes_algorithm_output_naming_the_steps_that_decided(video, tmp_path):
    old_out, old_asg = [(video / ("%s%s" % (S, x))).read_bytes() for x in ("_pellet_outcomes.json", "_reach_assignments.json")]
    review = (video / ("%s_causal_review.json" % S)).read_bytes()
    summ = apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2), archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    seg1 = out["segments"][0]
    assert seg1["outcome"] == "displaced_sa" and seg1["flagged_for_review"] is False and "flag_reason" not in seg1
    assert seg1["stage"] == "added_steps:incell_v1"
    block = seg1["added_steps"]
    assert block["outcome_decided_by"] == {"algorithm": "pellet outcome algorithm", "steps": ["incell_v1"]}
    assert block["reach_decided_by"] == {"algorithm": "causal reach assignment algorithm", "steps": ["chain", "forest_v3"]}
    assert block["reach"] == [400, 412]
    assert block["before"]["outcome"] == "triaged" and block["before"]["stage"] == "stage_99_residual_triage"
    r1, r2 = asg["reaches"][0], asg["reaches"][1]
    assert (r1["label"], r1["is_causal"]) == ("miss", False) and (r2["label"], r2["is_causal"]) == ("causal_displaced_sa", True)
    assert "triage_reason" not in r2 and asg["added_steps"] is True
    run = out["added_steps_run"]
    assert run["chain"] == added_steps.CHAIN_NAME and run["chain_sha256"] == "ab" * 32 and (run["open_pellets"], run["decided"]) == (2, 1)
    assert run["left_with_a_person"] == [{"segment_num": 2, "reason": "outcome open"}]
    assert (tmp_path / "kept" / ("%s_pellet_outcomes.json" % S)).read_bytes() == old_out
    assert (tmp_path / "kept" / ("%s_reach_assignments.json" % S)).read_bytes() == old_asg
    assert (video / ("%s_causal_review.json" % S)).read_bytes() == review          # never a review record, never a person's answer
    assert [d["segment_num"] for d in summ["decided"]] == [1] and [x["segment_num"] for x in summ["left"]] == [2]


def test_a_pellet_left_with_a_person_keeps_its_records_and_stays_open(video, tmp_path):
    out0, asg0 = _docs(video)
    apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2), archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    assert out["segments"][1] == out0["segments"][1]
    assert [r for r in asg["reaches"] if r["segment_num"] == 2] == [r for r in asg0["reaches"] if r["segment_num"] == 2]
    from mousereach.review.triage_status import triaged_segments
    assert triaged_segments(out, asg) == {2, 3}                         # pellet 1 no longer asks; 2 does; 3 is the person's


def test_a_pellet_a_person_answered_is_never_written(video, tmp_path):
    out0, asg0 = _docs(video)
    summ = apply.write_decisions(video, S, _result(f3700=FREED_3), archive_dir=tmp_path / "kept")
    assert summ["decided"] == [] and _same_but_for_the_run_note(video, out0, asg0)
    assert not (tmp_path / "kept").exists()                             # nothing replaced, nothing to keep


def test_a_reach_the_detector_does_not_have_leaves_the_pellet_with_a_person(video, tmp_path):
    out0, asg0 = _docs(video)
    summ = apply.write_decisions(video, S, _result(f100=dict(FREED_1, reach=(401, 412))), archive_dir=tmp_path / "kept")
    assert summ["decided"] == [] and "not one of the segment's detected reaches" in summ["left"][0]["reason"]
    assert _same_but_for_the_run_note(video, out0, asg0)


def test_an_untouched_call_makes_every_reach_of_the_pellet_a_miss(video, tmp_path):
    apply.write_decisions(video, S, _result(f100={"state": "freed", "outcome": "untouched", "reach": None, "outcome_by": "U1b", "reach_by": ""}),
                          archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    block = out["segments"][0]["added_steps"]
    assert out["segments"][0]["outcome"] == "untouched" and block["reach"] is None and block["reach_decided_by"] is None
    assert block["outcome_decided_by"]["steps"] == ["U1b"]
    assert [(r["label"], r["is_causal"]) for r in asg["reaches"] if r["segment_num"] == 1] == [("miss", False), ("miss", False)]


def test_the_interaction_frame_is_kept_only_inside_the_named_reach(video, tmp_path):
    apply.write_decisions(video, S, _result(f100=FREED_1, f1900=dict(FREED_1, reach=(2000, 2015))), archive_dir=tmp_path / "kept")
    out = _docs(video)[0]
    assert out["segments"][1]["interaction_frame"] == 2010
    assert out["segments"][0]["interaction_frame"] is None              # the chain names a reach, not a frame: none is invented


def test_a_later_pass_of_the_assignment_step_does_not_lose_the_reach_they_named(video, tmp_path):
    asg_path = video / ("%s_reach_assignments.json" % S)
    as_the_step_writes_it = asg_path.read_bytes()
    apply.write_decisions(video, S, _result(f100=FREED_1), archive_dir=tmp_path / "kept")
    asg_path.write_bytes(as_the_step_writes_it)                         # the video came back from triage: reach assignment ran again
    said = added_steps.run_step(video, S, cfg={}, run_chain=lambda *a: pytest.fail("the same outcomes file: the chain is not called again"))
    assert "put back" in said
    asg = _docs(video)[1]
    assert asg["reaches"][1]["label"] == "causal_displaced_sa" and asg["added_steps"] is True


# ---------------------------------------------------------------- the chain call

def _fake_chain(tmp_path, body):
    chain = tmp_path / "chain"
    chain.mkdir()
    (chain / "score.py").write_text(body, encoding="utf-8")
    hf = chain / "FROZEN_fake_prod3.sha256"
    hf.write_text("%s  %s\n" % (hashlib.sha256((chain / "score.py").read_bytes()).hexdigest(), chain / "score.py"), encoding="utf-8")
    return {"chain_dir": str(chain), "python": [sys.executable], "run_root": str(tmp_path / "runs")}


SCORE = ("import os\n"
         "rows = 'pellet_id,state,outcome_call,outcome_by,reach_call,reach_by,reason_group\\n"
         "%s|100,freed,displaced,incell_v1,400-412,chain+forest_v3,fell_through\\n%s|1900,person: outcome open,,,,,fell_through\\n'\n"
         "open(os.path.join(os.environ['PROD_OUT'], 'JOINTS_rows_stage8_one.csv'), 'w').write(rows)\n"
         "assert os.path.isfile(os.path.join(os.environ['PROD_QDIR'], '%s', '%s_segments.json'))\n") % (S, S, S, S)
STAGES = (("score_calls_prod", "score", ["score.py"], {}),)


def test_a_run_gives_the_chain_a_copy_of_the_videos_files_and_reads_its_rows(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    res = runner.run_chain(video, S, cfg, stages=STAGES)
    assert res["rows"]["%s|100" % S]["outcome"] == "displaced" and res["rows"]["%s|100" % S]["reach"] == (400, 412)
    assert (res["rows"]["%s|100" % S]["outcome_by"], res["rows"]["%s|100" % S]["reach_by"]) == ("incell_v1", "chain+forest_v3")
    assert res["rows"]["%s|1900" % S]["state"] == "person: outcome open" and len(res["chain_sha256"]) == 64
    assert not list((tmp_path / "runs").glob("*/q"))                    # the copies of the video's files are removed after the run


def test_a_changed_chain_file_is_refused_before_anything_runs(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    (tmp_path / "chain" / "score.py").write_text(SCORE + "# edited\n", encoding="utf-8")
    with pytest.raises(runner.StepsUnavailable, match="differ from it"):
        runner.run_chain(video, S, cfg, stages=STAGES)
    assert not (tmp_path / "runs").exists()


def test_a_stage_that_fails_decides_nothing(video, tmp_path):
    cfg = _fake_chain(tmp_path, "raise SystemExit(3)\n")
    with pytest.raises(runner.StepsUnavailable, match="ended with error 3"):
        runner.run_chain(video, S, cfg, stages=STAGES)


def test_a_video_the_chain_would_read_from_another_place_is_refused(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    listing = tmp_path / "filed_videos.csv"
    listing.write_text("video,folder\n%s,PRJ/C01\n" % S, encoding="utf-8")
    with pytest.raises(runner.StepsUnavailable, match="not from the bundle's own files"):
        runner.run_chain(video, S, dict(cfg, reads_elsewhere_lists=[str(listing)]), stages=STAGES)


def test_steps_that_are_not_set_up_cannot_run(video):
    with pytest.raises(runner.StepsUnavailable, match="chain_dir"):
        runner.run_chain(video, S, {})


def test_the_chains_inputs_outside_its_own_list_are_verified_too(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    cache = tmp_path / "paths.json"
    cache.write_text("{}", encoding="utf-8")
    extra = tmp_path / "INPUTS.sha256"
    extra.write_text("%s  %s\n" % (hashlib.sha256(b"{}").hexdigest(), cache), encoding="utf-8")
    cfg["extra_hash_files"] = [str(extra)]
    assert runner.run_chain(video, S, cfg, stages=STAGES)["rows"]
    cache.unlink()                                                      # the cache the chain reads by a fixed path is gone
    with pytest.raises(runner.StepsUnavailable, match="INPUTS.sha256 differ"):
        runner.run_chain(video, S, cfg, stages=STAGES)


def test_a_run_of_one_video_gives_the_ssret_stage_its_columns(tmp_path):
    runner._measure_columns(tmp_path)
    assert (tmp_path / "measure_columns.csv").read_text(encoding="utf-8") == "pellet_id,stop,tracks\n"      # a header, no row: no pellet's reading changes
    names = [s[0] for s in runner.STAGES]
    assert names.index("measure_columns") == names.index("ssret") - 1


def test_the_orchestrators_step_never_fails_the_video(monkeypatch, tmp_path):
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    logged = []
    db = type("Db", (), {"log_step": lambda self, *a, **k: logged.append((a, k))})()
    me = type("Orc", (), {"processing_dir": tmp_path, "db": db, "_video_beside_pose": lambda self, *a, **k: None})()

    def boom(*a, **k):
        raise RuntimeError("the settings file is damaged")
    monkeypatch.setattr(added_steps, "already_ran", lambda *a: True)
    monkeypatch.setattr(added_steps, "run_step", boom)
    PO._added_steps(me, S)                                              # steps that raise: said in the log, the run goes on
    assert "the video goes on" in logged[-1][1]["message"]
    monkeypatch.setattr(added_steps, "run_step", lambda *a, **k: None)
    logged.clear()
    PO._added_steps(me, S)
    assert logged == []                                                 # nothing to do: nothing said


# ---------------------------------------------------------------- stored calls instead of a chain run

def _calls_folder(tmp_path, decided=True):
    for name in ("%s_reaches.json" % S, "%s.mp4" % S, "%sDLC_resnet101_TestModelshuffle3_100.h5" % S):      # the video's other input files
        (tmp_path / "proc" / name).write_bytes(b"{}")
    d = tmp_path / "calls"
    (d / "b007").mkdir(parents=True)
    (d / "DECIDED_all.csv").write_text(
        "pellet_id,outcome,reach_start,reach_end,deciding_step,batch\n"
        + ("%s|100,displaced,400,412,outcome: incell_v1; reach: chain+forest_v3,b007\n" % S if decided else ""), encoding="utf-8")
    (d / "LEFT_WITH_PERSON_all.csv").write_text(
        "pellet_id,reason,state,sent_reason_today,batch\n%s|1900,outcome open,person: outcome open,fell_through,b007\n"
        "%s|3700,outcome open,person: outcome open,fell_through,b007\n" % (S, S), encoding="utf-8")
    (d / "b007" / "JOINTS_rows_stage8_b007_calls_prod.csv").write_text("pellet_id\n", encoding="utf-8")
    return d


def _ordered_with_stored_calls(video, calls):
    _marker(video).write_text(json.dumps({"calls_from": str(calls)}), encoding="utf-8")


def test_stored_calls_for_the_videos_present_files_are_written_without_a_chain_run(video, tmp_path, monkeypatch):
    from mousereach.added_steps import precomputed
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    calls = _calls_folder(tmp_path)
    result, why = precomputed.lookup(calls, video, S)
    assert why == "" and result["rows"]["%s|100" % S]["reach"] == (400, 412) and result["calls"]["batch"] == "b007"
    _ordered_with_stored_calls(video, calls)
    said = added_steps.run_step(video, S, cfg={}, run_chain=lambda *a: pytest.fail("stored calls fit: the chain is not run"))
    assert "stored calls of batch b007" in said and "1 decided" in said
    out, asg = _docs(video)
    assert out["segments"][0]["added_steps"]["outcome_decided_by"]["steps"] == ["incell_v1"]
    assert out["segments"][0]["added_steps"]["reach_decided_by"]["steps"] == ["chain", "forest_v3"]
    assert asg["reaches"][1]["label"] == "causal_displaced_sa"
    src = out["added_steps_run"]["calls"]
    assert src["source"] == "precomputed" and src["batch"] == "b007" and set(src["tables_sha256"]) == {"DECIDED_all.csv", "LEFT_WITH_PERSON_all.csv"}


def test_stored_and_computed_calls_write_the_same_files(video, tmp_path, monkeypatch):
    from mousereach.added_steps import precomputed
    start = {p.name: p.read_bytes() for p in video.iterdir()}
    stored, _ = precomputed.lookup(_calls_folder(tmp_path), video, S)
    apply.write_decisions(video, S, stored, archive_dir=tmp_path / "k1")
    a = _docs(video)
    for name, data in start.items():
        (video / name).write_bytes(data)
    apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2, f3700=OPEN_2), archive_dir=tmp_path / "k2")
    b = _docs(video)
    for out in (a[0], b[0]):
        for k in ("calls", "ran_at", "chain_sha256"):
            out["added_steps_run"].pop(k)
    assert a == b


def test_a_file_changed_after_the_stored_run_sends_the_video_to_the_chain(video, tmp_path, monkeypatch):
    import os
    import time
    from mousereach.added_steps import precomputed
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    calls = _calls_folder(tmp_path)
    later = time.time() + 3600
    os.utime(video / ("%s_pellet_outcomes.json" % S), (later, later))
    result, why = precomputed.lookup(calls, video, S)
    assert result is None and "changed after the stored run" in why
    _ordered_with_stored_calls(video, calls)
    called = []
    said = added_steps.run_step(video, S, cfg={}, run_chain=lambda f, v, c: (called.append(v), _result(f100=FREED_1, f1900=OPEN_2))[1])
    assert called == [S] and "stored calls were not used" in said
    assert _docs(video)[0]["added_steps_run"]["calls"] == {"source": "computed"}


def test_stored_calls_that_do_not_fit_the_present_files_are_not_used(video, tmp_path):
    from mousereach.added_steps import precomputed
    calls = _calls_folder(tmp_path)
    assert precomputed.lookup(calls, video, "20200101_ABC9902_P1") == (None, "no stored call for it")
    seg = video / ("%s_segments.json" % S)
    seg.write_text(json.dumps({"boundaries": [90, 1900, 3700, 5500]}), encoding="utf-8")            # cut again since: another first frame
    assert "not a segment of its present cuts" in precomputed.lookup(calls, video, S)[1]
    seg.write_text(json.dumps({"boundaries": BOUNDS}), encoding="utf-8")
    asg_path = video / ("%s_reach_assignments.json" % S)
    asg = json.loads(asg_path.read_text(encoding="utf-8"))
    asg["reaches"][1]["end_frame"] = 413                                                           # the reaches were detected again since
    asg_path.write_text(json.dumps(asg), encoding="utf-8")
    assert "not one of that pellet's present reaches" in precomputed.lookup(calls, video, S)[1]
    assert precomputed.lookup(tmp_path / "nowhere", video, S)[0] is None


def test_an_open_pellet_without_a_stored_call_sends_the_video_to_the_chain(video, tmp_path):
    from mousereach.added_steps import precomputed
    calls = _calls_folder(tmp_path, decided=False)                      # the stored run has no row for pellet 1, which is open
    assert "open now and the stored run has no call" in precomputed.lookup(calls, video, S)[1]

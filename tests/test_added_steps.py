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
import shutil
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
    out["detector_version"], asg["version"] = out0["detector_version"], asg0["version"]        # a complete turn raises the two stamps, nothing else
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
    assert "2 open pellet(s), 1 decided, 1 not sure and left with a person" in said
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
    added_steps.run_step(video, S, cfg={"run_in_normal_processing": False}, run_chain=lambda f, v, c: (called.append(v), _result(f100=FREED_1, f1900=OPEN_2))[1])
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
    assert (_docs(video)[0]["detector_version"], _docs(video)[1]["version"]) == ("6.2.0", "2.2.0")


def test_steps_that_could_not_run_decide_nothing_record_the_cause_and_are_tried_again(video):
    """COULD NOT RUN: nothing was judged. The video is not done: no decision, no raised version, the cause on file per open pellet, and a retry at
    the next pass. The outcomes file keeps its modified time (its algorithm output did not change)."""
    out_path = video / ("%s_pellet_outcomes.json" % S)
    out0, asg0 = _docs(video)
    mtime0 = out_path.stat().st_mtime
    called = []

    def chain(folder, vid, cfg):
        called.append(vid)
        raise runner.StepsUnavailable("3 of the 164 files of the hash list differ from it")
    status = added_steps.run_step_status(video, S, cfg={}, run_chain=chain)
    assert "COULD NOT RUN" in status["said"] and "hash list" in status["could_not_run"] and status["decided"] == 0
    out, asg = _docs(video)
    note = out.pop("added_steps_could_not_run")
    assert (out, asg) == (out0, asg0)                                   # no decision, versions as the earlier steps stamped them
    assert not added_steps.already_ran(video, S) and out["detector_version"] == "6.1.0" and asg["version"] == "2.1.0"
    assert [(x["segment_num"], x["kind"]) for x in note["pellets"]] == [(1, "could not run"), (2, "could not run")]
    assert "hash list" in note["cause"] and out_path.stat().st_mtime == mtime0
    added_steps.run_step(video, S, cfg={}, run_chain=chain)
    assert called == [S, S]                                             # tried again at the next pass


def test_one_pellet_nobody_judged_keeps_the_whole_video_from_being_done(video, tmp_path):
    """NOT SURE and COULD NOT RUN are never mixed: when the chain could not judge one open pellet, the calls it made for the others are not written
    either, and the video is tried again."""
    out0, asg0 = _docs(video)
    result = _result(f100=FREED_1, f1900={"state": "person: step could not run (no pose cache)"})
    status = added_steps.run_step_status(video, S, cfg={}, run_chain=lambda *a: result)
    assert "no pose cache" in status["could_not_run"]
    out, asg = _docs(video)
    note = out.pop("added_steps_could_not_run")
    assert (out, asg) == (out0, asg0) and not added_steps.already_ran(video, S)
    assert note["pellets"] == [{"segment_num": 2, "cause": "step could not run (no pose cache)", "kind": "could not run"}]
    assert apply.kind_of("person: outcome open") == "not sure" and apply.kind_of("person: floor (bench / reopened)") == "not sure"
    assert apply.kind_of("person: sent reason unreadable") == "could not run" and apply.kind_of(None) == "could not run"


def test_a_pellet_the_picture_step_has_no_reading_for_is_not_sure_not_a_could_not_run(video, tmp_path, monkeypatch):
    """the chain's own tables do not hold every pellet id of the bundle (its cut differs by a few frames): the picture step has nothing to read for that
    pellet. That is judged and not sure: the pellet stays with a person, the other calls are written and the video is done"""
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    no_reading = {"state": "person: step could not run (no picture-net reading / bracket row)"}
    assert apply.kind_of(no_reading["state"]) == "not sure"
    status = added_steps.run_step_status(video, S, cfg={}, run_chain=lambda *a: _result(f100=FREED_1, f1900=no_reading))
    out, asg = _docs(video)
    assert status["could_not_run"] is None and status["decided"] == 1 and len(status["not_sure"]) == 1
    assert "added_steps_could_not_run" not in out and added_steps.already_ran(video, S)
    assert (out["detector_version"], asg["version"]) == ("6.2.0", "2.2.0")
    left = out["added_steps_run"]["left_with_a_person"]
    assert [(x["segment_num"], x["kind"]) for x in left] == [(2, "not sure")] and "no reading" in left[0]["reason"]


def test_a_complete_turn_after_a_could_not_run_clears_the_record_and_raises_the_versions(video, tmp_path, monkeypatch):
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    apply.note_could_not_run(video, S, "the frozen chain's folder cannot be reached")
    status = added_steps.run_step_status(video, S, cfg={}, run_chain=lambda *a: _result(f100=FREED_1, f1900=OPEN_2))
    out, asg = _docs(video)
    assert status["could_not_run"] is None and status["decided"] == 1 and status["not_sure"] == {"outcome open": 1}
    assert "added_steps_could_not_run" not in out and (out["detector_version"], asg["version"]) == ("6.2.0", "2.2.0")
    assert out["added_steps_run"]["left_with_a_person"] == [{"segment_num": 2, "kind": "not sure", "reason": "outcome open"}]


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
    assert run["left_with_a_person"] == [{"segment_num": 2, "kind": "not sure", "reason": "outcome open"}]
    assert (out["detector_version"], asg["version"]) == ("6.2.0", "2.2.0")     # the turn was complete: the files carry the algorithms' versions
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
    summ = apply.write_decisions(video, S, _result(f100=OPEN_2, f1900=OPEN_2, f3700=FREED_3), archive_dir=tmp_path / "kept")
    assert summ["decided"] == [] and _same_but_for_the_run_note(video, out0, asg0)
    assert not (tmp_path / "kept").exists()                             # nothing replaced, nothing to keep


def test_a_reach_the_detector_does_not_have_leaves_the_pellet_with_a_person(video, tmp_path):
    out0, asg0 = _docs(video)
    summ = apply.write_decisions(video, S, _result(f100=dict(FREED_1, reach=(401, 412)), f1900=OPEN_2), archive_dir=tmp_path / "kept")
    assert summ["decided"] == [] and "not one of the segment's detected reaches" in summ["left"][0]["reason"]
    assert _same_but_for_the_run_note(video, out0, asg0)


def test_an_untouched_call_makes_every_reach_of_the_pellet_a_miss(video, tmp_path):
    apply.write_decisions(video, S, _result(f100={"state": "freed", "outcome": "untouched", "reach": None, "outcome_by": "U1b", "reach_by": ""},
                                            f1900=OPEN_2), archive_dir=tmp_path / "kept")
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
    apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2), archive_dir=tmp_path / "kept")
    asg_path.write_bytes(as_the_step_writes_it)                         # the video came back from triage: reach assignment ran again
    said = added_steps.run_step(video, S, cfg={}, run_chain=lambda *a: pytest.fail("the same outcomes file: the chain is not called again"))
    assert "put back" in said
    asg = _docs(video)[1]
    assert asg["reaches"][1]["label"] == "causal_displaced_sa" and asg["added_steps"] is True and asg["version"] == "2.2.0"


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
    cfg = dict(_fake_chain(tmp_path, "raise SystemExit(3)\n"), retry_wait_s=0.01)
    with pytest.raises(runner.StepsUnavailable, match=r"ended with error 3 .*tried 2 time"):
        runner.run_chain(video, S, cfg, stages=STAGES)


def test_a_video_a_list_of_the_chain_names_is_run_on_the_bundles_own_files(video, tmp_path):
    """The chain reads a video its lists name from the place the list gives. The runner hands it copies of the lists without the video, through the
    launcher, so it reads the folder it is given; the lists themselves and the chain's files are not touched."""
    script = ("import os, json, sys\n"
              "listed = open(sys.argv[1]).read()\n"                    # the chain reads its list by a fixed path
              "import pandas\n"
              "table = pandas.read_csv(sys.argv[1])\n"
              "assert '%s' not in listed and '%s' not in set(table.video), 'the chain still sees the video in its list'\n"
              "assert 'OTHER_VIDEO' in listed\n" % (S, S)) + SCORE
    cfg = _fake_chain(tmp_path, script)
    listing = tmp_path / "filed_videos.csv"
    listing.write_text("video,folder\n%s,PRJ/C01\nOTHER_VIDEO,PRJ/C02\n" % S, encoding="utf-8")
    before = listing.read_bytes()
    stages = (("score_calls_prod", "score", ["score.py", str(listing)], {}),)
    res = runner.run_chain(video, S, dict(cfg, video_lists=[str(listing)]), stages=stages)
    assert res["rows"]["%s|100" % S]["outcome"] == "displaced" and res["lists_replaced"] == [str(listing)]
    assert listing.read_bytes() == before


def test_a_video_in_the_chains_own_cache_could_not_run(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    working = tmp_path / "paths.json"
    working.write_text(json.dumps({S: {}}), encoding="utf-8")
    with pytest.raises(runner.StepsUnavailable, match="its own per-video cache"):
        runner.run_chain(video, S, dict(cfg, cached_video_lists=[str(working)]), stages=STAGES)


def test_a_stage_that_fails_once_is_tried_again(video, tmp_path):
    flag = tmp_path / "failed_once"
    script = ("import os, sys\nflag = r'%s'\nif not os.path.exists(flag):\n    open(flag, 'w').close()\n    raise SystemExit(5)\n" % flag) + SCORE
    cfg = dict(_fake_chain(tmp_path, script), retry_wait_s=0.01)
    assert runner.run_chain(video, S, cfg, stages=STAGES)["rows"]
    assert len(list((tmp_path / "runs").iterdir())) >= 1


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


def _chain_with_a_scratch_input(tmp_path):
    """the fake chain plus one input it reads by a fixed path in a folder that can be cleaned (``scratch``), the hash list that names it and its permanent copy"""
    cfg = _fake_chain(tmp_path, SCORE)
    scratch, kept = tmp_path / "scratch" / "pack" / "index.bin", tmp_path / "permanent" / "pack" / "index.bin"
    for p in (scratch, kept):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"the frozen input")
    extra = tmp_path / "INPUTS.sha256"
    extra.write_text("%s  %s\n" % (hashlib.sha256(b"the frozen input").hexdigest(), scratch), encoding="utf-8")
    return dict(cfg, extra_hash_files=[str(extra)], restore_missing_inputs={str(scratch): str(kept)}), scratch, kept


def test_a_missing_input_of_the_chain_is_restored_from_its_permanent_copy_and_the_run_goes_on(video, tmp_path, caplog):
    cfg, scratch, kept = _chain_with_a_scratch_input(tmp_path)
    assert runner.restore_missing_inputs(cfg) == []                     # nothing missing: nothing done
    shutil.rmtree(tmp_path / "scratch")                                 # the folder was cleaned
    with caplog.at_level("WARNING", logger=runner.logger.name):
        assert runner.run_chain(video, S, cfg, stages=STAGES)["rows"]
        assert runner.run_chain(video, S, cfg, stages=STAGES)["rows"]   # the second run finds the file in place
    assert scratch.read_bytes() == b"the frozen input" and kept.read_bytes() == b"the frozen input"
    said = [r.getMessage() for r in caplog.records if "restored from the permanent copy" in r.getMessage()]
    assert len(said) == 1 and str(scratch) in said[0]                   # one WARNING, naming the file
    assert not [p for p in scratch.parent.iterdir() if p.name != scratch.name]      # no half-written file left beside it


def test_a_missing_list_of_cached_videos_is_restored_before_it_is_read(video, tmp_path):
    cfg, scratch, kept = _chain_with_a_scratch_input(tmp_path)
    cfg["cached_video_lists"] = [str(scratch)]                          # the list the runner itself reads is among the files that can go missing
    scratch.unlink()
    assert runner.run_chain(video, S, cfg, stages=STAGES)["rows"]
    assert runner.preflight(dict(cfg)) is None


def test_a_permanent_copy_that_does_not_match_the_hash_list_restores_nothing_and_the_steps_could_not_run(video, tmp_path):
    cfg, scratch, kept = _chain_with_a_scratch_input(tmp_path)
    scratch.unlink()
    kept.write_bytes(b"not the frozen input")
    with pytest.raises(runner.StepsUnavailable, match="permanent copy .* does not match the hash list"):
        runner.run_chain(video, S, cfg, stages=STAGES)
    assert not scratch.exists() and not (tmp_path / "runs").exists()   # nothing restored, nothing run
    assert "does not match the hash list" in runner.preflight(cfg)


def test_a_missing_input_with_no_permanent_copy_or_no_recorded_hash_could_not_run_with_that_cause(video, tmp_path):
    cfg, scratch, kept = _chain_with_a_scratch_input(tmp_path)
    scratch.unlink()
    kept.unlink()
    with pytest.raises(runner.StepsUnavailable, match="permanent copy .* cannot be read"):
        runner.run_chain(video, S, cfg, stages=STAGES)
    kept.write_bytes(b"the frozen input")
    with pytest.raises(runner.StepsUnavailable, match="no hash list of the settings names it"):
        runner.run_chain(video, S, dict(cfg, extra_hash_files=[]), stages=STAGES)
    assert not scratch.exists()


def test_a_could_not_restore_is_recorded_on_the_video_as_could_not_run(video, tmp_path):
    cfg, scratch, kept = _chain_with_a_scratch_input(tmp_path)
    scratch.unlink()
    kept.write_bytes(b"changed")
    status = added_steps.run_step_status(video, S, cfg=cfg, run_chain=lambda folder, vid, c: runner.run_chain(folder, vid, c, stages=STAGES))
    assert "COULD NOT RUN" in status["said"] and "does not match the hash list" in status["could_not_run"] and status["decided"] == 0
    assert "does not match the hash list" in _docs(video)[0]["added_steps_could_not_run"]["cause"]
    assert not added_steps.already_ran(video, S)                        # not done: tried again at the next pass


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
    monkeypatch.setattr(added_steps, "run_step_status", boom)
    PO._added_steps(me, S)                                              # steps that raise: a 'failed' line of the step, the run goes on
    assert "the video goes on" in logged[-1][1]["message"] and logged[-1][0][1:] == ("added_steps", "failed")
    monkeypatch.setattr(added_steps, "run_step_status", lambda *a, **k: {"said": None, "could_not_run": None})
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


def test_forest_rows_missing_for_a_video_with_reaches_is_a_failed_stage_not_a_judgement(video, tmp_path):
    ep = tmp_path / "ep"
    (ep / "forest").mkdir(parents=True)
    with pytest.raises(runner.StageFailed, match="wrote no row"):
        runner._features_check(ep, video, S)                            # the video has detected reaches and the table has none of them
    import pandas as pd
    pd.DataFrame({"video": [S, S]}).to_parquet(ep / "forest" / "features.parquet")
    runner._features_check(ep, video, S)
    (video / ("%s_reach_assignments.json" % S)).write_text(json.dumps({"reaches": []}), encoding="utf-8")
    (ep / "forest" / "features.parquet").unlink()
    runner._features_check(ep, video, S)                                # no detected reach: no row is right, the forest has nothing to choose


def test_the_stage_that_lists_open_pellets_is_judged_by_its_table_not_its_exit_code(video, tmp_path):
    """the chain's own stage ends with an error after writing an EMPTY table (a video with no open pellet): that is "no open pellet", not a failure;
    no table at all is a failed stage"""
    body = "import os\nopen(os.path.join(os.environ['PROD_EP'], 'queue_today.csv'), 'w').write('\\n')\nraise SystemExit(1)\n"
    cfg = dict(_fake_chain(tmp_path, body), retry_wait_s=0.01)
    stages = (("today", "py_table", ["score.py"], {}), ("open_pellets", "open_pellets", [], {}))
    assert runner.run_chain(video, S, cfg, stages=stages)["rows"] == {}
    (tmp_path / "chain" / "score.py").write_bytes(b"raise SystemExit(1)\n")
    import hashlib as h
    (tmp_path / "chain" / "FROZEN_fake_prod3.sha256").write_text("%s  %s\n" % (h.sha256(b"raise SystemExit(1)\n").hexdigest(), tmp_path / "chain" / "score.py"),
                                                                 encoding="utf-8")
    with pytest.raises(runner.StepsUnavailable, match="no list of open pellets"):
        runner.run_chain(video, S, cfg, stages=stages)


def _footing_chain(tmp_path, chain_rows):
    """a fake chain whose footing stage writes chain.csv (the bracket chain's table) and then ends with an error, as the frozen stage does on a
    table without a step; the scoring stage asserts what the footing table holds"""
    body = ("import os, sys\n"
            "if sys.argv[1:] == ['foot']:\n"
            "    open(os.path.join(os.environ['PROD_EP'], 'chain.csv'), 'w').write(%r)\n"
            "    raise SystemExit(1)\n"
            "if sys.argv[1:] == ['score']:\n"
            "    t = open(os.path.join(os.environ['PROD_EP'], 'footing.csv')).read()\n"
            "    assert t == %r, t\n"
            "    raise SystemExit(0)\n" % (chain_rows, ",".join(runner.FOOTING_COLUMNS.split(",")) + "\n")) + SCORE
    return dict(_fake_chain(tmp_path, body), retry_wait_s=0.01)


FOOT_STAGES = (("footing", "py_footing", ["score.py", "foot"], {}), ("check", "py", ["score.py", "score"], {}),
               ("score_calls_prod", "score", ["score.py"], {}))


def test_a_footing_stage_that_fails_because_the_bracket_chain_named_no_reach_adds_no_row(video, tmp_path):
    """one video often has no reach the bracket chain named (a batch always has one): the frozen stage then ends with an error on a table without a
    step. That video adds no row to footing.csv, so an empty table with the real header is what the scoring step reads"""
    cfg = _footing_chain(tmp_path, "pellet_id,step\n%s|100,\n" % S)
    res = runner.run_chain(video, S, cfg, stages=FOOT_STAGES)
    assert res["rows"]["%s|100" % S]["outcome"] == "displaced"
    assert runner.FOOTING_COLUMNS.split(",")[0] == "pellet_id" and "step_ab" in runner.FOOTING_COLUMNS.split(",")


def test_a_footing_stage_that_fails_with_a_named_reach_is_still_a_failed_stage(video, tmp_path):
    cfg = _footing_chain(tmp_path, "pellet_id,step\n%s|100,12\n" % S)
    with pytest.raises(runner.StepsUnavailable, match=r"stage footing of the chain ended with error 1 .*tried 2 time"):
        runner.run_chain(video, S, cfg, stages=FOOT_STAGES)


def _stage_script(tmp_path, body):
    """a fake chain whose one script does what its first argument says (see the tests below); the scoring step is the usual SCORE"""
    return dict(_fake_chain(tmp_path, ("import os, sys\nEP = os.environ['PROD_EP']\nwhat = sys.argv[1:2]\n" + body + "\n") + SCORE), retry_wait_s=0.01)


def test_the_feature_stage_of_a_video_without_a_detected_reach_gives_the_forest_empty_tables(video, tmp_path):
    """no reach, no row: the frozen feature stage ends with an error on a table without columns, in a batch the video simply has no row; the forest then has
    nothing to choose and its call tables hold no row for the video. With detected reaches the same error stays a failure."""
    body = ("if what == ['feat']:\n    raise SystemExit(1)\n"
            "if what == ['forest']:\n    raise SystemExit(9)\n"                       # the forest stage must not be run at all
            "if what == ['look']:\n"
            "    assert open(os.path.join(EP, 'forest', 'calls_prod.csv')).read().startswith('pellet_id,video,fold,n,pmax')\n"
            "    assert open(os.path.join(EP, 'forest', 'calls_fold.csv')).read().strip().endswith('fold_used')\n"
            "    assert open(os.path.join(EP, 'forest', 'features_errors.csv')).read() == 'video,error\\n'\n    raise SystemExit(0)")
    stages = (("features", "py_features", ["score.py", "feat"], {}), ("forest_calls", "py_forest", ["score.py", "forest"], {}),
              ("look", "py", ["score.py", "look"], {}), ("score_calls_prod", "score", ["score.py"], {}))
    cfg = _stage_script(tmp_path, body)
    with pytest.raises(runner.StepsUnavailable, match=r"stage features of the chain ended with error 1"):
        runner.run_chain(video, S, cfg, stages=stages)                                  # the video has reaches: a failed stage
    (video / ("%s_reach_assignments.json" % S)).write_text(json.dumps({"reaches": []}), encoding="utf-8")
    assert runner.run_chain(video, S, cfg, stages=stages)["rows"]


def test_the_picture_cut_of_track_b_without_a_pellet_gives_its_stages_empty_tables(video, tmp_path):
    """no pellet to cut (the bracket chain named no reach): the frozen stages end with an error on empty tables; in a batch the video has no row there"""
    body = ("if what == ['cut']:\n    os.makedirs(os.path.join(EP, 'trackb'), exist_ok=True)\n"
            "    open(os.path.join(EP, 'trackb', 'pellets.txt'), 'w').write(os.environ['PELLETS'])\n    raise SystemExit(0)\n"
            "if what == ['chain']:\n    raise SystemExit(9)\n"                        # the frozen stages must not be run
            "if what == ['look']:\n    o = os.path.join(EP, 'trackb', 'chain_out')\n"
            "    for f in ('measure.csv', 'pose.csv', 'calls_union3.csv', 'calls_gone2.csv', 'calls_gone3.csv'):\n"
            "        t = open(os.path.join(o, f)).read()\n        assert t.endswith('\\n') and t.count('\\n') == 1 and t.startswith('pellet_id') or f == 'measure.csv', f\n"
            "    assert 'pellet_id' in open(os.path.join(o, 'measure.csv')).read().split(',')\n    raise SystemExit(0)")
    stages = (("tb_pellets", "py", ["score.py", "cut"], {"PELLETS": "\n"}),
              ("tb_chain", "py_trackb", ["score.py", "chain"], {}), ("tb_gone2", "py_trackb", ["score.py", "chain"], {}),
              ("tb_gone3", "py_trackb", ["score.py", "chain"], {}), ("look", "py", ["score.py", "look"], {}),
              ("score_calls_prod", "score", ["score.py"], {}))
    cfg = _stage_script(tmp_path, body)
    assert runner.run_chain(video, S, cfg, stages=stages)["rows"]
    stages = (("tb_pellets", "py", ["score.py", "cut"], {"PELLETS": "%s|100\n" % S}),) + stages[1:]
    with pytest.raises(runner.StepsUnavailable, match=r"stage tb_chain of the chain ended with error 9"):
        runner.run_chain(video, S, cfg, stages=stages)                                  # a pellet to cut: the stage is run, and its failure counts


def test_a_pose_table_without_position_columns_is_completed_and_the_picture_stage_run_again(video, tmp_path):
    """one pellet without a confident pose point: the chain's pose table has no position columns and a later step ends with an error on them; a batch has
    the columns (empty for that pellet). The runner gives the table the empty columns and runs the stage again; the same error twice is a failed stage"""
    cfg = _fake_chain(tmp_path, SCORE)
    cmd = tmp_path / "chain" / "tb.cmd"
    pose = r"%PROD_EP%\trackb\chain_out\pose.csv"
    cmd.write_text("@echo off\r\n"
                   'if exist "%s" ( findstr /c:pose_x "%s" >nul && exit /b 0 )\r\n' % (pose, pose)
                   + 'mkdir "%PROD_EP%\\trackb\\chain_out" 2>nul\r\n'
                   + 'echo pellet_id,pose_n,pose_hi_frac> "' + pose + '"\r\n'
                   + 'echo x^|1,3,0.0>> "' + pose + '"\r\n'
                   + "echo AttributeError: 'Pandas' object has no attribute 'pose_x'\r\n" + "exit /b 1\r\n", encoding="utf-8")
    cut = ("import os\nos.makedirs(os.path.join(os.environ['PROD_EP'], 'trackb'), exist_ok=True)\n"
           "open(os.path.join(os.environ['PROD_EP'], 'trackb', 'pellets.txt'), 'w').write('x|1\\n')\n")
    (tmp_path / "chain" / "cut.py").write_text(cut, encoding="utf-8")
    import hashlib as h
    with open(tmp_path / "chain" / "FROZEN_fake_prod3.sha256", "a", encoding="utf-8") as f:
        for n in ("cut.py", "tb.cmd"):
            f.write("%s  %s\n" % (h.sha256((tmp_path / "chain" / n).read_bytes()).hexdigest(), tmp_path / "chain" / n))
    stages = (("tb_pellets", "py", ["cut.py"], {}), ("tb_chain", "cmd_trackb", [".\\tb.cmd"], {}), ("score_calls_prod", "score", ["score.py"], {}))
    assert runner.run_chain(video, S, cfg, stages=stages)["rows"]
    cmd.write_text(cmd.read_text(encoding="utf-8").replace("findstr /c:pose_x", "findstr /c:never_there"), encoding="utf-8")
    with open(tmp_path / "chain" / "FROZEN_fake_prod3.sha256", "w", encoding="utf-8") as f:
        for n in ("score.py", "cut.py", "tb.cmd"):
            f.write("%s  %s\n" % (h.sha256((tmp_path / "chain" / n).read_bytes()).hexdigest(), tmp_path / "chain" / n))
    with pytest.raises(runner.StepsUnavailable, match=r"stage tb_chain of the chain ended with error 1"):
        runner.run_chain(video, S, dict(cfg, attempts=1), stages=stages)


def test_a_pellet_with_an_open_are_you_sure_is_never_decided_by_the_steps(video, tmp_path, monkeypatch):
    """a person's question on the pellet stays: the steps leave it (not sure), every other open pellet is decided as usual"""
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    (video / ("%s_causal_review.json" % S)).write_text(json.dumps({"segments": [
        {"segment_num": 1, "segment_span": {"start": 150, "end": 500}, "answers": {"reviewed": False, "recheck": {"asked_at": "2026-12-01T10:00:00"}}}]}),
        encoding="utf-8")
    summ = apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2))
    assert summ["decided"] == [] and [x["segment_num"] for x in summ["left"]] == [1, 2]
    assert summ["left"][0]["kind"] == "not sure" and "still open" in summ["left"][0]["reason"]


def test_the_launcher_that_redirects_the_chains_reads_leaves_path_reads_working(tmp_path):
    """a video named in one of the chain's own lists runs its stages through chain_launch.py, which replaces io.open; a plain function there was bound to
    pathlib's accessor and every Path.read_text of the stage failed ("open() argument 'mode' must be str, not WindowsPath"): the chain then gave no row.
    With a redirect set, open() and Path reads both work, and a listed file is served from its copy."""
    import subprocess
    listed, copy = tmp_path / "listed.txt", tmp_path / "copy.txt"
    listed.write_text("original", encoding="utf-8")
    copy.write_text("copy", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("other", encoding="utf-8")
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({"replace": {str(listed): str(copy)}}), encoding="utf-8")
    script = tmp_path / "stage.py"
    script.write_text("from pathlib import Path\nimport sys\nL, O = sys.argv[1], sys.argv[2]\n"
                      "print(open(L).read(), Path(L).read_text(encoding='utf-8'), open(O).read(), Path(O).read_text(encoding='utf-8'))\n", encoding="utf-8")
    launcher = runner.Path(runner.__file__).with_name("chain_launch.py")
    done = subprocess.run([sys.executable, "-I", str(launcher), str(script), str(listed), str(other)], capture_output=True, text=True,
                          env={**__import__("os").environ, "ADDED_STEPS_OVERLAY": str(overlay)})
    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.split() == ["copy", "copy", "other", "other"]

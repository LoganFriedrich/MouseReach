"""The TRIAL outcome / causal-reach layer (mousereach/trial_layer) and its take-back (mousereach-rerun-from-segmentation --trial-layer).

What is pinned:
  * it is a trial: no marker, no chain call; the marker is a run marker; a run calls the chain once;
  * what it writes is algorithm output in the video's own outcome and assignment files, labelled, the replaced files kept; never a review record; a pellet
    that is not open (a person answered it) is never written; a pellet the chain leaves open keeps its records as they were;
  * a later pass of the assignment step does not lose the layer's reaches;
  * the chain is verified against its hash list before it runs, and a stage that fails decides nothing.
The take-back that orders a video through it is pinned in test_trial_layer_take_back.py.

Built under tmp_path with invented ids; the chain is a stand-in (a real one is never started), and nothing here touches a live folder or database.
"""
import hashlib
import json
import sys

import pytest

from mousereach import trial_layer
from mousereach.trial_layer import apply, runner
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


FREED_1 = {"state": "freed", "outcome": "displaced", "reach": (400, 412), "deciding_step": "outcome: incell_v1; reach: chain+forest_v3"}
OPEN_2 = {"state": "person: outcome open"}
FREED_3 = {"state": "freed", "outcome": "retrieved", "reach": (3800, 3811), "deciding_step": "outcome: gone_v2; reach: forest_v3"}


def _docs(d):
    return (json.loads((d / ("%s_pellet_outcomes.json" % S)).read_text(encoding="utf-8")),
            json.loads((d / ("%s_reach_assignments.json" % S)).read_text(encoding="utf-8")))


# ---------------------------------------------------------------- it is a trial: reached only through its marker

def test_the_layers_marker_is_a_run_marker_and_never_a_bundles_file():
    name = "%s%s" % (S, trial_layer.MARKER_SUFFIX)
    assert fsutil.is_run_marker(name, S)
    assert fsutil.without_run_markers([name, "%s_segments.json" % S], S) == ["%s_segments.json" % S]


def test_without_a_marker_the_chain_is_never_called_and_nothing_changes(video):
    before = {p.name: p.read_bytes() for p in video.iterdir()}
    called = []
    assert trial_layer.run_step(video, S, cfg={}, run_chain=lambda *a: called.append(a)) is None
    assert called == [] and {p.name: p.read_bytes() for p in video.iterdir()} == before


def test_with_a_marker_the_chain_is_called_once_in_the_run(video, tmp_path, monkeypatch):
    monkeypatch.setattr(apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    trial_layer.marker_path(video, S).write_text("{}", encoding="utf-8")
    called = []

    def chain(folder, vid, cfg):
        called.append(vid)
        return _result(f100=FREED_1, f1900=OPEN_2)
    said = trial_layer.run_step(video, S, cfg={}, run_chain=chain)
    assert "2 open pellet(s), 1 decided, 1 left with a person" in said
    assert trial_layer.marker_says_done(video, S)
    trial_layer.run_step(video, S, cfg={}, run_chain=chain)             # a retry or a restart of the same run
    assert called == [S]


def test_a_chain_that_cannot_run_changes_nothing_and_the_video_goes_on(video):
    trial_layer.marker_path(video, S).write_text("{}", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in video.iterdir() if not fsutil.is_run_marker(p.name, S)}

    def chain(folder, vid, cfg):
        raise runner.LayerUnavailable("3 of the chain's 164 frozen files differ from its hash list")
    said = trial_layer.run_step(video, S, cfg={}, run_chain=chain)
    assert "could not run, nothing changed" in said and "hash list" in said
    assert {p.name: p.read_bytes() for p in video.iterdir() if not fsutil.is_run_marker(p.name, S)} == before
    assert trial_layer.marker_says_done(video, S)


# ---------------------------------------------------------------- what it writes

def test_a_decided_pellet_becomes_algorithm_output_and_the_replaced_files_are_kept(video, tmp_path):
    old_out, old_asg = [(video / ("%s%s" % (S, x))).read_bytes() for x in ("_pellet_outcomes.json", "_reach_assignments.json")]
    review = (video / ("%s_causal_review.json" % S)).read_bytes()
    summ = apply.write_decisions(video, S, _result(f100=FREED_1, f1900=OPEN_2), archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    seg1 = out["segments"][0]
    assert seg1["outcome"] == "displaced_sa" and seg1["flagged_for_review"] is False and "flag_reason" not in seg1
    assert seg1["trial_layer"]["decided_by"] == "outcome: incell_v1; reach: chain+forest_v3" and seg1["trial_layer"]["reach"] == [400, 412]
    assert seg1["trial_layer"]["before"]["outcome"] == "triaged" and seg1["trial_layer"]["before"]["stage"] == "stage_99_residual_triage"
    r1, r2 = asg["reaches"][0], asg["reaches"][1]
    assert (r1["label"], r1["is_causal"]) == ("miss", False) and (r2["label"], r2["is_causal"]) == ("causal_displaced_sa", True)
    assert "triage_reason" not in r2
    for doc in (out, asg):                                              # labelled as the trial's, the steps' own versions untouched
        assert doc["trial_layer"] is True and doc["trial_layer_name"] == trial_layer.LAYER_NAME and doc["trial_layer_version"] == trial_layer.LAYER_VERSION
    assert out["detector_version"] == "6.1.0" and asg["version"] == "2.1.0"
    assert (tmp_path / "kept" / ("%s_pellet_outcomes.json" % S)).read_bytes() == old_out
    assert (tmp_path / "kept" / ("%s_reach_assignments.json" % S)).read_bytes() == old_asg
    assert (video / ("%s_causal_review.json" % S)).read_bytes() == review          # never a review record, never a person's answer
    assert [d["segment_num"] for d in summ["decided"]] == [1] and [x["segment_num"] for x in summ["left"]] == [2]
    assert out["trial_layer_run"]["left_with_a_person"] == [{"segment_num": 2, "reason": "outcome open"}]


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
    assert summ["decided"] == [] and _docs(video) == (out0, asg0)
    assert not (tmp_path / "kept").exists()                             # nothing written, nothing to keep


def test_a_reach_the_detector_does_not_have_leaves_the_pellet_with_a_person(video, tmp_path):
    out0, asg0 = _docs(video)
    summ = apply.write_decisions(video, S, _result(f100=dict(FREED_1, reach=(401, 412))), archive_dir=tmp_path / "kept")
    assert summ["decided"] == [] and "not one of the segment's detected reaches" in summ["left"][0]["reason"]
    assert _docs(video) == (out0, asg0)


def test_an_untouched_call_makes_every_reach_of_the_pellet_a_miss(video, tmp_path):
    apply.write_decisions(video, S, _result(f100={"state": "freed", "outcome": "untouched", "reach": None, "deciding_step": "outcome: U1b"}),
                          archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    assert out["segments"][0]["outcome"] == "untouched" and out["segments"][0]["trial_layer"]["reach"] is None
    assert [(r["label"], r["is_causal"]) for r in asg["reaches"] if r["segment_num"] == 1] == [("miss", False), ("miss", False)]


def test_the_interaction_frame_is_kept_only_inside_the_named_reach(video, tmp_path):
    apply.write_decisions(video, S, _result(f1900=dict(FREED_1, reach=(2000, 2015))), archive_dir=tmp_path / "kept")
    out, asg = _docs(video)
    assert out["segments"][1]["interaction_frame"] == 2010
    apply.write_decisions(video, S, _result(f100=FREED_1), archive_dir=tmp_path / "kept2")
    assert _docs(video)[0]["segments"][0]["interaction_frame"] is None  # the chain names a reach, not a frame: none is invented


def test_a_later_pass_of_the_assignment_step_does_not_lose_the_layers_reach(video, tmp_path):
    asg_path = video / ("%s_reach_assignments.json" % S)
    as_the_step_writes_it = asg_path.read_bytes()
    apply.write_decisions(video, S, _result(f100=FREED_1), archive_dir=tmp_path / "kept")
    asg_path.write_bytes(as_the_step_writes_it)                         # the video came back from triage: reach assignment ran again
    assert trial_layer.run_step(video, S, cfg={}, run_chain=lambda *a: pytest.fail("no marker: the chain is not called")) is not None
    asg = _docs(video)[1]
    assert asg["reaches"][1]["label"] == "causal_displaced_sa" and asg["trial_layer"] is True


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
    assert res["rows"]["%s|100" % S]["deciding_step"] == "outcome: incell_v1; reach: chain+forest_v3"
    assert res["rows"]["%s|1900" % S]["state"] == "person: outcome open" and len(res["chain_sha256"]) == 64
    assert not list((tmp_path / "runs").glob("*/q"))                    # the copies of the video's files are removed after the run


def test_a_changed_chain_file_is_refused_before_anything_runs(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    (tmp_path / "chain" / "score.py").write_text(SCORE + "# edited\n", encoding="utf-8")
    with pytest.raises(runner.LayerUnavailable, match="differ from its hash list"):
        runner.run_chain(video, S, cfg, stages=STAGES)
    assert not (tmp_path / "runs").exists()


def test_a_stage_that_fails_decides_nothing(video, tmp_path):
    cfg = _fake_chain(tmp_path, "raise SystemExit(3)\n")
    with pytest.raises(runner.LayerUnavailable, match="ended with error 3"):
        runner.run_chain(video, S, cfg, stages=STAGES)


def test_a_video_the_chain_would_read_from_another_place_is_refused(video, tmp_path):
    cfg = _fake_chain(tmp_path, SCORE)
    listing = tmp_path / "filed_videos.csv"
    listing.write_text("video,folder\n%s,PRJ/C01\n" % S, encoding="utf-8")
    with pytest.raises(runner.LayerUnavailable, match="not from the bundle's own files"):
        runner.run_chain(video, S, dict(cfg, reads_elsewhere_lists=[str(listing)]), stages=STAGES)


def test_a_layer_that_is_not_set_up_cannot_run(video):
    with pytest.raises(runner.LayerUnavailable, match="chain_dir"):
        runner.run_chain(video, S, {})


# ---------------------------------------------------------------- the two small seams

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
    monkeypatch.setattr(trial_layer, "run_step", boom)
    PO._trial_layer_step(me, S)                                         # no marker, a layer that raises: said in the log, the run goes on
    assert "nothing changed" in logged[-1][1]["message"]
    monkeypatch.setattr(trial_layer, "run_step", lambda *a, **k: None)
    logged.clear()
    PO._trial_layer_step(me, S)
    assert logged == []                                                 # a normal run: the layer has nothing to do and says nothing

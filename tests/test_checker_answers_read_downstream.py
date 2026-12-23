"""How checker answers read downstream. Files written the OLD way keep their own source, "checkers"; an answer saved now reads as a saved
triage answer does, under the name "decided by the checkers" (the last test).

What is pinned, per reader:
  * review/truth_resolver.py (the truth layering the feature extractor calls): ``outcome_source`` "checkers";
  * kinematics/core/feature_extractor.py: the causal reach is the one the checkers named, ``causal_reach_source`` "checkers"; every reach's
    ``reach_outcome_source`` is "checkers" (the causal reach, and the misses that follow from it or from the checkers' "untouched");
  * kinematics/analysis/reach_export.py: ``outcome_source`` "checkers" and ``human_corrected`` False, from a features file and from the fallback
    rows of a video with no features file;
  * kinematics/core/filed_decisions.py: a filed call of the checkers kept on a kinematics-only re-run stays "checkers";
  * review/causal_review_io.apply_review_overrides: "checkers" where no person answered;
  * the added steps' calls still read "algo" / "reach_assignment" (the two are told apart), and a person's answer or a reopened segment outranks
    the checkers.

Old-way files are made by tests/checker_answers_support.write_old_way on an invented video under tmp_path; no real folder or configuration.
"""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

import mousereach.review.causal_review_io as crio
from mousereach.checker_answers import apply
from mousereach.kinematics.core.feature_extractor import FeatureExtractor

from checker_answers_support import BOUNDS, S, answer, make_video, scratch_roots, write_old_way

POINTS = ("Nose", "BOXL", "BOXR", "SABL", "SABR", "Pellet", "Pillar", "RightHand", "RHLeft", "RHOut", "RHRight")


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """the invented video's files plus a pose; the review queues, the durable review store and the ground-truth index are scratch"""
    from mousereach.config import Paths
    review = tmp_path / "nas" / "Processing" / "Review"
    for name, p in (("REVIEW_ROOT", review), ("TRIAGE_REVIEW", review / "triage"), ("DEEP_REVIEW", review / "deep_review"),
                    ("PROCESSING", tmp_path / "proc")):
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, p, raising=False)
    monkeypatch.setattr(crio, "_GT_INDEX_CACHE", {})
    monkeypatch.setattr(crio, "_default_index_dir", lambda: tmp_path / "review_records")
    import mousereach.archive.core as ac
    monkeypatch.setattr(ac, "get_archive_destination", lambda stem: tmp_path / "nas" / "Analyzed" / "PRJ" / "C01")
    folder = make_video(tmp_path / "proc")
    n = 7400
    cols, data = [], []
    for p in POINTS:
        for c, v in (("x", 100.0), ("y", 150.0), ("likelihood", 1.0)):
            cols.append(("scorer", p, c))
            data.append(np.full(n, v) + (np.arange(n) * 0.01 if c == "y" and p.startswith("R") else 0))
    pose = folder / ("%sDLC_x.h5" % S)
    pd.DataFrame(np.array(data).T, columns=pd.MultiIndex.from_tuples(cols)).to_hdf(pose, key="df")
    with open(pose.with_name(pose.stem + "_meta.pickle"), "wb") as f:
        pickle.dump({"data": {"fps": 60.0}}, f)
    return folder, pose


def _decide(folder, tmp_path, rows):
    """files written the old way (they stay understood until converted)"""
    for r in rows:
        n = BOUNDS.index(r["seg_start"]) + 1
        reach = (r["reach_start"], r["reach_end"]) if r["reach_start"] != "" else None
        write_old_way(folder, n, {"displaced": "displaced_sa"}.get(r["outcome"], r["outcome"]), reach)
    return rows


def _features(folder, pose):
    return FeatureExtractor().extract(pose, folder / ("%s_reaches.json" % S), folder / ("%s_pellet_outcomes.json" % S)).to_dict()


def _seg(feats, n):
    return [s for s in feats["segments"] if s["segment_num"] == n][0]


def test_the_feature_extractor_reads_a_checkers_segment_as_decided_by_checkers(run_dir, tmp_path):
    folder, pose = run_dir
    _decide(folder, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    feats = _features(folder, pose)
    s1 = _seg(feats, 1)
    assert (s1["outcome"], s1["causal_reach_id"]) == ("displaced_sa", 2)                         # the reach the checkers named
    # (the features file carries who decided on each reach of the pellet, as for every source)
    by_start = {r["start_frame"]: r for r in s1["reaches"]}
    assert by_start[400]["causal_reach"] is True and not by_start[200].get("causal_reach")
    assert (by_start[400]["reach_outcome"], by_start[400]["reach_outcome_source"]) == ("displaced_sa", "checkers")
    assert (by_start[200]["reach_outcome"], by_start[200]["reach_outcome_source"]) == ("missed", "checkers")     # the miss that follows from it
    assert all(r["outcome_source"] == "checkers" and r["causal_reach_source"] == "checkers" for r in s1["reaches"])
    s3 = _seg(feats, 3)
    assert (s3["outcome"], s3["causal_reach_id"]) == ("untouched", None)
    assert [(r["outcome_source"], r["reach_outcome"], r["reach_outcome_source"]) for r in s3["reaches"]] == [("checkers", "missed", "checkers")]
    assert all(r.get("reviewed_by") is None for r in s1["reaches"] + s3["reaches"])              # nobody reviewed it
    assert {r["outcome_source"] for r in _seg(feats, 2)["reaches"]} == {"algo"}                  # a segment with no answer is the algorithms' as before


def test_the_reach_export_says_checkers_and_not_human_corrected(run_dir, tmp_path):
    from mousereach.kinematics.analysis.reach_export import _emit_features_video, _emit_reaches_video
    folder, pose = run_dir
    _decide(folder, tmp_path, [answer(1, "displaced", (400, 412)), answer(3, "untouched")])
    fp = folder / ("%s_features.json" % S)
    fp.write_text(json.dumps(_features(folder, pose), default=str), encoding="utf-8")
    for rows in (_emit_features_video(fp), _emit_reaches_video(folder / ("%s_reaches.json" % S))):     # the results, and the fallback with no features file
        mine = [r for r in rows if r["segment_num"] in (1, 3)]
        assert len(mine) == 3 and all(r["outcome_source"] == "checkers" and r["human_corrected"] is False for r in mine)
        other = [r for r in rows if r["segment_num"] == 2]
        assert other and all(r["outcome_source"] == "algo" and r["human_corrected"] is False for r in other)
    row = [r for r in _emit_features_video(fp) if r["start_frame"] == 400][0]
    assert row["outcome"] == "displaced_sa" and row["causal_reach"] in (True, 1)


def test_a_persons_answer_on_the_same_segment_outranks_the_checkers(run_dir, tmp_path):
    folder, pose = run_dir
    _decide(folder, tmp_path, [answer(1, "displaced", (400, 412))])
    (folder / ("%s_causal_review.json" % S)).write_text(json.dumps({"video_name": S, "reviewer": "tester", "segments": [{
        "segment_num": 1, "segment_span": {"start": 100, "end": 1899},
        "human": {"outcome": "retrieved", "causal_reach": {"reach_id": 1, "start": 200, "end": 210}}, "answers": {"reviewed": True}}]}), encoding="utf-8")
    feats = FeatureExtractor().extract(pose, folder / ("%s_reaches.json" % S), folder / ("%s_pellet_outcomes.json" % S),
                                       review_path=folder / ("%s_causal_review.json" % S)).to_dict()
    s1 = _seg(feats, 1)
    assert (s1["outcome"], s1["causal_reach_id"]) == ("retrieved", 1)
    assert {(r["outcome_source"], r["causal_reach_source"], r["reviewed_by"]) for r in s1["reaches"]} == {("human_review", "human_review", "tester")}
    assert {r["algo_outcome"] for r in s1["reaches"]} == {"displaced_sa"}                        # what the person replaced stays on record
    assert {r["reach_outcome_source"] for r in s1["reaches"]} == {"human_review"}


def test_the_added_steps_calls_still_read_as_the_algorithms_and_the_two_are_told_apart(run_dir, tmp_path, monkeypatch):
    from mousereach import added_steps
    import mousereach.added_steps.apply as steps_apply
    folder, pose = run_dir
    monkeypatch.setattr(steps_apply, "_keep_copies", lambda files, seg, archive_dir=None: tmp_path / "kept")
    _decide(folder, tmp_path, [answer(1, "displaced", (400, 412))])
    added_steps.run_step(folder, S, cfg={}, run_chain=lambda f, v, c: {"chain_sha256": "ab" * 32, "rows": {
        "%s|1900" % S: {"state": "freed", "outcome": "retrieved", "reach": (2300, 2310), "outcome_by": "gone_v2", "reach_by": "forest_v3"},
        "%s|3700" % S: {"state": "person: outcome open"}, "%s|5500" % S: {"state": "person: reach open"}}})
    feats = _features(folder, pose)
    s1, s2 = _seg(feats, 1), _seg(feats, 2)
    assert {(r["outcome_source"], r["causal_reach_source"], r["reach_outcome_source"]) for r in s1["reaches"]} == {("checkers", "checkers", "checkers")}
    assert s2["outcome"] == "retrieved"
    assert {(r["outcome_source"], r["causal_reach_source"], r["reach_outcome_source"]) for r in s2["reaches"]} == {("algo", "reach_assignment", "reach_assignment")}


def test_a_checkers_segment_that_was_flagged_again_does_not_read_as_decided_by_checkers():
    from mousereach.checker_answers import decided_by_checkers
    from mousereach.review.truth_resolver import _apply_outcome_layers
    seg = {"segment_num": 1, "outcome": "displaced_sa", "stage": "checkers:three_agreed", "flagged_for_review": False, "checkers": {"stage": "three agreed"}}
    assert decided_by_checkers(seg)
    assert _apply_outcome_layers({"segments": [dict(seg)]}, [])["segments"][0]["outcome_source"] == "checkers"
    reopened = dict(seg, flagged_for_review=True, flag_reason="bench disagreement: the sheet says retrieved")
    assert not decided_by_checkers(reopened)                                                     # a person is asked: it is no decision while that is open
    assert _apply_outcome_layers({"segments": [reopened]}, [])["segments"][0]["outcome_source"] == "algo"
    assert not decided_by_checkers(dict(seg, stage="added_steps:gone_v2")) and not decided_by_checkers({"outcome": "retrieved"})
    stale = {"segment_num": 2, "outcome": "retrieved", "outcome_source": "checkers"}             # the field alone, with no block: not believed
    assert _apply_outcome_layers({"segments": [stale]}, [])["segments"][0]["outcome_source"] == "algo"


def test_the_older_review_reader_says_checkers_where_no_person_answered():
    seg = {"segment_num": 1, "outcome": "untouched", "stage": "checkers:two_stronger_agreed", "flagged_for_review": False, "checkers": {"stage": "two stronger agreed"}}
    out = crio.apply_review_overrides({"segments": [dict(seg), {"segment_num": 2, "outcome": "retrieved"}]}, {})
    assert [s["outcome_source"] for s in out["segments"]] == ["checkers", "algo"]
    out = crio.apply_review_overrides({"segments": [dict(seg)]}, {1: {"human": {"outcome": "retrieved", "causal_reach": {"reach_id": 5}}, "answers": {"reviewed": True}}})
    assert out["segments"][0]["outcome_source"] == "human_review"


def test_a_filed_checkers_call_kept_on_a_kinematics_only_rerun_stays_checkers():
    from mousereach.kinematics.core import filed_decisions as fd
    filed = {"segments": [{"segment_num": 1, "outcome": "displaced_sa", "outcome_source": "checkers", "causal_reach_id": 2,
                           "causal_reach_source": "checkers",
                           "reaches": [{"reach_id": 1, "start_frame": 200, "end_frame": 210}, {"reach_id": 2, "start_frame": 400, "end_frame": 412}]}]}
    sd = {"segment_num": 1, "reaches": [{"reach_id": 1, "start_frame": 200, "end_frame": 210}, {"reach_id": 2, "start_frame": 400, "end_frame": 412}]}
    od = {"segment_num": 1, "outcome": "triaged", "outcome_source": "algo", "causal_reach_id": 1, "causal_reach_source": "reach_assignment"}
    notes = fd.settle_against_filed(filed, [(sd, od)])
    assert (od["outcome"], od["outcome_source"]) == ("displaced_sa", "checkers") and notes       # kept as filed, and still the checkers'
    assert (od["causal_reach_id"], od["causal_reach_source"]) == (2, "checkers")


def test_a_saved_checker_answer_reads_as_a_persons_with_their_name_and_survives_new_outcome_files(run_dir, tmp_path, monkeypatch):
    from mousereach.kinematics.analysis.reach_export import _emit_features_video
    from mousereach.review import triage_answers as ta
    folder, pose = run_dir
    scratch_roots(tmp_path, monkeypatch)
    ta.save_answers(S, folder, [{"segment_num": 1, "outcome": "displaced_sa", "reach": (400, 412)}], answerer=ta.CHECKER_LABEL)
    review = folder / ("%s_causal_review.json" % S)
    for name in ("pellet_outcomes", "reach_assignments"):                                          # a re-run remakes the algorithms' files
        fresh = make_video(tmp_path / "fresh") / ("%s_%s.json" % (S, name))
        (folder / ("%s_%s.json" % (S, name))).write_bytes(fresh.read_bytes())
    feats = FeatureExtractor().extract(pose, folder / ("%s_reaches.json" % S), folder / ("%s_pellet_outcomes.json" % S),
                                       review_path=review).to_dict()
    s1 = _seg(feats, 1)
    assert (s1["outcome"], s1["causal_reach_id"]) == ("displaced_sa", 2)
    fp = folder / ("%s_features.json" % S)
    fp.write_text(json.dumps(feats, default=str), encoding="utf-8")
    rows = [r for r in _emit_features_video(fp) if r["segment_num"] == 1]
    assert rows and all((r["outcome_source"], r["reviewed_by"], r["human_corrected"]) == ("human_review", "decided by the checkers", True) for r in rows)

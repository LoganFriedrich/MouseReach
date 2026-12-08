"""The re-run from segmentation, and any machine re-cut, never overwrite a person's work.

A person's cuts (``boundary_source: human`` or ``cuts_confirmed``) and a person's marks in the reach, outcome and assignment files are what the re-run would
replace. It refuses such a bundle BEFORE it moves anything and says why, video by video. A segments file that exists but cannot be read is a broken step, never a reason
to cut the video again. Before the re-run replaces any output of a bundle it keeps a copy, in the folder the tool already keeps what a person's cuts replace.

Built under tmp_path with invented ids, on the scratch pipeline of test_run_all_steps_runs_the_watcher.py.
"""
import json

import pytest

from mousereach.watcher import rerun_from_segmentation as rr

from test_run_all_steps_runs_the_watcher import env, V, POSE  # noqa: F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, _row, _files, _inputs  # noqa: F401

V2 = "20990101_ABC9922_P1"


@pytest.fixture(autouse=True)
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _put(bundle, stem, suffix, doc):
    p = bundle / ("%s%s" % (stem, suffix))
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return p


def _snapshot(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


PERSONS_WORK = [
    ("_segments.json", {"boundaries": [100, 200, 300], "boundary_source": "human", "corrected_at": "2020-01-11T09:00:00"}, "cuts"),
    ("_segments.json", {"boundaries": [100, 200, 300], "cuts_confirmed": {"by": "tester", "at": "2020-01-11T09:00:00", "note": "uneven tray"}}, "cuts"),
    ("_segments.json", {"boundaries": [100, 200, 300], "validation_status": "validated"}, "check"),
    ("_reaches.json", {"segments": [{"segment_num": 1, "reaches": [{"start_frame": 5, "end_frame": 9, "human_corrected": True}]}]}, "reaches"),
    ("_pellet_outcomes.json", {"segments": [{"segment_num": 3, "outcome": "retrieved", "human_verified": True}]}, "outcomes"),
    ("_reach_assignments.json", {"segments": [{"segment_num": 1, "human_verified": True}]}, "assign"),
    ("_segments.json", "{ not json", "read"),
]


@pytest.mark.parametrize("suffix,doc,kind", PERSONS_WORK, ids=[k + "-" + s[1:-5] for s, _, k in PERSONS_WORK])
def test_a_bundle_holding_a_persons_work_is_refused_before_anything_moves(queues, suffix, doc, kind):
    env = queues
    b = triage_bundle(env, answered=True)
    _put(b, V, suffix, doc)
    before = _snapshot(b)
    proc_before = _files(env["roots"]["PROCESSING"])
    _row(env, V, "triage")
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused", out
    assert V in out[0]["said"] and suffix[1:] in out[0]["said"]            # which video, which file
    assert "Review Queues" in out[0]["said"]                              # the route that does work: the review tools keep a person's cuts and marks
    assert _snapshot(b) == before                                         # not one file moved, changed or added (no marker either)
    assert _files(env["roots"]["PROCESSING"]) == proc_before
    assert env["db"]().get_video(V)["state"] == "triage" and env["dispatched"] == []
    assert not list(env["tmp"].rglob("segmentation_before_rerun*"))        # and nothing was archived: nothing was going to be replaced


def test_two_videos_are_judged_one_by_one_and_each_says_its_own_reason(queues, monkeypatch):
    env = queues
    kept = triage_bundle(env, V, answered=True)
    _put(kept, V, "_segments.json", {"boundaries": [100, 200], "cuts_confirmed": {"by": "tester"}})
    plain = triage_bundle(env, V2, answered=True)
    _row(env, V, "triage")
    _row(env, V2, "triage")
    monkeypatch.setattr(rr, "_watcher_is_running", lambda: True)
    out = rr.rerun_from_segmentation([V, V2])
    assert [o["did"] for o in out] == ["refused", "taken back and queued for the watcher"]
    assert "confirmed" in out[0]["said"] and kept.is_dir() and not plain.exists()


def test_a_persons_review_answers_are_not_a_reason_to_refuse(queues, monkeypatch):
    env = queues
    triage_bundle(env, V, answered=True)                                  # the answers travel with the video and follow their frames
    _row(env, V, "triage")
    monkeypatch.setattr(rr, "_watcher_is_running", lambda: True)
    assert rr.rerun_from_segmentation([V])[0]["did"] == "taken back and queued for the watcher"


# ---------------------------------------------------------------- a copy of what the re-run replaces

def test_what_the_rerun_replaces_is_kept_first_in_the_archived_folder(queues, monkeypatch):
    env = queues
    b = triage_bundle(env, V, answered=True)
    _put(b, V, "_reaches.json", {"segments": []})
    before = _snapshot(b)
    _row(env, V, "triage")
    monkeypatch.setattr(rr, "_watcher_is_running", lambda: True)
    assert rr.rerun_from_segmentation([V])[0]["did"] == "taken back and queued for the watcher"
    kept = list(env["tmp"].rglob("segmentation_before_rerun*"))
    assert len(kept) == 1 and kept[0].parent.name == "_archived"
    names = {p.name: p.read_bytes() for p in kept[0].iterdir()}
    for suffix in ("_segments.json", "_reaches.json", "_pellet_outcomes.json"):
        assert names["%s%s" % (V, suffix)] == before["%s%s" % (V, suffix)]    # byte for byte what the bundle held
    assert not any(n.endswith(".mp4") or "DLC" in n or "causal_review" in n for n in names)    # inputs and a person's answers are not outputs: they are never copied away


def test_a_copy_that_cannot_be_kept_refuses_the_run_and_moves_nothing(queues, monkeypatch):
    import shutil
    env = queues
    b = triage_bundle(env, V, answered=True)
    before = _snapshot(b)
    _row(env, V, "triage")

    def broken(src, dst, *a, **k):
        raise OSError("the disk is full")
    monkeypatch.setattr(shutil, "copy2", broken)
    out = rr.rerun_from_segmentation([V])
    assert out[0]["did"] == "refused" and "copy" in out[0]["said"] and "disk is full" in out[0]["said"]
    assert _snapshot(b) == before and env["db"]().get_video(V)["state"] == "triage"


# ---------------------------------------------------------------- any machine re-cut: the segmentation step

def _step(tmp_path, monkeypatch, seg_doc=None, seg_text=None):
    from segswitch_support import STEM, make_result, write_pose, write_video
    from mousereach.segmentation.core import batch, engine
    monkeypatch.setattr(engine, "settings", lambda: {})
    pose = write_pose(tmp_path)
    write_video(tmp_path)
    calls = []
    monkeypatch.setattr(engine, "compute", lambda *a, **k: calls.append(1) or make_result())
    seg = tmp_path / ("%s_segments.json" % STEM)
    seg.write_text(seg_text if seg_text is not None else json.dumps(seg_doc), encoding="utf-8")
    return batch, pose, seg, calls


def test_cuts_a_person_confirmed_are_kept_by_the_segmentation_step_like_hand_cuts(tmp_path, monkeypatch):
    doc = {"boundaries": [10, 1800, 3600], "segmenter_version": "2.2.4", "cuts_confirmed": {"by": "tester", "at": "2020-01-01T00:00:00"}}
    batch, pose, seg, calls = _step(tmp_path, monkeypatch, doc)
    before = seg.read_bytes()
    out = batch.process_single(pose)
    assert out["success"] is True and out.get("preserved_human_boundaries") is True
    assert calls == [] and seg.read_bytes() == before                     # not cut again, not rewritten


def test_a_segments_file_that_cannot_be_read_is_a_broken_step_not_a_reason_to_cut_again(tmp_path, monkeypatch):
    # for a video a person ordered re-run (the trial segmenter); a normal run cuts it again, as on master (test_normal_path_cuts_as_on_master.py)
    batch, pose, seg, calls = _step(tmp_path, monkeypatch, seg_text='{"boundaries": [10, 18')
    (tmp_path / ("%s%s" % (seg.name.split("_segments")[0], batch.RERUN_MARKER_SUFFIX))).write_text("{}", encoding="utf-8")
    out = batch.process_single(pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert calls == [] and seg.read_text(encoding="utf-8") == '{"boundaries": [10, 18'


# ---------------------------------------------------------------- the other machine re-cuts: the stager and bring-current

from test_stager_routes_through_the_watcher import stager, V as STAGER_V  # noqa: E402,F401  (fixture: the review stager with every algorithm a stand-in)


def test_the_stager_never_cuts_over_a_segments_file_it_cannot_read(stager, monkeypatch):
    from types import SimpleNamespace
    from mousereach.segmentation.core import engine
    s = stager
    monkeypatch.setattr(engine, "run_segmenter", lambda *a, **k: pytest.fail("the segmenter ran over a file that may hold a person's cuts"))
    scratch = s["triage"].parent / "scratch_unreadable"
    (scratch / STAGER_V).mkdir(parents=True)
    seg = scratch / STAGER_V / ("%s_segments.json" % STAGER_V)
    seg.write_text('{"boundaries": [10, 18', encoding="utf-8")
    with pytest.raises(Exception) as e:
        s["staging"].stage_video(STAGER_V, connectome_root=s["root"], pending_dir=scratch, overwrite=True, verbose=False)
    assert "cannot be read" in str(e.value) and seg.read_text(encoding="utf-8") == '{"boundaries": [10, 18'


def test_bring_current_never_cuts_over_a_filed_segments_file_it_cannot_read(tmp_path, monkeypatch):
    from segswitch_support import STEM, write_pose, write_video
    from mousereach.pipeline import reprocess_to_current as rtc
    import mousereach.segmentation.core.batch as segb
    filed = tmp_path / "Analyzed" / "PRJ" / "C01"
    filed.mkdir(parents=True)
    mp4 = write_video(filed)
    (filed / ("%s_segments.json" % STEM)).write_text("{ not json", encoding="utf-8")
    (tmp_path / "pose").mkdir()
    pose = write_pose(tmp_path / "pose")
    monkeypatch.setattr(segb, "process_single", lambda *a, **k: pytest.fail("bring-current cut over a file it could not read"))
    out = rtc.reprocess_video_to_current(STEM, pose, video_file=mp4, work_dir=tmp_path / "work", finalize=False, skip_if_current=False)
    assert "cannot be read" in (out.get("error") or ""), out
    assert (filed / ("%s_segments.json" % STEM)).read_text(encoding="utf-8") == "{ not json"

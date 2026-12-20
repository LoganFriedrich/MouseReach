"""The segmentation step takes a result computed beforehand by the same code for the same video and pose file -- and only then.

Item 3 of the switch, and the worker process the segmenter runs in (the time limit that keeps the watcher's loop safe). Built under tmp_path with invented ids; the
worker is a stand-in script, never the real segmenter.
"""
import json
import os
import sys
import time

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine, records

VERSION = "v57a"        # mousereach.segmentation.v3.result.ALGORITHM_VERSION


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")      # the tray-chain segmenter is the one under test
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _computing_is_a_failure(monkeypatch):
    calls = []

    def compute(*a, **k):
        calls.append(1)
        return make_result()
    monkeypatch.setattr(engine, "compute", compute)
    return calls


def _record_for(tmp_path, results, stem=STEM, **change):
    """a record of the format the bulk job leaves (<video>.json), made from the real files"""
    results.mkdir(exist_ok=True)
    pose, mp4 = write_pose(tmp_path, stem), write_video(tmp_path, stem)
    rec = records.result_to_record(make_result(stem=stem), mp4, pose)
    rec.update(change)
    (results / ("%s.json" % stem)).write_text(json.dumps(rec), encoding="utf-8")
    return pose, mp4, rec


# ---------------------------------------------------------------- a valid record is used

def test_a_valid_result_is_used_and_nothing_is_computed(tmp_path, monkeypatch):
    results = tmp_path / "results"
    pose, mp4, _ = _record_for(tmp_path, results)
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(results)})
    calls = _computing_is_a_failure(monkeypatch)
    out = batch.process_single(pose)
    assert out["success"] is True and out["n_boundaries"] == 21 and calls == []
    seg = json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))
    assert seg["segmenter_detail"]["source"] == "precomputed" and seg["segmenter_version"] == "3.0.0"


def test_the_record_of_the_bulk_job_is_read_as_it_is_written(tmp_path):
    """the keys the bulk job writes (no 'format', no per-pellet rules) are enough"""
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    res = make_result()
    rec = {"video": STEM, "version": VERSION, "code_commit": records.CODE_COMMIT, "n_frames": res.n_frames, "seconds": 154.0, "work_mb": 14.0, "n_boundaries": 21, "n_decided": 20,
           "fewer_presentations": False,
           "closing": {"index": 20, "frame": res.boundaries[-1].frame, "rule": "x", "reason": "y"},
           "boundaries": [dict(index=b.index, frame=b.frame, pellet=b.pellet, decided=b.decided, reason=b.reason, rule=b.rule) for b in res.boundaries],
           "pellets": [dict(number=p.number, decided=p.decided, start=p.start, end=p.end, reason=p.reason, proof=p.proof, step=p.step) for p in res.pellets],
           "video_file": dict(path=str(mp4), size=mp4.stat().st_size, mtime=mp4.stat().st_mtime, mtime_iso="x"),
           "pose_file": dict(path=str(pose), size=pose.stat().st_size, mtime=pose.stat().st_mtime, mtime_iso="x"),
           "finished_at": "x", "host": "h"}
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / ("%s.json" % STEM)).write_text(json.dumps(rec), encoding="utf-8")
    got, why = records.lookup(tmp_path / "r", STEM, mp4, pose, VERSION)
    assert why == "" and got is not None and len(got.boundaries) == 21 and got.closing_boundary.index == 20


# ---------------------------------------------------------------- every other record is ignored, and the step computes

@pytest.mark.parametrize("change", [
    {"version": "v56a"},                                                     # another code version
    {"video": "20990101_ABC9902_P1"},                                        # another video's record
    {"video_file": {"path": "x", "size": 1, "mtime": 1.0}},                  # the video is not the one it was computed from
    {"pose_file": {"path": "x", "size": 1, "mtime": 1.0}},                   # nor the pose file
    {"pose_file": None},                                                     # a record that does not say
])
def test_a_record_that_does_not_match_is_ignored_and_the_step_computes(tmp_path, monkeypatch, change):
    results = tmp_path / "results"
    pose, mp4, _ = _record_for(tmp_path, results, **change)
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(results)})
    calls = _computing_is_a_failure(monkeypatch)
    out = batch.process_single(pose)
    assert out["success"] is True and calls == [1]
    seg = json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))
    assert seg["segmenter_detail"]["source"] == "computed"


def test_a_changed_file_is_not_the_one_the_record_was_made_from(tmp_path, monkeypatch):
    results = tmp_path / "results"
    pose, mp4, _ = _record_for(tmp_path, results)
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(results)})
    later = mp4.stat().st_mtime + 3600
    os.utime(mp4, (later, later))                                            # same size, touched an hour later
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert got is None and "video" in why and "modification time" in why
    os.utime(mp4, (later - 3600, later - 3600))                              # back: found again (the two-second slack of a copy to another disk)
    os.utime(mp4, (later - 3600 + 1.5, later - 3600 + 1.5))
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert why == "" and got is not None
    pose.write_bytes(pose.read_bytes() + b"x")                               # grown by a byte
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert got is None and "pose" in why and "size" in why


def test_an_unreadable_or_error_record_is_ignored(tmp_path):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    results = tmp_path / "r"
    results.mkdir()
    (results / ("%s.json" % STEM)).write_text("{not json", encoding="utf-8")
    assert records.lookup(results, STEM, mp4, pose, VERSION)[0] is None
    (results / ("%s.json" % STEM)).write_text(json.dumps({"video": STEM, "error": "the lane died"}), encoding="utf-8")
    assert records.lookup(results, STEM, mp4, pose, VERSION)[0] is None
    assert records.lookup(results, "20990101_ABC9903_P1", mp4, pose, VERSION)[0] is None     # no record for this video


def test_unset_means_the_feature_is_off(tmp_path, monkeypatch):
    results = tmp_path / "results"
    pose, mp4, _ = _record_for(tmp_path, results)                            # a valid record exists, but no setting names the folder
    monkeypatch.setattr(engine, "settings", lambda: {})
    calls = _computing_is_a_failure(monkeypatch)
    assert batch.process_single(pose)["success"] is True and calls == [1]
    assert records.lookup(None, STEM, mp4, pose, VERSION) == (None, "no folder of precomputed results is set")


def test_the_code_version_is_the_one_of_the_package():
    from mousereach.segmentation.v3.result import ALGORITHM_VERSION
    assert ALGORITHM_VERSION == VERSION          # a new chain version makes every older record unusable by construction


# ---------------------------------------------------------------- the worker process and its time limit

def _script(tmp_path, text):
    p = tmp_path / "fake_worker.py"
    p.write_text(text, encoding="utf-8")
    return p


def test_the_worker_hands_its_result_back_and_its_lines_are_relayed(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    rec = records.result_to_record(make_result(), mp4, pose)
    canned = tmp_path / "canned.json"
    canned.write_text(json.dumps(rec), encoding="utf-8")
    script = _script(tmp_path, "import shutil, sys\nprint('stage 1 of 3', flush=True)\nshutil.copyfile(%r, sys.argv[3])\nprint('done', flush=True)\n" % str(canned))
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(script)])
    lines = []
    res = engine.run_in_worker(mp4, pose, time_limit_s=120, priority="unchanged", progress=lines.append)
    assert len(res.boundaries) == 21 and res.video_id == STEM
    assert "stage 1 of 3" in lines


def test_a_worker_past_its_time_limit_is_ended_and_the_step_fails_not_asks(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    script = _script(tmp_path, "import time\nprint('working', flush=True)\ntime.sleep(300)\n")
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(script)])
    t0 = time.time()
    with pytest.raises(engine.SegmenterUnavailable) as e:
        engine.run_in_worker(mp4, pose, time_limit_s=2, priority="unchanged", poll_s=0.1)
    assert "time limit" in str(e.value) and time.time() - t0 < 60


def test_a_worker_that_dies_or_leaves_nothing_is_a_broken_step(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(_script(tmp_path, "import sys\nprint('FAILED weights missing')\nsys.exit(2)\n"))])
    with pytest.raises(engine.SegmenterUnavailable) as e:
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")
    assert "weights missing" in str(e.value)
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(_script(tmp_path, "pass\n"))])
    with pytest.raises(engine.SegmenterUnavailable):
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")


def test_a_worker_that_answers_for_another_video_is_refused(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    other = records.result_to_record(make_result(stem="20990101_ABC9902_P1"), mp4, pose)
    canned = tmp_path / "canned.json"
    canned.write_text(json.dumps(other), encoding="utf-8")
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(_script(tmp_path, "import shutil, sys\nshutil.copyfile(%r, sys.argv[3])\n" % str(canned)))])
    with pytest.raises(engine.SegmenterUnavailable):
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")


def test_the_worker_runs_in_a_process_of_its_own_unless_the_setting_says_otherwise(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    called = []
    monkeypatch.setattr(engine, "run_in_worker", lambda *a, **k: called.append("worker") or make_result())
    monkeypatch.setattr(engine, "run_here", lambda *a, **k: called.append("here") or make_result())
    engine.compute(mp4, pose, cfg={})
    engine.compute(mp4, pose, cfg={"run_in_worker": False})
    assert called == ["worker", "here"]


def test_a_failure_inside_the_segmenter_is_a_broken_step(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    import mousereach.segmentation.v3 as v3

    def boom(*a, **k):
        raise RuntimeError("the number reader's weights do not load")
    monkeypatch.setattr(v3, "segment_video", boom)
    with pytest.raises(engine.SegmenterUnavailable) as e:
        engine.run_here(mp4, pose)
    assert "weights" in str(e.value)

"""The TRIAL outcome/assignment steps (mousereach/trial_steps): run only where a person ordered them, only on pellets today's steps send to a person and nobody
answered, recorded per pellet, and never able to fail a video.

Built under tmp_path with invented ids and hand-made result files (three pellets: 1 decided untouched today, 2 sent to a person by the outcome step, 3 retrieved
today with no causal reach, so sent to a person by the assignment step). No real video, pose or live folder is touched.
"""
import copy
import json
import logging

import pytest

from mousereach.trial_steps import apply, models, standin
from mousereach.trial_steps.frames import SeekFrameReader
from mousereach.trial_steps.interface import PelletDecision, TrialUnavailable

VID = "20990101_ABC9901_P1"

SEGMENTS = {"segmenter_version": "2.2.4", "boundaries": [100, 1100, 2100, 3100]}
REACHES = {"segments": [{"segment_num": 1, "reaches": [{"start_frame": 300, "end_frame": 340}]},
                        {"segment_num": 2, "reaches": [{"start_frame": 1200, "end_frame": 1250}, {"start_frame": 1300, "end_frame": 1350}]},
                        {"segment_num": 3, "reaches": [{"start_frame": 2200, "end_frame": 2260}, {"start_frame": 2300, "end_frame": 2350}]}]}
OUTCOMES = {"video_id": VID, "detector": "v6_cascade", "detector_version": "6.1.0", "cv_video": "found", "segments": [
    {"segment_num": 1, "outcome": "untouched", "outcome_known_frame": 1090, "interaction_frame": None, "stage": "stage_2_stable_on_pillar", "flagged_for_review": False},
    {"segment_num": 2, "outcome": "triaged", "outcome_known_frame": None, "interaction_frame": None, "stage": "stage_99_residual_triage", "flagged_for_review": True,
     "flag_reason": "fell_through"},
    {"segment_num": 3, "outcome": "retrieved", "outcome_known_frame": 2280, "interaction_frame": 2230, "stage": "stage_9_pellet_vanished_after_reach",
     "flagged_for_review": False}]}
ASSIGN = {"video_id": VID, "detector": "assignment_v2", "version": "2.1.0", "n_reaches": 5, "reaches": [
    {"reach_id": 0, "segment_num": 1, "start_frame": 300, "end_frame": 340, "label": "miss", "is_causal": False, "segment_outcome": "untouched", "segment_ifr": None},
    {"reach_id": 1, "segment_num": 2, "start_frame": 1200, "end_frame": 1250, "label": "triaged", "is_causal": False, "segment_outcome": "triaged", "segment_ifr": None},
    {"reach_id": 2, "segment_num": 2, "start_frame": 1300, "end_frame": 1350, "label": "triaged", "is_causal": False, "segment_outcome": "triaged", "segment_ifr": None},
    {"reach_id": 3, "segment_num": 3, "start_frame": 2200, "end_frame": 2260, "label": "triaged", "is_causal": False, "segment_outcome": "retrieved",
     "segment_ifr": 2230, "triage_reason": "reach_uncertain"},
    {"reach_id": 4, "segment_num": 3, "start_frame": 2300, "end_frame": 2350, "label": "triaged", "is_causal": False, "segment_outcome": "retrieved",
     "segment_ifr": 2230, "triage_reason": "reach_uncertain"}]}

real_human_answered_pellets = apply.human_answered_pellets


@pytest.fixture(autouse=True)
def _no_settings_no_live_answers(monkeypatch):
    """no test reads this machine's settings or a live review folder: nobody answered anything unless the test says so"""
    monkeypatch.setattr(apply, "settings", lambda: {})
    monkeypatch.setattr(apply, "human_answered_pellets", lambda folder, vid, seg, n: set())


def _write(folder, stem=VID):
    folder.mkdir(parents=True, exist_ok=True)
    # written the way today's steps write them: outcomes json.dumps(indent=2); assignments with a trailing newline
    (folder / ("%s_segments.json" % stem)).write_text(json.dumps(SEGMENTS, indent=2), encoding="utf-8")
    (folder / ("%s_reaches.json" % stem)).write_text(json.dumps(REACHES, indent=2), encoding="utf-8")
    (folder / ("%s_pellet_outcomes.json" % stem)).write_text(json.dumps(OUTCOMES, indent=2), encoding="utf-8")
    (folder / ("%s_reach_assignments.json" % stem)).write_text(json.dumps(ASSIGN, indent=2) + "\n", encoding="utf-8")
    return folder


def _bytes(folder, stem=VID):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and not p.name.endswith(apply.marker_path(folder, stem).name[len(stem):])}


def _docs(folder, stem=VID):
    return (json.loads((folder / ("%s_pellet_outcomes.json" % stem)).read_text(encoding="utf-8")),
            json.loads((folder / ("%s_reach_assignments.json" % stem)).read_text(encoding="utf-8")))


def _order(folder, stem=VID):
    return apply.write_order(folder, stem, requested_by="test")


class Fake:
    """a trial that returns the given decisions and records what it was given"""
    name, version, model = "fake_trial", "9.1.0", "models-3"

    def __init__(self, *decisions, raises=None):
        self.decisions, self.raises, self.seen = list(decisions), raises, []

    def decide(self, ctx):
        self.seen.append(ctx)
        if self.raises:
            raise self.raises
        return list(self.decisions)


class Never:
    name, version, model = "never", "0", None

    def decide(self, ctx):
        pytest.fail("the trial was called")


class DB:
    def __init__(self):
        self.steps = []

    def log_step(self, video_id, step, status, message=None, duration=None):
        self.steps.append((video_id, step, status, message, duration))


# ---------------------------------------------------------------- the default path is today's, byte for byte

def test_without_the_order_nothing_is_read_loaded_or_written(tmp_path, monkeypatch):
    folder = _write(tmp_path / "proc")
    before = _bytes(folder)
    stamps = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    monkeypatch.setattr(apply, "load_trial", lambda *a, **k: pytest.fail("the trial was loaded for a video with no order"))
    monkeypatch.setattr(apply, "_read", lambda *a, **k: pytest.fail("a result file was read for a video with no order"))
    assert apply.run_trial_steps(folder, VID, trial=Never()) is None
    assert _bytes(folder) == before and {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == stamps


from test_filed_rerun_skips_checks import VID as RIG_VID, rig  # noqa: E402,F401  (fixture: the watcher's pipeline with every step a recorder)


@pytest.fixture
def at_the_checks(rig, monkeypatch):
    """the rig with today's four result files written as today's steps write them, an assignment step that succeeds, and the bytes of the two result files
    taken at the moment the first check (the quality triage) starts -- what the trial step handed on"""
    import mousereach.assignment.run as assign
    import mousereach.pipeline.triage as tri
    _write(rig.folder, RIG_VID)
    monkeypatch.setattr(assign, "assign_reaches_for_video", lambda *a, **k: (rig.calls.append("assignment"), {"reaches": []})[1])
    seen = {}
    rigs_triage = tri.triage_video

    def triage_video(**k):
        seen.update({n: (rig.folder / (RIG_VID + n)).read_bytes() for n in ("_pellet_outcomes.json", "_reach_assignments.json")})
        return rigs_triage(**k)
    monkeypatch.setattr(tri, "triage_video", triage_video)
    return seen


def test_a_normal_watcher_run_is_todays_steps_only_byte_for_byte(rig, at_the_checks, monkeypatch):
    monkeypatch.setattr(apply, "run_trial_steps", lambda *a, **k: pytest.fail("the trial step ran without an order"))
    monkeypatch.setattr(apply, "load_trial", lambda *a, **k: pytest.fail("the trial was loaded without an order"))
    before = _bytes(rig.folder, RIG_VID)
    calls = rig.run(None)
    assert calls == ["segmentation", "reach", "outcome", "assignment", "triage", "hand_scores", "gate"]
    for name in ("_pellet_outcomes.json", "_reach_assignments.json"):
        assert at_the_checks[name] == before[RIG_VID + name]


def test_with_the_order_the_watcher_runs_the_trial_after_assignment_and_before_the_checks(rig, monkeypatch):
    monkeypatch.setattr(apply, "run_trial_steps", lambda folder, vid, **k: rig.calls.append("trial"))
    _order(rig.folder, RIG_VID)
    calls = rig.run(None)
    assert calls == ["segmentation", "reach", "outcome", "assignment", "trial", "triage", "hand_scores", "gate"]


def test_a_trial_that_breaks_inside_the_watcher_does_not_stop_the_video(rig, at_the_checks, monkeypatch):
    monkeypatch.setattr(apply, "load_trial", lambda cfg=None: Fake(raises=RuntimeError("the trial fell over")))
    _order(rig.folder, RIG_VID)
    before = _bytes(rig.folder, RIG_VID)
    calls = rig.run(None)
    assert calls == ["segmentation", "reach", "outcome", "assignment", "triage", "hand_scores", "gate"]      # on to the checks as usual
    assert rig.orch.db.get_video(RIG_VID)["state"] != "failed"
    for name in ("_pellet_outcomes.json", "_reach_assignments.json"):
        assert at_the_checks[name] == before[RIG_VID + name]                 # the checks saw today's results, byte for byte


def test_an_ordered_watcher_run_hands_the_trials_decision_to_the_checks(rig, at_the_checks, monkeypatch):
    monkeypatch.setattr(apply, "load_trial", lambda cfg=None: Fake(PelletDecision.decide(2, "untouched")))
    _order(rig.folder, RIG_VID)
    rig.run(None)
    o = json.loads(at_the_checks["_pellet_outcomes.json"])
    assert o["segments"][1]["outcome"] == "untouched" and o["segments"][1][apply.PELLET_KEY]["by"] == "fake_trial"
    assert o["segments"][0] == OUTCOMES["segments"][0] and o["segments"][2] == OUTCOMES["segments"][2]


# ---------------------------------------------------------------- the stand-in: today's output plus the trial record

def test_the_stand_in_leaves_todays_results_and_adds_only_its_record(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    out = apply.run_trial_steps(folder, VID, trial=standin.make())
    assert out["status"] == "ran" and out["decided"] == [] and out["open"] == [2, 3]
    o, a = _docs(folder)
    rec = o.pop(apply.RECORD_KEY)
    assert o == OUTCOMES
    assert a.pop(apply.RECORD_KEY)["decided"] == [] and a == ASSIGN
    assert rec["by"] == "standin_nothing_decided" and rec["open"] == [2, 3] and rec["left_to_a_person"] == [2, 3] and rec["decided"] == []


def test_the_stand_in_is_what_loads_without_a_setting():
    t = apply.load_trial({})
    assert isinstance(t, standin.NothingDecided)
    with pytest.raises(TrialUnavailable):
        apply.load_trial({"plugin": "no colon here"})


# ---------------------------------------------------------------- a trial that decides one pellet changes only that pellet, and marks it

def test_a_decided_pellet_is_the_only_change_and_is_marked_with_the_trial(tmp_path):
    from mousereach.review.triage_status import triaged_segments
    folder = _write(tmp_path / "proc")
    _order(folder)
    fake = Fake(PelletDecision.decide(2, "retrieved", (1300, 1350), interaction_frame=1320, why="seen leaving the pillar at one reach"),
                PelletDecision.send_to_a_person(3, "not sure"))
    out = apply.run_trial_steps(folder, VID, trial=fake)
    assert out["decided"] == [2] and out["left"] == [3]
    o, a = _docs(folder)
    found = apply.trial_decided_pellets(o)
    seg2 = copy.deepcopy(o["segments"][1])
    mark = seg2.pop(apply.PELLET_KEY)
    assert mark["by"] == "fake_trial" and mark["version"] == "9.1.0" and mark["model"] == "models-3"
    assert mark["before"] == OUTCOMES["segments"][1] and mark["before_assignment"] == ASSIGN["reaches"][1:3]
    assert seg2 == {"segment_num": 2, "outcome": "retrieved", "outcome_known_frame": None, "interaction_frame": 1320, "stage": apply.STAGE_NAME,
                    "flagged_for_review": False}
    assert o["segments"][0] == OUTCOMES["segments"][0] and o["segments"][2] == OUTCOMES["segments"][2]
    r1, r2 = a["reaches"][1], a["reaches"][2]
    assert (r1["label"], r1["is_causal"], r2["label"], r2["is_causal"]) == ("miss", False, "causal_retrieved", True)
    assert r1[apply.PELLET_KEY]["by"] == "fake_trial" and r2[apply.PELLET_KEY]["version"] == "9.1.0"
    assert [a["reaches"][i] for i in (0, 3, 4)] == [ASSIGN["reaches"][i] for i in (0, 3, 4)]
    assert triaged_segments(o, a) == {3}                                     # pellet 2 no longer goes to a person; 3 still does
    assert found == {2: {"by": "fake_trial", "version": "9.1.0", "model": "models-3", "decided_at": mark["decided_at"],
                                                  "why": "seen leaving the pillar at one reach"}}


def test_the_trial_is_given_only_the_open_pellets_and_copies_of_the_files(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    fake = Fake()
    apply.run_trial_steps(folder, VID, trial=fake)
    ctx = fake.seen[0]
    assert ctx.open_pellets == {2, 3} and ctx.sent_to_a_person_today == {2, 3} and ctx.segments == [(100, 1099), (1100, 2099), (2100, 3099)]
    assert ctx.reaches_of(3) == [(2200, 2260), (2300, 2350)] and ctx.frames is None
    ctx.outcomes_doc["segments"][0]["outcome"] = "retrieved"                  # a copy: changing it changes nothing on disk
    assert _docs(folder)[0]["segments"][0]["outcome"] == "untouched"


def test_only_the_causal_reach_is_filled_where_today_decided_the_outcome(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(3, "retrieved", (2200, 2260))))
    o, a = _docs(folder)
    assert o["segments"][2]["outcome"] == "retrieved" and o["segments"][2]["interaction_frame"] == 2230      # today's frames kept when the trial gives none
    assert a["reaches"][3]["is_causal"] is True and "triage_reason" not in a["reaches"][3] and a["reaches"][4]["label"] == "miss"


@pytest.mark.parametrize("decision, why", [
    (PelletDecision.decide(1, "retrieved", (300, 340)), "today's steps decided"),
    (PelletDecision.decide(3, "displaced_sa", (2200, 2260)), "does not overrule"),
    (PelletDecision.decide(2, "retrieved", (1210, 1250)), "not one of this pellet's reaches"),
    (PelletDecision.decide(2, "retrieved"), "needs its causal reach"),
    (PelletDecision.decide(2, "untouched", (1200, 1250)), "no causal reach"),
    (PelletDecision.decide(2, "eaten", (1200, 1250)), "not one of"),
    (PelletDecision.decide(7, "untouched"), "no such pellet"),
])
def test_an_answer_the_frame_cannot_accept_is_refused_and_changes_nothing(tmp_path, decision, why, caplog):
    folder = _write(tmp_path / "proc")
    _order(folder)
    with caplog.at_level(logging.WARNING, logger=apply.__name__):
        out = apply.run_trial_steps(folder, VID, trial=Fake(decision))
    assert out["decided"] == [] and why in out["refused"][decision.segment_num]
    o, a = _docs(folder)
    assert o.pop(apply.RECORD_KEY)["refused"] == {str(decision.segment_num): out["refused"][decision.segment_num]}
    assert o == OUTCOMES and {k: v for k, v in a.items() if k != apply.RECORD_KEY} == ASSIGN
    assert "refused" in caplog.text


def test_two_answers_for_one_pellet_are_refused(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    out = apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "untouched"), PelletDecision.decide(2, "retrieved", (1200, 1250))))
    assert out["decided"] == [] and "more than one" in out["refused"][2]


# ---------------------------------------------------------------- a person's answer beats the trial

def test_a_pellet_a_person_answered_is_not_decided_by_the_trial(tmp_path, monkeypatch):
    folder = _write(tmp_path / "proc")
    _order(folder)
    monkeypatch.setattr(apply, "human_answered_pellets", lambda f, v, s, n: {2})
    fake = Fake(PelletDecision.decide(2, "untouched"), PelletDecision.decide(3, "retrieved", (2300, 2350)))
    out = apply.run_trial_steps(folder, VID, trial=fake)
    assert fake.seen[0].open_pellets == {3} and fake.seen[0].answered_by_a_person == {2}
    assert out["decided"] == [3] and "a person answered" in out["refused"][2]
    o, _a = _docs(folder)
    assert o["segments"][1] == OUTCOMES["segments"][1]                       # exactly as today's steps left it; the person's answer is applied downstream


def test_when_what_a_person_answered_cannot_be_read_the_trial_decides_nothing(tmp_path, monkeypatch):
    folder = _write(tmp_path / "proc")
    _order(folder)
    before = _bytes(folder)

    def unreadable(*a):
        raise ValueError("a copy of the review cannot be read")
    monkeypatch.setattr(apply, "human_answered_pellets", unreadable)
    out = apply.run_trial_steps(folder, VID, trial=Never())
    assert out["status"] == "skipped" and _bytes(folder) == before


def test_the_answers_are_found_by_their_frames_in_the_review_file(tmp_path, monkeypatch):
    """the real lookup: a person's answer saved for the frames of pellet 2 counts for pellet 2 (only this folder is read)"""
    from mousereach.review import causal_review_io as cr
    folder = _write(tmp_path / "proc")
    monkeypatch.setattr(cr, "review_dirs", lambda stem, primary=None: [folder])
    monkeypatch.setattr(cr, "durable_review_dir", lambda: None)
    monkeypatch.setattr(cr, "find_gt", lambda *a, **k: None)
    review = {"video_id": VID, "segments": [{"segment_num": 2, "segment_span": [1100, 2099], "human": {"outcome": "untouched"}}]}
    (folder / ("%s_causal_review.json" % VID)).write_text(json.dumps(review), encoding="utf-8")
    assert real_human_answered_pellets(folder, VID, SEGMENTS, 3) == {2}


# ---------------------------------------------------------------- the trial can never fail a video

def test_a_trial_that_raises_leaves_both_files_byte_for_byte_and_says_so(tmp_path, caplog):
    folder = _write(tmp_path / "proc")
    _order(folder)
    before = _bytes(folder)
    db = DB()
    with caplog.at_level(logging.WARNING, logger=apply.__name__):
        out = apply.run_trial_steps(folder, VID, db=db, trial=Fake(raises=RuntimeError("index out of range")))
    assert out["status"] == "failed" and _bytes(folder) == before
    assert "index out of range" in caplog.text and "today's outcomes and assignments" in caplog.text
    assert db.steps[-1][1:3] == ("trial_outcome_steps", "failed")


def test_a_trial_that_cannot_load_or_whose_models_are_missing_decides_nothing_and_says_why(tmp_path, monkeypatch, caplog):
    folder = _write(tmp_path / "proc")
    _order(folder)
    before = _bytes(folder)

    class NeedsModels(Fake):
        def decide(self, ctx):
            models.require_models(ctx.model_dir, "example_models", "1.0.0")
    with caplog.at_level(logging.WARNING, logger=apply.__name__):
        out = apply.run_trial_steps(folder, VID, trial=NeedsModels())
    assert out["status"] == "skipped" and "no model folder is set" in out["why"] and _bytes(folder) == before
    monkeypatch.setattr(apply, "load_trial", lambda cfg=None: (_ for _ in ()).throw(ImportError("no module named example_trial")))
    out = apply.run_trial_steps(folder, VID)
    assert out["status"] == "skipped" and "could not be loaded" in out["why"] and _bytes(folder) == before


def test_a_write_that_fails_puts_the_first_file_back(tmp_path, monkeypatch):
    from mousereach.pipeline import fsutil
    folder = _write(tmp_path / "proc")
    _order(folder)
    before = _bytes(folder)
    real = fsutil.write_json_atomic

    def fail_on_outcomes(path, data, **k):
        if str(path).endswith("_pellet_outcomes.json"):
            raise OSError("the share went away")
        return real(path, data, **k)
    monkeypatch.setattr(fsutil, "write_json_atomic", fail_on_outcomes)
    out = apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "untouched")))
    assert out["status"] == "failed" and _bytes(folder) == before


def test_easy_and_flat_trays_and_a_failed_assignment_are_left_alone(tmp_path):
    folder = _write(tmp_path / "proc", stem="20990101_ABC9901_E1")
    _order(folder, "20990101_ABC9901_E1")
    assert apply.run_trial_steps(folder, "20990101_ABC9901_E1", trial=Never())["status"] == "skipped"
    from mousereach.watcher.review_gate import ASSIGNMENT_FAILED_KEY
    folder = _write(tmp_path / "proc2")
    (folder / ("%s_reach_assignments.json" % VID)).write_text(json.dumps({"reaches": [], ASSIGNMENT_FAILED_KEY: "x"}), encoding="utf-8")
    _order(folder)
    assert apply.run_trial_steps(folder, VID, trial=Never())["status"] == "skipped"


# ---------------------------------------------------------------- a later pass of the same run keeps the trial's decisions

def test_a_second_pass_keeps_the_decisions_and_does_not_ask_the_trial_again(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "retrieved", (1300, 1350))))
    after_first = _bytes(folder)
    out = apply.run_trial_steps(folder, VID, trial=Never())
    assert out["status"] == "kept" and out["decided"] == [2] and _bytes(folder) == after_first


def test_a_recomputed_assignment_gets_the_recorded_decisions_again(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "retrieved", (1300, 1350))))
    _o, a_first = _docs(folder)
    (folder / ("%s_reach_assignments.json" % VID)).write_text(json.dumps(ASSIGN, indent=2) + "\n", encoding="utf-8")    # today's step ran again
    out = apply.run_trial_steps(folder, VID, trial=Never())
    assert out["status"] == "kept"
    _o, a = _docs(folder)
    assert [r["label"] for r in a["reaches"]] == [r["label"] for r in a_first["reaches"]]
    assert a["reaches"][2]["is_causal"] is True and a[apply.RECORD_KEY]["decided"] == [2]


# ---------------------------------------------------------------- found and undone

def test_undo_puts_back_todays_records(tmp_path):
    folder = _write(tmp_path / "proc")
    _order(folder)
    apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "retrieved", (1300, 1350)), PelletDecision.decide(3, "retrieved", (2300, 2350))))
    assert apply.undo_trial_decisions(folder, VID) == [2, 3]
    o, a = _docs(folder)
    assert o == OUTCOMES and a == ASSIGN


# ---------------------------------------------------------------- the time per video is logged

def test_the_step_logs_its_seconds_per_video_and_what_it_read(tmp_path, caplog):
    folder = _write(tmp_path / "proc")
    _order(folder)
    db = DB()
    with caplog.at_level(logging.INFO, logger=apply.__name__):
        apply.run_trial_steps(folder, VID, db=db, trial=standin.make())
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Trial outcome steps: %s:" % VID)][0]
    assert " in " in line and " s " in line and "frames decoded" in line and line.isascii()
    vid, step, status, message, duration = db.steps[-1]
    assert (vid, step, status) == (VID, "trial_outcome_steps", "completed") and duration is not None and duration >= 0


# ---------------------------------------------------------------- the frame reader reads only what is asked

def _video(path, n=400):
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (32, 24))
    assert w.isOpened()
    for i in range(n):
        w.write(np.full((24, 32, 3), i % 250, dtype=np.uint8))
    w.release()
    return path


def test_the_seek_reader_gives_the_frames_asked_for_without_decoding_the_video(tmp_path):
    reader = SeekFrameReader(_video(tmp_path / "v.avi"), seek_gap=20)
    got = {f: int(im[..., 0].mean() + 0.5) for f, im in reader.read([300, 3, 4, 5, 301, 150])}
    assert sorted(got) == [3, 4, 5, 150, 300, 301]
    assert all(abs(got[f] - f % 250) <= 2 for f in got)
    assert reader.frames_decoded < 50 and reader.seeks >= 2
    assert reader.frame(10) is not None and abs(int(reader.frame(200)[..., 0].mean() + 0.5) - 200) <= 2
    reader.close()


# ---------------------------------------------------------------- model files: one configured folder, checked

def test_model_files_are_found_and_checked_by_name_version_and_checksum(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    (d / "occ.pt").write_bytes(b"weights-1")
    (d / "decide.pkl").write_bytes(b"trees")
    models.describe_folder(d, "example_models", "1.0.0", {"occ": d / "occ.pt", "decide": d / "decide.pkl"})
    files = models.require_models(d, "example_models", "1.0.0")
    assert sorted(files) == ["decide.pkl", "occ.pt"]
    assert "needs example_models 2.0.0" in models.check_model_dir(d, "example_models", "2.0.0").why
    assert "does not exist" in models.check_model_dir(tmp_path / "nowhere", "example_models", "1.0.0").why
    (d / "occ.pt").write_bytes(b"weights-2, changed")
    assert "checksum differs" in models.check_model_dir(d, "example_models", "1.0.0").why
    (d / "occ.pt").unlink()
    with pytest.raises(TrialUnavailable, match="missing"):
        models.require_models(d, "example_models", "1.0.0")


# ---------------------------------------------------------------- the order: written only by a person's re-run that asks for it

def test_the_order_is_a_run_marker_so_it_never_leaves_processing_with_the_video():
    from mousereach.pipeline import fsutil
    name = "%s%s" % (VID, fsutil.TRIAL_STEPS_MARKER_SUFFIX)
    assert fsutil.is_run_marker(name, VID) and apply.marker_path("x", VID).name == name
    from mousereach.watcher.review_routing import is_machine_output
    assert is_machine_output(VID, name)


from test_run_all_steps_runs_the_watcher import env, V, POSE  # noqa: E402,F401
from test_run_chosen_takes_back_one_finished_review import queues, triage_bundle, deep_bundle, _row, _files  # noqa: E402,F401


@pytest.fixture
def _no_index_writes(monkeypatch):
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


@pytest.mark.parametrize("asked", [False, True])
def test_a_rerun_carries_the_order_only_when_the_person_asks_for_it(queues, monkeypatch, _no_index_writes, asked):
    from mousereach.watcher import health
    from mousereach.watcher import rerun_from_segmentation as rr
    env = queues
    triage_bundle(env)
    _row(env, V, "triage")
    monkeypatch.setattr(health, "watcher_running", lambda: 424242)          # queued for the watcher: nothing runs here
    out = rr.rerun_from_segmentation([V], trial_outcome_steps=asked)
    assert out[0]["did"] == "taken back and queued for the watcher"
    proc = env["roots"]["PROCESSING"]
    assert (proc / ("%s%s" % (V, rr.MARKER_SUFFIX))).is_file()
    assert apply.ordered(proc, V) is asked


def test_the_command_option_asks_for_the_trial_steps(monkeypatch):
    from mousereach.watcher import rerun_from_segmentation as rr
    seen = []
    monkeypatch.setattr(rr, "rerun_from_segmentation", lambda ids, progress=None, preview=False, trial_outcome_steps=False:
                        seen.append(trial_outcome_steps) or [{"video": ids[0], "did": "taken back", "said": "ok"}])
    rr.main([VID])
    rr.main([VID, "--trial-outcome-steps"])
    assert seen == [False, True]


# ---------------------------------------------------------------- the manifest says it

def test_the_manifest_names_the_trial_only_when_it_ran(tmp_path, monkeypatch):
    from mousereach.pipeline import manifest
    import mousereach.pipeline.version_index as vi
    monkeypatch.setattr(manifest, "extract_dlc_model_info", lambda p: {"dlc_scorer": "X"})
    monkeypatch.setattr(vi, "VersionIndex", lambda *a, **k: type("V", (), {"upsert_from_manifest": lambda *a, **k: None})())
    folder = _write(tmp_path / "proc")
    pose = folder / ("%sDLC_test.h5" % VID)
    pose.write_bytes(b"")
    man = manifest.create_processing_manifest(VID, folder, dlc_path=pose)
    assert "outcome_trial" not in man
    _order(folder)
    apply.run_trial_steps(folder, VID, trial=Fake(PelletDecision.decide(2, "untouched")))
    man = manifest.create_processing_manifest(VID, folder, dlc_path=pose)
    assert man["outcome_trial"] == {"by": "fake_trial", "version": "9.1.0", "model": "models-3", "decided": [2]}

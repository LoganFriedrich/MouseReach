"""Every message that says a video moves on says how -- truthfully for a
machine where nobody runs the automatic watcher.

WHY: releasing or finishing a review only marks the video finished. It goes
back into the pipeline at the next pass: by itself within about two minutes
when the automatic watcher runs, and NOT AT ALL on a machine where everything
is run by hand, until a person presses "Run the pipeline now" (or chooses the
video with "Run chosen videos..."). Messages said "the watcher picks it up",
"it goes on by itself", "re-enters automatically", "no further action" -- on
such a machine never true, and the person was left waiting for nothing. The
sentence lives in one place (review/after_release.py) and every such message
uses it or names the button itself.

The same holds at the end of a chosen-video run: a hold or a failure names
the next press; a refusal for a stop, a pause or an absent drive names the
one that fired; a login with no settings or no role is sent to Setup.
Video ids are invented.
"""
import json
from pathlib import Path

import pytest

from test_run_all_steps_runs_the_watcher import env, _video_folder, V, POSE  # noqa: F401
from test_watcher_db_must_be_named import login  # noqa: F401


def _src(rel):
    import mousereach
    return (Path(mousereach.__file__).parent / rel).read_text(encoding="utf-8")


def _said(rel):
    """The module's text with adjacent string literals joined and white space
    collapsed, so a sentence split over source lines reads as one."""
    import re
    joined = re.sub(r'"\s*\n\s*f?"', "", _src(rel))
    return " ".join(joined.split())


def test_every_release_message_says_how_the_video_gets_back():
    from mousereach.review import after_release
    assert "Run the pipeline now" in after_release.NEXT_STEP
    after_release.NEXT_STEP.encode("ascii")
    here = Path(after_release.__file__).parent
    for name in ("release_cli.py", "queue_launcher_widget.py", "causal_review_widget.py",
                 "hand_cuts.py", "staging.py"):
        assert "after_release" in (here / name).read_text(encoding="utf-8"), name
    # The segmentation fixer and the boundary screen show hand_cuts' line.
    for name in ("fix_segmentation_widget.py", "../segmentation/review_widget.py"):
        assert "release_after_hand_cuts" in (here / name).read_text(encoding="utf-8"), name
    for text in (_src("review/fix_segmentation_widget.py"),
                 _src("review/queue_launcher_widget.py")):
        assert "Run the pipeline now" in text
    for name in ("watcher/run_one.py", "watcher/cli.py"):
        assert "after_release" in _src(name), name


def test_the_shared_sentences_name_the_button_and_are_plain_ascii():
    from mousereach.review import after_release as ar
    for text in (ar.NEXT_STEP, ar.AFTER_REVIEW, ar.RUN_AGAIN, ar.TAKEN_BACK_HOW):
        text.encode("ascii")
        assert "Run the pipeline now" in text
    assert "automatic watcher" in ar.NEXT_STEP and "automatic watcher" in ar.AFTER_REVIEW
    assert "Run chosen videos" in ar.AFTER_REVIEW


# Each phrase promised movement nobody on a no-watcher machine would see.
UNTRUE = (
    ("watcher/run_one.py", "goes on by itself"),
    ("watcher/run_one.py", "it goes on once they are imported"),
    ("watcher/cli.py", "it goes on by itself"),
    ("watcher/cli.py", "The watcher will automatically reprocess them."),
    ("review/hand_cuts.py", 'Released back to the pipeline." + asked_again_note'),
    ("review/causal_review_widget.py", "watcher re-injects the video automatically -- no further action"),
    ("review/causal_review_widget.py", "results flow to the database automatically"),
    ("review/causal_review_widget.py", 'show_info("Review complete -- released back to the pipeline.")'),
    ("review/causal_review_widget.py", "let the watcher re-run it from the step after segmentation"),
    ("review/fix_segmentation_widget.py", "Everything after is automatic."),
    ("review/queue_launcher_widget.py", "Resolving every flagged segment releases the video automatically."),
    ("review/queue_launcher_widget.py", "sends it back through the pipeline automatically."),
    ("review/queue_launcher_widget.py", "The watcher picks them up within about two minutes"),
    ("review/queue_launcher_widget.py", "They re-enter automatically within ~2 minutes"),
    ("review/queue_launcher_widget.py", "awaiting pickup (~2 min)"),
    ("review/release_cli.py", "re-injects them over the following cycles."),
    ("review/release_cli.py", "so the watcher's return scan re-injects them."),
    ("review/staging.py", "It returns by itself once reviewed."),
    ("pipeline/batch_widget.py", "goes on by itself"),
)


@pytest.mark.parametrize("rel, phrase", UNTRUE)
def test_no_message_promises_movement_a_no_watcher_machine_never_sees(rel, phrase):
    assert phrase not in _said(rel), f"{rel} still says: {phrase}"


# ----------------------------------------------- the words at the end of a run

def test_a_held_video_names_the_review_tab_and_the_press_that_takes_it_back():
    from mousereach.watcher.run_one import chosen_summary_line, state_refusal
    for held in ("triage", "deep_review"):
        line = chosen_summary_line({"video": "X", "held": held, "hold_reason": "a pellet to decide"})
        assert line.startswith("[HELD] X: a pellet to decide")
        assert "Review Queues" in line and "Run the pipeline now" in line
        line.encode("ascii")
        said = state_refusal({"video_id": "X", "state": held})
        assert "by itself once" not in said
        assert "Review Queues" in said and "Run the pipeline now" in said


def test_a_hand_score_hold_names_the_next_press(env, monkeypatch):
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.run_one import run_one_video, chosen_summary_line

    def _pipeline_waits(self, work):
        env["dispatched"].append("pipeline")
        self._score_waits = {work["id"]: {"error": "no hand scores for this session yet"}}
        return True
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_run_pipeline", _pipeline_waits)
    proc = env["roots"]["PROCESSING"]
    mp4 = _video_folder(proc)
    db = env["db"]()
    db.register_video(video_id=V, source_path=str(mp4))
    db.force_state(V, "processing", reason="test fixture")
    res = run_one_video(mp4)
    assert res.get("held") == "processing"
    line = chosen_summary_line(res)
    assert "hand scores" in line and "it goes on once" not in line
    assert "Run the pipeline now" in line


def test_a_failed_video_names_the_next_press():
    from mousereach.watcher.run_one import chosen_summary_line
    line = chosen_summary_line({"video": "X", "error": "a step broke"})
    assert line.startswith("[FAIL] X: a step broke")
    assert "Run chosen videos" in line and "Run the pipeline now" in line
    line.encode("ascii")


def test_the_reprocess_command_names_the_press_for_a_held_video():
    from mousereach.watcher import cli
    said = cli._reprocess_next_step("triage")
    assert "by itself once" not in said and "Run the pipeline now" in said


# ------------------------------------ which block fired: stop, drive away, pause

def _ready(env):
    proc = env["roots"]["PROCESSING"]
    mp4 = _video_folder(proc)
    db = env["db"]()
    db.register_video(video_id=V, source_path=str(mp4))
    db.force_state(V, "processing", reason="test fixture")
    return mp4


def test_a_drive_that_is_away_is_not_reported_as_a_stop_flag(env, monkeypatch):
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.run_one import run_one_video
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_share_available",
                        lambda self, max_age=0.0: False)
    res = run_one_video(_ready(env))
    why = res.get("refused") or ""
    assert env["dispatched"] == []
    assert "watcher_stop.flag" not in why and "paused" not in why
    assert "shared" in why and "drive" in why


def test_a_block_before_a_later_step_is_the_reason_shown_not_left_in_processing(env, monkeypatch):
    """The drive answers when the run starts and is away before the first
    step. The video is still in Processing, and the line must say why -- it
    said only "left in Processing" -- without advice meant for a failed
    video."""
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.run_one import run_one_video, chosen_summary_line
    answers = iter([True])                      # the check before starting passes

    def _share(self, max_age=0.0):
        return next(answers, False)             # every later check: away
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_share_available", _share)
    res = run_one_video(_ready(env))
    assert env["dispatched"] == []
    assert res.get("held") == "processing"
    line = chosen_summary_line(res)
    assert line.startswith("[HELD]") and "shared" in line and "drive" in line
    assert "before its 'pipeline' step" in line
    assert "left in Processing" not in line and "retries back" not in line


def test_a_stop_before_filing_is_not_given_a_failed_videos_advice():
    from mousereach.watcher.run_one import chosen_summary_line
    line = chosen_summary_line({"video": "X", "state_after": "processed",
                                "error": "stopped before its 'archive' step: a stop was "
                                         "requested"})
    assert line == ("[FAIL] X: stopped before its 'archive' step: a stop was requested")
    failed = chosen_summary_line({"video": "X", "state_after": "failed", "error": "a step broke"})
    assert "retries back" in failed


def test_the_fixer_does_not_promise_a_recompute_nobody_started():
    assert "the pipeline recomputes them" not in _said("review/fix_segmentation_widget.py")


def test_a_stop_request_is_reported_as_a_stop(env):
    from mousereach.watcher.run_one import run_one_video
    mp4 = _ready(env)
    (env["tmp"] / "local" / "watcher_stop.flag").write_text("stop", encoding="ascii")
    # stop_flag_left is stood in by the fixture, so the run reaches the
    # orchestrator's own check.
    res = run_one_video(mp4)
    why = res.get("refused") or ""
    assert "stop" in why and "watcher_stop.flag" in why
    assert "paused" not in why and "drive" not in why


def test_a_pause_is_reported_with_its_reason(env, monkeypatch):
    from mousereach.watcher import orchestrator as orch_mod
    from mousereach.watcher.run_one import run_one_video

    def _paused(self):
        self._pause_reason = "a recording program is running"
        return True
    monkeypatch.setattr(orch_mod.ProcessingOrchestrator, "_is_paused", _paused)
    res = run_one_video(_ready(env))
    why = res.get("refused") or ""
    assert "paused" in why and "a recording program is running" in why
    assert "watcher_stop.flag" not in why


def test_nothing_blocking_records_nothing(env):
    from mousereach.config import WatcherConfig
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    orch = ProcessingOrchestrator(WatcherConfig.load(), env["db"]())
    assert orch._run_once_blocked("test") is False
    assert orch.run_once_block_says() is None


# ------------------------------------------ a video parked after an intake miss

def test_a_video_parked_because_its_files_were_missing_is_taken_in_once_they_are_there(env):
    """The watcher parks a posed video whose files were not all in the posed
    folder when intake looked ('unresolvable'). Its own scan puts it back
    once they are; the chosen run now asks that scan for such a row too,
    instead of only refusing."""
    from mousereach.watcher.db import INTAKE_MISS_REASON
    from mousereach.watcher.run_one import run_one_video
    posed = env["roots"]["DLC_STAGING"]
    mp4 = _video_folder(posed)
    db = env["db"]()
    db.register_video(video_id=V, source_path=str(mp4))
    db.force_state(V, "unresolvable", reason="test fixture",
                   error_message=f"{INTAKE_MISS_REASON}: no mp4")
    res = run_one_video(mp4)
    assert env["dispatched"] == ["intake", "pipeline", "archive"], res
    assert res.get("done") is True


def test_a_video_with_no_file_anywhere_says_what_to_do():
    from mousereach.watcher.run_one import state_refusal
    said = state_refusal({"video_id": "X", "state": "unresolvable", "error_message": "why"})
    assert "posed folder" in said and "run it here again" in said


# --------------------------------------------- a login with no settings or role

def _quiet_machine(monkeypatch):
    from mousereach.watcher import singleton, health
    monkeypatch.setattr(singleton, "acquire_watcher_lock", lambda *a, **k: object())
    monkeypatch.setattr(singleton, "release_watcher_lock", lambda h: None)
    monkeypatch.setattr(singleton, "stop_flag_left", lambda p: None)
    monkeypatch.setattr(health, "watcher_running", lambda: None)


def test_a_login_with_no_settings_file_is_sent_to_setup(login, monkeypatch, tmp_path):
    from mousereach.watcher.run_one import run_one_video
    _quiet_machine(monkeypatch)
    res = run_one_video(tmp_path / "elsewhere" / f"{V}.mp4")
    why = res.get("refused") or ""
    assert "Setup" in why and "mousereach-setup" in why
    assert "not the processing machine" not in why and "dlc_pc" not in why


def test_a_login_whose_settings_name_no_role_is_sent_to_setup(login, monkeypatch, tmp_path):
    from mousereach.watcher.run_one import run_one_video
    _quiet_machine(monkeypatch)
    login({"processing_root": str(login.root), "watcher": {"enabled": True}})
    res = run_one_video(tmp_path / "elsewhere" / f"{V}.mp4")
    why = res.get("refused") or ""
    assert "Setup" in why and "what this machine does" in why.lower()
    assert "dlc_pc" not in why


def test_a_graphics_card_pc_that_names_its_role_still_gets_the_role_refusal(login, monkeypatch,
                                                                         tmp_path):
    from mousereach.watcher.run_one import run_one_video
    _quiet_machine(monkeypatch)
    login({"processing_root": str(login.root), "watcher": {"mode": "dlc_pc"}})
    why = run_one_video(tmp_path / "elsewhere" / f"{V}.mp4").get("refused") or ""
    assert "runs only on the processing machine" in why

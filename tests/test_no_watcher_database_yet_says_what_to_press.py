"""No watcher database file yet: the question is settled BEFORE anything is
posed or cut, and every refusal says a step this machine's own user can take.

WHY: on a machine where nobody starts the automatic watcher, the watcher
database is made by the first whole pass ("Run the pipeline now"). Setup names
the file but never makes it. A person whose first try was "Run chosen
videos..." was refused with "Check the processing folder in mousereach-setup;
nothing was started" -- Setup could not help, and on a single machine the
video had already been posed (and a chosen recording already cut) by then.
Other tools answered the same missing file with "start the watcher" or "run it
on the machine whose watcher database holds it".

Three different reasons, three different answers (watcher/db_location.py):
  * this login cannot NAME its database        -> fix the settings (Setup);
  * named, but the file is not there yet       -> a run that holds the
    one-watcher lock makes it; anything else says "press 'Run the pipeline
    now' once";
  * the file is there but cannot be opened     -> a fault on this machine.

THE RULE FOR MAKING IT (changed on purpose; it used to be "never"): "Run chosen
videos" makes the database only at the one place every tool resolves
(resolve_watcher_db_path), only on a role that analyses, and only while the
run really holds the one-watcher lock. Never when the lock could not be taken,
never for a login that cannot name it. Video ids are invented.
"""
from pathlib import Path

import pytest

from test_run_all_steps_runs_the_watcher import env, _video_folder, V  # noqa: F401
from test_watcher_db_must_be_named import login  # noqa: F401


# ------------------------------------------------- the three reasons, told apart

def test_the_three_reasons_get_three_different_answers(login, monkeypatch):
    from mousereach.watcher import db_location as loc
    monkeypatch.setattr(loc, "machine_watcher_db_path", lambda: (None, None))

    # 1. cannot name it
    login({"processing_root": str(login.root), "watcher": {"mode": "processing_server"}})
    reason, says = loc.why_no_watcher_db()
    assert reason == loc.NO_DB_UNNAMED and "db_path" in says
    assert "Fix this login's MouseReach settings" in says and "Nothing was created" in says

    # 2. named, not there yet
    named = login.root / "watcher.db"
    login({"processing_root": str(login.root),
           "watcher": {"mode": "processing_server", "db_path": str(named)}})
    reason, says = loc.why_no_watcher_db()
    assert reason == loc.NO_DB_ABSENT
    assert "Run the pipeline now" in says and "mousereach-watch --once" in says
    for untrue in ("start the watcher", "Run 'mousereach-watch' first", "another machine",
                   "machine whose watcher database holds it", "mousereach-setup"):
        assert untrue not in says, untrue
    says.encode("ascii")
    assert not named.exists(), "asking must never make the file"

    # 3. there, but not a database
    named.write_bytes(b"this is not a database file at all" * 40)
    assert loc.why_no_watcher_db() == (None, None)      # the file is there
    db, reason, says = loc.open_watcher_db_or_say_why()
    assert db is None and reason == loc.NO_DB_UNREADABLE
    assert "fault on this machine" in says and "Run the pipeline now" not in says

    # and the older two-value form still answers, in the same words
    db, why = loc.open_watcher_db_if_present()
    assert db is None and why


def test_a_database_that_is_there_opens_as_before(login):
    from mousereach.watcher import db_location as loc
    from mousereach.watcher.db import WatcherDB
    named = login.root / "watcher.db"
    login({"processing_root": str(login.root),
           "watcher": {"mode": "processing_server", "db_path": str(named)}})
    WatcherDB(named)
    assert loc.why_no_watcher_db() == (None, None)
    db, reason, says = loc.open_watcher_db_or_say_why()
    assert db is not None and reason is None and says is None


# ------------------------------------------------------------ run chosen videos

def test_a_chosen_run_makes_the_database_when_it_holds_the_lock(env):
    """THE NEW RULE. Named in the settings, not there yet, lock held: made at
    the named place, and the posed video is taken in, analysed and filed --
    the first thing a new lab tries now works."""
    from mousereach.watcher.run_one import run_one_video
    named = env["tmp"] / "local" / "watcher.db"
    assert not named.exists()
    mp4 = _video_folder(env["roots"]["DLC_STAGING"])
    res = run_one_video(mp4)
    assert named.is_file()
    assert env["dispatched"] == ["intake", "pipeline", "archive"], res
    assert res.get("done") is True


def test_without_the_lock_no_database_is_made_and_the_refusal_names_the_button(env, monkeypatch):
    from mousereach.watcher import singleton
    from mousereach.watcher.run_one import run_one_video

    def _no_lock(*a, **k):
        raise singleton.LockUnavailable("no machine-wide lock on this system")
    monkeypatch.setattr(singleton, "acquire_watcher_lock", _no_lock)
    mp4 = _video_folder(env["roots"]["DLC_STAGING"])
    res = run_one_video(mp4)
    assert not (env["tmp"] / "local" / "watcher.db").exists()
    assert env["dispatched"] == [] and env["steps"] == []
    why = res.get("refused") or ""
    assert "Run the pipeline now" in why
    assert "mousereach-setup" not in why


def test_a_login_that_cannot_name_it_is_sent_to_setup_and_nothing_is_made(env, monkeypatch):
    from mousereach.config import WatcherConfig
    from mousereach.watcher import db_location as loc
    from mousereach.watcher.run_one import run_one_video
    cfg = WatcherConfig({"mode": "processing_server"})          # no db_path
    monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
    monkeypatch.setattr(loc, "machine_watcher_db_path", lambda: (None, None))
    mp4 = _video_folder(env["roots"]["DLC_STAGING"])
    res = run_one_video(mp4)
    why = res.get("refused") or ""
    assert "db_path" in why and "Fix this login's MouseReach settings" in why
    assert not (env["tmp"] / "local" / "watcher.db").exists()
    assert env["dispatched"] == []


def test_a_database_that_cannot_be_opened_is_called_a_fault_on_this_machine(env):
    from mousereach.watcher.run_one import run_one_video
    named = env["tmp"] / "local" / "watcher.db"
    named.write_bytes(b"this is not a database file at all" * 40)
    before = named.read_bytes()
    mp4 = _video_folder(env["roots"]["DLC_STAGING"])
    res = run_one_video(mp4)
    why = res.get("refused") or ""
    assert "fault on this machine" in why
    assert named.read_bytes() == before, "an unreadable file is never replaced"
    assert env["dispatched"] == []


# ----------------------------------------- single machine: before posing or cutting

def _single_machine(env, monkeypatch, with_lock):
    from mousereach.config import WatcherConfig
    from mousereach.watcher import run_one, singleton
    import mousereach.watcher.standalone as standalone
    cfg = WatcherConfig({"mode": "standalone",
                         "db_path": str(env["tmp"] / "local" / "watcher.db")})
    monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
    monkeypatch.setattr(standalone, "posing_db_path",
                        lambda: env["tmp"] / "local" / "watcher_posing.db")
    if not with_lock:
        def _no_lock(*a, **k):
            raise singleton.LockUnavailable("no machine-wide lock on this system")
        monkeypatch.setattr(singleton, "acquire_watcher_lock", _no_lock)
    posed = []
    monkeypatch.setattr(run_one, "_pose_on_this_machine",
                        lambda vid, cfg_, p: posed.append(vid) and None)
    built = []
    monkeypatch.setattr(run_one, "_posing_half", lambda cfg_: built.append(1) or (_ for _ in ()).throw(
        RuntimeError("the posing half must not be built while the database question is open")))
    return posed, built


def test_the_posing_half_does_not_run_while_the_database_question_is_open(env, monkeypatch):
    from mousereach.watcher.run_one import run_one_video
    posed, _built = _single_machine(env, monkeypatch, with_lock=False)
    res = run_one_video(env["tmp"] / "elsewhere" / f"{V}.mp4")
    assert posed == [], "the video was posed before the run knew it had no database"
    why = res.get("refused") or ""
    assert "Run the pipeline now" in why
    assert not (env["tmp"] / "local" / "watcher.db").exists()


def test_with_the_lock_the_database_is_made_before_the_posing_half_runs(env, monkeypatch):
    from mousereach.watcher import run_one
    posed, _built = _single_machine(env, monkeypatch, with_lock=True)
    seen = {}

    def _pose(vid, cfg_, p):
        seen["db_there_when_posing"] = (env["tmp"] / "local" / "watcher.db").is_file()
        return None
    monkeypatch.setattr(run_one, "_pose_on_this_machine", _pose)
    run_one.run_one_video(env["tmp"] / "elsewhere" / f"{V}.mp4")
    assert seen == {"db_there_when_posing": True}


def test_a_recording_is_not_cut_while_the_database_question_is_open(env, monkeypatch):
    from mousereach.config import Paths, WatcherConfig
    from mousereach.watcher import db_location as loc, run_one
    _posed, built = _single_machine(env, monkeypatch, with_lock=True)
    cfg = WatcherConfig({"mode": "standalone"})                 # cannot be named
    monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
    monkeypatch.setattr(loc, "machine_watcher_db_path", lambda: (None, None))
    monkeypatch.setattr(loc, "resolve_watcher_db_path", lambda: (_ for _ in ()).throw(
        loc.WatcherDbUnnamed("the settings name no watcher database (watcher.db_path)")))
    intake = env["tmp"] / "Unanalyzed" / "Multi-Animal"
    intake.mkdir(parents=True)
    rec = intake / "20200101_ABC0101,ABC0102_P1.mp4"
    rec.write_bytes(b"x")
    monkeypatch.setattr(Paths, "MULTI_ANIMAL_SOURCE", intake, raising=False)
    out = run_one.cut_recording(rec)
    assert built == [], "the posing half was built (and would have cut) first"
    assert "db_path" in (out["refused"] or "")


def test_the_words_never_say_nothing_was_started_after_the_posing_half_ran():
    from mousereach.watcher import run_one
    src = Path(run_one.__file__).read_text(encoding="utf-8")
    drive = src.split("def _drive(")[1].split("\ndef ")[0]
    assert "nothing was started" not in drive


# --------------------------------------------- the other tools use the same words

SITES = (
    ("dashboard/widget.py", "start the watcher on this machine once to create it"),
    ("watcher/route_cli.py", "start the watcher once so it creates its"),
    ("watcher/cli.py", "Run 'mousereach-watch' first"),
    ("watcher/cli.py", "Run 'mousereach-watch' "),
    ("watcher/repose_videos.py", "Run 'mousereach-watch' once on this"),
    ("pipeline/reprocess_to_current.py", "on the machine whose watcher database holds it"),
)


@pytest.mark.parametrize("rel, old", SITES)
def test_no_tool_answers_a_missing_database_with_a_daemon_or_another_machine(rel, old):
    import mousereach
    src = (Path(mousereach.__file__).parent / rel).read_text(encoding="utf-8")
    assert old not in src, f"{rel} still says: {old}"


@pytest.mark.parametrize("rel", sorted({
    "dashboard/widget.py", "watcher/route_cli.py", "watcher/cli.py",
    "watcher/repose_videos.py", "watcher/control_widget.py", "watcher/filing_time.py",
    "archive/migrate.py", "pipeline/reprocess_to_current.py", "review/staging.py",
    "watcher/run_one.py"}))
def test_each_tool_takes_its_words_from_the_one_helper(rel):
    import mousereach
    src = (Path(mousereach.__file__).parent / rel).read_text(encoding="utf-8")
    assert any(name in src for name in (
        "no_watcher_db_remedy", "no_watcher_db_says", "open_watcher_db_or_say_why",
        "why_no_watcher_db")), rel

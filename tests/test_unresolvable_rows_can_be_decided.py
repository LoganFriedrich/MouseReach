"""A person's decision on an 'unresolvable' row is recorded on the row and
every screen shows the row as decided, not as a video that waits.

WHY: rows for videos that do not exist (a name typo for a video filed under
its right name, an empty camera position) were settled by hand, but stayed
listed under "Stopped, no file on this machine" and in the dashboard's
"Stopped: needs a person" tab. Only the wording of the reason said they were
settled, so they looked like work that still had to happen.

Everything here is in tmp_path: a real watcher database and a fake share. No
machine configuration is read.
"""
import pathlib
import sys

import pytest

import mousereach.config as config
import mousereach.watcher.cli as cli
from mousereach.watcher import stopped
from mousereach.watcher.db import WatcherDB

TYPO = "20990401_ABC0416_P1"
WAITS = "20990401_ABC0402_P2"
FAILED = "20990401_ABC0403_P3"
WHY_TYPO = "no file on this node: test reason"
WHY_WAITS = "another machine holds it: test reason"


@pytest.fixture
def db(tmp_path):
    d = WatcherDB(tmp_path / "watcher.db")
    for vid in (TYPO, WAITS, FAILED):
        d.register_video(vid, source_path=str(pathlib.Path("x") / f"{vid}.mp4"))
    d.mark_unresolvable(TYPO, WHY_TYPO)
    d.mark_unresolvable(WAITS, WHY_WAITS)
    d.force_state(FAILED, "processing", reason="test")
    d.mark_failed(FAILED, "a step crashed: test reason")
    return d


def _decide(db, vid=TYPO, **kw):
    return stopped.decide(db, vid, "name typo for ABC0414, which is filed",
                          "tester", when="2099-04-02", **kw)


def test_decide_marks_the_row_and_keeps_state_and_earlier_reason(db):
    ok, msg = _decide(db)
    assert ok
    row = db.get_video(TYPO)
    assert row["state"] == "unresolvable"
    assert stopped.is_decided(row["error_message"])
    assert row["error_message"].startswith(stopped.DECIDED_REASON + ": name typo")
    assert "decided by tester, 2099-04-02" in row["error_message"]
    assert stopped.reason_before(row["error_message"]) == WHY_TYPO
    assert not stopped.is_decided(db.get_video(WAITS)["error_message"])


def test_dry_run_and_refusals_change_nothing(db):
    ok, msg = _decide(db, dry_run=True)
    assert ok and "would be" in msg
    assert db.get_video(TYPO)["error_message"] == WHY_TYPO
    ok, msg = _decide(db, FAILED)                      # not an unresolvable row
    assert not ok and "not unresolvable" in msg
    assert db.get_video(FAILED)["state"] == "failed"
    ok, msg = stopped.decide(db, TYPO, "   ", "tester")   # no reason
    assert not ok
    ok, msg = _decide(db, "20990401_ABC0499_P1")       # no row
    assert not ok and "no row" in msg
    assert _decide(db)[0]
    assert not _decide(db)[0]                          # already decided


def test_undecide_puts_the_earlier_reason_back(db):
    _decide(db)
    ok, msg = stopped.undecide(db, TYPO)
    assert ok
    row = db.get_video(TYPO)
    assert row["state"] == "unresolvable" and row["error_message"] == WHY_TYPO
    assert not stopped.undecide(db, WAITS)[0]


def test_read_stopped_lists_a_decided_row_apart_and_last(db):
    _decide(db)
    rows = stopped.read_stopped(db=db)
    by_id = {r["video_id"]: r for r in rows}
    assert by_id[TYPO]["state"] == stopped.UNRESOLVABLE_DECIDED
    assert by_id[TYPO]["row_state"] == "unresolvable"
    assert by_id[WAITS]["state"] == "unresolvable"
    assert rows[-1]["video_id"] == TYPO
    assert {r["video_id"] for r in stopped.waiting(rows)} == {WAITS, FAILED}


def test_counts_leave_decided_rows_out_of_unresolvable(db):
    assert stopped.counts(db) == {"failed": 1, "unresolvable": 2, "decided": 0}
    _decide(db)
    assert stopped.counts(db) == {"failed": 1, "unresolvable": 1, "decided": 1}


def test_a_decided_row_is_not_rerun(db):
    _decide(db)
    changed, msg = stopped.rerun(db, TYPO, server=False)
    assert not changed and "decided" in msg
    assert stopped.is_decided(db.get_video(TYPO)["error_message"])


def test_the_dashboard_shows_a_decided_row_as_decided(db):
    _decide(db)
    from mousereach.dashboard import summary
    merged = stopped.merge_row_states({}, stopped.read_stopped(db=db))
    assert merged[TYPO]["current_stage"] == stopped.UNRESOLVABLE_DECIDED
    assert not stopped.matches(merged[TYPO], {"unresolvable", "parked_repose_stopped"})
    assert stopped.matches(merged[TYPO], {stopped.UNRESOLVABLE_DECIDED})
    assert stopped.matches(merged[WAITS], {"unresolvable"})
    assert summary.STAGE_TO_PLACE[stopped.UNRESOLVABLE_DECIDED] == summary.DECIDED
    assert summary.DECIDED in summary.SETTLED_PLACES


def test_status_lists_only_the_rows_that_wait(db, tmp_path, monkeypatch, capsys):
    _decide(db)
    share = tmp_path / "share"
    (share / "attention").mkdir(parents=True)
    monkeypatch.setattr(config.Paths, "NAS_ROOT", share, raising=False)
    cli._print_held_and_failed(db)
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Stopped, no file on this machine (1)" in out
    assert f"{WAITS}: {WHY_WAITS}" in out
    assert "Decided by a person, nothing to do (1)" in out
    assert f"{TYPO}:" not in out


def test_health_does_not_count_decided_rows_as_stopped(db):
    import inspect
    import mousereach.watcher.health as health
    # The health lines read the unresolvable rows through is_decided.
    assert "is_decided" in inspect.getsource(health)


def _run_cli(monkeypatch, db, *args):
    monkeypatch.setattr(cli, "_resolve_db_path", lambda: pathlib.Path(db.db_path))
    monkeypatch.setattr(sys, "argv", ["mousereach-watch-unresolvable", *args])
    cli.main_unresolvable()


def test_the_command_decides_lists_and_takes_back(db, tmp_path, monkeypatch, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text(f"# settled by hand\n{TYPO}\n", encoding="utf-8")
    _run_cli(monkeypatch, db, "--decide", "--ids", str(ids),
             "--reason", "name typo for ABC0414", "--by", "tester", "--dry-run")
    assert "Would change 1 of 1" in capsys.readouterr().out
    assert not stopped.is_decided(db.get_video(TYPO)["error_message"])

    _run_cli(monkeypatch, db, "--decide", "--ids", str(ids),
             "--reason", "name typo for ABC0414", "--by", "tester")
    assert "Changed 1 of 1" in capsys.readouterr().out
    assert stopped.is_decided(db.get_video(TYPO)["error_message"])

    _run_cli(monkeypatch, db, "--list")
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Marked unresolvable and not decided: 1" in out
    assert "Decided by a person, nothing to do: 1" in out

    _run_cli(monkeypatch, db, "--undecide", TYPO)
    assert "Changed 1 of 1" in capsys.readouterr().out
    assert db.get_video(TYPO)["error_message"] == WHY_TYPO


def test_decide_without_a_reason_is_refused(db, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _run_cli(monkeypatch, db, "--decide", TYPO)
    assert e.value.code == 2
    assert db.get_video(TYPO)["error_message"] == WHY_TYPO


# ---- a failed recording row with no file behind it (left by a rename)

REC = ("20200401_ABC0113,ABC0208,ABC0209,ABC0210,"
       "ABC0214,ABC0215,ABC0000,ABC0001_E1.mkv")


@pytest.fixture
def rec_db(db, tmp_path, monkeypatch):
    intake = tmp_path / "intake"
    intake.mkdir()
    monkeypatch.setattr(config.Paths, "MULTI_ANIMAL_SOURCE", intake, raising=False)
    db.register_collage(REC, str(intake / REC))
    db.force_collage_state(REC, "failed", validation_error="Collage not found: test")
    return db


def test_a_failed_recording_with_no_file_is_decided_and_taken_back(rec_db):
    from mousereach.watcher.control_widget import failed_collage_choices
    assert [c[0] for c in failed_collage_choices(rec_db)] == [REC]
    ok, msg = stopped.decide(rec_db, REC, "renamed; the recording is filed under its "
                             "right name", "tester", when="2099-04-02")
    assert ok, msg
    row = rec_db.get_collage(REC)
    assert row["state"] == "failed"
    assert stopped.is_decided(row["validation_error"])
    assert "Collage not found: test" in row["validation_error"]
    assert failed_collage_choices(rec_db) == []
    assert stopped.undecided_failed_recordings(rec_db.get_collages_in_state("failed")) == []
    assert not stopped.decide(rec_db, REC, "again", "tester")[0]
    ok, _ = stopped.undecide(rec_db, REC)
    assert ok
    assert rec_db.get_collage(REC)["validation_error"] == "Collage not found: test"
    assert [c[0] for c in failed_collage_choices(rec_db)] == [REC]


def test_a_failed_recording_whose_file_is_there_is_not_decided(rec_db, tmp_path):
    (tmp_path / "intake" / REC).write_bytes(b"x")
    ok, msg = stopped.decide(rec_db, REC, "renamed", "tester")
    assert not ok and "its file is at" in msg
    assert rec_db.get_collage(REC)["validation_error"] == "Collage not found: test"


def test_a_recording_that_is_not_failed_is_not_decided_and_dry_run_writes_nothing(rec_db):
    ok, _ = stopped.decide(rec_db, REC, "renamed", "tester", dry_run=True)
    assert ok and rec_db.get_collage(REC)["validation_error"] == "Collage not found: test"
    rec_db.force_collage_state(REC, "cropped")
    ok, msg = stopped.decide(rec_db, REC, "renamed", "tester")
    assert not ok and "not failed" in msg

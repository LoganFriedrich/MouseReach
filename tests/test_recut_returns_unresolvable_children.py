"""mousereach-watch-unresolvable --recut sends a recording to the cut step
again so that its unresolvable children are cut and posed.

WHY: when a recording is cut again, a child whose row is 'unresolvable' is
skipped as "already processed". Children parked while their tray type was not
processed stayed parked after the pipeline began to process it, and no
command took them back: the recording's row was 'cropped', so nothing cut it
again either.

Everything here is in tmp_path: a real watcher database, a fake recording
file, and stand-ins for the two questions asked of the share (is the child
filed or held; does a machine hold it for pose) and for the shared claim.
"""
import inspect
import sys

import pytest

import mousereach.watcher.cli as cli
import mousereach.watcher.locate as locate
from mousereach.watcher import single_claim, stopped
from mousereach.watcher.db import WatcherDB

REC = ("20200401_ABC0101,ABC0102,ABC0103,ABC0104,"
       "ABC0105,ABC0106,ABC0000,ABC0000_F1.mkv")
KIDS = ["20200401_ABC010%d_F1" % i for i in range(1, 7)]
PARKED, DECIDED, FILED, CLAIMED, RUNNING, NO_ROW = KIDS
ME = "THIS-PC"


@pytest.fixture
def db(tmp_path, monkeypatch):
    rec = tmp_path / REC
    rec.write_bytes(b"x")
    d = WatcherDB(tmp_path / "watcher.db")
    d.register_collage(REC, str(rec))
    d.force_collage_state(REC, "cropped")
    for vid in (PARKED, DECIDED, FILED, CLAIMED, RUNNING):
        d.register_video(vid, source_path=str(tmp_path / f"{vid}.mp4"), collage_id=REC)
    for vid in (PARKED, DECIDED, FILED, CLAIMED):
        d.mark_unresolvable(vid, "retired: parked: Unsupported_Tray_Type")
    stopped.decide(d, DECIDED, "empty camera position", "tester")
    d.force_state(RUNNING, "dlc_running", reason="test")
    monkeypatch.setattr(
        locate, "held_or_filed_on_share",
        lambda vid: ("archived", "already filed") if vid == FILED else None)
    monkeypatch.setattr(single_claim, "inflight_ids", lambda: {CLAIMED: "OTHER-PC"})
    return d


def _recut(db, name=REC, claim=None, **kw):
    return stopped.recut_recording(db, name, hostname=ME,
                                   claim_reader=lambda f: claim, **kw)


def _states(db):
    return {v: (db.get_video(v) or {}).get("state") for v in KIDS}


def test_only_the_parked_child_is_returned_and_the_recording_is_cut_again(db):
    ok, lines = _recut(db, claim={"hostname": ME, "state": "cropped"})
    assert ok, lines
    assert db.get_collage(REC)["state"] == "stable"
    assert _states(db) == {PARKED: stopped.RECUT_CHILD_STATE,
                           DECIDED: "unresolvable", FILED: "unresolvable",
                           CLAIMED: "unresolvable", RUNNING: "dlc_running",
                           NO_ROW: None}
    assert not (db.get_video(PARKED).get("error_message") or "")
    text = "\n".join(lines)
    assert "1 child video(s) returned" in text
    assert "decided by a person" in text and "OTHER-PC holds it" in text


def test_the_cut_step_takes_a_returned_child():
    # The state a child is returned to must be one the cut step re-drives
    # and one the singles intake does not fetch.
    from mousereach.watcher import orchestrator
    src = inspect.getsource(orchestrator)
    assert "prior_state not in ('discovered', 'validated', 'failed')" in src
    assert stopped.RECUT_CHILD_STATE == "discovered"


def test_dry_run_changes_nothing(db):
    before = _states(db)
    ok, lines = _recut(db, dry_run=True)
    assert ok and "would be cut again" in lines[0]
    assert _states(db) == before
    assert db.get_collage(REC)["state"] == "cropped"


def test_refused_when_another_machine_holds_the_claim(db):
    ok, lines = _recut(db, claim={"hostname": "OTHER-PC", "state": "cropped"})
    assert not ok and "run this command on OTHER-PC" in lines[0]
    assert db.get_collage(REC)["state"] == "cropped"
    assert db.get_video(PARKED)["state"] == "unresolvable"


def test_refused_when_the_claim_cannot_be_read(db):
    def boom(_):
        raise OSError("share away")
    ok, lines = stopped.recut_recording(db, REC, hostname=ME, claim_reader=boom)
    assert not ok and "could not be read" in lines[0]
    assert db.get_video(PARKED)["state"] == "unresolvable"


@pytest.mark.parametrize("state", ["failed", "recording_issue", "cropping"])
def test_refused_for_a_recording_that_is_not_cut_or_waiting(db, state):
    db.force_collage_state(REC, state)
    ok, lines = _recut(db)
    assert not ok and "REFUSED" in lines[0]
    assert db.get_collage(REC)["state"] == state
    assert db.get_video(PARKED)["state"] == "unresolvable"


def test_refused_when_unknown_misnamed_or_gone(db, tmp_path):
    assert not _recut(db, name="20200401_nothing_F1.mkv")[0]
    bad = "20200401_ABC0101_not sure .mkv"
    db.register_collage(bad, str(tmp_path / REC))
    db.force_collage_state(bad, "cropped")
    ok, lines = _recut(db, name=bad)
    assert not ok and "not a recording name" in lines[0]
    (tmp_path / REC).unlink()
    ok, lines = _recut(db)
    assert not ok and "is not at" in lines[0]
    assert db.get_video(PARKED)["state"] == "unresolvable"


def test_nothing_to_do_when_no_child_waits(db):
    stopped.decide(db, PARKED, "empty camera position", "tester")
    ok, lines = _recut(db)
    assert not ok and "nothing to do" in lines[0]
    assert db.get_collage(REC)["state"] == "cropped"


def test_the_command_runs_it_and_list_shows_every_row(db, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_resolve_db_path", lambda: tmp_path / "watcher.db")
    monkeypatch.setattr(stopped, "_shared_claim", lambda f: None)
    ids = tmp_path / "recs.txt"
    ids.write_text(REC + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--recut", "--ids", str(ids), "--dry-run"])
    cli.main_unresolvable()
    out = capsys.readouterr().out
    assert "Would cut again: 1 of 1 recording(s)." in out and "DRY RUN" in out
    assert db.get_video(PARKED)["state"] == "unresolvable"

    monkeypatch.setattr(sys, "argv", ["x", "--recut", REC])
    cli.main_unresolvable()
    assert "Sent to the cut step again: 1 of 1" in capsys.readouterr().out
    assert db.get_video(PARKED)["state"] == stopped.RECUT_CHILD_STATE

    for i in range(60):
        vid = "20200402_ABC02%02d_P1" % i
        db.register_video(vid, source_path=str(tmp_path / f"{vid}.mp4"))
        db.mark_unresolvable(vid, "no file here: test")
    monkeypatch.setattr(sys, "argv", ["x", "--list"])
    cli.main_unresolvable()
    out = capsys.readouterr().out
    assert "20200402_ABC0259_P1" in out and "more" not in out.split("Pathless")[0]

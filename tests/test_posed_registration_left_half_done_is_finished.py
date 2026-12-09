"""A posed video whose registration stopped half-way is registered again.

WHY: the posed-folder scan registers a newly posed video in two writes (the
row, then the move to 'dlc_complete'). If the second failed, or the watcher
stopped between them, the row sat at 'discovered' and every later scan skipped
it as already known: nothing picked the video up (state.discover_dlc_staged).

tmp_path only; ids are invented.
"""
from types import SimpleNamespace

import pytest

from mousereach.watcher import repose
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.state import WatcherStateManager

VID = "20240101_ABC9907_P1"
POSE = f"{VID}DLC_resnet50_TestOct1shuffle1_1000.h5"


@pytest.fixture
def scan(tmp_path, monkeypatch):
    from mousereach.config import Paths
    posed = tmp_path / "Posed"
    posed.mkdir()
    monkeypatch.setattr(Paths, "DLC_STAGING", posed, raising=False)
    monkeypatch.setattr(repose, "declared_scorer", lambda: "")
    monkeypatch.setattr(WatcherStateManager, "_held_or_filed_instead",
                        lambda self, *a: False)
    (posed / f"{VID}.mp4").write_bytes(b"v")
    (posed / POSE).write_bytes(b"p")
    db = WatcherDB(db_path=tmp_path / "w.db")
    state = WatcherStateManager(db, SimpleNamespace(stability_wait_seconds=0))
    return SimpleNamespace(db=db, state=state, posed=posed)


def test_a_registration_whose_second_write_failed_is_finished_next_scan(scan, monkeypatch):
    real = scan.db.force_state

    def _fails(*a, **k):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(scan.db, "force_state", _fails)
    with pytest.raises(RuntimeError):
        scan.state.discover_dlc_staged(scan.posed)
    assert scan.db.get_video(VID)["state"] == "discovered"      # left half-way

    monkeypatch.setattr(scan.db, "force_state", real)
    assert scan.state.discover_dlc_staged(scan.posed) == [VID]
    row = scan.db.get_video(VID)
    assert row["state"] == "dlc_complete"
    assert row["dlc_output_path"] == str(scan.posed / POSE)


def test_a_registered_video_is_not_registered_twice(scan):
    assert scan.state.discover_dlc_staged(scan.posed) == [VID]
    assert scan.state.discover_dlc_staged(scan.posed) == []
    assert scan.db.get_video(VID)["state"] == "dlc_complete"


def test_a_row_in_another_state_is_left_alone(scan):
    scan.db.register_video(VID, str(scan.posed / f"{VID}.mp4"))
    scan.db.force_state(VID, "triage", reason="test")
    assert scan.state.discover_dlc_staged(scan.posed) == []
    assert scan.db.get_video(VID)["state"] == "triage"

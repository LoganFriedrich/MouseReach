"""Routine events are not logged as warnings, and output sent to a file
carries only warnings and errors.

WHY: most of the watcher's warnings were the normal registration of a newly
posed video, and the same cleared-but-not-re-segmented videos named again after
every start; the few real faults (a locked shared database) were buried. And
with its output appended to a file nothing in the watcher can rotate, that
file became a second, never-trimmed copy of watcher.log (db.force_state
log_level, cli.setup_logging).

tmp_path only; ids are invented.
"""
import io
import logging
import sys
from types import SimpleNamespace

import pytest

from mousereach.watcher import repose
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.state import WatcherStateManager

VID = "20240101_ABC9906_P1"


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_registering_a_posed_video_is_not_a_warning(tmp_path, monkeypatch, caplog):
    from mousereach.config import Paths
    posed = tmp_path / "Posed"
    posed.mkdir()
    monkeypatch.setattr(Paths, "DLC_STAGING", posed, raising=False)
    monkeypatch.setattr(repose, "declared_scorer", lambda: "")
    monkeypatch.setattr(WatcherStateManager, "_held_or_filed_instead",
                        lambda self, *a: False)
    (posed / f"{VID}.mp4").write_bytes(b"v")
    (posed / f"{VID}DLC_resnet50_TestOct1shuffle1_1000.h5").write_bytes(b"p")
    db = WatcherDB(db_path=tmp_path / "w.db")
    state = WatcherStateManager(db, SimpleNamespace(stability_wait_seconds=0))
    caplog.set_level(logging.DEBUG)
    assert state.discover_dlc_staged(posed) == [VID]
    assert db.get_video(VID)["state"] == "dlc_complete"
    assert not _warnings(caplog)
    # The bypass is still written down, at INFO.
    assert any("force_state" in r.getMessage() and r.levelno == logging.INFO
               for r in caplog.records)


def test_any_other_force_state_is_still_a_warning(tmp_path, caplog):
    db = WatcherDB(db_path=tmp_path / "w.db")
    db.register_video(VID, "x")
    caplog.set_level(logging.DEBUG)
    db.force_state(VID, "processing", reason="test")
    assert any("force_state" in r.getMessage() for r in _warnings(caplog))


class _Out(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.fixture
def fresh_root_logger():
    root = logging.getLogger()
    before = list(root.handlers), root.level
    yield root
    for h in list(root.handlers):
        if h not in before[0]:
            root.removeHandler(h)
            h.close()
    root.setLevel(before[1])


@pytest.mark.parametrize("tty, expected", [(True, logging.INFO), (False, logging.WARNING)])
def test_output_to_a_file_carries_warnings_and_errors_only(
        tmp_path, monkeypatch, fresh_root_logger, tty, expected):
    import mousereach.watcher.cli as cli
    out = _Out(tty)
    monkeypatch.setattr(sys, "stdout", out)
    log_file = cli.setup_logging(tmp_path / "logs")
    console = [h for h in fresh_root_logger.handlers
               if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is out]
    assert len(console) == 1 and console[0].level == expected
    logging.getLogger("mousereach.test").info("an ordinary line")
    for h in fresh_root_logger.handlers:
        h.flush()
    assert ("an ordinary line" in out.getvalue()) == tty
    assert "an ordinary line" in log_file.read_text(encoding="utf-8")   # the full record
    if not tty:
        assert str(log_file) in out.getvalue()                          # says where it is
    out.getvalue().encode("ascii")


def test_quiet_output_to_a_file_stays_errors_only(
        tmp_path, monkeypatch, fresh_root_logger):
    import mousereach.watcher.cli as cli
    out = _Out(False)
    monkeypatch.setattr(sys, "stdout", out)
    cli.setup_logging(tmp_path / "logs", quiet=True)
    console = [h for h in fresh_root_logger.handlers
               if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is out]
    assert console[0].level == logging.ERROR          # quiet stays quieter than WARNING

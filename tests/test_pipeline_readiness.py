"""A machine missing an input of pipeline work takes no pipeline work, says so
once, lists it for a person, and goes on posing (watcher/readiness.py).

Built under tmp_path; no real folder or database.
"""
import logging
import sys

import pytest

from mousereach import added_steps
from mousereach.config import Paths, WatcherConfig
from mousereach.watcher import attention, readiness
from mousereach.watcher import orchestrator as o


@pytest.fixture
def machine(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    monkeypatch.setattr(Paths, "NAS_ROOT", nas, raising=False)
    monkeypatch.setattr(added_steps, "settings", lambda: {})
    cfg = WatcherConfig({"mode": "processing_server", "db_path": str(tmp_path / "w.db")})
    return cfg, nas, tmp_path


def _chain_settings(tmp_path):
    return {"chain_dir": str(tmp_path / "no_chain"), "python": [sys.executable],
            "run_root": str(tmp_path / "runs")}


def _processing(cfg):
    orch = object.__new__(o.ProcessingOrchestrator)
    orch.config = cfg
    orch.hostname = "HOST"
    return orch


def test_a_machine_without_added_steps_settings_is_ready(machine):
    cfg, nas, _ = machine
    assert readiness.reason_of(readiness.check(cfg)) is None
    assert _processing(cfg)._is_paused() is False


def test_missing_chain_is_listed_and_stops_pipeline_work_once(machine, monkeypatch, caplog):
    cfg, nas, tmp_path = machine
    monkeypatch.setattr(added_steps, "settings", lambda: _chain_settings(tmp_path))
    orch = _processing(cfg)
    caplog.set_level(logging.INFO)
    assert orch._is_paused() is True
    assert orch._is_paused() is True
    said = [r for r in caplog.records if "Watcher PAUSED" in r.getMessage()]
    assert len(said) == 1 and "frozen chain" in said[0].getMessage()
    assert orch._run_once_blocked("test") is True
    assert "--ready" in orch.run_once_block_says()
    items = attention.read_items(nas)
    assert [i["kind"] for i in items] == ["not_ready"] and items[0]["needs_person"]


def test_the_posing_half_is_not_asked(machine, monkeypatch):
    cfg, nas, tmp_path = machine
    monkeypatch.setattr(added_steps, "settings", lambda: _chain_settings(tmp_path))
    pose = object.__new__(o.DLCOrchestrator)
    pose.config = cfg
    assert pose._is_paused() is False


def test_work_starts_again_and_the_list_empties_once_it_is_there(machine):
    cfg, nas, _ = machine
    present = [False]
    now = [0.0]
    gate = readiness.ReadinessGate(
        cfg, "HOST", clock=lambda: now[0],
        checker=lambda c: [readiness._item("the input", present[0])])
    assert "the input" in gate.reason()
    assert attention.read_items(nas)
    present[0] = True
    assert gate.reason()                       # the answer is kept for a while
    now[0] += readiness.RECHECK_S + 1
    assert gate.reason() is None
    assert attention.read_items(nas) == []


def test_missing_programs_and_folders_are_named(machine, monkeypatch):
    cfg, _, tmp_path = machine
    settings = _chain_settings(tmp_path)
    settings["python"] = [str(tmp_path / "Set-Cores.cmd"), "--run", "--", sys.executable]
    monkeypatch.setattr(added_steps, "settings", lambda: settings)
    gone = {i["name"]: i["detail"] for i in readiness.missing(readiness.check(cfg))}
    assert "Set-Cores.cmd" in gone["added steps: program that starts the chain"]
    assert "added steps: working folder" not in gone


def test_the_ready_command_exits_1_when_something_is_missing(machine, monkeypatch, capsys):
    cfg, _, tmp_path = machine
    from mousereach.watcher import cli
    monkeypatch.setattr(added_steps, "settings", lambda: _chain_settings(tmp_path))
    monkeypatch.setattr(sys, "argv", ["mousereach-watch-status", "--ready"])
    with pytest.raises(SystemExit) as stop:
        cli.main_status()
    assert stop.value.code == 1
    assert "[MISSING] added steps: frozen chain" in capsys.readouterr().out

"""Only one machine of a lab runs the version scan: the processing server if
the lab has one. A single machine (standalone, or a pose PC that also
processes) scans only when it has no server beside it; a second scan would
publish re-pose requests beside the server's.

Built under tmp_path with invented names; no real settings file is read.
"""
import json
from types import SimpleNamespace

import pytest

import mousereach.config as config
from mousereach.setup import wizard
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.orchestrator import DLCOrchestrator, ProcessingOrchestrator
from mousereach.watcher.standalone import StandaloneOrchestrator

SERVER = {"name": "Server", "match": {"hostname": "node-server"},
          "defaults": {"watcher": {"mode": "processing_server"}}}
GPU = {"name": "GPU PC", "match": {"hostname": "node-gpu"},
       "defaults": {"watcher": {"mode": "dlc_pc"}}}
TEMPLATE_SERVER = dict(SERVER, match={"hostname": "<the server's hostname>"})


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Lab profiles live only under tmp_path; returns a writer for them."""
    nas = tmp_path / "nas"
    nas.mkdir()
    path = nas / "lab_profiles.json"
    monkeypatch.setattr(wizard, "lab_profiles_candidates", lambda: [])
    monkeypatch.setattr(config, "_load_config", lambda: {"nas_root": str(nas)})
    monkeypatch.setattr(config.Paths, "NAS_ROOT", nas)
    monkeypatch.setattr(config.Paths, "DLC_STAGING", nas / "Posed")
    monkeypatch.setattr(config.Paths, "PROCESSING", tmp_path / "local" / "Processing")
    monkeypatch.setattr(config, "require_processing_root", lambda: tmp_path / "local")
    monkeypatch.setattr("socket.gethostname", lambda: "node-gpu")
    monkeypatch.setattr("mousereach.watcher.orchestrator.require_processing_root",
                        lambda: tmp_path / "local")

    def write(*profiles):
        path.write_text(json.dumps({"profiles": list(profiles)}), encoding="utf-8")
    return write


def _pose_pc(tmp_path, also_process):
    cfg = config.WatcherConfig({"mode": "dlc_pc", "also_process": also_process})
    return DLCOrchestrator(cfg, WatcherDB(tmp_path / "watcher.db"))


def _scan(node):
    """Run one version scan with a stand-in scanner; returns what it did."""
    did = []
    node._reprocess_scanner = SimpleNamespace(
        scan=lambda **k: did.append("scanned") or {})
    node._publish_repose_requests = lambda: did.append("published")
    node._maybe_review_reprocess_scan(force=True)
    return did


def test_with_a_processing_server_the_pose_pc_neither_scans_nor_asks(tmp_path, lab):
    lab(GPU, SERVER)
    node = _pose_pc(tmp_path, True)
    assert node.handles_reprocessing is False
    assert _scan(node) == []


@pytest.mark.parametrize("profiles", [None, (GPU,), (GPU, TEMPLATE_SERVER)])
def test_without_a_processing_server_the_scan_runs_as_before(tmp_path, lab, profiles):
    if profiles is not None:
        lab(*profiles)
    node = _pose_pc(tmp_path, True)
    assert node.handles_reprocessing is True
    assert _scan(node) == ["scanned", "published"]


def test_a_pose_pc_that_only_poses_never_scans(tmp_path, lab):
    lab(GPU)
    assert _pose_pc(tmp_path, False).handles_reprocessing is False


def _processing(tmp_path, **settings):
    cfg = config.WatcherConfig(dict({"mode": "processing_server"}, **settings))
    return ProcessingOrchestrator(cfg, WatcherDB(tmp_path / "processing.db"))


def _standalone(tmp_path, **settings):
    cfg = config.WatcherConfig(dict({"mode": "standalone"}, **settings))
    return StandaloneOrchestrator(
        cfg, WatcherDB(tmp_path / "processing.db"),
        posing_db=WatcherDB(tmp_path / "posing.db"))


@pytest.mark.parametrize("host", ["node-server", "a-name-the-file-lacks"])
def test_the_processing_server_still_scans(tmp_path, lab, monkeypatch, host):
    lab(GPU, SERVER)
    monkeypatch.setattr("socket.gethostname", lambda: host)
    assert _scan(_processing(tmp_path)) == ["scanned", "published"]


def test_a_gpu_pc_run_as_a_second_processing_machine_does_not_scan(tmp_path, lab):
    lab(GPU, SERVER)
    assert _scan(_processing(tmp_path)) == []


def test_a_single_machine_beside_a_server_neither_scans_nor_asks(tmp_path, lab):
    lab(GPU, SERVER)
    node = _standalone(tmp_path)
    assert _scan(node.processing) == []
    assert _scan(node.posing) == []


@pytest.mark.parametrize("profiles", [None, (GPU,), (GPU, TEMPLATE_SERVER)])
def test_a_single_machine_that_is_the_only_one_scans(tmp_path, lab, profiles):
    if profiles is not None:
        lab(*profiles)
    node = _standalone(tmp_path)
    assert _scan(node.processing) == ["scanned", "published"]
    assert _scan(node.posing) == []


@pytest.mark.parametrize("server_named, setting", [(True, True), (False, False)])
def test_the_setting_overrides_the_profiles(tmp_path, lab, server_named, setting):
    lab(*((GPU, SERVER) if server_named else (GPU,)))
    node = _standalone(tmp_path, handles_reprocessing=setting)
    assert node.processing.handles_reprocessing is setting

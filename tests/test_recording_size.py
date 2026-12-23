"""Recording size: a recording of the wrong frame size is never cut, and the
recording program's size settings are checked.

Everything lives under tmp_path with config.Paths pointed at it; the frame
size is injected except in the tests that write a real (tiny) video. All ids
are invented.
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import mousereach.watcher.orchestrator as orch
from mousereach.config import WatcherConfig
from mousereach.watcher import attention
from mousereach.watcher import record_notice
from mousereach.watcher import recording_size as rs

# The same watcher stand-in and fake crop as the other GPU-node tests.
from test_gpu_node_guards_orchestrator import (  # noqa: F401
    COLLAGE, HOST, _fake_crop, _stable_collage, env)

pytestmark = pytest.mark.real_recording_size

REAL_OBS_CONFIG_DIR = rs.obs_config_dir         # before conftest's stand-in

REASON = ("wrong recording size: 1120x1020, expected 1920x1080 -- the recording "
          "program's canvas/output size is wrong. Not cut.")


def _size(monkeypatch, value):
    monkeypatch.setattr(rs, "read_frame_size", lambda path: value)


def _items(env, kind=rs.KIND):
    return [i for i in attention.read_items(env.nas_root) if i.get("kind") == kind]


# ------------------------------------------------------------- the intake

def test_a_recording_of_the_right_size_is_cut(env, monkeypatch):
    _size(monkeypatch, (1920, 1080))
    calls = _fake_crop(monkeypatch)
    assert env.o._process_collage(_stable_collage(env)) is True
    assert calls == [COLLAGE]
    assert env.db.get_collage(COLLAGE)["state"] == "cropped"
    assert _items(env) == []


def test_a_wrong_size_is_not_cut_not_moved_and_listed(env, monkeypatch, caplog):
    _size(monkeypatch, (1120, 1020))
    calls = _fake_crop(monkeypatch)
    work = _stable_collage(env)
    with caplog.at_level(logging.WARNING):
        assert env.o._process_collage(work) is True

    assert calls == []
    assert (env.multi_animal_source / COLLAGE).read_bytes() == b"collage"
    assert not list(env.o.working_dir.iterdir())
    assert not list(env.dlc_queue.iterdir())
    row = env.db.get_collage(COLLAGE)
    assert row["state"] == "failed"
    assert row["validation_error"].startswith(REASON + " Not brought to size: ")
    assert env.o.coordinator.released == [(COLLAGE, HOST)]
    assert REASON in caplog.text
    item, = _items(env)
    assert item["needs_person"] is True
    assert (item["collage"], item["size"], item["expected"]) == (
        COLLAGE, "1120x1020", "1920x1080")
    assert REASON in item["says"]


def test_a_retry_reads_the_size_again_and_does_not_cut(env, monkeypatch):
    _size(monkeypatch, (1120, 1020))
    calls = _fake_crop(monkeypatch)
    env.o._process_collage(_stable_collage(env))
    first, = _items(env)
    env.db.update_collage_state(COLLAGE, "validated", retry_count=1)
    env.db.update_collage_state(COLLAGE, "stable")
    work = {"type": "collage", "id": COLLAGE, "data": env.db.get_collage(COLLAGE)}

    assert env.o._process_collage(work) is True

    assert calls == []
    assert env.db.get_collage(COLLAGE)["state"] == "failed"
    assert _items(env) == [first]


def test_a_changed_expected_size_releases_it_and_clears_the_line(env, monkeypatch):
    _size(monkeypatch, (1120, 1020))
    calls = _fake_crop(monkeypatch)
    env.o._process_collage(_stable_collage(env))
    env.o.config.collage_expected_size = "1120x1020"
    env.db.update_collage_state(COLLAGE, "validated", retry_count=1)
    env.db.update_collage_state(COLLAGE, "stable")
    work = {"type": "collage", "id": COLLAGE, "data": env.db.get_collage(COLLAGE)}

    assert env.o._process_collage(work) is True

    assert calls == [COLLAGE]
    assert _items(env) == []


def test_a_size_that_cannot_be_read_is_not_cut_and_not_asked_at_once(env, monkeypatch):
    _size(monkeypatch, None)
    calls = _fake_crop(monkeypatch)
    work = _stable_collage(env)

    assert env.o._process_collage(work) is False          # the loop then waits

    assert calls == []
    assert env.db.get_collage(COLLAGE)["state"] == "stable"
    assert env.o.coordinator.released == [(COLLAGE, HOST)]
    assert env.o._claim_backoff_active(COLLAGE)
    assert _items(env) == []                              # once is not listed
    for _ in range(rs.LIST_UNREADABLE_AFTER - 1):
        env.o._process_collage(work)
    item, = _items(env)
    assert "cannot be read" in item["says"]


def test_reading_a_real_video_and_a_garbage_file(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    video = tmp_path / "small.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (112, 102))
    out.write(np.zeros((102, 112, 3), dtype=np.uint8))
    out.release()
    assert rs.read_frame_size(video) == (112, 102)
    garbage = tmp_path / "garbage.mkv"
    garbage.write_bytes(b"not a video")
    assert rs.read_frame_size(garbage) is None


def test_the_expected_size_comes_from_the_config():
    assert rs.expected_size(None) == (1920, 1080)
    assert rs.expected_size(WatcherConfig({})) == (1920, 1080)
    cfg = WatcherConfig({"collage_expected_size": "1280x720"})
    assert rs.expected_size(cfg) == (1280, 720)
    assert cfg.to_dict()["collage_expected_size"] == "1280x720"
    assert "collage_expected_size" not in WatcherConfig({}).to_dict()
    assert rs.expected_size(WatcherConfig({"collage_expected_size": "wide"})) == (1920, 1080)


def test_recording_size_lines_are_listed_first(tmp_path):
    attention.write_list(tmp_path, "AAA", "collages",
                         [{"kind": "collage_crop_parked", "says": "a"}])
    attention.write_list(tmp_path, "ZZZ", rs.KIND, [{"kind": rs.KIND, "says": "b"}])
    assert [i["says"] for i in attention.read_items(tmp_path)] == ["b", "a"]


# -------------------------------------------- the recording program's settings

def _video(base=(1920, 1080), output=None, name=None):
    output = output or base
    text = "[General]\nName=%s\n\n" % name if name else ""
    return text + ("[Video]\nBaseCX=%d\nBaseCY=%d\nOutputCX=%d\nOutputCY=%d\n"
                   "FPSType=0\n" % (base + output))


def _obs(root, profiles, active=None, ini="user.ini", bom=False):
    """A settings folder as OBS lays it out."""
    encoding = "utf-8-sig" if bom else "utf-8"
    for folder, text in profiles.items():
        d = root / "basic" / "profiles" / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "basic.ini").write_text(text, encoding=encoding)
    if active:
        (root / ini).write_text("[General]\nx=%%1\n[Basic]\nProfile=%s\nProfileDir=%s\n"
                                % (active, active), encoding=encoding)
    return root


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """A watcher stand-in on a PC whose settings folder is tmp_path/obs."""
    share = tmp_path / "share"
    share.mkdir()
    monkeypatch.setattr(orch.Paths, "NAS_ROOT", share, raising=False)
    root = tmp_path / "obs"
    monkeypatch.setattr(rs, "obs_config_dir", lambda: root)
    boxes, closed = [], []
    monkeypatch.setattr(record_notice, "notify", lambda t, x: boxes.append((t, x)))
    monkeypatch.setattr(record_notice, "dismiss", lambda t: closed.append(t))
    node = SimpleNamespace(hostname=HOST, config=WatcherConfig({}), db=None)

    def check():
        node._size_check_at = None if not hasattr(node, "_size_check_at") else -1e9
        rs.periodic_settings_check(node)

    return SimpleNamespace(node=node, root=root, share=share, boxes=boxes,
                           closed=closed, check=check,
                           items=lambda: attention.read_items(share))


def _messages(caplog, level):
    return [r.getMessage() for r in caplog.records
            if r.name == rs.__name__ and r.levelno == level]


def test_right_sizes_log_the_start_line_and_raise_nothing(pc, caplog):
    _obs(pc.root, {"Main": _video()}, active="Main")
    with caplog.at_level(logging.INFO):
        pc.check()
        pc.check()
    assert _messages(caplog, logging.INFO) == [
        "Recording size check: recording program profile 'Main' base 1920x1080, "
        "output 1920x1080, expected 1920x1080 -- OK"]
    assert pc.items() == [] and pc.boxes == []


@pytest.mark.parametrize("base, output", [((1120, 1020), (1920, 1080)),
                                          ((1920, 1080), (1120, 1020))])
def test_a_wrong_base_or_output_is_alerted_once_and_cleared_when_fixed(
        pc, caplog, base, output):
    _obs(pc.root, {"Main": _video(base, output)}, active="Main")
    with caplog.at_level(logging.INFO):
        pc.check()
        pc.check()
    want = ("base %s, output %s, expected 1920x1080 -- WRONG" % (rs.fmt(base), rs.fmt(output)))
    start, = _messages(caplog, logging.INFO)
    assert start.endswith(want)
    assert len(_messages(caplog, logging.WARNING)) == 1
    (title, text), = pc.boxes
    assert title == "Recording size is wrong"
    assert text == ("The recording program is set to %s (canvas) / %s (output). It must be "
                    "1920x1080. Recordings made like this cannot be cut. Fix it in the "
                    "recording program: Settings > Video, then record."
                    % (rs.fmt(base), rs.fmt(output)))
    item, = pc.items()
    assert (item["kind"], item["needs_person"], item["machine"]) == (
        rs.SETTINGS_KIND, True, HOST)
    assert (item["base"], item["output"]) == (rs.fmt(base), rs.fmt(output))

    _obs(pc.root, {"Main": _video()}, active="Main")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        pc.check()
        pc.check()
    cleared, = _messages(caplog, logging.INFO)
    assert "right again" in cleared
    assert pc.items() == [] and pc.closed == [rs.BOX_TITLE]

    _obs(pc.root, {"Main": _video(base, output)}, active="Main")
    pc.check()
    assert len(pc.boxes) == 2                           # a new episode


def test_a_line_left_by_an_earlier_run_is_cleared(pc):
    attention.write_list(pc.share, HOST, rs.SETTINGS_KIND,
                         [{"kind": rs.SETTINGS_KIND, "says": "old"}])
    _obs(pc.root, {"Main": _video()}, active="Main")
    pc.check()
    assert pc.items() == []


def test_bom_files_and_the_newer_settings_file_wins(pc):
    _obs(pc.root, {"Old": _video((1280, 720))}, active="Old", ini="global.ini", bom=True)
    assert rs.read_profiles(pc.root) == [
        {"name": "Old", "base": (1280, 720), "output": (1280, 720)}]
    _obs(pc.root, {"New": _video()}, active="New", bom=True)
    assert [p["name"] for p in rs.read_profiles(pc.root)] == ["New"]


def test_an_unknown_active_profile_checks_every_profile(pc, caplog):
    _obs(pc.root, {"A": _video(), "B": _video((1120, 1020), name="Second")})
    with caplog.at_level(logging.INFO):
        pc.check()
    assert len(_messages(caplog, logging.INFO)) == 2
    item, = pc.items()
    assert item["profile"] == "Second" and "'Second'" in item["says"]


@pytest.mark.parametrize("what", ["no folder", "empty folder", "garbage", "half written"])
def test_settings_that_cannot_be_read_are_silent(pc, caplog, what):
    if what == "empty folder":
        pc.root.mkdir()
    elif what == "garbage":
        _obs(pc.root, {"Main": "x"}, active="Main")
        (pc.root / "user.ini").write_bytes(b"\xff\xfe\x00[[[=\x00" * 50)
        (pc.root / "basic" / "profiles" / "Main" / "basic.ini").write_bytes(bytes(range(256)))
    elif what == "half written":
        _obs(pc.root, {"Main": "[Video]\nBaseCX=1920\nBaseC"}, active="Main")
    with caplog.at_level(logging.INFO):
        pc.check()
    assert _messages(caplog, logging.INFO) == [
        "Recording size check: no recording program settings found on this machine; "
        "nothing to check"]
    assert _messages(caplog, logging.WARNING) == []
    assert pc.items() == [] and pc.boxes == []


def test_the_settings_are_only_read(pc):
    _obs(pc.root, {"Main": _video((1120, 1020))}, active="Main")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
              for p in pc.root.rglob("*")}
    pc.check()
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                      for p in pc.root.rglob("*")}


def test_the_check_can_be_switched_off(pc):
    _obs(pc.root, {"Main": _video((1120, 1020))}, active="Main")
    pc.node.config = WatcherConfig({"recording_size_check": False})
    assert pc.node.config.to_dict()["recording_size_check"] is False
    pc.check()
    assert pc.items() == [] and pc.boxes == []


def test_the_settings_folder_is_under_appdata_on_windows_only(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(rs.sys, "platform", "win32")
    assert REAL_OBS_CONFIG_DIR() == tmp_path / "obs-studio"
    monkeypatch.setattr(rs.sys, "platform", "linux")
    assert REAL_OBS_CONFIG_DIR() is None


def test_the_periodic_check_drops_a_collage_that_left_the_intake(env, monkeypatch):
    _size(monkeypatch, (1120, 1020))
    env.o._process_collage(_stable_collage(env))
    rs.periodic_settings_check(env.o)
    assert len(_items(env)) == 1
    (env.multi_animal_source / COLLAGE).rename(env.tmp / "moved.mkv")
    env.o._size_check_at = -1e9
    rs.periodic_settings_check(env.o)
    assert _items(env) == []


def test_a_paused_watcher_loop_still_checks(env, monkeypatch):
    import threading
    seen = []
    stop = threading.Event()
    monkeypatch.setattr(rs, "periodic_settings_check", lambda node: seen.append(node))
    env.o.config.poll_interval_seconds = 0
    env.o._start_stop_watchdog = lambda: None
    env.o._reclaim_orphaned_work = lambda: {}
    env.o._report_node_status = lambda *a, **k: None
    env.o._share_available = lambda max_age=0.0: True
    env.o._is_paused = lambda: True
    env.o._while_paused = stop.set
    env.o.shutdown = lambda: None
    env.o.run(stop)
    assert seen == [env.o]

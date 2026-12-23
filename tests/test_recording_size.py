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

from mousereach.config import WatcherConfig
from mousereach.watcher import attention
from mousereach.watcher import recording_size as rs

# The same watcher stand-in and fake crop as the other GPU-node tests.
from test_gpu_node_guards_orchestrator import (  # noqa: F401
    COLLAGE, HOST, _fake_crop, _stable_collage, env)

pytestmark = pytest.mark.real_recording_size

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
    assert row["validation_error"] == REASON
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

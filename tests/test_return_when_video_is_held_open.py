"""A finished video whose file a window still has open goes back into the
pipeline all the same, when the file can be read in full: the return goes on
with a proven copy, and the queue folder stays behind as a marked leftover
that nothing takes back a second time.

WHY: a window that has a video open lets other programs read it but not move
or delete it. The return used to refuse the whole video for that, so a
finished video waited for as long as the window stayed open -- days, when it
was left open in a session nobody was sitting at.

What must NOT change: a video that cannot be copied in full, and any other
file that is held, still stop the return with every file put back.

Invented ids, scratch folders only."""
import ctypes
import json
import os
from contextlib import contextmanager

import pytest

import mousereach.watcher.review_return as rr
import mousereach.watcher.review_gate as rg
from mousereach.watcher.review_routing import LEFT_NOTE
from test_review_return_safety import FakeDB, _wire

STEM = "20990101_PRJ0118_P1"
VIDEO = b"video bytes " * 4096

pytestmark = pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the move")

_READ, _SHARE_READ, _SHARE_WRITE, _OPEN_EXISTING = 0x80000000, 1, 2, 3


@contextmanager
def held(path, readable=True):
    """Hold ``path`` open the way a window does: others may read and write it
    but not move or delete it. ``readable=False`` lets others do nothing."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    share = (_SHARE_READ | _SHARE_WRITE) if readable else 0
    handle = k32.CreateFileW(str(path), _READ, share, None, _OPEN_EXISTING, 0, None)
    assert handle not in (None, ctypes.c_void_p(-1).value), ctypes.get_last_error()
    try:
        yield
    finally:
        k32.CloseHandle(handle)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    triage, _ = _wire(monkeypatch, tmp_path)
    from mousereach.review import causal_review_io as cio
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp_path / "review_records")
    monkeypatch.setattr(rr.Paths, "NAS_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(rr, "_return_retry_after", {})
    bundle = triage / STEM
    bundle.mkdir()
    (bundle / f"{STEM}.mp4").write_bytes(VIDEO)
    (bundle / f"{STEM}DLC_model.h5").write_bytes(b"pose")
    (bundle / f"{STEM}_segments.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rr, "_resolve_inputs", lambda *a, **k: (
        bundle / f"{STEM}.mp4", bundle / f"{STEM}DLC_model.h5"))
    return bundle, tmp_path / "proc", tmp_path


def _listed(root, kind):
    from mousereach.watcher.attention import read_items
    return [i for i in read_items(root) if i.get("kind") == kind]


def _files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def _assert_everything_was_put_back(bundle, proc, root):
    assert _files(bundle) == [f"{STEM}.mp4", f"{STEM}DLC_model.h5", f"{STEM}_segments.json"]
    assert (bundle / f"{STEM}.mp4").read_bytes() == VIDEO
    assert not [n for n in _files(proc) if n.startswith(STEM)]
    assert rr._return_backing_off(STEM)
    assert not (bundle / LEFT_NOTE).exists()
    assert _listed(root, "left_for_a_person") == []


def test_a_held_video_that_can_be_read_returns_and_leaves_a_marked_leftover(
        queue, monkeypatch):
    bundle, proc, root = queue
    db = FakeDB()
    with held(bundle / f"{STEM}.mp4"):
        assert rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")

        # The pipeline has the whole video; the row says so.
        assert (proc / f"{STEM}.mp4").read_bytes() == VIDEO
        assert (proc / f"{STEM}DLC_model.h5").is_file()
        assert (proc / f"{STEM}_segments.json").is_file()
        assert [(v, s) for v, s, _ in db.state_writes] == [(STEM, "processing")]
        assert not rr._return_backing_off(STEM)
        assert _listed(root, "return_blocked") == []

        # The held file was not deleted, and its folder is marked and listed.
        assert _files(bundle) == sorted([LEFT_NOTE, f"{STEM}.mp4"])
        assert (bundle / f"{STEM}.mp4").read_bytes() == VIDEO
        note = json.loads((bundle / LEFT_NOTE).read_text(encoding="utf-8"))
        assert note["video_id"] == STEM and note["kept"] == [f"{STEM}.mp4"]
        (item,) = _listed(root, "left_for_a_person")
        assert str(bundle) in item["says"]

        # A second scan takes nothing from that folder and sends it nowhere.
        returned, routed = [], []
        monkeypatch.setattr(rr, "_return_to_processing",
                            lambda *a, **k: returned.append(a) or True)
        monkeypatch.setattr(rg, "route_to_queue", lambda *a, **k: routed.append(a))
        writes = len(db.state_writes)
        rr.scan_review_queues(db, proc)
        assert not returned and not routed and len(db.state_writes) == writes
        assert _files(bundle) == sorted([LEFT_NOTE, f"{STEM}.mp4"])

    # The same once the window is closed: a person deletes the folder, not the scan.
    rr.scan_review_queues(db, proc)
    assert not returned and not routed
    assert _files(bundle) == sorted([LEFT_NOTE, f"{STEM}.mp4"])
    assert (proc / f"{STEM}.mp4").read_bytes() == VIDEO


def test_a_held_video_that_cannot_be_read_stops_the_return(queue):
    bundle, proc, root = queue
    db = FakeDB()
    with held(bundle / f"{STEM}.mp4", readable=False):
        assert not rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")
    _assert_everything_was_put_back(bundle, proc, root)
    assert db.state_writes == []


@pytest.mark.parametrize("damage", ["short", "different"])
def test_a_held_video_whose_copy_is_not_complete_stops_the_return(
        queue, monkeypatch, damage):
    bundle, proc, root = queue
    real_move = rr._safe_move

    def spoil_then_fail(src, dst, *a, **k):
        try:
            return real_move(src, dst, *a, **k)
        except OSError:
            if str(src).endswith(".mp4"):       # the copy the failed move left
                with open(dst, "wb") as f:
                    f.write(VIDEO[:100] if damage == "short"
                            else b"X" + VIDEO[1:])
            raise

    monkeypatch.setattr(rr, "_safe_move", spoil_then_fail)
    db = FakeDB()
    with held(bundle / f"{STEM}.mp4"):
        assert not rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")
    _assert_everything_was_put_back(bundle, proc, root)
    assert db.state_writes == []
    assert len(_listed(root, "return_blocked")) == 1


@pytest.mark.parametrize("name", [f"{STEM}DLC_model.h5", f"{STEM}_segments.json"])
def test_any_other_held_file_stops_the_return(queue, name):
    bundle, proc, root = queue
    db = FakeDB()
    with held(bundle / name):
        assert not rr._return_to_processing(bundle, STEM, proc, db, "triage_cleared")
    _assert_everything_was_put_back(bundle, proc, root)
    assert db.state_writes == []


def test_a_held_video_and_a_later_failure_puts_everything_back(queue, monkeypatch):
    """The copy the return kept does not outlive a return that fails later."""
    bundle, proc, root = queue

    def refuse(*a, **k):
        raise RuntimeError("the row could not be written")

    monkeypatch.setattr(rr, "_set_processing_state", refuse)
    with held(bundle / f"{STEM}.mp4"):
        assert not rr._return_to_processing(bundle, STEM, proc, FakeDB(), "triage_cleared")
    _assert_everything_was_put_back(bundle, proc, root)

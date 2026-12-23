"""Bringing a shrunk recording back to the right size.

Small synthetic videos of eight distinct tiles, under tmp_path with
config.Paths pointed at it. All ids are invented.
"""
import os
import subprocess
import time
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

import mousereach.config as config_mod
from mousereach.video_prep.core.cropper import CROP_COORDS
from mousereach.watcher import attention
from mousereach.watcher import recording_repair as rr
from mousereach.watcher import recording_size as rs

from test_gpu_node_guards_orchestrator import (  # noqa: F401
    COLLAGE, HOST, _fake_crop, _stable_collage, env)

pytestmark = pytest.mark.real_recording_size

EXPECTED = (1920, 1080)
LEVELS = [200, 120, 230, 150, 90, 220, 130, 240]


def _ffmpeg():
    from mousereach.watcher.recording_issue import find_tool
    exe = find_tool("ffmpeg")
    if not exe:
        pytest.skip("no ffmpeg")
    return exe


def _collage(i, columns=4, dark=False):
    """One full-size frame: ``columns`` x 2 tiles, each its own shade and mark."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    if dark:
        return frame
    w = 1920 // columns
    for n in range(columns * 2):
        x, y = (n % columns) * w, (n // columns) * 540
        level = LEVELS[n]
        frame[y:y + 540, x:x + w] = (level, level * 3 // 4, level // 2)
        mx, my = x + 40 + n * 30 + i * 4, y + 100 + n * 40
        frame[my:my + 60, mx:mx + 60] = 255 - level // 4
    return frame


def _video(path, frames=24, size=(1120, 1020), at=(0, 184), inner=(1098, 612),
           columns=4, dark=False, audio=False, shift=0, empty_row=None):
    """Write ``path``: the collage shrunk to ``inner`` at ``at`` on a black
    ``size`` canvas (inner None: the collage stretched over the canvas)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "%dx%d" % size, "-r", "10", "-i", "-"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=duration=%g" % (frames / 10), "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-f", "matroska", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(frames):
        full = _collage(i, columns, dark)
        if empty_row is not None:
            # A row of empty boxes: black but for the lines between them.
            full[empty_row * 540:(empty_row + 1) * 540] = 0
            for x in (480, 960, 1440):
                full[empty_row * 540:(empty_row + 1) * 540, x - 2:x + 2] = 255
        if shift:
            full = np.roll(full, shift, axis=1)
        if inner is None:
            canvas = cv2.resize(full, size)
        else:
            canvas = np.zeros((size[1], size[0], 3), np.uint8)
            x, y = at
            canvas[y:y + inner[1], x:x + inner[0]] = cv2.resize(
                full, inner, interpolation=cv2.INTER_AREA)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


@pytest.fixture
def nas(tmp_path, monkeypatch):
    root = tmp_path / "share"
    intake = root / "Unanalyzed" / "Multi-Animal"
    intake.mkdir(parents=True)
    P = config_mod.Paths
    for name, value in (("NAS_ROOT", root), ("MULTI_ANIMAL_SOURCE", intake),
                        ("ANALYZED_OUTPUT", root / "Analyzed"),
                        ("ORIGINAL_SIZE_KEPT",
                         root / "Unanalyzed" / P.ORIGINAL_SIZE_FOLDER)):
        monkeypatch.setattr(P, name, value, raising=False)
    monkeypatch.setattr(rr, "_config", lambda: None)
    monkeypatch.setattr(rr, "_claim_state", lambda name: {})
    monkeypatch.setattr(rr, "_local_db", lambda: None)
    return intake


def _frame(path, index=5):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    assert ok
    return frame


def _contents(folder):
    """Every file below the shared root, with its bytes."""
    root = folder.parent.parent
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and p.parent.name != "attention"}


# ------------------------------------------------------------- the picture

def test_a_shrunk_recording_is_found_and_brought_to_size(nas):
    video = _video(nas / COLLAGE, audio=True)
    before = video.read_bytes()

    result = rr.repair(video, EXPECTED)

    assert result.outcome == rr.REPAIRED, result.message
    for got, want in zip(result.rect, (0, 184, 1098, 612)):
        assert abs(got - want) <= 2
    assert rs.read_frame_size(video) == EXPECTED
    kept = rr.kept_folder(video) / COLLAGE
    assert kept.read_bytes() == before
    assert kept.parent == nas.parent / config_mod.Paths.ORIGINAL_SIZE_FOLDER
    assert sorted(p.name for p in nas.iterdir()) == [COLLAGE]
    assert rr._measure(video)["frames"] == 24 and rr._measure(video)["audio"]
    # Each animal's tile is where the cut takes it from.
    frame, want = _frame(video), _collage(5)
    for w, h, x, y in CROP_COORDS:
        inside = (slice(y + 8, y + h - 8), slice(x + 8, x + w - 8))
        assert np.abs(frame[inside].astype(int) - want[inside]).mean() < 8


@pytest.mark.parametrize("row", [0, 1])
def test_a_whole_row_of_empty_boxes_is_still_the_full_picture(nas, row):
    video = _video(nas / COLLAGE, empty_row=row, frames=12)
    result = rr.repair(video, EXPECTED, dry_run=True)
    assert result.outcome == rr.WOULD_REPAIR, result.message
    for got, want in zip(result.rect, (0, 184, 1098, 612)):
        assert abs(got - want) <= 2


def test_a_right_size_recording_is_untouched(nas):
    video = _video(nas / COLLAGE, size=EXPECTED, at=(0, 0), inner=EXPECTED, frames=6)
    before = _contents(nas)
    assert rr.repair(video, EXPECTED).outcome == rr.RIGHT_SIZE
    assert _contents(nas) == before


@pytest.mark.parametrize("what, says", [
    (dict(columns=3, inner=(824, 612)), "shape"),
    (dict(size=(1120, 1020), inner=None), "no black bars"),
    (dict(dark=True), "black all through"),
    (dict(shift=180), "4x2 grid"),
])
def test_what_cannot_be_told_is_refused_and_left(nas, what, says):
    video = _video(nas / COLLAGE, **what)
    before = _contents(nas)
    result = rr.repair(video, EXPECTED)
    assert result.outcome == rr.CANNOT_TELL, result.message
    assert says in result.message
    assert _contents(nas) == before


def test_a_file_that_is_not_a_video_cannot_be_told(nas):
    (nas / COLLAGE).write_bytes(b"not a video")
    assert rr.repair(nas / COLLAGE, EXPECTED).outcome == rr.CANNOT_TELL


def test_a_dry_run_changes_nothing(nas):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    result = rr.repair(video, EXPECTED, dry_run=True)
    assert result.outcome == rr.WOULD_REPAIR and result.rect
    assert _contents(nas) == before


# ------------------------------------------------------------ nothing is lost

def test_a_name_already_kept_refuses(nas):
    video = _video(nas / COLLAGE)
    kept = rr.kept_folder(video)
    kept.mkdir()
    (kept / COLLAGE).write_bytes(b"an earlier original")
    before = _contents(nas)
    result = rr.repair(video, EXPECTED)
    assert result.outcome == rr.FAILED and "already in" in result.message
    assert _contents(nas) == before


def test_a_recording_started_stops_it(nas):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    asked = []
    result = rr.repair(video, EXPECTED, should_abort=lambda: (
        asked.append(1), "recorder is open" if len(list(nas.glob("*.tmp"))) else None)[1])
    assert result.outcome == rr.ABORTED, result.message
    assert _contents(nas) == before


def test_a_new_file_that_fails_the_check_does_not_replace_the_original(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    monkeypatch.setattr(rr, "_check_new", lambda *a: "it is wrong")
    assert rr.repair(video, EXPECTED).outcome == rr.FAILED
    assert _contents(nas) == before


def test_no_free_space_changes_nothing(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    monkeypatch.setattr(rr.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": 10})())
    result = rr.repair(video, EXPECTED)
    assert result.outcome == rr.FAILED and "free space" in result.message
    assert _contents(nas) == before


def test_a_failed_last_rename_puts_the_original_back(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    real = os.rename

    def rename(src, dst):
        if str(src).endswith(rr.TMP_SUFFIX):
            raise OSError("the drive went away")
        real(src, dst)

    monkeypatch.setattr(rr.os, "rename", rename)
    assert rr.repair(video, EXPECTED).outcome == rr.FAILED
    assert _contents(nas) == before


class _Crash(BaseException):
    pass


def _crash_between_the_moves(video, monkeypatch):
    real = os.rename

    def rename(src, dst):
        if str(src).endswith(rr.TMP_SUFFIX):
            raise _Crash()
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(rr.os, "rename", rename)
        # A real stop runs no cleanup either.
        m.setattr(rr, "_remove", lambda path: None)
        with pytest.raises(_Crash):
            rr.repair(video, EXPECTED)
    assert not video.exists()
    _age(video.with_name(video.name + rr.TMP_SUFFIX))


def _age(path):
    old = time.time() - 3600
    os.utime(path, (old, old))


def test_a_stop_between_the_moves_is_finished_later(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = video.read_bytes()
    _crash_between_the_moves(video, monkeypatch)

    assert rr.recover(nas, EXPECTED) == [COLLAGE]

    assert rs.read_frame_size(video) == EXPECTED
    assert (rr.kept_folder(video) / COLLAGE).read_bytes() == before
    assert rr.recover(nas, EXPECTED) == []


def test_finding_an_interrupted_repair_changes_nothing(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    _crash_between_the_moves(video, monkeypatch)
    before = _contents(nas)
    assert rr.wrong_size_recordings() == [video]
    assert rr.main([COLLAGE, "--dry-run"]) == 1
    assert _contents(nas) == before
    assert rr.main([COLLAGE]) == 0
    assert rs.read_frame_size(video) == EXPECTED


def test_another_machine_between_the_two_moves_is_left_alone(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    _crash_between_the_moves(video, monkeypatch)
    os.utime(video.with_name(video.name + rr.TMP_SUFFIX))     # written just now
    before = _contents(nas)
    monkeypatch.setattr(rr, "_measure", lambda p: pytest.fail("read the file"))
    assert rr.recover(nas, EXPECTED) == []
    assert _contents(nas) == before


def test_an_ffmpeg_too_old_for_the_encode_fails_and_leaves_the_original(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    real = subprocess.Popen

    def old_ffmpeg(cmd, *args, **kwargs):
        # What a version without the option does: refuse the command line.
        cmd = ["-no_such_option" if c == "-fps_mode" else c for c in cmd]
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(rr.subprocess, "Popen", old_ffmpeg)
    result = rr.repair(video, EXPECTED)
    assert result.outcome == rr.FAILED and "no_such_option" in result.message
    assert _contents(nas) == before


def test_a_damaged_new_file_gives_the_original_back(nas, monkeypatch):
    video = _video(nas / COLLAGE)
    before = video.read_bytes()
    _crash_between_the_moves(video, monkeypatch)
    (nas / (COLLAGE + rr.TMP_SUFFIX)).write_bytes(b"half")
    _age(nas / (COLLAGE + rr.TMP_SUFFIX))

    assert rr.recover(nas, EXPECTED) == [COLLAGE]

    assert video.read_bytes() == before
    assert sorted(p.name for p in nas.iterdir()) == [COLLAGE]


def test_a_leftover_beside_the_original_is_started_over(nas):
    video = _video(nas / COLLAGE)
    leftover = nas / (COLLAGE + rr.TMP_SUFFIX)
    leftover.write_bytes(b"half")
    assert rr.recover(nas, EXPECTED) == []                # not its business
    assert rr.repair(video, EXPECTED).outcome == rr.FAILED   # just written: busy
    old = time.time() - 3600
    os.utime(leftover, (old, old))
    assert rr.repair(video, EXPECTED).outcome == rr.REPAIRED
    assert not leftover.exists()


# ---------------------------------------------------------------- by hand

def test_the_command_checks_then_repairs_all(nas, capsys):
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    assert rr.main(["--all", "--dry-run"]) == 0
    assert "would repair" in capsys.readouterr().out
    assert _contents(nas) == before
    assert rr.main([COLLAGE]) == 0
    out = capsys.readouterr().out
    assert "[OK]" in out and "NOTE" not in out
    assert rs.read_frame_size(video) == EXPECTED
    assert rr.main(["--all"]) == 0
    assert "No recording of the wrong size" in capsys.readouterr().out


def test_the_command_says_cut_singles_are_not_replaced(nas, capsys):
    done = nas.parent.parent / "Analyzed" / "Multi-Animal"
    video = _video(done / COLLAGE)
    assert rr.main([COLLAGE]) == 0
    assert "Redo a recording..." in capsys.readouterr().out
    assert rs.read_frame_size(video) == EXPECTED


def test_the_command_refuses_what_it_should(nas, capsys, monkeypatch):
    video = _video(nas / COLLAGE)
    assert rr.main(["nothing.mkv"]) == 1
    assert rr.main([]) == 2
    os.utime(video)                                       # still arriving
    assert rr.main([COLLAGE]) == 1
    os.utime(video, (time.time() - 3600,) * 2)
    monkeypatch.setattr(rr, "_claim_state",
                        lambda name: {"state": "cropping", "hostname": "ANOTHER-PC"})
    assert rr.main([COLLAGE]) == 1
    assert "ANOTHER-PC" in capsys.readouterr().out
    assert rs.read_frame_size(video) == (1120, 1020)


def test_the_help_says_what_it_does(capsys):
    with pytest.raises(SystemExit):
        rr.main(["--help"])
    out = capsys.readouterr().out
    for word in ("--dry-run", "--all", "examples", "keeps", "Redo a recording...", "--forget-recordings"):
        assert word in out


def test_the_window_checks_before_it_changes(nas):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.video_prep.resize_dialog import ResizeDialog
    video = _video(nas / COLLAGE)
    before = _contents(nas)
    dialog = ResizeDialog(recordings=[video])
    assert not dialog.fix_btn.isEnabled()                 # nothing checked yet

    dialog._check()
    dialog._worker.join(timeout=120)
    app.processEvents()

    assert dialog.fix_btn.isEnabled()
    assert "would repair" in dialog.list.item(0).text()
    assert _contents(nas) == before


def test_the_attention_panel_offers_the_window(nas):
    from mousereach.watcher import attention_actions as aa
    keys = [a[0] for a in aa.actions_for({"kind": rs.KIND, "path": str(nas / COLLAGE)})]
    assert keys == [aa.RESIZE]


# ---------------------------------------------------------------- the watcher

def _intake(env, monkeypatch, **video):
    monkeypatch.setattr(config_mod.Paths, "NAS_ROOT", env.nas_root, raising=False)
    monkeypatch.setattr(config_mod.Paths, "ORIGINAL_SIZE_KEPT",
                        env.tmp / "kept", raising=False)
    work = _stable_collage(env)
    _video(env.multi_animal_source / COLLAGE, **video)
    return work


def _items(env):
    return [i for i in attention.read_items(env.nas_root) if i.get("kind") == rs.KIND]


def test_the_watcher_repairs_and_cuts(env, monkeypatch):
    calls = _fake_crop(monkeypatch)
    work = _intake(env, monkeypatch)
    attention.write_list(env.nas_root, HOST, rs.KIND,
                         [{"kind": rs.KIND, "collage": COLLAGE, "says": "old"}])

    assert env.o._process_collage(work) is True

    assert calls == [COLLAGE]
    assert env.db.get_collage(COLLAGE)["state"] == "cropped"
    assert rs.read_frame_size(env.multi_animal_source / COLLAGE) == EXPECTED
    assert (rr.kept_folder(env.multi_animal_source / COLLAGE) / COLLAGE).is_file()
    assert _items(env) == []


def test_what_cannot_be_told_is_refused_once_examined(env, monkeypatch):
    calls = _fake_crop(monkeypatch)
    work = _intake(env, monkeypatch, dark=True)
    assert env.o._process_collage(work) is True
    row = env.db.get_collage(COLLAGE)
    assert row["state"] == "failed" and "black all through" in row["validation_error"]
    item, = _items(env)
    assert "black all through" in item["says"]

    monkeypatch.setattr(rr, "repair", lambda *a, **k: pytest.fail("examined again"))
    for forget_memory in (False, True):                    # also after a restart
        if forget_memory:
            env.o._size_cannot_repair = {}
        env.db.update_collage_state(COLLAGE, "validated", retry_count=1)
        env.db.update_collage_state(COLLAGE, "stable")
        env.o._process_collage({"type": "collage", "id": COLLAGE,
                                "data": env.db.get_collage(COLLAGE)})
        assert env.db.get_collage(COLLAGE)["state"] == "failed"
    assert calls == []


def test_a_recording_starting_leaves_it_waiting(env, monkeypatch):
    calls = _fake_crop(monkeypatch)
    work = _intake(env, monkeypatch)
    env.o.config.pause_while_running = ["recorder.exe"]
    env.o._recording_abort_reason = lambda: "recorder is open"
    assert env.o._process_collage(work) is False
    assert calls == []
    assert env.db.get_collage(COLLAGE)["state"] == "stable"
    assert rs.read_frame_size(env.multi_animal_source / COLLAGE) == (1120, 1020)


def test_the_stop_flag_stops_the_repair(env, monkeypatch):
    calls = _fake_crop(monkeypatch)
    work = _intake(env, monkeypatch)
    env.o._stop_requested = lambda: True
    assert env.o._process_collage(work) is False
    assert calls == []
    assert env.db.get_collage(COLLAGE)["state"] == "stable"
    assert rs.read_frame_size(env.multi_animal_source / COLLAGE) == (1120, 1020)
    assert _items(env) == []


def test_a_repair_by_hand_lets_the_watcher_cut_it(env, monkeypatch):
    calls = _fake_crop(monkeypatch)
    work = _intake(env, monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(rr, "repair", lambda *a, **k: rr.Result(rr.FAILED, "no room"))
        env.o._process_collage(work)
    assert env.db.get_collage(COLLAGE)["state"] == "failed"
    assert rr.repair(env.multi_animal_source / COLLAGE, EXPECTED).outcome == rr.REPAIRED

    # The list notices by itself, on whichever machine refused it.
    env.o._size_check_at = None
    rs.periodic_settings_check(env.o)

    assert _items(env) == []
    assert env.db.get_collage(COLLAGE)["state"] == "validated"
    assert calls == []

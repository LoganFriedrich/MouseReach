"""Bring a shrunk multi-animal recording back to the right size.

WHAT IT REPAIRS
---------------
A recording program whose canvas/output size was changed can record the whole
4x2 picture SHRUNK, with black bars around it. The picture is all there, only
smaller, so cutting it at the fixed places would show the wrong parts
(watcher/recording_size.py refuses it) while cutting out the picture and
scaling it back to the expected size gives a recording that cuts normally.
That one case is repaired. Everything else is "cannot tell" and stays refused:
a guess would put one animal's reaches under another animal's name.

HOW THE PICTURE IS FOUND (never a fixed rectangle)
--------------------------------------------------
Frames from the whole recording are laid over each other, keeping each pixel's
brightest value, so that a camera dark for a while does not read as a bar. The
non-black rectangle is accepted only when ALL hold: the bars are black and the
edges straight; the rectangle is smaller than the expected frame and has its
shape; the seams between the eight pictures are where a 4x2 grid puts them;
and the recording's frames can be counted.

WHAT HAPPENS TO THE FILES (nothing is deleted or overwritten)
-------------------------------------------------------------
1. the picture is encoded to ``<name>.resizing.tmp`` beside the recording (no
   scanner takes that for a recording);
2. the new file is checked: expected size, same number of frames, same frame
   rate, sound if there was sound, it opens;
3. the original is MOVED to the kept-originals folder (kept_folder);
4. the new file takes the original's name.
A stop between 3 and 4 is finished by ``recover``, which the watcher runs
before it reads the intake; a stop anywhere else leaves the original where it
was.

The watcher calls ``repair`` before a cut; ``mousereach-fix-recording-size``
and the window (video_prep/resize_dialog.py) call ``repair_one``, which adds
what a by-hand run needs around the same ``repair``.

All text written to a terminal or a log is ASCII.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)

TMP_SUFFIX = ".resizing.tmp"

# A pixel brighter than this in the brightest-value picture is picture, not bar.
BLACK = 16
# A row or column is part of the picture when this much of it is brighter.
LIT_FRACTION = 0.05
SHAPE_TOLERANCE = 0.02
# Narrower than this against the expected frame and scaling up would not give a
# usable picture.
MIN_SCALE = 0.4
SAMPLES = 30
# Seams: a step of this many grey levels, over this much of a tile's side.
SEAM_STEP = 12
SEAM_FRACTION = 0.25
# A temporary file written to this recently belongs to a repair still running.
TMP_BUSY_S = 120
# By hand only: a recording changed this recently may still be arriving.
SETTLE_S = 120

# Outcomes of a repair.
REPAIRED = "repaired"
RIGHT_SIZE = "right_size"
WOULD_REPAIR = "would_repair"
CANNOT_TELL = "cannot_tell"     # the picture does not allow it; asking again is no use
FAILED = "failed"               # something went wrong; may work next time
ABORTED = "aborted"             # a recording started on this PC


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


@dataclass
class Result:
    outcome: str
    message: str                                        # plain words
    rect: Optional[Tuple[int, int, int, int]] = None    # x, y, width, height

    @property
    def ok(self) -> bool:
        return self.outcome in (REPAIRED, RIGHT_SIZE, WOULD_REPAIR)


class _Stop(Exception):
    """Ends a repair with an outcome."""

    def __init__(self, outcome: str, message: str):
        super().__init__(message)
        self.outcome, self.message = outcome, message


# =============================================================================
# FINDING THE PICTURE
# =============================================================================

def _runs_of(lit) -> Tuple[int, int]:
    """(first, one past last) index of the True values."""
    import numpy as np
    where = np.flatnonzero(lit)
    return int(where[0]), int(where[-1]) + 1


def find_rectangle(picture, expected: Tuple[int, int]):
    """((x, y, width, height), None) of the shrunk 4x2 picture inside
    ``picture`` (the brightest-value grey frame), or (None, why) in plain
    words."""
    import numpy as np
    height, width = picture.shape[:2]
    lit = picture > BLACK
    cols, rows = lit.mean(axis=0) > LIT_FRACTION, lit.mean(axis=1) > LIT_FRACTION
    if not cols.any() or not rows.any():
        return None, "the picture is black all through the recording"
    x0, x1 = _runs_of(cols)
    y0, y1 = _runs_of(rows)
    if (x0, y0, x1, y1) == (0, 0, width, height):
        return None, "there are no black bars around the picture, so it is not a shrunk one"

    y0, y1 = _empty_row(lit, x0, x1, y0, y1)
    outside = lit.copy()
    outside[y0:y1, x0:x1] = False
    bar_pixels = lit.size - (y1 - y0) * (x1 - x0)
    if outside.sum() > 0.001 * bar_pixels:
        return None, "the bars around the picture are not clean black"
    # A straight edge is as well lit just inside it as a little further in.
    inner = lit[y0:y1, x0:x1]
    for bar, line, deeper in ((y0 > 0, inner[2], inner[8]),
                              (y1 < height, inner[-3], inner[-9]),
                              (x0 > 0, inner[:, 2], inner[:, 8]),
                              (x1 < width, inner[:, -3], inner[:, -9])):
        if bar and line.mean() < 0.7 * deeper.mean():
            return None, "the edge of the picture is not a straight line"

    # Inward to even numbers, so no black edge is scaled up with the picture.
    x0, y0 = x0 + x0 % 2, y0 + y0 % 2
    x1, y1 = x1 - x1 % 2, y1 - y1 % 2
    w, h = x1 - x0, y1 - y0
    ew, eh = expected
    what = "the picture inside the bars is %dx%d" % (w, h)
    if w >= ew or h >= eh:
        return None, what + ", which is not smaller than %dx%d" % (ew, eh)
    if w < MIN_SCALE * ew:
        return None, what + ", too small to be scaled back to %dx%d" % (ew, eh)
    if abs((w / h) / (ew / eh) - 1) > SHAPE_TOLERANCE:
        return None, what + ", which does not have the shape of %dx%d (part of the " \
                            "eight pictures may be missing)" % (ew, eh)
    why = _check_seams(picture[y0:y1, x0:x1])
    return (None, why) if why else ((x0, y0, w, h), None)


def _empty_row(lit, x0: int, x1: int, y0: int, y1: int) -> Tuple[int, int]:
    """(y0, y1) taking in a whole row of empty boxes. Such a row is black but
    for the dividing lines between its boxes, too little to count as picture;
    the lines, at the quarters of the width, show how far the picture goes."""
    import numpy as np
    width = x1 - x0
    near = max(3, int(0.012 * width))
    lines = []
    for quarter in (1, 2, 3):
        at = x0 + quarter * width // 4
        rows = np.nonzero(lit[:, at - near:at + near].any(axis=1))[0]
        if len(rows):
            lines.append((int(rows[0]), int(rows[-1]) + 1))
    if len(lines) < 3:
        return y0, y1
    top, bottom = max(a for a, _ in lines), min(b for _, b in lines)
    # Only a whole row: about as tall again as the row that shows.
    more = 0.6 * (y1 - y0)
    return (top if y0 - top > more else y0), (bottom if bottom - y1 > more else y1)


def _check_seams(picture) -> Optional[str]:
    """None when the lines between the eight pictures are where a 4x2 grid puts
    them, as far as they show: at least three of the four must be seen. A seam
    can be invisible (two dark boxes side by side)."""
    import numpy as np
    grey = picture.astype(np.int16)
    seen = 0
    for along, count, parts, where in ((grey, grey.shape[1], 2, (0.25, 0.5, 0.75)),
                                       (grey.T, grey.shape[0], 4, (0.5,))):
        steps = np.abs(np.diff(along, axis=1)) > SEAM_STEP
        # How much of one tile's side steps at each position, best tile first.
        side = steps.shape[0] // parts
        share = np.max([steps[k * side:(k + 1) * side].mean(axis=0)
                        for k in range(parts)], axis=0)
        for fraction in where:
            at = int(round(fraction * count))
            near, wide = max(3, int(0.012 * count)), int(0.05 * count)
            if share[max(at - near - 1, 0):at + near].max() >= SEAM_FRACTION:
                seen += 1
            elif share[max(at - wide, 0):at + wide].max() >= 2.4 * SEAM_FRACTION:
                return ("the lines between the eight pictures are not where a 4x2 grid "
                        "has them")
    if seen < 3:
        return ("the lines between the eight pictures cannot be seen where a 4x2 grid "
                "has them")
    return None


def _brightest(path: Path, frames: int, should_abort):
    """The brightest-value grey frame over frames spread across the recording."""
    import cv2
    import numpy as np
    capture = cv2.VideoCapture(str(path))
    out, got = None, 0
    try:
        for i in range(min(SAMPLES, frames)):
            _check_abort(should_abort)
            capture.set(cv2.CAP_PROP_POS_FRAMES,
                        int((i + 0.5) * frames / min(SAMPLES, frames)))
            ok, frame = capture.read()
            if not ok:
                continue
            got += 1
            grey = frame.max(axis=2)
            out = grey if out is None else np.maximum(out, grey)
    finally:
        capture.release()
    if got < min(SAMPLES, frames) / 2:
        raise _Stop(CANNOT_TELL, "frames from across the recording cannot be read")
    return out


# =============================================================================
# READING AND CHECKING FILES
# =============================================================================

def _header(path: Path) -> Tuple[Optional[float], bool]:
    """(frame rate, has sound) as ffmpeg reads the header."""
    from mousereach.watcher.recording_issue import find_tool
    out = subprocess.run([find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(path)],
                         capture_output=True, text=True, errors="replace", timeout=300)
    fps = re.search(r"Video:.*?,\s*([\d.]+)\s*fps", out.stderr or "")
    return (float(fps.group(1)) if fps else None), bool(
        re.search(r"Stream #\S+.*Audio:", out.stderr or ""))


def _measure(path: Path) -> dict:
    """{frames, duration, fps, audio}, frames counted by reading the file."""
    from mousereach.watcher import recording_issue as ri
    if not ri.find_tool("ffmpeg"):
        raise _Stop(FAILED, "ffmpeg is not installed on this machine")
    try:
        fps, audio = _header(path)
        read = ri.measure_by_reading(path, fps)
    except (ri.CannotCheck, OSError, subprocess.TimeoutExpired) as e:
        raise _Stop(CANNOT_TELL, "its frames cannot be counted (%s)" % _ascii(e))
    if not read.get("frames") or not read.get("frames_counted") or not fps:
        raise _Stop(CANNOT_TELL, "its frame count or frame rate cannot be read")
    return {"frames": read["frames"], "duration": read["duration"], "fps": fps,
            "audio": audio}


def _check_new(new: Path, original: dict, expected) -> Optional[str]:
    """Why the new file may not take the original's place, or None."""
    import cv2
    from mousereach.watcher.recording_size import fmt, read_frame_size
    size = read_frame_size(new)
    if size != expected:
        return "the new file is %s, not %s" % (fmt(size) if size else "unreadable",
                                              fmt(expected))
    try:
        got = _measure(new)
    except _Stop as e:
        return "the new file: " + e.message
    if got["frames"] != original["frames"]:
        return "the new file has %d frames, the original %d" % (got["frames"],
                                                               original["frames"])
    if abs(got["fps"] - original["fps"]) > 0.01:
        return "the new file's frame rate is %g, the original's %g" % (got["fps"],
                                                                     original["fps"])
    if original["audio"] and not got["audio"]:
        return "the new file has lost the sound"
    capture = cv2.VideoCapture(str(new))
    try:
        if not capture.read()[0]:
            return "the new file does not open"
    finally:
        capture.release()
    return None


# =============================================================================
# THE REPAIR
# =============================================================================

def kept_folder(recording: Path) -> Path:
    """Where the original of a repaired recording is kept. Always on the
    recording's own drive, so moving it there is one step that cannot half
    happen, and outside every folder that is cut, counted or filed."""
    from mousereach.config import Paths
    recording = Path(recording)
    name = Paths.ORIGINAL_SIZE_FOLDER
    if Paths.ORIGINAL_SIZE_KEPT and Paths.NAS_ROOT:
        try:
            recording.resolve().relative_to(Path(Paths.NAS_ROOT).resolve())
            return Path(Paths.ORIGINAL_SIZE_KEPT)
        except (ValueError, OSError):
            pass
    return recording.parent / name


def _check_abort(should_abort) -> None:
    if should_abort is None:
        return
    from mousereach.dlc.core.interruptible import _ask
    reason = _ask(should_abort)
    if reason:
        raise _Stop(ABORTED, "stopped: %s" % _ascii(reason))


def _encode(source: Path, new: Path, rect, expected, should_abort,
            timeout_s: float, poll_s: float = 2.0) -> None:
    from mousereach.dlc.core.interruptible import (
        _close_job, _kill_process_tree, _tie_child_to_this_process)
    from mousereach.watcher.recording_issue import find_tool
    x, y, w, h = rect
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-i", str(source), "-map", "0:v:0", "-map", "0:a?",
           "-vf", "crop=%d:%d:%d:%d,scale=%d:%d:flags=lanczos,setsar=1"
                  % ((w, h, x, y) + tuple(expected)),
           "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
           # Every frame once, at its own time: the frame numbers stay the same.
           "-fps_mode", "passthrough", "-c:a", "copy", "-f", "matroska", str(new)]
    started = time.monotonic()
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        job = _tie_child_to_this_process(proc)
        try:
            while True:
                try:
                    proc.wait(timeout=poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                _check_abort(should_abort)
                if time.monotonic() - started > timeout_s:
                    raise _Stop(FAILED, "encoding took longer than %d s" % timeout_s)
        finally:
            if proc.poll() is None:
                _kill_process_tree(proc)
            _close_job(job)
        if proc.returncode != 0:
            errors.seek(0)
            said = errors.read().decode("ascii", "replace").strip().replace("\n", " | ")
            raise _Stop(FAILED, "ffmpeg returned %d: %s" % (proc.returncode, said[-300:]))


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning("Could not remove the temporary file %s: %s", _ascii(path), _ascii(e))


def repair(path, expected: Optional[Tuple[int, int]] = None, dry_run: bool = False,
           should_abort: Optional[Callable[[], Optional[str]]] = None) -> Result:
    """Bring one recording to the expected size. Never raises.

    ``should_abort``: asked throughout; a reason stops the repair and leaves
    the recording as it was. ``dry_run``: only find the picture."""
    from mousereach.watcher.recording_size import expected_size, fmt, read_frame_size
    path = Path(path)
    expected = expected or expected_size()
    new = path.with_name(path.name + TMP_SUFFIX)
    rect = None
    started_new = False
    try:
        size = read_frame_size(path)
        if size is None:
            raise _Stop(CANNOT_TELL, "its frame size cannot be read")
        if size == expected:
            return Result(RIGHT_SIZE, "already %s; nothing to do" % fmt(size))
        kept = kept_folder(path) / path.name
        if kept.exists():
            raise _Stop(FAILED, "a file of this name is already in the kept-originals "
                                "folder (%s); compare the two by hand" % kept.parent)
        _check_abort(should_abort)
        original = _measure(path)
        _check_abort(should_abort)
        rect, why = find_rectangle(_brightest(path, original["frames"], should_abort),
                                   expected)
        if rect is None:
            raise _Stop(CANNOT_TELL, why)
        x, y, w, h = rect
        found = "%s with the picture at x %d, y %d, %dx%d" % (fmt(size), x, y, w, h)
        if dry_run:
            return Result(WOULD_REPAIR, "%s; would be cut out and scaled to %s"
                          % (found, fmt(expected)), rect)

        try:
            if time.time() - new.stat().st_mtime < TMP_BUSY_S:
                raise _Stop(FAILED, "it is being brought to size right now (%s)" % new.name)
        except FileNotFoundError:
            pass
        # The new file's size is not known ahead: allow generously.
        need = max(4 * path.stat().st_size, 200 * 1000 * 1000)
        free = shutil.disk_usage(path.parent).free
        if free < need:
            raise _Stop(FAILED, "not enough free space: %d MB free, %d MB wanted"
                        % (free // 1000000, need // 1000000))
        started_new = True
        _encode(path, new, rect, expected, should_abort,
                timeout_s=max(3600.0, 6 * original["duration"]))
        _check_abort(should_abort)
        why = _check_new(new, original, expected)
        if why:
            raise _Stop(FAILED, why)

        kept.parent.mkdir(parents=True, exist_ok=True)
        if kept.exists():
            raise _Stop(FAILED, "a file of this name appeared in %s" % kept.parent)
        # Just written = still being worked on: another machine's ``recover``
        # must not step in between the two moves (the check above takes long).
        os.utime(new)
        os.rename(path, kept)
        try:
            os.rename(new, path)
        except OSError:
            os.rename(kept, path)
            raise
        started_new = False
        logger.info("Recording %s brought from %s to %s; the original is kept in %s",
                    _ascii(path.name), fmt(size), fmt(expected), _ascii(kept.parent))
        return Result(REPAIRED, "%s; now %s. The original is kept in %s"
                      % (found, fmt(expected), kept.parent), rect)
    except _Stop as e:
        return Result(e.outcome, _ascii(e.message), rect)
    except Exception as e:
        logger.warning("Recording %s could not be brought to size", _ascii(path.name),
                       exc_info=True)
        return Result(FAILED, _ascii("%s: %s" % (type(e).__name__, e)), rect)
    finally:
        if started_new:
            _remove(new)


def recover(folder, expected: Optional[Tuple[int, int]] = None) -> List[str]:
    """Finish or undo a repair that was stopped after the original had been
    moved and before the new file took its name. Returns the names put back.
    Never raises."""
    from mousereach.watcher.recording_size import expected_size
    done: List[str] = []
    try:
        if folder is None:
            return done
        leftovers = [Path(e.path) for e in os.scandir(folder) if e.name.endswith(TMP_SUFFIX)]
    except OSError:
        return done
    expected = expected or expected_size()
    for new in leftovers:
        try:
            target = new.with_name(new.name[:-len(TMP_SUFFIX)])
            kept = kept_folder(target) / target.name
            # With the recording still under its name, the leftover is a repair
            # still running or one the next repair starts over. A just-written
            # one without it is between another machine's two moves.
            if (target.exists() or not kept.exists()
                    or time.time() - new.stat().st_mtime < TMP_BUSY_S):
                continue
            why = _check_new(new, _measure(kept), expected)
            if target.exists():         # another machine finished it meanwhile
                continue
            if why:
                os.rename(kept, target)
                _remove(new)
                logger.warning("Recording %s: an interrupted repair was undone (%s); the "
                               "original is back", _ascii(target.name), _ascii(why))
            else:
                os.rename(new, target)
                logger.warning("Recording %s: finished an interrupted repair; the original "
                               "is kept in %s", _ascii(target.name), _ascii(kept.parent))
            done.append(target.name)
        except (OSError, _Stop) as e:
            logger.warning("Could not recover %s: %s", _ascii(new.name), _ascii(e))
    return done


# =============================================================================
# BY HAND (the command and the window)
# =============================================================================

def _folders() -> List[Path]:
    """The intake, and the folder finished recordings move to."""
    from mousereach.config import Paths
    out = []
    if Paths.MULTI_ANIMAL_SOURCE:
        out.append(Path(Paths.MULTI_ANIMAL_SOURCE))
    if Paths.ANALYZED_OUTPUT:
        out.append(Path(Paths.ANALYZED_OUTPUT) / "Multi-Animal")
    return out


def locate(name) -> Optional[Path]:
    """The recording named by a file name or a path, or None. A name whose
    repair was interrupted is found too."""
    p = Path(name)
    candidates = [p] if p.parent != Path(".") else []
    candidates += [d / p.name for d in _folders()] + [p]
    for c in candidates:
        if c.is_file() or c.with_name(c.name + TMP_SUFFIX).is_file():
            return c
    return None


def wrong_size_recordings(progress: Optional[Callable[[str], None]] = None) -> List[Path]:
    """Every recording in the intake and the done folder whose frame size is
    not the expected one, and any whose repair was interrupted. Changes
    nothing."""
    from mousereach.watcher.recording_size import expected_size, read_frame_size
    expected, out = expected_size(_config()), []
    for folder in _folders():
        try:
            found = sorted(e.path for e in os.scandir(folder))
            names = [n for n in found if n.lower().endswith((".mkv", ".mp4", ".avi"))
                     and "," in os.path.basename(n)]
        except OSError:
            continue
        if progress:
            progress("Reading the size of %d recordings in %s" % (len(names), folder))
        out += [Path(n) for n in names if read_frame_size(n) not in (None, expected)]
        out += [Path(n[:-len(TMP_SUFFIX)]) for n in found
                if n.endswith(TMP_SUFFIX) and not os.path.exists(n[:-len(TMP_SUFFIX)])]
    return out


def _config():
    try:
        from mousereach.config import WatcherConfig
        return WatcherConfig.load()
    except Exception:
        return None


def _recording_guard(config):
    """The same rule the watcher follows: a recording program stops the work."""
    names = getattr(config, "pause_while_running", None) or []
    whole = getattr(config, "pause_during_recording_hours", False)
    if not names and not whole:
        return None
    from mousereach.watcher.recording_guard import RecordingGuard
    return RecordingGuard(
        names, grace_seconds=getattr(config, "pause_resume_grace_seconds", 120),
        recording_hours=getattr(config, "recording_hours", None),
        recording_days=getattr(config, "recording_days", None),
        whole_window=whole).reason


def _claim_state(name: str) -> dict:
    try:
        from mousereach.watcher.coordination import PipelineCoordinator
        return PipelineCoordinator().get_collage_claim(name) or {}
    except Exception:
        return {}


def _local_db():
    """This machine's watcher database, None when it has none."""
    try:
        from mousereach.watcher.db_location import resolve_watcher_db_path
        from mousereach.watcher.db import WatcherDB
        path = resolve_watcher_db_path()
        return WatcherDB(path) if path.exists() else None
    except Exception:
        return None


def _was_cut(path: Path, claim: dict) -> bool:
    from mousereach.config import Paths
    from mousereach.video_prep.core.collage_provenance import crop_manifest_path
    if Paths.MULTI_ANIMAL_SOURCE and path.parent != Path(Paths.MULTI_ANIMAL_SOURCE):
        if path.parent.name == "Multi-Animal":
            return True
    return claim.get("state") in ("cropped", "archived") or crop_manifest_path(path).is_file()


CUT_NOTE = (" NOTE: this recording was already cut. The single-animal videos made from "
            "the old picture are NOT replaced; the next step is 'Redo a recording...' "
            "(Dashboard, Pipeline Overview tab; mousereach-watch-unresolvable "
            "--forget-recordings).")


def repair_one(name, dry_run: bool = False) -> Tuple[Optional[Path], Result]:
    """``repair`` for a person: finds the recording, leaves alone one that
    another machine is cutting or that is still arriving, and afterwards takes
    it off this machine's list and lets its watcher try it again."""
    path = locate(name)
    if path is None:
        return None, Result(FAILED, "not found in the intake, the done folder or as a path")
    from mousereach.watcher import recording_size
    config = _config()
    expected = recording_size.expected_size(config)
    host = socket.gethostname()
    if not dry_run and path.name in recover(path.parent, expected):
        if recording_size.read_frame_size(path) == expected:
            recording_size.forget_refusal(host, path.name, _local_db())
            return path, Result(REPAIRED, "an interrupted repair was finished. The original "
                                          "is kept in %s" % kept_folder(path))
    if not path.is_file():
        return path, Result(FAILED, "a repair of it was interrupted or is running; in %d "
                                    "minutes run it without --dry-run to finish it"
                                    % (TMP_BUSY_S // 60))
    claim = _claim_state(path.name)
    if claim.get("state") == "cropping" and claim.get("hostname") != host:
        return path, Result(FAILED, "%s is cutting it right now; try again afterwards"
                            % claim.get("hostname"))
    if (recording_size.read_frame_size(path) != expected
            and time.time() - path.stat().st_mtime < SETTLE_S):
        return path, Result(FAILED, "it changed less than %d s ago and may still be "
                                    "arriving; try again shortly" % SETTLE_S)
    cut = _was_cut(path, claim)
    result = repair(path, expected, dry_run=dry_run, should_abort=_recording_guard(config))
    if cut and result.outcome in (REPAIRED, WOULD_REPAIR):
        result.message += CUT_NOTE
    if result.outcome == REPAIRED:
        recording_size.forget_refusal(host, path.name, _local_db())
    return path, result


def repair_many(names, dry_run: bool = False, jobs: int = 2, report=None) -> list:
    """``repair_one`` on each, ``jobs`` at a time. ``report(name, path, result)``
    is called as each finishes. Returns [(name, path, result)] in order."""
    from concurrent.futures import ThreadPoolExecutor

    def one(name):
        try:
            path, result = repair_one(name, dry_run)
        except Exception as e:
            path, result = None, Result(FAILED, _ascii("%s: %s" % (type(e).__name__, e)))
        if report:
            report(name, path, result)
        return name, path, result

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        return list(pool.map(one, names))


# =============================================================================
# COMMAND LINE: mousereach-fix-recording-size
# =============================================================================

def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        prog="mousereach-fix-recording-size",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Bring a multi-animal recording that was recorded SHRUNK, with black bars, back\n"
            "to the right size (1920x1080 unless watcher.collage_expected_size says else).\n"
            "The watcher does the same before it cuts; the window way is the button\n"
            "'Wrong-size recordings...' of the cropping window.\n\n"
            "It changes: the recording (encoded again under the same name).\n"
            "It keeps: the original, unchanged, in Unanalyzed/Multi-Animal_Original_Size.\n"
            "It leaves alone: a recording of the right size, anything it cannot be sure of\n"
            "(it says why), and every single-animal video already cut from a recording.\n"
            "For those, afterwards: 'Redo a recording...' (Dashboard, Pipeline Overview\n"
            "tab) or mousereach-watch-unresolvable --forget-recordings."),
        epilog=("examples:\n"
                "  mousereach-fix-recording-size --all --dry-run\n"
                "  mousereach-fix-recording-size "
                "\"20250101_CNT0101,CNT0102,CNT0103,CNT0104,CNT0105,CNT0106,"
                "CNT0107,CNT0108_P1.mkv\""))
    p.add_argument("recording", nargs="*", help="one or more recordings: file names (looked "
                   "for in the intake and in Analyzed/Multi-Animal) or full paths")
    p.add_argument("--all", action="store_true", help="every recording of the wrong size in "
                   "the intake and in Analyzed/Multi-Animal")
    p.add_argument("--dry-run", action="store_true", help="only say what would be done: the "
                   "picture found, or why it cannot tell. Changes nothing")
    p.add_argument("--jobs", type=int, default=2, help="recordings worked on at once "
                   "(default 2)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if not a.recording and not a.all:
        p.print_usage()
        print("Name one or more recordings, or use --all.")
        return 2
    names = list(a.recording)
    if a.all:
        names += [str(x) for x in wrong_size_recordings(lambda m: print(_ascii(m)))]
    if not names:
        print("No recording of the wrong size was found.")
        return 0

    def report(name, path, result):
        tag = "[OK]" if result.ok else "[FAIL]"
        print("%s %s: %s -- %s" % (tag, _ascii(Path(name).name),
                                   result.outcome.replace("_", " "), _ascii(result.message)))

    done = repair_many(names, a.dry_run, a.jobs, report)
    return 0 if all(r.ok for _, _, r in done) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Recording size: a recording made at the wrong frame size is never cut.

WHAT THIS GUARDS AGAINST
------------------------
A multi-animal recording (a "collage") is a picture of eight cameras in a 4x2
grid, and the cut step takes each animal's video from a FIXED place in that
picture (video_prep/core/cropper.py). Those places are right only for one frame
size. A recording program whose canvas or output size was changed still records
happily, the file looks like any other, and the cut then produces single-animal
videos that show the wrong part of the picture. Nothing about that is visible
until somebody looks at the singles.

Only the FRAME SIZE is checked. What the recording program shows in that frame
(its scenes, sources and box positions) changes from day to day for good
reasons and is not looked at.

THE EXPECTED SIZE
-----------------
CropSettings.COLLAGE_WIDTH x COLLAGE_HEIGHT (1920x1080), unless the setting
``collage_expected_size`` in the ``watcher`` section of
~/.mousereach/config.json says otherwise (text "WIDTHxHEIGHT").

THE INTAKE CHECK (``intake_check``)
-----------------------------------
Run under the shared claim, before a collage is cut:

* right size     -- cut as usual;
* wrong size     -- NOT cut and NOT moved (the recording is irreplaceable; it
                    stays in the intake, untouched). Its row goes to 'failed'
                    with the reason in plain words, so the usual retries and
                    the usual list for a person apply (each retry reads the
                    size again and again does not cut), and it is listed at
                    once in ``<NAS root>/attention/<host>_recording_size.json``;
* size unreadable -- NOT cut this time; asked again later (never at the loop's
                    full speed), and listed for a person when it goes on.

A person releases one on purpose by changing the expected size setting,
restarting the watcher, and running the normal retry of a failed collage. The
cut places do not follow that setting, so it is right only when they fit.

All text written to a terminal or a log is ASCII.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

KIND = "recording_size"                 # one item per collage not cut

# How often a collage whose size cannot be read is asked about again when the
# watcher has no interval of its own.
RETRY_UNREADABLE_S = 600
# Unreadable this many times in one run of the watcher: listed for a person.
LIST_UNREADABLE_AFTER = 3

Size = Tuple[int, int]


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def fmt(size: Size) -> str:
    return "%dx%d" % size


# =============================================================================
# THE EXPECTED SIZE
# =============================================================================

def parse_size(value) -> Optional[Size]:
    """(width, height) from "1920x1080" (or a two-number list), else None."""
    if isinstance(value, str):
        m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", value)
        value = m.groups() if m else None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        w, h = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None
    return (w, h) if w > 0 and h > 0 else None


def expected_size(config=None) -> Size:
    """The size a multi-animal recording must have (see the module text)."""
    from mousereach.config import CropSettings
    default = (CropSettings.COLLAGE_WIDTH, CropSettings.COLLAGE_HEIGHT)
    value = getattr(config, "collage_expected_size", None)
    if not value:
        return default
    size = parse_size(value)
    if size is None:
        logger.warning("Setting watcher.collage_expected_size is not WIDTHxHEIGHT (%s); "
                       "using %s", _ascii(value), fmt(default))
        return default
    return size


# =============================================================================
# THE RECORDING
# =============================================================================

def read_frame_size(path) -> Optional[Size]:
    """The video's frame size from its header, or None when it cannot be read.
    Never raises."""
    try:
        import cv2
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                return None
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        finally:
            capture.release()
    except Exception as e:
        logger.debug("could not read the frame size of %s: %s", _ascii(path), _ascii(e))
        return None
    return size if size[0] > 0 and size[1] > 0 else None


def wrong_size_reason(size: Size, expected: Size) -> str:
    return ("wrong recording size: %s, expected %s -- the recording program's "
            "canvas/output size is wrong. Not cut." % (fmt(size), fmt(expected)))


def intake_check(node, name: str, data: dict) -> Optional[bool]:
    """The check before a cut, for orchestrator._process_collage. ``node`` is
    the watcher, which holds the shared claim on ``name``.

    None: cut it. True: wrong size, recorded, not cut. False: the size could
    not be read, nothing done (the caller reports no progress)."""
    source = Path(data.get("source_path") or "")
    try:
        if not data.get("source_path") or (source.parent.is_dir() and not source.exists()):
            return None                 # the cut step reports a missing file itself
    except OSError:
        pass
    expected = expected_size(getattr(node, "config", None))
    size = read_frame_size(source)
    unreadable = getattr(node, "_size_unreadable", None)
    if unreadable is None:
        unreadable = node._size_unreadable = {}

    if size == expected:
        unreadable.pop(name, None)
        _unlist(node, name)
        return None

    if size is None:
        _release(node, name)
        wait = getattr(node, "_CLAIM_RECHECK_S", RETRY_UNREADABLE_S)
        backoff = getattr(node, "_claim_backoff", None)
        if backoff is None:
            backoff = node._claim_backoff = {}
        backoff[name] = time.monotonic() + wait
        unreadable[name] = unreadable.get(name, 0) + 1
        logger.warning("Collage %s: its frame size cannot be read, so it is not cut now; "
                       "tried again in %d minutes", _ascii(name), wait // 60)
        if unreadable[name] >= LIST_UNREADABLE_AFTER:
            _list(node, name, source, "", expected,
                  "%s: its frame size cannot be read, so it is not cut. It stays in the "
                  "intake folder. Check that the file opens." % _ascii(name))
        return False

    unreadable.pop(name, None)
    why = wrong_size_reason(size, expected)
    logger.warning("Collage %s: %s", _ascii(name), why)
    _release(node, name)
    try:
        node.db.force_collage_state(name, "failed", validation_error=why)
        node.db.log_step(name, "recording_size", "failed", message=why)
    except Exception as e:
        logger.warning("Collage %s: could not record the wrong size (%s)",
                       _ascii(name), _ascii(e))
    _list(node, name, source, fmt(size), expected,
          "%s: %s It stays in the intake folder, untouched. If this size is meant, set "
          "watcher.collage_expected_size on %s, restart its watcher, then retry the "
          "collage (mousereach-watch-reprocess --collage)."
          % (_ascii(name), why, _ascii(node.hostname)))
    return True


def _release(node, name: str) -> None:
    try:
        node.coordinator.release_collage_claim(name, node.hostname)
    except Exception as e:
        logger.debug("could not release the claim on %s: %s", _ascii(name), _ascii(e))


# =============================================================================
# THE LIST FOR A PERSON (watcher/attention.py)
# =============================================================================

def _nas_root():
    from mousereach.config import Paths
    return getattr(Paths, "NAS_ROOT", None)


def _list(node, name: str, source: Path, size: str, expected: Size, says: str) -> None:
    from mousereach.watcher import attention
    item = {"kind": KIND, "needs_person": True, "collage": name, "video_id": None,
            "cohort_id": None, "machine": node.hostname, "size": size,
            "expected": fmt(expected), "path": str(source),
            "flagged_at": datetime.now().isoformat(timespec="seconds"), "says": says}

    def change(items):
        old = next((i for i in items if i.get("collage") == name), None)
        if old and old.get("says") == says:
            return items
        return [i for i in items if i.get("collage") != name] + [item]

    attention.change_list(_nas_root(), node.hostname, KIND, change)


def _unlist(node, name: str) -> None:
    from mousereach.watcher import attention
    attention.change_list(_nas_root(), node.hostname, KIND,
                          lambda items: [i for i in items if i.get("collage") != name])

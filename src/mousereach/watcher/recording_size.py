"""Recording size: a recording of the wrong frame size is never cut as it is.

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
* wrong size     -- when it is the whole picture shrunk with black bars, it is
                    brought to the right size (watcher/recording_repair.py,
                    which keeps the original) and then cut as usual. Otherwise
                    NOT cut and NOT moved (the recording is irreplaceable; it
                    stays in the intake, untouched). Its row goes to 'failed'
                    with the reason in plain words, so the usual retries and
                    the usual list for a person apply (each retry reads the
                    size again and again does not cut), and it is listed at
                    once in ``<NAS root>/attention/<host>_recording_size.json``.
                    A file the repair could not be sure about is remembered and
                    not examined again while it is unchanged;
* size unreadable -- NOT cut this time; asked again later (never at the loop's
                    full speed), and listed for a person when it goes on.

THE SETTINGS CHECK (``periodic_settings_check``)
------------------------------------------------
So that it is put right before anything is recorded, the watcher also reads the
recording program's own settings (OBS: the active profile's base/canvas and
output resolution) at start and every few minutes, also while it is paused.
READ ONLY: nothing there is ever written, locked or created. A difference is a
WARNING, a line in ``<NAS root>/attention/<host>_recording_settings.json`` and
one message on that PC's screen per episode. Settings that are not there or
cannot be read are not an alarm.

A person releases one on purpose by changing the expected size setting,
restarting the watcher, and running the normal retry of a failed collage. The
cut places do not follow that setting, so it is right only when they fit.

All text written to a terminal or a log is ASCII.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

KIND = "recording_size"                 # one item per collage not cut
SETTINGS_KIND = "recording_settings"    # this PC's recording program is set wrong

# Seconds between two looks at the recording program's settings.
CHECK_EVERY_S = 600

# How often a collage whose size cannot be read is asked about again when the
# watcher has no interval of its own.
RETRY_UNREADABLE_S = 600
# Unreadable this many times in one run of the watcher: listed for a person.
LIST_UNREADABLE_AFTER = 3

BOX_TITLE = "Recording size is wrong"
BOX_TEXT = ("The recording program is set to %s (canvas) / %s (output). It must be "
            "%s. Recordings made like this cannot be cut. Fix it in the recording "
            "program: Settings > Video, then record.")
NOTHING_FOUND_LINE = ("Recording size check: no recording program settings found on this "
                      "machine; nothing to check")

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

    None: cut it (a shrunk recording has just been brought to size). True:
    wrong size, recorded, not cut. False: the size could not be read, or a
    recording started during the repair; nothing done (the caller reports no
    progress)."""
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

    sig = _file_sig(source)
    cannot = lasting = _known_refusal(node, name, sig)
    if cannot is None:
        from mousereach.watcher import recording_repair as repair
        result = repair.repair(source, expected, should_abort=lambda: _why_stop(node))
        if result.outcome == repair.REPAIRED:
            logger.warning("Collage %s: %s", _ascii(name), result.message)
            try:
                node.db.log_step(name, "recording_size", "completed", message=result.message)
            except Exception as e:
                logger.debug("could not log the repair of %s: %s", _ascii(name), _ascii(e))
            _unlist(node, name)
            return None
        if result.outcome == repair.ABORTED:
            logger.info("Collage %s: %s", _ascii(name), result.message)
            _release(node, name)
            return False
        cannot = result.message
        # Only "cannot tell" is remembered: a failure may work next time.
        if result.outcome == repair.CANNOT_TELL:
            lasting = cannot
            node._size_cannot_repair = dict(getattr(node, "_size_cannot_repair", {}),
                                            **{name: (sig, cannot)})
    why = "%s Not brought to size: %s" % (why, cannot)
    logger.warning("Collage %s: not brought to size: %s", _ascii(name), _ascii(cannot))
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
          % (_ascii(name), why, _ascii(node.hostname)), sig=sig, cannot=lasting)
    return True


def _why_stop(node) -> Optional[str]:
    """Why the repair must stop now, or None. A recording starting, as for a
    cut; and the stop flag too, which a cut only meets when it is done: a
    repair takes longer than a stop should have to wait, and stopping it loses
    nothing."""
    if node._stop_requested():
        return "the watcher was asked to stop"
    if getattr(getattr(node, "config", None), "pause_while_running", None):
        return node._recording_abort_reason()
    return None


def _file_sig(path: Path) -> Optional[list]:
    """Size and time of a file: unchanged means it need not be examined again."""
    try:
        st = path.stat()
    except OSError:
        return None
    return [st.st_size, int(st.st_mtime)]


def _known_refusal(node, name: str, sig) -> Optional[str]:
    """Why this same file could not be repaired before, from this run or from
    this machine's list (which outlasts a restart), else None."""
    if sig is None:
        return None
    seen = getattr(node, "_size_cannot_repair", {}).get(name)
    if seen and seen[0] == sig:
        return seen[1]
    from mousereach.watcher import attention
    nas = _nas_root()
    for item in attention.read_items(nas) if nas else []:
        if (item.get("collage") == name and item.get("kind") == KIND
                and item.get("machine") == node.hostname and item.get("file_sig") == sig):
            return item.get("cannot_repair")
    return None


def forget_refusal(hostname: str, name: str, db) -> None:
    """After a recording was brought to size: take it off this machine's list
    and, when this machine's watcher had refused it for its size, let it be cut
    again. ``db`` may be None."""
    from mousereach.watcher import attention
    attention.change_list(_nas_root(), hostname, KIND,
                          lambda items: [i for i in items if i.get("collage") != name])
    if db is None:
        return
    try:
        row = db.get_collage(name) or {}
        if (row.get("state") == "failed" and str(row.get("validation_error") or "")
                .startswith("wrong recording size")):
            db.update_collage_state(name, "validated", validation_error=None,
                                    retry_count=0)
            db.log_step(name, "recording_size", "completed",
                        message="brought to the right size; to be cut")
    except Exception as e:
        logger.warning("Collage %s: could not put it back to be cut (%s)",
                       _ascii(name), _ascii(e))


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


def _list(node, name: str, source: Path, size: str, expected: Size, says: str,
          sig: Optional[list] = None, cannot: Optional[str] = None) -> None:
    from mousereach.watcher import attention
    item = {"kind": KIND, "needs_person": True, "collage": name, "video_id": None,
            "cohort_id": None, "machine": node.hostname, "size": size,
            "expected": fmt(expected), "path": str(source),
            "file_sig": sig, "cannot_repair": cannot,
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


# =============================================================================
# THE RECORDING PROGRAM'S SETTINGS (read only)
# =============================================================================

def obs_config_dir() -> Optional[Path]:
    """OBS's settings folder, or None where there is none to look in."""
    if sys.platform != "win32":
        return None
    appdata = os.environ.get("APPDATA")
    return Path(appdata) / "obs-studio" if appdata else None


def _read_ini(path: Path) -> dict:
    """{section: {key: value}} of one of OBS's files, {} when it cannot be
    read. Read by hand: the files may start with a byte-order mark and are not
    strict INI, and a half-written or damaged one must not raise."""
    try:
        with open(path, "rb") as f:
            text = f.read(1000000).decode("utf-8-sig", "replace")
    except OSError as e:
        logger.debug("not read: %s (%s)", _ascii(path), _ascii(e))
        return {}
    out: dict = {}
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = out.setdefault(line[1:-1], {})
        elif section is not None and "=" in line:
            key, value = line.split("=", 1)
            section[key.strip()] = value.strip()
    return out


def _read_profile(folder: Path) -> Optional[dict]:
    """{name, base, output} of one profile folder, None when it does not say
    both sizes."""
    ini = _read_ini(folder / "basic.ini")
    video = ini.get("Video", {})
    base = parse_size((video.get("BaseCX"), video.get("BaseCY")))
    output = parse_size((video.get("OutputCX"), video.get("OutputCY")))
    if base is None or output is None:
        return None
    return {"name": ini.get("General", {}).get("Name") or folder.name,
            "base": base, "output": output}


def read_profiles(root) -> list:
    """The active profile of the settings folder ``root``; every profile when
    which one is active cannot be told. [] when there is nothing readable.
    Never raises."""
    try:
        if root is None or not Path(root).is_dir():
            return []
        root = Path(root)
        active: dict = {}
        # user.ini is where newer versions keep it; an older global.ini beside
        # it can be out of date, so it is asked second.
        for name in ("user.ini", "global.ini"):
            basic = _read_ini(root / name).get("Basic", {})
            if basic.get("ProfileDir") or basic.get("Profile"):
                active = basic
                break
        profiles = root / "basic" / "profiles"
        for folder in (active.get("ProfileDir"), active.get("Profile")):
            if folder and (profiles / folder / "basic.ini").is_file():
                one = _read_profile(profiles / folder)
                return [one] if one else []
        if not profiles.is_dir():
            return []
        every = [p for p in (_read_profile(d) for d in sorted(profiles.iterdir())
                             if d.is_dir()) if p]
        named = [p for p in every if p["name"] == active.get("Profile")]
        return named or every
    except Exception as e:
        logger.debug("could not read the recording program's settings: %s", _ascii(e))
        return []


def settings_line(profile: dict, expected: Size) -> str:
    ok = profile["base"] == expected and profile["output"] == expected
    return ("Recording size check: recording program profile '%s' base %s, output %s, "
            "expected %s -- %s" % (_ascii(profile["name"]), fmt(profile["base"]),
                                   fmt(profile["output"]), fmt(expected),
                                   "OK" if ok else "WRONG"))


def periodic_settings_check(node) -> None:
    """For the watcher's loop (``node`` is the watcher): at its first call, and
    then every CHECK_EVERY_S, check the recording program's settings and take
    finished collages off this machine's list. Never raises."""
    try:
        now = time.monotonic()
        last = getattr(node, "_size_check_at", None)
        if last is not None and now - last < CHECK_EVERY_S:
            return
        node._size_check_at = now
        config = getattr(node, "config", None)
        if getattr(config, "recording_size_check", True):
            _check_settings(node, expected_size(config), starting=last is None)
        elif last is None:
            logger.info("Recording size check: off (watcher.recording_size_check is false)")
        _on_share(_prune, node)
    except Exception as e:
        logger.debug("recording size check: %s", _ascii(e))


def _on_share(fn, *args):
    """A shared-drive call with a time limit: this runs in the watcher's loop."""
    from mousereach import shared_drive
    return shared_drive.call_bounded(fn, *args, timeout=shared_drive.STATUS_WRITE_TIMEOUT_S,
                                     what="recording size list")


def _check_settings(node, expected: Size, starting: bool) -> None:
    profiles = read_profiles(obs_config_dir())
    if starting:
        for profile in profiles:
            logger.info(settings_line(profile, expected))
        if not profiles:
            logger.info(NOTHING_FOUND_LINE)
    if not profiles:
        return
    wrong = [p for p in profiles if p["base"] != expected or p["output"] != expected]
    if wrong:
        _raise_alert(node, wrong[0], expected)
    else:
        _clear_alert(node, profiles[0], expected)


def _raise_alert(node, profile: dict, expected: Size) -> None:
    from mousereach.watcher import attention, record_notice
    base, output = fmt(profile["base"]), fmt(profile["output"])
    says = ("%s: the recording program is set to %s (canvas) / %s (output), profile '%s'. "
            "It must be %s. Recordings made like this cannot be cut. Fix it on that PC in "
            "the recording program: Settings > Video."
            % (_ascii(node.hostname), base, output, _ascii(profile["name"]), fmt(expected)))
    if not getattr(node, "_size_settings_wrong", False):
        node._size_settings_wrong = True
        logger.warning(settings_line(profile, expected))
        record_notice.notify(BOX_TITLE, BOX_TEXT % (base, output, fmt(expected)))
    nas = _nas_root()
    if not nas or says == getattr(node, "_size_alert_says", None):
        return
    item = {"kind": SETTINGS_KIND, "needs_person": True, "video_id": None,
            "cohort_id": None, "machine": node.hostname,
            "profile": _ascii(profile["name"]), "base": base, "output": output,
            "expected": fmt(expected),
            "flagged_at": datetime.now().isoformat(timespec="seconds"), "says": says}
    if _on_share(attention.write_list, nas, node.hostname, SETTINGS_KIND, [item]):
        node._size_alert_says = says


def _listed(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8")).get("items"))
    except FileNotFoundError:
        return False


def _clear_alert(node, profile: dict, expected: Size) -> None:
    """Take back an alert of this run, or one an earlier run left."""
    from mousereach.watcher import attention, record_notice
    nas = _nas_root()
    was_wrong = getattr(node, "_size_settings_wrong", False)
    if was_wrong:
        record_notice.dismiss(BOX_TITLE)
    listed = bool(nas) and _on_share(
        _listed, Path(nas) / "attention" / ("%s_%s.json" % (node.hostname, SETTINGS_KIND)))
    if not (was_wrong or listed):
        return
    if listed and not _on_share(attention.write_list, nas, node.hostname, SETTINGS_KIND, []):
        return                          # tried again at the next check
    node._size_settings_wrong = False
    node._size_alert_says = None
    logger.info("Recording size check: the recording program's settings are right again "
                "(profile '%s', %s)", _ascii(profile["name"]), fmt(expected))


def _prune(node) -> None:
    """Take off this machine's list the collages that need no line any more:
    the file left the intake, or its row says it was cut or set aside."""
    from mousereach.watcher import attention
    nas = _nas_root()
    if not nas:
        return

    expected = expected_size(getattr(node, "config", None))
    repaired = []

    def wanted(item) -> bool:
        path = Path(item.get("path") or "")
        try:
            if item.get("path") and path.parent.is_dir() and not path.exists():
                return False
        except OSError:
            pass
        try:
            row = node.db.get_collage(item.get("collage")) or {}
        except Exception:
            return True
        if row.get("state") in ("cropped", "archived", "recording_issue"):
            return False
        # Brought to size by a person, perhaps on another machine.
        sig = item.get("file_sig")
        if sig and _file_sig(path) not in (None, sig) and read_frame_size(path) == expected:
            repaired.append(item.get("collage"))
            return False
        return True

    attention.change_list(nas, node.hostname, KIND,
                          lambda items: [i for i in items if wanted(i)])
    for name in set(repaired):
        forget_refusal(node.hostname, name, node.db)

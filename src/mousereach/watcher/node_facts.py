"""What a node says about itself in its status report, beyond what it is doing: which code it runs, which chain and environment its added steps use,
how much room its local drives have, and until when it is paused.

WHY THIS EXISTS
    The status report (node_status.py) said "working" and what was in hand, but not WHICH CODE was working. A node that was never updated kept filing
    with old code and looked exactly like the others; a drive filling up was seen only when a copy failed. Other machines, and the lab's watchdog, can
    only read files, so each node writes these facts where they can be read:

      commit            the git commit of the code this process imported (code_commit)
      package_version   mousereach.__version__
      chain_sha256      the sha256 of the added steps' chain hash list ("" when this node has no chain)
      env_fingerprint   the sha256 of the package list of the chain's environment ("" when not known)
      free_gb           {"C:": 1544.2, ...}: free space of each local fixed drive, in GB
      paused_until      when the recording-hours pause this node is in ends (ISO time), or None

Every function here answers "not known" (None or "") instead of raising: a status report must never stop the node it reports on. ASCII only.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# The file a deploy writes into a runtime copy that is not a git clone (the processing server's): the commit it was made from, on its first line.
DEPLOYED_COMMIT_FILE = "DEPLOYED_COMMIT"


def code_root() -> Optional[Path]:
    """The folder that holds ``src/mousereach`` of the code this process imported (a git clone, or a deployed copy of one), or None."""
    try:
        import mousereach
        pkg = Path(mousereach.__file__).resolve().parent
        return pkg.parent.parent if pkg.parent.name == "src" else pkg.parent
    except Exception:
        return None


def _git_dir(root: Path) -> Optional[Path]:
    g = root / ".git"
    if g.is_dir():
        return g
    if g.is_file():                             # a worktree: "gitdir: <path>"
        text = g.read_text(encoding="utf-8", errors="replace").strip()
        if text.lower().startswith("gitdir:"):
            d = Path(text.split(":", 1)[1].strip())
            return d if d.is_absolute() else (root / d)
    return None


def _read_ref(git_dir: Path, ref: str) -> str:
    for base in (git_dir, _common_dir(git_dir)):
        f = base / ref
        if f.is_file():
            return f.read_text(encoding="ascii", errors="replace").strip()
        packed = base / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="ascii", errors="replace").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    return ""


def _common_dir(git_dir: Path) -> Path:
    c = git_dir / "commondir"
    if c.is_file():
        rel = c.read_text(encoding="utf-8", errors="replace").strip()
        return (git_dir / rel) if not Path(rel).is_absolute() else Path(rel)
    return git_dir


def code_commit(root: Optional[Path] = None) -> str:
    """The commit of the code in ``root`` (default: the code this process imported), or "" when it cannot be told.

    A deployed copy carries it in DEPLOYED_COMMIT (written by the deploy); a git clone is read from its .git folder directly -- HEAD, then the branch
    file or packed-refs -- without starting git: this runs inside a watcher, on machines where git may not be on the path, and a clone on a share
    makes git refuse ("dubious ownership") where a file read just works."""
    try:
        root = Path(root) if root is not None else code_root()
        if root is None:
            return ""
        f = root / DEPLOYED_COMMIT_FILE
        if f.is_file():
            words = f.read_text(encoding="ascii", errors="replace").split()
            return words[0] if words else ""
        g = _git_dir(root)
        if g is None:
            return ""
        head = (g / "HEAD").read_text(encoding="ascii", errors="replace").strip()
        if head.startswith("ref:"):
            return _read_ref(g, head.split(":", 1)[1].strip())
        return head
    except Exception:
        return ""


def package_version() -> str:
    try:
        import mousereach
        return str(mousereach.__version__)
    except Exception:
        return ""


def local_drives() -> list:
    """The roots of this machine's local fixed drives ("C:\\\\", ...). On a system that is not Windows: ["/"]."""
    if os.name != "nt":
        return ["/"]
    try:
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        out = []
        for i in range(26):
            if mask & (1 << i):
                root = "%s:\\" % chr(65 + i)
                if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) == 3:       # DRIVE_FIXED
                    out.append(root)
        return out
    except Exception:
        return []


def free_gb_of(path) -> Optional[float]:
    """Free space, in GB, of the drive that holds ``path`` (the nearest folder that exists), or None when it cannot be read."""
    try:
        p = Path(path)
        while not p.exists() and p.parent != p:
            p = p.parent
        return round(shutil.disk_usage(str(p)).free / 1e9, 1)
    except Exception:
        return None


def free_gb() -> Dict[str, float]:
    """``{"C:": free GB, ...}`` for every local fixed drive that answers."""
    out = {}
    for root in local_drives():
        gb = free_gb_of(root)
        if gb is not None:
            out[root.rstrip("\\/") or root] = gb
    return out


def too_little_room(path, min_free_gb) -> Optional[str]:
    """None when the drive of ``path`` has at least ``min_free_gb`` GB free (or the limit is off: 0 or unset, or the space cannot be read); else one
    sentence saying how much is free and what is asked.

    WHY "cannot be read" is not a refusal: a drive that does not answer fails the copy that follows with its own error; refusing work on a guess
    would stop a node for a fault of the question, not of the disk."""
    try:
        limit = float(min_free_gb or 0)
    except (TypeError, ValueError):
        limit = 0.0
    if limit <= 0:
        return None
    gb = free_gb_of(path)
    if gb is None or gb >= limit:
        return None
    drive = os.path.splitdrive(str(path))[0] or str(path)
    return ("only %.1f GB free on %s, less than the %.0f GB this machine keeps free (watcher.min_free_gb); free some space there"
            % (gb, drive, limit))


def paused_until(config, now: Optional[datetime] = None) -> Optional[str]:
    """When the recording-hours pause this node is in ends, as an ISO time, or None when it is not in one (no whole-window pause configured, outside
    the hours, not a recording day) -- a pause by hand or for an open recording program has no known end."""
    try:
        from mousereach.watcher.recording_guard import parse_days, parse_hours, within_hours
        if not getattr(config, "pause_during_recording_hours", False):
            return None
        window = parse_hours(getattr(config, "recording_hours", None))
        days = parse_days(getattr(config, "recording_days", None))
        now = now or datetime.now()
        if window is None:
            if days is None or now.weekday() not in days:
                return None
            end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            return end.isoformat(timespec="seconds")
        if not within_hours(window, now):
            return None
        start, stop = window
        minute = now.hour * 60 + now.minute
        # the day the window that holds "now" started on
        began = now if (start < stop or minute >= start) else now - timedelta(days=1)
        if days is not None and began.weekday() not in days:
            return None
        end = began.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=stop if start < stop else stop + 24 * 60)
        return end.isoformat(timespec="seconds")
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------------------------------------ the report
_slow: Dict[str, str] = {}
_slow_started = False
_free: tuple = (0.0, {})
FREE_EVERY_S = 300.0


def _read_slow() -> None:
    """The facts that cost a subprocess or a read of the share (the chain's hash list, the package list of its environment): read once per process,
    on a thread of their own, so a status write never waits for them."""
    try:
        from mousereach import added_steps
        from mousereach.added_steps import runner
        cfg = added_steps.settings()
        if cfg.get("chain_dir"):
            _slow["chain_sha256"] = runner.hash_label(cfg)
            _slow["env_fingerprint"] = runner.env_fingerprint(cfg)
        else:
            _slow["chain_sha256"] = _slow["env_fingerprint"] = ""
    except Exception as e:
        logger.debug("node facts: the chain's hash and environment could not be read: %s", e)


def report(config=None) -> dict:
    """The fields above, for node_status.write's ``extra``. Never raises, never waits: the chain hash and the environment fingerprint appear once
    their one read has finished (a few seconds after the first report); free space is read at most every FREE_EVERY_S."""
    global _slow_started, _free
    out = {}
    try:
        out["commit"] = _slow.setdefault("commit", code_commit())
        out["package_version"] = package_version()
        if not _slow_started:
            _slow_started = True
            threading.Thread(target=_read_slow, name="node-facts", daemon=True).start()
        out["chain_sha256"] = _slow.get("chain_sha256", "")
        out["env_fingerprint"] = _slow.get("env_fingerprint", "")
        now = time.monotonic()
        if not _free[1] or now - _free[0] >= FREE_EVERY_S:
            _free = (now, free_gb())
        out["free_gb"] = dict(_free[1])
        out["paused_until"] = paused_until(config) if config is not None else None
    except Exception as e:
        logger.debug("node facts: %s", e)
    return out

"""Is this machine ready for pipeline work?

WHY. A machine that analyses videos needs things that are not part of the
code: the shared drive, the shared lab settings, the frozen chain of the added
outcome and reach steps and the programs that start it, a configured external
database. A step whose input is missing records "could not run" and the video
goes on without it: the results are silently worse than another machine's. So
the machine asks first, and while anything REQUIRED is missing it takes no
pipeline work at all (posing is a different program and goes on).

WHAT IS REQUIRED follows what this machine is set up to use: the added steps'
inputs only when the settings have an ``added_steps`` section that is switched
on, the external database only when one is configured. A lab that uses neither
is ready with its shared drive alone.

``check`` lists every input as present or missing; ``ReadinessGate`` is what a
watcher asks before it starts work (cached: verifying the chain reads every
file of it) and keeps the "Needs your attention" list
``attention/<host>_not_ready.json``. By hand: ``mousereach-watch-status
--ready``.

ASCII-only console output (Windows cp1252).
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# How long an answer is kept before the inputs are looked at again.
RECHECK_S = 600.0
NOT_READY = "not ready for pipeline work"
ATTENTION_KIND = "not_ready"


def _item(name: str, present: bool, detail: str = "", required: bool = True) -> dict:
    return {"name": name, "required": required, "present": bool(present), "detail": str(detail)}


def _exists(path) -> bool:
    try:
        return Path(path).exists()
    except OSError:
        return False


def _missing_programs(command) -> List[str]:
    """The programs of a configured command line that this machine has not."""
    if not command:
        return ["(no command named)"]
    command = [command] if isinstance(command, str) else [str(c) for c in command]
    missing = []
    for k, part in enumerate(command):
        if Path(part).suffix.lower() not in (".exe", ".cmd", ".bat") and k:
            continue
        if Path(part).is_absolute():
            if not _exists(part):
                missing.append(part)
        elif k == 0 and not shutil.which(part):
            missing.append(part)
    return missing


def _creatable(folder) -> bool:
    """``folder`` is there, or can be made (its drive and a parent exist)."""
    p = Path(folder)
    for candidate in [p, *p.parents]:
        if _exists(candidate):
            return candidate.is_dir()
    return False


def _added_steps_items(settings: dict) -> List[dict]:
    from mousereach.added_steps import runner
    if not settings or settings.get("run_in_normal_processing", True) is False:
        return [_item("added outcome and reach steps", True, "not used on this machine",
                      required=False)]
    out = []
    why = runner.preflight(settings)
    out.append(_item("added steps: frozen chain and its inputs", why is None,
                     why or settings.get("chain_dir", "")))
    for key, label in (("python", "added steps: program that starts the chain"),
                       ("score_python", "added steps: program of the last stage")):
        if key == "score_python" and not settings.get(key):
            continue
        missing = _missing_programs(settings.get(key))
        out.append(_item(label, not missing,
                         "not on this machine: " + ", ".join(missing) if missing else ""))
    if settings.get("run_root"):
        out.append(_item("added steps: working folder", _creatable(settings["run_root"]),
                         settings["run_root"]))
    for listed in settings.get("video_lists") or []:
        out.append(_item("added steps: video list", _exists(listed), listed))
    return out


def check(config) -> List[dict]:
    """Every input of pipeline work on this machine: ``{"name", "required",
    "present", "detail"}``. Reads only (the chain's own check puts back a
    missing small input of the chain, as a run does). Never raises."""
    from mousereach import config as settings_module
    from mousereach.config import Paths
    out: List[dict] = []

    def guarded(name, fn):
        try:
            got = fn()
        except Exception as e:
            got = _item(name, False, "could not be checked: %s" % e)
        out.extend(got if isinstance(got, list) else [got])

    def shared_drive():
        root = Paths.NAS_ROOT
        if not root:
            return _item("shared pipeline folder", False, "nas_root is not set", required=False)
        return _item("shared pipeline folder", Path(root).is_dir(), root)

    def lab_settings():
        try:
            settings_module.load_lab_config(strict=True)
        except Exception as e:
            return _item("shared lab settings", False, e)
        return _item("shared lab settings", True)

    def database():
        if getattr(config, "db_path", None):
            return _item("watcher database", _creatable(Path(config.db_path).parent),
                         config.db_path)
        from mousereach.watcher.db_location import resolve_watcher_db_path
        return _item("watcher database", True, resolve_watcher_db_path())

    def shared_record():
        record = Path(Paths.NAS_ROOT) / "watcher_central.db" if Paths.NAS_ROOT else None
        if record is None or not record.exists():
            return _item("shared record", True, "none yet", required=False)
        with open(record, "rb") as f:          # access only; the database is not opened
            f.read(1)
        return _item("shared record", True, record)

    def external_database():
        path = settings_module.central_db_path()
        if not path:
            return _item("external database", True, "none configured", required=False)
        return _item("external database", _exists(path), path)

    def added():
        from mousereach import added_steps
        return _added_steps_items(added_steps.settings())

    for name, fn in (("shared pipeline folder", shared_drive),
                     ("shared lab settings", lab_settings),
                     ("watcher database", database),
                     ("shared record", shared_record),
                     ("external database", external_database),
                     ("added outcome and reach steps", added)):
        guarded(name, fn)
    return out


def missing(items: List[dict]) -> List[dict]:
    return [i for i in items if i["required"] and not i["present"]]


def reason_of(items: List[dict]) -> Optional[str]:
    """None when ready, else one line naming what is missing."""
    gone = missing(items)
    if not gone:
        return None
    text = "; ".join("%s (%s)" % (i["name"], i["detail"]) if i["detail"] else i["name"]
                     for i in gone)
    return ("%s, missing: %s" % (NOT_READY, text)).encode("ascii", "replace").decode("ascii")


def lines(items: List[dict]) -> List[str]:
    """One printable line per input."""
    out = []
    for i in items:
        mark = "present" if i["present"] else ("MISSING" if i["required"] else "not set")
        text = "  [%s] %s%s" % (mark, i["name"], " -- " + i["detail"] if i["detail"] else "")
        out.append(text.encode("ascii", "replace").decode("ascii"))
    return out


class ReadinessGate:
    """What one watcher asks before it starts pipeline work."""

    def __init__(self, config, hostname: str, recheck_s: float = RECHECK_S,
                 clock=time.monotonic, checker=check):
        self.config = config
        self.hostname = hostname
        self.recheck_s = recheck_s
        self._clock = clock
        self._check = checker
        self._at = None
        self._reason = None
        self._listed = None

    def reason(self) -> Optional[str]:
        """None when ready, else why not. Never raises."""
        now = self._clock()
        if self._at is not None and now - self._at < self.recheck_s:
            return self._reason
        try:
            items = self._check(self.config)
            self._reason = reason_of(items)
            self._list(missing(items))
        except Exception as e:
            logger.warning("Could not check whether this machine is ready: %s", e)
            return self._reason
        self._at = now
        return self._reason

    def _list(self, gone: List[dict]) -> None:
        """Keep this machine's attention list equal to what is missing."""
        names = [(i["name"], i["detail"]) for i in gone]
        if names == self._listed:
            return
        from mousereach.config import Paths
        if not Paths.NAS_ROOT:
            return
        from mousereach.watcher.attention import write_list
        says = [{"kind": ATTENTION_KIND, "needs_person": True,
                 "says": ("%s takes no pipeline work: %s is missing%s."
                          % (self.hostname, i["name"],
                             " (%s)" % i["detail"] if i["detail"] else ""))}
                for i in gone]
        if write_list(Paths.NAS_ROOT, self.hostname, ATTENTION_KIND, says):
            self._listed = names

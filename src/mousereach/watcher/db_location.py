"""Where the watcher database lives -- the ONE resolver every command shares.

WHY THIS IS ITS OWN MODULE
--------------------------
A node may point the watcher at a database other than the default through
``db_path`` in the ``watcher`` section of ~/.mousereach/config.json (set
because SQLite over a network share loses writes). The daemon honours that
override, so the override IS the live database; the default
``<processing_root>/watcher.db`` beside it is then a decoy that may still
exist, with the full schema and stale or zero rows.

Anything that opens ``WatcherDB()`` bare gets the default, not the override.
mousereach-route-to-queue did exactly that: every video it moved into a review
queue had its state written to the unused decoy, so the live database never
learned of the move and the log said "Disk and DB now disagree" for every
video. The correct resolver already existed, but inside watcher/cli.py, where
it also prints -- so other modules did not reuse it. It lives here now, with
no side effects, and cli._resolve_db_path delegates to it. The watcher
itself (mousereach-watch and the Watcher Control panel's Start and Run Once)
uses it too, so the daemon and every tool always name the same file.

The rule, in order:
  1. the settings file cannot be read, or this login has none at all ->
     REFUSE (WatcherDbUnnamed), naming the file and the problem;
  2. the configured ``watcher.db_path`` when set -- the file the daemon writes;
  2b. no ``watcher.db_path`` in this login's settings, but the lab profile
     for THIS machine (matched by its hostname in lab_profiles.json) names
     one -> that file, with a log warning saying so (machine_watcher_db_path).
     A second person's login on the server (a reviewer set up later) has its
     own settings file and often no db_path; without this its review window
     could not record a single queue move. The login's own file is never
     edited;
  3. a machine configured as ``processing_server`` with no ``db_path`` ->
     REFUSE (WatcherDbUnnamed): the processing server's watcher database must
     be named in the settings of every login that works with it;
  4. otherwise ``<processing_root>/watcher.db`` -- the daemon's own default on
     a GPU PC (``dlc_pc``) and on a single machine (``standalone``, whose
     setup names it explicitly anyway; its posing half keeps a second file,
     ``watcher_posing.db``, that no tool reads -- watcher/standalone.py). An unconfigured processing root raises
     ConfigurationError (from require_processing_root), whose message names
     the setup command.

KNOWN LEFTOVER (rule 4). WatcherConfig defaults a missing ``watcher.mode`` to
``dlc_pc``, so a login whose settings file exists but names no mode lands
here, not in rule 3, and gets the default file without a refusal -- on the
processing server, the old decoy. Refusing a mode-less login would also stop
a GPU PC (its watcher included) whose settings never named a mode, so that
needs a decision first; until then the operator docs require every
processing-server login to carry ``watcher.mode`` = ``processing_server`` as
well as ``watcher.db_path``.

WHY REFUSE INSTEAD OF FALLING BACK (rules 1 and 3). A login with no settings
file at all gets its processing folder from the machine-wide environment
variable, and nothing about which database the watcher uses; the default file
under that folder is a guess, so it is refused like an unreadable file. Every Windows login on a
machine has its own settings file, but they share the processing folder. A
login whose settings cannot be read, or whose settings say "processing
server" without naming the database (a reviewer's login set up from a
profile, say), must not get ``<processing_root>/watcher.db`` -- on a server
whose watcher writes an overridden file, an old decoy. Commands run from that
login (crystallize, uncrystallize, process-animal, the dashboard's Reprocess
outdated) then read and wrote the decoy without a word: a publication lock
or an 'outdated' mark the watcher never sees. "Which database" cannot be
guessed, so the answer is a refusal that says what to fix -- unless the
lab profile for this very machine (matched by hostname) names it (rule 2b):
that is the lab's own record of this machine's watcher, not a guess.
"""
import logging
from pathlib import Path
from typing import Optional, Tuple

from mousereach.settings_file import ConfigurationError


# The machine's own watcher database, for a login whose settings do not name
# it (rule 2b in the module docstring). Said once per process, per file.
_MACHINE_DB_REPORTED = set()


def machine_watcher_db_path() -> Tuple[Optional[Path], Optional[str]]:
    """``(path, source)``: the watcher database the lab's profile for THIS
    machine names (``defaults.watcher.db_path`` of the profile whose
    ``match.hostname`` is this computer's name), or ``(None, None)``.

    WHY: every Windows login on a machine has its own settings file, but the
    machine has one watcher. A second person's login (a reviewer set up later)
    may have no ``watcher.db_path``, and its review window then could not
    record a single queue move in the watcher's database. The lab profiles
    file is where the lab writes down each machine's settings once; a profile
    matched by this computer's NAME is a statement about this machine, not a
    guess, so its ``db_path`` is the file the watcher here writes. A profile
    matched only by drive letters is not used: two PCs can share a layout.

    Looked for where mousereach-setup looks (MOUSEREACH_LAB_PROFILES, then
    ~/.mousereach/lab_profiles.json, then beside the setup module), and then
    as ``lab_profiles.json`` in the login's ``nas_root`` -- the shared folder
    every login has, so a login without the environment variable still finds
    the lab's file. Never raises; reads only."""
    import socket
    try:
        host = socket.gethostname().lower()
    except Exception:
        return None, None
    profiles, cand = _lab_profiles()
    for prof in profiles:
        wanted = (prof.get("match") or {}).get("hostname")
        names = [wanted] if isinstance(wanted, str) else list(wanted or [])
        if host not in {str(n).lower() for n in names}:
            continue
        db = ((prof.get("defaults") or {}).get("watcher") or {}).get("db_path")
        if db:
            return Path(db), (f"the lab profile '{prof.get('name', '?')}' for this "
                              f"machine in {cand}")
    return None, None


def _lab_profiles() -> Tuple[list, Optional[Path]]:
    """``(profiles, file)`` of the lab's profiles file as this login finds it:
    where mousereach-setup looks, then ``lab_profiles.json`` in the login's
    ``nas_root``. The first file that can be read is the lab's (files are not
    mixed). ``([], None)`` when there is none. Never raises; reads only."""
    import json
    candidates = []
    try:
        from mousereach.setup.wizard import lab_profiles_candidates
        candidates.extend(lab_profiles_candidates())
    except Exception:
        pass
    try:
        from mousereach.config import _load_config
        nas = (_load_config() or {}).get("nas_root")
        if nas:
            candidates.append(Path(nas) / "lab_profiles.json")
    except Exception:
        pass
    for cand in candidates:
        try:
            if not Path(cand).is_file():
                continue
            with open(cand, "r", encoding="utf-8") as f:
                profiles = (json.load(f) or {}).get("profiles", [])
            return [p for p in profiles if isinstance(p, dict)], Path(cand)
        except Exception:
            continue
    return [], None


def reprocessing_authority(config, mode: Optional[str] = None) -> Tuple[bool, str]:
    """``(yes, why)``: does this machine run the version scan and publish
    re-pose requests. Only one machine of a lab may.

    ``watcher.handles_reprocessing`` (true/false) decides when set. Unset, the
    lab profiles file does: a profile with ``defaults.watcher.mode``
    ``processing_server`` names the machine that does it.

      * no such profile (or no file): this machine does it;
      * this machine is the one it names: it does it;
      * another machine is named: this one does not. Except a machine running
        as ``processing_server`` that no profile lists at all, which is taken
        to be the server under a name the file does not have.

    ``mode`` is the program asking (default ``config.mode``). A profile still
    carrying the template's ``<...>`` hostname does not count: a lab with one
    PC that copied the whole example has no server. Never raises; reads
    only."""
    explicit = getattr(config, "handles_reprocessing", None)
    if explicit is not None:
        return bool(explicit), "watcher.handles_reprocessing in this machine's settings"
    mode = mode or getattr(config, "mode", None)
    try:
        import socket
        host = socket.gethostname().lower()
        profiles, cand = _lab_profiles()
        server, listed = None, False
        for prof in profiles:
            wanted = (prof.get("match") or {}).get("hostname")
            names = [wanted] if isinstance(wanted, str) else list(wanted or [])
            names = [str(n).lower() for n in names]
            is_server = (((prof.get("defaults") or {}).get("watcher") or {}).get("mode")
                         == "processing_server")
            if host in names:
                listed = True
                if is_server:
                    return True, f"this machine is the processing server in {cand}"
            if is_server and names and not any(n.startswith("<") for n in names):
                server = f"the lab profile '{prof.get('name', '?')}' in {cand}"
        if server and (listed or mode != "processing_server"):
            return False, f"the lab has a processing server ({server}), which does it"
        return True, "the lab profiles name no other processing server for this machine"
    except Exception as e:
        logging.getLogger(__name__).warning(
            "Could not tell from the lab profiles whether the lab has a processing "
            "server (%s)", e)
        return True, "the lab profiles could not be read"


class WatcherDbUnnamed(ConfigurationError):
    """This login's settings do not say which watcher database the watcher on
    this machine uses (the settings file cannot be read or does not exist, or a processing
    server's settings name no ``watcher.db_path``). The message says what to
    fix. Distinct from "named, but the file is not there", which is a machine
    whose watcher never ran (the tools used on their own)."""


def _settings_file_name() -> str:
    try:
        from mousereach.config import config_file_path
        return str(config_file_path())
    except Exception:
        return "~/.mousereach/config.json"


def resolve_watcher_db_path() -> Path:
    """The watcher database this node's daemon writes to. Does not print,
    does not open or create the file. Raises WatcherDbUnnamed when this
    login's settings cannot say which file that is (module docstring)."""
    from mousereach.config import WatcherConfig, require_processing_root
    try:
        cfg = WatcherConfig.load()
    except Exception as e:
        raise WatcherDbUnnamed(
            f"the MouseReach settings of this login ({_settings_file_name()}) could "
            f"not be read ({e}), so which watcher database this machine uses cannot "
            f"be told. Fix the settings file (or run mousereach-setup); nothing was "
            f"read from or written to any watcher database.") from e
    if (getattr(cfg, "source_file", None) is not None
            and getattr(cfg, "source_mtime", 0) is None):
        # WatcherConfig.load() found no settings file for this login.
        raise WatcherDbUnnamed(
            f"this login has no MouseReach settings file ({_settings_file_name()}), so "
            f"which watcher database this machine uses cannot be told. Run "
            f"mousereach-setup in this login (on the processing server, set "
            f"watcher.db_path to the file the watcher writes); nothing was read from or "
            f"written to any watcher database.")
    if cfg.db_path:
        return Path(cfg.db_path)
    machine_db, source = machine_watcher_db_path()
    if machine_db is not None:
        key = str(machine_db)
        if key not in _MACHINE_DB_REPORTED:
            _MACHINE_DB_REPORTED.add(key)
            logging.getLogger(__name__).warning(
                "This login's MouseReach settings (%s) name no watcher.db_path; "
                "using this machine's watcher database %s, from %s. The login's "
                "settings file was not changed.", _settings_file_name(), machine_db, source)
        return machine_db
    if (cfg.mode or "") == "processing_server":
        raise WatcherDbUnnamed(
            f"the MouseReach settings of this login ({_settings_file_name()}) say this "
            f"machine is the processing server but name no watcher database "
            f"(watcher.db_path). Every login on the processing server must name the "
            f"database its watcher writes: copy watcher.db_path from the settings of "
            f"the login that runs the watcher (mousereach-watch-status there prints it on "
            f"its first line, [watcher db]), "
            f"or set it with the Watcher Control panel's settings, or name it once for "
            f"every login as watcher.db_path in this machine's profile in the lab "
            f"profiles file (lab_profiles.json, matched by hostname). On a new machine "
            f"where no pass has run yet, set watcher.db_path to the file the watcher "
            f"should create (for example <processing folder>/watcher.db) in every login, "
            f"then press 'Run the pipeline now' on the Run Pipeline tab (or start the "
            f"watcher); the first pass makes the file. Nothing was read "
            f"from or written to <processing folder>/watcher.db, which may be an old "
            f"copy the watcher does not use.")
    return require_processing_root() / "watcher.db"


def watcher_db_unnamed_reason() -> Optional[str]:
    """None when this login can name its watcher database (whether or not the
    file exists), else the reason it cannot. Never raises.

    For callers that treat "no watcher database" as "a machine that does not
    run the watcher" and carry on with the files alone: they must first ask
    this, because "cannot tell which database" is not "no database" -- the
    row that would refuse them may be in a database they cannot name.

    Only WatcherDbUnnamed counts. A machine with no processing folder
    configured at all (ConfigurationError from require_processing_root) runs
    no watcher, so it has no watcher database to name; callers that need the
    processing folder refuse on that themselves."""
    try:
        resolve_watcher_db_path()
    except WatcherDbUnnamed as e:
        return str(e)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# WHY THERE IS NO WATCHER DATABASE TO OPEN: three reasons, three remedies.
#
# "No database" used to be one answer with one remedy, and each tool wrote its
# own: "start the watcher on this machine once", "Run 'mousereach-watch'
# first", "check the processing folder in mousereach-setup", "run it on the
# machine whose watcher database holds it". On a machine where nobody starts
# the automatic watcher -- everything is run by hand from the Run Pipeline
# tab -- none of those is a step the person can take or needs: the database
# is made by the first pass, and one press of "Run the pipeline now" is that
# pass. And the three reasons need different answers:
#
#   NO_DB_UNNAMED     this login cannot say which file it is (the settings
#                     cannot be read, do not exist, or name no watcher.db_path
#                     where one is required) -> fix the settings; the refusal
#                     itself says how. Nothing may be created or guessed.
#   NO_DB_ABSENT      the settings name it, the file is not there yet -> no
#                     pass has run here; one press makes it.
#   NO_DB_UNREADABLE  the file is there and cannot be opened -> a fault on
#                     this machine (damaged or locked file, permissions, a
#                     drive that is away), never a setup step.
#
# no_watcher_db_remedy is the ONE place the remedy is worded; every tool that
# refuses for a missing database takes it from here.
# ---------------------------------------------------------------------------
NO_DB_UNNAMED = "unnamed"
NO_DB_ABSENT = "absent"
NO_DB_UNREADABLE = "unreadable"

_NO_DB_REMEDY = {
    NO_DB_UNNAMED: (
        "Fix this login's MouseReach settings as that says (the Setup tab, or "
        "mousereach-setup), then try again. Nothing was created."),
    NO_DB_ABSENT: (
        "It has not been made yet: no pass of the pipeline has run on this machine. "
        "Press 'Run the pipeline now' on the Run Pipeline tab once (or run "
        "mousereach-watch --once); the first pass makes it. No automatic watcher and "
        "no other machine is needed. (If a watcher already runs on this machine, this "
        "login's watcher.db_path names a different file from the one it writes: "
        "mousereach-watch-status prints that file on its first line.)"),
    NO_DB_UNREADABLE: (
        "The file is there, so this is a fault on this machine and not a missing "
        "setup step: a damaged or locked file, no permission, or a drive that is "
        "away. Nothing was changed; check the file and its drive, then try again."),
}


class NoWatcherDb(str):
    """Why there is no watcher database to open: the short text callers have
    always been given, which also carries WHICH of the three reasons it is
    (``reason``: NO_DB_UNNAMED, NO_DB_ABSENT or NO_DB_UNREADABLE) and the
    file concerned (``path``, None when it cannot be named). A plain ``str``
    everywhere it is printed or put into a sentence."""
    reason: Optional[str] = None
    path: Optional[Path] = None


def _no_db(text: str, reason: str, path=None) -> NoWatcherDb:
    why = NoWatcherDb(text)
    why.reason = reason
    why.path = Path(path) if path is not None else None
    return why


def no_watcher_db_remedy(why) -> str:
    """What the person does about a missing watcher database, by reason (block
    comment above). ``why`` is the text open_watcher_db_if_present returned,
    or one of the NO_DB_* reasons. A text that carries no reason (another
    module's own wording) gets no remedy: ''. ASCII only."""
    reason = getattr(why, "reason", None) or (why if why in _NO_DB_REMEDY else None)
    return _NO_DB_REMEDY.get(reason, "")


def no_watcher_db_says(why) -> str:
    """One complete answer for a person: the reason, then the remedy for
    that reason. ``why`` as for no_watcher_db_remedy. ASCII only."""
    text = str(why).strip().rstrip(".")
    text = text[:1].upper() + text[1:]
    remedy = no_watcher_db_remedy(why)
    return f"{text}. {remedy}".strip()


def absent_watcher_db_says(path) -> str:
    """The answer for a database that is named but not there yet, for a
    caller that resolved the path itself and found no file."""
    return no_watcher_db_says(_no_db(f"no watcher database at {path}", NO_DB_ABSENT, path))


def why_no_watcher_db() -> Tuple[Optional[str], Optional[str]]:
    """``(None, None)`` when this login can name its watcher database and the
    file is there; else ``(reason, what to tell the person)``. Only looks:
    the file is neither opened nor created (so "there but unreadable" is not
    found here; open_watcher_db_or_say_why finds it). Never raises."""
    try:
        path = resolve_watcher_db_path()
    except Exception as e:
        why = _no_db(f"the watcher database could not be found ({e})", NO_DB_UNNAMED)
        return NO_DB_UNNAMED, no_watcher_db_says(why)
    try:
        there = Path(path).is_file()
    except OSError:
        there = False
    if not there:
        return NO_DB_ABSENT, absent_watcher_db_says(path)
    return None, None


def open_watcher_db_or_say_why():
    """``(db, None, None)``, or ``(None, reason, what to tell the person)``:
    open_watcher_db_if_present with the reason told apart and its remedy
    added (block comment above). Never creates the file, never raises."""
    db, why = open_watcher_db_if_present()
    if db is not None:
        return db, None, None
    return None, getattr(why, "reason", None), no_watcher_db_says(why)


def open_watcher_db_if_present():
    """``(db, None)`` for this node's own watcher database, or ``(None, why)``.

    For callers outside the daemon that MOVE a video between review queues
    (the review tools' Escalate and Flag Session buttons): they record the
    move in the same database the daemon writes, so the folder the video is
    in and its database state agree. Never creates the file -- WatcherDB()
    would build an empty decoy -- and never raises: a caller that cannot open
    the database still has its own job to do, and says so to the person.
    A caller that would read "no database" as "no watcher on this machine"
    asks watcher_db_unnamed_reason() as well.

    ``why`` is a NoWatcherDb: the same short text as always, carrying which
    of the three reasons it is, so a caller can add the right remedy
    (no_watcher_db_remedy) instead of writing its own.
    """
    try:
        path = resolve_watcher_db_path()
    except Exception as e:
        return None, _no_db(f"the watcher database could not be found ({e})",
                            NO_DB_UNNAMED)
    if not Path(path).is_file():
        return None, _no_db(f"no watcher database at {path}", NO_DB_ABSENT, path)
    try:
        from mousereach.watcher.db import WatcherDB
        return WatcherDB(path), None
    except Exception as e:
        return None, _no_db(f"the watcher database {path} could not be opened ({e})",
                            NO_DB_UNREADABLE, path)

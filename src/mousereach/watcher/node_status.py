"""What each node is doing, written where every other machine can read it.

WHY THIS EXISTS
---------------
A node that is paused and a node that is dead look identical from anywhere else: both
simply stop appearing in the shared record. That ambiguity is not theoretical. A node
pauses whenever a recording program is open, and a recording program is routinely left
open after the day's recording is finished -- so a machine being quiet for days is the
NORMAL, correct state, and a machine whose watcher has died looks exactly the same.

The cost of not being able to tell them apart runs both ways. Treat every silence as a
fault and you raise a false alarm most weeks, which teaches everyone to ignore the
alarm. Treat every silence as normal and a genuinely dead watcher sits unnoticed --
which has happened, for about sixty hours.

So each node writes a small file saying what it is doing and why. Silence in the FILE
then means something: the node is not running at all. A pause says so in words, with
the reason, and is not an alarm.

WHY A FILE AND NOT THE SHARED DATABASE
--------------------------------------
This is a heartbeat: frequent, tiny, and worthless once it is superseded. Putting it in
the coordination database would add write traffic and lock contention to the one
resource every node must agree on, to store something no node needs to agree about.
A file per node has no schema to migrate, cannot block another machine's claim, and a
node whose file cannot be written just carries on working -- nothing here is ever
allowed to interrupt processing.

ASCII only, and every failure is swallowed: a status report that can break the thing it
reports on is worse than no status report.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

DIR_NAME = ".node_status"

# States a node can report. Deliberately few -- the state answers "should anyone care?".
# WORKING means the loop is alive and not paused. It does NOT mean the node has work
# in hand: a node with an empty queue reports "working" too. The report
# also says what work is in hand ("doing": type, video, since when -- written as the item
# starts, so a long pose reads as busy, not stale), the last item finished ("last_done")
# and how many finished in the past hour ("done_last_hour"), so a node
# churning on nothing does not look like a productive one.
WORKING = "working"      # running and willing, whether or not it has anything to do
PAUSED = "paused"        # running, deliberately not taking work (with a reason)
STOPPING = "stopping"    # shutting down cleanly
# Running, doing no shared-drive work because the shared drive does not answer
# (shared_drive.ShareMonitor). Written when it can be -- an outage seen by one
# PC alone (its own connection wedged) leaves the drive readable for the rest.
WAITING_FOR_SHARE = "waiting for shared drive"

# A report older than this means nobody has written it recently, so the node is not
# running.
#
# NINETY MINUTES, not the obvious few. A node writes its report once per turn of its
# work loop, and one turn includes a scan of the shared drive that has been measured at
# over half an hour. So a perfectly healthy node goes quiet for that long every cycle, and a
# threshold near the poll interval would report it dead -- manufacturing precisely the
# false alarm this module exists to prevent, on the machines that are working hardest.
# A live node's report has been measured several minutes old mid-scan.
#
# The cost of the generous bound is small. The outage this is for ran for days; the
# question is never "is it late by a minute" but "has it been gone since yesterday".
STALE_AFTER = timedelta(minutes=90)


def status_dir(nas_root) -> Optional[Path]:
    """The folder these reports live in, or None when there is no usable root.

    An unset root must yield None rather than a RELATIVE path: ``Path("") / "x"`` is
    ``x``, so a blank root would silently create a status folder in whatever directory
    the watcher happened to be started from, and the reports would be invisible to
    everyone. Absolute or nothing.
    """
    if nas_root is None:
        return None
    try:
        root = Path(nas_root)
    except (TypeError, ValueError):
        return None
    if not str(root).strip() or not root.is_absolute():
        return None
    return root / "Processing" / DIR_NAME


def write(nas_root, state: str, reason: Optional[str] = None,
          hostname: Optional[str] = None, extra: Optional[dict] = None) -> bool:
    """Record what this node is doing. True if written; never raises.

    Written through a temporary file and renamed, so a reader never sees half a file.
    """
    d = status_dir(nas_root)
    if d is None:
        return False
    host = hostname or socket.gethostname()
    record = {
        "hostname": host,
        "state": state,
        "reason": reason or "",
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        record.update({k: v for k, v in extra.items() if k not in record})
    try:
        d.mkdir(parents=True, exist_ok=True)
        text = json.dumps(record, indent=2, sort_keys=True) + "\n"
        fd, tmp = tempfile.mkstemp(dir=str(d), prefix=".%s." % host, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="ascii", errors="replace") as f:
                f.write(text)
            os.replace(tmp, str(d / ("%s.json" % host)))
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return True
    except Exception:
        # Never let a status report stop a node from working.
        return False


def read_all(nas_root) -> List[dict]:
    """Every node's last report, newest first. Never raises.

    Each entry gains ``age_minutes`` and ``running`` (False once the report is older
    than STALE_AFTER, which is what "this node is not running" looks like).

    Age comes from the ``at`` field the node wrote, NEVER from the file's modification
    time. They are not interchangeable: the shared drive stamps files with its own
    clock, which can run many minutes ahead of every machine's, so an mtime
    reading would call a live node's report stale, or a dead one fresh, by whatever
    that difference happens to be that day. ``at`` is written by the node itself, so
    this only assumes the machines roughly agree with each other -- which is a far
    weaker assumption, and one that is easy to check.

    A report from the future (a node whose clock runs ahead) is treated as brand new
    rather than as a negative age, because "just written" is what it means.
    """
    d = status_dir(nas_root)
    out: List[dict] = []
    if d is None or not d.is_dir():
        return out
    now = datetime.now()
    try:
        files = [p for p in d.iterdir() if p.suffix == ".json"]
    except OSError:
        return out
    for p in files:
        try:
            record = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        try:
            age = (now - datetime.fromisoformat(str(record.get("at")))).total_seconds() / 60.0
        except (TypeError, ValueError):
            age = None
        if age is not None and age < 0:
            age = 0.0        # a node whose clock runs ahead of ours; just written
        record["age_minutes"] = round(age, 1) if age is not None else None
        record["running"] = (age is not None and age <= STALE_AFTER.total_seconds() / 60.0)
        record.setdefault("hostname", p.stem)
        out.append(record)
    out.sort(key=lambda r: (r.get("age_minutes") is None, r.get("age_minutes") or 0))
    return out


def describe(nas_root, color: bool = False) -> str:
    """One line per node, for a person: what it is doing, or that it is not running.

    A node that sends recordings (watcher.recording_outbox) gets a second line
    with what it sent and holds, and one ``[!] HELD`` line per held recording --
    in red when ``color`` (a terminal that shows color).
    """
    rows = read_all(nas_root)
    if not rows:
        return ("No node has reported yet. Either no watcher has run since this was "
                "added, or the shared folder cannot be read.")
    lines = []
    for r in rows:
        host = str(r.get("hostname"))[:20]
        if not r.get("running"):
            age = r.get("age_minutes")
            when = ("%.0f h ago" % (age / 60.0)) if age and age >= 60 else (
                "%s min ago" % age if age is not None else "unknown")
            lines.append("  %-20s NOT RUNNING   last said '%s' %s"
                         % (host, r.get("state", "?"), when))
        elif r.get("state") == PAUSED:
            lines.append("  %-20s paused        %s" % (host, r.get("reason") or "no reason given"))
        elif r.get("state") == WAITING_FOR_SHARE:
            lines.append("  %-20s waiting       %s" % (
                host, r.get("reason") or "shared drive unavailable -- waiting"))
        elif "doing" not in r:
            # A node on older code does not report its work. Saying
            # "idle" for it would be wrong -- it may be mid-pose -- so say so instead.
            lines.append("  %-20s %-13s (this node's version does not report what it is doing)"
                         % (host, r.get("state", "?")))
        else:
            doing = r.get("doing") or {}
            # One node's odd report must cost only its own line: a list here
            # (a report written by a different version can still sit on the share) must not
            # raise and blank the whole overview.
            if isinstance(doing, dict):
                now = ("%s %s since %s" % (doing.get("type"), doing.get("id"),
                                           doing.get("since")) if doing else "idle")
            else:
                now = "working on %s" % (", ".join(map(str, doing))
                                         if isinstance(doing, (list, tuple)) else doing)
            if not doing and r.get("idle_since"):
                now = ("idle since %s (nothing to pose, no pipeline work)"
                       % r.get("idle_since"))
            lines.append("  %-20s %-13s %s; %s done in the last hour"
                         % (host, r.get("state", "?"), now, r.get("done_last_hour", "?")))
        lanes = r.get("lanes")
        if r.get("running") and isinstance(lanes, dict):
            lines.append("  %-20s pipeline lanes: %s now, at most %s (%s percent of this computer)"
                         % ("", lanes.get("now"), lanes.get("ceiling"), lanes.get("share")))
        stopped = stopped_text(r)
        if stopped:
            lines.append("  %-20s %s" % ("", stopped))
        if r.get("running"):
            errors = loop_errors_text(r)
            if errors:
                lines.append("  %-20s %s" % ("", (RED + errors + RESET) if color else errors))
        lines.extend(outbox_lines(r, color=color))
    return "\n".join(lines)


# The status-report field a node writes while its main loop keeps failing
# (orchestrator.BaseOrchestrator._note_loop_error): {"in_a_row", "last", "since"}.
LOOP_ERRORS_KEY = "loop_errors"


def loop_errors_text(record: dict) -> str:
    """'[!] main loop failed N time(s) in a row since ...; last: ...' for a
    node whose main loop keeps failing, or ''. Never raises.

    WHY: a node whose every turn failed still said "working", so a fault
    repeating all day looked like a healthy node."""
    try:
        errors = record.get(LOOP_ERRORS_KEY)
        if not isinstance(errors, dict) or not int(errors.get("in_a_row") or 0):
            return ""
        return ("[!] main loop failed %d time(s) in a row since %s; last: %s"
                % (int(errors["in_a_row"]), errors.get("since") or "?",
                   errors.get("last") or "?"))
    except Exception:
        return ""


RED, RESET = "\033[31m", "\033[0m"


def terminal_color(stream) -> bool:
    """True when ``stream`` is a terminal that will show color codes as color.

    WHY: a Windows console prints the codes as text unless its color mode is
    switched on, which Python does not do; a held recording shown as
    "[31m ... [0m" is harder to read than plain text. So: not a terminal ->
    False; Windows -> switch the mode on and say whether that worked;
    elsewhere -> True.
    """
    try:
        if not stream.isatty():
            return False
    except Exception:
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetStdHandle.restype = wintypes.HANDLE
        handle = k.GetStdHandle(-11)                 # STD_OUTPUT_HANDLE
        mode = wintypes.DWORD()
        if not k.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(handle, mode.value | 0x0004))   # VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        return False


def outbox_lines(record: dict, color: bool = False) -> List[str]:
    """The recording-send lines of one node's report ([] when it does not send).

    WHY held recordings are red: a held recording stays on its recording PC
    until a person acts -- a name to correct, an empty file to look at, or two
    different files with one name -- and nothing else will ever bring it in.
    """
    try:
        from mousereach.watcher.recording_outbox import STATUS_KEY, held_lines, summary_line
        rep = record.get(STATUS_KEY) if isinstance(record, dict) else None
        if not isinstance(rep, dict):
            return []
        out = ["  %-20s %s" % ("", summary_line(rep))]
        held = held_lines(rep)
        for line in held[:20]:
            text = "  %-20s [!] HELD %s" % ("", line)
            out.append(RED + text + RESET if color else text)
        more = max(int(rep.get("held_count") or 0), len(held)) - min(len(held), 20)
        if more > 0:
            text = "  %-20s [!] ... and %d more held (mousereach-send-recordings --preview on that PC lists them)" % ("", more)
            out.append(RED + text + RESET if color else text)
        return out
    except Exception:
        return []


def held_recordings(nas_root) -> List[str]:
    """Every recording any node holds, as "<host>: ... <name>: <reason>". Never raises.

    For the Pipeline Dashboard's red attention panel.
    """
    try:
        from mousereach.watcher.recording_outbox import STATUS_KEY, held_lines
        out = []
        for r in read_all(nas_root):
            for line in held_lines(r.get(STATUS_KEY)):
                out.append("%s: recording held on this PC -- %s" % (r.get("hostname"), line))
        return out
    except Exception:
        return []


STOPPED_KEY = "stopped"


def stopped_text(record: dict) -> str:
    """One line on a node's stopped videos, from its report's "stopped"
    counts ({"failed": n, "unresolvable": m, "decided": k}, watcher/stopped.py;
    rows a person decided are settled are not in "unresolvable"), or "" when
    it has none stopped. A report without the key says "not reported" --
    never 0: a node on older code, or one whose database could not be read,
    has not said it has none."""
    try:
        if not isinstance(record, dict):
            return ""
        s = record.get(STOPPED_KEY)
        if not isinstance(s, dict):
            return "stopped videos: not reported by this node"
        f, u = int(s.get("failed") or 0), int(s.get("unresolvable") or 0)
        if not (f or u):
            return ""
        return ("stopped videos: %d failed, %d unresolvable (listed with their reasons in "
                "the Pipeline Dashboard's 'Stopped: needs a person' tab on that PC, or "
                "mousereach-watch-status there)" % (f, u))
    except Exception:
        return ""


def stopped_lines(nas_root) -> List[str]:
    """For the Pipeline Dashboard's red panel: one line per RUNNING-or-not
    node that reports failed videos. Only failed ones are an alarm: an
    unresolvable video usually means another machine holds it. Never raises."""
    out = []
    try:
        for r in read_all(nas_root):
            s = r.get(STOPPED_KEY)
            if isinstance(s, dict) and int(s.get("failed") or 0) > 0:
                out.append("%s: %d video(s) FAILED there and wait for a person -- open "
                           "the Pipeline Dashboard on that PC ('Stopped: needs a person' "
                           "tab) to see why and re-run them."
                           % (r.get("hostname"), int(s.get("failed"))))
    except Exception:
        return []
    return out

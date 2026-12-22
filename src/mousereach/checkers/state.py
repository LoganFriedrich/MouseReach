"""What a run leaves on disk, and the lock that keeps two runs apart.

work_dir/
    run.lock              pid, host, start of the run that holds it (stale only when that pid is dead on this host)
    qualifications.json   one record per provider|model|prompt hash
    ledger.jsonl          one line per provider request (what it cost) and one per run
    control_usage.json    how often each control was shown
    batches/<id>/         batch.json (what a checker is told), key.json (never shown), pictures/, checker_N.json (one per FINISHED checker),
                          scored.json, escalation/ (a batch folder of its own), write_intent.json, written.json or failed.json, audit/

A batch's state is read from which of those files exist, so a run killed at any point is picked up from the last finished step: a finished
checker is reused, an unfinished one starts over, an intent without written.json is handed to the writer again. written and failed are final.

ASCII-only text.
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import List, Optional

BUILT, CHECKED, SCORED, INTENT, WRITTEN, FAILED = "built", "checked", "scored", "write intent", "written", "failed"
FINAL = (WRITTEN, FAILED)


def write_json(path, doc) -> None:
    """Replace ``path`` in one step (the package's own atomic write)."""
    from mousereach.pipeline.fsutil import write_json_atomic
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, doc, indent=1)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def append_line(path, doc) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(doc, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_lines(path) -> List[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass          # a line cut by a crash: the request it stood for is not counted twice, it is not counted
    except FileNotFoundError:
        pass
    return out


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))            # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259                  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class RunLock:
    """One run at a time per work folder. ``take`` gives None when this run holds the lock, else a sentence naming the holder."""

    def __init__(self, work_dir):
        self.path = Path(work_dir) / "run.lock"
        self.held = False

    def take(self) -> Optional[str]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                doc = read_json(self.path, {}) or {}
                same_host = doc.get("host") == socket.gethostname()
                if same_host and not pid_alive(int(doc.get("pid") or 0)):
                    try:
                        os.remove(self.path)               # stale: the run that held it is gone
                    except OSError:
                        pass
                    continue
                return "another run holds the lock (pid %s on %s since %s)" % (doc.get("pid", "?"), doc.get("host", "?"), doc.get("start", "?"))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "start": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            self.held = True
            return None
        return "the run lock could not be taken"

    def release(self) -> None:
        if self.held:
            try:
                os.remove(self.path)
            except OSError:
                pass
            self.held = False


def batches_dir(work_dir) -> Path:
    return Path(work_dir) / "batches"


def batch_dirs(work_dir) -> List[Path]:
    d = batches_dir(work_dir)
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "batch.json").is_file()) if d.is_dir() else []


def state_of(batch_dir) -> str:
    b = Path(batch_dir)
    if (b / "failed.json").is_file():
        return FAILED
    if (b / "written.json").is_file():
        return WRITTEN
    if (b / "write_intent.json").is_file():
        return INTENT
    if (b / "scored.json").is_file():
        return SCORED
    return BUILT


def next_batch_id(work_dir) -> str:
    """b00001, b00002, ...: one past the highest id any batch folder of this work folder has (also a half-built one)."""
    d = batches_dir(work_dir)
    n = 0
    if d.is_dir():
        for p in d.iterdir():
            if p.is_dir() and p.name[:1] == "b" and p.name[1:].isdigit():
                n = max(n, int(p.name[1:]))
    return "b%05d" % (n + 1)


def fail_batch(batch_dir, why: str) -> None:
    """A failed batch gives nothing: no answers, no suggestions. Final."""
    write_json(Path(batch_dir) / "failed.json", {"why": why, "at": time.strftime("%Y-%m-%d %H:%M:%S")})

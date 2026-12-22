"""One line per alarm in the file the lab's watchdog reads (checkers.alarm_file).

Raised when a model's qualification lapses and when a cap stops a run: the two events after which the checkers stand still until a person acts.
Line: ``<date time> | mousereach-checkers | ALARM | <code> | <words>``, appended; ASCII, no key, no file or animal name beyond the work folder.
Codes: qualification-lapsed, cap-reached.

ASCII-only text.
"""
from __future__ import annotations

import time
from pathlib import Path

QUALIFICATION, CAP = "qualification-lapsed", "cap-reached"


def raise_alarm(settings, code: str, words: str) -> str:
    line = "%s | mousereach-checkers | ALARM | %s | %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), code, " ".join(str(words).split()))
    line = line.encode("ascii", "replace").decode("ascii")
    p = Path(settings.alarm_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="ascii") as f:
        f.write(line + "\n")
    return line

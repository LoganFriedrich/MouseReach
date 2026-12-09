"""Start tests/launcher_probe_script.py in a throw-away process and read its report.

Shared by the launcher tests. The probe opens the real launcher offscreen
against a scratch settings folder, so a test never sees (or can write to) the
machine's own settings or pipeline folders.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = str(HERE.parent / "src")
SCRIPT = str(HERE / "launcher_probe_script.py")
# Qt's offscreen platform has no fonts of its own, which makes every text
# roughly twice as wide as on a real screen; widths are only meaningful with
# the system's fonts.
SYSTEM_FONTS = os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\Fonts"
HAVE_FONTS = os.path.isdir(SYSTEM_FONTS)


def run_probe(scratch, mode="launch", steps=None, timeout=420):
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC
    env["PYTHONIOENCODING"] = "utf-8"
    env["QT_QPA_PLATFORM"] = "offscreen"
    if HAVE_FONTS:
        env["PROBE_FONT_DIR"] = SYSTEM_FONTS
    proc = subprocess.run(
        [sys.executable, SCRIPT, str(scratch), mode, ",".join(steps or [])],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env=env)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:")]
    assert lines, ("the probe printed no report (exit %s)\n--- stdout tail ---\n%s\n--- stderr tail ---\n%s"
                   % (proc.returncode, proc.stdout[-1500:], proc.stderr[-1500:]))
    report = json.loads(lines[-1][len("PROBE_JSON:"):])
    assert "probe_error" not in report, report["probe_error"]
    return report

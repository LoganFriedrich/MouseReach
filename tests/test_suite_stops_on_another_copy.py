"""The suite stops at start when the mousereach it imports is not this
repository's own src.

WHY: the installed copy is a different one, so a run without PYTHONPATH tested
old code and reported its results as this repository's.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_another_copy_of_the_package_stops_the_run(tmp_path):
    other = tmp_path / "other"
    (other / "mousereach").mkdir(parents=True)
    (other / "mousereach" / "__init__.py").write_text("")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_window_commands_help.py", "-q",
         "--basetemp", str(tmp_path / "bt")],
        cwd=str(REPO), env=dict(os.environ, PYTHONPATH=str(other)),
        capture_output=True, text=True, timeout=300)
    said = proc.stdout + proc.stderr
    assert proc.returncode == 4, said
    assert "wrong copy of MouseReach" in said and str(other / "mousereach") in said, said
    assert "passed" not in said, said

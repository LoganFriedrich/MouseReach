"""The console command ``mousereach-phone-triage`` is declared and opens the window."""
import re
from pathlib import Path

import pytest

from mousereach.review.phone_triage import window

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_the_command_is_declared_and_maps_to_the_windows_main():
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r'^mousereach-phone-triage\s*=\s*"([^"]+)"', text, re.M)
    assert m, "mousereach-phone-triage is not declared in pyproject.toml"
    assert m.group(1) == "mousereach.review.phone_triage.window:main"
    assert callable(window.main)


def test_the_command_takes_its_options():
    with pytest.raises(SystemExit) as exit_:
        window.main(["--help"])
    assert exit_.value.code == 0


def test_a_missing_queue_folder_is_said_not_opened(tmp_path, capsys):
    assert window.main(["--pending-dir", str(tmp_path / "missing")]) == 1
    assert "not found" in capsys.readouterr().out

"""The console command ``mousereach-phone-triage`` is declared and runs the launcher."""
import re
from pathlib import Path

from mousereach.review.phone_triage import launcher as la

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_the_command_is_declared_and_maps_to_the_launchers_main():
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r'^mousereach-phone-triage\s*=\s*"([^"]+)"', text, re.M)
    assert m, "mousereach-phone-triage is not declared in pyproject.toml"
    assert m.group(1) == "mousereach.review.phone_triage.launcher:main"
    assert callable(la.main)


def test_the_command_takes_the_launchers_options():
    import pytest
    with pytest.raises(SystemExit) as exit_:
        la.main(["--help"])
    assert exit_.value.code == 0

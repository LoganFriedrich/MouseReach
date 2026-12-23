"""--help on the commands that open one tool in a window of its own prints a
usage text and opens nothing.

WHY: a person looking up a command must not be given a window (and the minute
it takes to load) instead of an answer.
"""
import importlib
import sys

import pytest

from mousereach import launcher


@pytest.mark.parametrize("function, command", [
    ("crop_window", "mousereach-crop-window"),
    ("dlc_window", "mousereach-dlc-window"),
    ("view_features", "mousereach-view-features"),
])
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_prints_usage_and_opens_no_window(function, command, flag, monkeypatch, capsys):
    def opened(name, *a):
        raise AssertionError("%s was loaded to open a window" % name)
    monkeypatch.setattr(importlib, "import_module", opened)
    monkeypatch.setattr(sys, "argv", [command, flag])
    with pytest.raises(SystemExit) as ei:
        getattr(launcher, function)()
    assert ei.value.code == 0
    assert "usage: %s" % command in capsys.readouterr().out

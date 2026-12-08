"""Every tool installs the idle guard and marks its work as busy.

WHY: the guard (mousereach/ui/idle_guard.py, tested in test_idle_guard.py)
only protects a person who is waiting on a tool if the tool tells it when it
is busy, and only closes idle tools if every entry point installs it. These
checks read the code, so a new window that forgets either fails here.
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mousereach.ui import idle_guard as ig  # noqa: E402

# ---------------------------------------------------------------------------
# Every tool entry point installs the guard
# ---------------------------------------------------------------------------

SRC = Path(__file__).resolve().parent.parent / "src" / "mousereach"


def test_the_only_napari_run_call_is_the_guards_own():
    """A tool that calls napari.run() directly runs without the guard."""
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "idle_guard.py":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\bnapari\.run\(", code):
                offenders.append("%s:%d" % (path.relative_to(SRC), number))
    assert offenders == []


def _script_functions():
    text = (SRC.parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    block = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    for match in re.finditer(r'^([\w-]+)\s*=\s*"([\w.]+):(\w+)"', block, re.M):
        yield match.group(1), match.group(2), match.group(3)


def test_every_command_that_opens_a_napari_window_installs_the_guard():
    """Each console command whose function creates a napari viewer ends in
    run_app (which installs the guard), or hands over to a function that does.
    The launcher, the review tool, the fixer, the ground-truth tool, the
    segment review, the dashboard and the others are all found this way."""
    import importlib
    import inspect
    seen = {}
    for command, module_name, func_name in _script_functions():
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
        source = inspect.getsource(func)
        if "napari.Viewer(" in source:
            seen[command] = "run_app(" in source
    assert seen, "found no napari commands: the check itself is broken"
    missing = sorted(c for c, ok in seen.items() if not ok)
    assert missing == []
    for expected in ("mousereach-review-tool", "mousereach-fix-segmentation",
                     "mousereach-gt", "mousereach-segment-review",
                     "mousereach-dlc-compare"):
        assert expected in seen, expected


def test_the_launcher_and_the_dashboard_install_it():
    import inspect
    from mousereach import launcher
    from mousereach.dashboard import widget as dash
    assert "run_app(" in inspect.getsource(launcher.launch)
    assert "run_app(" in inspect.getsource(launcher._launch_setup_only)
    assert "run_app(" in inspect.getsource(dash.main)


def test_run_app_installs_the_guard_then_runs_the_event_loop(monkeypatch):
    calls = []
    fake_napari = type(sys)("napari")
    fake_napari.run = lambda: calls.append("run")
    monkeypatch.setitem(sys.modules, "napari", fake_napari)
    monkeypatch.setattr(ig, "install", lambda name, **kw: calls.append(("install", name)))
    ig.run_app("Some Tool")
    assert calls == [("install", "Some Tool"), "run"]


def test_a_guard_that_cannot_install_never_stops_the_tool(monkeypatch):
    monkeypatch.setattr(ig, "read_settings",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert ig.install("Test Tool") is None

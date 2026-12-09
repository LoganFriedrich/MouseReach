"""mousereach-crop-window, mousereach-dlc-window and mousereach-view-features
print a short usage on --help / -h and exit 0, without opening a window.

WHY: asked for help, they opened their window (the help flag was ignored).
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

COMMANDS = {
    "mousereach-crop-window": "crop_window",
    "mousereach-dlc-window": "dlc_window",
    "mousereach-view-features": "view_features",
}


def _run(command, flag):
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "sys.argv = [%r, %r]\n"
        "from mousereach import launcher\n"
        "try:\n"
        "    launcher.%s()\n"
        "except SystemExit as e:\n"
        "    print('EXIT', e.code, 'napari' in sys.modules)\n"
        % (SRC, command, flag, COMMANDS[command]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120)


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_help_prints_a_short_usage_and_exits_zero_without_opening_a_window(command, flag):
    out = _run(command, flag)
    assert out.returncode == 0, out.stderr
    assert "usage: %s" % command in out.stdout
    assert "window of its own" in out.stdout
    assert "EXIT 0 False" in out.stdout            # exit code 0, napari never loaded
    assert len(out.stdout.splitlines()) < 12


def test_the_commands_are_the_ones_pyproject_names():
    text = PYPROJECT.read_text(encoding="utf-8")
    for command, func in COMMANDS.items():
        assert re.search(r'^%s\s*=\s*"mousereach\.launcher:%s"' % (command, func), text, re.M)


MODULES = {
    "mousereach-crop-window": "mousereach.video_prep.widget",
    "mousereach-dlc-window": "mousereach.dlc.widget",
    "mousereach-view-features": "mousereach.kinematics.widget",
}


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_other_arguments_are_accepted_and_ignored_as_before(command, monkeypatch):
    import types
    from mousereach import launcher
    opened = []
    monkeypatch.setattr(sys, "argv", [command, "somefile.mp4", "--whatever", "7"])
    monkeypatch.setitem(sys.modules, MODULES[command],
                        types.SimpleNamespace(main=lambda: opened.append(command)))
    getattr(launcher, COMMANDS[command])()
    assert opened == [command]                       # the window opens; nothing is refused


def test_view_features_opens_the_features_file_it_is_given(tmp_path, monkeypatch):
    pytest.importorskip("napari")
    import napari
    from mousereach.kinematics import widget as kw
    features = tmp_path / "20990101_ABC0101_P1_features.json"
    features.write_text("{}")
    viewer = napari.Viewer(show=False)
    loaded = []
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: viewer)
    monkeypatch.setattr(napari, "run", lambda *a, **k: None)
    monkeypatch.setattr(kw.DataViewerWidget, "_load_features_file",
                        lambda self, path: loaded.append(path))
    monkeypatch.setattr(sys, "argv", ["mousereach-view-features", str(features)])
    kw.main()
    assert loaded == [features]
    # no file, or one that does not exist: just the window, as before
    loaded.clear()
    for argv in (["mousereach-view-features"], ["mousereach-view-features", str(tmp_path / "nope.json")]):
        monkeypatch.setattr(sys, "argv", argv)
        kw.main()
    assert loaded == []
    viewer.close()

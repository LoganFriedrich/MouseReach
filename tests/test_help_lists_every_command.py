"""`mousereach --help` lists every registered command, each with one line.

WHY: the list was typed into the launcher's docstring and went out of date.
The help now builds it from the installed package's entry points, with the
lines in mousereach/commands.py. These tests fail when a command registered in
pyproject.toml has no line there, or the table names a command pyproject does
not register. They read pyproject.toml and the package metadata only and write
nothing.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
PYPROJECT = ROOT / "pyproject.toml"


def _pyproject_commands():
    text = PYPROJECT.read_text(encoding="utf-8")
    block = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    names = re.findall(r'^([A-Za-z0-9_.-]+)\s*=\s*"', block, re.M)
    assert names, "no [project.scripts] entries found"
    return set(names)


def _table():
    sys.path.insert(0, SRC)
    try:
        from mousereach import commands
    finally:
        sys.path.remove(SRC)
    return commands


def test_every_registered_command_has_a_line():
    commands = _table()
    missing = sorted(_pyproject_commands() - set(commands.COMMANDS))
    assert not missing, ("registered in pyproject.toml but without a line in "
                         "mousereach/commands.py: %s" % ", ".join(missing))


def test_the_table_names_only_registered_commands():
    commands = _table()
    extra = sorted(set(commands.COMMANDS) - _pyproject_commands())
    assert not extra, ("mousereach/commands.py describes commands pyproject.toml "
                       "does not register: %s" % ", ".join(extra))


def test_every_line_is_plain_ascii_in_a_known_group():
    commands = _table()
    for name, (group, desc) in commands.COMMANDS.items():
        assert group in commands.GROUPS and group != "Other", name
        assert desc.strip(), name
        assert desc.isascii() and "\n" not in desc, name


def test_a_registered_command_without_a_line_still_shows_under_other():
    commands = _table()
    text = commands.command_list_text(["mousereach", "mousereach-not-in-the-table"])
    lines = text.splitlines()
    assert "Other:" in lines
    assert lines[lines.index("Other:") + 1] == "  mousereach-not-in-the-table"
    assert "mousereach-watch" not in text          # only what is registered is listed


def test_retired_commands_come_last():
    commands = _table()
    text = commands.command_list_text(sorted(commands.COMMANDS))
    groups = [l[:-1] for l in text.splitlines() if l.endswith(":") and not l.startswith(" ")]
    assert groups[-1] == "Retired"


def test_help_prints_every_installed_command_fast_and_in_ascii():
    """The real help, run from this source tree: exits 0, opens no window and
    imports no napari, ASCII only, and names every command the installed
    package registers (or, uninstalled, every command in the table)."""
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "sys.argv = ['mousereach', '--help']\n"
        "from mousereach import launcher\n"
        "try:\n"
        "    launcher.main()\n"
        "except SystemExit as e:\n"
        "    print('EXIT', e.code, 'napari' in sys.modules)\n" % SRC)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")
    text = out.stdout.decode("ascii")                # raises on anything but ASCII
    assert "EXIT 0 False" in text
    commands = _table()
    expected = commands.registered_commands() or sorted(commands.COMMANDS)
    listed = set(re.findall(r"^  (mousereach\S*)", text, re.M))
    assert set(expected) <= listed, sorted(set(expected) - listed)

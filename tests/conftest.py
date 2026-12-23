"""Suite-wide fixtures. The first and most important is the test guard: no test
may write into this machine's REAL pipeline folders.

WHY: tests build their own folders under tmp_path and point config.Paths at
them. A test that forgets one attribute silently acts on live lab data instead.
One did: a watcher-integration fixture built a real orchestrator, whose
constructor created the real post-pose staging folder on the shared drive. It
went unnoticed because the old folder already existed, and surfaced only when
that folder was renamed during a maintenance freeze. Another wrote one row into
the real shared version index; the guard of the time only reported it after
the fact, so the row stayed in the live index.

HOW: tests/real_root_guard.py (loaded here, before any test or test module
runs) collects every real root this machine names -- from the settings files
at their real per-machine places, from MouseReach variables of any letter case,
and from a list the person running the tests may supply -- and installs an
audit hook that REFUSES (PermissionError) any create, write, rename, delete or
database open under them, before it happens. Each refusal is also recorded:
after each test any record fails that test and names the path, so code that
swallows the error still fails. A record made outside a test (while modules are
collected) fails the whole run. What the guard covers and how to supply roots,
for a person who does not read code: docs/TEST_GUARD.md.

The guard refuses writes; it cannot stop a test from READING the lab's folders
or this machine's settings, which made results depend on the machine and on
what was in the pipeline that day. So once the real roots are collected, the
run is pointed at empty scratch settings (_isolate_from_this_machine).

The run also stops at once when the mousereach it imported is not this
repository's own src (pytest_configure): otherwise a clone's tests pass or
fail on whatever copy happens to be installed.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_root_guard  # noqa: E402

# The repository's own files are exempt even when it sits inside a real root
# (its siblings stay guarded).
_REPO_ROOT = Path(__file__).resolve().parent.parent
GUARD = real_root_guard.install(repo_root=_REPO_ROOT)


def _isolate_from_this_machine():
    """Point this run, and every program a test starts, at scratch settings:
    home folders moved, the tools' variables removed, and a config.json whose
    folders are empty scratch folders (configured, so code that needs a
    pipeline folder still finds one). After the guard is installed, so the real
    roots are already known and stay refused."""
    home = Path(tempfile.mkdtemp(prefix="mousereach-tests-"))
    roots = {key: home / key for key in ("processing_root", "nas_root", "nas_drive")}
    for folder in list(roots.values()) + [home / ".mousereach", home / "AppData" / "Local",
                                          home / "AppData" / "Roaming"]:
        folder.mkdir(parents=True)
    (home / ".mousereach" / "config.json").write_text(
        json.dumps({key: str(folder) for key, folder in roots.items()}), encoding="utf-8")
    for name in list(os.environ):
        upper = name.upper()
        if upper.startswith(("MOUSEREACH_", "MOUSEDB_", "MOUSEBRAIN_")) or upper == "CONNECTOME_ROOT":
            del os.environ[name]
    os.environ.update(USERPROFILE=str(home), HOME=str(home),
                      APPDATA=str(home / "AppData" / "Roaming"),
                      LOCALAPPDATA=str(home / "AppData" / "Local"))
    # The guard has already imported the settings module, with the real ones.
    if "mousereach.config" in sys.modules:
        import importlib
        importlib.reload(sys.modules["mousereach.config"])
    return home


_SCRATCH_HOME = _isolate_from_this_machine()

# Qt's offscreen platform ships no fonts, so text measures wrong and the layout
# tests fail there and nowhere else; the system's own fonts give it real ones.
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR",
                          os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))

# Records made outside any test (module import, collection); reported at the end.
_outside_tests = []
_in_test = [False]


def _require_own_source():
    """Stop the run unless ``import mousereach`` gives this repository's src."""
    own = _REPO_ROOT / "src" / "mousereach"
    try:
        import mousereach
        found = Path(mousereach.__file__).resolve().parent
    except ImportError:
        found = None
    if found is not None and own.is_dir() and os.path.samefile(found, own):
        return
    pytest.exit(
        "these tests would check the wrong copy of MouseReach.\n"
        "  imported: %s\n"
        "  expected: %s\n"
        "Set PYTHONPATH to %s and run again (not with python -I, which ignores it)."
        % (found or "nothing (mousereach cannot be imported)", own, _REPO_ROOT / "src"),
        returncode=4)


def pytest_unconfigure(config):
    shutil.rmtree(_SCRATCH_HOME, ignore_errors=True)


def pytest_configure(config):
    _require_own_source()
    # A --basetemp given on the command line is pytest's own temporary folder.
    basetemp = getattr(config.option, "basetemp", None)
    if basetemp:
        GUARD.add_exempt(str(basetemp))
    config.addinivalue_line(
        "markers", "real_recording_check: run the real recording check (no stand-in)")
    config.addinivalue_line(
        "markers", "real_full_count: only 21 boundaries are a full video")
    config.addinivalue_line(
        "markers", "real_recording_size: run the real recording size checks (no stand-in)")


def pytest_collectreport(report):
    _collect_outside_hits()


def _collect_outside_hits():
    if not _in_test[0] and GUARD.hits:
        _outside_tests.extend(GUARD.hits)
        del GUARD.hits[:]


def pytest_terminal_summary(terminalreporter):
    _collect_outside_hits()
    if _outside_tests:
        terminalreporter.section("test guard", sep="=", red=True)
        terminalreporter.write_line(
            "Outside any test, something tried to write into this machine's REAL "
            "pipeline folders (refused):")
        for event, path in _outside_tests[:20]:
            terminalreporter.write_line("  %s: %s" % (event, path))


def pytest_sessionfinish(session, exitstatus):
    _collect_outside_hits()
    if _outside_tests and session.exitstatus == 0:
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def _no_writes_to_real_pipeline_folders():
    _collect_outside_hits()
    start = len(GUARD.hits)
    _in_test[0] = True
    try:
        yield
    finally:
        _in_test[0] = False
    new = GUARD.hits[start:]
    if new:
        del GUARD.hits[start:]
        shown = "\n".join(f"  {event}: {path}" for event, path in new[:10])
        more = f"\n  ... and {len(new) - 10} more" if len(new) > 10 else ""
        pytest.fail(
            "this test tried to write into this machine's REAL pipeline folders "
            "(the test guard refused it); point config.Paths (and the processing "
            "root) at tmp_path instead:\n" + shown + more,
            pytrace=False)


@pytest.fixture(autouse=True)
def _no_real_message_boxes(monkeypatch):
    """No test puts a real message box on this machine's screen. WHY: tests
    run watchers configured to pause for a recording program, and the watcher
    then shows its "stopping" / "safe to record" boxes (watcher/record_notice)
    -- on a machine where the suite runs while a person works, those boxes
    appeared on their screen for no recording at all. A test of the boxes
    passes its own show/close functions.

    The "is one already up?" check is answered "no" unless a test passes its
    own finder: asked of the real screen, a box left up by anything else on
    the machine made a test's notice look like a duplicate and skip it."""
    from mousereach.watcher import record_notice
    real_already_on_screen = record_notice.already_on_screen
    monkeypatch.setattr(
        record_notice, "already_on_screen",
        lambda title, find=None: (real_already_on_screen(title, find=find)
                                  if find is not None else False))
    shown = []
    monkeypatch.setattr(record_notice, "_show_windows_box",
                        lambda title, text: shown.append(title))
    monkeypatch.setattr(record_notice, "_close_windows_box", lambda title: False)
    return shown


@pytest.fixture(autouse=True)
def _no_real_hand_scores(monkeypatch):
    """No test reads this machine's hand-scores settings: the check before
    filing (watcher/hand_scores.py) would otherwise compare a test's video with
    the lab's real scores file, or hold it for scores it can never have. A test
    of the check sets hand_scores.settings itself."""
    from mousereach.watcher import hand_scores
    monkeypatch.setattr(hand_scores, "settings", lambda: {})


@pytest.fixture(autouse=True)
def _recording_check_passes(request, monkeypatch):
    """Every test's stand-in recordings pass the recording check
    (watcher/recording_issue.py) unless the test is marked
    ``real_recording_check``. WHY: tests use a few bytes as a "collage", which
    the real check rightly calls a failed recording -- and would set aside
    before the behavior the test is about could run. A test of the check
    itself is marked, and injects its own probe."""
    if request.node.get_closest_marker("real_recording_check"):
        return
    from mousereach.watcher import recording_issue
    monkeypatch.setattr(recording_issue, "assess",
                        lambda path, settings=None, **kw: recording_issue.Verdict("ok"))


@pytest.fixture(autouse=True)
def _recording_size_passes(request, monkeypatch):
    """Every test's stand-in recordings have the expected frame size
    (watcher/recording_size.py) unless the test is marked
    ``real_recording_size``. WHY: the same as the recording check above -- a
    few bytes standing for a collage have no readable size, so would not be
    cut."""
    if request.node.get_closest_marker("real_recording_size"):
        return
    from mousereach.watcher import recording_size
    monkeypatch.setattr(recording_size, "read_frame_size",
                        lambda path: recording_size.expected_size())


@pytest.fixture(autouse=True)
def _no_real_recording_program_settings(monkeypatch):
    """No test reads this machine's recording program settings (%APPDATA%),
    whose sizes would decide whether a test's watcher raises an alarm. A test
    of the settings check points obs_config_dir at its own folder."""
    from mousereach.watcher import recording_size
    monkeypatch.setattr(recording_size, "obs_config_dir", lambda: None)


@pytest.fixture(autouse=True)
def _any_number_of_boundaries_is_a_full_video(request, monkeypatch):
    """The re-segmentation tool saves only a full video's 21 boundaries; tests
    use videos of a few. A test of that rule is marked ``real_full_count``."""
    if request.node.get_closest_marker("real_full_count"):
        return
    from mousereach.review import filming_problem
    monkeypatch.setattr(filming_problem, "full_count", lambda n: True)


# The filing layout every test sees unless it sets its own: one project folder
# level, cohort folders named code+number. Tests written before the filing
# rules were settings build their fixtures in this shape.
TEST_FILING_RULES = {
    "CNT": {"folder": "Project_A", "cohort_folder": "{CODE}{NN}"},
    "ENCR": {"folder": "Enhancer", "cohort_folder": "{CODE}{NN}"},
}


@pytest.fixture(autouse=True)
def _no_real_filing_rules(monkeypatch):
    """No test reads this machine's filing rules (the lab settings file on the
    storage drive): where a test's video is filed must not depend on the lab's
    real layout. A test of the rules themselves sets config.filing_rules."""
    import mousereach.config as config
    monkeypatch.setattr(config, "filing_rules", lambda: dict(TEST_FILING_RULES))


@pytest.fixture(autouse=True)
def _no_real_shared_indexes(monkeypatch, tmp_path_factory):
    """No test opens this machine's shared SQLite index by default path: the
    version index (pipeline/version_index.py). It finds its file from
    config.Paths when no path is given, and it is written as a side effect of
    ordinary calls (writing a processing manifest updates it). (A second one,
    the triage queue index, was removed: nothing read it.)

    WHY, when the guard above already refuses sqlite3.connect under a real
    root: the guard knows only the roots it could collect, and a refused write
    still fails the test. A test that wrote a processing manifest without
    patching Paths.NAS_ROOT once put a row for its invented video into a live
    version index (back when the guard only reported). Here the default path itself is
    turned away: whenever it would resolve outside pytest's own temporary
    folder, it resolves to a file inside it instead. A test that points
    config.Paths at tmp_path keeps the path it expects.
    """
    base = tmp_path_factory.getbasetemp().resolve()

    def _inside_temp(path):
        try:
            Path(path).resolve().relative_to(base)
            return True
        except (ValueError, OSError):
            return False

    def _guarded(module, name):
        real = module.default_index_path

        def default_index_path():
            found = real()
            if found is not None and _inside_temp(found):
                return found
            return base / "_default_indexes" / name
        monkeypatch.setattr(module, "default_index_path", default_index_path)

    import mousereach.pipeline.version_index as version_index
    _guarded(version_index, "version_index.db")

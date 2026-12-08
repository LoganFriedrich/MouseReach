"""The launcher builds a tab, and imports its tool's modules, the first time the
tab is shown, not while the window opens.

WHY: the launcher used to import and construct all thirteen tabs before the
window appeared. Each tab's start-up work (folder scans, queue counts, version
and settings reads, the pipeline-index refresh) ran over the network in that
wait, for tabs most sessions never open.

The launcher is run for real, offscreen, in a throw-away process
(tests/launcher_probe_script.py) against a scratch settings folder; the tests
read its report. Nothing here looks at how the laziness is done, only at what
was and was not loaded or read, and when.
"""
import pytest

pytest.importorskip("napari")

from launcher_probe_runner import SRC, run_probe  # noqa: E402


@pytest.fixture(scope="module")
def launched(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_all"))


@pytest.fixture(scope="module")
def launched_without_dashboard(tmp_path_factory):
    # --step 0: the numbered tabs other than step 0 are not added, so the first
    # tab shown is Crop Videos and the dashboard is never shown.
    return run_probe(tmp_path_factory.mktemp("launch_step0"), steps=["0"])


@pytest.fixture(scope="module")
def dashboard_alone(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("dash_only"), mode="import")


def test_the_launcher_under_test_is_this_checkout(launched):
    assert launched["mousereach_file"].startswith(SRC)


def test_only_the_first_tab_is_built_when_the_window_opens(launched):
    assert launched["after_launch"]["built"] == ["dashboard"]
    assert len(launched["tabs"]) == 13       # every tab is there, waiting


def test_no_other_tabs_modules_are_imported_at_launch(launched, dashboard_alone):
    extra = [m for m in launched["after_launch"]["loaded"]
             if m not in dashboard_alone["loaded"]]
    assert extra == [], "imported before their tab was shown: %s" % extra


def test_showing_a_tab_builds_it_and_imports_its_module(launched):
    shown = launched["shown_tab"]
    assert shown["built"]
    assert "mousereach.watcher.quarantine_widget" in shown["new_modules"]


def test_every_tab_builds_when_asked(launched):
    assert launched["errors"] == {}
    assert len(launched["widths"]) == 13


def test_the_index_refresh_waits_for_the_tab_that_reads_it(launched):
    assert "Checking pipeline index" not in launched["after_launch"]["stdout"]
    assert not [t for t in launched["after_launch"]["threads"] if t.startswith("prepare-")]
    shown = launched["gt_shown"]
    assert shown["built"]
    assert "Checking pipeline index" in shown["stdout"]
    # off the screen's thread
    assert "prepare-GT Tool" in shown["threads"]


def test_no_folder_scan_runs_when_the_dashboard_is_not_the_tab_shown(launched_without_dashboard):
    first = launched_without_dashboard["after_launch"]
    assert first["built"] == ["0"]
    assert "mousereach.dashboard.widget" not in first["loaded"]
    assert "folder-scan" not in first["threads"]


def test_the_dashboard_scan_runs_when_the_dashboard_is_the_tab_shown(launched):
    # The dashboard is the first tab, so it is shown at launch and its summary
    # needs the scan: this is the one read that stays in the launch path.
    assert "folder-scan" in launched["after_launch"]["threads"]

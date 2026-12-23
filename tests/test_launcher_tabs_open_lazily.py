"""The launcher's tabs: which there are, in what order, and when each one is built.

The window shows four tabs: Pipeline Dashboard (shown when it opens), Run
Pipeline, Review Queues, Export results. A small "Advanced tabs" check box (off at
every launch) adds Watcher Control, Quarantine and Setup after them. Crop
Videos, DLC Analysis, View Features, GT Tool, DLC Compare and FP/FN Review are
not tabs; each opens from its own command.

A tab is built, and its tool's modules imported, the first time it is shown, not
while the window opens: the launcher used to build every tab first, and each
tab's start-up reads (folder scans, queue counts, version and settings files)
ran over the network in that wait. The dashboard is the first tab, so it counts
the pipeline folders at launch, but on a worker thread: the window is drawn at
once and the numbers fill in when the count is done. Review Queues counts its
queues on a thread when it is first shown.

The launcher is run for real, offscreen, in a throw-away process
(tests/launcher_probe_script.py) against a scratch settings folder; the tests
read its report. They look at what was and was not loaded or read, and when,
not at how the laziness is done.
"""
import importlib
import re
from pathlib import Path

import pytest

pytest.importorskip("napari")

from launcher_probe_runner import SRC, run_probe  # noqa: E402

MAIN_TABS = ["1 - Pipeline", "2 - Run Pipeline", "3 - Review Queues", "4 - Export"]
ADVANCED_TABS = ["5 - Watcher", "6 - Quarantine", "7 - Setup"]


@pytest.fixture(scope="module")
def launched(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_all"))


@pytest.fixture(scope="module")
def launched_with_removed_steps(tmp_path_factory):
    # --step 0, 1 and 4 used to open Crop Videos, DLC Analysis and View Features.
    return run_probe(tmp_path_factory.mktemp("launch_removed"), steps=["0", "1", "4"])


@pytest.fixture(scope="module")
def launched_run_pipeline_step(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_run_step"), steps=["2"])


@pytest.fixture(scope="module")
def launched_on_a_graphics_card_pc(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_dlcpc"), mode="dlcpc")


@pytest.fixture(scope="module")
def launched_with_a_slow_scan(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_slow"), mode="slowscan")


@pytest.fixture(scope="module")
def launched_with_a_video(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_video"), mode="video")


@pytest.fixture(scope="module")
def launched_unconfigured(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("launch_unconfigured"), mode="unconfigured")


@pytest.fixture(scope="module")
def first_tab_alone(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("first_only"), mode="import")


def test_the_launcher_under_test_is_this_checkout(launched):
    assert launched["mousereach_file"].startswith(SRC)


# ------------------------------------------------------------ which tabs

def test_the_window_opens_with_four_tabs_in_this_order(launched):
    assert launched["tabs_at_launch"] == MAIN_TABS


def test_every_tab_title_starts_with_its_place_number(launched):
    """The order is kept in the names: 1 - ..., 2 - ..., up to 7 - ..., so it is
    the same wherever a window sorts or does not sort its tabs."""
    names = launched["advanced_on"]
    assert [n.split(" - ")[0] for n in names] == ["1", "2", "3", "4", "5", "6", "7"]
    assert names == sorted(names)


def test_the_advanced_switch_is_off_at_launch(launched):
    assert launched["switch_checked_at_launch"] is False


def test_the_advanced_switch_adds_three_tabs_after_the_four_and_removes_them_again(launched):
    assert launched["advanced_on"] == MAIN_TABS + ADVANCED_TABS
    assert launched["advanced_off_again"] == MAIN_TABS
    assert launched["advanced_on_again"] == MAIN_TABS + ADVANCED_TABS    # no duplicates


def test_the_six_tools_that_left_are_not_tabs(launched):
    names = set(launched["advanced_on"])
    for gone in ("Crop Videos", "DLC Analysis", "View Features", "GT Tool",
                 "DLC Compare", "FP/FN Review"):
        assert not [n for n in names if gone in n]


def test_a_step_for_a_tool_that_left_names_the_command_and_opens_the_window(launched_with_removed_steps):
    report = launched_with_removed_steps
    out = report["after_launch"]["stdout"]
    assert "Crop Videos is not a tab any more. Open it with: mousereach-crop-window" in out
    assert "DLC Analysis is not a tab any more. Open it with: mousereach-dlc-window" in out
    assert "View Features is not a tab any more. Open it with: mousereach-view-features" in out
    assert report["tabs_at_launch"] == MAIN_TABS


def test_with_nothing_configured_the_setup_screen_opens_alone(launched_unconfigured):
    report = launched_unconfigured
    assert report["setup_docks"] == ["Set up this computer"]
    assert "not configured yet" in report["stdout"]


def test_step_2_opens_with_run_pipeline_in_front(launched_run_pipeline_step):
    report = launched_run_pipeline_step
    assert "2" in report["after_launch"]["built"]
    assert report["in_front_at_launch"] == ["2 - Run Pipeline"]
    assert report["tabs_at_launch"] == ["2 - Run Pipeline", "3 - Review Queues", "4 - Export"]


def test_without_a_step_the_dashboard_is_in_front(launched):
    assert launched["in_front_at_launch"] == ["1 - Pipeline"]


def test_a_video_given_on_the_command_line_is_shown_in_the_viewer(launched_with_a_video):
    report = launched_with_a_video
    assert "20990101_ABC0101_P1" in report["layers"]
    assert report["active_video"] == report["video"]


# ------------------------------------------------------------ when built

def test_only_the_first_tab_is_built_when_the_window_opens(launched):
    assert launched["after_launch"]["built"] == ["dashboard"]


def test_no_other_tabs_modules_are_imported_at_launch(launched, first_tab_alone):
    extra = [m for m in launched["after_launch"]["loaded"]
             if m not in first_tab_alone["loaded"]]
    assert extra == [], "imported before their tab was shown: %s" % extra


def test_the_dashboard_counts_the_folders_at_launch_on_a_worker_thread(launched):
    assert "folder-scan" in launched["after_launch"]["threads"]


def test_a_graphics_card_pc_shows_not_counted_and_counts_only_when_asked(launched_on_a_graphics_card_pc):
    """A walk of the shared drive from a graphics-card PC starves its watcher."""
    report = launched_on_a_graphics_card_pc
    assert report["threads_at_launch"] == []
    assert report["rows"] == ["not_counted"]
    assert report["status"].startswith("Not counted")
    assert report["button"] == "Count"
    assert report["count_started_by_the_button"]
    assert report["finished"]


def test_a_slow_count_does_not_hold_up_the_window(launched_with_a_slow_scan):
    """The scan is made to take 6 seconds. The tabs are built in far less, the
    dashboard shows "Counting..." meanwhile, and the numbers arrive when the
    scan is done."""
    report = launched_with_a_slow_scan
    assert report["scan_running_at_launch"]
    assert report["add_tabs_seconds"] < 3.0
    assert report["finished_while_counting"] is False
    assert report["rows_while_counting"] == ["counting"]
    assert report["status_while_counting"].startswith("Counting")
    assert report["finished_later"]
    assert "counting" not in report["rows_when_counted"] and "filed" in report["rows_when_counted"]


def test_showing_a_tab_builds_it_and_imports_its_module(launched):
    shown = launched["shown_tab"]
    assert shown["built"]
    assert "mousereach.watcher.quarantine_widget" in shown["new_modules"]


def test_review_queues_is_built_when_first_shown_and_counts_on_a_thread(launched):
    assert launched["queues_built_at_launch"] is False
    assert launched["queues_counted"]
    assert launched["queue_threads"]                                    # off the screen's thread


def test_ticking_the_advanced_switch_builds_none_of_its_tabs(launched):
    # each builds when it is actually shown (below), not when it is added
    assert launched["built_after_advanced_on"] == ["dashboard", "queues"]


def test_the_dashboards_run_button_uses_the_one_run_pipeline_tab(launched):
    """Pressed before the Run Pipeline tab was ever shown, the button must make
    the launcher build THE tab and use it: no second widget, no stray dock, and
    showing the tab later builds nothing more."""
    result = launched["run_pipeline"]
    assert launched["run_tab_built_before"] is False
    assert result["tab_built"] and result["is_the_tab_widget"]
    assert result["same_widget_each_time"]
    assert result["widgets_made"] == 1
    assert result["stray_docks"] == []
    assert result["run_pipeline_docks"] == ["2 - Run Pipeline"]


def test_every_tab_builds_when_asked(launched):
    assert launched["errors"] == {}
    assert len(launched["widths"]) == 7


# ------------------------------------------------- the commands of the six

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
SIX = {
    "Crop Videos": "mousereach-crop-window",
    "DLC Analysis": "mousereach-dlc-window",
    "View Features": "mousereach-view-features",
    "GT Tool": "mousereach-gt",
    "DLC Compare": "mousereach-dlc-compare",
    "FP/FN Review": "mousereach-fpfn-review",
}


def _scripts():
    text = PYPROJECT.read_text(encoding="utf-8")
    block = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    return dict(re.findall(r'^([\w.-]+)\s*=\s*"([^"]+)"', block, re.M))


@pytest.mark.parametrize("tool,command", sorted(SIX.items()))
def test_each_tool_that_left_the_window_has_a_command_that_opens_it(tool, command):
    target = _scripts().get(command)
    assert target, "%s: no console script %s in pyproject.toml" % (tool, command)
    module, _, func = target.partition(":")
    assert callable(getattr(importlib.import_module(module), func))


@pytest.mark.parametrize("tool,command", [
    ("Crop Videos", "mousereach-crop-window"), ("DLC Analysis", "mousereach-dlc-window"),
    ("View Features", "mousereach-view-features")])
def test_the_three_window_commands_open_the_tools_own_window(tool, command, monkeypatch):
    # (the command runs the module's own main(); here a stand-in records it)
    import sys
    import types
    from mousereach import launcher
    module = {"Crop Videos": "mousereach.video_prep.widget",
              "DLC Analysis": "mousereach.dlc.widget",
              "View Features": "mousereach.kinematics.widget"}[tool]
    opened = []
    monkeypatch.setattr(sys, "argv", [command])        # as the command is typed
    monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(main=lambda: opened.append(module)))
    target = _scripts()[command].partition(":")[2]
    getattr(launcher, target)()
    assert opened == [module]


def test_every_step_that_left_names_a_command_that_exists():
    from mousereach import launcher
    scripts = _scripts()
    assert set(launcher.REMOVED_STEPS) == {"0", "1", "4"}
    for step, (tool, command) in launcher.REMOVED_STEPS.items():
        assert command in scripts, (step, tool, command)


def test_the_step_choices_are_the_ones_there_always_were():
    from mousereach import launcher
    assert launcher.ALL_STEPS == ["dashboard", "0", "1", "2", "4", "2b", "3b", "4b"]

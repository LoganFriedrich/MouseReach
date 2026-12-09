"""Runs the launcher in a throw-away process and reports what it did, as JSON.

Not a test (pytest does not collect it): tests/test_launcher_tabs_open_lazily.py
and tests/test_launcher_panel_fits.py start it in a subprocess, because a
napari window needs its own Qt application, and because the real settings
folder must never be in reach (HOME and USERPROFILE point at a scratch folder).

    python launcher_probe_script.py <scratch folder> <mode> [steps]

mode "import"  : import the first tab's module only (Pipeline Dashboard); report
                 which tab modules that loads on its own.
mode "launch"  : run launcher.launch() offscreen, then look at what it built,
                 show tabs, turn the Advanced switch on and off, and build every
                 tab to measure it.
mode "unconfigured" : run launcher.launch() with nothing configured and report
                 which windows opened.
mode "dlcpc"   : like "launch" on a machine whose role is a graphics-card PC: the
                 dashboard must not count the pipeline tree by itself; report what
                 it shows and whether pressing Count starts the count.
mode "slowscan" : like "launch", but the dashboard's folder scan takes seconds;
                 report how long the window took to build and what the dashboard
                 showed meanwhile.
mode "video"   : run launcher.launch(video_path=...) on a tiny video file and
                 report what the viewer holds.
steps          : comma separated step ids for launch() (default: all).

Prints one line, PROBE_JSON: {...}.
"""
import io
import json
import os
import sys
import threading
import time

scratch = sys.argv[1]
mode = sys.argv[2]
steps = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else None
J = lambda *p: os.path.join(scratch, *p)

os.makedirs(J("home", ".mousereach"), exist_ok=True)
os.makedirs(J("nas", "pipeline", "Processing"), exist_ok=True)
# napari asks Windows for the user's AppData folders, which follow USERPROFILE.
os.makedirs(J("home", "AppData", "Local"), exist_ok=True)
os.makedirs(J("home", "AppData", "Roaming"), exist_ok=True)
os.makedirs(J("localapp"), exist_ok=True)
os.makedirs(J("roaming"), exist_ok=True)
with open(J("home", ".mousereach", "config.json"), "w", encoding="utf-8") as fh:
    if mode == "unconfigured":
        json.dump({}, fh)
    else:
        # the machine's role: a graphics-card PC for mode "dlcpc", else a single machine
        json.dump({"nas_drive": J("nas"), "processing_root": J("nas", "pipeline"),
                   "watcher": {"mode": "dlc_pc" if mode == "dlcpc" else "standalone"}}, fh)

os.environ.update({
    "QT_QPA_PLATFORM": "offscreen",
    "HOME": J("home"), "USERPROFILE": J("home"),
    "LOCALAPPDATA": J("localapp"), "APPDATA": J("roaming"),
    "XDG_CONFIG_HOME": J("napari"), "XDG_CACHE_HOME": J("napari", "cache"),
    "NAPARI_SETTINGS": J("napari", "settings.yaml"),
    "NAPARI_DISABLE_PLUGIN_AUTOLOAD": "1", "NAPARI_DISABLE_PLUGINS": "1",
})
for key in list(os.environ):
    if key.upper().startswith(("MOUSEREACH_", "MOUSEDB_")):
        del os.environ[key]
fonts = os.environ.get("PROBE_FONT_DIR")
if fonts:
    os.environ["QT_QPA_FONTDIR"] = fonts

TAB_MODULES = [
    "mousereach.dashboard.widget", "mousereach.video_prep.widget", "mousereach.dlc.widget",
    "mousereach.pipeline.batch_widget", "mousereach.kinematics.widget",
    "mousereach.review.ground_truth_widget", "mousereach.watcher.control_widget",
    "mousereach.review.queue_launcher_widget", "mousereach.export.results_widget",
    "mousereach.watcher.quarantine_widget", "mousereach.setup.setup_widget",
    "mousereach.dlc_compare.widget", "mousereach.fpfn_review.widget",
]
WORKERS = ("folder-scan", "attention-count", "review-queue-counts")

result = {"modules_before": [m for m in TAB_MODULES if m in sys.modules]}


def loaded():
    return [m for m in TAB_MODULES if m in sys.modules]


if mode == "import":
    import importlib
    importlib.import_module("mousereach.dashboard.widget")
    result["loaded"] = loaded()
    print("PROBE_JSON:" + json.dumps(result))
    sys.exit(0)

import mousereach  # noqa: E402
result["mousereach_file"] = mousereach.__file__

started = []
_start = threading.Thread.start


def _recording_start(self, *a, **k):
    started.append(self.name)
    return _start(self, *a, **k)


threading.Thread.start = _recording_start


class Tee(io.TextIOBase):
    def __init__(self, real):
        self.real = real
        self.text = ""

    def write(self, s):
        self.text += s
        return self.real.write(s)

    def flush(self):
        self.real.flush()


tee = Tee(sys.stdout)
sys.stdout = tee

from qtpy.QtWidgets import QApplication, QLabel  # noqa: E402
import napari  # noqa: E402
from mousereach import launcher  # noqa: E402
from mousereach.ui.panel_fit import WrapLabel, content_min_width  # noqa: E402

LONG = ("Y:\\Some\\Very\\Long\\Folder\\Name\\That\\Goes\\On\\"
        "20250704_ABC0101_P1_extra_long_identifier.mkv and some words after it") * 2


def pump(seconds):
    app = QApplication.instance()
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def pump_until(pred, timeout=15.0):
    app = QApplication.instance()
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return False


def names(tabs):
    return [t.name for t in tabs.shown()]


def checks():
    ll = launcher.last_launch
    tabs = ll["tabs"]
    pump(1.0)
    result["tabs_at_launch"] = names(tabs)
    result["after_launch"] = {
        "built": [t.step_id for t in tabs if t.lazy.built],
        "loaded": loaded(),
        "threads": [n for n in started if n in WORKERS],
        "stdout": tee.text,
    }
    from qtpy.QtWidgets import QTabBar
    bars = [b for b in launcher.last_launch["viewer"].window._qt_window.findChildren(QTabBar)
            if b.count() > 1]
    result["in_front_at_launch"] = [b.tabText(b.currentIndex()) for b in bars]

    # Review Queues is not built at launch; shown by a person, it counts its
    # queues on a thread after it is drawn.
    queues = next(t for t in tabs if t.step_id == "queues")
    result["queues_built_at_launch"] = queues.lazy.built
    queues.dock.visibilityChanged.emit(True)
    result["queues_counted"] = pump_until(
        lambda: queues.lazy.built and "(counting...)" not in queues.lazy.widget._triage_count.text())
    result["queue_threads"] = [n for n in started if n == "review-queue-counts"]

    # The Advanced switch: off at launch, three tabs after the four when on.
    result["switch_checked_at_launch"] = tabs.switch.isChecked()
    tabs.switch.setChecked(True)
    pump(0.5)
    result["advanced_on"] = names(tabs)
    # ticking the switch builds none of the three tabs
    result["built_after_advanced_on"] = [t.step_id for t in tabs if t.lazy.built]
    tabs.switch.setChecked(False)
    pump(0.3)
    result["advanced_off_again"] = names(tabs)
    tabs.switch.setChecked(True)
    pump(0.3)
    result["advanced_on_again"] = names(tabs)

    # A tab is shown: its dock reports it visible.
    shown = next(t for t in tabs if t.step_id == "quarantine")
    before = list(loaded())
    shown.dock.visibilityChanged.emit(True)
    result["shown_tab"] = {
        "built": pump_until(lambda: shown.lazy.built),
        "new_modules": [m for m in loaded() if m not in before],
    }
    # The dashboard's Run pipeline button before the Run Pipeline tab was shown:
    # it must find THE tab's widget (building it), never make another.
    run_tab = next((t for t in tabs if t.step_id == "2"), None)
    if run_tab is not None:
        from mousereach.pipeline import batch_widget
        docks_before = viewer_dock_names()
        result["run_tab_built_before"] = run_tab.lazy.built
        w1 = batch_widget.run_pipeline_widget(ll["viewer"])
        w2 = batch_widget.run_pipeline_widget(ll["viewer"])
        run_tab.dock.visibilityChanged.emit(True)          # the tab shown later
        pump(0.5)
        result["run_pipeline"] = {
            "same_widget_each_time": w1 is w2,
            "is_the_tab_widget": w1 is run_tab.lazy.widget,
            "tab_built": run_tab.lazy.built,
            "widgets_made": len([r for r in batch_widget._LIVE_WIDGETS if r() is not None]),
            "stray_docks": [n for n in viewer_dock_names() if n not in docks_before],
            "run_pipeline_docks": [n for n in viewer_dock_names() if n.endswith("Run Pipeline")],
        }

    # Every tab built, measured.
    widths, unwrapped, plain, stress, errors = {}, {}, {}, {}, {}
    for t in tabs:
        t.lazy.build_now()
        w = t.lazy.widget
        if w is None:
            errors[t.name] = str(t.lazy.error)
            continue
        pump(0.2)
        if t.step_id == "dashboard":
            w.problems_section.toggle.setChecked(True)
            w.details_section.toggle.setChecked(True)
            pump(0.5)
        widths[t.name] = content_min_width(w)
        labels = [lb for lb in w.findChildren(QLabel) if lb.pixmap() is None]
        unwrapped[t.name] = [lb.text()[:60] for lb in labels
                             if len(lb.text()) > 40 and not lb.wordWrap()]
        # A long text that is not a WrapLabel cannot break inside a path. (The
        # field names a form puts beside its fields are plain labels with the
        # field as their buddy; they are fixed words, never a path.)
        plain[t.name] = [lb.text()[:40] for lb in labels
                         if not isinstance(lb, WrapLabel) and len(lb.text()) > 25
                         and lb.buddy() is None]
        wrapping = [lb for lb in labels if isinstance(lb, WrapLabel)]
        saved = [(lb, lb.text()) for lb in wrapping]
        for lb in wrapping:
            lb.setText(LONG)
        pump(0.2)
        stress[t.name] = content_min_width(w)
        for lb, text in saved:
            lb.setText(text)
    result.update(widths=widths, unwrapped=unwrapped, plain=plain, stress=stress,
                  errors=errors)
    result["panel_default"] = launcher_default_width()


def viewer_dock_names():
    return list(launcher.last_launch["viewer"].window._dock_widgets)


def video_checks():
    viewer = launcher.last_launch["viewer"]
    pump(4.0)
    result["layers"] = [l.name for l in viewer.layers]
    result["active_video"] = str(launcher.last_launch["state"].active_video_path)


def slowscan_checks(add_tabs_seconds):
    tabs = launcher.last_launch["tabs"]
    dash = tabs[0].lazy.widget
    pump(0.5)
    table = dash.summary_table
    result["add_tabs_seconds"] = add_tabs_seconds
    result["scan_running_at_launch"] = SCAN["running"]
    result["rows_while_counting"] = [table.item(i, 0).data(0x0100) for i in range(table.rowCount())]
    result["status_while_counting"] = dash.summary_status.text()
    result["finished_while_counting"] = dash._scan_finished
    result["finished_later"] = pump_until(lambda: dash._scan_finished, timeout=40)
    result["rows_when_counted"] = [table.item(i, 0).data(0x0100) for i in range(table.rowCount())]


def dlcpc_checks():
    tabs = launcher.last_launch["tabs"]
    dash = tabs[0].lazy.widget
    pump(1.5)
    table = dash.summary_table
    result["threads_at_launch"] = [n for n in started if n == "folder-scan"]
    result["rows"] = [table.item(i, 0).data(0x0100) for i in range(table.rowCount())]
    result["status"] = dash.summary_status.text()
    result["button"] = dash.refresh_counts_btn.text()
    dash.refresh_counts_btn.click()
    result["count_started_by_the_button"] = pump_until(
        lambda: len([n for n in started if n == "folder-scan"]) == 1)
    result["finished"] = pump_until(lambda: dash._scan_finished, timeout=40)


def unconfigured_checks():
    viewer = napari.current_viewer()
    result["setup_docks"] = list(viewer.window._dock_widgets)
    result["stdout"] = tee.text


def launcher_default_width():
    from mousereach.ui.panel_fit import DEFAULT_PANEL_WIDTH, PANEL_CONTENT_WIDTH
    return [DEFAULT_PANEL_WIDTH, PANEL_CONTENT_WIDTH]


def fake_run(*a, **k):
    try:
        if mode == "unconfigured":
            unconfigured_checks()
        elif mode == "dlcpc":
            dlcpc_checks()
        elif mode == "slowscan":
            slowscan_checks(TIMING.get("add_tabs"))
        elif mode == "video":
            video_checks()
        else:
            checks()
    except Exception as e:     # reported, not swallowed
        import traceback
        result["probe_error"] = traceback.format_exc()


SCAN = {"running": False}
TIMING = {}
if mode == "slowscan":
    import mousereach.dashboard.folder_scan as folder_scan
    _real_scan = folder_scan.scan_pipeline_folders

    def slow_scan(*a, **k):
        SCAN["running"] = True
        time.sleep(float(os.environ.get("PROBE_SCAN_SECONDS", "6")))
        try:
            return _real_scan(*a, **k)
        finally:
            SCAN["running"] = False

    folder_scan.scan_pipeline_folders = slow_scan
    _real_add_tabs = launcher.add_tabs

    def timed_add_tabs(*a, **k):
        t0 = time.time()
        try:
            return _real_add_tabs(*a, **k)
        finally:
            TIMING["add_tabs"] = time.time() - t0

    launcher.add_tabs = timed_add_tabs

napari.run = fake_run
video = None
if mode == "video":
    import cv2
    import numpy as np
    video = J("20990101_ABC0101_P1.mp4")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(12):
        out.write(np.full((48, 64, 3), i * 10, np.uint8))
    out.release()
    result["video"] = video
launcher.launch(video_path=video, steps=steps)
sys.stdout = tee.real
print("PROBE_JSON:" + json.dumps(result))

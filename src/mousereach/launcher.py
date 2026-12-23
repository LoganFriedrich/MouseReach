#!/usr/bin/env python3
"""
MouseReach All Tools Launcher
=============================

Launch the everyday MouseReach tools in one napari window with tabbed widgets.

ARCHITECTURE OVERVIEW
---------------------
This launcher creates a napari viewer and loads multiple widgets as dock tabs:

    +----------------------------------------------------------------+
    |  napari Viewer Window                                          |
    |  +----------------------+-------------------------------------+|
    |  |                      |  Dock Area (right side)             ||
    |  |   Video Display      |  +---------------------------------+||
    |  |   (shared by all     |  | [Dashboard][Run Pipeline]...    |||
    |  |    widgets)          |  |                                 |||
    |  |                      |  |   Currently Active Widget       |||
    |  |                      |  |                                 |||
    |  |                      |  +---------------------------------+||
    |  +----------------------+-------------------------------------+|
    +----------------------------------------------------------------+

KEY DESIGN DECISIONS
--------------------
1. SHARED VIDEO: All widgets share ONE video layer in napari. When you load
   a video in any widget, all widgets can access it. This avoids loading the
   same video 3 times for different review steps.

2. STATE MANAGER: MouseReachStateManager coordinates between widgets:
   - Tracks which video is currently active
   - Broadcasts video changes to all widgets
   - Handles cross-widget communication (e.g., "segments validated" -> refresh reaches)

3. TABS: the window shows four tabs, in this order: "1 - Pipeline" (the
   dashboard, shown when the window opens), "2 - Run Pipeline", "3 - Review
   Queues", "4 - Export". The numbers are part of the titles so the order does
   not depend on how a window arranges its tabs. One small "Advanced tabs" check box in the window's top
   right corner (off at every launch, never remembered) adds three more after
   them: "5 - Watcher" (Watcher Control), "6 - Quarantine", "7 - Setup". Beside
   the check box, a "Set up this computer" button opens the setup window. Six tools are not tabs: Crop Videos, DLC
   Analysis, View Features, GT Tool, DLC Compare and FP/FN Review. Each opens
   from its own command (mousereach-crop-window, mousereach-dlc-window,
   mousereach-view-features, mousereach-gt, mousereach-dlc-compare,
   mousereach-fpfn-review); their command-line twins (mousereach-crop,
   mousereach-dlc-batch, ...) are unchanged.

4. REVIEW: the "Review Queues" tab opens the review window (triage) and the
   re-segmentation review. The old "3 - Review Tool" tab, which edited the
   algorithm's JSON files in place, is retired (see review/retired_saves.py):
   a re-run erased its corrections and the watcher never read them.

5. START-UP: the window opens with its tabs present but only the first one
   (the dashboard) built. Any other tab holds a one-line note and builds --
   imports its tool's modules and does its start-up reads (folder scans, queue
   counts, version and settings files) -- the first time it is shown. A tab
   that cannot be built says why in its place. The dashboard is drawn at once
   with the numbers of the last count ("as of HH:MM"; kept in
   dashboard_counts.json in the processing root) or, with none saved,
   "counting..." in its table; it counts the pipeline folders on a worker
   thread and fills the numbers in when that finishes (a failed count says so,
   with the reason as a tooltip), so the window is usable while it counts. Only
   a processing server or a single machine counts by itself: on a graphics-card
   PC (or when the role cannot be read) the table says "Not counted" and the
   Count button counts when a person presses it, because a walk of the whole
   shared drive from there starves that PC's watcher.
   Review Queues, when first shown, counts its queues the same way.

   The saved pipeline index (the list of videos per stage) is not refreshed at
   launch. The screens that list videos from it (the ground-truth tool, the
   legacy unified review widget) refresh it in the background when they open
   (index/refresh.py).

6. PANEL WIDTH: every tab is meant to be readable at the side panel's default
   width (a third of the window) with no horizontal scroll bar: text wraps, a
   long caption is shortened (the whole sentence is in its tooltip or a "?"
   button), drop-downs do not widen to their longest entry (ui/panel_fit.py).

USAGE
-----
    mousereach                              # Launch the four everyday tabs
    mousereach path/to/video.mp4            # Launch with the video shown in the viewer
    mousereach --reviews                    # Retired: prints a note, then opens the tabs
                                            # always present (review: Review Queues tab)

--step CHOICES
-------------
    dashboard, 2 - limit which of "1 - Pipeline" and "2 - Run Pipeline" show (the
                    other tabs are always there)
    0, 1, 4      - Crop Videos, DLC Analysis, View Features are not tabs any
                    more: the line printed names the command that opens each
                    (mousereach-crop-window, mousereach-dlc-window,
                    mousereach-view-features)
    2b, 3b, 4b   - retired (the old in-place review tabs): print a note

THE TABS
--------
    1 - Pipeline        - the dashboard: where the videos are, by place
    2 - Run Pipeline    - one pass of this machine's watcher, by hand: every step,
                          check and review queue the automatic watcher uses, then
                          filing
    3 - Review Queues   - open the review windows, release finished videos
    4 - Export          - the filed results as a spreadsheet
    Advanced tabs (check box, top right): 5 - Watcher (Watcher Control),
    6 - Quarantine, 7 - Setup
    "Set up this computer" (button, top right): what this computer does, how
    much of it MouseReach may use, its folders (the same as mousereach-setup)
    Not tabs, each its own command: Crop Videos (mousereach-crop-window), DLC
    Analysis (mousereach-dlc-window), View Features (mousereach-view-features),
    GT Tool (mousereach-gt), DLC Compare (mousereach-dlc-compare), FP/FN Review
    (mousereach-fpfn-review)

The list of every command, printed after this text by `mousereach --help`, is
built when the help is shown from the commands the installed package
registers, with one line each from mousereach/commands.py.
"""

import sys
from pathlib import Path


# =============================================================================
# TAB REGISTRY
# =============================================================================
# Each tab is (id, tab name, module, class, extra class arguments, the id it
# registers under with the state manager or None). The order here is the order
# of the tabs in the window, and the tab names start with their number ("1 -
# Pipeline") so the order shows in the names themselves. The ids, the --step
# names and the commands do not change with the titles.
#
# --step can limit the two step tabs (STEP_TABS); the other tabs are always
# there. Crop Videos, DLC Analysis and View Features (--step 0, 1, 4) are no
# longer tabs: --step names the command that opens each (REMOVED_STEPS).
#
# There is no step 3 tab any more: the old Review Tool (GroundTruthWidget with
# review_mode=True) saved into the algorithm's files and is retired.
# =============================================================================

TABS = [
    # Dashboard: Overview of all videos and their pipeline status; the tab shown
    # at launch. Its folder count runs on a worker thread.
    ("dashboard", "1 - Pipeline", "mousereach.dashboard.widget",
     "PipelineDashboard", {}, "dashboard"),

    # Run the pipeline by hand -- one pass of this machine's watcher
    # (the same code as Watcher Control's Run Once; see pipeline/batch_widget.py)
    ("2", "2 - Run Pipeline", "mousereach.pipeline.batch_widget", "UnifiedPipelineWidget",
     {}, "2"),

    # Review the videos the pipeline holds for a person
    ("queues", "3 - Review Queues", "mousereach.review.queue_launcher_widget",
     "ReviewQueuesWidget", {}, None),

    # The filed results as a spreadsheet, at the level a person picks -- the
    # same function as mousereach-results
    ("export_results", "4 - Export", "mousereach.export.results_widget",
     "ResultsExportWidget", {}, None),
]

# Added after the four, in this order, when the Advanced switch is on.
ADVANCED_TABS = [
    ("watcher", "5 - Watcher", "mousereach.watcher.control_widget",
     "WatcherControlWidget", {}, None),
    ("quarantine", "6 - Quarantine", "mousereach.watcher.quarantine_widget",
     "QuarantineWidget", {}, None),
    ("setup", "7 - Setup", "mousereach.setup.setup_widget", "SetupWidget", {}, None),
]

# The --step choices that limit which of the TABS show.
STEP_TABS = ("dashboard", "2")

# --step choices for tools that are not tabs any more: the command that opens
# each one in its own window.
REMOVED_STEPS = {
    "0": ("Crop Videos", "mousereach-crop-window"),
    "1": ("DLC Analysis", "mousereach-dlc-window"),
    "4": ("View Features", "mousereach-view-features"),
}

# Seconds-since-start stamps on the terminal progress lines.
_clock = [None]


def _start_clock():
    import time
    _clock[0] = time.time()


def _tprint(msg, end="\n"):
    """Print with an elapsed-time stamp."""
    import time
    elapsed = time.time() - (_clock[0] or time.time())
    print(f"[{elapsed:5.1f}s] {msg}", end=end, flush=True)


# The old review steps (2b, 3b, 4b) were tabs of the retired Review Tool.
# They are still accepted on the command line so an old shortcut does not fail
# with a usage error; they print REVIEW_STEPS_RETIRED and load no extra tab.
REVIEW_STEPS = ["2b", "3b", "4b"]
REVIEW_STEPS_RETIRED = (
    "Note: the old review tabs (--reviews, --step 2b/3b/4b) are retired. They\n"
    "saved corrections into the algorithm's own files, where the next run erased\n"
    "them. Review now happens from the Review Queues tab (mousereach-review-tool\n"
    "for triage, mousereach-fix-segmentation for cuts, mousereach-gt for reach\n"
    "frames). Without the automatic watcher, run videos from the Run Pipeline\n"
    "tab and review them from the Review Queues tab, then press 'Run the\n"
    "pipeline now' again. The per-step review screens (mousereach-segment-review,\n"
    "mousereach-review-reaches, mousereach-review-pellet-outcomes) show one\n"
    "step's output; they are not a route to filed results."
)
ALL_STEPS = ["dashboard", "0", "1", "2", "4"] + REVIEW_STEPS


def _launch_setup_only():
    """Launch napari showing ONLY the first-run Setup widget.

    Used when the pipeline paths are not configured yet, so the operator can
    configure from the app instead of a terminal. After saving, they relaunch
    ``mousereach`` normally.
    """
    import os
    os.environ.setdefault('NAPARI_DISABLE_PLUGIN_AUTOLOAD', '1')
    os.environ.setdefault('NAPARI_DISABLE_PLUGINS', '1')
    try:
        import napari
        from napari.utils.notifications import show_info
        from mousereach.setup.setup_widget import SetupWidget, in_scroll_area
        viewer = napari.Viewer(title="MouseReach Setup")

        def _saved():
            show_info("Configuration saved. Close this window and run 'mousereach' again.")

        viewer.window.add_dock_widget(
            in_scroll_area(SetupWidget(viewer, on_saved=_saved)),
            name="Set up this computer", area="right"
        )
        from mousereach.ui.idle_guard import run_app
        run_app("Setup")
    except Exception as e:
        print(f"Could not open the Setup screen: {e}")
        print("Configure from a terminal instead:  mousereach-setup")


# What the last launch() built (viewer, state manager, tabs): for tests and
# diagnostics only.
last_launch = None


class Tab:
    """One launcher tab: its id, its dock and its LazyTab."""

    def __init__(self, step_id, name, lazy, dock, advanced=False):
        self.step_id = step_id
        self.name = name
        self.lazy = lazy
        self.dock = dock
        self.advanced = advanced


class TabSet(list):
    """The tabs of a launch, in tab order (a list of Tab). The Advanced tabs
    join the list the first time the switch is turned on and stay in it,
    hidden, when it is turned off."""

    switch = None          # the "Advanced tabs" check box
    setup_button = None    # the "Set up this computer" button
    setup_window = None    # the window it opened, once pressed
    set_advanced = None    # set_advanced(True / False): what the switch does

    def shown(self):
        """The tabs on the tab bar now."""
        return [t for t in self if not t.dock.isHidden()]


def _tab_builder(name, module_path, class_name, viewer, ctor_kwargs):
    """The function that imports a tab's module and constructs its widget,
    printing the same OK / SKIP / ERROR line the launcher always printed."""
    def build():
        from importlib import import_module
        _tprint(f"  Opening {name}...", end=" ")
        try:
            module = import_module(module_path)
            widget = getattr(module, class_name)(viewer, **ctor_kwargs)
        except ImportError as e:
            print(f"SKIP ({e})")
            raise
        except Exception as e:
            print(f"ERROR ({e})")
            raise
        print("OK")
        return widget
    return build


def add_tabs(viewer, state, steps, front=None):
    """Add the four everyday tabs to the viewer's right dock, tabbed together,
    and the Advanced switch that adds three more.

    Nothing is built here except the tab in front when the window opens (the
    first one, or the tab ``front`` names: ``--step dashboard`` puts the
    dashboard there): the others are LazyTabs that build when first shown. The Advanced
    tabs do not even have a dock until the switch is first turned on. Returns
    the TabSet (a list of Tab records, in tab order)."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QPushButton, QWidget
    from mousereach.state import connect_widget_to_state
    from mousereach.ui.lazy_tab import LazyTab
    from mousereach.ui.panel_fit import DEFAULT_PANEL_WIDTH

    tabs = TabSet()
    main_window = viewer.window._qt_window

    def add(entry, advanced=False):
        step_id, name, module_path, class_name, ctor_kwargs, state_id = entry
        lazy = LazyTab(
            name, _tab_builder(name, module_path, class_name, viewer, ctor_kwargs))
        dock = viewer.window.add_dock_widget(lazy.scroll, name=name, area="right")
        tab = Tab(step_id, name, lazy, dock, advanced)
        tabs.append(tab)

        def opened(widget, tab=tab):
            if state_id:
                connect_widget_to_state(widget, state, state_id)
                # A video loaded before this tab existed: hand it over, as the
                # state manager did for every tab at launch.
                state.catch_up_widget(state_id)
            _tab_shown(tab)

        lazy.opened.connect(opened)
        lazy.failed.connect(lambda reason: print(f"  ({reason})"))
        # A tab builds when it is shown.
        dock.visibilityChanged.connect(
            lambda visible, t=tab: _on_visibility(t, visible))
        return tab

    for entry in TABS:
        if entry[0] in STEP_TABS and entry[0] not in steps:
            continue
        add(entry)
    docks = [t.dock for t in tabs]

    # Tabify all dock widgets together (stack as tabs)
    for i in range(1, len(docks)):
        main_window.tabifyDockWidget(docks[0], docks[i])

    # Give the video room to be watched. Every tool docks on the right and is
    # tabbed into ONE stack, so the stack is as wide as its widest page unless
    # each page can give way: every tab sits in a scroll area, and each tool's
    # widgets wrap and shrink to the panel (ui/panel_fit.py) so none needs the
    # scroll bar at this width. Ask for about a third of the window.
    if docks:
        try:
            _want = max(DEFAULT_PANEL_WIDTH, int(main_window.width() * 0.34))
            main_window.resizeDocks(docks, [_want] * len(docks), Qt.Horizontal)
        except Exception as _e:
            print(f"  (could not set the panel width: {_e})")

    # The Advanced switch: three more tabs, after the four. WHY a check box in
    # the window's top right corner: it is above the side panel, and a docked
    # tab bar has no place for a widget of its own. Off at every launch and
    # never remembered.
    def set_advanced(on):
        advanced = [t for t in tabs if t.advanced]
        if on and not advanced and docks:
            # Adding docks must not change which tab is in front: a tab is built
            # when it is shown, and the new ones are not wanted yet.
            in_front = next((t for t in tabs if t.dock.isVisible()), None)
            for entry in ADVANCED_TABS:
                tab = add(entry, advanced=True)
                main_window.tabifyDockWidget(docks[0], tab.dock)
            if in_front is not None:
                in_front.dock.raise_()
            advanced = [t for t in tabs if t.advanced]
        elif on:
            for t in advanced:
                t.dock.show()
        else:
            if any(t.dock.isVisible() for t in advanced) and docks:
                docks[0].raise_()           # leave a tab that is about to go
            for t in advanced:
                t.dock.hide()

    switch = QCheckBox("Advanced tabs")
    switch.setChecked(False)
    switch.setToolTip("Also show Watcher Control, Quarantine and Setup.")
    switch.toggled.connect(set_advanced)

    # The setup window, one button in the same corner.
    def open_setup():
        if tabs.setup_window is None or not tabs.setup_window.isVisible():
            from mousereach.setup.setup_widget import SetupWindow
            tabs.setup_window = SetupWindow(main_window, viewer)
        tabs.setup_window.show()
        tabs.setup_window.raise_()

    setup_button = QPushButton("Set up this computer")
    setup_button.setToolTip("Say what this computer does for MouseReach, how much "
                            "of it may be used and where the folders are.")
    setup_button.clicked.connect(lambda _checked=False: open_setup())
    tabs.setup_button = setup_button
    try:
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 4, 0)
        row.addWidget(setup_button)
        row.addWidget(switch)
        main_window.menuBar().setCornerWidget(corner, Qt.TopRightCorner)
        corner.show()
    except Exception as e:
        print(f"  (could not place the Advanced switch: {e})")
    tabs.switch = switch
    tabs.set_advanced = set_advanced

    # The tab showing when the window opens is built now: a person is looking
    # at it.
    if docks:
        first = next((t for t in tabs if t.step_id == front), tabs[0])
        first.lazy.build_now()
        first.dock.raise_()
        # The tab bar does not exist until the window has laid the docks out, so
        # a raise made now can find nothing to select: raise again on the next
        # turn of the event loop. (Whichever tab is first is in front at launch.)
        from qtpy.QtCore import QTimer
        QTimer.singleShot(0, first.dock.raise_)
    return tabs


def open_tab(step_id):
    """The widget of this window's tab ``step_id``, built now if it is not
    built yet, with its tab brought to the front; None when this process has
    no such tab (no launcher window, or ``--step`` left it out).

    WHY: something outside the tab (the dashboard's Run pipeline button) that
    needs the tab's widget must use THE tab's widget. Making another one would
    leave a second widget (and its timers) beside the tab, and a third when
    the tab is opened later."""
    ll = last_launch
    if not ll:
        return None
    for tab in ll["tabs"]:
        if tab.step_id == step_id:
            try:
                tab.dock.show()
                tab.lazy.build_now()
                tab.dock.raise_()
            except RuntimeError:        # the window is closing
                return None
            return tab.lazy.widget
    return None


def _on_visibility(tab, visible):
    """A dock became (in)visible: build its tab the first time it is shown."""
    if not visible:
        return
    if tab.lazy.built:
        _tab_shown(tab)
    else:
        tab.lazy.request()      # builds, then _tab_shown runs from `opened`


def _tab_shown(tab):
    """A tab is shown (and built): say so on the terminal. No tab here needs a
    video loaded into it from outside: the state manager hands the shared video
    to the tabs that show one (state.catch_up_widget, at build)."""
    if tab.lazy.widget is not None:
        print(f"[MouseReach] Tab switched to {tab.step_id}")


def launch(video_path=None, steps=None):
    """
    Launch MouseReach tools in a napari viewer.

    This is the main entry point. It:
    1. Checks the configuration
    2. Creates a napari viewer window
    3. Adds one dock tab per tool. Only the first tab is built now; every
       other tab holds a short note and builds (imports its modules, reads
       what it needs) the first time it is shown (ui/lazy_tab.py)
    4. Sets up cross-widget communication via StateManager as each tab opens
    5. Optionally auto-loads a video

    Args:
        video_path: Optional path to video file to auto-load on startup
        steps: List of step IDs to launch (default: all).
               Valid IDs: 'dashboard', '0', '1', '2', '2b', '3b', '4b', '4'
    """
    import os
    _start_clock()
    tprint = _tprint

    # === Configuration validation ===
    # Ensure paths are configured before proceeding
    tprint("Loading configuration...", end=" ")
    from mousereach.settings_file import DamagedSettingsFile
    try:
        from mousereach.config import Paths
    except DamagedSettingsFile as e:
        # A damaged ~/.mousereach/config.json: say what is wrong, then open
        # the Setup screen, which shows the same message in red and refuses
        # to save over the file. WHY not the full app: every tool reads its
        # folders from that file, and running on "nothing set" would hide
        # the damage behind "not configured".
        print("FAILED")
        print("\n" + "=" * 60)
        print("[FAIL] %s" % e)
        print("Opening the Setup screen, which shows this message too.")
        print("=" * 60 + "\n")
        _launch_setup_only()
        raise SystemExit(1)   # not sys.exit: launch() binds sys locally further down
    print("OK")
    if not Paths.is_configured():
        print("\n" + "=" * 60)
        print("MouseReach is not configured yet -- opening the Setup screen.")
        print("(You can also configure from a terminal with: mousereach-setup)")
        print("=" * 60 + "\n")
        _launch_setup_only()
        return

    # Validate paths exist (warn but continue if NAS is missing)
    problems = Paths.validate()
    critical_problems = [p for p in problems if "PROCESSING_ROOT" in p and "not configured" not in p]
    if critical_problems:
        print("\n" + "=" * 60)
        print("MouseReach Configuration Issues")
        print("=" * 60)
        for p in critical_problems:
            print(f"  - {p}")
        print("\nRun 'mousereach-setup' to fix.")
        print("=" * 60 + "\n")
        import sys
        sys.exit(1)

    # Non-critical warnings (e.g., NAS not configured)
    warnings = [p for p in problems if p not in critical_problems]
    if warnings:
        for w in warnings:
            tprint(f"Note: {w}")

    # === Network drive optimization ===
    # On network drives, napari's plugin discovery is extremely slow (18+ min!)
    # because it scans all packages over the network.
    #
    # CRITICAL: Disable napari's automatic plugin discovery
    # We don't need napari plugins - MouseReach loads its own widgets directly
    os.environ['NAPARI_DISABLE_PLUGIN_AUTOLOAD'] = '1'

    # Also try the npe2 skip (napari plugin engine v2)
    os.environ['NAPARI_DISABLE_PLUGINS'] = '1'

    # Move cache/settings to local drive to avoid network I/O
    if os.path.exists('C:/'):
        local_cache = os.path.expanduser('~/AppData/Local/napari')
        os.makedirs(local_cache, exist_ok=True)
        os.environ.setdefault('XDG_CONFIG_HOME', local_cache)
        os.environ.setdefault('XDG_CACHE_HOME', os.path.join(local_cache, 'cache'))
        os.environ.setdefault('NAPARI_SETTINGS', os.path.join(local_cache, 'settings.yaml'))

    # (The pipeline index is not refreshed here: the few screens that list
    # videos from it refresh it in the background when they open --
    # index/refresh.py, ui/index_refresh.py.)

    # Progress feedback for slow imports
    tprint("Loading napari...", end=" ")
    import napari
    print("OK")

    tprint("Loading state manager...", end=" ")
    from mousereach.state import MouseReachStateManager
    print("OK")

    # Decided before the default is filled in: ALL_STEPS still lists the
    # retired review steps, so testing after it would print the note on
    # every plain start.
    review_steps_asked_for = steps is not None and any(s in REVIEW_STEPS for s in steps)
    # A tool that is not a tab any more: say which command opens it, and open
    # the window without it.
    for step in (steps or []):
        if step in REMOVED_STEPS:
            tool, command = REMOVED_STEPS[step]
            print(f"Note: {tool} is not a tab any more. Open it with: {command}")
    if steps is not None:
        steps = [x for x in steps if x not in REMOVED_STEPS] or None
    # The step tab asked for first is the one in front (--step dashboard).
    front = next((x for x in (steps or []) if x in STEP_TABS), None)
    if steps is None:
        steps = ALL_STEPS

    tprint("Creating viewer...", end=" ")
    viewer = napari.Viewer(title="MouseReach Tools")
    print("OK")

    # Create state manager for shared video and cross-widget communication
    state = MouseReachStateManager(viewer)

    if review_steps_asked_for:
        print(REVIEW_STEPS_RETIRED)

    tprint("Adding tabs (a tab builds when it is first shown):")
    tabs = add_tabs(viewer, state, steps, front=front)

    if not tabs:
        print("\nNo tools could be loaded!")
        print("Make sure MouseReach is installed:")
        print("  pip install -e /path/to/MouseReach")
        return

    print(f"\n{len(tabs)} tabs ready; each one opens when you first click it "
          f"(tick 'Advanced tabs' for {len(ADVANCED_TABS)} more)")

    # For tests and diagnostics: what this launch built.
    global last_launch
    last_launch = {"viewer": viewer, "state": state, "tabs": tabs}

    # Print keyboard shortcuts
    print("\n" + "=" * 50)
    print("KEYBOARD SHORTCUTS")
    print("=" * 50)
    print("\nNavigation (all):")
    print("  Left/Right - Step 1 frame")
    print("  Shift+Left/Right - Step 10 frames")
    print("=" * 50)

    # Print fast launch tip
    print("\nTIP: For faster loading, open one tool on its own:")
    print("  mousereach-review-tool             # Triage review window")
    print("  mousereach-fix-segmentation        # Correct a video's segment cuts")
    print("  mousereach-gt video.mp4            # Ground Truth tool")
    print("  mousereach-view-features           # Feature viewer (plays a video with its reaches)")
    print("  mousereach-segment-review video.mp4      # Boundary review only (~15s)")
    # WHY with an argument: without --outcomes/--reaches or --dir these two
    # print their usage and open nothing.
    print("  mousereach-review-pellet-outcomes --outcomes FILE  # Outcome review only (~15s)")
    print("  mousereach-review-reaches --reaches FILE           # Reach review only (~15s)")
    # WHY said here: the three per-step screens above read like the by-hand
    # route. They show one step's output; filed results come from the two tabs.
    print("No automatic watcher? Run videos from the Run Pipeline tab, review them")
    print("from the Review Queues tab, then press 'Run the pipeline now' again.")
    print("(The per-step screens above are not a route to filed results.)")

    # Auto-load video if provided
    if video_path:
        video_path = Path(video_path)
        if video_path.exists():
            print(f"\nLoading video: {video_path.name}")
            from qtpy.QtCore import QTimer

            # The state manager hands the video to every tab that shows one.
            QTimer.singleShot(500, lambda: state.load_video(video_path))
        else:
            print(f"\nWarning: Video not found: {video_path}")

    from mousereach.ui.idle_guard import run_app
    run_app("Tools")


def _open_alone(module_path, command, what, takes_file=False):
    """Open one tool in a window of its own, the way its module's own main()
    does. ``--help`` / ``-h`` print a short usage and exit without opening
    anything. The napari plugin search is switched off first: on a network
    drive it can take many minutes (see launch())."""
    import argparse
    import os
    from importlib import import_module
    parser = argparse.ArgumentParser(
        prog=command, description="Open %s in a window of its own." % what)
    if takes_file:
        parser.add_argument("file", nargs="?", help="a features file to open (*_features.json)")
    # Anything else on the line is ignored, as it always was; only -h/--help acts.
    parser.parse_known_args()
    os.environ.setdefault('NAPARI_DISABLE_PLUGIN_AUTOLOAD', '1')
    os.environ.setdefault('NAPARI_DISABLE_PLUGINS', '1')
    import_module(module_path).main()


def crop_window():
    """mousereach-crop-window: Crop Videos in a window of its own (it is not a
    tab of the mousereach window; mousereach-crop is the command-line twin)."""
    _open_alone("mousereach.video_prep.widget", "mousereach-crop-window", "Crop Videos")


def dlc_window():
    """mousereach-dlc-window: DLC Analysis in a window of its own (it is not a
    tab; mousereach-dlc-batch and mousereach-dlc-quality are the command-line
    twins)."""
    _open_alone("mousereach.dlc.widget", "mousereach-dlc-window", "DLC Analysis")


def view_features():
    """mousereach-view-features: the feature viewer in a window of its own (it
    is not a tab; mousereach-grasp-review prints a text summary of a features
    file)."""
    _open_alone("mousereach.kinematics.widget", "mousereach-view-features", "the feature viewer",
                takes_file=True)


def _help_epilog() -> str:
    """The text after the options in ``mousereach --help``: the parts of this
    module's docstring a user needs (what the window is, USAGE, --step, THE
    TABS; not the design notes), then the list of every installed command
    (commands.py, read from the package's metadata, importing none of the
    commands' modules). Never raises: it is built on every launch, not only
    for --help, so anything that goes wrong here falls back to the docstring
    alone rather than stopping the window from opening."""
    doc = __doc__ or ""
    try:
        from mousereach.commands import command_list_text
        intro = ("Launch the everyday MouseReach tools in one napari window with "
                 "tabbed widgets.\n\n")
        start = doc.find("USAGE\n")
        return (intro + (doc[start:] if start >= 0 else doc) + "\n"
                + command_list_text())
    except Exception:
        return doc


def main():
    """Parse args and launch."""
    # Immediate feedback - shows before ANY heavy imports
    # This confirms the command is running (network drive imports can take 10-30s)
    print("\nMouseReach Tools Launcher v2.3.0")
    print("Loading... (first launch may take 30-60s on network drives)")
    print("", flush=True)  # Force flush to terminal immediately

    import argparse

    parser = argparse.ArgumentParser(
        description="Launch MouseReach tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_help_epilog()
    )
    parser.add_argument('video', nargs='?', type=Path,
                        help="Optional video file to auto-load")
    parser.add_argument('--step', '-s', type=str, action='append',
                        choices=ALL_STEPS,
                        help="Limit the tabs to these steps (dashboard, 2); can be used "
                             "multiple times. 0, 1 and 4 are not tabs any more: they "
                             "print the command that opens that tool.")
    parser.add_argument('--reviews', '-r', action='store_true',
                        help="Retired (the old in-place review tabs): prints a "
                             "note and opens the tabs that are always present; "
                             "review from the Review Queues tab")

    args = parser.parse_args()

    # Determine which steps to load
    if args.reviews:
        steps = REVIEW_STEPS
    elif args.step:
        steps = args.step
    else:
        steps = None  # All steps

    launch(video_path=args.video, steps=steps)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
MouseReach All Tools Launcher
=============================

Launch all MouseReach tools in a single napari window with tabbed widgets.

ARCHITECTURE OVERVIEW
---------------------
This launcher creates a napari viewer and loads multiple widgets as dock tabs:

    +----------------------------------------------------------------+
    |  napari Viewer Window                                          |
    |  +----------------------+-------------------------------------+|
    |  |                      |  Dock Area (right side)             ||
    |  |   Video Display      |  +---------------------------------+||
    |  |   (shared by all     |  | [Dashboard][0-Crop][1-DLC]...   |||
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

3. TAB ORDER: Widgets load in pipeline order:
   Dashboard -> Step 0 -> Step 1 -> Step 2 -> Step 4 -> GT Tool -> ...

4. REVIEW: the "Review Queues" tab opens the review window (triage) and the
   re-segmentation review. The old "3 - Review Tool" tab, which edited the
   algorithm's JSON files in place, is retired (see review/retired_saves.py):
   a re-run erased its corrections and the watcher never read them.

5. START-UP: the window opens with every tab present but only the first one
   (the dashboard) built. Any other tab holds a one-line note and builds --
   imports its tool's modules and does its start-up reads (folder scans, queue
   counts, version and settings files) -- the first time it is shown; the GT
   Tool tab also brings the pipeline index (the saved list of videos per
   stage) up to date then. A tab that cannot be built says why in its place.
   The dashboard counts the pipeline folders when it is shown, so with it as
   the first tab that count runs at launch.

6. PANEL WIDTH: every tab is meant to be readable at the side panel's default
   width (a third of the window) with no horizontal scroll bar: text wraps, a
   long caption is shortened (the whole sentence is in its tooltip or a "?"
   button), drop-downs do not widen to their longest entry (ui/panel_fit.py).

ENTRY POINTS
------------
This file provides these CLI commands (defined in pyproject.toml):
    mousereach          - Launch all tools
    MouseReach          - Alias for mousereach

USAGE
-----
    mousereach                              # Launch all tools
    mousereach path/to/video.mp4            # Launch with video pre-loaded
    mousereach --reviews                    # Retired: prints a note, then opens the tabs
                                            # always present (review: Review Queues tab)

PIPELINE STEPS
--------------
    0   - Video Prep (crop 8-camera collages to single animals)
    1   - DLC Analysis (run DeepLabCut pose estimation)
    2   - Run Pipeline (one pass of this machine's watcher, by hand: every step,
          check and review queue the automatic watcher uses, then filing)
    3   - (retired: the old in-place Review Tool; use the Review Queues tab)
    4   - View Features (visualize extracted kinematics)
    GT  - Ground Truth Tool (create evaluation datasets)
"""

import sys
from pathlib import Path


# =============================================================================
# WIDGET REGISTRY
# =============================================================================
# Each widget is defined as: (step_id, display_name, module_path, class_name)
#
# The step_id determines tab order in the UI:
#   dashboard < 0 < 1 < 2 < 4 < GT
#
# There is no step 3 tab any more: the old Review Tool (GroundTruthWidget with
# review_mode=True) saved into the algorithm's files and is retired.
# =============================================================================

WIDGETS = [
    # Dashboard: Overview of all videos and their pipeline status
    ("dashboard", "Pipeline Dashboard", "mousereach.dashboard.widget", "PipelineDashboard"),

    # Step 0: Crop 8-camera collage videos into single-animal videos
    ("0", "0 - Crop Videos", "mousereach.video_prep.widget", "VideoPrepWidget"),

    # Step 1: Run DeepLabCut pose estimation (typically on GPU machine)
    ("1", "1 - DLC Analysis", "mousereach.dlc.widget", "DLCWidget"),

    # Step 2: run the pipeline by hand -- one pass of this machine's watcher
    # (the same code as Watcher Control's Run Once; see pipeline/batch_widget.py)
    ("2", "2 - Run Pipeline", "mousereach.pipeline.batch_widget", "UnifiedPipelineWidget"),

    # Step 4: Visualize extracted kinematic features (trajectories, velocities, etc.)
    ("4", "4 - View Features", "mousereach.kinematics.widget", "DataViewerWidget"),
]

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


def _refresh_pipeline_index():
    """Bring the pipeline index (the saved list of videos per stage) up to date.

    Only the GT Tool tab reads it (its "videos that need review" list), so this
    runs when that tab is first shown, off the screen's thread, and not at
    launch. WHY not in the window: refreshing a stale folder scans it over the
    network, and a window that waits on that looks hung."""
    tprint = _tprint
    tprint("Checking pipeline index...", end=" ")
    try:
        from mousereach.config import Paths
        from mousereach.index import PipelineIndex

        index = PipelineIndex()
        if index.index_path.exists():
            index.load()
            # Check if index is stale (any folders modified since last scan)
            stale_folders = index.check_stale_folders()
            if stale_folders:
                print(f"{len(stale_folders)} folders changed")
                tprint(f"Updating index for {len(stale_folders)} folders...", end=" ")
                for folder in stale_folders:
                    index.refresh_folder(folder)
                index.save()
                print("OK")
            else:
                print("OK (up to date)")
        else:
            # No index exists - create it
            print("not found, building...")
            tprint("Building pipeline index (first time, may take a minute)...", end=" ")
            if Paths.PROCESSING_ROOT.exists():
                index.rebuild(progress_callback=lambda c, t, m: None)
                index.save()
                print("OK")
            else:
                print("SKIP (no processing folder)")
    except Exception as e:
        print(f"SKIP ({e})")


# The tabs after the numbered steps: always present, in this order, whatever
# --step asks for. Each entry is (id, tab name, module, class, extra arguments
# for the class, the id it registers under with the state manager or None, the
# method to call once the widget is docked or None, the read only this tab
# needs before it is built or None).
#
# WHY a hook name and not code here: the two viewers bind Space/S/E on the
# shared viewer, which only makes sense once their tab exists.
EXTRA_TABS = [
    ("gt", "GT Tool", "mousereach.review.ground_truth_widget", "GroundTruthWidget",
     {"review_mode": False}, "gt", None, _refresh_pipeline_index),
    ("watcher", "Watcher Control", "mousereach.watcher.control_widget",
     "WatcherControlWidget", {}, None, None, None),
    ("queues", "Review Queues", "mousereach.review.queue_launcher_widget",
     "ReviewQueuesWidget", {}, None, None, None),
    ("export_results", "Export results", "mousereach.export.results_widget",
     "ResultsExportWidget", {}, None, None, None),
    ("quarantine", "Quarantine", "mousereach.watcher.quarantine_widget",
     "QuarantineWidget", {}, None, None, None),
    ("setup", "Setup", "mousereach.setup.setup_widget", "SetupWidget",
     {}, None, None, None),
    ("dlc_compare", "DLC Compare", "mousereach.dlc_compare.widget",
     "DLCCompareWidget", {}, None, "_setup_keybindings", None),
    ("fpfn_review", "FP/FN Review", "mousereach.fpfn_review.widget",
     "FPFNReviewWidget", {}, None, "_setup_keybindings", None),
]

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
ALL_STEPS = [w[0] for w in WIDGETS] + REVIEW_STEPS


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
        from mousereach.setup.setup_widget import SetupWidget
        viewer = napari.Viewer(title="MouseReach Setup")

        def _saved():
            show_info("Configuration saved. Close this window and run 'mousereach' again.")

        viewer.window.add_dock_widget(
            SetupWidget(viewer, on_saved=_saved), name="Setup", area="right"
        )
        napari.run()
    except Exception as e:
        print(f"Could not open the Setup screen: {e}")
        print("Configure from a terminal instead:  mousereach-setup")


# What the last launch() built (viewer, state manager, tabs): for tests and
# diagnostics only.
last_launch = None


class Tab:
    """One launcher tab: its id, its dock and its LazyTab."""

    def __init__(self, step_id, name, lazy, dock):
        self.step_id = step_id
        self.name = name
        self.lazy = lazy
        self.dock = dock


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


def add_tabs(viewer, state, steps):
    """Add every tab to the viewer's right dock, tabbed together.

    Nothing is built here except the first tab (the one showing when the window
    opens): the others are LazyTabs that build when first shown. Returns the
    list of Tab records, in tab order."""
    from mousereach.state import connect_widget_to_state
    from mousereach.ui.lazy_tab import LazyTab
    from mousereach.ui.panel_fit import DEFAULT_PANEL_WIDTH

    tabs = []

    def add(step_id, name, module_path, class_name, ctor_kwargs=None,
            state_id=None, after_dock=None, prepare=None):
        lazy = LazyTab(
            name, _tab_builder(name, module_path, class_name, viewer, ctor_kwargs or {}),
            prepare=prepare,
            preparing_note=("Checking the list of videos that need review..."
                            if prepare is not None else None))
        dock = viewer.window.add_dock_widget(lazy.scroll, name=name, area="right")
        tab = Tab(step_id, name, lazy, dock)
        tabs.append(tab)

        def opened(widget, tab=tab):
            if state_id:
                connect_widget_to_state(widget, state, state_id)
                # A video loaded before this tab existed: hand it over, as the
                # state manager did for every tab at launch.
                state.catch_up_widget(state_id)
            if after_dock:
                try:
                    getattr(widget, after_dock)()
                except Exception as e:
                    print(f"  ({name}: {after_dock} failed: {e})")
            _tab_shown(tab, state)

        lazy.opened.connect(opened)
        lazy.failed.connect(lambda reason: print(f"  ({reason})"))
        return tab

    for step_id, name, module_path, class_name in WIDGETS:
        if step_id not in steps:
            continue
        add(step_id, name, module_path, class_name, state_id=step_id)
    for (step_id, name, module_path, class_name, ctor_kwargs, state_id, after_dock,
         prepare) in EXTRA_TABS:
        add(step_id, name, module_path, class_name, ctor_kwargs, state_id,
            after_dock, prepare)

    docks = [t.dock for t in tabs]

    # Tabify all dock widgets together (stack as tabs)
    if len(docks) > 1:
        main_window = viewer.window._qt_window
        for i in range(1, len(docks)):
            main_window.tabifyDockWidget(docks[0], docks[i])

    # Give the video room to be watched. Every tool docks on the right and is
    # tabbed into ONE stack, so the stack is as wide as its widest page unless
    # each page can give way: every tab sits in a scroll area, and each tool's
    # widgets wrap and shrink to the panel (ui/panel_fit.py) so none needs the
    # scroll bar at this width. Ask for about a third of the window.
    if docks:
        try:
            from qtpy.QtCore import Qt as _Qt
            _main = viewer.window._qt_window
            _want = max(DEFAULT_PANEL_WIDTH, int(_main.width() * 0.34))
            _main.resizeDocks(docks, [_want] * len(docks), _Qt.Horizontal)
        except Exception as _e:
            print(f"  (could not set the panel width: {_e})")

    # A tab builds when it is shown. Connected before the first tab is raised.
    for tab in tabs:
        tab.dock.visibilityChanged.connect(
            lambda visible, t=tab: _on_visibility(t, state, visible))

    # The tab showing when the window opens is built now: a person is looking
    # at it.
    if docks:
        tabs[0].lazy.build_now()
        docks[0].raise_()
    return tabs


def _on_visibility(tab, state, visible):
    """A dock became (in)visible: build its tab the first time it is shown."""
    if not visible:
        return
    if tab.lazy.built:
        _tab_shown(tab, state)
    else:
        tab.lazy.request()      # builds, then _tab_shown runs from `opened`


def _tab_shown(tab, state):
    """When a tab is shown: load the active video into it if it needs one.
    Tabs that handle their own video loading are left alone."""
    step_id = tab.step_id
    widget = tab.lazy.widget
    if widget is None:
        return
    print(f"[MouseReach] Tab switched to {step_id}")

    # Skip widgets that handle their own video loading (dashboard, prep, unified review)
    if step_id in ["dashboard", "0", "1", "2", "review"]:
        return

    # Only feature viewer (step 4) needs external video loading
    if step_id == "4":
        widget_has_video = (
            hasattr(widget, 'video_layer') and
            widget.video_layer is not None and
            hasattr(widget, 'video_path') and
            widget.video_path is not None
        )

        if not widget_has_video and state.active_video_path:
            print(f"[MouseReach]   Loading active video into {step_id}: {state.active_video_path.name}")
            state.load_active_video_into_widget(step_id)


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

    # (The pipeline index is not refreshed here any more: only the GT Tool tab
    # reads it, so the refresh runs when that tab is first shown --
    # _refresh_pipeline_index.)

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
    tabs = add_tabs(viewer, state, steps)

    if not tabs:
        print("\nNo tools could be loaded!")
        print("Make sure MouseReach is installed:")
        print("  pip install -e /path/to/MouseReach")
        return

    print(f"\n{len(tabs)} tabs ready; each one opens when you first click it")

    # For tests and diagnostics: what this launch built.
    global last_launch
    last_launch = {"viewer": viewer, "state": state, "tabs": tabs}

    # Print keyboard shortcuts
    print("\n" + "=" * 50)
    print("KEYBOARD SHORTCUTS")
    print("=" * 50)
    print("\nStep 5 (Features):")
    print("  SPACE - Play/pause")
    print("  1-5   - Speed (1x/2x/4x/8x/16x)")
    print("  J     - Jump to interaction")
    print("\nNavigation (all):")
    print("  Left/Right - Step 1 frame")
    print("  Shift+Left/Right - Step 10 frames")
    print("=" * 50)

    # Print fast launch tip
    print("\nTIP: For faster loading, open one tool on its own:")
    print("  mousereach-review-tool             # Triage review window")
    print("  mousereach-fix-segmentation        # Correct a video's segment cuts")
    print("  mousereach-gt video.mp4            # Ground Truth tool")
    print("  mousereach-segment-review video.mp4      # Boundary review only (~15s)")
    print("  mousereach-review-pellet-outcomes        # Outcome review only (~15s)")
    print("  mousereach-review-reaches                # Reach review only (~15s)")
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

    napari.run()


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
        epilog=__doc__
    )
    parser.add_argument('video', nargs='?', type=Path,
                        help="Optional video file to auto-load")
    parser.add_argument('--step', '-s', type=str, action='append',
                        choices=ALL_STEPS,
                        help="Launch specific step(s). Can be used multiple times.")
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

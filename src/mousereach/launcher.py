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
        from mousereach.ui.idle_guard import run_app
        run_app("Setup")
    except Exception as e:
        print(f"Could not open the Setup screen: {e}")
        print("Configure from a terminal instead:  mousereach-setup")


def launch(video_path=None, steps=None):
    """
    Launch MouseReach tools in a napari viewer.

    This is the main entry point. It:
    1. Checks/updates the pipeline index (video database)
    2. Creates a napari viewer window
    3. Loads each widget as a dock tab
    4. Sets up cross-widget communication via StateManager
    5. Optionally auto-loads a video

    Args:
        video_path: Optional path to video file to auto-load on startup
        steps: List of step IDs to launch (default: all).
               Valid IDs: 'dashboard', '0', '1', '2', '2b', '3b', '4b', '4'
    """
    import os
    import time
    start_time = time.time()

    def tprint(msg, end="\n"):
        """Print with elapsed time timestamp."""
        elapsed = time.time() - start_time
        print(f"[{elapsed:5.1f}s] {msg}", end=end, flush=True)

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

    # === Pre-check index BEFORE napari launches ===
    # This avoids hangs in the GUI by updating index in terminal first
    tprint("Checking pipeline index...", end=" ")
    try:
        from mousereach.index import PipelineIndex
        # Note: Paths already imported above for validation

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

    # Progress feedback for slow imports
    tprint("Loading napari...", end=" ")
    import napari
    print("OK")

    tprint("Loading state manager...", end=" ")
    from importlib import import_module
    from mousereach.state import MouseReachStateManager, connect_widget_to_state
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

    widgets_loaded = []
    dock_widgets = []

    if review_steps_asked_for:
        print(REVIEW_STEPS_RETIRED)

    tprint("Loading widgets:")

    # Load widgets in pipeline order. (No "3 - Review Tool" tab: retired, see
    # REVIEW_STEPS_RETIRED.)
    for step_id, name, module_path, class_name in WIDGETS:
        if step_id not in steps:
            continue

        tprint(f"  {name}...", end=" ")
        try:
            module = import_module(module_path)
            widget_class = getattr(module, class_name)
            widget = widget_class(viewer)
            dw = viewer.window.add_dock_widget(widget, name=name, area="right")
            widgets_loaded.append((step_id, widget))
            dock_widgets.append(dw)

            # Register widget with state manager
            connect_widget_to_state(widget, state, step_id)

            print("OK")
        except ImportError as e:
            print(f"SKIP ({e})")
        except Exception as e:
            print(f"ERROR ({e})")

    # Load GT Tool (for researchers creating ground truth files)
    tprint("  GT Tool (for researchers)...", end=" ")
    try:
        from mousereach.review.ground_truth_widget import GroundTruthWidget
        gt_widget = GroundTruthWidget(viewer, review_mode=False)
        dw = viewer.window.add_dock_widget(gt_widget, name="GT Tool", area="right")
        widgets_loaded.append(("gt", gt_widget))
        dock_widgets.append(dw)
        connect_widget_to_state(gt_widget, state, "gt")
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")


    # Load Watcher Control (start/stop/monitor/configure the auto-processor)
    tprint("  Watcher Control...", end=" ")
    try:
        from mousereach.watcher.control_widget import WatcherControlWidget
        watch_widget = WatcherControlWidget(viewer)
        dw = viewer.window.add_dock_widget(watch_widget, name="Watcher Control", area="right")
        widgets_loaded.append(("watcher", watch_widget))
        dock_widgets.append(dw)
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Load Review Queues (open + clear the Triage / Deep-Review folders)
    tprint("  Review Queues...", end=" ")
    try:
        from mousereach.review.queue_launcher_widget import ReviewQueuesWidget
        rq_widget = ReviewQueuesWidget(viewer)
        dw = viewer.window.add_dock_widget(rq_widget, name="Review Queues", area="right")
        widgets_loaded.append(("queues", rq_widget))
        dock_widgets.append(dw)
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Load Export results (the filed results as a spreadsheet, at the level a
    # person picks -- the same function as mousereach-results)
    tprint("  Export results...", end=" ")
    try:
        from mousereach.export.results_widget import ResultsExportWidget
        export_widget = ResultsExportWidget(viewer)
        dw = viewer.window.add_dock_widget(export_widget, name="Export results", area="right")
        widgets_loaded.append(("export_results", export_widget))
        dock_widgets.append(dw)
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Load Quarantine (fix + release held-back files)
    tprint("  Quarantine...", end=" ")
    try:
        from mousereach.watcher.quarantine_widget import QuarantineWidget
        quar_widget = QuarantineWidget(viewer)
        dw = viewer.window.add_dock_widget(quar_widget, name="Quarantine", area="right")
        widgets_loaded.append(("quarantine", quar_widget))
        dock_widgets.append(dw)
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Load Setup (edit the pipeline paths from within the app)
    tprint("  Setup...", end=" ")
    try:
        from mousereach.setup.setup_widget import SetupWidget
        setup_widget = SetupWidget(viewer)
        dw = viewer.window.add_dock_widget(setup_widget, name="Setup", area="right")
        widgets_loaded.append(("setup", setup_widget))
        dock_widgets.append(dw)
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # (There is no Run All Steps tab: "Run chosen videos..." on
    # the Run Pipeline tab runs one or many chosen videos through the same
    # watcher steps -- pipeline/batch_widget.py.)

    # Load DLC Model Comparison viewer (standalone tool, not a pipeline step)
    tprint("  DLC Model Compare...", end=" ")
    try:
        from mousereach.dlc_compare.widget import DLCCompareWidget
        dlc_cmp_widget = DLCCompareWidget(viewer)
        dw = viewer.window.add_dock_widget(dlc_cmp_widget, name="DLC Compare", area="right")
        widgets_loaded.append(("dlc_compare", dlc_cmp_widget))
        dock_widgets.append(dw)
        # Defer keybinding setup until widget is docked
        dlc_cmp_widget._setup_keybindings()
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Load FP/FN Reach Review viewer (standalone tool, not a pipeline step)
    tprint("  FP/FN Review...", end=" ")
    try:
        from mousereach.fpfn_review.widget import FPFNReviewWidget
        fpfn_widget = FPFNReviewWidget(viewer)
        dw = viewer.window.add_dock_widget(fpfn_widget, name="FP/FN Review", area="right")
        widgets_loaded.append(("fpfn_review", fpfn_widget))
        dock_widgets.append(dw)
        # Defer keybinding setup until widget is docked. NOTE: binds Space/S/E
        # with overwrite=True, same as the review tools -- last loaded wins.
        fpfn_widget._setup_keybindings()
        print("OK")
    except ImportError as e:
        print(f"SKIP ({e})")
    except Exception as e:
        print(f"ERROR ({e})")

    # Tabify all dock widgets together (stack as tabs)
    if len(dock_widgets) > 1:
        main_window = viewer.window._qt_window
        for i in range(1, len(dock_widgets)):
            main_window.tabifyDockWidget(dock_widgets[0], dock_widgets[i])
        # Raise the first tab
        dock_widgets[0].raise_()

    # Give the video room to be watched. Every tool docks on the right and is
    # tabbed into ONE stack, so the stack is as wide as its widest page: one
    # crowded panel made every other tab that wide too, and the video got a
    # sliver. Ask for about a third of the window. The panels now scroll
    # horizontally rather than push the dock wider (a scroll area with the
    # horizontal bar switched off becomes a width amplifier instead of a
    # width limiter).
    # Let every panel SCROLL rather than force the dock wider. Several tools
    # -- the watcher, quarantine and setup panels among them -- have no scroll
    # area of their own, and their contents measured over 1100px wide each.
    # Doing it here covers every panel, including any added later.
    for _dw in dock_widgets:
        try:
            from qtpy.QtWidgets import QScrollArea as _QScrollArea
            _inner = _dw.widget()
            if _inner is None or isinstance(_inner, _QScrollArea):
                continue
            _scroll = _QScrollArea()
            _scroll.setWidgetResizable(True)
            _scroll.setWidget(_inner)
            _dw.setWidget(_scroll)
        except Exception as _e:
            print(f"  (could not make a panel scrollable: {_e})")

    if dock_widgets:
        try:
            from qtpy.QtCore import Qt as _Qt
            _main = viewer.window._qt_window
            _want = max(360, int(_main.width() * 0.34))
            _main.resizeDocks(dock_widgets, [_want] * len(dock_widgets),
                              _Qt.Horizontal)
        except Exception as _e:
            print(f"  (could not set the panel width: {_e})")

    # Connect tab change detection - when user switches tabs, auto-load video into new tab
    # Note: UnifiedReviewWidget handles its own internal tab switching
    def on_tab_changed(dock_widget, visible):
        """When a dock widget becomes visible (tab switched), load video data into it."""
        if not visible:
            return

        # Find which widget this dock belongs to
        for step_id, widget in widgets_loaded:
            # Check if this widget is inside the activated dock
            # The panel now sits inside a scroll area (added above so panels
            # scroll instead of widening the dock), so look through it -- a
            # plain identity check against the dock's own child stopped
            # matching anything the moment that wrapper appeared.
            _held = dock_widget.widget()
            _within = _held.widget() if hasattr(_held, "widget") else None
            if _held is widget or _within is widget:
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
                break

    # Connect visibility changed signal for each dock widget
    for dw in dock_widgets:
        dw.visibilityChanged.connect(lambda visible, d=dw: on_tab_changed(d, visible))

    if not widgets_loaded:
        print("\nNo tools could be loaded!")
        print("Make sure MouseReach is installed:")
        print("  pip install -e /path/to/MouseReach")
        return

    print(f"\nLoaded {len(widgets_loaded)} tool(s)")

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

    from mousereach.ui.idle_guard import run_app
    run_app("Tools")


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

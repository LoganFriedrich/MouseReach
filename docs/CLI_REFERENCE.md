# MouseReach CLI Reference

Generated 2026-10-22 by `python -m mousereach.docs.generate_cli_reference`.
What the generator writes: the ``` blocks, each a command's own `--help`
output harvested from the installed executables, and the section headings
and italic one-line captions, which come from the comments in
`pyproject.toml`'s `[project.scripts]`, plus this introduction and the
Contents list. Everything else -- the paragraphs between the blocks, and the
whole `mousereach-label-mismatch` entry -- was written by hand afterwards. The generator keeps none of it: it rewrites the
whole file, so rerunning it deletes every hand-written paragraph. Before
regenerating, move each such paragraph into its command's help text. Some
blocks were also edited by hand, so a block may not match `--help` word for
word; run the command with `--help` to see what the installed version says.

All commands exist only inside the mousereach conda environment:

```
conda activate mousereach    # or the full path of the env if it was created with --prefix
mousereach-<command> --help
```

`mousereach --help` ends with a list of every command the installed package
provides, one line each, grouped like the sections below. The list is read
from the package when the help is shown, and the lines are kept in
`src/mousereach/commands.py`; a command registered in `pyproject.toml`
without a line there still shows (under "Other"), and the test
`tests/test_help_lists_every_command.py` fails until it has one.

`mousereach` alone launches the full napari GUI with every tab; the
commands here run one specific piece without the GUI (or launch one
specific tool window). See docs/REVIEW_TOOLS.md for the operator
walkthroughs of the review tools themselves.

## Contents

- [Main launcher](#main-launcher) -- `mousereach`
- [Configuration and setup](#configuration-and-setup) -- `mousereach-setup`, `mousereach-fix-powershell`
- [Pipeline Index (fast startup)](#pipeline-index-fast-startup) -- `mousereach-index-rebuild`, `mousereach-index-status`, `mousereach-index-refresh`
- [Step 0 - Video Prep](#step-0-video-prep) -- `mousereach-crop`, `mousereach-convert`, `mousereach-prep`, `mousereach-compress`, `mousereach-fix-recording-size`, `mousereach-check-box-alignment`
- [Step 1 - DLC](#step-1-dlc) -- `mousereach-dlc-batch`, `mousereach-dlc-quality`, `mousereach-dlc-compare`, `mousereach-fpfn-review`
- [Step 2 - Segmentation](#step-2-segmentation) -- `mousereach-segment`, `mousereach-triage`, `mousereach-advance`, `mousereach-segment-review`, `mousereach-review`, `mousereach-reject-tray`
- [Step 3 - Reach Detection](#step-3-reach-detection) -- `mousereach-detect-reaches`, `mousereach-triage-reaches`, `mousereach-advance-reaches`, `mousereach-review-reaches`
- [Step 4 - Pellet Outcomes](#step-4-pellet-outcomes) -- `mousereach-detect-outcomes`, `mousereach-triage-outcomes`, `mousereach-advance-outcomes`, `mousereach-review-pellet-outcomes`, `mousereach-review-outcomes`
- [Routine triage review: the causal review tool, TRIAGED-ONLY, over the Pending queue](#routine-triage-review-the-causal-review-tool-triaged-only-over-the-pending-queue) -- `mousereach-review-tool`
- [Bulk release check for re-segmentation bundles (human-invoked; every segment answered)](#bulk-release-check-for-re-segmentation-bundles-human-invoked-every-segment-answered) -- `mousereach-review-release`
- [Pipeline census: total workload, per-stage breakdown, pace and ETA (headless JSON)](#pipeline-census-total-workload-per-stage-breakdown-pace-and-eta-headless-json) -- `mousereach-census`
- [Read the record of the retired label-mismatch hold](#mousereach-label-mismatch) -- `mousereach-label-mismatch`
- [Put a video into a review queue with a reason (generic; the way an external integrator such as a database tool asks MouseReach to hold a video for a person)](#put-a-video-into-a-review-queue-with-a-reason-generic-the-way-an-external-integrator-such-as-a-database-tool-asks-mousereach-to-hold-a-video-for-a-person) -- `mousereach-route-to-queue`
- [Send named videos back to a GPU for a new pose when their pose is not trusted (same model, distrusted machine); the re-pose round trip does the rest](#send-named-videos-back-to-a-gpu-for-a-new-pose-when-their-pose-is-not-trusted-same-model-distrusted-machine-the-re-pose-round-trip-does-the-rest) -- `mousereach-repose-videos`
- [Provenance checks -- what the pipeline actually produces, and whether the documents still describe the code.](#provenance-checks-what-the-pipeline-actually-produces-and-whether-the-documents-still-describe-the-code) -- `mousereach-field-audit`, `mousereach-doc-check`, `mousereach-fix-segmentation`, `mousereach-backfill-manifest-versions`, `mousereach-triage-clearing`, `mousereach-unified-review`, `mousereach-gt`, `mousereach-review-legacy`, `mousereach-migrate-gt`
- [Triage auto-resolve (pre-check before human review): if a triaged segment has a matching unified GT entry, lift the flag and copy the GT outcome. Runs as a step in the normal processing pipeline; only segments without GT remain triaged for the napari review tool.](#triage-auto-resolve-pre-check-before-human-review-if-a-triaged-segment-has-a-matching-unified-gt-entry-lift-the-flag-and-copy-the-gt-outcome-runs-as-a-step-in-the-normal-processing-pipeline-only-segments-without-gt-remain-triaged-for-the-napari-review-tool) -- `mousereach-resolve-triage-from-gt`
- [Step 4b - Reach Assignment (joins v8 reaches + v6 cascade outcomes into per-reach permanent output for kinematic analysis)](#step-4b-reach-assignment-joins-v8-reaches-v6-cascade-outcomes-into-per-reach-permanent-output-for-kinematic-analysis) -- `mousereach-assign-reaches`
- [Step 5 - Grasp Kinematics](#step-5-grasp-kinematics) -- `mousereach-grasp-analyze`, `mousereach-grasp-triage`, `mousereach-grasp-review`
- [Step 6 - Export](#step-6-export) -- `mousereach-export`, `mousereach-summary`
- [Archive - File by hand a video the watcher has passed](#archive-file-by-hand-a-video-the-watcher-has-passed) -- `mousereach-archive`
- [Migration - One-time migration from old multi-folder to v2.3+ single-folder architecture](#migration-one-time-migration-from-old-multi-folder-to-v2-3-single-folder-architecture) -- `mousereach-migrate`
- [Algorithm Evaluation](#algorithm-evaluation) -- `mousereach-eval`, `mousereach-eval-direct`, `mousereach-update-algo-ref`, `mousereach-algo-vs-human`
- [Export Utilities](#export-utilities) -- `mousereach-results`, `mousereach-quick-summary`, `mousereach-features-csv`
- [Kinematic Analysis Utilities](#kinematic-analysis-utilities) -- `mousereach-reach-export`, `mousereach-real-kinematics`
- [Performance Tracking](#performance-tracking) -- `mousereach-perf`, `mousereach-perf-eval`, `mousereach-perf-report`
- [Algorithm Documentation](#algorithm-documentation) -- `mousereach-docs`
- [Analysis Dashboard](#analysis-dashboard) -- `mousereach-build-database`
- [Data Explorer (pre-computed statistics database)](#data-explorer-pre-computed-statistics-database) -- `mousereach-build-explorer`, `mousereach-explore`
- [Database Sync - optional sync to a central database](#database-sync-optional-sync-to-a-central-database) -- `mousereach-sync`, `mousereach-sync-watch`, `mousereach-sync-status`
- [Watcher - Automated pipeline orchestration](#watcher-automated-pipeline-orchestration) -- `mousereach-watch`, `mousereach-run-videos`, `mousereach-rerun-from-segmentation`, `mousereach-watch-status`, `mousereach-watch-reprocess`, `mousereach-watch-quarantine`, `mousereach-watch-unresolvable`, `mousereach-watch-prioritize`, `mousereach-watch-process-animal`, `mousereach-watch-info`, `mousereach-watch-toggle`, `mousereach-watch-recorders`, `mousereach-send-recordings`, `mousereach-recording-issue`
- [Version tracking and reprocessing](#version-tracking-and-reprocessing) -- `mousereach-version-check`, `mousereach-reconcile`, `mousereach-aspa-import-collages`, `mousereach-backfill-kinematic-versions`, `mousereach-version-index-build`, `mousereach-version-index-status`, `mousereach-dashboard-recount`, `mousereach-crystallize`, `mousereach-uncrystallize`
- [Backup watcher](#backup-watcher) -- `mousereach-backup`
- [Archive migration - One-time Sort/ -> project/cohort restructure](#archive-migration-one-time-sort-project-cohort-restructure) -- `mousereach-migrate-archive`
- [ASPA reprocessing tools](#aspa-reprocessing-tools) -- `mousereach-aspa-import`, `mousereach-aspa-feed`, `mousereach-aspa-name-audit`, `mousereach-aspa-sync`, `mousereach-aspa-compare`, `mousereach-session-coverage`, `mousereach-legacy-inventory`

## Main launcher

### `mousereach`

```

MouseReach Tools Launcher v2.3.0
Loading... (first launch may take 30-60s on network drives)

usage: mousereach [-h] [--step {dashboard,0,1,2,4,2b,3b,4b}] [--reviews]
                  [video]

Launch MouseReach tools

positional arguments:
  video                 Optional video file to auto-load

options:
  -h, --help            show this help message and exit
  --step {dashboard,0,1,2,4,2b,3b,4b}, -s {dashboard,0,1,2,4,2b,3b,4b}
                        Limit the tabs to these steps (dashboard, 2); can be
                        used multiple times. 0, 1 and 4 are not tabs any more:
                        they print the command that opens that tool.
  --reviews, -r         Retired (the old in-place review tabs): prints a note
                        and opens the tabs that are always present; review
                        from the Review Queues tab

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
   them: "5 - Watcher" (Watcher Control), "6 - Quarantine", "7 - Setup". Six tools are not tabs: Crop Videos, DLC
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

ENTRY POINTS
------------
This file provides these CLI commands (defined in pyproject.toml):
    mousereach          - Launch all tools
    MouseReach          - Alias for mousereach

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
    Not tabs, each its own command: Crop Videos (mousereach-crop-window), DLC
    Analysis (mousereach-dlc-window), View Features (mousereach-view-features),
    GT Tool (mousereach-gt), DLC Compare (mousereach-dlc-compare), FP/FN Review
    (mousereach-fpfn-review)

```

### Tools that open in a window of their own

Six tools are not tabs of the `mousereach` window. Each opens from its own
command (run it from the MouseReach environment; `--help` prints a short usage for the three window commands, and any other argument is ignored):

| Tool | Command | What it opens |
|---|---|---|
| Crop Videos | `mousereach-crop-window` | the cropping window (`mousereach-crop` is the command-line version) |
| DLC Analysis | `mousereach-dlc-window` | the DeepLabCut window (`mousereach-dlc-batch` and `mousereach-dlc-quality` are the command-line versions) |
| View Features | `mousereach-view-features [FILE]` | the feature viewer (opens FILE, a `*_features.json`, when one is given): a video with its reach trajectories (`mousereach-grasp-review` prints a text summary of a features file) |
| GT Tool | `mousereach-gt` (also `mousereach-unified-review`) | the ground-truth tool |
| DLC Compare | `mousereach-dlc-compare` | two DLC models side by side on one video |
| FP/FN Review | `mousereach-fpfn-review` | false and true positive and missed reach events against ground truth |

`mousereach --step 0`, `--step 1` and `--step 4` print the command for Crop
Videos, DLC Analysis and View Features and open the window without them.

## Configuration and setup

### `mousereach-setup`

```
MouseReach Configuration Setup Wizard

The same setup has a window: run "mousereach" and press "Set up this computer"
(top right). This command is for people who prefer typing; both write the same
settings through the same code.

Usage:
    mousereach-setup                   Run interactive configuration wizard
    mousereach-setup --show            Show current configuration
    mousereach-setup --set-role NAME   Declare this PC's role (saves locally)
    mousereach-setup --list-roles      Show the profiles file read, its roles, and which one is this machine's
    mousereach-setup --help            Show this help message

Machine identification priority:
  1. Local identity file (~/.mousereach/machine_role.json)
     Set with: mousereach-setup --set-role "<role name>"
  2. The lab's profiles file, matched by hostname and drive pattern
  3. Fully manual (user enters all paths)

The lab's profiles file is looked for at the path in MOUSEREACH_LAB_PROFILES,
then at ~/.mousereach/lab_profiles.json, then as lab_profiles.json beside the
wizard. The shipped lab_profiles.json.example is a template to copy; it is
never matched against a machine.

When a role is identified, the wizard pre-fills defaults from the matching
lab profile, including settings it does not ask about (mode, also_process,
pause_while_running, recording_days, recording_hours, other sections such as
backup). A setting the machine already has is never replaced. You can
override any default during setup.

The wizard asks, in order: the data repository (nas_drive); the shared
pipeline folder (nas_root -- the folder holding Unanalyzed, Processing,
Analyzed and pipeline_versions.json, the same one on every machine); the
local processing root; and the watcher settings. It then offers to create
the pipeline folders inside the shared pipeline folder.

Saving writes only those settings and keeps every other one already in the
config file (backup folders, watcher settings it does not ask about). There
is no guessed pipeline folder: with nas_root unset, every tool that needs
the shared folders stops and says so.

Configuration is saved to: ~\.mousereach\config.json
Identity file: ~\.mousereach\machine_role.json
Lab profiles file: <the file found, or the places looked>
Template to copy: <repo>\src\mousereach\setup\lab_profiles.json.example
```

### `mousereach-fix-powershell`

```
usage: mousereach-fix-powershell [-h]

Fix PowerShell execution policy for network drives.

This sets the execution policy to Bypass for the current user,
which allows conda activate scripts to run from network drives (mapped drive letters)

options:
  -h, --help  show this help message and exit
```

## Pipeline Index (fast startup)

### `mousereach-index-rebuild`

```
usage: mousereach-index-rebuild [-h] [--quiet]

Rebuild the MouseReach pipeline index

options:
  -h, --help   show this help message and exit
  --quiet, -q  Suppress progress output
```

### `mousereach-index-status`

```
usage: mousereach-index-status [-h]

Show the pipeline index: how many videos are in each folder and how far each
one has got. Read-only.

options:
  -h, --help  show this help message and exit
```

### `mousereach-index-refresh`

```
usage: mousereach-index-refresh [-h] [--all] [folders ...]

Refresh specific folders in the pipeline index

positional arguments:
  folders     Folder names to refresh (default: all stale)

options:
  -h, --help  show this help message and exit
  --all, -a   Refresh all folders
```

## Step 0 - Video Prep

### `mousereach-crop`

```
usage: mousereach-crop [-h] [-i INPUT] [-o OUTPUT] [--queue] [-q]

Crop 8-camera collages into single-animal videos

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input file or directory (default:
                        <nas_root>\Unanalyzed\Multi-Animal)
  -o OUTPUT, --output OUTPUT
                        Output directory (default:
                        <nas_root>\Unanalyzed\Single_Animal)
  --queue               Also hand the cut videos to the pose step: each video
                        this run cut goes into the shared singles folder, where
                        a graphics-card PC's watcher claims and poses it (never
                        copied straight into a DLC queue)
  -q, --quiet
```

### `mousereach-fix-recording-size`

```
usage: mousereach-fix-recording-size [-h] [--all] [--dry-run] [--jobs JOBS]
                                     [recording ...]

Bring a multi-animal recording that was recorded SHRUNK, with black bars, back
to the right size (1920x1080 unless watcher.collage_expected_size says else).
The watcher does the same before it cuts; the window way is the button
'Wrong-size recordings...' of the cropping window.

It changes: the recording (encoded again under the same name).
It keeps: the original, unchanged, in Unanalyzed/Multi-Animal_Original_Size.
It leaves alone: a recording of the right size, anything it cannot be sure of
(it says why), and every single-animal video already cut from a recording.
For those, afterwards: 'Redo a recording...' (Dashboard, Pipeline Overview
tab) or mousereach-watch-unresolvable --forget-recordings.

positional arguments:
  recording    one or more recordings: file names (looked for in the intake
               and in Analyzed/Multi-Animal) or full paths

options:
  -h, --help   show this help message and exit
  --all        every recording of the wrong size in the intake and in
               Analyzed/Multi-Animal
  --dry-run    only say what would be done: the picture found, or why it
               cannot tell. Changes nothing
  --jobs JOBS  recordings worked on at once (default 2)

examples:
  mousereach-fix-recording-size --all --dry-run
  mousereach-fix-recording-size "20250101_CNT0101,CNT0102,CNT0103,CNT0104,CNT0105,CNT0106,CNT0107,CNT0108_P1.mkv"
```

### `mousereach-check-box-alignment`

```
usage: mousereach-check-box-alignment [-h] [--pc PC] [--scene JSON]
                                      [--targets JSON] [--json]
                                      [--no-identity] [--save-references]
                                      [--force] [--references FOLDER]
                                      PICTURE [PICTURE ...]

Check that each of the eight cameras of the recording picture is zoomed and aimed alike, from the coloured reference square and the tray in each box, and say what to change in the recording program or on the camera. Also check that each box shows its own camera, by comparing the mark above each square with saved reference marks.

positional arguments:
  PICTURE              one or more full-size frames of the recording picture
                       (or exactly eight 480x540 box pictures, in box order)

options:
  -h, --help           show this help message and exit
  --pc PC              which recording PC the picture is from. Only matters
                       when the targets file has targets of their own for some
                       PC (the shipped one has a single target for every box).
                       Default 'auto': from this computer's name, through the
                       lab setting "box_alignment": {"hosts": {"<computer
                       name>": "<PC name>"}}
  --scene JSON         the recording program's scene collection file (OBS:
                       <settings folder>/basic/scenes/<name>.json). Read only.
                       With it, the crop, scale and position to set are
                       printed for every box. The program writes this file
                       when a setting changes or it closes: use the file as it
                       is now
  --targets JSON       a targets file to use instead of the lab's or the one
                       shipped with MouseReach
  --json               print the result as JSON instead of the table
  --no-identity        leave out the box identity part (is each camera in its
                       own box)
  --save-references    save the mark above each square of the (first) picture
                       as that box's reference for the box identity part,
                       instead of checking it. Only with the boxes known to be
                       in order. A box that is off target is not saved
  --force              with --save-references: also save boxes that are off
                       target
  --references FOLDER  keep or look for the reference marks in this folder
                       instead of this user's MouseReach settings folder

what it needs:
  A picture of the whole recording picture at its full size (1920x1080). On the recording
  PC, in OBS: right-click the preview > "Screenshot (Preview)" (or the same under a
  source or scene), which saves the canvas at full size. A frame saved from a
  recording, or a recording itself (its middle frame is used), also works. Two or
  three stills give steadier numbers. Take them with the trays in front of the boxes
  and the lights as for recording, nothing covering the squares: the zoom is then
  judged by the spacing of the tray's cells, which is far more exact than the square.
  NOT a screenshot of the recording program's window made with the screen-capture
  key: that is scaled, and is refused when its size differs.

what it says per box:
  on target | fix in the recording program (with --scene: the crop, scale and
  position to set, listed for all eight boxes, "keep" where nothing changes) |
  fix in the recording program, leaving N px at the top EMPTY (the camera's own
  picture ends before the wanted view: the picture is drawn N px lower in its box
  and cropped so that it still ends at the box's lower edge; the strip above stays
  black, the crosshair is on target, the scale is not touched) |
  CAMERA MUST BE MOVED (only when that strip would be wider than 60 px) |
  square not found (covered, washed out, out of view).

box identity (the second part of the report; --no-identity leaves it out):
  Is each camera in its own box? Cameras of one make can be handed to the wrong
  source after a restart or a re-plug. The handwritten mark on the strip above each
  square is too blurred to read, so the strip is compared with a saved picture of
  it. Save those ONCE, on a day the boxes are known to be in order and on target:
      mousereach-check-box-alignment still.png --save-references
  (again after a mark is redrawn or a camera is set anew; older ones are kept).
  Per box it then says: is box N (margin M) | LOOKS LIKE BOX K - WRONG CAMERA? |
  cannot confirm. It never guesses: without a clear margin it says "cannot confirm",
  which is not a wrong camera, only no proof of the right one.

what it changes:
  Nothing in the recording program. It reads the picture(s), the targets file and,
  when given, the recording program's scene collection (the OBS .json), and prints.
  The new scale and crop are for a person to type into the recording program. Only
  --save-references writes: small pictures of the strips, in a dated folder under
  this user's MouseReach settings folder (box_identity/<PC>/), or under --references.

exit code: 0 when every box is on target and no box shows a wrong camera, 1 when any
box is off or not found or shows a WRONG CAMERA ("cannot confirm" alone does not make
it 1), 2 when the input cannot be used.

examples:
  mousereach-check-box-alignment still.png
  mousereach-check-box-alignment still1.png still2.png --scene "Multi.json"
  mousereach-check-box-alignment still.png --pc PC2 --json
  mousereach-check-box-alignment still.png --save-references
```

### `mousereach-convert`

```
usage: mousereach-convert [-h] [-o OUTPUT_DIR] input [input ...]

Convert MKV to MP4

positional arguments:
  input                 Input MKV file(s)

options:
  -h, --help            show this help message and exit
  -o OUTPUT_DIR, --output-dir OUTPUT_DIR
```

### `mousereach-prep`

```
usage: mousereach-prep [-h] [-i INPUT] [--no-queue] [--archive] [-q]

Full video prep workflow

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input Multi-Animal directory
  --no-queue            Don't hand the cut videos to the pose step
  --archive             Move collages whose single-animal videos are ALL done
                        (filed, current, no review pending) to the archive;
                        every other collage stays
  -q, --quiet
```

### `mousereach-compress`

```
usage: mousereach-compress [-h] [--pattern PATTERN] [--scale SCALE]
                           [--crf CRF] [--overwrite]
                           folder

Create compressed preview versions of videos for MouseReach review widgets

positional arguments:
  folder                Folder containing videos to compress

options:
  -h, --help            show this help message and exit
  --pattern PATTERN, -p PATTERN
                        Glob pattern for video files (default: *.mp4)
  --scale SCALE, -s SCALE
                        Resolution scale factor (default: 0.75)
  --crf CRF, -q CRF     FFmpeg CRF quality (18-28, higher=smaller, default:
                        28)
  --overwrite, -f       Overwrite existing preview files
```

## Step 1 - DLC

### `mousereach-dlc-batch`

```
usage: mousereach-dlc-batch [-h] -i INPUT -c CONFIG [-o OUTPUT] [--gpu GPU]
                            [--cpu]

Run DLC on videos

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input directory
  -c CONFIG, --config CONFIG
                        DLC config.yaml or project folder
  -o OUTPUT, --output OUTPUT
                        Output directory
  --gpu GPU             GPU device (default: 0)
  --cpu                 Use CPU instead of GPU
```

### `mousereach-dlc-quality`

```
usage: mousereach-dlc-quality [-h] [-o OUTPUT] h5_files [h5_files ...]

Check DLC output quality

positional arguments:
  h5_files              DLC .h5 files

options:
  -h, --help            show this help message and exit
  -o OUTPUT, --output OUTPUT
                        Output directory for reports
```

### `mousereach-dlc-compare`

```
usage: mousereach-dlc-compare [-h] [--model-a MODEL_A] [--model-b MODEL_B]
                              [--split]
                              [video]

DLC Model Comparison Viewer

positional arguments:
  video                 Video file to load

options:
  -h, --help            show this help message and exit
  --model-a MODEL_A, -a MODEL_A
                        DLC H5 file for Model A
  --model-b MODEL_B, -b MODEL_B
                        DLC H5 file for Model B
  --split               Start in split view mode
```

### `mousereach-fpfn-review`

**No `--help` available** (timeout): --help did not return within 45s (likely a GUI entry point with no argument parsing)

Entry point: `mousereach.fpfn_review.widget:main`. It opens a napari window
with the FP/FN Reach Review widget: load a per-video JSON manifest of the reach
detector's true-positive / false-positive / false-negative reach events (format:
`src/mousereach/fpfn_review/SCHEMA.md`) and scrub the video; red, green and blue
squares mark the FP, TP and FN windows, and a table lists every event with a
Jump button. Read-only: it writes nothing. It takes no options, and `--help`
opens the window.

## Step 2 - Segmentation

### `mousereach-segment`

```
usage: mousereach-segment [-h] -i INPUT [-o OUTPUT] [-q] [--no-triage]

Detect trial boundaries in DLC tracking files

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory containing DLC .h5 files
  -o OUTPUT, --output OUTPUT
                        Output directory for *_segments.json (default:
                        Processing/ under PROCESSING_ROOT). For quarantined
                        improvement runs, pass -o <same as -i> to write
                        outputs alongside the inputs without moving anything
                        into the production pipeline.
  -q, --quiet           Minimal output (no per-file progress)
  --no-triage           Don't auto-update validation_status in JSON files

Examples: mousereach-segment -i Processing/ # Process all DLC files
mousereach-segment -i Processing/ --no-triage # Don't auto-triage results
```

### `mousereach-triage`

```
usage: mousereach-triage [-h] -i INPUT

Sort segmentation results by confidence (updates validation_status in JSON)

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with *_segments.json files to triage

This is usually run automatically by mousereach-segment. Only use manually if
you need to re-triage existing results.
```

### `mousereach-advance`

```
usage: mousereach-advance [-h] -i INPUT [--force]

Mark validated segmentation results as ready for reach detection

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Source directory (typically Processing/)
  --force               Process all videos even without validation flag

Only processes videos with validation_status = "validated" or "auto_approved".
Use --force to process regardless of status (not recommended for production).
NOTE: In v2.3+ single-folder architecture, files stay in Processing/.
```

### `mousereach-segment-review`

```
usage: mousereach-segment-review [-h] [video]

Launch napari boundary review tool for manual verification

positional arguments:
  video       Video file to auto-load (optional)

options:
  -h, --help  show this help message and exit

Keyboard shortcuts: SPACE Set current boundary to this frame N / P Next /
Previous boundary S Save validated boundaries Left / Right Step 1 frame
Shift+Arrows Step 10 frames
```

Saving (S) writes the cuts as a person's cuts, exactly as `mousereach-fix-segmentation` does: `boundary_source: "human"` and `corrected_at` in `{video}_segments.json`, the old segments file and the reaches, outcomes, reach-assignment and kinematics files of the old cuts copied into `_archived/segmentation_before_human_fix_<time>/` and removed (reach detection and the later steps must run again). Nothing is written, and the reason is shown, for a filed video, a publication-locked one, one in the triage queue, or a folder that moved away while open. See docs/REVIEW_TOOLS.md, "Review Tool (retired) and the per-step review screens".

### `mousereach-review`

*Deprecated: use mousereach-segment-review*

Alias of `mousereach-segment-review` (same entry point: `mousereach.segmentation.cli:main_review`).

### `mousereach-reject-tray`

**Retired (2026-10-23): moves nothing.** It used to move Easy (E) and Flat (F)
tray videos out of the pipeline into `Unanalyzed/Unsupported_Tray_Type/`, where
nothing processed them again. Easy and Flat are processed by the watcher now -- after everything
else, never segmented or held -- so the command only prints that and exits.
Its old options (`--dry-run`, `--folder`, `--quiet`) are still accepted so an
old script calling it does not break.

## Step 3 - Reach Detection

### `mousereach-detect-reaches`

```
usage: mousereach-detect-reaches [-h] -i INPUT [-o OUTPUT] [-q]
                                 [--skip-validation-check]
                                 [-s SKIP_IF_EXISTS [SKIP_IF_EXISTS ...]]

Detect reaching movements in DLC tracking data

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with validated segment files
  -o OUTPUT, --output OUTPUT
                        Output directory (default: same as input)
  -q, --quiet           Minimal output (no per-file progress)
  --skip-validation-check
                        Process even without validated segments (not
                        recommended)
  -s SKIP_IF_EXISTS [SKIP_IF_EXISTS ...], --skip-if-exists SKIP_IF_EXISTS [SKIP_IF_EXISTS ...]
                        Skip videos with files matching patterns (e.g.,
                        '*_reaches.json')

Examples: mousereach-detect-reaches -i Processing/ mousereach-detect-reaches
-i Processing/ -s '*_reach_ground_truth.json'
```

### `mousereach-triage-reaches`

```
usage: mousereach-triage-reaches [-h] -i INPUT

Flag anomalous reach detection results for review

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with *_reaches.json files

Checks for unusual patterns that may indicate algorithm errors. Videos with
anomalies are flagged for human review.
```

### `mousereach-advance-reaches`

```
usage: mousereach-advance-reaches [-h] -i INPUT [--force]

Mark validated reach detection results as ready for outcome detection

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Source directory (typically Processing/)
  --force               Process all videos even without validation flag

Only processes videos with validation_status = "validated". Use --force to
process regardless of status (not recommended). NOTE: In v2.3+ single-folder
architecture, files stay in Processing/.
```

### `mousereach-review-reaches`

```
usage: mousereach-review-reaches [-h] [--reaches REACHES] [--dir DIR]

Review and correct reach detection results

options:
  -h, --help         show this help message and exit
  --reaches REACHES  Single *_reaches.json file to review
  --dir DIR          Directory with multiple reach files to review

Examples: mousereach-review-reaches --reaches video_reaches.json # Review
single file mousereach-review-reaches --dir Processing/ # Review all in dir
Keyboard shortcuts (in review tool): N / P Next / Previous reach S / E Set
reach Start / End to current frame A Add new reach DEL Delete current reach
Space Play/pause video
```

## Step 4 - Pellet Outcomes

### `mousereach-detect-outcomes`

```
usage: mousereach-detect-outcomes [-h] -i INPUT [-o OUTPUT] [-q]
                                  [-s SKIP_IF_EXISTS [SKIP_IF_EXISTS ...]]
                                  [--legacy]

Classify pellet outcomes (retrieved/displaced/untouched)

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with reach detection results
  -o OUTPUT, --output OUTPUT
                        Output directory (default: same as input)
  -q, --quiet           Minimal output (no per-file progress)
  -s SKIP_IF_EXISTS [SKIP_IF_EXISTS ...], --skip-if-exists SKIP_IF_EXISTS [SKIP_IF_EXISTS ...]
                        Skip videos with files matching patterns
  --legacy              Run the legacy geometric detector
                        (core/pellet_outcome.py) instead of the v6 cascade

Examples: mousereach-detect-outcomes -i Processing/ mousereach-detect-outcomes
-i Processing/ --legacy mousereach-detect-outcomes -i Processing/ -s
'*_pellet_outcomes.json'
```

### `mousereach-triage-outcomes`

```
usage: mousereach-triage-outcomes [-h] -i INPUT

Flag low-confidence outcome classifications for review

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with *_pellet_outcomes.json files

Checks for ambiguous or low-confidence outcome classifications. Videos with
issues are flagged for human review.
```

### `mousereach-advance-outcomes`

```
usage: mousereach-advance-outcomes [-h] -i INPUT [--force]

Mark validated outcome results as ready for export

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Source directory (typically Processing/)
  --force               Process all videos even without validation flag

Only processes videos with validation_status = "validated". Use --force to
process regardless of status (not recommended). NOTE: In v2.3+ single-folder
architecture, files stay in Processing/.
```

### `mousereach-review-pellet-outcomes`

```
usage: mousereach-review-pellet-outcomes [-h] [--outcomes OUTCOMES]
                                         [--dir DIR]

Review and correct pellet outcome classifications

options:
  -h, --help           show this help message and exit
  --outcomes OUTCOMES  Single *_pellet_outcomes.json file to review
  --dir DIR            Directory with multiple outcome files to review

Examples: mousereach-review-pellet-outcomes --outcomes
video_pellet_outcomes.json mousereach-review-pellet-outcomes --dir Processing/
Keyboard shortcuts (in review tool): N / P Next / Previous segment R Set
outcome to Retrieved D Set outcome to Displaced (scoring area) O Set outcome
to Displaced (outside) U Set outcome to Untouched I Set interaction frame to
current frame Space Play/pause video
```

### `mousereach-review-outcomes`

*Deprecated: use mousereach-review-pellet-outcomes*

Alias of `mousereach-review-pellet-outcomes` (same entry point: `mousereach.outcomes.cli:main_review`).

## Routine triage review: the causal review tool, TRIAGED-ONLY, over the Pending queue

### `mousereach-review-tool`

```
usage: mousereach-review-tool [-h] [--pending-dir PENDING_DIR]
                              [--all-segments] [--worklist WORKLIST] [--cv]
                              [--group NAME | --PROJECT_A | --PROJECT_B ...]

Triage review: resolve just the triaged segments the algo could not, over the
routine Pending queue.

options:
  -h, --help            show this help message and exit
  --pending-dir PENDING_DIR
                        Review queue root of per-video bundles. Default:
                        MouseReach_Pipeline/Processing/Review/triage.
  --all-segments        Walk ALL segments, not just triaged ones (full
                        review).
  --worklist WORKLIST   CSV/JSON naming specific videos and segment numbers.
                        Only those videos are offered and only those segments
                        are walked -- for asking a targeted question of the
                        corpus without editing any video's data to force it.
  --cv                  Use CV pellet localization for tighter narrowing
                        (slower: decodes each loaded video over the NAS).
  --group NAME, --project NAME
                        Only offer videos of this group: a project (its code
                        or its folder under Analyzed, at any level) or a
                        cohort (its folder name, or code plus cohort number).
                        Lists only; nothing in the queue is moved or changed.
  --PROJECT_A           Same as --group PROJECT_A. One such flag per folder
                        level named in the lab's filing rules.
```

An empty group exits with "no NAME videos in this queue". An account with no
MouseReach settings exits with a message to run `mousereach-setup` or pass
`--pending-dir`.

## Bulk release check for re-segmentation bundles (human-invoked; every segment answered)

### `mousereach-review-release`

```
usage: mousereach-review-release [-h] [--clear] [--held] [VIDEO ...]

List the videos in the re-segmentation queue by whether they can leave it;
--clear releases them by writing {stem}_deep_review_cleared.json (nothing else
is changed: no cuts, answers or routing record). A video never leaves unless
every cut was set or confirmed since it arrived. A HELD BACK video (cuts set
by hand, but sent there for something else and with pellets open) is released
only when you name it or add --held: that says, like the review window's Clear
button, that its reason is dealt with. The window form is the Review Queues
tab (Release finished videos, Release held videos...). A finished video goes
back into the pipeline at the next pass: by itself within about 2 minutes when
the automatic watcher runs; otherwise press 'Run the pipeline now' on the Run
Pipeline tab (or run mousereach-watch --once).

positional arguments:
  VIDEO       videos in the queue: list only these; with --clear, release only
              these, held-back ones included

options:
  -h, --help  show this help message and exit
  --clear     release every FINISHED video (every segment answered, or cuts
              set by hand and sent there for segmentation), or only the named
              ones. Without this flag, list only.
  --held      with --clear, release the HELD BACK videos too (all of them, or
              the named ones). Run without --clear first and read their
              reasons.

Example: mousereach-review-release (list, with reasons), then mousereach-
review-release VIDEO1 VIDEO2 --clear
```

## Save review work for many videos from a table

### `mousereach-save-from-table`

```
usage: mousereach-save-from-table cuts [-h] --answered-by LABEL
                                       [--video VIDEO [VIDEO ...]] [--dry-run]
                                       [--replace-own] [--queue-dir QUEUE_DIR]
                                       table

Save segment cuts for many videos from a table, as the segmentation fixer
(mousereach-fix-segmentation) saves them one video at a time.

TABLE (CSV; in Excel use Save As "CSV"), one row per boundary:
    video,boundary,frame
    20250101_ABC0101_P1,1,212
    20250101_ABC0101_P1,2,2015
    ...  (boundaries 1 to 21 for each video)
or one row per video:  video,frame1,frame2,...,frame21
A boundary is the frame where the wall is on the slit middle.

A video is refused, with the reason, and the others are still saved, when:
it is not in the re-segmentation queue; it does not have 21 boundaries; the
frames are not in increasing order, are (almost) doubled or lie outside the
video; a person has saved its cuts since it was sent there; it moves a
boundary a person has already answered; a review window has it open; or it has
a filming problem (use the fixer for that).

SAVING CHANGES, for each video, exactly what the fixer changes: the segments
file is replaced (the old one is archived), reaches, outcomes, assignments and
features computed from the old cuts are archived and removed, and the video is
released from the queue when it was sent there for its cuts. People's review
answers are kept. Videos not named, and refused videos, are left alone.

example:
    mousereach-save-from-table cuts cuts.csv --answered-by "my name" --dry-run
    mousereach-save-from-table cuts cuts.csv --answered-by "my name"

positional arguments:
  table                 the CSV table (see above)

options:
  -h, --help            show this help message and exit
  --answered-by LABEL   who these answers are from; stored with them
                        (required)
  --video VIDEO [VIDEO ...]
                        only these videos of the table (default: every video
                        in it)
  --dry-run             check and print per video and segment what would be
                        saved; write nothing
  --replace-own         also replace cuts or boundary answers that were saved
                        under this same --answered-by label, on a video still
                        waiting in the queue. Another person's are never
                        replaced.
  --queue-dir QUEUE_DIR
                        the queue folder (default: the re-segmentation queue)
```

```
usage: mousereach-save-from-table triage [-h] --answered-by LABEL
                                         [--video VIDEO [VIDEO ...]]
                                         [--dry-run] [--replace-own]
                                         [--queue-dir QUEUE_DIR]
                                         table

Save triage answers for many videos from a table, as the triage window
(mousereach-review-tool) saves them one video at a time.

TABLE (CSV; in Excel use Save As "CSV"), one row per segment:
    video,segment,outcome,reach_start,reach_end,notes,segment_start,segment_end
    20250101_ABC0101_P1,3,retrieved,5012,5030,,,
    20250101_ABC0101_P1,4,untouched,,,,,
outcome: untouched, displaced_sa, displaced_outside, retrieved or abnormal.
reach_start, reach_end: first and last frame of ONE detected reach of the
segment; empty for untouched. notes, segment_start, segment_end may be left
out; the last two refuse the answer if the segment's frames have changed.

A segment is refused, with the reason, when a person has already answered or
marked it, it is not open in triage, or its frames or reach do not fit the
video's files. A video is refused when it is not in the triage queue, waits for
re-segmentation, or a review window has it open. Everything else is still saved.
Ranges of an abnormal event cannot be given here (use the window).

SAVING CHANGES exactly what the triage window changes: the video's review file,
its lasting copy and the review index. Nothing else is moved or removed.

example:
    mousereach-save-from-table triage answers.csv --answered-by "my name" --dry-run
    mousereach-save-from-table triage answers.csv --answered-by "my name"

positional arguments:
  table                 the CSV table (see above)

options:
  -h, --help            show this help message and exit
  --answered-by LABEL   who these answers are from; stored with them
                        (required)
  --video VIDEO [VIDEO ...]
                        only these videos of the table (default: every video
                        in it)
  --dry-run             check and print per video and segment what would be
                        saved; write nothing
  --replace-own         also replace answers saved earlier under this same
                        --answered-by label. Another person's are never
                        replaced.
  --queue-dir QUEUE_DIR
                        the queue folder (default: the triage queue)
```

## Pipeline census: total workload, per-stage breakdown, pace and ETA (headless JSON)

### `mousereach-census`

```
usage: mousereach-census [-h] [--json] [--out OUT] [--days DAYS]

Pipeline census: total workload, per-stage breakdown, pace and completion
estimates.

options:
  -h, --help   show this help message and exit
  --json       emit the full machine-readable census on stdout
  --out OUT    also write the JSON to this file
  --days DAYS  trailing window for pace measurement (default 14)
```

## Put a video into a review queue with a reason (generic; the way an external integrator such as a database tool asks MouseReach to hold a video for a person)

### `mousereach-label-mismatch`

**The label-mismatch hold is RETIRED (2026-11-20).** The owner's rule: a video is
always processed and filed under the name a person gave it ("Just trust what is
written down"). The pipeline used to hold a video whose results matched ANOTHER
tray's hand scores of the same animal and day better than its own; it no longer
does. A video is compared with its OWN tray's hand scores only, and a
disagreement with them goes to triage like any other. No video is held as a
label mismatch any more, so there is nothing left to decide.

```
mousereach-label-mismatch --list
mousereach-label-mismatch --decisions
```

- `--list`: says no video is held (and shows any hold an attention list still
  carries from before the retirement, which clears on the watcher's next pass).
- `--decisions`: prints every decision recorded while the hold existed, from
  `<NAS>/review_records/label_decisions.jsonl` (kept for good: who, when, which
  video, which two sheet rows).
- `--sheet-error`, `--name-wrong`, `--labels-right`: refused with
  `[FAIL] The label-mismatch hold was retired on 2026-11-20 ...`, exit code 1,
  nothing recorded.
- A "the sheet is wrong" (`--sheet-error`) decision already on record still
  stands: that video is filed with its disagreement recorded in its outcomes
  file, never sent to triage over it. `--name-wrong` and `--labels-right`
  decisions on record no longer change anything: the video is compared with its
  own row like every other.

### `mousereach-route-to-queue`

```
usage: mousereach-route-to-queue [-h] [--worklist WORKLIST] --queue
                                 {triage,deep_review} --reason REASON
                                 [--flag-segments FLAG_SEGMENTS] [--recheck]
                                 [--json]
                                 [video_id]

mousereach-route-to-queue -- put an archived video into a review queue.

WHY THIS IS A PUBLIC COMMAND
----------------------------
MouseReach decides on its own when a video needs a person (segmentation
failed, an element it could not commit to). But OTHER systems can have
reasons too -- for example a database tool that compares the pipeline's
pellet outcomes with hand-scored bench sheets and finds a disagreement. Such
a tool must not reach into MouseReach's internals or its files; it asks
through this command. MouseReach stays independent (it knows nothing about
who asked or why beyond the reason text it records), and the integrator
gets exactly the same routing the pipeline uses itself.

What it does, in order:
  1. finds the video's results in the configured Analyzed tree,
  2. puts a COPY of the video's bundle into the queue with a routing
     manifest (watcher/filed_copy_route.py, then review_gate.route_to_queue),
     updating the watcher database -- all or nothing (below). The filed
     results stay in Analyzed, unchanged, until the video's new run is filed
     and replaces them ("filed is final": a person's
     command may reopen a filed video; the filed copy is never taken away
     for it, and nothing automatic reopens a filed video),
  3. optionally flags specific segments (flagged_for_review=True with the
     given reason, triage_cleared cleared) in the BUNDLE's
     {video}_pellet_outcomes.json -- that is what the triage review tool
     walks. A worklist item may carry "segment_details" ({segment number:
     words}); each flagged segment's reason is then "<reason>: <its words>",
     and the review tool shows it on screen beside that pellet (WHY: all a
     reviewer sees is the tool, so a pellet sent back must say why -- a
     reviewer met finished videos coming back with no reason given).
Steps 2 and 3 are done under the bundle's claim (review_return._claim_return),
so the watcher's return scan -- another process -- cannot return the bundle
between the move and the flag.

THE FILED FOLDER IS NEVER CHANGED BY A ROUTE THAT DOES NOT HAPPEN
-----------------------------------------------------------------
The flags are written only after the move has succeeded, into the bundle's
copy. WHY: writing them into the FILED outcomes file first would let a
route that then failed (a file held open, so every file went back), or was
refused because the video is held, leave the filed results carrying review
flags although nothing had been routed. A failed or refused route leaves
every filed file byte for byte as it was. If the move succeeds and the flag
cannot be written, the video is in the queue and is reported FAIL "question
not recorded" (exit code 1): route it again to ask.

A SEGMENT A PERSON HAS ANSWERED IS NEVER FLAGGED
------------------------------------------------
Before flagging, the video's saved review is read and every requested segment
a person (or ground truth) has already answered -- matched by the FRAMES the
answer is about, the rule the release check uses -- is dropped from the list
and reported as "answered". If nothing is left, the video is not routed.
WHY: the release check counts such a segment answered, so a routed video went
straight back out with nobody looking, and the next night's scan sent it again.
A caller cannot always know what a person answered; this command
reads the review itself, so the rule holds whoever asks.

The one exception is asked for by name: ``--recheck`` ("are you sure?").
Each requested pellet a person answered is then REOPENED rather than dropped
(reopen_answered): the answer is kept in the review file under
``answers.recheck.previous``, the pellet is marked not yet answered, its flag
reason carries the question, and the video stays in triage until a person
answers that pellet again. The review file is copied to
Analyzed/Archive/manual_corrections/ first. Ground truth is never reopened.

THE WATCHER DATABASE -- the same file the daemon writes, or nothing is routed
-----------------------------------------------------------------------------
The database is resolved exactly as the daemon resolves it
(db_location.resolve_watcher_db_path: the configured watcher.db_path, else
<processing_root>/watcher.db on a GPU PC; a processing server whose settings
name no watcher.db_path, or settings that cannot be read, are refused) and
printed as "[watcher db] <path>", like every
other watcher command. This command must not open a bare WatcherDB(), which
ignores the db_path override: every state write would go to an unused decoy
database while the bundles moved on disk, and the live database would never learn
of any of it.

Routing is REFUSED (exit 1, nothing flagged, nothing moved) when that database
file does not exist, or exists but cannot be opened. WHY refuse rather than
"route on disk only": a video moved into a queue while the database still says
'archived' leaves disk and database disagreeing for that video, and a worklist
does it for every video at once. A missing file is not created either --
WatcherDB's constructor would build an empty database, which is just a new
decoy. Fix the configuration (mousereach-setup) or start the watcher once so
its database exists, then route again.

A VIDEO THE WATCHER IS WORKING ON IS DEFERRED
---------------------------------------------
A video whose watcher state is dlc_queued, dlc_running, dlc_complete,
processing, processed or archiving is not flagged and not moved; it is
reported as "wait" (deferred: true with --json). WHY: this command writes the
daemon's live database. Setting 'triage' underneath a running pipeline makes
the pipeline's own 'processing' -> 'processed' write an illegal transition, and
the daemon marks the video failed with fresh outputs in Processing and old ones
in the queue; a processed or archiving video's Analyzed copy is older than the
outputs the daemon is about to archive, so a reviewer would judge stale data.
A deferral is not a failure: offer the video again on a later run. A video
whose bundle another process is moving right now (it holds the bundle's
claim, review_return._claim_return -- the watcher's return scan, say) is
deferred the same way.

A VIDEO IN DEEP REVIEW IS NEVER SENT TO TRIAGE
---------------------------------------------
Deep review supersedes triage: a video with a bundle in the deep-review queue
is not flagged and not routed to triage; it is reported as "deep" (in_deep_review:
true with --json) and stays where it is. Not a failure for the exit code. WHY:
the filed results this command routes from are older than what deep review
holds, and a triage copy beside the deep-review bundle had a reviewer answer
the wrong copy. Routing into deep_review empties the video's triage bundle
once the deep-review bundle is complete, without losing a person's file
(review_gate._drop_triage_copy): a video or pose file the deep-review bundle
has none of is moved in; then what has a current copy elsewhere -- machine
outputs, files the deep-review bundle holds byte for byte, the triage review
when the durable review store already holds it byte for byte -- is
deleted; ground truth, hand-set cuts,
clear markers and a review the store does not hold byte for byte are never carried
into the deep-review bundle and never deleted: they stay where they are,
with a note, listed in the dashboard's "Needs your attention" panel.

A VIDEO ALREADY HELD IN A QUEUE IS NOT MOVED -- ITS QUESTION GOES IN ITS BUNDLE
--------------------------------------------------------------------------------
A video whose watcher state is 'triage' or 'deep_review', or that has a bundle
in either queue (published, or still being built in the queue's .incoming
folder), is not moved and its filed copy is not touched; it is reported as
"held" (held: true with --json). WHY: the held bundle is the video's live copy,
and it can hold a person's answers and cuts. Routing must not take the OLDER
filed results and move them into that bundle, replacing the held run's video,
pose, results -- and a review a person had saved there -- with the filed ones.

A question asked about a held video (--flag-segments, or a worklist's
segment_nums) is not dropped: it is written into the HELD bundle's
pellet_outcomes.json -- the file the triage review tool walks -- exactly as for
a routed video (a segment a person already answered is skipped, --recheck
reopens it). That is the path the hand-score check uses for videos already
waiting in a queue. Exit code:
  * held, and every requested segment flagged in the held bundle (or none was
    requested, or every one was already answered): 0;
  * held, and the question could NOT be recorded: 1, with "question not
    recorded" and why. That happens when the video is held in deep review (its
    results are made again after re-segmentation, so a flag would be thrown
    away), when only the watcher state says it is held and no published triage
    bundle is reachable from here, when the held triage bundle has no outcomes
    file or not the requested segments, when deep review was asked for a video
    held in triage (escalate it from the triage review tool instead), when
    the triage folder is an old copy kept for a person (listed under 'Folders
    left for a person' in the Review Queues tab), or when the bundle is being moved by the return scan right
    now. Ask again later --
    after the video is filed again, a normal route takes the question.

A CRYSTALLIZED VIDEO IS NEVER MOVED
-----------------------------------
A video locked for a publication (mousereach-crystallize; watcher state
'crystallized') is not flagged and not moved; it is reported as "lock"
(locked: true with --json) with a message naming the lock. Its filed results
must stay exactly as published. Unlock it first (mousereach-uncrystallize) if
it really is to be reviewed again. Not a failure for the exit code: the
command did what the lock asks.

Usage:
    mousereach-route-to-queue VIDEO_ID --queue triage --reason "bench disagreement" --flag-segments 3,7
    mousereach-route-to-queue VIDEO_ID --queue deep_review --reason "segmentation wrong"
    mousereach-route-to-queue --worklist worklist.json --queue triage --reason "..."
        worklist.json: [{"video_id": "...", "segment_nums": [3, 7]}, ...]

Exit codes:
    0  every requested video was routed (with its question, if any, written
       into its bundle), was already not in Analyzed, or was
       deferred because the watcher is working on it, or had
       every requested segment already answered by a person ("done"), or is
       crystallized ("lock"), or is in deep review and was asked for triage
       ("deep"), or is already held in a queue with its question (if any)
       written into the held bundle ("held")
    1  some video could not be routed, or a held or routed video's question
       could not be recorded (printed as FAIL "... question not recorded:
       <why>"), OR
       routing was refused because the watcher database could not be resolved,
       does not exist, or cannot be opened (then no video was touched)
ASCII-only output. With --json, stdout carries only the JSON results; the
"[watcher db]" line and any refusal message go to stderr.

positional arguments:
  video_id              e.g. 20990101_ABC9901_P1

options:
  -h, --help            show this help message and exit
  --worklist WORKLIST   JSON list of {"video_id", "segment_nums", optional
                        "segment_details": {segment: words}} to route in one
                        go
  --queue {triage,deep_review}
  --reason REASON       Recorded in the routing manifest
  --flag-segments FLAG_SEGMENTS
                        Comma-separated segment numbers to flag (single-video
                        mode)
  --recheck             Ask again about pellets a person already answered
                        (their answer is kept and shown; the pellet stays open
                        until answered again). Without it, answered pellets
                        are never sent back.
  --json                Machine-readable results
```

## Send named videos back to a GPU for a new pose when their pose is not trusted (same model, distrusted machine); the re-pose round trip does the rest

### `mousereach-repose-videos`

```
usage: mousereach-repose-videos [-h] [--ids IDS] [--label LABEL] [--reason REASON]
                                [--clear-finished] [--dry-run] [--limit LIMIT]
                                [--report REPORT]

Send named videos back to a GPU node for a new pose, because their current
pose is not trusted. Moves the old pose and every output made from it to
Analyzed/Archive/<label>/, then marks the video for a new pose and writes the
re-pose request. Run on the processing server. Use --dry-run first.

options:
  -h, --help       show this help message and exit
  --ids IDS        text file with one video id per line
  --label LABEL    name of the archive folder the old outputs go to
                   (Analyzed/Archive/<label>/), e.g. 'CPU pose <dates>'
  --reason REASON  why, recorded on each video (required)
  --clear-finished instead of re-posing: delete every parked folder
                   (Processing/Repose_Queue/_parked/<video>/) whose round trip
                   has ended and whose video is verified identical to its
                   current copy (filed, or in a review queue). Anything else is
                   kept and listed with the reason. Use --dry-run first.
  --dry-run        print what would happen; change nothing
  --limit LIMIT    act on at most this many videos (0 = all)
  --report REPORT  also write the per-video report here (JSON)
```

It works on this machine's watcher database (the configured `watcher.db_path`
when set, else `<processing_root>/watcher.db` on a GPU PC; on a processing
server a login whose settings name no `watcher.db_path` is refused, see
PIPELINE_AS_BUILT.md) and never creates it: if that
file is not there it prints `ERROR: no watcher database at <path>; nothing
done` and exits with code 2. Run `mousereach-watch` once on the machine first.

`--ids`, `--label` and `--reason` are required for a re-pose; `--clear-finished`
needs none of them.

**A re-pose that stopped part way.** A held video's bundle is moved to
`Processing/Repose_Queue/_parked/<video>/` first. If the run stops after that
(or its request is lost), run the command again for the same video with the
same `--label`: it finishes from the parked folder and the line says
`[parked (resumed)]`. This also works when the row has meanwhile become
`failed` with "re-run impossible: no pose and no video found" -- the old pose
is archived and the video is parked, so the server's own re-run found neither
and no reset can restart it. A failed row is taken ONLY in that case (its
video is in the parked folder, no request is out, and it has no bundle in a
review queue); any other failed row is refused as before.

**The parked folder after the round trip.** A held video's bundle waits in
`Processing/Repose_Queue/_parked/<video>/` while it is posed again. When the
re-run has ended (the video is filed, or held in a review queue with a new
bundle) that folder is a leftover copy. It is deleted -- never moved
anywhere -- only when ALL of these hold: no re-pose request for the video is
still out; its row is filed or held in a queue (never in the middle of a run);
the parked `<video>.mp4` (and `posed_copy/<video>.mp4`) has the same size and
SHA-256 as the video's current copy; and the folder holds nothing but the
video, the old queue's `<video>_manifest.json` and `<video>_routing.json`, and
`posed_copy/`. Anything else keeps the folder, and the reason is printed.

Three things clear it: the processing server's watcher, by itself, a few
folders per hour; this command when it meets an old parked folder while
re-posing the same video again (it used to refuse); and
`mousereach-repose-videos --clear-finished` (try `--dry-run` first; each line
says `cleared`, `would_clear` or `kept -- <reason>`).

## Provenance checks -- what the pipeline actually produces, and whether the documents still describe the code.

### `mousereach-field-audit`

```
usage: mousereach-field-audit [-h] [--root ROOT] [--snapshot SNAPSHOT]
                              [--limit LIMIT] [--only-videos ONLY_VIDEOS]
                              [--json JSON] [--markdown MARKDOWN]

Follow every pipeline field from the stage that produces it into the database,
and report the ones that vanish.

options:
  -h, --help            show this help message and exit
  --root ROOT           Tree of finished videos to read (default: Analyzed)
  --snapshot SNAPSHOT   Directory holding reach_data.parquet (optional;
                        without one the database side is reported as not
                        compared)
  --limit LIMIT         Only read this many files per stage (quick pass)
  --only-videos ONLY_VIDEOS
                        Restrict to the video ids listed in this text file
                        (one per line); an integrator can produce such a list,
                        MouseReach does not depend on one
  --json JSON           Also write the full result as JSON
  --markdown MARKDOWN   Also write the report as a markdown document
```

`--snapshot` defaults to the folder in the `MOUSEREACH_SNAPSHOT_DIR` environment
variable. With neither set, the database part of the audit is skipped with a
`[!]` note and the file side is still reported.

### `mousereach-doc-check`

```
usage: mousereach-doc-check [-h] [--staged] [--message MESSAGE]
                            [--install-hook]

Keep the documents and the code from drifting apart silently.

options:
  -h, --help         show this help message and exit
  --staged           Check what is staged for commit (used by the commit-msg
                     hook)
  --message MESSAGE  Path to the commit message file, as git passes it to a
                     commit-msg hook
  --install-hook     Install the pre-commit hook into this repository
```

### `mousereach-fix-segmentation`

```
usage: mousereach-fix-segmentation [-h] [--queue-dir QUEUE_DIR]
                                   [--group NAME | --PROJECT_A | --PROJECT_B ...]

Correct a video's segment cuts, using the candidate tray advances the
segmenter found but did not use.

options:
  -h, --help            show this help message and exit
  --queue-dir QUEUE_DIR
                        Queue of bundles to work through (default: the re-
                        segmentation queue)
  --group NAME, --project NAME
                        Only offer videos of this group (as for
                        mousereach-review-tool). Lists only; nothing in the
                        queue is moved or changed.
  --PROJECT_A           Same as --group PROJECT_A. One such flag per folder
                        level named in the lab's filing rules.
```

### `mousereach-backfill-manifest-versions`

*Fill in pipeline stage versions a manifest never recorded (dry run unless --apply)*

```
usage: mousereach-backfill-manifest-versions [-h] [--root ROOT]
                                             [--stage STAGES]
                                             [--archive-dir ARCHIVE_DIR]
                                             [--apply]

Fill in pipeline stage versions a manifest never recorded, reading each
version from that stage's own output file.

options:
  -h, --help            show this help message and exit
  --root ROOT           Directory to walk (default: the Analyzed tree)
  --stage STAGES        Repeatable. Restrict to these stages (default: all
                        tracked).
  --archive-dir ARCHIVE_DIR
                        Where to copy manifests before modifying them
                        (default: a dated directory under the pipeline's
                        _archived)
  --apply               Actually write. Without this, nothing is modified.

With --apply: a crystallized (publication-locked) video is left alone,
whether this machine's watcher database or the lock record beside its
filed results says so; a login that cannot name its watcher database is
refused before anything changes (exit code 1).
```

### `mousereach-triage-clearing`

*RETIRED: prints "use mousereach-review-tool" and exits 1 (kept so old installs get the message)*

```
usage: mousereach-triage-clearing [-h]

mousereach-triage-clearing has been retired and does nothing.
It saved answers into the algorithm's own files, where the next run
erased them and the watcher never saw them.
To review the triage queue, open the review window instead:
    mousereach-review-tool
(or the Review Queues tab in the main 'mousereach' window).

options:
  -h, --help  show this help message and exit
```

### `mousereach-unified-review`

```
usage: mousereach-unified-review [-h] [--segment SEGMENT] [--frame FRAME]
                                 [--algo-dir ALGO_DIR]
                                 [--mode {outcome,reach,segmentation,general}]
                                 [--screenshot-dir SCREENSHOT_DIR]
                                 [--pre-pad PRE_PAD] [--post-pad POST_PAD]
                                 [video]

MouseReach Ground Truth Tool

positional arguments:
  video                 Video file to load

options:
  -h, --help            show this help message and exit
  --segment SEGMENT     Jump to this segment's decision_window after load
  --frame FRAME         Jump to this absolute frame after load
  --algo-dir ALGO_DIR   Directory containing the *_pellet_outcomes.json to
                        read decision_window from. Defaults to the video's
                        directory.
  --mode {outcome,reach,segmentation,general}
                        Info panel mode (auto-detected from --algo-dir if
                        omitted)
  --screenshot-dir SCREENSHOT_DIR
                        Default save dir for the Screenshot button. Auto-
                        derived from --algo-dir + --segment if omitted.
  --pre-pad PRE_PAD     Extra frames to load BEFORE the decision window
                        (default 0)
  --post-pad POST_PAD   Extra frames to load AFTER the decision window
                        (default 0)
```

### `mousereach-gt`

*GT scoring tool*

Alias of `mousereach-unified-review` (same entry point: `mousereach.review.ground_truth_widget:main`).

### `mousereach-review-legacy`

*RETIRED old whole-video Review Tool: prints where to save instead, exits 1*

```
usage: mousereach-review-legacy [-h]

mousereach-review-legacy (the old whole-video Review Tool) has been retired.
It saved corrections into the algorithm's own files, where the next run
erased them and the watcher never saw them. Use instead:
  - segment cuts: mousereach-fix-segmentation
  - pellet outcomes and causal reaches: mousereach-review-tool
  - reach frames, or a full frame-by-frame record: mousereach-gt
(or the Review Queues tab in the main 'mousereach' window).

options:
  -h, --help  show this help message and exit
```

### `mousereach-migrate-gt`

```
usage: mousereach-migrate-gt [-h] [--archive ARCHIVE] [--dry-run] [folder]

Migrate old separate GT files to unified format

positional arguments:
  folder                Folder to scan (default: Processing folder)

options:
  -h, --help            show this help message and exit
  --archive ARCHIVE, -a ARCHIVE
                        Archive folder for old GT files (default:
                        <folder>/archived_gt/)
  --dry-run, -n         Show what would be done without making changes
```

## Triage auto-resolve (pre-check before human review): if a triaged segment has a matching unified GT entry, lift the flag and copy the GT outcome. Runs as a step in the normal processing pipeline; only segments without GT remain triaged for the napari review tool.

### `mousereach-resolve-triage-from-gt`

```
usage: mousereach-resolve-triage-from-gt [-h] -i INPUT [--gt-dir GT_DIR] [-q]

Auto-resolve triaged segments from unified GT files. For every segment the
outcome detector flagged for review, check if GT already has the answer; if
yes, copy it into the algo output and lift the flag. Production-pipeline fast
path for videos that have been ground-truthed.

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with *_pellet_outcomes.json + *_reaches.json
                        per video.
  --gt-dir GT_DIR       Directory with *_unified_ground_truth.json. Defaults
                        to --input dir, then sibling ../gt/.
  -q, --quiet           Suppress per-video output.
```

Refuses an input folder inside the filed (Analyzed) tree, before reading or
writing anything ("ERROR: <folder> is inside the filed tree ... Nothing was
written.", exit code 1): it rewrites the outcomes and reaches files of every
video in the folder. Use it on a copy in a folder of your own.

## Step 4b - Reach Assignment (joins v8 reaches + v6 cascade outcomes into per-reach permanent output for kinematic analysis)

### `mousereach-assign-reaches`

```
usage: mousereach-assign-reaches [-h] -i INPUT

Stamp per-reach outcome labels and the causal reach by joining v6 cascade
outcomes onto v8 reach detector outputs (assignment v2.1.0, the same code path
the automatic pipeline runs).

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Processing root or single video dir.
```

Refuses an input folder inside the filed (Analyzed) tree, before writing
anything (the triage and advance commands of each step refuse it too). Filed
results are brought up to date by the watcher's re-run
(mousereach-version-check --mark).

## Step 5 - Grasp Kinematics

### `mousereach-grasp-analyze`

```
usage: mousereach-grasp-analyze [-h] -i INPUT [-o OUTPUT] [-s SUFFIX]
                                [--overwrite] [--reviews-dir REVIEWS_DIR]

Extract features from reaches linked to outcomes (Step 5)

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input directory with validated reaches (Step 3) and
                        outcomes (Step 4)
  -o OUTPUT, --output OUTPUT
                        Output directory (default: Step5_Features/)
  -s SUFFIX, --suffix SUFFIX
                        File pattern for outcome files
  --overwrite           Overwrite existing feature files
  --reviews-dir REVIEWS_DIR
                        Directory holding {video}_causal_review.json files.
                        When a review exists for a video, the human outcome +
                        causal reach OVERRIDE the algo for the reviewed
                        segments (provenance: outcome_source). The input dir
                        is also checked.

Refuses an output folder inside the filed (Analyzed) tree -- also the default,
the input folder, when the input is there. Filed results are brought up to date
by the watcher's re-run (mousereach-version-check --mark).
```

### `mousereach-grasp-triage`

```
usage: mousereach-grasp-triage [-h] -i INPUT

Triage feature extraction results

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Directory with feature JSON files
```

### `mousereach-grasp-review`

```
usage: mousereach-grasp-review [-h] feature_file

Review feature extraction for a video

positional arguments:
  feature_file  Path to *_features.json file

options:
  -h, --help    show this help message and exit
```

## Step 6 - Export

### `mousereach-export`

```
usage: mousereach-export [-h] -i INPUT -o OUTPUT [--format {excel,csv}]

Export MouseReach results: one row per pellet, from each video's
_features.json (the result with every person's answer applied). A video
without a features file is left out and named.

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input directory
  -o OUTPUT, --output OUTPUT
                        Output file/directory
  --format {excel,csv}  Output format
```

### `mousereach-summary`

```
usage: mousereach-summary [-h] -i INPUT [-o OUTPUT]

Generate summary statistics from each video's _features.json (the result with
every person's answer applied). A video without a features file is left out
and named.

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input directory
  -o OUTPUT, --output OUTPUT
                        Output JSON file
```

## Archive - File by hand a video the watcher has passed

### `mousereach-archive`

```
usage: mousereach-archive [-h] [--dry-run] [--list] [--status VIDEO_ID]
                          [--quiet]
                          [video_id]

File by hand a finished video into its Analyzed cohort folder

positional arguments:
  video_id              Video ID to archive (default: all ready videos)

options:
  -h, --help            show this help message and exit
  --dry-run, -n         Show what would be done without moving files
  --list, -l            List videos ready for archive
  --status VIDEO_ID, -s VIDEO_ID
                        Check archive status for a specific video
  --quiet, -q           Suppress progress output

Examples:
    mousereach-archive                    # Archive all ready videos
    mousereach-archive 20250704_CNT0101_P1   # Archive specific video
    mousereach-archive --dry-run          # Preview what would be archived
    mousereach-archive --list             # List ready videos

On a machine that runs the watcher you normally never need this command:
the watcher files each video by itself as soon as it has passed every check
(quality triage, the hand-score comparison, review, kinematics). This
command files by hand, and it refuses -- moving nothing, exit code 1 -- when:
    - the watcher is running on this machine, or that cannot be told
      (two programs filing one video at once can split it between two
      folders). The machine-wide one-watcher lock is checked first, so a
      watcher started by another Windows login counts too; a Python program
      of another login whose command line cannot be read counts as "cannot
      tell" unless that lock is known to be free. Stop the watcher first, or
      leave the filing to it;
    - this login's settings cannot name the watcher database (they cannot
      be read, or a processing server's settings have no watcher.db_path);
    - this machine's watcher database is there but cannot be read, or it
      knows the video and does not have it as 'processed'. The message
      names the state (e.g. 'processing' while
      it waits for its hand scores, 'triage', 'failed', 'crystallized');
      deal with it through the watcher and the review tools instead;
    - <video>_features.json is missing, or older than the video's segments,
      reaches or outcomes file (an earlier run's kinematics);
    - <video>_features.json still holds a pellet with no decided outcome,
      or a reach whose extended measures failed (_extended_features_error):
      the watcher's own last checks, so nothing open or missing is filed;
    - a segmentation, reach or outcome file lacks an approved verdict.
A machine whose named watcher database does not exist (the tool used on its
own) is judged on the files alone. After filing, 'archived' is recorded in this machine's
watcher database; if the database knows the video and that cannot be
recorded, the command says so and exits 1. --list shows only videos that
pass these checks; --status VIDEO_ID names the reason one would be refused.
Filing is one step: every file is first copied into the cohort folder
under a temporary name (.<name>.<random>.tmp), and only when all are there
are they renamed into place, the features file last. An attempt that fails
leaves the cohort folder exactly as it was and every file in Processing;
a re-run's earlier results are kept in Analyzed/Archive.
```

## Migration - One-time migration from old multi-folder to v2.3+ single-folder architecture

### `mousereach-migrate`

```
usage: mousereach-migrate [-h] [--dry-run] [--status] [--quiet] [--root ROOT]

Migrate MouseReach pipeline to v2.3+ single-folder architecture

options:
  -h, --help     show this help message and exit
  --dry-run, -n  Show what would be done without making changes
  --status, -s   Show current folder status
  --quiet, -q    Suppress progress output
  --root ROOT    Override processing root (default: from config)

Examples:
    python -m mousereach.migrate_to_processing --dry-run  # Preview changes
    python -m mousereach.migrate_to_processing            # Execute migration
    python -m mousereach.migrate_to_processing --status   # Show folder status

After migration:
    mousereach-index-rebuild   # Rebuild the pipeline index
```

## Algorithm Evaluation

### `mousereach-eval`

```
usage: mousereach-eval [-h] (--seg | --reach | --outcome | --all)
                       [--tolerance TOLERANCE] [--output OUTPUT]
                       [--gt-dir GT_DIR] [--algo-dir ALGO_DIR] [--verbose]
                       [path]

MouseReach Algorithm Evaluation Toolkit

positional arguments:
  path                  Directory containing GT and algorithm files (default:
                        processing root)

options:
  -h, --help            show this help message and exit
  --seg, -s             Evaluate segmentation algorithm
  --reach, -r           Evaluate reach detection algorithm
  --outcome, -o         Evaluate outcome classification algorithm
  --all, -a             Evaluate all algorithms
  --tolerance TOLERANCE, -t TOLERANCE
                        Frame tolerance for matching (default: varies by
                        algorithm)
  --output OUTPUT, --save OUTPUT
                        Save report to file
  --gt-dir GT_DIR       Separate GT directory (if different from algo dir)
  --algo-dir ALGO_DIR   Separate algorithm output directory
  --verbose, -v         Show detailed output

Examples:
    mousereach-eval --seg                     # Evaluate segmentation in processing root
    mousereach-eval --seg dev_SampleData/     # Evaluate segmentation in specific folder
    mousereach-eval --all --tolerance 10      # Evaluate all with custom tolerance
    mousereach-eval --reach -o report.txt     # Save report to file

The evaluator looks for GT files (*_ground_truth.json) and algorithm output
files (*_segments.json, *_reaches.json, *_pellet_outcomes.json) in the
specified directory or the MouseReach processing root.
```

### `mousereach-eval-direct`

```
usage: mousereach-eval-direct [-h]

Quick direct evaluation - evaluate GT files against algorithm output.

options:
  -h, --help  show this help message and exit
```

### `mousereach-update-algo-ref`

```
usage: mousereach-update-algo-ref [-h]

Auto-update the Current Performance section of ALGORITHM_REFERENCE.md.

options:
  -h, --help  show this help message and exit
```

Since 2026-11-18 this command changes nothing: ALGORITHM_REFERENCE.md no longer has the
AUTO-GENERATED markers it writes between (the evaluation figures it wrote there describe one
lab's data and were moved out of the public document), so it prints "Could not find
AUTO-GENERATED markers" and leaves the file as it is.

### `mousereach-algo-vs-human`

```
usage: mousereach-algo-vs-human [-h]

Comprehensive comparison: Algorithm vs Human Ground Truth

Compares:
- Segment boundaries (frame accuracy)
- Outcome classification (accuracy, confusion matrix)
- Interaction frame detection (frame error)
- Reach count per segment
- Reach timing (start/apex/end frame errors) when GT available

options:
  -h, --help  show this help message and exit
```

## Export Utilities

### `mousereach-results`

```
usage: mousereach-results [-h] [--level LEVEL] [--root ROOT] [--out OUT]
                          [--format {csv,xlsx}]

Export the FILED results (every video's features file under Analyzed) at one
level: reach, pellet (= segment), session (= tray = video), day (one animal on
one date) or animal. Session, day and animal are counted from pellets: success
rate = retrieved / pellets presented, and a pellet with no reach still counts.
Needs nothing but MouseReach: no watcher, no hand-score sheet, no database.
Column meanings: docs/RESULTS_EXPORT.md (and the 'columns' sheet of an xlsx
file).

options:
  -h, --help           show this help message and exit
  --level LEVEL        reach | pellet (or segment) | session | day | animal
                       (default session)
  --root ROOT          the filed-results folder (default: Analyzed in the
                       pipeline folder)
  --out OUT            file to write (default: <pipeline folder>/Exports/Mouse
                       Reach_results_<level>_<time>.<format>)
  --format {csv,xlsx}  csv (default) or xlsx
```

### `mousereach-quick-summary`

```
usage: mousereach-quick-summary [-h]

Quick summary: the filed results per session, plus overall totals.

Delegates to ``mousereach-results --level session``
(export/results.py). WHY: reading only the local Processing folder finds
nothing after filing empties it, and counting a session's success rate over
every segment would include a segment with no pellet. It writes the session-level export of the FILED results
(retrieved / pellets presented) and prints the overall totals from it.

options:
  -h, --help  show this help message and exit
```

### `mousereach-features-csv`

```
usage: mousereach-features-csv [-h]

Retired: runs 'mousereach-results --level reach' (the filed results, one row
per reach). Extra options are passed on.

options:
  -h, --help  show this help message and exit
```

## Kinematic Analysis Utilities

### `mousereach-reach-export`

```
usage: mousereach-reach-export

Export every reach in the local Processing folder to reach_kinematics.csv (one row per reach, next to Processing). Rows come from each video's _features.json, the result with every person's answer applied. A video with no features file yet gets basic rows from its _reaches.json and _pellet_outcomes.json: the ALGORITHM'S OWN CALLS before any person's answer (outcome_source 'algo'); the command names those videos. Takes no options; runs immediately.
```

### `mousereach-real-kinematics`

```
usage: mousereach-real-kinematics

Compute kinematics from the DLC pose for the reaches in every _features.json in the local Processing folder (the reaches and pellet outcomes with every person's answer applied), writing real_kinematics.csv next to Processing. A video without a features file is left out and named. Takes no options; runs immediately.
```

## Performance Tracking

### `mousereach-perf`

```
usage: mousereach-perf [-h] [--algo {segmentation,reach,outcome,all}]
                       [--since SINCE] [--json] [--detailed]

View algorithm performance summary

options:
  -h, --help            show this help message and exit
  --algo {segmentation,reach,outcome,all}, -a {segmentation,reach,outcome,all}
                        Algorithm to show (default: all)
  --since SINCE, -s SINCE
                        Show entries since date (YYYY-MM-DD)
  --json, -j            Output as JSON
  --detailed, -d        Show per-video details

Examples:
  mousereach-perf                    Show all algorithms
  mousereach-perf --algo reach       Show reach detection only
  mousereach-perf --since 2026-01-01 Show entries since date
  mousereach-perf --json             Output as JSON
```

### `mousereach-perf-eval`

```
usage: mousereach-perf-eval [-h] [--algo {segmentation,reach,outcome,all}]
                            [--gt-dir GT_DIR] [--tolerance TOLERANCE]

Run batch evaluation against ground truth files

options:
  -h, --help            show this help message and exit
  --algo {segmentation,reach,outcome,all}, -a {segmentation,reach,outcome,all}
                        Algorithm to evaluate (default: all)
  --gt-dir GT_DIR, -g GT_DIR
                        Directory containing ground truth files
  --tolerance TOLERANCE, -t TOLERANCE
                        Frame tolerance for matching (default: 5)

Examples:
  mousereach-perf-eval --algo reach
  mousereach-perf-eval --algo all --gt-dir Processing/
```

### `mousereach-perf-report`

```
usage: mousereach-perf-report [-h] [--output OUTPUT]
                              [--format {markdown,methods,table}]

Generate scientific report from performance data

options:
  -h, --help            show this help message and exit
  --output OUTPUT, -o OUTPUT
                        Output file (default: print to stdout)
  --format {markdown,methods,table}, -f {markdown,methods,table}
                        Output format (default: markdown)

Examples:
  mousereach-perf-report
  mousereach-perf-report --output report.md
  mousereach-perf-report --format methods
```

## Algorithm Documentation

### `mousereach-docs`

```
usage: mousereach-docs [-h]
                       [--algo {segmentation,reach_detection,outcome_classification,feature_extraction,all}]
                       [--output OUTPUT] [--format {markdown,json}]

Extract algorithm documentation from source code

options:
  -h, --help            show this help message and exit
  --algo {segmentation,reach_detection,outcome_classification,feature_extraction,all}, -a {segmentation,reach_detection,outcome_classification,feature_extraction,all}
                        Algorithm to show (default: all)
  --output OUTPUT, -o OUTPUT
                        Output file (default: print to stdout)
  --format {markdown,json}, -f {markdown,json}
                        Output format (default: markdown)

Examples:
  mousereach-docs                    Show all algorithms
  mousereach-docs --algo reach       Show reach detection only
  mousereach-docs --output docs.md   Save to file
  mousereach-docs --format json      Output as JSON
```

## Analysis Dashboard

### `mousereach-build-database`

```
usage: mousereach-build-database [-h] [-i DATA_DIR] [-o OUTPUT]
                                 [-b BRAINGLOBE_PATH] [--no-brainglobe]
                                 [-t TRACKING_DIR] [--no-surgery]
                                 [--derive-outcomes] [--include-flagged]
                                 [--force] [--check]

Build unified reach database (one row per reach, all metadata attached)

options:
  -h, --help            show this help message and exit
  -i DATA_DIR, --input DATA_DIR, -d DATA_DIR, --data-dir DATA_DIR
                        Directory with pipeline output files
                        (*_features.json). Default: Processing folder
  -o OUTPUT, --output OUTPUT
                        Output file path. Supports .csv, .parquet, .xlsx.
                        Default: ./unified_reaches.parquet
  -b BRAINGLOBE_PATH, --brainglobe-path BRAINGLOBE_PATH
                        Path to BrainGlobe region_counts.csv (default: auto-
                        detect)
  --no-brainglobe       Skip loading BrainGlobe connectomics data
  -t TRACKING_DIR, --tracking-dir TRACKING_DIR
                        Directory with the cohort tracking workbooks
                        (*.xlsx; adds Test_Phase, Weight, surgery)
  --no-surgery          Skip loading surgery/mouse-level metadata
  --derive-outcomes     Derive per-reach outcomes (miss_on_pillar,
                        miss_off_pillar, causal reach)
  --include-flagged     Include flagged/excluded reaches (normally excluded)
  --force, -f           Force rebuild even if database is current
  --check               Only check if database needs rebuilding (don't
                        actually build)

Output Formats:
    .csv     - CSV file (readable in Excel, larger size)
    .parquet - Parquet file (faster loading, smaller size, preserves dtypes)
    .xlsx    - Excel file with multiple sheets (Reaches, Sessions, Mice)

Examples:
    mousereach-build-database
        Build database using default locations, output to unified_reaches.parquet

    mousereach-build-database -o all_reaches.csv
        Export as CSV instead of Parquet

    mousereach-build-database --tracking-dir /path/to/Animal_Tracking
        Include experimental metadata (Test_Phase, Weight, surgery data)

    mousereach-build-database --derive-outcomes
        Add reach-level outcome derivation (miss_on_pillar vs causal reach)
```

## Data Explorer (pre-computed statistics database)

### `mousereach-build-explorer`

```
usage: mousereach-build-explorer [-h] [-i INPUT] [-o OUTPUT]
                                 [--features-dir FEATURES_DIR]

Build reach explorer database with pre-computed statistics

options:
  -h, --help            show this help message and exit
  -i INPUT, --input INPUT
                        Input Excel or CSV file with reach data, or directory
                        with reach JSON files
  -o OUTPUT, --output OUTPUT
                        Output database path (default: reach_explorer.db in
                        input directory)
  --features-dir FEATURES_DIR
                        Directory with *_features.json files for kinematic
                        features
```

### `mousereach-explore`

```
usage: mousereach-explore [-h] [-d DATABASE] [--mouse MOUSE]
                          [--session SESSION]
                          [--compare COMPARE [COMPARE ...]] [--population]
                          [--list-mice] [--list-sessions LIST_SESSIONS]
                          [--json]

Query the reach explorer database

options:
  -h, --help            show this help message and exit
  -d DATABASE, --database DATABASE
                        Path to explorer database (default: auto-detect)
  --mouse MOUSE         Show stats for specific mouse
  --session SESSION     Show stats for specific session
  --compare COMPARE [COMPARE ...]
                        Compare multiple mice (e.g., --compare CNT0110 CNT0111
                        CNT0112)
  --population          Show population-level statistics
  --list-mice           List all mice in database
  --list-sessions LIST_SESSIONS
                        List sessions for a mouse
  --json                Output as JSON
```

## Database Sync - optional sync to a central database

Runs only by hand (`mousereach-sync`) or after each features file
`mousereach-grasp-analyze` writes, and only when `central_db` is set. The
watcher never syncs.

### `mousereach-sync`

```
usage: mousereach-sync [-h] [--force] [--dry-run] [--verbose]

Sync MouseReach features to reach_data table in the central database

options:
  -h, --help     show this help message and exit
  --force, -f    Force sync all files, even if unchanged
  --dry-run, -n  Show what would be synced without actually syncing
  --verbose, -v  Show detailed output
```

Sync is off unless `central_db` is set in `~/.mousereach/config.json` (or the
`MOUSEREACH_CENTRAL_DB` environment variable). Without it, `mousereach-sync`
prints the reason after `Error:`, writes nothing and exits with code 1
(`mousereach-sync-status` shows the same reason and exits with code 0). See
docs/SYNC_TO_DATABASE.md.

### `mousereach-sync-watch`

```
usage: mousereach-sync-watch [-h] [--debounce DEBOUNCE]

Watch Processing folder and sync new features files to database

options:
  -h, --help            show this help message and exit
  --debounce DEBOUNCE, -d DEBOUNCE
                        Seconds to wait after file change before syncing
                        (default: 2.0)
```

### `mousereach-sync-status`

```
usage: mousereach-sync-status [-h] [--json]

Show MouseReach database sync status

options:
  -h, --help  show this help message and exit
  --json      Output as JSON
```

## Watcher - Automated pipeline orchestration

### `mousereach-watch`

```
usage: mousereach-watch [--once] [--dry-run] [--verbose] [--quiet]

Start the automated pipeline watcher daemon for this node (role and paths
from ~/.mousereach/config.json; run mousereach-setup to configure).

  --once      Run one full scan+process cycle, then exit.
  --dry-run   Show what would be processed without doing it.
  --verbose   Debug-level logging.
  --quiet     Warnings and errors only.
```

Before it starts working it checks two things (watcher/singleton.py):
- **One watcher per machine.** If a watcher already runs on this machine --
  started here, by a scheduled task, or from the Watcher Control panel, in any
  Windows login -- it prints "Watcher already running on this machine;
  exiting." and exits with code 0.
- **No stop request waiting.** If `watcher_stop.flag` is in this machine's
  processing folder, it refuses: a warning naming the file and how long ago it
  was left, and exit code 3. The file is never deleted for you; delete it once
  the stop or update that left it is finished. (A flag created while the
  watcher RUNS is the normal way to stop it: it finishes the current item and
  exits with code 0.)

### `mousereach-run-videos`

*Run chosen videos now through the watcher's own steps (the command-line twin of "Run chosen videos..." on the Run Pipeline tab). Written by hand; a regenerated file must keep it.*

```
usage: mousereach-run-videos [-h] [--lanes N] videos [videos ...]

Run chosen videos now, through the watcher's own steps and checks (take in,
segmentation, reaches, outcomes, causal reach, quality check, hand-score
comparison when hand scores are set up, review gate, kinematics, filing). On a
single machine a video with no pose yet is posed first, and a multi-animal
recording in the intake folder is cut first. A video in a review queue whose
review is finished is taken back and run. Not run (the reason is printed): a
filed video (filed is final), a video whose review is not finished, a
crystallized one, or anything while a watcher runs on this machine. Only the
chosen videos are run: nothing else waiting is touched. Everything waiting:
mousereach-watch --once.

positional arguments:
  videos      video files (or video names)

options:
  -h, --help  show this help message and exit
  --lanes N   how many of the chosen videos are in the pipeline and filing
              steps at once, 1 to 16, each in its own process (default: the
              watcher.pipeline_lanes setting). 1, or one video: one after
              another. Taking back reviews, posing and taking in stay one at a
              time. Ctrl+C: the steps in hand finish, nothing new starts.
              Example: mousereach-run-videos --lanes 4 A.mp4 B.mp4 C.mp4
```

A step changes what it changes one video at a time or in lanes: see "Chosen
videos in lanes" in `PIPELINE_AS_BUILT.md`.

No automatic watcher has to be running; this command and `mousereach-watch --once`
are the two by-hand ways to run the pipeline, and both run the watcher's own code.
It runs on the processing machine or on a single machine (`watcher.mode`
`processing_server` or `standalone`).

### `mousereach-rerun-from-segmentation`

*Take videos that wait in the TRIAGE queue back and run them again from the segmentation step (the command-line twin of "Re-run triage videos from segmentation..." on the Run Pipeline tab); with `--from-resegmentation`, also named videos of the RE-SEGMENTATION queue whose boundaries no person set or confirmed there. With `--added-steps` the videos taken back pass the added steps of the pellet outcome algorithm and the causal reach assignment algorithm: one the trial segmenter already cut runs only those steps (cuts, reaches, outcomes and assignments kept), any other is first re-run from segmentation; with `--calls-from FOLDER` the calls a bulk run of the chain already stored are written instead of running the chain, when they belong to the video's present files. After a lot it prints what the steps did (videos run, pellets decided, pellets not sure by rule, videos that could not run by cause) and ends with an error when a video could not run; `--lot-report` prints and writes that for videos a running watcher has done since. Written by hand; a regenerated file must keep it.*

```
usage: mousereach-rerun-from-segmentation [-h] [--list LIST_FILE]
                                          [--project GROUP] [--preview]
                                          [--added-steps]
                                          [--calls-from FOLDER]
                                          [--checker-answers FILE_OR_FOLDER]
                                          [--lot-report]
                                          [--from-resegmentation]
                                          [videos ...]

Take videos that wait in the TRIAGE queue back and run them again from the
segmentation step: the segmenter (3.0.0) cuts them again, then reach
detection, outcomes, reach assignment, the quality check, the hand-score check
and the review gate run, and each video ends filed or in a queue again.
Answers a person already gave stay with the pellets their frames fall in; an
answer whose frames no longer fall in one stretch is kept on record and its
pellet is asked again. With a watcher running on this machine the videos are
queued for it; without one they are run now, by hand. Refused (and said, per
video, before anything is moved): a video not in the triage queue (see --from-
resegmentation), a crystallized one, one the watcher is working on, one open
in a review window, one whose cuts a person set or confirmed or whose reach,
outcome or assignment file holds a person's mark, and any video on a machine
that would refuse the run (its role, a stop request, the one-watcher lock),
and one whose review holds an open "are you sure?" recheck or a copy that
cannot be read. A person's answers and notes never refuse a video: they are
kept and put back by frame.

positional arguments:
  videos                video names

options:
  -h, --help            show this help message and exit
  --list LIST_FILE      a text file with one video name per line
  --project GROUP, --group GROUP
                        every triage video of this project (or cohort)
  --preview             only say which videos would be taken back; move
                        nothing
  --added-steps         send the videos through the ADDED STEPS of the pellet
                        outcome algorithm and the causal reach assignment
                        algorithm (videos waiting in triage do not pass them
                        by themselves): a video the version 3 segmenter
                        already cut keeps its cuts, reaches, outcomes and
                        assignments and runs only those steps, the checks and
                        the gate; any other video is first re-run from
                        segmentation as without this flag, then passes them.
                        --preview says which of the two each video would be.
                        The refusals are unchanged
  --calls-from FOLDER   with --added-steps: a folder of calls the frozen chain
                        already made in a bulk run (DECIDED_all.csv,
                        LEFT_WITH_PERSON_all.csv). For a video that is not cut
                        again, the stored calls are written instead of running
                        the chain (seconds instead of minutes) when they
                        belong to the video's present files: its pellets are
                        the stored pellets, every open pellet has a stored
                        call, each stored reach is one of the pellet's
                        reaches, and no input file changed after the stored
                        run scored the video. Otherwise the chain is run.
                        --preview says which
  --checker-answers FILE_OR_FOLDER
                        save the answers of the CHECKERS for the named triage
                        videos (use with --list or video names, and --preview
                        first): the checkers' answers table (answers_all.csv)
                        or a folder holding it (also one answers_all.csv per
                        folder directly inside). Each agreed answer of a batch
                        that passed every test pellet is saved by the triage
                        window's own save (review file, lasting copy, index,
                        call on every reach), under the name "decided by the
                        checkers": it counts as a person's triage answer does
                        and survives re-runs. A person's answer, note, mark or
                        open "are you sure?" is never written over; an earlier
                        answer of the checkers is replaced. A segment whose
                        frames or reach do not fit the files, whose cuts are
                        in doubt or which is not open is NOT WRITTEN, with its
                        reason; the video's other segments are still saved
                        (nothing is saved for a video whose own files disagree
                        about its segments). The video is then taken back as
                        without this flag (one already cut by the version 3
                        segmenter or a person keeps its cuts and runs from the
                        checks). --preview says per video what would be saved
                        and writes nothing. A video none of whose rows can be
                        saved is not taken back. With --lot-report: the
                        checker answers' report for the named videos. Example:
                        mousereach-rerun-from-segmentation --checker-answers
                        answers_all.csv --list videos.txt --preview
  --lot-report          send nothing: say what the added outcome and reach
                        steps did for the named videos, read from their own
                        files wherever they are now (videos run, pellets
                        decided, pellets NOT SURE by rule, videos that COULD
                        NOT RUN by cause, videos not run yet); with --list the
                        report is also written beside the list file. Exit code
                        1 when a video could not run or has not been run yet.
                        With --checker-answers it is the checker answers'
                        report instead (videos run, segments written by stage,
                        rows NOT WRITTEN by reason, answers set aside with
                        their video, frames and reason, videos for which the
                        answers could not be written, videos not run yet),
                        with the same exit code
  --from-resegmentation
                        also take NAMED videos that wait in the re-
                        segmentation queue, when no person set or confirmed
                        their boundaries there and nobody is at work on them
                        (no cuts, confirmation, clear, claim or change in the
                        last 30 minutes) and they were sent there by
                        "Escalate: bad segmentation", a failed segmentation or
                        cuts too close together; a person's answers and notes
                        do not keep a video there (they are put back by
                        frame); the reason they were there is kept in a file
                        beside the video. --project still takes triage videos
                        only
```

To save the answers of the blind AI checkers for waiting triage videos, as a person's triage answers are saved: preview, send, then ask for the result once the watcher has passed.

```
mousereach-rerun-from-segmentation --checker-answers answers_all.csv --list videos.txt --preview
mousereach-rerun-from-segmentation --checker-answers answers_all.csv --list videos.txt
mousereach-rerun-from-segmentation --checker-answers answers_all.csv --list videos.txt --lot-report
```

One line is printed per video (`[OK]` or `[NOT DONE]`, then what was done or why not); the exit code is 1 when any video was refused. The take-back is the
return scan's own (`watcher/review_return.py`), the run by hand is `mousereach-run-videos`' own.

`--from-resegmentation` is off unless given; without it a video in the re-segmentation queue is refused as before. With it, a NAMED video there (`--project`
still lists triage videos only) is taken back the same way when the reason it was sent there is one a new cut answers ("Escalate: bad segmentation", with or
without the reviewer's note; `segmentation_failed`; cuts too close for a pellet to be answered) and no person set or confirmed its boundaries there. It stays in
the queue, with the reason said, when its bundle holds a person's file (cuts set or confirmed by hand, a clear, an earlier clear set aside, ground truth, any
unknown file), a copy of its review cannot be read, a review window or a mover holds it, a file in it changed in the last 30 minutes (by the file server's clock),
it also has a folder in the triage queue, or the version 3 segmenter already cut it.

A person's answers and notes do NOT keep a video in either queue (an answer, an "uncertain" call, a note, a segment-number statement or an ignore window, in any
copy of its review): an answer is tied to the frames it was given on and says nothing about where the boundaries are. Two things in the review still refuse, in
either queue: a copy that cannot be read (its answers could not be put back, and the next save of the review would rewrite the durable copy without them), and
an open "are you sure?" recheck (a pellet sent back with `--recheck` whose frames no answer given since covers, on whatever cuts) -- the refusal names the
frames; answer those pellets in the review window of the queue the video is in, save, and run the command again. No copy of the
review is deleted or replaced: the bundle's copy goes with the video, and the durable copy is only merged into (a backup is kept first), as at every review
return. After the new cuts each answer is put back on the pellet whose new stretch is the same presentation it was given on (its frames, never its pellet number:
the stretch shares most frames with the one answered, no other presentation was merged into it or split from it, and every frame the answer names -- causal
reach, interaction frame, ignore window -- lies inside it). An answer that cannot be placed that way (its frames straddle a new boundary, two answered
presentations fall in one new stretch, the reach it names now lies in another stretch) is applied to nothing, stays on record in the review file, and its pellet
goes to a person in the triage queue; the triage window shows that earlier answer in words on the pellet its frames touch. An answer whose frames lie past every
new pellet (the new cuts end before it) is asked on the nearest pellet and shown there; if that pellet holds an earlier answer of its own, neither is applied
until a person answers it again. Notes follow their frames the same way: a save puts a note back on the record of the pellet it belongs to, or keeps it aside
and its pellet is asked with the note shown; no save drops one (a note the person cleared on that pellet stays cleared; a note past every new pellet is kept on the
nearest pellet's record without touching its answer). The command records the re-run at take-back (`answers_follow_frames_since`) in the video's segments
file and in every copy of its review, and every writer keeps it, as a record only: the re-cut rule is the same on every video. Every later re-cut of it
follows the answers and notes by their frames too -- the cuts a person sets in the segment fixer when the segmenter hands the video back to the
re-segmentation queue, and any later cuts of the segmenter -- as every re-cut of any video does. During the take-back the command holds the video's review claim, so a review window passes it by, and asks all of this once more. A video with a bundle in
both queues is refused with or without the flag (the re-segmentation bundle supersedes the triage folder). Before the take-back the
queue's reason is copied into `<video>_reason_before_rerun_<time>.json` beside the video; that file goes with it into Processing and on to the next queue or the
filed folder, and the review windows show it. `--preview` says per video what would happen.

A video is named by a file (any copy of it: the name is what counts) or by its
name alone, for example `mousereach-run-videos 20250704_ABC0101_P1`.

One line is printed per video, and the exit code is 1 when any video was neither
filed nor held:

| Line | Meaning | What to do |
|---|---|---|
| `[OK] <video>: filed` | it passed every check and is in Analyzed | nothing |
| `[HELD] <video>: ...` | it is in a review queue, or waits in Processing (for its hand scores, or for a queue folder to be cleared) | the line names the Review Queues tab and the press that takes the video back afterwards |
| `[NOT RUN] <video>: ...` | nothing was run or moved | the line says why and what to do |
| `[FAIL] <video>: ...` | a step failed | run it again with this command (a failed video gets its retries back and is run at once), or let `mousereach-watch --once` retry it an hour after it failed |

What the command does before it runs anything, in this order:

1. **The role, a running watcher, a stop request, the lock.** Refused on a machine
   that does not analyse, beside a running watcher (it does the video itself; "Put
   first" on the Run Pipeline tab moves its animal ahead), and while
   `watcher_stop.flag` is waiting. A login with no settings file or no role is sent
   to `mousereach-setup`.
2. **The watcher database.** Named in the settings but not made yet (no pass has run
   on this machine): the command makes it, at the path every tool uses, while it
   holds the one-watcher lock. A login that cannot name the database, and a file
   that is there but cannot be opened, are refused with the reason; nothing is made.
3. **What an interrupted run left mid-step** (a video left in `archiving`, a pose in
   `dlc_running`, a recording in `cropping`) is put back in the queue, as at a
   watcher start, while the command holds the lock.
4. **A video in a review queue** is handed to the watcher's own return scan, for that
   video only. Review finished: it is taken back into Processing and run. Not
   finished: `[NOT RUN]` with the scan's reason (pellets still to answer, cuts not
   set since it arrived, not released, a return that was refused) -- nothing is
   moved.
5. **A video parked because its files were missing** when the watcher looked is taken
   in if its video and pose are in the posed folder now.

Then the watcher's own handlers run for that video: take in, analyse, file. The run
stops where the watcher would stop it (filed, held, failed, or blocked by a stop
request, a pause or a shared drive that is away -- the line says which).

### `mousereach-convert-checker-answers`

Turns checker answers written the old way into triage answers saved as a person's are, under the name `decided by the checkers`
(docs/PIPELINE_AS_BUILT.md, "checker answers"). The same function is behind the window button "Convert old checker answers...".

```
usage: mousereach-convert-checker-answers [-h] [--list LIST_FILE] [--all]
                                          [--dry-run]
                                          [videos ...]

Turn checker answers written the OLD way (a 'checkers' block in a video's outcomes and assignments files) into triage
answers saved exactly as a person's are, under the name "decided by the checkers".

Changes, per segment converted: the video's review file, its lasting copy and the shared review index get the answer; the
outcomes and assignments files get the algorithms' own earlier call back (the replaced files are kept in _archived).
Leaves alone: segments a person answered or marked, segments that no longer fit (set aside, with the reason), videos
with nothing written the old way. No video file is touched. Running it twice changes nothing the second time.

FILED videos are converted where they are filed; their results files follow when the results step runs again, which
the server watcher's version scan does by itself. They are listed at the end.

positional arguments:
  videos            video names

options:
  -h, --help        show this help message and exit
  --list LIST_FILE  a text file with one video name per line
  --all             every video with a file written the old way, in
                    Processing, the review queues and the filed folders
  --dry-run         only say what would happen; write nothing

examples:
  mousereach-convert-checker-answers --list videos.txt --dry-run
  mousereach-convert-checker-answers 20200101_ABC01_P1 20200101_ABC02_P1
  mousereach-convert-checker-answers --all --dry-run
```

### `mousereach-watch-status`

```
usage: mousereach-watch-status [--by-animal] [--json] [--log N]

Show this node's pipeline state: counts by state; the videos held after a
failed filing attempt, the failed and unresolvable videos with their reasons, and what the
watchers list for a person (each list with its age); recent activity; and the
status every node last reported.

  --by-animal   Per-animal breakdown with QC.
  --json        JSON output.
  --log N       Show the last N log entries (default 10).
```

What the stuck-video lists mean (they appear under the counts, only when they
have something in them):

- **Held after a failed filing attempt** -- an analysed video (`processed`)
  whose last step was a filing (archive) attempt that failed. The watcher
  waits a while and tries again by itself; the line shows the error and when it
  failed (UTC). If the same error keeps coming back, fix its cause (usually the
  share being unreachable or a file being open). Before this list existed such
  a video looked like any other `processed` one.
- **Failed** -- each failed video with the error recorded on it. Fix the cause,
  then run `mousereach-watch-reprocess <video_id>` (below), or select it in the
  Pipeline Dashboard's "Stopped: needs a person" tab and press Re-run.
- **Stopped, no file on this machine** -- each `unresolvable` video with its
  reason. Usually another machine holds the video, or a person set it aside on
  purpose (the reason says which). `mousereach-watch-unresolvable --list` and
  `--retry` (below) act on them. Earlier versions listed failed videos but not
  these.
- **Decided by a person, nothing to do** -- one line with a count: the
  `unresolvable` rows a person recorded as settled with
  `mousereach-watch-unresolvable --decide` (below). They are rows for videos
  that do not exist or are filed under another name (a name typo, an empty
  camera position, a duplicate). They are not listed under "Stopped", because
  nothing is left to do on them.
- **Listed by the watchers for a person** -- every item of every list in
  `<NAS root>/attention/` (hand-score holds, collages that could not be cut,
  failed re-runs ...), tagged `[NEEDS A PERSON]` or `[waiting]`, with the list
  file it came from and how long ago that list was written. A list is rewritten
  whenever it changes, so an old one may come from a watcher that has since
  stopped: check the age before acting on it.

Each list is read on its own; one that cannot be read prints a `[!]` line
saying so and the rest of the status still shows. `--json` carries the same
lists under `held_and_failed` (keys `archive_held`, `failed`, `unresolvable`,
`attention`, `recording_issues`).

The Nodes section also says, under each node, how many videos are stopped
there: `stopped videos: N failed, M unresolvable` (nothing when none), or
`stopped videos: not reported by this node` for a node on older code or one
whose database could not be read -- never a 0 it did not report.

### `mousereach-watch-reprocess`

```
usage: mousereach-watch-reprocess [video_id] [--all-failed] [--from-step STEP]
       mousereach-watch-reprocess --collage COLLAGE_FILE

Reset a failed video so the watcher works it again, with its automatic
retries given back. Only a video in the 'failed' state is changed; for any
other state the command says what to do instead and exits with code 1.

  video_id           The video to reset.
  --all-failed       Reset every video currently in the failed state.
  --from-step STEP   Restart at this step: dlc_queued, dlc_complete or
                     processing ('processed' is not offered: a failed
                     video earns it again by re-running). Without it the step is read
                     from the files this machine holds (video in its DLC
                     queue: dlc_queued, or dlc_complete with a pose beside it;
                     video and pose in its Processing folder: processing;
                     a single whose copy into the DLC queue failed and
                     that is back in the shared singles folder:
                     validated).
  --collage FILE     Give ONE collage that could not be cropped its
                     automatic retries back (its file name, as listed in
                     the dashboard's red panel). Only a 'failed' collage is
                     changed. The watcher tries it again at its next scan
                     while the file is still in the intake folder; no
                     restart, and no other collage or video is affected.
                     Run it on the machine the red panel names.
```

`--collage`: a GPU machine tries a collage whose crop failed again by itself, up to
`watcher.max_retries` times, while its file is in the intake folder; after that it is listed in
the Pipeline Dashboard's red panel. Fix the cause the error names, then on the machine the panel
names either press "Retry a collage..." in Watcher Control (under "Live pipeline status") and pick
the collage, or run `mousereach-watch-reprocess --collage <file name>`. The collage's retry count
goes back to 0 (the old count and the last error are kept in the processing log, step `retry`);
the watcher's next scan moves it on to `validated` and crops it again. Nothing else on the machine
is changed -- before, the only remedy was raising `max_retries` for the whole machine and
restarting, which also gave every failed video there another try. A collage that is not `failed`
is not changed (the command says so and exits with code 1).

What it does, step by step:

1. Run it on the machine whose watcher failed the video (the database it
   changes is that machine's). Activate the mousereach environment first.
2. Without `--from-step`, it looks for the video's files on this machine:
   the video and a pose in the Processing folder restart it at `processing`;
   the video in the DLC queue restarts it at `dlc_queued` (or `dlc_complete`
   when a pose from the declared model is beside it). A single whose copy
   into the DLC queue failed (its error starts "could not copy it from the
   shared singles folder") was given back to the shared singles folder; if
   it is there, it restarts at `validated` and any GPU node can take it.
   If the files are not
   on this machine it changes nothing and prints the `--from-step` choices;
   name one only if you know where the files are.
3. The video's failure count goes back to 0, so the watcher's own automatic
   retries apply to it again. The old count and the last error are kept in
   the processing log (step `reset`).
4. A video that is not `failed` is never changed. The command prints, for
   example, `<video> not changed: it is 'archived', not failed.` and what to
   do instead (a filed video is run again with the dashboard's "Re-run video"
   button; a held one waits for its review), and exits with code 1.
5. `--all-failed` asks once, then resets each failed video and prints
   `Reset K of N videos.` -- K counts only the videos really reset (one the
   watcher retried in the meantime is not counted).

Since 2026-10-30 the processing server retries a failed video on its own: an hour
after the failure, while the video has retries left (`watcher.max_retries`, 3 by
default) and its video and pose files are still in its Processing folder. Only a
video that has used up its retries, or whose files are gone, still needs this
command. `mousereach-watch-status` lists the failed videos.
A failed re-run of a video that was already filed is put back to `archived` once
its retries are used up (or its working files are gone): its filed results
stand and it does not need this command. It stays `failed` when its filed
results are no longer in its filed folder (for example after
`mousereach-repose-videos`), or when its folder holds a file a person made that
has no other copy (hand-set cuts, ground truth, a clear marker, a review's
answers; the reason is added to its error message).

### `mousereach-watch-quarantine`

```
usage: mousereach-watch-quarantine [--list]
                                   [--release FILE --to single|collage [--as NEW_NAME]]
                                   [--purge [--delete | --dry-run]]

Manage files the watcher quarantined instead of processing.

  --list          Show what is quarantined and why.
  --release FILE  Move one file out of quarantine, back into an intake folder.
    --to single   ... into the single-animal intake (a one-mouse video), or
    --to collage  ... into the multi-animal intake (a whole-tray recording).
    --as NEW_NAME Release it under this corrected name (default: its own name).
                  The name is checked first; an invalid name moves nothing.
  --purge         Show what a purge would delete and keep. Changes nothing.
    --delete      ... and delete, after a typed "y".
    --dry-run     ... only show (the default; wins over --delete).
  --delete and --dry-run are refused without --purge.

A purge NEVER deletes a multi-animal recording (collage). The collage is the
camera's own recording of a whole tray, the irreplaceable source: lose it and
that piece of the experiment is gone for ever. Anything the purge cannot prove
to be a single is kept like a collage (several animals in the name, a name it
cannot read, a non-video file, or a "single" at least half the size of its
collage).

A single-animal video can be cut again from its collage, so it is deleted
only when that collage is found: same date, same tray letter and run, the
single's animal among its eight, in Unanalyzed/Multi-Animal, in a folder named
Multi-Animal inside Analyzed or Archive, or at the path a watcher-database
collage row records -- always under the pipeline root (nas_root). A collage in
quarantine does not count, and a backup location is never read. Bytes never
decide: two cuts of one collage differ byte for byte. Otherwise the single is
kept ("only copy -- kept"). A crystallized video is never touched.

Why a dry run by default: a forgotten flag can never delete anything, and no
saved list can go stale -- --delete works the list out again and checks each
file once more just before deleting it.

For each single it deletes, --delete first takes away the 'quarantined' rows
in the shared watcher_central.db and in THIS machine's database (with a
'quarantine_purge' processing-log line; a row in any other state is a live
video of that name and stays), then appends a line to
<nas_root>/watcher_logs/quarantine_purge.jsonl (file, size, SHA-256, collage
relied on), then deletes the file and its .quarantine.json note. If a row or
the log cannot be written, the file is kept.
```

### `mousereach-watch-unresolvable`

```
usage: mousereach-watch-unresolvable [--list | --sweep | --retry] [--dry-run]
       mousereach-watch-unresolvable --decide ID [ID ...] --reason TEXT [--by WHO]
       mousereach-watch-unresolvable --decide --ids FILE --reason TEXT [--by WHO]
       mousereach-watch-unresolvable --undecide ID [ID ...]
       mousereach-watch-unresolvable --recut RECORDING [RECORDING ...] [--dry-run]
       mousereach-watch-unresolvable --recut --ids FILE [--dry-run]
       mousereach-watch-unresolvable --forget-recordings FILE [--dry-run] [--local-only]

Handle DB rows whose video file this node cannot find anywhere.

  --list      Show the pathless rows (every one, not a first page).
  --sweep     Mark them unresolvable so they leave the work loop. A row
              whose file IS here gets its path filled in instead (on a
              processing server the posed folder counts, and for a
              re-run or filing row the filed folder too; on a GPU node
              only its own working folders).
  --retry     GPU node only: queue again an unresolvable video whose file
              is now in this node's DLC queue; one at the top of the shared
              singles folder is left for the intake to claim. Any other
              copy is listed and left alone. On a processing server it
              changes nothing (its watcher takes videos back by itself).
  --decide    Record that a person decided the named unresolvable rows are
              settled for good (a name typo for a video filed under its
              right name, an empty camera position, a duplicate). They are
              then shown as decided, not as videos that wait. Needs
              --reason. Nothing is moved or deleted. A recording's file
              name can be given too: a 'failed' recording row with no
              file behind it (left by a rename) is then counted as
              decided, not as failed.
  --undecide  Take such a decision back; the row gets its earlier reason.
  --recut     Cut the named recordings (file names, e.g. ..._F1.mkv) again
              so that their unresolvable children are cut and posed. Run it
              on the machine that cut the recording. Children that are
              filed, in a review queue, decided by a person or held by a
              machine are left alone; nothing is moved or deleted. Use
              --dry-run first.
  --forget-recordings FILE
              FILE: one recording file name per line. Deletes this machine's
              rows and the shared rows and claim markers for each recording
              and the videos cut from it, so it is taken up as new. No video
              or result file is touched. Stop the watcher first and delete
              the files made from the recording; this command does neither.
              --dry-run shows the counts and changes nothing. In a window:
              Pipeline Dashboard > "Every video" > "Redo a recording...",
              which shows the same preview and refuses while a watcher is
              running on this computer. Example:
                mousereach-watch-unresolvable --forget-recordings names.txt --dry-run
  --local-only  With --forget-recordings: this machine's rows only (use it
              once another machine has cleared the shared ones).
  --ids FILE  With --decide/--undecide/--recut: a text file, one video id
              (for --recut: one recording file name) per line.
  --reason T  With --decide: why, in one sentence (kept on the row).
  --by WHO    With --decide: who decided (default: this login).
  --dry-run   With --sweep/--retry/--decide/--undecide/--recut/
              --forget-recordings: show what would change, change nothing.
```

**Forgetting recordings.** When a recording file is replaced (for example it
was recorded at the wrong frame size and every video cut from it is wrong),
stop the watcher, delete the files made from it, then:

```
mousereach-watch-unresolvable --forget-recordings recordings.txt --dry-run
mousereach-watch-unresolvable --forget-recordings recordings.txt
```

It deletes the recording's row, the rows and log lines of the videos cut from
it, and their claims, and prints a count for each. The replaced file in
`Unanalyzed/Multi-Animal` is then taken up as new. After one machine has done
this and the file is back in the queue, run it on the other machines with
`--local-only`, so the shared records of the new cut are not deleted.

The window form is **Redo a recording...** on the dashboard's Pipeline Overview
tab (chosen or all recordings, the same preview lines, then a question). It
also refuses while a watcher runs on the computer, and deletes nothing when
the counts differ from the preview. The command makes neither of those two
checks.

**Deciding a row.** An `unresolvable` row normally means "this machine has no
file for the video, another machine has it". Some rows are for a video that
will never come: the name was a typo and the video is filed under its right
name, the camera position was empty, or the file was a duplicate. Left alone,
such a row is listed for ever under "Stopped, no file on this machine" and in
the dashboard's "Stopped: needs a person" tab, where it reads as work that
waits. Once a person has checked it:

```
mousereach-watch-unresolvable --decide 20250911_ABC0216_P1 --reason "name typo for ABC0214, which is filed" --dry-run
mousereach-watch-unresolvable --decide 20250911_ABC0216_P1 --reason "name typo for ABC0214, which is filed"
```

The row stays `unresolvable`; its reason now starts with `decided, nothing to
do:` followed by the sentence given, who decided, the date and the reason it
had before. From then on `--list` shows it under "Decided by a person, nothing
to do", `mousereach-watch-status` counts it on its own line, the dashboard
shows it as "Decided: nothing to do" (filter "Decided: nothing to do (no such
video)") and leaves it out of the "Stopped: needs a person" tab, a node's
status report no longer counts it as stopped, and `--retry` and the Re-run
button leave it alone. Only a row that is `unresolvable` at that moment can be
decided; any other is refused and nothing changes. `--undecide <id>` puts the
earlier reason back.

A recording's row can be decided the same way, by its file name, when it is
`failed` and its file is neither where the row says nor in the intake folder:
the row a renamed recording leaves behind ("Collage not found"), which no
retry can cut. It stays `failed` with the same start of its error text;
`mousereach-watch-status` then counts it as "Decided, no such recording" and
the "Retry a collage..." list leaves it out. A failed recording whose file is
there is refused (retry it, or record a recording issue).

**Cutting a recording again for its parked children.** When a recording is
cut again, a child whose row is `unresolvable` is skipped as already
processed. Children that were parked while their tray type was not processed
(reason `retired: ... parked: Unsupported_Tray_Type`) therefore stayed parked
after the pipeline began to process Easy and Flat trays, and the recording's
own row said `cropped`, so nothing cut it again. On the machine that cut the
recording:

```
mousereach-watch-unresolvable --recut --ids recordings.txt --dry-run
mousereach-watch-unresolvable --recut --ids recordings.txt
```

For each recording it prints one line per child. A child that is
`unresolvable`, not decided, not filed or held in a review queue and not held
by a machine for pose is set to `discovered` with its reason cleared, and the
recording's row is set to `stable`; the watcher then cuts the recording in
its normal order and poses those children. It is refused, and nothing
changes, when this machine has no row for the recording, the name is not a
valid recording name, the row is not `cropped`, `stable` or `validated` (a
failed recording: `mousereach-watch-reprocess --collage`; a recording issue is
never cut), the file is not where the row says, another machine holds the
shared claim (run it there) or the claim cannot be read, or no child needs it.
A cut video still parked in `Unanalyzed/Unsupported_Tray_Type` is not touched.

What `--sweep` counts as "the file is here" depends on the machine's role
(read from its watcher settings; if they cannot be read the command stops
with an error and changes nothing):

- GPU node: only its own working folders (its DLC queue, its own claim
  folder). A copy in the filed folder, in the posed folder, at the top of the
  shared singles folder or in another node's claim folder does not count, and
  the row is swept to `unresolvable`.
- processing server: its working folders and the posed folder
  (Processing/Posed, where it works a posed video from); for a row in
  `outdated` (a filed video marked for a re-run) or `archiving` also the
  video's filed folder. A row in any other state is never pointed at a filed
  copy. A file at the top of the shared singles folder or in a GPU node's
  claim folder never counts.

What `--retry` does with each unresolvable video, on a GPU node:

- its video is in this node's DLC queue: the row goes back to `dlc_queued`
  and the watcher poses it;
- its video is at the top of the shared singles folder: the row stays
  `unresolvable` with the reason "in the shared singles folder for any node
  to take", and the watcher's singles intake claims the file and queues it
  (on this node or another) -- unless its reason already says it waits for
  the intake, or that it is a second copy of a video another node holds;
- a copy anywhere else (filed, in the posed folder, in another node's claim
  folder) is listed and nothing is changed.

On a processing server `--retry` changes nothing and says so: that watcher
takes a video back by itself once its video and pose are in the posed folder.

### `mousereach-watch-prioritize`

```
usage: mousereach-watch-prioritize [-h] [--clear] [animal]

Set, show, or clear the priority animal for the watcher.

    When a priority animal is set, the watcher processes that animal's
    videos first within each work tier (crop, DLC, pipeline, archive).
    Other animals' videos still get processed — just after the priority
    animal's items are handled.

    Usage:
        mousereach-watch-prioritize                Show current priority
        mousereach-watch-prioritize CNT0107        Set priority to CNT0107
        mousereach-watch-prioritize --clear        Remove priority
    

positional arguments:
  animal      animal id to put first, e.g. CNT0107

options:
  -h, --help  show this help message and exit
  --clear     remove the priority animal
```

### `mousereach-watch-process-animal`

```
usage: mousereach-watch-process-animal ANIMAL_ID [--dry-run] [--tray T]

Queue every video for one animal through the pipeline (searches both
Single_Animal pre-cropped videos and Multi-Animal collages).

  ANIMAL_ID   e.g. CNT0107
  --dry-run   Show what would be queued without queueing it.
  --tray T    Only this tray type (e.g. P for pillar).
```

A single is queued only when this machine has no row for it, or its row is
`validated`, `failed` or `unresolvable`. Any other state is listed as
`SKIP <video> (already <state>)` and nothing is claimed for it. A video
another machine already holds for pose is skipped as a second copy. If the
copy or the state change fails after the claim, the claim goes back to the
shared singles folder and the DLC-queue copy made by this run is removed.
A video with a publication lock record beside its filed results
(`<video>_crystallized.json`, set from any machine; see `mousereach-crystallize`)
is skipped with the lock's message, whatever this machine's row says.

The watcher database must already exist on this machine. It is checked after
the list is shown and BEFORE the `Queue N videos for processing? [y/N]`
question: if it is missing the command prints `ERROR: Watcher database not
found at <path> ... nothing was queued` and exits with code 1, without asking
and without copying anything. (It used to create an empty database there and
queue the videos into it, where the watcher -- writing a different file --
never saw them.) Run `mousereach-watch` once on the machine first. `--dry-run`
does not need the database.

### `mousereach-watch-info`

```
usage: mousereach-watch-info

Show this machine's drives, configured mousereach paths, detected lab role,
and whether the watcher could run here. Takes no options.
```

### `mousereach-watch-toggle`

```
Pause or resume the watcher by hand, or show why it is paused.

    Usage:
        mousereach-watch-toggle            Flip: paused -> active, active -> paused
        mousereach-watch-toggle --pause    Pause by hand (stays paused until --resume)
        mousereach-watch-toggle --resume   Remove the hand pause
        mousereach-watch-toggle --status   Show both pause reasons; change nothing

    Two separate things pause the watcher:
      * the hand pause set here (the file watcher_paused.flag in this
        machine's processing folder, also set by the Pause button), and
      * a recording program listed with mousereach-watch-recorders being open.
    --resume removes only the hand pause. It cannot override a recording
    program: recording always wins, so close the recording program to let
    work start again.

    --pause and --resume do exactly what they say even when run twice, so a
    person or a script never flips the watcher back by accident (the plain
    toggle cannot promise that).
```

### `mousereach-watch-recorders`

```
usage: mousereach-watch-recorders [--list] [--add NAME] [--remove NAME] [--grace SECONDS]
                                  [--hours HH:MM-HH:MM|any] [--days DAYS|any]

Show or change the recording programs that pause THIS machine's watcher.
While any listed program is open the watcher starts no new work, and a pose
in progress is stopped and posed again later, because recording always wins:
a pose can be run again, a spoiled recording cannot. A collage crop that has
already started finishes first. A running watcher picks up changes made here
by itself within about a minute.

  --list            Show the list, the grace period, and what is running now.
                    This is what happens with no options at all.
  --add NAME        Add a program. NAME is the program's name as Task Manager
                    shows it on the Details tab, for example recorder.exe.
                    Capital letters, a full path or a missing .exe still match.
  --remove NAME     Take a program off the list.
  --grace SECONDS   How long every listed program must have been closed before
                    work starts again (default 120). WHY: people often close
                    the recording program and open it again a moment later.
  --hours HH:MM-HH:MM
                    When recording can happen at all, on this PC's clock, for
                    example 08:00-18:00. Outside these hours an open recording
                    program does NOT pause the watcher. WHY: the program is
                    often left open after recording, and the PC then sat idle
                    until someone closed it. "any" removes the limit.
  --days DAYS       The days recording can happen, for example Mon-Fri or
                    Mon,Wed,Fri. On other days an open program does not pause
                    the watcher. "any" removes the limit.

--add and --remove may each be given more than once. The settings are saved in
the 'watcher' section of ~/.mousereach/config.json; nothing else in that file
changes. An empty list (the default) means the watcher never pauses for a
program.

Examples:
  mousereach-watch-recorders
  mousereach-watch-recorders --add recorder.exe
  mousereach-watch-recorders --remove recorder.exe
  mousereach-watch-recorders --grace 300
  mousereach-watch-recorders --days Mon-Fri --hours 08:00-18:00
```

### `mousereach-send-recordings`

```
usage: mousereach-send-recordings [-h] (--preview | --once)

Send recordings a person has named from this PC's recording folder
(watcher.recording_outbox) to the shared intake, verify each copy, then delete
the local original. The running watcher does this on its own outside recording
hours; this command shows what it would do (--preview) or does one pass now
(--once).

options:
  -h, --help  show this help message and exit
  --preview   list what would be sent, held or left; copy and delete nothing
  --once      do one pass now (still never during recording time); for a PC
              whose watcher is not running
```

Exit code 1 when any recording is held (listed with its reason), else 0.

### `mousereach-recording-issue`

```
usage: mousereach-recording-issue [-h] [--reason REASON] [--by BY] [--check] [--list]
                                  [--undo-video VIDEO] [file]

Set a multi-animal recording aside as a RECORDING ISSUE: a recording that
failed (empty, a fraction of a second, unreadable) or that must not be cut for
another reason (for example far too long). It is moved to
Processing/Review/_Problematic with a reason file, never cut, never reviewed,
never deleted, and every watcher stops trying to cut it. The reason file holds
your --reason and says what the automatic check found, or that it found nothing
wrong.

positional arguments:
  file             the recording's file name (in the intake
                   Unanalyzed/Multi-Animal) or full path

options:
  --reason REASON  why, in plain words (required to set one aside)
  --by BY          who is setting it aside (default: your login name)
  --check          only run the automatic check on FILE and say what it
                   finds; move nothing
  --list           list every recording set aside, and every single video a
                   person set aside as unusable
  --undo-video VIDEO
                   put a single video that was set aside as unusable back
                   into its review queue

Example: mousereach-recording-issue "<recording file name>" --reason "the
camera was left running for hours"
```

See docs/RECORDING_ISSUES.md.

## Version tracking and reprocessing

### `mousereach-version-check`

```
usage: mousereach-version-check [--mark] [--init]

Compare each archived video's processing manifest with the declared current
versions (pipeline_versions.json) and report which videos are out of date.

  --mark   Also mark outdated videos for reprocessing.
  --init   Create pipeline_versions.json from the installed code's versions.
```

### `mousereach-reconcile`

```
usage: mousereach-reconcile [-h] [--json] [--all]

Check every single-animal video against the definition of done, from the files
alone. Read-only.

options:
  -h, --help  show this help message and exit
  --json      print everything as JSON
  --all       also list every video that is fine, and every leftover copy
```

A review bundle parked for a new pose (`Processing/Repose_Queue/_parked/<video>/`,
made by `mousereach-repose-videos`) is one of the places it checks. Such a video
is "waiting for machine" while its re-pose request is out (or the new pose has
come back and waits in the posed folder); it is "needs person" when no request
was written -- the re-pose run stopped part way, so run `mousereach-repose-videos`
again for that video -- or when a GPU node gave up on the request (the detail names
its `Repose_Queue/<video>.failed.json`; running the command again would be refused); and a parked copy left behind after the video was filed
or held again is named in the video's detail.

### `mousereach-aspa-import-collages`

```
usage: mousereach-aspa-import-collages [-h] [--apply] [--source SOURCE]
                                       [--dest DEST] [--cohorts COHORTS]
                                       [--limit LIMIT]
                                       [--sessions-file SESSIONS_FILE]

Copy ASPA historical collages (cohorts D and later) into the watcher's intake, renamed into pipeline form. The archive is only ever READ -- originals and old ASPA analyses are never modified. Dry run by default.

options:
  -h, --help            show this help message and exit
  --apply               Actually copy. Without this, prints the plan and
                        changes nothing.
  --source SOURCE       ASPA archive root (default: NAS
                        Archive/historical/ASPA).
  --dest DEST           Intake dir (default: Unanalyzed/Multi-Animal).
  --cohorts COHORTS     Comma-separated cohort dirs to import (default:
                        the in-scope cohorts).
  --limit LIMIT         Only act on the first N sessions (testing).
  --sessions-file SESSIONS_FILE
                        Import only the recordings holding at least one
                        session listed in this file (one
                        {date}_{animal}_{tray}{position} per line), in list
                        order.

Examples:
  python -m mousereach.aspa.import_collages
  python -m mousereach.aspa.import_collages --apply
  mousereach-aspa-import-collages --sessions-file sessions.txt
  mousereach-aspa-import-collages --sessions-file sessions.txt --apply
```

Names written slightly wrong are read (since 2026-10-23), because what they say
is not in doubt; the dry run lists each one with how it was read, and the
mapping file (`ASPA_import_mapping.json` beside the imported videos) keeps the
original name next to the reading:

* a separator typo between ids (`A01.A02,...`, `A40_001,...`) is read as a
  comma -- only when that gives exactly eight ids and the name reads only one way;
* one recording holding two cohorts on different runs of the day
  (`..._BP3,AP1`: the B animals' run 3, the A animals' run 1) is copied in once
  per run, each copy naming only that run's animals, the others' seats empty.
  Every animal is then cut once, under its own run.

Any other name that does not read is listed under "Files whose names could not
be parsed" and left for a person.

Before copying, each recording's name is checked against ASPA's own cuts of
that day (see `mousereach-aspa-name-audit`). A recording whose seats the cuts
name for animals it does not list is NOT copied in -- it would file one
animal's video under another's id -- and is listed under "NOT imported" for a
person. Only the days being imported are measured, from file headers, so a
small import stays quick; a whole-archive import takes about as long as the
audit. A recording held in quarantine counts as already in the pipeline and is
never copied in again.

### `mousereach-backfill-kinematic-versions`

```
usage: mousereach-backfill-kinematic-versions [-h] [--apply] [--root ROOT]
                                              [--archive-dir ARCHIVE_DIR]

Stamp the real kinematic extractor version onto processing manifests. Manifests are composed before feature extraction runs, so every one of them records kinematic_extractor='not_run' even when kinematics completed. This reads the version from each video's _features.json and writes it to the sibling manifest, making version currency work for kinematics without re-extracting anything.

options:
  -h, --help   show this help message and exit
  --apply      Write the corrections (default: report only)
  --root ROOT  Directory to walk (default: the Analyzed output tree)
  --archive-dir ARCHIVE_DIR
               Where each manifest is copied before it is changed (default: a
               dated folder under the pipeline's _archived)

Reports without changing anything unless --apply is given.
Example:
  mousereach-backfill-kinematic-versions            # report only
  mousereach-backfill-kinematic-versions --apply    # write the fix
```

### `mousereach-version-index-build`

```
usage: mousereach-version-index-build [-h] [--db DB]

Build (or rebuild) the per-video version index that the dashboard reads.
Normally you never need this: every processing run pushes its own row
automatically. Run it ONCE to backfill videos processed before the index
existed, or any time you want to rebuild it from scratch -- it is always safe
to re-run, since rows are upserted by video and rebuilt from each video's
manifest on disk.

options:
  -h, --help  show this help message and exit
  --db DB     Index location (default: pipeline_records/version_index.db on
              the NAS root).

Example: mousereach-version-index-build
```

### `mousereach-version-index-status`

```
usage: mousereach-version-index-status [-h] [--db DB]

Show the per-video version index the dashboard reads: where it lives, how many
videos it covers, and how many of those are current vs outdated against the
shipped algorithm versions.

options:
  -h, --help  show this help message and exit
  --db DB     Index location (default: the NAS root).

Example: mousereach-version-index-status
```

### `mousereach-dashboard-recount`

*Make and save the count the dashboard's tab 1 and the phone Progress tab open with, with no window (what "Refresh counts" does). A processing server runs it on a schedule so the saved count is never old; docs/REVIEW_TOOLS.md, "The last count is kept", says how. It reads the pipeline folders and writes one file, `dashboard_counts.json` in the processing root; about half a minute. Exit code 0: saved; 1: the count failed and the saved count is as it was; 2: not counted (this machine's role does not count by itself, or no processing root). `python -m mousereach.dashboard.summary` is the same command without its Scripts shim. Written by hand; a regenerated file must keep it.*

```
usage: mousereach-dashboard-recount [-h] [--out OUT] [--force] [--quiet]

Count where the videos are (the pipeline dashboard's tab 1) without opening
the dashboard, and save the count the dashboard and the phone Progress tab
open with.

options:
  -h, --help  show this help message and exit
  --out OUT   save to this file instead of dashboard_counts.json in the
              processing root (to look at a count without replacing the saved
              one)
  --force     count even on a machine whose role does not count by itself (a
              graphics-card PC: the walk of the shared drive slows that PC's
              watcher)
  --quiet     print one line for a finished count instead of the steps and the
              table (a scheduled run's log stays short)
```

### `mousereach-crystallize`

```
usage: mousereach-crystallize (--cohort C | --videos "v1,v2") --label NAME
       mousereach-crystallize --list

Lock archived videos against automatic reprocessing (for publications).
Each locked video gets <video>_crystallized.json beside its filed results;
every machine honors it. Exit code 1 lists any video that was NOT locked.

  --cohort C    Every archived video of this cohort (e.g. CNT01).
  --videos LIST Comma-separated video ids.
  --label NAME  Required label naming the lock (e.g. "PAPER_2026").
  --list        Show what is crystallized, by label, and lock records
                set from another machine.
```

Run it on the **processing server**, the machine that files videos and re-runs
them when they go out of date. Locking a video does two things, in this order:

1. it writes a **lock record**, `<video>_crystallized.json`, into the folder the
   video is filed in (`Analyzed/<project>/<cohort>/`), beside its results. This
   record is the lock every machine honors: no machine's version scan marks the
   video for a re-run, a re-run of it is never started, nothing files over its
   results, and nothing moves it into a review queue or to a new pose. It is
   written in one step (a temporary dot-name, then a rename), and no folder is
   created for it;
2. it sets this machine's database row to `crystallized`.

A video whose filed results are not in that folder, or whose record cannot be
written, is NOT locked: the command lists it under "NOT locked" with the reason
and exits with code 1. A video named with `--videos` that has no row in this
machine's database still gets its record.

On a GPU PC that only poses, the command refuses (exit code 1, "Publication
locks are set and lifted on the processing server ... Nothing was changed"). A
GPU PC with `watcher.also_process` on (a lab with no processing server) may
lock, with a note. `--list` works on any machine that has a watcher database (without one it
prints "ERROR: Watcher database not found." and exits with code 1) and also lists lock records
that have no locked row on this machine (set from another machine). The
Pipeline Dashboard's Publication Lock buttons follow the same rules and show
the videos that were not locked.

### `mousereach-uncrystallize`

```
usage: mousereach-uncrystallize (--label NAME | --videos "v1,v2")

Unlock crystallized videos so reprocessing can touch them again.

  --label NAME   Unlock every video crystallized under this label.
  --videos LIST  Comma-separated video ids.
```

Unlocking removes the lock record beside the filed results first, then puts
this machine's row back to `archived`. With `--label`, the videos are those
whose row or whose lock record carries that label (a record set from another
machine is found by listing the filed tree). A record that cannot be removed
leaves the video locked: the command lists it under "STILL LOCKED" and exits
with code 1.

Refuses with `ERROR: Watcher database not found at <path>` (exit code 1) when
this machine's watcher database is missing, instead of creating an empty one
and reporting "Uncrystallized 0 videos". Like `mousereach-crystallize`, it runs
on the processing server only (or on a GPU PC with `also_process` on, with a
note); elsewhere it refuses and changes nothing.

## Backup watcher

### `mousereach-backup`

```
usage: mousereach-backup [--once] [--dry-run] [--verbose]

Backup watcher: copies pipeline data to the backup NAS via robocopy, add-only: nothing on the backup is ever removed.
Claim folders and half-written files are not copied.

  --once      One sync cycle, then exit (default: run as a daemon).
  --dry-run   Show what would be synced without copying.
  --verbose   Debug-level logging.
```

## Archive migration - One-time Sort/ -> project/cohort restructure

### `mousereach-migrate-archive`

```
usage: mousereach-migrate-archive [-h] [--dry-run | --execute]
                                  [--nas-root PATH]

One-time migration from Sort/ to project/cohort archive structure.

Old structure:
  Analyzed/Sort/CNT/             (all CNT videos flat)
  Analyzed/Sort/Multi-Animal/    (collage MKVs)

New structure:
  Analyzed/<project folder>/<cohort folder>/
  Analyzed/<project folder>/<cohort folder>/Multi-Animal/
  ...

options:
  -h, --help       show this help message and exit
  --dry-run        Show what would happen without moving files (default)
  --execute        Actually move files and update watcher.db
  --nas-root PATH  Override NAS root path (default: from config)

Examples:
  mousereach-migrate-archive              # Dry run - show plan
  mousereach-migrate-archive --execute    # Actually move files
  mousereach-migrate-archive --nas-root <nas_root>
```

## ASPA reprocessing tools

### `mousereach-aspa-import`

```
usage: mousereach-aspa-import [-h] (--cohort COHORT | --all) [--db-path PATH]
                              [--dry-run]

Import old ASPA Post-Processing xlsx files into ASPA.db.

options:
  -h, --help       show this help message and exit
  --cohort COHORT  Import single cohort (e.g. H)
  --all            Import all cohorts found under Analyzed/
  --db-path PATH   Override ASPA.db path (default: ASPA_DB_PATH env or
                   <configured NAS root>/ASPA.db)
  --dry-run        Parse xlsx files but do not write to database
```

### `mousereach-aspa-feed`

```
usage: mousereach-aspa-feed [-h] [--cohort COHORT | --all] [--subjects LIST]
                            [--subjects-file PATH] [--dry-run]
                            [--batch-size N] [--sessions-file PATH]
                            [--source PATH] [--dest PATH]

Bring in ASPA sessions whose recording is lost: rebuild the recording from
ASPA's own single-animal cuts and write it into the recording intake, renamed
into pipeline form. Only reads the archive.

Since 2026-10-23 it never feeds cuts into the singles intake: the input to
MouseReach is the recording, and a fed cut has no link to its recording. A cut
whose recording survives in the archive is skipped with that reason (it comes in
through the recording import). For the rest, the recording is rebuilt from the
cuts that came out of it, and those are found by length: every cut of one
recording is exactly as long as the recording, to the frame, so the lost cuts of
one day and tray with the same frame count (and frame rate) are one recording.
The animals sit in the order of a recorded group (same tray kind, nearest day)
that holds all of them, or in id order when the archive has no such group; the
output line and the rebuild's record say which. A position no cut fills is
empty, so no video is ever made of an animal that has no cut.

Named and left for a person, never guessed:
* cuts as long as a recording that survives that day and tray (within 5
  frames): they came out of that recording, whose name does not list them -- a
  seat named as empty, or under another animal's id. Which animal sat where is
  an identity question; a rebuild would enter the animal a second time;
* cuts as long as another cut of that day whose recording survives: they came
  out of that same recording. (A recording trimmed in time after it was cut --
  or kept untrimmed when the cuts were made from a trimmed copy -- is no longer
  as long as its cuts, but its cuts are still as long as each other.);
* cuts shorter than a minute (no session fits in that);
* more than eight cuts of one length on one day (more than one recording that
  long), a cut whose length cannot be read, a surviving recording that day whose
  length cannot be read;
* a name that is not a session, or whose date is not a real day.

A session the pipeline already has (in any stage, or analysed) is never made a
second time: its seat is left empty in the rebuilt recording, and a recording
whose sessions it has all is not rebuilt.

A cut whose recording survives under a slightly wrong name (see
`mousereach-aspa-import-collages`) is not lost: the import copies the original
in. See `mousereach-rebuild-recording` for what a rebuild checks and records.

Until 2026-10-23 the groups were copied from the nearest recorded day. Groups
change from day to day, so that stitched cuts that were never simultaneous
(refused, as they did not line up) and once left an animal alone in a recording
it had shared.

options:
  -h, --help            show this help message and exit
  --cohort COHORT       Feed single cohort (e.g. H)
  --all                 Feed every cohort found in the source
  --subjects LIST       Feed only these animals, e.g. 'A01,A02,A07'. Either
                        the lab's own ids or the encoded ids; both work.
                        Without this, every animal in the chosen cohorts is
                        fed.
  --subjects-file PATH  Same, read from a file: commas, spaces or one per
                        line, '#' starts a comment. Use this for a list worth
                        keeping -- and keep it with your own records, not in
                        this repository.
  --dry-run             Check and show what would be rebuilt; write nothing
  --batch-size N        Maximum number of recordings to rebuild per run (default: 50)
  --sessions-file PATH  Feed only these sessions, one
                        {date}_{animal}_{tray}{position} per line (lab or
                        pipeline naming); every listed session not found is
                        named. Searches every cohort unless --cohort is given.
  --source PATH         Folder holding {cohort}/Single_Animal (default: the
                        NAS root's Archive/historical/ASPA).
  --dest PATH, --queue-dir PATH
                        Where rebuilt recordings go (default: the recording
                        intake, Unanalyzed/Multi-Animal).
```

### `mousereach-aspa-name-audit`

```
usage: mousereach-aspa-name-audit [-h] [--cohorts COHORTS] [--source SOURCE]
                                  [--no-record]

Check the ASPA archive's recording names against its own cuts, and write the
record of recordings whose seats the cuts name differently. Reads only.

options:
  --cohorts COHORTS  Comma-separated cohort folders (default: the in-scope ones)
  --source SOURCE    Archive root (default: the NAS root's Archive/historical/ASPA)
  --no-record        Print only; do not write the record
```

WHY: ASPA's archive names every animal twice -- in the recording's name and in
its own cut of each seat -- and the two were typed separately. Where they
disagree, the pipeline (which trusts the recording's name) files one animal's
video under another animal's id.

HOW: every cut of a recording is as long as the recording, to the frame. A cut
as long as a recording that names its animal is taken as coming from it. For
any other cut, the recordings it could have come out of that day and tray -- one
as long as it (within 5 frames), or, when the surviving recording was trimmed
after it was cut, one naming another cut exactly as long -- are checked by the
PICTURE: a few frames of the cut against each of the recording's eight seats
(unshifted, and shifted by the recording's extra length). Length alone is never
taken as evidence -- two recordings of one day can be within a few frames of
each other by chance. A cut the picture puts in a seat the recording names for a different
animal (or as empty) makes the recording CONTESTED; the record says which seat
and both names. Headers are read for every cut and recording, pictures only for
the cuts in doubt, so a whole archive takes a while (a fraction of a second per
file).

WHAT IT WRITES: `<nas_root>/pipeline_records/archive_name_conflicts.json` --
each contested recording, the pipeline name(s) the import gives it, and the
cuts that disagree with it. Rerun the command to refresh it; never edit it by
hand. A program that exports the pipeline's results can read it to leave every
video of a contested recording out of its exports until the name is resolved.

WHAT IT DOES NOT SEE: a cut as long as a recording that names its animal is
taken on its name, with no picture compared -- so two names swapped WITHIN such
a recording are not seen. A swap shows only when the cut is in doubt by length.

WHAT IT DOES NOT DO: rename anything. Which name is right is for a person to
confirm (the lab's own score sheet is good evidence: which animals were scored
that day). `mousereach-aspa-import-collages` will not copy a contested recording
in; one already in the pipeline is for a person to hold or release.

### `mousereach-rebuild-recording`

```
usage: mousereach-rebuild-recording --name NAME --singles-dir DIR
                                    [--singles-dir DIR ...] [--as NAME]
                                    [--reason TEXT] [--dest DIR] [--apply]
```

Rebuild a multi-animal recording that exists nowhere from its single-animal
cuts, and write it into the recording intake, where it is processed like any
other recording. Use it only when the recording itself is lost; never feed
singles into the singles intake instead.

* `--name` is the recording as its singles are named; each non-empty position's
  single is `<date>_<id>_<tray><n>.mp4` in one of the `--singles-dir` folders.
  `--as` is the name to write when the pipeline's naming differs (same positions).
* It refuses singles that do not line up in time (different frame counts or
  rates: not one cut of one recording), singles that are not 480x540 (not cut
  from this grid), a missing single, and an output that already exists (in the
  intake or among filed recordings).
* Each single goes back in its grid cell (1920x1080, 4x2 cells of 480x540, the
  cut's own layout), black for an empty position, encoded at CRF 10. The file
  says it is rebuilt (container comment), and a record naming every single, the
  frame count and the reason goes to
  `<nas_root>/pipeline_records/rebuilt_recordings/<name>.json`. A rebuilt
  recording is never an original.
* Without `--apply` it only checks and reports.

### `mousereach-aspa-sync`

```
usage: mousereach-aspa-sync [-h] (--cohort COHORT | --all) [--db-path PATH]
                            [--dry-run]

Sync mousereach reprocessing results into ASPA.db. Each video's rows come from
its _features.json (its reaches and outcomes with every person's answer
applied); a video without a features file is not synced and is named.

options:
  -h, --help       show this help message and exit
  --cohort COHORT  Sync single cohort (e.g. H)
  --all            Sync all cohorts found under Analyzed/ASPA/
  --db-path PATH   Override ASPA.db path
  --dry-run        Parse results but do not write to database
```

### `mousereach-aspa-compare`

```
usage: mousereach-aspa-compare [-h] [--cohort COHORT] [--output FILE]
                               [--db-path PATH] [--min-overlap RATIO]

Compare old ASPA vs new mousereach results from ASPA.db.

options:
  -h, --help           show this help message and exit
  --cohort COHORT      Restrict comparison to one cohort (default: all
                       cohorts)
  --output FILE        Output CSV path (default: comparison.csv)
  --db-path PATH       Override ASPA.db path
  --min-overlap RATIO  Minimum frame overlap ratio to count as a match
                       (default: 0.3)
```

### `mousereach-session-coverage`

```
usage: mousereach-session-coverage [-h] --sessions-file SESSIONS_FILE
                                   [--out OUT]

Where each session of a list is in the pipeline, from shared storage only.
Read-only.

options:
  -h, --help            show this help message and exit
  --sessions-file SESSIONS_FILE
                        One {date}_{animal}_{tray}{position} per line (lab or
                        pipeline naming), '#' comments allowed.
  --out OUT             Write the result as JSON here (default: beside the
                        list, <list>.coverage.json).
```

### `mousereach-legacy-inventory`

```
usage: mousereach-legacy-inventory [-h] --from OLD_ROOT [--bring-in]
                                   [--limit LIMIT] [--label LABEL]

List every video on an old storage root, say whether the pipeline has it, and
(with --bring-in) copy what is missing into the stage folder that picks it up.
The old storage is only read.

options:
  -h, --help       show this help message and exit
  --from OLD_ROOT  The old storage root to inventory (only read).
  --bring-in       Copy every 'only here' pipeline video to its stage folder,
                   verified. Without it, only the report is written.
  --limit LIMIT    With --bring-in: copy at most this many files this run.
  --label LABEL    Name for the report files (default: from the old root's
                   name).
```

Since 2026-10-23 it brings in RECORDINGS only, into the intake
(Unanalyzed/Multi-Animal), whatever the tray. Cut (single-animal) videos are
never brought in: the pipeline's own cut is what records which recording and
seat each single came from. A cut video whose recording comes in (or is already
on the pipeline root) is reported "its recording comes in" and left; one with no
recording on either storage is reported for a person -- rebuild its recording
from its cuts with `mousereach-rebuild-recording`, and the rebuilt recording
comes in like any other.


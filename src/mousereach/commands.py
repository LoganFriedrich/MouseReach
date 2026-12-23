"""The command list printed by ``mousereach --help``.

WHY this module: the list used to be typed into the launcher's docstring and
went out of date as commands were added and retired. Now the help asks the
installed package which commands it registers (its ``console_scripts`` entry
points, the ``[project.scripts]`` table of pyproject.toml) and prints each
under its group with the one line in COMMANDS below. A command that is
registered but missing from COMMANDS is still printed, under "Other", with its
name only; tests/test_help_lists_every_command.py fails until it gets a line,
and also fails when COMMANDS names a command that is not registered.

Nothing here imports a command's own module: the help must stay fast, and
reading entry points reads only the installed package's metadata.

ASCII only: the help is printed to Windows consoles (cp1252).
"""
from __future__ import annotations

import textwrap
from typing import Dict, Iterable, List, Optional, Tuple

# Group headings, in the order the help prints them. They follow the sections
# of [project.scripts] in pyproject.toml; "Other" is for a registered command
# with no line below, "Retired" for commands kept only to say what replaced them.
GROUPS: Tuple[str, ...] = (
    "Main window",
    "Setup",
    "Pipeline index",
    "Video prep (step 0)",
    "Pose / DLC (step 1)",
    "Segmentation (step 2)",
    "Reaches (step 3)",
    "Outcomes (step 4)",
    "Reach assignment (step 4b)",
    "Review",
    "Kinematics (step 5)",
    "Export and results (step 6)",
    "Watcher and pipeline runs",
    "Filing",
    "Versions and checks",
    "Evaluation and performance",
    "Analysis database",
    "ASPA and old recordings",
    "One-time migrations",
    "Other",
    "Retired",
)

# command -> (group, one plain line saying what it does). Each line was
# written from the command's own code (its argparse description and the
# function it runs). Keep it to one line.
COMMANDS: Dict[str, Tuple[str, str]] = {
    # Main window
    "mousereach": ("Main window",
                   "Open the MouseReach window (the tabs described above)"),

    # Setup
    "mousereach-setup": ("Setup",
                         "Set up this machine: where the pipeline folders are, saved in "
                         "~/.mousereach/config.json"),
    "mousereach-fix-powershell": ("Setup",
                                  "Let PowerShell run the conda activate scripts from a "
                                  "network drive (execution policy for this user)"),

    # Pipeline index
    "mousereach-index-rebuild": ("Pipeline index",
                                 "Rebuild the saved list of videos per pipeline folder"),
    "mousereach-index-status": ("Pipeline index",
                                "Show the saved list: videos per folder and how far each "
                                "got (read-only)"),
    "mousereach-index-refresh": ("Pipeline index",
                                 "Refresh chosen folders in the saved list"),

    # Video prep
    "mousereach-crop": ("Video prep (step 0)",
                        "Cut multi-animal recordings into single-animal videos"),
    "mousereach-check-box-alignment": ("Video prep (step 0)",
        "Check from a still that the eight cameras are zoomed and aimed alike, each in its own box"),
    "mousereach-fix-recording-size": ("Video prep (step 0)",
                                      "Bring shrunk recordings back to the right size"),
    "mousereach-crop-window": ("Video prep (step 0)",
                               "Crop Videos in a window of its own"),
    "mousereach-convert": ("Video prep (step 0)", "Convert MKV videos to MP4"),
    "mousereach-prep": ("Video prep (step 0)",
                        "Crop, then hand the cut videos to the pose step"),
    "mousereach-compress": ("Video prep (step 0)",
                            "Make smaller preview copies of videos for the review windows"),

    # Pose / DLC
    "mousereach-dlc-batch": ("Pose / DLC (step 1)", "Run DeepLabCut pose tracking on videos"),
    "mousereach-dlc-quality": ("Pose / DLC (step 1)", "Check the quality of DeepLabCut output"),
    "mousereach-dlc-window": ("Pose / DLC (step 1)", "DLC Analysis in a window of its own"),
    "mousereach-dlc-compare": ("Pose / DLC (step 1)",
                               "Compare two pose models side by side on one video (window)"),
    "mousereach-fpfn-review": ("Pose / DLC (step 1)",
                               "Step through a video's reach-detector hits, false alarms and "
                               "misses from a manifest file (window)"),

    # Segmentation
    "mousereach-segment": ("Segmentation (step 2)",
                           "Find the pellet boundaries in pose files and write "
                           "*_segments.json"),
    "mousereach-triage": ("Segmentation (step 2)",
                          "Mark segmentation results auto-approved or needs-review by "
                          "confidence"),
    "mousereach-advance": ("Segmentation (step 2)",
                           "Mark validated segmentation ready for reach detection"),
    "mousereach-segment-review": ("Segmentation (step 2)",
                                  "Boundary review window for one video; its save marks the "
                                  "cuts as a person's, as the fixer does"),

    # Reaches
    "mousereach-detect-reaches": ("Reaches (step 3)",
                                  "Detect reaches in pose files and write *_reaches.json"),
    "mousereach-triage-reaches": ("Reaches (step 3)",
                                  "Flag reach results with odd counts, lengths or tracking"),
    "mousereach-advance-reaches": ("Reaches (step 3)",
                                   "Mark validated reach results ready for outcome detection"),
    "mousereach-review-reaches": ("Reaches (step 3)",
                                  "Correct a reach file (--reaches FILE or --dir); saves into "
                                  "it and marks it validated (for by-hand runs)"),

    # Outcomes
    "mousereach-detect-outcomes": ("Outcomes (step 4)",
                                   "Classify pellet outcomes (retrieved, displaced, untouched) "
                                   "with the pipeline's own code"),
    "mousereach-triage-outcomes": ("Outcomes (step 4)",
                                   "Flag low-confidence outcome calls for review"),
    "mousereach-advance-outcomes": ("Outcomes (step 4)",
                                    "Mark validated outcome results ready for export"),
    "mousereach-review-pellet-outcomes": ("Outcomes (step 4)",
                                          "Correct an outcome file (--outcomes FILE or "
                                          "--dir); saves into it and marks it validated "
                                          "(for by-hand runs)"),
    "mousereach-resolve-triage-from-gt": ("Outcomes (step 4)",
                                          "Answer flagged pellets from ground-truth files "
                                          "where they already hold the answer"),

    # Reach assignment
    "mousereach-assign-reaches": ("Reach assignment (step 4b)",
                                  "Name the causal reach and label every reach by joining "
                                  "outcomes onto reaches (the pipeline's own code)"),

    # Review
    "mousereach-review-tool": ("Review",
                               "Triage review window: answer the pellets the pipeline could "
                               "not decide"),
    "mousereach-phone-triage": ("Review",
                                "Phone-shaped triage window, for use from a phone over "
                                "Remote Desktop"),
    "mousereach-phone-reseg": ("Review",
                               "Phone-shaped re-segmentation window: set a video's "
                               "boundaries from a phone over Remote Desktop"),
    "mousereach-fix-segmentation": ("Review",
                                    "Re-segmentation window: set or confirm a video's "
                                    "segment cuts"),
    "mousereach-save-from-table": ("Review",
                                   "Save segment cuts or triage answers for many videos "
                                   "from a CSV table, as the review windows save them"),
    "mousereach-review-release": ("Review",
                                  "List the re-segmentation queue by how finished each video "
                                  "is; --clear releases the finished ones"),
    "mousereach-route-to-queue": ("Review",
                                  "Put a filed video into a review queue with a reason"),
    "mousereach-gt": ("Review", "Ground-truth tool: mark boundaries, reaches and outcomes "
                                "by hand (window)"),
    "mousereach-unified-review": ("Review", "The ground-truth tool under its older name "
                                            "(same as mousereach-gt)"),
    "mousereach-migrate-gt": ("Review",
                              "Combine old separate ground-truth files into the unified "
                              "format"),

    # Kinematics
    "mousereach-grasp-analyze": ("Kinematics (step 5)",
                                 "Compute reach kinematics linked to outcomes and write "
                                 "*_features.json"),
    "mousereach-grasp-triage": ("Kinematics (step 5)",
                                "Print reach count, mean extent and outcomes of each "
                                "features file in a folder"),
    "mousereach-grasp-review": ("Kinematics (step 5)",
                                "Print a text summary of one video's features file"),
    "mousereach-view-features": ("Kinematics (step 5)",
                                 "Feature viewer: play a video with its reach trajectories "
                                 "(window)"),
    "mousereach-reach-export": ("Kinematics (step 5)",
                                "Write every reach in the local Processing folder to "
                                "reach_kinematics.csv"),
    "mousereach-real-kinematics": ("Kinematics (step 5)",
                                   "Compute kinematics from the pose for every features "
                                   "file in Processing (real_kinematics.csv)"),

    # Export and results
    "mousereach-results": ("Export and results (step 6)",
                           "Export the filed results by reach, pellet, session, day or "
                           "animal (as the Export tab does)"),
    "mousereach-export": ("Export and results (step 6)",
                          "One row per pellet to Excel or CSV, from each video's "
                          "features file"),
    "mousereach-summary": ("Export and results (step 6)",
                           "Summary statistics from each video's features file"),
    "mousereach-quick-summary": ("Export and results (step 6)",
                                 "Filed results per session plus totals (runs "
                                 "mousereach-results --level session)"),

    # Watcher and pipeline runs
    "mousereach-watch": ("Watcher and pipeline runs", "Start the automatic pipeline watcher"),
    "mousereach-watch-status": ("Watcher and pipeline runs",
                                "Show where the videos are in the pipeline"),
    "mousereach-watch-info": ("Watcher and pipeline runs",
                              "Show drives, configured paths and whether the watcher is "
                              "ready"),
    "mousereach-watch-toggle": ("Watcher and pipeline runs",
                                "Pause or resume the watcher by hand, or show why it is "
                                "paused"),
    "mousereach-watch-recorders": ("Watcher and pipeline runs",
                                   "Show or change which recording programs pause this "
                                   "machine's watcher"),
    "mousereach-watch-reprocess": ("Watcher and pipeline runs",
                                   "Reset failed videos so the watcher runs them again"),
    "mousereach-watch-quarantine": ("Watcher and pipeline runs",
                                    "List quarantined files, release one to an intake, or "
                                    "purge"),
    "mousereach-watch-unresolvable": ("Watcher and pipeline runs",
                                      "List, sweep or retry videos this machine has no "
                                      "file for"),
    "mousereach-watch-prioritize": ("Watcher and pipeline runs",
                                    "Set, show or clear the animal the watcher does first"),
    "mousereach-watch-process-animal": ("Watcher and pipeline runs",
                                        "Queue every video of one animal for the watcher"),
    "mousereach-run-videos": ("Watcher and pipeline runs",
                              "Run chosen videos now through the watcher's own steps (as "
                              "'Run chosen videos...' does)"),
    "mousereach-rerun-from-segmentation": ("Watcher and pipeline runs",
                                           "Run triage-queue videos again from the "
                                           "segmentation step, or through the added "
                                           "outcome and reach steps only"),
    "mousereach-convert-checker-answers": ("Review",
                                           "Turn checker answers written the old way into triage answers "
                                           "decided by the checkers"),
    "mousereach-repose-videos": ("Watcher and pipeline runs",
                                 "Send named videos back to a GPU machine for a new pose"),
    "mousereach-send-recordings": ("Watcher and pipeline runs",
                                   "Send named recordings from this recording PC to the "
                                   "shared intake"),
    "mousereach-recording-issue": ("Watcher and pipeline runs",
                                   "Set a failed recording aside so nothing tries to cut it"),
    "mousereach-census": ("Watcher and pipeline runs",
                          "Pipeline census: workload per stage, pace and completion "
                          "estimate"),
    "mousereach-backup": ("Watcher and pipeline runs",
                          "Copy pipeline data to the backup storage, add-only (--once for "
                          "one pass)"),

    # Filing
    "mousereach-archive": ("Filing",
                           "File a finished video into its Analyzed folder by hand"),

    # Versions and checks
    "mousereach-version-check": ("Versions and checks",
                                 "Find filed videos processed with older step versions"),
    "mousereach-version-index-build": ("Versions and checks",
                                       "Build or rebuild the per-video version index the "
                                       "dashboard reads"),
    "mousereach-version-index-status": ("Versions and checks",
                                        "Show what the per-video version index holds"),
    "mousereach-dashboard-recount": ("Versions and checks",
                                     "Count where the videos are and save the count the "
                                     "dashboard opens with (no window)"),
    "mousereach-backfill-manifest-versions": ("Versions and checks",
                                              "Fill in step versions a processing manifest "
                                              "never recorded"),
    "mousereach-backfill-kinematic-versions": ("Versions and checks",
                                               "Write the kinematics version from each "
                                               "features file into its manifest"),
    "mousereach-crystallize": ("Versions and checks",
                               "Lock filed videos against reprocessing (e.g. for a paper)"),
    "mousereach-uncrystallize": ("Versions and checks",
                                 "Unlock crystallized videos"),
    "mousereach-reconcile": ("Versions and checks",
                             "Check every single-animal video against the definition of "
                             "done (read-only)"),
    "mousereach-field-audit": ("Versions and checks",
                               "Follow every field from its step into the database and "
                               "report the ones that vanish"),
    "mousereach-doc-check": ("Versions and checks",
                             "Report documents that no longer match the code they describe"),

    # Evaluation and performance
    "mousereach-eval": ("Evaluation and performance",
                        "Evaluate segmentation, reaches or outcomes against ground truth"),
    "mousereach-eval-direct": ("Evaluation and performance",
                               "Quick check of ground-truth files against algorithm output"),
    "mousereach-algo-vs-human": ("Evaluation and performance",
                                 "Compare algorithm boundaries, outcomes and interaction "
                                 "frames with ground truth"),
    "mousereach-update-algo-ref": ("Evaluation and performance",
                                   "Rewrite the performance section of "
                                   "ALGORITHM_REFERENCE.md from current results"),
    "mousereach-perf": ("Evaluation and performance", "Show the logged algorithm performance"),
    "mousereach-perf-eval": ("Evaluation and performance",
                             "Evaluate in batch against ground-truth files"),
    "mousereach-perf-report": ("Evaluation and performance",
                               "Write a report from the performance data"),
    "mousereach-docs": ("Evaluation and performance",
                        "Extract the algorithm documentation from the source code"),

    # Analysis database
    "mousereach-build-database": ("Analysis database",
                                  "Build one table of every reach with all its metadata"),
    "mousereach-build-explorer": ("Analysis database",
                                  "Build the explorer database of precomputed statistics"),
    "mousereach-explore": ("Analysis database", "Query the explorer database"),
    "mousereach-sync": ("Analysis database",
                        "Copy every features file into the central database once"),
    "mousereach-sync-watch": ("Analysis database",
                              "Keep copying new features files into the central database"),
    "mousereach-sync-status": ("Analysis database", "Show the database copy's status"),

    # ASPA and old recordings
    "mousereach-aspa-import-collages": ("ASPA and old recordings",
                                        "Copy ASPA collages from the historical archive "
                                        "into the intake, renamed (dry run by default)"),
    "mousereach-aspa-feed": ("ASPA and old recordings",
                             "Rebuild lost ASPA recordings from their single-animal cuts "
                             "into the intake"),
    "mousereach-aspa-name-audit": ("ASPA and old recordings",
                                   "Check ASPA recording names against the archive's own "
                                   "cuts (read-only)"),
    "mousereach-rebuild-recording": ("ASPA and old recordings",
                                     "Rebuild one lost multi-animal recording from its "
                                     "singles"),
    "mousereach-aspa-import": ("ASPA and old recordings",
                               "Import old ASPA Post-Processing spreadsheets into ASPA.db"),
    "mousereach-aspa-sync": ("ASPA and old recordings",
                             "Copy reprocessed ASPA results into ASPA.db"),
    "mousereach-aspa-compare": ("ASPA and old recordings",
                                "Compare old ASPA results with MouseReach's in ASPA.db"),
    "mousereach-session-coverage": ("ASPA and old recordings",
                                    "Where each session of a list is in the pipeline "
                                    "(read-only)"),
    "mousereach-legacy-inventory": ("ASPA and old recordings",
                                    "List videos on an old storage root; --bring-in copies "
                                    "what is missing"),

    # One-time migrations
    "mousereach-migrate": ("One-time migrations",
                           "Move an old multi-folder pipeline to the single Processing "
                           "folder"),
    "mousereach-migrate-archive": ("One-time migrations",
                                   "Move Analyzed/Sort into project and cohort folders"),

    # Retired: kept so old shortcuts and scripts get a message
    "mousereach-review": ("Retired", "Old name: use mousereach-segment-review"),
    "mousereach-review-outcomes": ("Retired", "Old name: use mousereach-review-pellet-outcomes"),
    "mousereach-triage-clearing": ("Retired", "Use mousereach-review-tool (prints that and "
                                              "stops)"),
    "mousereach-review-legacy": ("Retired", "Old whole-video review tool: prints where each "
                                            "kind of correction is saved now"),
    "mousereach-reject-tray": ("Retired", "Moves nothing: Easy and Flat videos are processed "
                                          "by the watcher (last)"),
    "mousereach-features-csv": ("Retired", "Use mousereach-results --level reach (it runs "
                                           "that)"),
    "mousereach-label-mismatch": ("Retired", "The label-mismatch hold is retired; --list and "
                                             "--decisions show what was recorded"),
}

DISTRIBUTION = "mousereach"


def registered_commands() -> Optional[List[str]]:
    """The console commands the installed mousereach package registers, sorted;
    None when the package's metadata cannot be found (run from a source tree
    that was never installed)."""
    try:
        from importlib.metadata import PackageNotFoundError, distribution
    except ImportError:              # Python older than 3.8
        return None
    try:
        dist = distribution(DISTRIBUTION)
    except PackageNotFoundError:
        return None
    return sorted({ep.name for ep in dist.entry_points if ep.group == "console_scripts"})


def command_list_text(registered: Optional[Iterable[str]] = None, width: int = 36,
                      line_width: int = 79) -> str:
    """The COMMANDS section of the help: every registered command under its
    group, with its line. ``registered`` defaults to registered_commands();
    when the package metadata cannot be read, the table itself is listed and
    the text says so."""
    note = ""
    if registered is None:
        registered = registered_commands()
    if registered is None:
        registered = sorted(COMMANDS)
        note = ("(The installed package could not be read, so this is the list "
                "the source knows.)\n")
    by_group: Dict[str, List[str]] = {g: [] for g in GROUPS}
    for name in registered:
        group = COMMANDS.get(name, ("Other", ""))[0]
        by_group.setdefault(group, []).append(name)
    lines = ["COMMANDS", "--------",
             "Every command this installation provides. Each has its own --help.",
             ""]
    if note:
        lines.insert(3, note.rstrip())
    for group in list(GROUPS) + [g for g in by_group if g not in GROUPS]:
        names = by_group.get(group) or []
        if not names:
            continue
        lines.append(group + ":")
        # Keep the table's order inside a group; unknown names last, sorted.
        order = {n: i for i, n in enumerate(COMMANDS)}
        for name in sorted(names, key=lambda n: (order.get(n, len(order)), n)):
            desc = COMMANDS.get(name, ("", ""))[1]
            if not desc:
                lines.append("  " + name)
                continue
            text = textwrap.wrap(desc, max(20, line_width - width), break_on_hyphens=False)
            if len(name) + 3 <= width:
                lines.append("  " + name.ljust(width - 2) + text[0])
                text = text[1:]
            else:
                lines.append("  " + name)
            lines.extend(" " * width + t for t in text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"

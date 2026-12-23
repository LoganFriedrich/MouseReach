"""
MouseReach Pipeline Dashboard Widget
================================

Overview of all files in the pipeline with their status, versions, and locations.

Shows:
- Each file and where it is in the processing pipeline
- Version numbers of analysis used
- Timestamps for each stage
- Whether ground truth files exist
- Overall status (succeeded, warning, failed)

Performance Note:
Uses PipelineIndex for fast startup. If index is stale, run: mousereach-index-rebuild
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QScrollArea,
    QGroupBox, QProgressBar, QTabWidget, QTextEdit,
    QCheckBox, QDialog, QDialogButtonBox, QAbstractItemView,
    QLineEdit, QInputDialog, QMessageBox, QGridLayout, QToolButton, QSizePolicy
)
# WrapLabel and FitCombo stand in for QLabel and QComboBox so this panel's text wraps
# and its drop-downs do not widen it (ui/panel_fit.py).
from mousereach.ui.panel_fit import WrapLabel as QLabel, FitCombo as QComboBox
from mousereach.ui.panel_fit import short_note
from qtpy.QtCore import Qt, QTimer, QObject, Signal
from qtpy.QtGui import QColor, QBrush


class _WrapGrid(QGridLayout):
    """A row of buttons that WRAPS instead of forcing the panel wider.

    Ten buttons in one horizontal row gave this widget a minimum width equal
    to the sum of ten labels. Every tool is tabbed into a single dock, and a
    tabbed stack is as wide as its widest page -- so this one row set the
    width of every other tab too, and left a sliver for the video. addWidget
    keeps the call shape the row already used, so the buttons themselves are
    unchanged.
    """

    def __init__(self, columns: int = 3, parent=None):
        super().__init__(parent)
        self._columns = max(1, int(columns))
        self._placed = 0

    def addWidget(self, widget, *args, **kwargs):
        if args or kwargs:                    # an explicit row/column call
            return super().addWidget(widget, *args, **kwargs)
        row, col = divmod(self._placed, self._columns)
        self._placed += 1
        return super().addWidget(widget, row, col)


# The two closed sections' titles. Messages elsewhere tell a person to press
# "Re-run video", "Restart processor", "Reprocess outdated", to open the
# "Stopped: needs a person" tab or to read the red "Needs your attention"
# panel on the dashboard: those names stay verbatim, and these titles say where
# they now are.
PROBLEMS_TITLE = "Needs your attention: problems and videos waiting for a person"
DETAILS_TITLE = ("Every video: Re-run video, Stopped: needs a person, statistics, "
                 "publication lock")


def problems_title(count=None) -> str:
    """The attention section's title: with the number of things that need a
    person when it is above 0 ("Needs your attention (3): ..."), without any
    number when it is 0 or not known."""
    if count:
        return PROBLEMS_TITLE.replace("Needs your attention",
                                      "Needs your attention (%d)" % count, 1)
    return PROBLEMS_TITLE


def _show_attention_count(dashboard, count) -> None:
    """Put the number of things that need a person in the attention section's
    title (red while it is above 0). A stand-in without the section is left
    alone."""
    section = getattr(dashboard, "problems_section", None)
    if section is not None:
        section.set_title(problems_title(count), marked=bool(count))


class _LazySection(QWidget):
    """A titled section that stays closed -- and EMPTY -- until a person opens it.

    The content is not built, and nothing in it is read, until the first time
    the title is clicked: ``builder()`` makes the content then, and
    ``on_first_open()`` fills it. Closing and opening again only hides and
    shows what is already there. This is how the dashboard keeps the per-video
    table and the problem lists out of the way of its summary: opening the tab
    does none of their work.
    """

    _STYLE = "QToolButton { border: none; font-weight: bold; }"
    _STYLE_MARKED = "QToolButton { border: none; font-weight: bold; color: #e5483b; }"

    def __init__(self, title: str, builder, on_first_open=None, on_toggled=None,
                 parent=None):
        super().__init__(parent)
        self._builder = builder
        self._on_first_open = on_first_open
        self._on_toggled = on_toggled
        self.built = False
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setChecked(False)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.RightArrow)
        self.marked = False
        self.toggle.setStyleSheet(self._STYLE)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # What follows the first colon of the title goes in a wrapped line under
        # the button: a button caption cannot wrap, and a long one made the
        # whole panel wider than the side panel (ui/panel_fit.py).
        self.note = QLabel("")
        self.note.setStyleSheet("color: #888; padding-left: 18px;")
        self._set_caption(title)
        self.content = QWidget()
        self.content.setVisible(False)
        self._content_layout = QVBoxLayout(self.content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        lay.addWidget(self.toggle)
        lay.addWidget(self.note)
        lay.addWidget(self.content, 1)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.toggle.toggled.connect(self._toggled)

    def _set_caption(self, title: str):
        """The button shows the words before the first colon; the rest of the
        title is the wrapped line under it. The whole title is the tooltip."""
        head, sep, tail = title.partition(": ")
        self.toggle.setText(head if sep else title)
        self.toggle.setToolTip(title)
        self.note.setText(tail)
        self.note.setVisible(bool(sep))

    def _toggled(self, on: bool):
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        if on and not self.built:
            self.built = True
            try:
                self._content_layout.addWidget(self._builder())
                if self._on_first_open is not None:
                    self._on_first_open()
            except Exception as e:          # a section must never take the tab down
                logger.exception("dashboard section failed to open")
                self._content_layout.addWidget(
                    QLabel("This part could not be opened: %s" % e))
        self.content.setVisible(on)
        # An open section takes the room; a closed one gives it back.
        self.setSizePolicy(QSizePolicy.Preferred,
                           QSizePolicy.Expanding if on else QSizePolicy.Fixed)
        if self._on_toggled is not None:
            self._on_toggled()

    def is_open(self) -> bool:
        return self.toggle.isChecked()

    def set_title(self, title: str, marked: bool = False):
        """Change the title (the content is untouched) and, when ``marked``,
        show it in red so it is seen while the section is closed."""
        self._set_caption(title)
        self.marked = bool(marked)
        self.toggle.setStyleSheet(self._STYLE_MARKED if marked else self._STYLE)


class _AttentionCountWorker(QObject):
    """Carries the attention count from its worker thread to the GUI."""
    done = Signal(object)


class _VersionCheckWorker(QObject):
    """Carries the 'version index built' signal from the worker thread to the GUI."""
    done = Signal()


class _BackfillWorker(QObject):
    """Carries the archive-backfill summary from the worker thread to the GUI."""
    done = Signal(dict)


# Which machines count the pipeline folders by themselves: defined with the
# count (dashboard/summary.py), because the scheduled count asks the same
# question without this window.
from mousereach.dashboard.summary import AUTO_COUNT_ROLES, auto_count_allowed  # noqa: E402


class _FolderScanWorker(QObject):
    """Carries folder-scan progress + completion from the worker thread to the GUI."""
    progress = Signal(str)
    done = Signal()
    failed = Signal(str)


# Plain-language labels for the raw watcher states (which mean nothing to a
# novice). Each: (label, tooltip, category) where category drives the text color.
STAGE_INFO = {
    "discovered":   ("New, not started",           "Just found -- no processing has started yet.", "wait"),
    "quarantined":  ("Held: bad name",             "Set aside -- the filename/file could not be read. Fix it in the Quarantine tab.", "bad"),
    "validated":    ("Ready to process",           "Filename checked -- waiting to be cropped, then DLC.", "wait"),
    "dlc_queued":   ("Waiting for DLC",            "Queued for DLC (DeepLabCut) on a GPU machine.", "wait"),
    "dlc_running":  ("DLC (running)",              "DLC (DeepLabCut) is running.", "busy"),
    "dlc_complete": ("DLC done, ready for MouseReach", "DLC finished -- ready for the MouseReach algorithms.", "wait"),
    "processing":   ("Running MouseReach algos",        "Running the MouseReach algorithms: segmentation, reach detection, outcomes, assignment, and kinematics.", "busy"),
    "processed":    ("MouseReach done, not archived",   "DLC + all 4 MouseReach algorithms + kinematics are done and saved to the database. Files are still in the working folder, not yet copied to the archive. (Human review, if any, is the Review column.)", "done"),
    "archiving":    ("Copying to archive",         "Copying the finished results to the archive.", "busy"),
    "archived":     ("Done (archived)",            "Fully finished -- results are analyzed and stored in the archive.", "done"),
    "outdated":     ("Out of date, reprocess",     "Was processed with older algorithm versions -- reprocess to bring it up to date.", "act"),
    "crystallized": ("Locked (published)",         "Locked against reprocessing (e.g. frozen for a publication).", "done"),
    "triage":       ("Waiting for triage review",  "Held out of the database -- a reviewer must answer a per-element question (Review Queues tab).", "act"),
    "deep_review":  ("Waiting for re-segmentation", "Held out -- segmentation failed or was escalated; needs its cuts fixed in the re-segmentation tools (Review Queues tab).", "act"),
    "failed":       ("Failed, needs a look",       "Processing errored out -- needs investigation. The 'Stopped: needs a person' tab shows why; Re-run there once the cause is fixed.", "bad"),
    "unresolvable": ("Stopped: no file here",      "This machine has no file for it -- usually another machine holds it, or a person set it aside on purpose. The 'Stopped: needs a person' tab shows the reason.", "act"),
    "unresolvable_decided": ("Decided: nothing to do", "A row for a video that does not exist or is filed under another name (a name typo, an empty camera position, a duplicate). A person decided it is settled; the reason says why. mousereach-watch-unresolvable --undecide takes the decision back.", "done"),
    "parked_repose_stopped": ("Stopped: re-pose unfinished", "Its bundle was taken out of its review queue for a new pose, but the re-pose run stopped part way. Run mousereach-repose-videos again for it.", "bad"),
    # Folder-scan stages (video's stage = which pipeline folder it sits in)
    "raw_collage":  ("Raw collage, needs cropping", "An 8-camera collage in the intake folder -- not yet cropped into single-mouse videos.", "wait"),
    "cropped":      ("Cropped, waiting for DLC",   "Cropped to a single-mouse video, waiting for DLC (DeepLabCut).", "wait"),
    "parked_for_repose": ("Parked, waiting for a new pose", "Taken out of its review queue to be posed again (mousereach-repose-videos); it sits in Processing/Repose_Queue/_parked/ until a GPU machine has posed it, then it is analyzed again.", "wait"),
    "set_aside_unusable": ("Decided: not usable", "A person decided this video cannot be used and set it aside for good, with the reason written down (mousereach-recording-issue --list shows it). Nothing is left to do.", "done"),
    "analyzed":     ("Final output (done)",         "Fully processed -- DLC + all 4 MouseReach algorithms + saved to mousedb. This is the final data output.", "done"),
}

_STAGE_CATEGORY_COLOR = {
    "act": QColor(230, 145, 0),    # orange -- needs a human
    "bad": QColor(211, 47, 47),    # red -- broken
    "busy": QColor(25, 118, 210),  # blue -- in progress
    "done": QColor(56, 142, 60),   # green -- finished
    "wait": None,                  # neutral
}


def stage_label(state: str):
    """(label, tooltip, category) for a raw watcher state, with a safe fallback."""
    return STAGE_INFO.get(state, (state, f"State: {state}", "wait"))


# Meaningful groupings for the overview 'Filter by stage' menu. Each maps a
# plain-language label to a set of raw states (None = show everything).
STAGE_FILTERS = [
    ("All videos", None),
    ("Needs attention", {"triage", "deep_review", "failed", "outdated", "quarantined",
                         "parked_repose_stopped"}),
    ("Not started (raw/cropped)", {"raw_collage", "cropped"}),
    ("In progress", {"validated", "dlc_queued", "dlc_running", "dlc_complete", "processing",
                     "archiving", "raw_collage", "cropped", "parked_for_repose"}),
    ("Done (final output)", {"processed", "archived", "crystallized", "analyzed"}),
    ("Needs triage review", {"triage"}),
    ("Needs re-segmentation", {"deep_review"}),
    ("Needs reprocessing (outdated)", {"outdated"}),
    # Matched by the folder stage OR the watcher row's state (watcher/stopped.py
    # merge_row_states): a failed video whose file sits in the working folder,
    # or in no scanned folder at all, is listed here too.
    ("Failed", {"failed"}),
    ("Stopped: no file on this machine", {"unresolvable", "parked_repose_stopped"}),
    ("Quarantined", {"quarantined"}),
    ("Decided: not usable", {"set_aside_unusable"}),
    ("Decided: nothing to do (no such video)", {"unresolvable_decided"}),
]
_STAGE_FILTER_MAP = dict(STAGE_FILTERS)

import napari
from napari.utils.notifications import show_info, show_error

from mousereach.config import Paths
from mousereach.dashboard import attention_count
from mousereach.dashboard import summary as summary_mod
from mousereach.ui.idle_guard import BusyThread


def _resolve_version_maps(video_ids):
    """``(current_versions, {video: status}, {video: dlc_scorer})`` for the table.

    Fast path: ONE query against the version index that the writers maintain
    (``create_processing_manifest`` pushes a row per video). No archive rglob, no
    per-video manifest reads.

    Fallback: if that index holds nothing -- it was never built, or is
    unreachable -- fall back to the old scan so the dashboard never regresses to
    showing nothing. An index that merely LAGS (a few videos processed by an
    older build) is not repaired here: repairing means scanning, which is the
    cost we are removing. Those videos read as "?" and
    ``mousereach-version-index-build`` fixes them; ``-status`` surfaces the count.
    """
    from mousereach.pipeline.versions import get_current_versions
    current = get_current_versions()

    try:
        from mousereach.pipeline.version_index import status_maps
        status_map, dlc_map = status_maps(current)
    except Exception:
        status_map, dlc_map = {}, {}

    if status_map or dlc_map:
        return current, status_map, dlc_map

    logger.info("version index empty/unavailable -- falling back to the manifest scan")
    from .version_currency import build_manifest_index, build_version_maps
    manifest_index = build_manifest_index([Paths.PROCESSING, Paths.ANALYZED_OUTPUT])
    status_map, dlc_map = build_version_maps(list(video_ids), manifest_index, current)
    return current, status_map, dlc_map


class IndexAdapter:
    """Adapts PipelineIndex to the format expected by PipelineDashboard.

    Provides fast index-based lookups instead of slow folder scanning.
    """

    def __init__(self):
        from mousereach.index import PipelineIndex
        self.index = PipelineIndex()
        self.processing_root = Paths.PROCESSING_ROOT
        self.files: Dict[str, Dict] = {}

    def scan(self) -> Dict[str, Dict]:
        """Load data from index (fast) instead of scanning folders (slow).

        Returns data in the same format as the old PipelineScanner.
        """
        self.files = {}

        if not self.processing_root.exists():
            return self.files

        # Load index (fast: single file read)
        self.index.load()

        # NOTE: Auto-refresh disabled - was causing multi-hour freezes on network drives
        # If index is stale, user can manually run: mousereach-index-rebuild
        # stale = self.index.check_stale_folders()
        # if stale:
        #     for folder in stale:
        #         self.index.refresh_folder(folder)

        # Convert index format to dashboard format
        for video_id, video_data in self.index.get_all_videos().items():
            current_stage = video_data.get("current_stage", "Unknown")
            metadata = video_data.get("metadata", {})
            files_by_stage = video_data.get("files", {})

            # Build locations list from files dict
            locations = []
            for stage, filenames in files_by_stage.items():
                # Find the .mp4 file path
                for fname in filenames:
                    if fname.endswith(".mp4"):
                        locations.append({
                            "stage": stage,
                            "path": str(self.processing_root / stage / fname)
                        })
                        break

            # Extract versions from metadata
            versions = {}
            if metadata.get("segmenter_version"):
                versions["segmenter"] = metadata["segmenter_version"]
            if metadata.get("reach_version"):
                versions["reach_detector"] = metadata["reach_version"]
            if metadata.get("outcomes_version"):
                versions["outcome_detector"] = metadata["outcomes_version"]

            # Individual validation statuses (v2.3+ architecture)
            seg_status = metadata.get("seg_validation", "pending")
            reach_status = metadata.get("reach_validation", "pending")
            outcome_status = metadata.get("outcome_validation", "pending")

            # Determine overall status from validation metadata
            status = "unknown"
            if outcome_status and outcome_status != "pending":
                status = outcome_status
            elif reach_status and reach_status != "pending":
                status = reach_status
            elif seg_status and seg_status != "pending":
                status = seg_status

            # Check if ready for archive (all three validated)
            archive_ready = (
                seg_status == "validated" and
                reach_status == "validated" and
                outcome_status == "validated"
            )

            # Check for ground truth files
            ground_truths = []
            for stage, filenames in files_by_stage.items():
                for fname in filenames:
                    if "ground_truth" in fname:
                        ground_truths.append(fname)

            # Build timestamps from mtimes
            timestamps = {}
            mtimes = video_data.get("mtimes", {})
            for key, mtime in mtimes.items():
                if isinstance(mtime, (int, float)):
                    timestamps[key] = datetime.fromtimestamp(mtime).isoformat()

            self.files[video_id] = {
                "locations": locations,
                "versions": versions,
                "timestamps": timestamps,
                "ground_truths": ground_truths,
                "status": status,
                "current_stage": current_stage,
                "metadata": metadata,
                # Individual validation statuses (v2.3+ architecture)
                "seg_status": seg_status,
                "reach_status": reach_status,
                "outcome_status": outcome_status,
                "archive_ready": archive_ready,
                # Tray type info (v2.3+ - for E/F detection)
                "tray_type": metadata.get("tray_type"),
                "tray_supported": metadata.get("tray_supported", True),
            }

        return self.files

    def get_file_summary(self, filename: str) -> str:
        """Get a human-readable summary of a file's status."""
        if filename not in self.files:
            return "Not found in pipeline"

        info = self.files[filename]
        lines = [f"File: {filename}"]

        # Current stage
        current_stage = info.get("current_stage", "Unknown")
        lines.append(f"Current Stage: {current_stage}")

        # Pipeline flow - show stages in order
        lines.append("\nPipeline Path:")
        if info["locations"]:
            for i, loc in enumerate(info["locations"], 1):
                stage = loc['stage']
                lines.append(f"  {i}. {stage}")
        else:
            lines.append("  (no locations)")

        # Metadata from index
        metadata = info.get("metadata", {})
        if metadata:
            lines.append("\nCached Metadata:")
            if metadata.get("seg_boundaries"):
                lines.append(f"  • Boundaries: {metadata['seg_boundaries']}")
            if metadata.get("seg_confidence"):
                lines.append(f"  • Seg Confidence: {metadata['seg_confidence']:.2f}")
            if metadata.get("reach_count"):
                lines.append(f"  • Reaches: {metadata['reach_count']}")
            if metadata.get("outcome_count"):
                lines.append(f"  • Outcomes: {metadata['outcome_count']}")

        # Versions
        if info["versions"]:
            lines.append("\nAnalysis Versions:")
            for name, version in info["versions"].items():
                lines.append(f"  • {name}: v{version}")
        else:
            lines.append("\nAnalysis Versions: None yet")

        # Ground truth
        if info["ground_truths"]:
            lines.append("\nGround Truth Files:")
            for gt in info["ground_truths"]:
                lines.append(f"  ✓ {gt}")
        else:
            lines.append("\nGround Truth: ⚠️ Not created yet")

        # Status
        status = info['status']
        status_emoji = "✓" if status == "validated" else "⏳" if status == "needs_review" else "⚡" if status == "auto_review" else "?"
        lines.append(f"\nCurrent Status: {status_emoji} {status}")

        return "\n".join(lines)

    def rebuild_index(self, progress_callback=None):
        """Rebuild the index from scratch."""
        from mousereach.index.scanner import rebuild_index
        return rebuild_index(self.index, progress_callback)


class WatcherAdapter:
    """Adapts the watcher SQLite DB to the dashboard format.

    Used when a ``watcher.db`` exists -- that is the AUTHORITATIVE pipeline state
    (the daemon updates it), so the dashboard shows each video's real position
    (including the new ``triage`` / ``deep_review`` human-review holds) instead of
    the folder-derived PipelineIndex. Exposes the same public surface as
    IndexAdapter so PipelineDashboard is source-agnostic.
    """

    # state -> health bucket used for the status-column coloring
    _VALIDATED = {"archived", "archiving", "processed", "crystallized"}
    _NEEDS_REVIEW = {"triage", "deep_review"}
    _FAILED = {"failed", "quarantined"}

    def __init__(self):
        self.processing_root = Paths.PROCESSING_ROOT
        # The database the watcher really writes (config db_path first), never
        # the default <processing_root>/watcher.db, which on a node with an
        # override is a decoy with stale or no rows.
        try:
            from mousereach.watcher.db_location import resolve_watcher_db_path
            self.db_path = resolve_watcher_db_path()
        except Exception:
            self.db_path = None
        self.files: Dict[str, Dict] = {}

    def scan(self) -> Dict[str, Dict]:
        self.files = {}
        # Gate on existence BEFORE constructing WatcherDB (constructing creates it).
        if not self.processing_root or not self.db_path or not self.db_path.exists():
            return self.files
        try:
            from mousereach.watcher.db import WatcherDB, VIDEO_TRANSITIONS
            db = WatcherDB(self.db_path)
            for state in VIDEO_TRANSITIONS.keys():   # read keys so new states appear automatically
                for row in db.get_videos_in_state(state):
                    vid = row.get("video_id")
                    if vid:
                        self.files[vid] = self._row_to_dashboard(dict(row))
        except Exception:
            pass  # fall back handled by caller / silent per _safe_refresh contract
        return self.files

    def _ensure_version_data(self, force: bool = False):
        """Cache the shipped versions + the (slow, archive-wide) manifest index so
        the Version column can judge each video. Built on demand (the 'Check
        versions' button) rather than on every refresh, since the archive rglob is
        slow over the NAS."""
        if force or not hasattr(self, "_current_versions"):
            try:
                # One query against the writer-maintained version index (scan only
                # as a fallback). Resolved HERE, on the worker thread, so the
                # table's per-row questions are dict lookups -- asking per row
                # re-read the manifest off the NAS and froze the GUI.
                (self._current_versions, self._version_status_map,
                 self._dlc_model_map) = _resolve_version_maps(self.files.keys())
            except Exception:
                self._current_versions = {}
                self._version_status_map = {}
                self._dlc_model_map = {}

    def version_status_for(self, video_id: str) -> str:
        """'current' / 'outdated' / 'unknown' -- 'unknown' until the version index
        is built (Check versions). O(1): resolved by _ensure_version_data."""
        return getattr(self, "_version_status_map", {}).get(video_id, "unknown")

    def dlc_model_for(self, video_id: str):
        """The DLC scorer/model from the video's manifest (None until the version
        index is built via Check versions). O(1): resolved by _ensure_version_data."""
        return getattr(self, "_dlc_model_map", {}).get(video_id)

    def _status_bucket(self, state: str) -> str:
        if state in self._VALIDATED:
            return "validated"
        if state in self._NEEDS_REVIEW:
            return "needs_review"
        if state in self._FAILED:
            return "failed"
        return "in_progress"

    def _row_to_dashboard(self, row: Dict) -> Dict:
        state = row.get("state", "unknown")
        timestamps = {}
        for col in ("discovered_at", "validated_at", "crop_completed_at",
                    "dlc_completed_at", "processing_completed_at", "archived_at",
                    # archived_at = filed NOW; previously_filed_at = the filing
                    # time of a video that has left the filed state since
                    # (watcher/filing_time.py).
                    "previously_filed_at", "updated_at"):
            v = row.get(col)
            if v:
                timestamps[col] = str(v)
        locations = []
        cp = row.get("current_path")
        if cp:
            locations.append({"stage": state, "path": str(cp)})
        tray_type = row.get("tray_type")
        seg_status, reach_status, outcome_status, versions, gts = self._hydrate(row.get("video_id"))
        return {
            "locations": locations,
            "versions": versions,
            "timestamps": timestamps,
            "ground_truths": gts,
            "status": self._status_bucket(state),   # health bucket -> status-column color
            "current_stage": state,                  # exact watcher state -> stage column
            "metadata": {
                "state": state,
                "error": row.get("error_message"),
                "reprocess_scope": row.get("reprocess_scope"),
                "animal_id": row.get("animal_id"),
            },
            "seg_status": seg_status,
            "reach_status": reach_status,
            "outcome_status": outcome_status,
            "archive_ready": state in self._VALIDATED,
            "review_status": self._review_status(state, row.get("video_id")),
            "tray_type": tray_type,
            "tray_supported": (tray_type not in ("E", "F")) if tray_type else True,
        }

    def _review_status(self, state, video_id):
        """The video's human-review state for the Review column:
          'triage'/'deep_review' -> a hold waiting on a reviewer;
          'reviewed'             -> a saved *_causal_review.json is co-located;
          'none'                 -> nothing to review."""
        if state == "deep_review":
            return "deep_review"
        if state == "triage":
            return "triage"
        proc = Paths.PROCESSING
        if video_id and proc and (proc / f"{video_id}_causal_review.json").exists():
            return "reviewed"
        return "none"

    def _hydrate(self, video_id):
        """Fill per-step validation + versions + GT from the per-video JSONs in
        Paths.PROCESSING when co-located (the watcher row does not carry them);
        default to 'pending' otherwise."""
        seg = reach = outcome = "pending"
        versions: Dict[str, str] = {}
        gts: List[str] = []
        proc = Paths.PROCESSING
        if not video_id or not proc or not proc.exists():
            return seg, reach, outcome, versions, gts

        def _read(suffix):
            p = proc / f"{video_id}{suffix}"
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    return None
            return None

        sd = _read("_segments.json")
        if sd is not None:
            seg = sd.get("validation_status", "pending")
            if sd.get("segmenter_version"):
                versions["segmenter"] = sd["segmenter_version"]
        rd = _read("_reaches.json")
        if rd is not None:
            reach = rd.get("validation_status", "pending")
        od = _read("_pellet_outcomes.json")
        if od is not None:
            outcome = od.get("validation_status", "pending")
            if od.get("detector_version"):
                versions["outcome_detector"] = od["detector_version"]
        if (proc / f"{video_id}_unified_ground_truth.json").exists():
            gts.append(f"{video_id}_unified_ground_truth.json")
        return seg, reach, outcome, versions, gts

    def get_file_summary(self, filename: str) -> str:
        info = self.files.get(filename)
        if not info:
            return "Not found in watcher DB"
        lines = [f"Video: {filename}", f"Stage: {stage_label(info['current_stage'])[0]}  ({info['current_stage']})"]
        if info["locations"]:
            lines.append(f"Path: {info['locations'][0]['path']}")
        err = info.get("metadata", {}).get("error")
        if err:
            lines.append(f"Error: {err}")
        if info["ground_truths"]:
            lines.append("Ground truth: present")
        return "\n".join(lines)

    def rebuild_index(self, progress_callback=None):
        # The watcher DB is maintained by the daemon; there is no folder index to rebuild.
        return self.files


class FolderScanAdapter:
    """Dashboard source that scans the WHOLE MouseReach_Pipeline tree and reports
    every video by the folder it physically sits in. The scan is slow (the
    final-output tree), so refresh_scan() runs on a background thread; scan()
    returns the cached result."""

    def __init__(self):
        self.processing_root = Paths.PROCESSING_ROOT
        self.files: Dict[str, Dict] = {}

    def scan(self) -> Dict[str, Dict]:
        return self.files  # cache -- populated by refresh_scan() on a worker thread

    def refresh_scan(self, progress=None) -> Dict[str, Dict]:
        from .folder_scan import scan_pipeline_folders
        self.files = scan_pipeline_folders(progress=progress)
        return self.files

    def _ensure_version_data(self, force: bool = False):
        if force or not hasattr(self, "_current_versions"):
            try:
                # One query against the writer-maintained version index (scan only
                # as a fallback), resolved HERE on the worker thread so the table's
                # per-row Version/DLC questions are dict lookups instead of a NAS
                # read each (~22 ms x thousands of rows = a frozen GUI).
                (self._current_versions, self._version_status_map,
                 self._dlc_model_map) = _resolve_version_maps(self.files.keys())
            except Exception:
                self._current_versions = {}
                self._version_status_map = {}
                self._dlc_model_map = {}

    def version_status_for(self, video_id: str) -> str:
        """O(1) -- resolved once by _ensure_version_data (Check versions)."""
        return getattr(self, "_version_status_map", {}).get(video_id, "unknown")

    def dlc_model_for(self, video_id: str):
        """The DLC scorer/model from the video's manifest (None until Check
        versions). O(1) -- resolved once by _ensure_version_data."""
        return getattr(self, "_dlc_model_map", {}).get(video_id)

    def get_file_summary(self, filename: str) -> str:
        info = self.files.get(filename)
        if not info:
            return "Not found"
        lines = [f"Video: {filename}",
                 f"Stage: {stage_label(info['current_stage'])[0]}  ({info['current_stage']})"]
        if info["locations"]:
            lines.append(f"Location: {info['locations'][0]['path']}")
        return "\n".join(lines)

    def rebuild_index(self, progress_callback=None):
        return self.files


def _make_dashboard_adapter():
    """Pick the dashboard's state source. Prefer the full folder scan (every video
    by physical location); fall back to the watcher DB, then the PipelineIndex."""
    try:
        if Paths.ANALYZED_OUTPUT or Paths.PROCESSING_ROOT:
            return FolderScanAdapter()
    except Exception:
        pass
    try:
        root = Paths.PROCESSING_ROOT
        db_path = (root / "watcher.db") if root else None
        if db_path and db_path.exists():
            return WatcherAdapter()
    except Exception:
        pass
    return IndexAdapter()


class PipelineDashboard(QWidget):
    """Dashboard showing all files in the pipeline."""

    def __init__(self, napari_viewer: napari.Viewer):
        super().__init__()
        self.viewer = napari_viewer
        # Authoritative state source: the watcher DB when it exists, else the
        # fast folder-derived PipelineIndex (graceful fallback).
        self.adapter = _make_dashboard_adapter()
        self.all_files = {}
        # The headline summary is made from the folder scan; the per-video
        # table, statistics, stopped list, lock tab and problem lists are in
        # closed sections and are not built or filled until opened.
        self._details_built = False
        self._scan_finished = False
        self._scan_error = None
        self._scanning = False
        self._rescan_pending = False
        self._closed = False
        self._scan_allowed = auto_count_allowed()
        # The last count made on this machine, kept on disk (summary.py). Shown
        # at once, with its time, until a count made now replaces it.
        self._saved = None
        self._showing_saved = False
        self._sheet_info = None
        # The lab's focus list (summary.read_focus) and the triage pellets still
        # open (summary.read_open_pellets), read on the scan's worker thread.
        self._focus = None
        self._open_pellets = {}
        self._scan_finished_at = None
        self._catalog = {}

        self._build_ui()

        # Auto-load from index on startup (index read is fast - single file)
        # Use QTimer to load after UI renders to avoid blocking
        from qtpy.QtCore import QTimer
        QTimer.singleShot(100, self._safe_refresh)
        # Drawn at once, before anything is counted: the last count with its time
        # when one was saved, else "Counting..." / "Not counted" in the table.
        self._load_saved_count()
        self._update_summary()

    def _safe_refresh(self):
        """On load: kick off the folder scan (background) for the folder-scan
        adapter, else the fast index/DB refresh."""
        try:
            if isinstance(self.adapter, FolderScanAdapter):
                if self._scan_allowed:
                    self._start_folder_scan()
                else:
                    self._show_not_counted()
            elif self.adapter.processing_root.exists():
                self._refresh_data()
        except Exception:
            pass

    def _start_folder_scan(self):
        """Count the whole pipeline tree on a worker thread, and fill the numbers in
        when it is done. The tab is drawn at once, with "counting..." in its table;
        what the scan is doing is one quiet line of text in the tab (never a
        pop-up). One scan at a time. The worker touches no Qt object: it sets plain
        attributes and emits signals, which reach this widget on its own thread."""
        if self._scanning:
            # One more count is remembered, to run when this one ends (one at most).
            self._rescan_pending = True
            self._say("Counting the pipeline folders... (another count is waiting to "
                      "start after this one)")
            return
        self._scanning = True
        self.refresh_counts_btn.setText("Refresh counts")
        self.refresh_counts_btn.setToolTip("Look in the pipeline folders again and recount.")
        self._update_summary()                 # the table's own state first
        self._say("Counting the pipeline folders (about a minute the first time)...",
                  self._scan_error or "")      # a past failure stays until one succeeds
        worker = _FolderScanWorker()
        worker.progress.connect(self._on_scan_progress)
        worker.done.connect(self._on_folder_scan_done)
        worker.failed.connect(self._on_folder_scan_failed)
        self._scan_worker = worker

        import threading

        def emit(signal, *args):
            # The widget may be gone by the time the scan ends.
            try:
                signal.emit(*args)
            except RuntimeError:
                pass

        def job():
            try:
                files = self.adapter.refresh_scan(progress=lambda m: emit(worker.progress, m))
                # What the tracking sheets say, for the summary's "against the
                # sheets" counts. Read here, on the worker thread: the settings
                # can raise and the file's reader can wait for a half-written
                # pair. Never raises (summary.read_sheet_info).
                self._sheet_info = summary_mod.read_sheet_info()
                # The lab's focus list, if it names one, and the pellets still
                # open in triage (the watcher's last check, one small file):
                # both cheap, read only when a list is set up.
                focus = summary_mod.read_focus()
                self._open_pellets = (summary_mod.read_open_pellets()
                                      if focus.usable else {})
                self._focus = focus
                # The number in the "Needs your attention" title: the small
                # attention and node status files only, read HERE on the worker
                # thread (attention_count.py). None when it cannot be counted.
                self._cheap_attention = attention_count.cheap_count(Paths.NAS_ROOT)
                # Resolve version data on this same worker thread -- but only
                # once the per-video table has been opened: the Version column
                # is part of that table, and nothing in a closed section is
                # read. (Opening the section reads it then: _on_details_opened.)
                # force=True because a re-scan can bring in new videos.
                ensure = getattr(self.adapter, "_ensure_version_data", None)
                if ensure and self._details_built:
                    emit(worker.progress, "Reading version index...")
                    ensure(force=True)
            except Exception as e:
                emit(worker.failed, str(e) or type(e).__name__)
                return
            emit(worker.done)           # the numbers appear now; keeping them is after
            self._save_count(files)

        self._scan_thread = BusyThread(target=job, daemon=True, name="folder-scan",
            reason="scanning the pipeline folders")
        self._scan_thread.start()

    def _save_count(self, files):
        """Keep this count for the next launch (worker thread; touches no Qt
        object). Failing to save never fails the count: it is logged."""
        try:
            path = self._counts_file()
            if path is None:
                return
            summary_mod.save_count(path, files, getattr(self, "_sheet_info", None),
                                   self._focus, self._open_pellets)
        except Exception as e:
            logger.warning("could not save the dashboard count: %s", e)

    def _on_scan_progress(self, message):
        """What the scan is doing, as the dashboard's own quiet status line."""
        if not self._closed:
            self._say("Counting: %s" % message)

    def _on_folder_scan_failed(self, reason):
        """The scan could not be made: say so, short, with the reason as the tip."""
        if self._closed:
            return
        self._scanning = False
        self._scan_error = reason
        self.summary_status.setText("Count failed. Press Refresh counts to try again.")
        self.summary_status.setToolTip(reason)
        self._update_summary()     # with earlier numbers on show it says "(showing HH:MM numbers)"
        self._run_pending_scan()

    def _on_folder_scan_done(self):
        if self._closed:
            return
        self._scanning = False
        self._scan_error = None
        self._showing_saved = False          # the numbers on show are now this count's
        self.summary_status.setToolTip("")
        import time as _time
        self._scan_finished = True
        self._scan_finished_at = _time.time()      # when the folders were last read
        self._sync_focus_check()
        # The title's number, from the scan worker's cheap read. Once the
        # section has been opened its panel (_update_attention) owns the number.
        if not self.problems_section.built:
            _show_attention_count(self, getattr(self, "_cheap_attention", None))
        self._refresh_data()        # fills the table and the "Counted ..." status line
        self._run_pending_scan()

    def _run_pending_scan(self):
        """A Refresh pressed during a count runs once when that count has ended."""
        if self._rescan_pending and not self._closed:
            self._rescan_pending = False
            QTimer.singleShot(0, self._start_folder_scan)

    def _counts_file(self):
        return summary_mod.counts_path(Paths.PROCESSING_ROOT)

    def _load_saved_count(self):
        """Take the saved count of the last count made here, if there is a usable
        one: its summaries and the project / cohort choices it holds."""
        if not isinstance(self.adapter, FolderScanAdapter):
            return
        saved = summary_mod.load_counts(self._counts_file())
        if saved is None:
            return
        self._saved = saved
        self._showing_saved = True
        self._fill_projects(catalog=saved.catalog)
        self._sync_focus_check()

    def _saved_when(self):
        return summary_mod.format_when(self._saved.counted_at)

    def _say(self, text, tip=""):
        """The tab's one status line. While the numbers on show are the saved
        ones, their time is part of every line (a saved count is never presented
        as current)."""
        if self._showing_saved and self._saved is not None:
            text = "Saved count, as of %s. %s" % (self._saved_when(), text)
        self.summary_status.setText(text)
        self.summary_status.setToolTip(tip)

    def _show_not_counted(self):
        """A machine that does not count by itself (graphics-card PC): say so and
        offer the button; nothing is read until a person presses it."""
        self.refresh_counts_btn.setText("Count")
        self.refresh_counts_btn.setToolTip("Count the pipeline folders now. This reads the "
                                           "whole pipeline tree over the network.")
        self._update_summary()
        if self._showing_saved:
            self._say("Press Count to count the pipeline folders again.")
        else:
            self.summary_status.setText("Not counted. Press Count to count the pipeline folders.")

    def closeEvent(self, event):
        # A scan that ends after the tab is closed finds nothing to fill in.
        self._closed = True
        super().closeEvent(event)

    def _start_attention_count(self):
        """The title's number, for a state source that has no folder scan (the
        watcher database or the index): counted on a worker thread, as the
        scan's own worker does it (attention_count.py)."""
        thread = getattr(self, "_count_thread", None)
        if thread is not None and thread.is_alive():
            return
        worker = _AttentionCountWorker()
        worker.done.connect(self._on_attention_counted)
        self._count_worker = worker

        import threading

        def job():
            worker.done.emit(attention_count.cheap_count(Paths.NAS_ROOT))

        self._count_thread = BusyThread(target=job, daemon=True, name="attention-count",
            reason="counting what needs attention")
        self._count_thread.start()

    def _on_attention_counted(self, count):
        self._cheap_attention = count
        if not self.problems_section.built:
            _show_attention_count(self, count)

    # Items shown in the red panel before "... and N more".
    ATTENTION_SHOWN = 8
    # How often the open panel is read again (the timer runs only while the
    # section is open: _sync_attention_timer).
    ATTENTION_EVERY_MS = 5 * 60 * 1000

    def _update_attention(self):
        """Fill the red panel from the watchers' lists (watcher/attention.py)."""
        # The watchers' lists and the nodes' status files (held recordings,
        # failed videos): the same small reads that make the section's title
        # (attention_count.cheap_items).
        items = attention_count.cheap_items(Paths.NAS_ROOT)
        # Recordings set aside as RECORDING ISSUES (watcher/recording_issue.py):
        # failed recordings, never cut. Listed under the panel, not as alarms:
        # the pipeline has nothing left to do with them, and the lab
        # acknowledges each in its database tool. A reason file that cannot be
        # read IS an alarm.
        try:
            from mousereach.watcher.recording_issue import attention_items
            items = list(items) + (attention_items(Paths.NAS_ROOT) if Paths.NAS_ROOT else [])
        except Exception as e:
            items = list(items) + [{"needs_person": True, "says":
                                    "The recording-issue reason files could not be read (%s)." % e}]
        urgent = [i for i in items if i.get("needs_person")]
        waiting = [i for i in items if not i.get("needs_person")]
        self._attention_items = urgent
        import time as _time
        self._attention_read_at = _time.monotonic()
        _show_attention_count(self, len(urgent))
        # The Resolve button shows when an item can be resolved from here
        # (watcher/attention_actions.py): a review-queue folder that needs a
        # decision is never something to sort out in a file browser.
        try:
            from mousereach.watcher.attention_actions import actions_for
            resolvable = any(actions_for(i) for i in urgent)
        except Exception:
            resolvable = False
        btn = getattr(self, "resolve_btn", None)
        if btn is not None:
            btn.setVisible(resolvable)
        if urgent:
            lines = ["<b>Needs your attention (%d)</b>" % len(urgent)]
            lines += ["&bull; %s" % i.get("says", "") for i in urgent[:self.ATTENTION_SHOWN]]
            if len(urgent) > self.ATTENTION_SHOWN:
                lines.append("... and %d more (the full lists are in %s)" % (
                    len(urgent) - self.ATTENTION_SHOWN, "attention\\ in the pipeline's NAS folder"))
            self.attention_label.setText("<br>".join(lines))
            self.attention_label.show()
        else:
            self.attention_label.hide()
        if waiting:
            # Grey, not an alarm: each line is something that goes on by itself.
            pose = [i for i in waiting if i.get("kind") == "waiting_for_pose"]
            failed_rec = [i for i in waiting if i.get("kind") == "recording_issue"]
            scores = [i for i in waiting
                      if i.get("kind") not in ("waiting_for_pose", "recording_issue")]
            lines = []
            if scores:
                lines.append(
                    "%d analysed video(s) are held before triage and kinematics until "
                    "their hand scores arrive; they go on by themselves after the "
                    "sheet's next import." % len(scores))
            if pose:
                lines.append(
                    "%d video(s) wait for a new pose: their pose file could not be "
                    "used by the analysis (%s). They are not sent to a review queue -- "
                    "no review fixes a pose." % (
                        len(pose), ", ".join(i.get("video_id", "?") for i in pose[:5])
                        + (" ..." if len(pose) > 5 else "")))
            if failed_rec:
                lines.append(
                    "%d recording(s) failed and were set aside as recording issues "
                    "(Processing/Review/_Problematic; never cut, never reviewed): %s"
                    % (len(failed_rec), "; ".join(i.get("says", "") for i in failed_rec[:3])
                       + (" ..." if len(failed_rec) > 3 else "")))
            self.waiting_label.setText("<br>".join(lines))
            self.waiting_label.show()
        else:
            self.waiting_label.hide()
        empty = getattr(self, "problems_empty", None)
        if empty is not None:
            empty.setVisible(not urgent and not waiting)

    def _open_resolve(self):
        """Open the Resolve window over the current attention items."""
        from mousereach.dashboard.attention_dialog import AttentionResolveDialog

        def reread():
            self._update_attention()
            return getattr(self, "_attention_items", [])
        AttentionResolveDialog(getattr(self, "_attention_items", []), self,
                               on_change=reread).exec_()
        self._update_attention()

    def _refresh_clicked(self):
        """Refresh button: re-scan the folders (folder adapter) or reload."""
        # The problem lists are read only once their section has been opened.
        if getattr(self, "attention_label", None) is not None:
            self._update_attention()
        if isinstance(self.adapter, FolderScanAdapter):
            self._start_folder_scan()
        else:
            self._refresh_data()  # Silently skip if network is unavailable

    def _build_ui(self):
        """Build the dashboard: a summary of where the videos are, two
        drop-downs (project, cohort) and a Run pipeline button on top, and
        below them closed sections for everything heavy. A closed section is
        not built and reads nothing until a person opens it (_LazySection)."""
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(5, 5, 5, 5)
        self.setLayout(main_layout)

        # === Header ===
        header = QLabel("<b>Pipeline Dashboard</b>")
        header.setStyleSheet("font-size: 14px; padding: 5px;")
        main_layout.addWidget(header)

        info = QLabel(
            f"Data folder: {self.adapter.processing_root}\n"
            "Where the videos are, counted from the pipeline folders."
        )
        info.setToolTip(
            "Pick a project and a cohort to count just those. To see every video, "
            "re-run one, restart the processor, reprocess outdated videos, change "
            "the folders or lock a cohort for a paper, open the sections below.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #888; font-size: 10px;")
        main_layout.addWidget(info)

        # === Project / cohort, and the buttons ===
        pick = _WrapGrid(columns=3)
        pick_row = QHBoxLayout()
        pick_row.addWidget(QLabel("Project:"))
        self.project_combo = QComboBox()
        self.project_combo.setMinimumContentsLength(6)   # holds a short name
        self.project_combo.setToolTip("Count only this project's videos (All = every project).")
        self.project_combo.addItem("All", None)
        self.project_combo.currentIndexChanged.connect(self._on_project_changed)
        pick_row.addWidget(self.project_combo, 1)
        pick_row.addWidget(QLabel("Cohort:"))
        self.cohort_combo = QComboBox()
        self.cohort_combo.setMinimumContentsLength(6)   # holds a short name
        self.cohort_combo.setToolTip("Within the chosen project, count only this cohort.")
        self.cohort_combo.addItem("All", None)
        self.cohort_combo.setEnabled(False)
        self.cohort_combo.currentIndexChanged.connect(self._on_cohort_changed)
        pick_row.addWidget(self.cohort_combo, 1)
        main_layout.addLayout(pick_row)
        # Only the lab's focus list (summary.py, "The focus"): shown only when
        # the lab's settings name one; off, the tab is as it always was.
        self.focus_check = QCheckBox("Only the listed animals")
        self.focus_check.setVisible(False)
        self.focus_check.toggled.connect(lambda *_: self._update_summary())
        main_layout.addWidget(self.focus_check)
        # What of the focus list waits for a person, always on show (no tick)
        # whenever the lab's settings name a focus list (summary.remaining_text).
        self.focus_box = QLabel("")
        self.focus_box.setObjectName("focus_box")
        self.focus_box.setStyleSheet("QLabel#focus_box { border: 1px solid #6a7380; "
                                     "padding: 4px 6px; font-weight: bold; }")
        self.focus_box.setToolTip(summary_mod.REMAINING_TOOLTIP)
        self.focus_box.setVisible(False)
        main_layout.addWidget(self.focus_box)

        self.run_pipeline_btn = QPushButton("Run pipeline")
        self.run_pipeline_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.run_pipeline_btn.setToolTip(self._RUN_TIP)
        self.run_pipeline_btn.clicked.connect(self._run_pipeline_clicked)
        pick.addWidget(self.run_pipeline_btn)
        # Enabled exactly when the Run Pipeline tab's own button is: it follows
        # that button (_sync_run_button), so the two cannot disagree.
        self._run_btn_timer = QTimer(self)
        self._run_btn_timer.setInterval(1000)
        self._run_btn_timer.timeout.connect(self._sync_run_button)
        self._run_btn_timer.start()
        self.refresh_counts_btn = QPushButton("Refresh counts")
        self.refresh_counts_btn.setToolTip("Look in the pipeline folders again and recount.")
        self.refresh_counts_btn.clicked.connect(self._refresh_clicked)
        pick.addWidget(self.refresh_counts_btn)
        main_layout.addLayout(pick)

        # === The summary ===
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["Where", "Videos"])
        self.summary_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.summary_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents)
        self.summary_table.verticalHeader().setVisible(False)
        self.summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.summary_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.summary_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._fit_summary_height()
        main_layout.addWidget(self.summary_table)
        self.summary_note = QLabel("")
        self.summary_note.setWordWrap(True)
        self.summary_note.setStyleSheet("color: #888; font-size: 10px; padding: 2px;")
        main_layout.addWidget(self.summary_note)
        # One short line: what the summary counts that the per-video table does
        # not. Its tooltip says it in full (_update_summary adds the numbers).
        self.summary_scope = QLabel("")
        self.summary_scope.setWordWrap(True)
        self.summary_scope.setStyleSheet("color: #888; font-size: 10px; padding: 2px;")
        self._scope_tip = (
            "The summary counts every video the folder scan found, once, where it is "
            "(a video in two folders counts once). A recording whose single-animal "
            "videos are all cut already is not counted: its videos are counted where "
            "they are (Statistics follows the same rule). The per-video table differs "
            "in three ways: it leaves out the tray types the pipeline does not "
            "support, it lists each recording already cut (with its cutting progress, "
            "to retire it), and it can list a stopped video the folders do not show, "
            "from the watcher's own record.")
        self.summary_scope.setToolTip(self._scope_tip)
        main_layout.addWidget(self.summary_scope)
        self.summary_status = QLabel("Counting the pipeline folders (about a minute the "
                                     "first time)...")
        self.summary_status.setWordWrap(True)
        self.summary_status.setStyleSheet("color: #888; font-size: 10px; padding: 2px;")
        main_layout.addWidget(self.summary_status)

        # === Closed sections ===
        # Problems and what waits for a person: the red panel the watchers'
        # attention lists feed. Read only when this is opened.
        self.problems_section = _LazySection(
            PROBLEMS_TITLE, self._build_problems_panel, self._on_problems_opened,
            on_toggled=self._sections_changed)
        main_layout.addWidget(self.problems_section)
        # Everything per video, and the tools that act on one: the table (one
        # row per video, Re-run video, File Details, ...), Statistics, the
        # Stopped: needs a person list, the Publication Lock tab.
        self.details_section = _LazySection(
            DETAILS_TITLE, self._build_details_tabs, self._on_details_opened,
            on_toggled=self._sections_changed)
        main_layout.addWidget(self.details_section)
        # Spare room goes to the bottom while the sections are closed, and to
        # the open section when one is open (_sections_changed).
        main_layout.addStretch(1)
        self._main_layout = main_layout

    def _sections_changed(self):
        """An open section takes the spare room; closed ones leave it at the bottom.
        The attention timer follows its section (open: running; closed: stopped)."""
        self._sync_attention_timer()
        lay = self._main_layout
        details_at = lay.indexOf(self.details_section)
        problems_at = lay.indexOf(self.problems_section)
        spacer_at = lay.count() - 1
        details_open = self.details_section.is_open()
        problems_open = self.problems_section.is_open()
        lay.setStretch(details_at, 1 if details_open else 0)
        lay.setStretch(problems_at, 1 if (problems_open and not details_open) else 0)
        lay.setStretch(spacer_at, 0 if (details_open or problems_open) else 1)

    # ------------------------------------------------------------ the summary
    def _selected_filter(self):
        """``(project, cohort)`` chosen in the two drop-downs; None = All."""
        return self.project_combo.currentData(), self.cohort_combo.currentData()

    def _on_project_changed(self, *_):
        """A new project: its cohorts become the second drop-down's choices."""
        self._fill_cohorts()
        self._update_summary()

    def _on_cohort_changed(self, *_):
        self._update_summary()

    def _fill_cohorts(self, keep=None):
        project = self.project_combo.currentData()
        self.cohort_combo.blockSignals(True)
        self.cohort_combo.clear()
        self.cohort_combo.addItem("All", None)
        cohorts = (self._catalog or {}).get(project, {}) if project else {}
        for nn in sorted(cohorts):
            self.cohort_combo.addItem(cohorts[nn], nn)
        idx = self.cohort_combo.findData(keep) if keep is not None else 0
        self.cohort_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.cohort_combo.setEnabled(bool(project) and bool(cohorts))
        self.cohort_combo.blockSignals(False)

    def _fill_projects(self, catalog=None):
        """Offer the projects found in the data plus those the lab's settings
        name, keeping the choice made when it is still there. ``catalog``: the
        choices of a saved count, when the numbers on show are the saved ones."""
        if catalog is None:
            catalog = summary_mod.build_catalog(
                self.all_files, extra_projects=summary_mod.settings_projects())
        self._catalog = catalog
        keep_p, keep_c = self._selected_filter()
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        self.project_combo.addItem("All", None)
        for p in sorted(catalog):
            self.project_combo.addItem(p, p)
        idx = self.project_combo.findData(keep_p) if keep_p else 0
        self.project_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.project_combo.blockSignals(False)
        self._fill_cohorts(keep=keep_c)

    def _fit_summary_height(self):
        """The summary table is exactly as tall as its rows: it never scrolls
        and never leaves empty space under the last row."""
        t = self.summary_table
        rows = sum(t.rowHeight(i) for i in range(t.rowCount()))
        t.setFixedHeight(t.horizontalHeader().height() + rows + 2 * t.frameWidth() + 2)

    def _sync_focus_check(self):
        """Show the focus box exactly when there is a focus to show: the list the
        last count read, or (before a count) the one the saved count holds."""
        check = getattr(self, "focus_check", None)
        if check is None:
            return
        if self._focus is not None and self._focus.status == "unreadable":
            # Set up but not readable: said, never silently left out.
            check.setChecked(False)
            check.setEnabled(False)
            check.setText("Focus list could not be read")
            check.setToolTip("Why: %s" % (self._focus.detail or "no reason given"))
            check.setVisible(True)
            return
        if self._focus is not None:
            label = self._focus.label if self._focus.usable else ""
        else:
            label = self._saved.focus_label() if self._saved is not None else ""
        if not label:
            check.setChecked(False)
        check.setEnabled(bool(label))
        check.setText("Table below: only %s" % label if label else "")
        check.setToolTip(
            "Count only the sessions of the lab's focus list (%s): the same places, "
            "in pellets and videos, and how much is left to do." % (label or "none"))
        check.setVisible(bool(label))
        self._sync_focus_box()

    def _sync_focus_box(self):
        """The focus box for the whole list: from this count once the folders
        are counted, before that from the saved count; hidden with no list."""
        box = getattr(self, "focus_box", None)
        if box is None:
            return
        text = ""
        focus = self._focus
        if getattr(self, "_scan_finished", False):
            if focus is not None and focus.usable:
                text = summary_mod.remaining_text(summary_mod.summarise_focus(
                    self.all_files, focus, None, None,
                    sheet=getattr(self, "_sheet_info", None),
                    open_pellets=self._open_pellets))
        elif self._saved is not None:
            text = self._saved.remaining_text()
        box.setText(text)
        box.setVisible(bool(text))

    def _focus_on(self) -> bool:
        check = getattr(self, "focus_check", None)
        return bool(check is not None and check.isEnabled() and check.text()
                    and check.isChecked())

    def _update_summary(self):
        """Fill the summary from the folder scan already made (no new reading)."""
        table = getattr(self, "summary_table", None)
        if table is None:
            return
        project, cohort = self._selected_filter()
        focus_on = self._focus_on()
        saved = (self._saved.summary_for(project, cohort, focus=focus_on)
                 if (not getattr(self, "_scan_finished", False)
                     and self._saved is not None) else None)
        if not getattr(self, "_scan_finished", False) and saved is None:
            # Not counted yet (or the count failed): one row says so, and the
            # numbers fill in when the count is done.
            failed = bool(getattr(self, "_scan_error", None)) and not self._scanning
            idle = (not self._scan_allowed) and not self._scanning and not failed
            table.setRowCount(1)
            label = QTableWidgetItem("Count failed" if failed else
                                     "Not counted" if idle else "Counting...")
            label.setData(Qt.UserRole, "count_failed" if failed else
                          "not_counted" if idle else "counting")
            if failed:
                label.setToolTip(self._scan_error)
            table.setItem(0, 0, label)
            table.setItem(0, 1, QTableWidgetItem(""))
            self._fit_summary_height()
            return
        if saved is not None:
            result = saved
        elif focus_on:
            result = summary_mod.summarise_focus(
                self.all_files, self._focus, project, cohort,
                sheet=getattr(self, "_sheet_info", None), open_pellets=self._open_pellets)
        else:
            result = summary_mod.summarise(
                self.all_files, project=project, cohort=cohort,
                sheet=getattr(self, "_sheet_info", None))
        self._summary = result
        if focus_on:
            self._show_focus_summary(result, project, cohort, saved is not None)
            return
        # One number per place: videos. What the tracking sheets say is the one
        # line under the table (summary.py), not a second column.
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Where", result.column])
        # What the numbers are, for the person who wonders: video counts, and
        # whether they are held against the tracking sheets (the line under the
        # table says how the sheets compare).
        if result.against_sheets:
            what = ("Videos found in each place. The line under the table says what "
                    "the tracking sheets list.")
        elif result.note:
            what = ("Video counts, not counts against the tracking sheets: " +
                    result.note_tooltip)
        else:
            what = ("Video counts, not counts against the tracking sheets (no tracking "
                    "sheets are set up for this tool).")
        table.horizontalHeaderItem(1).setToolTip(what)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        rows = result.shown_rows()
        table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            label = QTableWidgetItem(r.label)
            label.setData(Qt.UserRole, r.key)
            if r.tooltip:
                label.setToolTip(r.tooltip)
            table.setItem(i, 0, label)
            n = QTableWidgetItem("" if r.count is None else format(r.count, ","))
            n.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if r.tooltip:
                n.setToolTip(r.tooltip)
            table.setItem(i, 1, n)
        table.resizeRowsToContents()
        self._fit_summary_height()
        self.summary_note.setStyleSheet("color: #888; font-size: 10px; padding: 2px;")
        self.summary_note.setText(result.note)
        self.summary_note.setToolTip(result.note_tooltip)
        self.summary_note.setVisible(bool(result.note))
        self.summary_scope.setVisible(True)
        self.summary_scope.setText(
            "Counts every tray type; the table below lists only the supported ones.")
        self.summary_scope.setToolTip(result.scope_note + "\n" + "\n" + self._scope_tip)
        if saved is not None:
            # The numbers on show are the last count's, saved: their time stays next
            # to them until a count made now replaces them.
            when = summary_mod.format_when(self._saved.counted_at)
            if self._scanning:
                return              # the status line says what the count is doing
            if self._scan_error:
                self.summary_status.setText("Count failed (showing %s numbers)." % when)
                self.summary_status.setToolTip(self._scan_error)
            elif self._scan_allowed:
                self._say("Counting again...")
            else:
                self._say("Press Count to count the pipeline folders again.")
            return
        stamp = getattr(self, "_scan_finished_at", None)
        when = "just now" if stamp is None else "at %s" % summary_mod.format_when(stamp)
        if self._scanning:
            return                  # the status line says what the count is doing
        if self._scan_error:
            # A later count failed: these numbers are the earlier ones.
            self.summary_status.setText("Count failed (showing %s numbers)."
                                        % when.replace("at ", ""))
            self.summary_status.setToolTip(self._scan_error)
            return
        self.summary_status.setText(
            "Counted %s: %s videos%s." % (
                when, format(result.total, ","),
                " (all projects)" if project is None else
                " (%s%s)" % (project, "" if cohort is None else
                             ", cohort " + self.cohort_combo.currentText())))

    def _show_focus_summary(self, result, project, cohort, is_saved):
        """The focus summary: Where / Pellets / Videos, the "Left to do" line
        under it, and the status line naming the list."""
        table = self.summary_table
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Where", "Pellets", "Videos"])
        table.horizontalHeaderItem(1).setToolTip(
            "Filed: pellets done. Triage: pellets still waiting for an answer. "
            "Every other place: every pellet of its videos.")
        table.horizontalHeaderItem(2).setToolTip(
            "Videos (sessions) of the listed animals in each place.")
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        rows = result.shown_rows()
        table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            label = QTableWidgetItem(r.label)
            label.setData(Qt.UserRole, r.key)
            label.setToolTip(r.tooltip or "")
            table.setItem(i, 0, label)
            for col, value in ((1, r.pellets), (2, r.count)):
                n = QTableWidgetItem("" if value is None else format(value, ","))
                n.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                n.setToolTip(r.tooltip or "")
                table.setItem(i, col, n)
        table.resizeRowsToContents()
        self._fit_summary_height()
        # "Left to do" is the answer the box is for: plain to read, not a footnote.
        self.summary_note.setStyleSheet("font-weight: bold; padding: 2px;")
        self.summary_note.setText(result.note)
        self.summary_note.setToolTip(result.note_tooltip)
        self.summary_note.setVisible(bool(result.note))
        self.summary_scope.setText("")
        self.summary_scope.setVisible(False)
        if self._scanning:
            return
        where = "" if project is None else " in %s%s" % (
            project, "" if cohort is None else ", cohort " + self.cohort_combo.currentText())
        text = "%s%s." % (result.focus_label or "The listed animals", where)
        if is_saved:
            self._say(text)
        else:
            stamp = getattr(self, "_scan_finished_at", None)
            when = "just now" if stamp is None else "at %s" % summary_mod.format_when(stamp)
            self.summary_status.setText("Counted %s: %s" % (when, text))
            self.summary_status.setToolTip(self._scan_error or "")

    def _sync_run_button(self):
        """Make the "Run pipeline" button enabled exactly when the Run Pipeline
        tab's button is. The tab sets its button from one condition
        (batch_widget.run_pipeline_allowed: no pass of its own running and no
        watcher outside it); this follows that button instead of repeating the
        rule. With no Run Pipeline tab in this process (its module not even
        loaded) there is no button to follow: this one stays enabled, and
        pressing it makes the tab's widget, whose own guards refuse a second
        pass with the reason. Reads attributes only; never raises."""
        try:
            import sys
            bw = sys.modules.get("mousereach.pipeline.batch_widget")
            tab = bw.live_run_pipeline_widget() if bw is not None else None
            enabled = True if tab is None else bool(tab.run_btn.isEnabled())
            if self.run_pipeline_btn.isEnabled() != enabled:
                self.run_pipeline_btn.setEnabled(enabled)
                self.run_pipeline_btn.setToolTip(self._RUN_TIP if enabled else self._RUN_TIP_BUSY)
        except Exception:
            pass

    _RUN_TIP = ("The same as 'Run the pipeline now' on the Run Pipeline tab: one pass of "
                "this machine's watcher over everything waiting here (mousereach-watch "
                "--once). It stops when nothing is left waiting.")
    _RUN_TIP_BUSY = ("Not available now, for the same reason as 'Run the pipeline now' on "
                     "the Run Pipeline tab: a pass is already running here, or a watcher "
                     "is running on this PC.")

    def _run_pipeline_clicked(self):
        """Run pipeline: the Run Pipeline tab's own button, pressed from here
        (pipeline.batch_widget.run_the_pipeline_now -- one implementation)."""
        try:
            from mousereach.pipeline.batch_widget import run_the_pipeline_now
            run_the_pipeline_now(viewer=self.viewer)
        except Exception as e:
            logger.exception("Run pipeline failed to start")
            show_error(f"Could not start the pipeline run: {e}")
        self._sync_run_button()

    # ------------------------------------------------------- the closed sections
    def _build_problems_panel(self) -> QWidget:
        """The red 'Needs your attention' panel, the Resolve button and the grey
        waiting line. Built when the section is opened."""
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        # Red, hidden when nothing needs a person: what the watchers list in
        # <NAS root>/attention/ (watcher/attention.py). WHY a section and not
        # always on screen: reading the lists is network work the summary does
        # not need; a person who wants them opens this.
        self.attention_label = QLabel("")
        self.attention_label.setWordWrap(True)
        self.attention_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.attention_label.setStyleSheet(
            "padding:6px; background:#8b1a1a; color:white; font-size:11px;")
        self.attention_label.hide()
        lay.addWidget(self.attention_label)
        self.resolve_btn = QPushButton("Resolve...")
        self.resolve_btn.setToolTip(
            "Finish a review bundle that a route left without all its files: move "
            "the missing files in now, or accept a bundle whose file is gone for "
            "good. Every button asks first.")
        self.resolve_btn.clicked.connect(self._open_resolve)
        self.resolve_btn.hide()
        lay.addWidget(self.resolve_btn)
        self.waiting_label = QLabel("")
        self.waiting_label.setWordWrap(True)
        self.waiting_label.setStyleSheet("color:#aaa; font-size:10px; padding:2px 6px;")
        self.waiting_label.hide()
        lay.addWidget(self.waiting_label)
        self.problems_empty = QLabel("Nothing needs a person right now.")
        self.problems_empty.setStyleSheet("color:#888; font-size:10px; padding:2px 6px;")
        lay.addWidget(self.problems_empty)
        return panel

    def _on_problems_opened(self):
        """First opening: read the lists. The timer that keeps them fresh is
        made here and runs only while the section is open
        (_sync_attention_timer)."""
        self._attention_timer = QTimer(self)
        self._attention_timer.timeout.connect(self._update_attention)
        self._update_attention()
        self._sync_attention_timer()

    def _sync_attention_timer(self):
        """The attention timer runs while its section is open and not while it
        is closed: a closed section is not seen, so nothing is read for it.
        Opened again after a while, the panel is read at once when it is older
        than one period (it was not kept fresh while closed), then the timer
        runs again."""
        timer = getattr(self, "_attention_timer", None)
        if timer is None:
            return
        if not self.problems_section.is_open():
            timer.stop()
            return
        if timer.isActive():
            return
        import time as _time
        age_ms = (_time.monotonic() - getattr(self, "_attention_read_at", 0.0)) * 1000.0
        timer.start(self.ATTENTION_EVERY_MS)
        if age_ms >= self.ATTENTION_EVERY_MS:
            self._update_attention()

    def _build_details_tabs(self) -> QWidget:
        """The per-video table and the tools that act on a video, as the
        dashboard has always had them. Built when the section is opened."""
        tabs = QTabWidget()

        # --- Tab 1: Pipeline Overview (File Details opens from here, per-selection) ---
        tabs.addTab(self._build_overview_tab(), "Pipeline Overview")

        # --- Tab 2: Statistics ---
        tabs.addTab(self._build_stats_tab(), "Statistics")

        # --- Stopped videos: failed / no file here, with the reason and Re-run ---
        tabs.addTab(self._build_stopped_tab(), "Stopped: needs a person")

        # --- Tab 3: Publication Lock (freeze a dataset for a paper) ---
        tabs.addTab(self._build_lock_tab(), "Publication Lock")
        self._details_tabs = tabs
        return tabs

    def _on_details_opened(self):
        """First opening: draw the table and statistics from the folder scan
        already made, and read the version index for the Version column."""
        self._details_built = True
        self._refresh_data()
        self._check_versions(quiet=True)

    def _build_overview_tab(self) -> QWidget:
        """Build pipeline overview tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # === Filter Row ===
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter by stage:"))

        self.stage_filter = QComboBox()
        self.stage_filter.addItems([label for label, _ in STAGE_FILTERS])
        self.stage_filter.setToolTip("Filter which files to show")
        self.stage_filter.currentTextChanged.connect(self._update_overview_table)
        filter_layout.addWidget(self.stage_filter, 1)

        layout.addLayout(filter_layout)

        # Quick filter checkboxes (their own row: beside the drop-down they were
        # wider than the side panel)
        self.show_needs_review = QCheckBox("Needs Review Only")
        self.show_needs_review.setToolTip("Show only files that need human review")
        self.show_needs_review.stateChanged.connect(self._update_overview_table)
        layout.addWidget(self.show_needs_review)

        # === Icon Legend ===
        legend = QLabel(
            '<span style="background-color: #4CAF50; color: white; padding: 2px 6px;">✓</span> Validated  '
            '<span style="background-color: #FFA500; padding: 2px 6px;">⏳</span> Needs Review  '
            '<span style="background-color: #ADD8E6; padding: 2px 6px;">⚡</span> Auto-approved  '
            '<span style="color: #888;">-</span> Pending  '
            '| GT: <b>S</b>=Seg <b>R</b>=Reach <b>O</b>=Outcome  '
            '<i>(Click status icons to launch review tool)</i>'
        )
        legend.setStyleSheet("font-size: 10px; padding: 3px;")
        # Six status chips on one unbreakable line was a second reason this
        # panel could not be made narrow.
        legend.setWordWrap(True)
        layout.addWidget(legend)

        # Table showing all files and their validation status
        self.overview_table = QTableWidget()
        self.overview_table.setColumnCount(12)
        self.overview_table.setHorizontalHeaderLabels([
            "File", "Stage", "Tray", "DLC", "Seg", "Reach", "Outcome", "Archive", "GT", "Review", "Version", "Updated"
        ])
        self.overview_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 9):
            self.overview_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)

        # Enable clicking on status cells to launch review tools
        self.overview_table.itemClicked.connect(self._on_status_cell_clicked)
        # Pixel-wise scrolling so the LAST row's bottom border is always reachable
        # (row-snap scrolling can leave the final row hidden under the horizontal
        # scrollbar, so it can't be scrolled fully into view).
        self.overview_table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.overview_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        # Selecting a row gates the "File Details" button in the button row below.
        self.overview_table.itemSelectionChanged.connect(self._on_overview_selection)
        # Stretch=1 so the table takes all spare vertical space (the filter row,
        # legend, and button row stay compact).
        layout.addWidget(self.overview_table, 1)

        # Buttons row -- wraps at three across (see _WrapGrid), so ten buttons
        # cannot dictate the width of every tab in the window.
        btn_layout = _WrapGrid(columns=2)

        # File Details: greyed out until a file is selected in the table above.
        self.details_btn = QPushButton("File Details")
        self.details_btn.setToolTip(
            "Show full details for the file selected in the table above. "
            "Select a row to enable.")
        self.details_btn.setEnabled(False)
        self.details_btn.clicked.connect(self._show_file_details_dialog)
        btn_layout.addWidget(self.details_btn)

        # Per-video re-run: a researcher's "something looks off about THIS
        # one, redo it" -- ordinary workflow, so it is a button. The typed
        # reason is persisted on the row (mark_reason), which also protects
        # the mark from being auto-cleared by the reprocessor's un-marker.
        self.rerun_btn = QPushButton("Re-run video")
        self.rerun_btn.setToolTip(
            "Send the selected video back through the pipeline. You will be "
            "asked WHY (recorded with the mark). It re-enters at segmentation "
            "on the existing tracking; its current results are replaced when "
            "it finishes. A FAILED video, or an unresolvable one with no filed "
            "results, is restarted through the same reset as the 'Stopped: needs a "
            "person' tab instead (once its problem is fixed). Select a row to enable.")
        self.rerun_btn.setEnabled(False)
        self.rerun_btn.clicked.connect(self._rerun_selected)
        btn_layout.addWidget(self.rerun_btn)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setToolTip("Reload from index (fast)")
        refresh_btn.clicked.connect(self._refresh_clicked)
        refresh_btn.clicked.connect(self._update_health)
        btn_layout.addWidget(refresh_btn)

        rebuild_btn = QPushButton("Rebuild Index")
        rebuild_btn.setToolTip("Full rescan of all folders (slow, but thorough)")
        rebuild_btn.clicked.connect(self._rebuild_index)
        btn_layout.addWidget(rebuild_btn)

        check_versions_btn = QPushButton("Check versions")
        check_versions_btn.setToolTip(
            "Re-read the Version column (Current / Outdated vs the shipped "
            "algorithm versions). The column already fills in automatically when "
            "the dashboard scans -- use this to refresh it after reprocessing, or "
            "after running 'mousereach-version-index-build'."
        )
        check_versions_btn.clicked.connect(self._check_versions)
        btn_layout.addWidget(check_versions_btn)

        reprocess_btn = QPushButton("Reprocess outdated")
        reprocess_btn.setStyleSheet("background:#c80; color:white; font-weight:bold;")
        reprocess_btn.setToolTip(
            "Mark every out-of-date video for reprocessing so the watcher brings "
            "them current with the shipped algorithm versions."
        )
        reprocess_btn.clicked.connect(self._reprocess_outdated)
        btn_layout.addWidget(reprocess_btn)

        import_btn = QPushButton("Import archive")
        import_btn.setToolTip(
            "One-time: register every video already in the archive into the "
            "dashboard's database, so the whole corpus shows here and can be "
            "version-checked + reprocessed. Safe to re-run."
        )
        import_btn.clicked.connect(self._import_archive)
        btn_layout.addWidget(import_btn)

        setup_btn = QPushButton("Set up this computer")
        setup_btn.setToolTip("What this computer does, how much of it MouseReach "
                             "may use, and where the folders are.")
        setup_btn.clicked.connect(self._open_setup)
        btn_layout.addWidget(setup_btn)

        retire_btn = QPushButton("Retire collages")
        retire_btn.setToolTip(
            "Move every raw collage whose single-mouse videos have ALL made it "
            "through the entire pipeline (in the final Analyzed output, processed "
            "with the currently-shipped versions, and with no review pending) to "
            "ultimate storage (Analyzed/Multi-Animal, backed up to the backup NAS). "
            "Collages with any child still processing or held in review stay put. "
            "Nothing is deleted; the move is reversible."
        )
        retire_btn.clicked.connect(self._retire_completed_collages)
        btn_layout.addWidget(retire_btn)

        redo_btn = QPushButton("Redo a recording...")
        redo_btn.setToolTip(
            "For a recording file that was replaced: delete what is on record "
            "about it, so it is taken up as new. No video or result file is "
            "touched. Shows a preview and asks first.")
        redo_btn.clicked.connect(self._open_redo_recording)
        btn_layout.addWidget(redo_btn)

        # Short label, full sentence in the tooltip: this button's text alone
        # set the minimum width of the whole window's panel area.
        restart_btn = QPushButton("Restart processor")
        restart_btn.setStyleSheet("background:#7a1f1f; color:white;")
        restart_btn.setToolTip(
            "Stop the background auto-processor and start a fresh one. Use "
            "after a software update, or when the health line says it is not "
            "running. In-flight work is safe -- the pipeline re-picks it; the "
            "first scan afterwards is slower.")
        restart_btn.clicked.connect(self._restart_watcher_clicked)
        btn_layout.addWidget(restart_btn)

        layout.addLayout(btn_layout)

        # The one health line: is the processor alive, and is anything stuck
        # waiting for a person. Plain words; refreshed with the table.
        self.health_label = QLabel("")
        self.health_label.setWordWrap(True)
        self.health_label.setStyleSheet(
            "padding:4px; background:#20303a; color:#dde;")
        layout.addWidget(self.health_label)
        try:
            from qtpy.QtCore import QTimer
            QTimer.singleShot(0, self._update_health)
        except Exception:
            pass

        widget.setLayout(layout)
        return widget

    # ---------------------------------------------------------------- re-run
    def _watcher_db(self):
        """The node's watcher database, resolved the same way the watcher
        resolves it (config db_path first) -- never the class default.

        Raises RuntimeError when the file is not there: opening WatcherDB on a
        missing path CREATES an empty database, and every button that used
        this would then have read or written that empty decoy without a word.
        Only a pass of the watcher creates the database (the automatic
        watcher, "Run the pipeline now" / Run Once, or a "Run chosen videos"
        run). Every caller already catches and shows the error, which says
        what to do for the reason at hand (db_location.no_watcher_db_remedy:
        a file not made yet is made by one press of "Run the pipeline now",
        not by starting a watcher)."""
        from mousereach.watcher.db_location import (open_watcher_db_if_present,
                                                    no_watcher_db_remedy)
        db, why = open_watcher_db_if_present()
        if db is None:
            raise RuntimeError(f"{why} -- {no_watcher_db_remedy(why)}".rstrip(" -"))
        return db

    def _rerun_selected(self):
        """Mark ONE archived video for reprocessing, with a required reason.

        Workflow, not diagnostics: 'this video looks off, redo it' is a
        normal researcher action. The reason is stored on the row
        (mark_reason), so the reprocessor's two-way door will never
        auto-clear a deliberate human mark."""
        from pathlib import Path as _P
        fn = getattr(self, "_selected_file", None)
        if not fn:
            return
        stem = _P(fn).stem
        try:
            db = self._watcher_db()
            row = db.get_video(stem)
        except Exception as e:
            QMessageBox.warning(self, "Re-run video",
                                f"Could not open the pipeline database: {e}")
            return
        if row is None:
            QMessageBox.information(
                self, "Re-run video",
                f"{stem}\n\nThis computer is not managing that video (it may "
                f"belong to another machine). Nothing was changed.")
            return
        # archived: ordinary "redo it". failed / unresolvable: retry after the
        # underlying problem is fixed, through the reset paths below.
        if row["state"] in ("failed", "unresolvable"):
            from mousereach.watcher.stopped import filed_results_present
            if not (row["state"] == "unresolvable" and filed_results_present(stem)):
                # A stopped video goes through the reset paths
                # (watcher/stopped.py), the same as the Stopped tab and the
                # terminal commands. WHY not the 'outdated' mark below: that
                # re-runs a FILED video from its filed folder, and a failed
                # video, or an unresolvable one with no filed results, has
                # none to re-run from.
                self._rerun_stopped_video(stem)
                return
            # An unresolvable video whose filed results ARE on disk is re-run
            # from them, as before (the mark below).
        elif row["state"] != "archived":
            QMessageBox.information(
                self, "Re-run video",
                f"{stem} is currently '{row['state']}' -- it is already "
                f"queued or mid-run. Nothing to do.")
            return
        # A publication lock record beside the filed results (set from any
        # machine) refuses as the row's own lock does.
        from mousereach.watcher.db import crystallized_refusal
        locked = crystallized_refusal(db, stem, "marked for a re-run")
        if locked:
            QMessageBox.information(self, "Re-run video",
                                    f"{locked}\n\nNothing was changed.")
            return
        reason, ok = QInputDialog.getText(
            self, "Re-run video",
            f"Why re-run {stem}?\n(Recorded with the mark; required.)")
        if not ok:
            return
        reason = (reason or "").strip()
        if not reason:
            QMessageBox.information(self, "Re-run video",
                                    "A reason is required -- nothing was changed.")
            return
        if QMessageBox.question(
                self, "Re-run video",
                f"Re-run {stem} through the pipeline?\n\n"
                f"It re-enters at segmentation on the existing tracking; its "
                f"current results are replaced when it finishes.\n\n"
                f"Reason: {reason}",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            db.force_state(stem, "outdated",
                           reprocess_scope="segmentation",
                           mark_reason=reason,
                           reason=f"dashboard re-run: {reason}")
            QMessageBox.information(
                self, "Re-run video",
                f"{stem} is marked for reprocessing. The auto-processor picks "
                f"it up on its next pass.")
        except Exception as e:
            QMessageBox.warning(self, "Re-run video", f"Could not mark it: {e}")

    # ------------------------------------------------------------- health
    def _update_health(self):
        from mousereach.watcher.health import health_report
        try:
            db = self._watcher_db()
        except Exception:
            db = None
        try:
            self.health_label.setText("\n".join(health_report(db)))
        except Exception:
            pass
        # The stopped table reads a copy of the same database (stopped.py).
        self._update_stopped(db)

    def _restart_watcher_clicked(self):
        if QMessageBox.question(
                self, "Restart the auto-processor",
                "Stop the background auto-processor and start a fresh one?\n\n"
                "In-flight work is safe (the pipeline re-picks it); the first "
                "scan afterwards is slower.",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        from mousereach.watcher.health import restart_watcher
        ok, msg = restart_watcher()
        (QMessageBox.information if ok else QMessageBox.warning)(
            self, "Restart the auto-processor", msg)
        self._update_health()

    # ------------------------------------------------------------- stopped
    def _build_stopped_tab(self) -> QWidget:
        """Every video this machine's pipeline has stopped working on, with
        its reason, read from the watcher database (watcher/stopped.py).

        WHY a table of its own: a failed or unresolvable video is in no
        review queue, and the overview finds videos by the folders they sit
        in -- a stopped video whose file is in no scanned folder could not be
        seen or selected anywhere, and its reason was only in a terminal."""
        widget = QWidget()
        lay = QVBoxLayout(widget)
        lay.addWidget(short_note(
            "Videos the pipeline on THIS computer has stopped working on.",
            "Videos the pipeline on THIS computer has stopped working on. 'failed': "
            "a step went wrong and its automatic retries are used up -- fix the cause "
            "in the reason, then press Re-run. 'unresolvable': this computer has no "
            "file for it, usually because another computer holds it or a person set "
            "it aside on purpose; Re-run takes it back only when its file is here. "
            "Rows a person decided are settled (mousereach-watch-unresolvable "
            "--decide) are not listed here: nothing is left to do on them. "
            "Other computers' failed videos are counted in the \"Needs your attention\" "
            "section of this dashboard.",
            "Stopped: needs a person"))
        self.stopped_table = QTableWidget()
        self.stopped_table.setColumnCount(4)
        self.stopped_table.setHorizontalHeaderLabels(["Video", "State", "Since", "Why"])
        self.stopped_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.stopped_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.stopped_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.stopped_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.stopped_table, 1)
        row = QHBoxLayout()
        rerun = QPushButton("Re-run selected")
        rerun.setToolTip(
            "Failed: restart it at the step its files allow, with its automatic "
            "retries given back (the same as mousereach-watch-reprocess). "
            "Unresolvable: take it back when its file is on this computer (the same "
            "as mousereach-watch-unresolvable --retry). It always reads the video "
            "again first, so a video the watcher has already retried is left alone.")
        rerun.clicked.connect(self._rerun_stopped)
        row.addWidget(rerun)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(lambda: self._update_stopped())
        row.addWidget(refresh)
        row.addStretch()
        lay.addLayout(row)
        self.stopped_note = QLabel("")
        self.stopped_note.setWordWrap(True)
        lay.addWidget(self.stopped_note)
        return widget

    def _update_stopped(self, db=None):
        """Fill the stopped table from a COPY of the watcher database
        (stopped.read_stopped; about a second for a large database). Never
        raises: an unreadable database is said in the table's note."""
        table = getattr(self, "stopped_table", None)
        note = getattr(self, "stopped_note", None)
        try:
            from mousereach.watcher.stopped import read_stopped
            if db is None:
                db = self._watcher_db()
            rows = read_stopped(db=db)
        except Exception as e:
            self._stopped_rows = []
            if note is not None:
                note.setText(f"Stopped videos could not be read: {e}")
            if table is not None:
                table.setRowCount(0)
            return
        self._stopped_rows = rows
        # The table is "needs a person": rows a person decided are settled
        # are counted in the note below, not listed (stopped.decide).
        from mousereach.watcher.stopped import waiting
        n_decided = len(rows) - len(waiting(rows))
        rows = waiting(rows)
        if table is not None:
            table.setColumnCount(4)
            table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                label = stage_label(r["state"])[0]
                cells = [r["video_id"], label, (r.get("since") or "")[:19], r["reason"]]
                for j, text in enumerate(cells):
                    item = QTableWidgetItem(str(text))
                    item.setToolTip(f"{r['reason']}\n\nWhat to do: {r['what_to_do']}")
                    if j == 0:
                        item.setData(Qt.UserRole, r["video_id"])
                    table.setItem(i, j, item)
        if note is not None:
            n_failed = sum(1 for r in rows if r["state"] == "failed")
            text = (f"{len(rows)} stopped video(s), {n_failed} failed."
                    if rows else "No stopped videos on this computer.")
            if n_decided:
                text += (f" {n_decided} more row(s) were decided by a person and need "
                         f"nothing (mousereach-watch-unresolvable --list shows them).")
            note.setText(text)
        update = getattr(self, "_update_overview_table", None)
        if update is not None and hasattr(self, "overview_table"):
            try:
                update()
            except Exception:
                pass

    def _rerun_stopped(self):
        """Re-run the video selected in the stopped table, through the
        existing reset paths (stopped.rerun reads the live row first)."""
        table = getattr(self, "stopped_table", None)
        sel = table.selectedItems() if table is not None else []
        if not sel:
            QMessageBox.information(self, "Re-run", "Select a video in the table first.")
            return
        vid = table.item(sel[0].row(), 0).data(Qt.UserRole)
        self._rerun_stopped_video(vid)

    def _rerun_stopped_video(self, video_id: str):
        from mousereach.watcher.stopped import filed_results_present, rerun
        try:
            db = self._watcher_db()
            row = db.get_video(video_id) or {}
            if row.get("state") == "unresolvable" and filed_results_present(video_id):
                # Filed results on disk: re-run from them, as the overview's
                # Re-run video button does (it asks why).
                self._selected_file = f"{video_id}.mp4"
                self._rerun_selected()
                self._update_stopped()
                return
            ok, msg = rerun(db, video_id)
            if not ok and msg.startswith("Choose the step"):
                # Its files are not on this computer: a person names the step,
                # as mousereach-watch-reprocess --from-step does.
                step, chosen = QInputDialog.getItem(
                    self, "Re-run", msg + "\n\nRestart it at:",
                    list(db.RESET_STEP_CHOICES), 0, False)
                if not chosen:
                    return
                ok, msg = rerun(db, video_id, from_step=step)
        except Exception as e:
            ok, msg = False, f"Could not re-run {video_id}: {e}"
        QMessageBox.information(self, "Re-run", msg)
        self._update_stopped()

    # ------------------------------------------------------------- pub lock
    def _build_lock_tab(self) -> QWidget:
        """Freeze a dataset for a paper: locked videos are never reprocessed
        until unlocked. Workflow (a scientist's deliberate act), so it is a
        tab with buttons."""
        widget = QWidget()
        lay = QVBoxLayout(widget)
        lay.addWidget(short_note(
            "Lock a cohort's finished videos so nothing reprocesses them.",
            "Lock a cohort's finished videos so NOTHING ever reprocesses them "
            "-- freeze the exact numbers behind a paper. Nothing is deleted, "
            "and unlocking allows reprocessing again.",
            "Publication lock"))

        row = QHBoxLayout()
        row.addWidget(QLabel("Cohort:"))
        self._lock_cohort_edit = QLineEdit()
        self._lock_cohort_edit.setPlaceholderText("e.g. CNT03")
        row.addWidget(self._lock_cohort_edit)
        row.addWidget(QLabel("Label:"))
        self._lock_label_edit = QLineEdit()
        self._lock_label_edit.setPlaceholderText("e.g. PAPER_2026")
        row.addWidget(self._lock_label_edit)
        lay.addLayout(row)

        lock_btn = QPushButton("Lock this cohort's archived videos")
        lock_btn.setStyleSheet("background:#16405a; color:white; font-weight:bold;")
        lock_btn.setToolTip(
            "Every ARCHIVED video whose animal ID contains the cohort text is "
            "locked under the label. Locked videos are skipped by every "
            "reprocessing path until unlocked.")
        lock_btn.clicked.connect(self._lock_cohort)
        lay.addWidget(lock_btn)

        unlock_btn = QPushButton("Unlock a label (allow reprocessing again)")
        unlock_btn.setToolTip(
            "Unlocks every video locked under the Label text above.")
        unlock_btn.clicked.connect(self._unlock_label)
        lay.addWidget(unlock_btn)

        self._locks_view = QTextEdit()
        self._locks_view.setReadOnly(True)
        lay.addWidget(QLabel("Current locks:"))
        lay.addWidget(self._locks_view, 1)
        refresh = QPushButton("Refresh lock list")
        refresh.clicked.connect(self._refresh_locks)
        lay.addWidget(refresh)
        QTimer.singleShot(400, self._refresh_locks)
        return widget

    def _refresh_locks(self):
        try:
            db = self._watcher_db()
            rows = db.get_videos_in_state("crystallized")
        except Exception as e:
            self._locks_view.setPlainText(f"(could not read locks: {e})")
            return
        by_label = {}
        for v in rows:
            by_label.setdefault(v.get("crystallized_label") or "(no label)", []).append(v)
        if not by_label:
            self._locks_view.setPlainText("No locked videos on this computer.")
            return
        lines = []
        for label in sorted(by_label):
            vs = by_label[label]
            lines.append(f"{label}: {len(vs)} video(s), locked "
                         f"{(vs[0].get('crystallized_at') or '?')[:10]} "
                         f"by {vs[0].get('crystallized_by') or '?'}")
        self._locks_view.setPlainText("\n".join(lines))

    def _lock_allowed_here(self) -> bool:
        """Refuse a lock or unlock on a machine that does not file videos
        (pipeline/versions.py publication_lock_gate says why); show the
        caveat when one applies."""
        from mousereach.pipeline.versions import publication_lock_gate
        allowed, note = publication_lock_gate()
        if not allowed:
            QMessageBox.warning(self, "Publication Lock", note)
            return False
        if note:
            QMessageBox.information(self, "Publication Lock", note)
        return True

    def _lock_cohort(self):
        cohort = self._lock_cohort_edit.text().strip()
        label = self._lock_label_edit.text().strip()
        if not cohort or not label:
            QMessageBox.information(self, "Publication Lock",
                                    "Enter both a cohort and a label.")
            return
        if not self._lock_allowed_here():
            return
        try:
            db = self._watcher_db()
            candidates = [v for v in db.get_videos_in_state("archived")
                          if cohort.upper() in (v.get("animal_id") or "").upper()]
        except Exception as e:
            QMessageBox.warning(self, "Publication Lock",
                                f"Could not read the pipeline database: {e}")
            return
        if not candidates:
            QMessageBox.information(
                self, "Publication Lock",
                f"No archived videos on this computer match cohort "
                f"'{cohort}'. Nothing was locked.")
            return
        if QMessageBox.question(
                self, "Publication Lock",
                f"Lock {len(candidates)} archived video(s) of cohort "
                f"'{cohort}' under label '{label}'?\n\nThey will never be "
                f"reprocessed until the label is unlocked.",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            from mousereach.pipeline.versions import crystallize_videos
            failures = []
            n = crystallize_videos(db, cohort=cohort, label=label, failures=failures)
            msg = f"Locked {n} video(s) under '{label}'."
            if failures:
                msg += (f"\n\nNOT locked ({len(failures)}):\n"
                        + "\n".join(f"{v}: {w}" for v, w in failures[:20]))
            QMessageBox.information(self, "Publication Lock", msg)
        except Exception as e:
            QMessageBox.warning(self, "Publication Lock", f"Lock failed: {e}")
        self._refresh_locks()

    def _unlock_label(self):
        label = self._lock_label_edit.text().strip()
        if not label:
            QMessageBox.information(self, "Publication Lock",
                                    "Enter the label to unlock.")
            return
        if not self._lock_allowed_here():
            return
        if QMessageBox.question(
                self, "Publication Lock",
                f"Unlock every video under label '{label}'? They become "
                f"eligible for reprocessing again.",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            from mousereach.pipeline.versions import uncrystallize_videos
            db = self._watcher_db()
            failures = []
            n = uncrystallize_videos(db, label=label, failures=failures)
            msg = f"Unlocked {n} video(s)."
            if failures:
                msg += (f"\n\nSTILL LOCKED ({len(failures)}):\n"
                        + "\n".join(f"{v}: {w}" for v, w in failures[:20]))
            QMessageBox.information(self, "Publication Lock", msg)
        except Exception as e:
            QMessageBox.warning(self, "Publication Lock", f"Unlock failed: {e}")
        self._refresh_locks()

    def _build_details_tab(self) -> QWidget:
        """Build file details tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # File selector
        selector_layout = QHBoxLayout()
        selector_layout.addWidget(QLabel("Select file:"))
        self.file_combo = QComboBox()
        self.file_combo.currentTextChanged.connect(self._on_file_selected)
        selector_layout.addWidget(self.file_combo)
        layout.addLayout(selector_layout)

        # Details text
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        layout.addWidget(self.details_text)

        widget.setLayout(layout)
        return widget

    def _build_stats_tab(self) -> QWidget:
        """Build statistics tab."""
        widget = QWidget()
        layout = QVBoxLayout()

        # Statistics labels
        self.stats_text = QLabel("")
        self.stats_text.setWordWrap(True)
        self.stats_text.setStyleSheet("font-family: monospace; font-size: 10px;")
        layout.addWidget(self.stats_text)

        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def _rebuild_stage_filter(self):
        """Keep 'Filter by stage' in sync with what the Stage column can show.

        The menu is the meaningful GROUPS (Needs attention, In progress, ...) plus
        one entry per stage actually present in the data, labelled with the SAME
        words the Stage column uses. Generating that second half from the data is
        the point: a hand-maintained list drifts, so a readout could appear in the
        column with no way to filter to it -- and the group labels ("Done (final
        output)") did not even match the column's wording ("Final output (done)").
        Deriving both from stage_label() makes the mismatch impossible.
        """
        if not hasattr(self, "stage_filter"):
            return
        present = {}
        for info in self.all_files.values():
            s = info.get("current_stage")
            if s:
                present[s] = present.get(s, 0) + 1

        mapping = {label: states for label, states in STAGE_FILTERS}
        entries = [label for label, _ in STAGE_FILTERS]
        for state in sorted(present, key=lambda s: -present[s]):
            label = f"Only: {stage_label(state)[0]}"
            if label not in mapping:
                mapping[label] = {state}
                entries.append(label)

        self._stage_filter_map = mapping
        prev = self.stage_filter.currentText()
        self.stage_filter.blockSignals(True)
        self.stage_filter.clear()
        self.stage_filter.addItems(entries)
        self.stage_filter.setCurrentIndex(entries.index(prev) if prev in entries else 0)
        self.stage_filter.blockSignals(False)

    def _refresh_data(self):
        """Refresh data from index (fast): the summary always, and the
        per-video table and statistics only once their section has been
        opened (until then they are not drawn at all)."""
        self.all_files = self.adapter.scan()
        if not isinstance(self.adapter, FolderScanAdapter):
            import time as _time
            self._scan_finished = True      # a database / index adapter is read at once
            self._scan_finished_at = _time.time()
            self._start_attention_count()   # no scan worker here to count for the title
        self._fill_projects()
        self._update_summary()
        if not getattr(self, "_details_built", False):
            return
        self._rebuild_stage_filter()
        self._update_overview_table()
        self._update_file_combo()
        self._update_statistics()

    def _rebuild_index(self):
        """Rebuild the pipeline index from scratch (folder-index mode only)."""
        # In watcher-DB mode there is no folder index to rebuild -- the daemon
        # maintains the database. Just refresh (and point at Import archive).
        if isinstance(self.adapter, WatcherAdapter):
            show_info("This dashboard reads the live tracking database -- there is "
                      "no folder index to rebuild. Use Refresh to reload, or "
                      "'Import archive' to add older videos.")
            self._refresh_data()
            return

        show_info("Rebuilding index... This may take a moment.")

        def progress(current, total, message):
            # Could update a progress bar here
            pass

        try:
            stats = self.adapter.rebuild_index(progress)
            n = stats.get('videos_found', 0) if isinstance(stats, dict) else 0
            folders = stats.get('folders_scanned', 0) if isinstance(stats, dict) else 0
            show_info(f"Index rebuilt: {n} videos in {folders} folders")
            self._refresh_data()
        except Exception as e:
            show_error(f"Failed to rebuild index: {e}")

    def _check_versions(self, quiet: bool = False):
        """Fill the Version column by comparing each video against the shipped
        algorithm versions. The manifest scan is slow (archive-wide, ~30s), so it
        runs on a background thread and the column updates when it finishes.
        ``quiet``: the automatic read when the per-video table is first opened
        (no pop-ups unless it fails)."""
        adapter = self.adapter
        self._versions_quiet = quiet
        if not hasattr(adapter, "_ensure_version_data"):
            if not quiet:
                show_info("Version check needs the watcher database (not available here).")
            return
        if getattr(self, "_version_thread", None) and self._version_thread.is_alive():
            if not quiet:
                show_info("Version check already running...")
            return
        if not quiet:
            show_info("Checking versions -- scanning the archive (~30s)...")
        worker = _VersionCheckWorker()
        worker.done.connect(self._on_versions_ready)
        self._version_worker = worker  # keep a reference

        import threading

        def job():
            try:
                adapter._ensure_version_data(force=True)
                self._version_error = None
            except Exception as e:
                # Don't swallow: a silent failure here leaves the Version column
                # stuck at "?" with no hint as to why.
                self._version_error = str(e)
            worker.done.emit()

        self._version_thread = BusyThread(target=job, daemon=True, name="version-check",
            reason="checking versions")
        self._version_thread.start()

    def _on_versions_ready(self):
        if getattr(self, "_version_error", None):
            show_error(f"Version check failed: {self._version_error}")
            return
        self._update_overview_table()
        if getattr(self, "_versions_quiet", False):
            return
        try:
            statuses = [self.adapter.version_status_for(f) for f in self.all_files]
            show_info(
                f"Versions: {statuses.count('current')} current, "
                f"{statuses.count('outdated')} outdated, "
                f"{statuses.count('unknown')} unknown."
            )
        except Exception:
            pass

    def _reprocess_outdated(self):
        """Mark every out-of-date video for reprocessing (the watcher then brings
        them current). The scan reads every archived manifest (~30s over the NAS),
        so it runs on a background thread."""
        if getattr(self, "_reproc_thread", None) and self._reproc_thread.is_alive():
            show_info("Reprocess check already running...")
            return
        try:
            # The live database (config db_path first). WHY: this used the
            # default <processing_root>/watcher.db, which on a node with a
            # db_path override is a decoy -- the videos were marked out of date
            # in a file the watcher never reads.
            db = self._watcher_db()
        except Exception as e:
            show_error(f"Could not open the database: {e}")
            return
        show_info("Finding out-of-date videos (scanning the archive, ~30s)...")
        worker = _BackfillWorker()  # reuse: done(dict)
        worker.done.connect(self._on_reprocess_done)
        self._reproc_worker = worker

        import threading

        def job():
            try:
                from mousereach.watcher.reprocessor import ReprocessingScanner
                res = ReprocessingScanner(db, Paths.NAS_ROOT).scan(mark_outdated=True)
            except Exception as e:
                res = {"error": str(e)}
            worker.done.emit(res)

        self._reproc_thread = BusyThread(target=job, daemon=True, name="reprocess-scan",
            reason="looking for videos to reprocess")
        self._reproc_thread.start()

    def _on_reprocess_done(self, res: dict):
        if res.get("error"):
            show_error(f"Could not mark outdated videos: {res['error']}")
            return
        n = res.get("outdated", 0)
        if n:
            show_info(f"Marked {n} video(s) for reprocessing. Start the watcher "
                      f"(Watcher Control tab) to bring them current.")
        else:
            show_info("No archived videos are out of date -- nothing to reprocess.")
        self._refresh_data()

    def _retire_completed_collages(self):
        """Retire raw collages whose offspring have ALL made it through the whole
        pipeline (version-current + review-clean) to ultimate storage. Dry-runs
        first (background, ~2 full pipeline scans), asks to confirm, then moves."""
        if getattr(self, "_retire_thread", None) and self._retire_thread.is_alive():
            show_info("Retirement check already running...")
            return
        show_info("Finding fully-completed collages (scanning the pipeline, ~1-2 min)...")
        worker = _BackfillWorker()
        worker.done.connect(self._on_retire_dryrun_done)
        self._retire_worker = worker

        import threading

        def job():
            try:
                from mousereach.video_prep.core.collage_provenance import (
                    retire_completed_collages, build_downstream_index, build_complete_stems)
                downstream = build_downstream_index()
                complete = build_complete_stems()
                res = retire_completed_collages(
                    Paths.MULTI_ANIMAL_SOURCE, downstream,
                    complete_stems=complete, dry_run=True)
            except Exception as e:
                res = {"error": str(e)}
            worker.done.emit(res)

        self._retire_thread = BusyThread(target=job, daemon=True, name="retire-dryrun",
            reason="previewing a retirement")
        self._retire_thread.start()

    def _on_retire_dryrun_done(self, res: dict):
        if res.get("error"):
            show_error(f"Could not check for completed collages: {res['error']}")
            return
        n = res.get("retired", 0)
        if not n:
            show_info("No collages are fully complete yet -- nothing to retire. "
                      "(A collage retires only once every one of its single-mouse "
                      "videos is in the final output, current, and review-clean.)")
            return
        from qtpy.QtWidgets import QMessageBox
        dest = res.get("dest", "Analyzed/Multi-Animal")
        kept = res.get("not_complete", 0)
        ok = QMessageBox.question(
            self,
            "Retire completed collages",
            f"{n} collage(s) have every single-mouse child fully through the "
            f"pipeline.\n\nMove them (plus a completion manifest) to:\n{dest}\n\n"
            f"The backup watcher picks them up automatically. {kept} cropped "
            f"collage(s) with children still in flight will stay put. Nothing is "
            f"deleted -- the move is reversible.\n\nProceed?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ok != QMessageBox.Yes:
            return
        show_info(f"Retiring {n} collage(s)...")
        worker = _BackfillWorker()
        worker.done.connect(self._on_retire_done)
        self._retire_move_worker = worker

        import threading

        def job():
            try:
                from mousereach.video_prep.core.collage_provenance import (
                    retire_completed_collages, build_downstream_index, build_complete_stems)
                downstream = build_downstream_index()
                complete = build_complete_stems()
                r = retire_completed_collages(
                    Paths.MULTI_ANIMAL_SOURCE, downstream,
                    complete_stems=complete, dry_run=False)
            except Exception as e:
                r = {"error": str(e)}
            worker.done.emit(r)

        self._retire_move_thread = BusyThread(target=job, daemon=True, name="retire-move",
            reason="retiring videos")
        self._retire_move_thread.start()

    def _on_retire_done(self, res: dict):
        if res.get("error"):
            show_error(f"Retirement failed: {res['error']}")
            return
        show_info(f"Retired {res.get('retired', 0)} collage(s) to {res.get('dest', '')}. "
                  f"The backup watcher will copy them on its next cycle.")
        self._refresh_data()

    def _open_redo_recording(self):
        """Forget replaced recordings (dashboard/redo_recording.py)."""
        from mousereach.dashboard.redo_recording import RedoRecordingDialog
        self._redo_dialog = RedoRecordingDialog(self, on_forgotten=self._refresh_data)
        self._redo_dialog.setModal(True)
        self._redo_dialog.show()

    def _import_archive(self):
        """Register every archived video into the tracking DB (background) so the
        dashboard shows the full corpus + reprocess reaches it. Idempotent."""
        if getattr(self, "_backfill_thread", None) and self._backfill_thread.is_alive():
            show_info("Import already running...")
            return
        try:
            # The live database, and never a new empty one (see _watcher_db).
            db = self._watcher_db()
        except Exception as e:
            show_error(f"Could not open the database: {e}")
            return
        show_info("Importing the archive into the database -- scanning (~30s)...")
        worker = _BackfillWorker()
        worker.done.connect(self._on_backfill_done)
        self._backfill_worker = worker

        import threading

        def job():
            try:
                from mousereach.watcher.backfill import backfill_archive
                res = backfill_archive(db, Paths.ANALYZED_OUTPUT)
            except Exception as e:
                res = {"error": str(e)}
            worker.done.emit(res)

        self._backfill_thread = BusyThread(target=job, daemon=True, name="archive-backfill",
            reason="filing videos in the archive")
        self._backfill_thread.start()

    def _on_backfill_done(self, res: dict):
        if res.get("error"):
            show_error(f"Import failed: {res['error']}")
            return
        show_info(
            f"Imported archive: {res.get('new', 0)} newly added, "
            f"{res.get('existing', 0)} already known, {res.get('errors', 0)} errors."
        )
        self._refresh_data()

    def _open_setup(self):
        """Open "Set up this computer" from the dashboard."""
        try:
            from mousereach.setup.setup_widget import SetupWindow
            self._setup_window = SetupWindow(self, self.viewer)  # keep a ref
            self._setup_window.show()
        except Exception as e:
            show_error(f"Could not open Setup: {e}")

    def _update_overview_table(self):
        """Update the overview table with validation status columns."""
        # Filter out unsupported tray types (F) - they shouldn't clutter the view
        # The folders' view plus each stopped video's watcher-row state
        # (watcher/stopped.py): the Failed filter must show every failed
        # video, also one whose file is in no scanned folder.
        from mousereach.watcher.stopped import matches, merge_row_states
        merged = merge_row_states(self.all_files, getattr(self, "_stopped_rows", None) or [])
        # The tray types the pipeline does not support are not listed (the
        # summary and Statistics count them). A recording already fully cut IS
        # listed, with its cutting progress: the table is where it is retired.
        # The summary does not count it (its videos are counted); the line
        # under the summary says so (summary.scope_note).
        filtered_files = {
            k: v for k, v in merged.items()
            if summary_mod.tray_listed_in_table(v)
        }

        # Apply stage filter (plain-language groups -> sets of raw states)
        stage_filter = self.stage_filter.currentText() if hasattr(self, 'stage_filter') else "All videos"
        # Instance map first: it carries the per-stage entries built from the data
        # by _rebuild_stage_filter(); the module map only has the static groups.
        _states = getattr(self, '_stage_filter_map', _STAGE_FILTER_MAP).get(stage_filter)
        if _states is not None:
            filtered_files = {k: v for k, v in filtered_files.items()
                              if matches(v, _states)}

        # Apply "needs review" filter
        if hasattr(self, 'show_needs_review') and self.show_needs_review.isChecked():
            filtered_files = {k: v for k, v in filtered_files.items()
                            if v.get("seg_status") == "needs_review"
                            or v.get("reach_status") == "needs_review"
                            or v.get("outcome_status") == "needs_review"
                            or v.get("status") == "needs_review"
                            or "NeedsReview" in v.get("current_stage", "")}

        self.overview_table.setRowCount(len(filtered_files))

        def status_item(status: str, step: str = "") -> QTableWidgetItem:
            """Create a color-coded status item."""
            # Use emoji for compact display
            if status == "validated":
                item = QTableWidgetItem("✓")
                item.setBackground(QBrush(QColor(76, 175, 80)))  # Green
                item.setForeground(QBrush(QColor(255, 255, 255)))
                item.setToolTip(f"{status} - Review complete")
            elif status == "needs_review":
                item = QTableWidgetItem("⏳")
                item.setBackground(QBrush(QColor(255, 165, 0)))  # Orange
                item.setToolTip(f"{status} - Click to open {step} review tool")
            elif status == "auto_approved":
                item = QTableWidgetItem("⚡")
                item.setBackground(QBrush(QColor(173, 216, 230)))  # Light blue
                item.setToolTip(f"{status} - Click to verify in {step} review tool")
            elif status == "pending":
                item = QTableWidgetItem("-")
                item.setForeground(QBrush(QColor(128, 128, 128)))  # Gray
                item.setToolTip(f"Not yet processed")
            else:
                item = QTableWidgetItem("?")
                item.setToolTip(status)
            item.setTextAlignment(Qt.AlignCenter)
            return item

        for row, (filename, info) in enumerate(sorted(filtered_files.items())):
            # File name
            name_item = QTableWidgetItem(filename)
            self.overview_table.setItem(row, 0, name_item)

            # Current stage -- plain-language label + explanation tooltip
            current_stage = info.get("current_stage", "Unknown")
            _label, _tip, _cat = stage_label(current_stage)
            # A collage still sitting in the intake folder may already be cropped:
            # its offspring exist downstream. Tell the truth from the rollup rather
            # than a blind "needs cropping".
            _crop = info.get("crop_state")
            if current_stage == "raw_collage" and _crop:
                _n = info.get("offspring_present", 0)
                _m = info.get("offspring_expected", 0)
                _done = info.get("offspring_complete", 0)
                if info.get("offspring_all_complete"):
                    _label = f"Fully processed ({_done}/{_m}) -- ready for cold storage"
                    _tip = ("Every single-mouse child of this collage has made it "
                            "through the entire pipeline into the final Analyzed "
                            "output. The raw collage is ready to retire to ultimate "
                            "storage (and the backup NAS). Its file still sits in intake.")
                    _cat = "done"
                elif _crop == "cropped":
                    _label = f"Cropped ({_done}/{_m} done, {_n}/{_m} in pipeline)"
                    _tip = ("Cropped -- all single-mouse videos exist downstream, "
                            f"but only {_done}/{_m} have finished the pipeline; the "
                            "rest are still processing or held in review. Stays in "
                            "intake until every child is done.")
                    _cat = "busy"
                elif _crop == "partial":
                    _label = f"Partly cropped ({_n}/{_m} offspring)"
                    _tip = (f"{_n} of {_m} single-mouse videos exist downstream; "
                            "the rest are missing -- cropping is incomplete.")
                    _cat = "act"
            stage_item = QTableWidgetItem(_label)
            stage_item.setToolTip(f"{_tip}  (state: {current_stage})")
            _sc = _STAGE_CATEGORY_COLOR.get(_cat)
            if _sc is not None:
                stage_item.setForeground(QBrush(_sc))
            self.overview_table.setItem(row, 1, stage_item)

            # Tray type (P/E/F) - highlight unsupported in red
            tray_type = info.get("tray_type", "?")
            tray_supported = info.get("tray_supported", True)
            tray_item = QTableWidgetItem(tray_type if tray_type else "?")
            tray_item.setTextAlignment(Qt.AlignCenter)
            if not tray_supported:
                tray_item.setBackground(QBrush(QColor(244, 67, 54)))  # Red
                tray_item.setForeground(QBrush(QColor(255, 255, 255)))
                tray_item.setToolTip("UNSUPPORTED - Use mousereach-reject-tray to move")
            else:
                tray_item.setToolTip("Pillar tray (supported)")
            self.overview_table.setItem(row, 2, tray_item)

            # DLC (pose tracking) status -- done + which model in the tooltip
            dlc_item = status_item(info.get("dlc_status", "pending"), "DLC")
            if info.get("dlc_status") == "validated":
                dlc_model = getattr(self.adapter, "dlc_model_for", lambda v: None)(filename)
                dlc_item.setToolTip(
                    f"DLC done.  Model: {dlc_model}" if dlc_model
                    else "DLC done.  (Run 'Check versions' to show the model.)"
                )
            self.overview_table.setItem(row, 3, dlc_item)

            # Seg status (color-coded, clickable to launch review)
            seg_item = status_item(info.get("seg_status", "pending"), "Segmentation")
            seg_item.setData(Qt.UserRole, filename)  # Store video_id for click handler
            seg_item.setData(Qt.UserRole + 1, "seg")  # Store step type
            self.overview_table.setItem(row, 4, seg_item)

            # Reach status (color-coded, clickable to launch review)
            reach_item = status_item(info.get("reach_status", "pending"), "Reach")
            reach_item.setData(Qt.UserRole, filename)  # Store video_id
            reach_item.setData(Qt.UserRole + 1, "reach")  # Store step type
            self.overview_table.setItem(row, 5, reach_item)

            # Outcome status (color-coded, clickable to launch review)
            outcome_item = status_item(info.get("outcome_status", "pending"), "Outcome")
            outcome_item.setData(Qt.UserRole, filename)  # Store video_id
            outcome_item.setData(Qt.UserRole + 1, "outcome")  # Store step type
            self.overview_table.setItem(row, 6, outcome_item)

            # Archive ready
            archive_ready = info.get("archive_ready", False)
            archive_item = QTableWidgetItem("Y" if archive_ready else "-")
            if archive_ready:
                archive_item.setBackground(QBrush(QColor(33, 150, 243)))  # Blue
                archive_item.setForeground(QBrush(QColor(255, 255, 255)))
            archive_item.setTextAlignment(Qt.AlignCenter)
            archive_item.setToolTip("Ready for archive" if archive_ready else "Not ready")
            self.overview_table.setItem(row, 7, archive_item)

            # Ground truth - show which types exist (S=seg, R=reach, O=outcome)
            gt_types = []
            for gt_file in info["ground_truths"]:
                if "_seg_ground_truth" in gt_file:
                    gt_types.append("S")
                elif "_reach_ground_truth" in gt_file:
                    gt_types.append("R")
                elif "_outcome_ground_truth" in gt_file:
                    gt_types.append("O")
            gt_str = " ".join(gt_types) if gt_types else "-"
            gt_item = QTableWidgetItem(gt_str)
            gt_item.setTextAlignment(Qt.AlignCenter)
            if gt_types:
                gt_item.setToolTip(f"Ground truth: {', '.join(info['ground_truths'])}")
            self.overview_table.setItem(row, 8, gt_item)

            # Review status: triage / deep-review holds, or a saved human review
            rs = info.get("review_status", "none")
            if rs == "triage":
                review_item = QTableWidgetItem("Triage")
                review_item.setBackground(QBrush(QColor(255, 165, 0)))  # Orange
                review_item.setToolTip("Held -- waiting on triage review")
            elif rs == "deep_review":
                review_item = QTableWidgetItem("Deep")
                review_item.setBackground(QBrush(QColor(244, 67, 54)))  # Red
                review_item.setForeground(QBrush(QColor(255, 255, 255)))
                review_item.setToolTip("Held -- waiting on re-segmentation (bad cuts / escalated)")
            elif rs == "reviewed":
                review_item = QTableWidgetItem("✓")
                review_item.setBackground(QBrush(QColor(76, 175, 80)))  # Green
                review_item.setForeground(QBrush(QColor(255, 255, 255)))
                review_item.setToolTip("Human review saved")
            else:
                review_item = QTableWidgetItem("-")
                review_item.setForeground(QBrush(QColor(128, 128, 128)))
                review_item.setToolTip("Nothing to review")
            review_item.setTextAlignment(Qt.AlignCenter)
            self.overview_table.setItem(row, 9, review_item)

            # Version currency vs the shipped algo versions (filled by Check versions)
            vs = getattr(self.adapter, "version_status_for", lambda v: "unknown")(filename)
            if vs == "current":
                version_item = QTableWidgetItem("Current")
                version_item.setBackground(QBrush(QColor(76, 175, 80)))  # Green
                version_item.setForeground(QBrush(QColor(255, 255, 255)))
                version_item.setToolTip("Up to date with the shipped algorithm versions")
            elif vs == "outdated":
                version_item = QTableWidgetItem("Outdated")
                version_item.setBackground(QBrush(QColor(255, 165, 0)))  # Orange
                version_item.setToolTip("Older than the shipped versions -- reprocess to bring it current")
            else:
                version_item = QTableWidgetItem("?")
                version_item.setForeground(QBrush(QColor(128, 128, 128)))
                version_item.setToolTip("Click 'Check versions' to compare against the shipped versions")
            version_item.setTextAlignment(Qt.AlignCenter)
            self.overview_table.setItem(row, 10, version_item)

            # Last update (date only, compact)
            if info["timestamps"]:
                last_time = max(info["timestamps"].values())
                # Extract just the date part (YYYY-MM-DD)
                last_item = QTableWidgetItem(last_time[:10])
            else:
                last_item = QTableWidgetItem("-")
            self.overview_table.setItem(row, 11, last_item)

    def _update_file_combo(self):
        """Update file selector combo box (legacy File Details tab). No-op now that
        File Details opens per-selection from the overview and the combo isn't built."""
        if not hasattr(self, "file_combo"):
            return
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        self.file_combo.addItems(sorted(self.all_files.keys()))
        self.file_combo.blockSignals(False)

        if len(self.all_files) > 0:
            self._on_file_selected(list(self.all_files.keys())[0])

    def _on_file_selected(self, filename: str):
        """Handle file selection."""
        if filename and filename in self.all_files:
            summary = self.adapter.get_file_summary(filename)
            self.details_text.setText(summary)

    def _on_overview_selection(self):
        """Selecting a row in the overview table enables the File Details button
        and remembers which file it points at."""
        row = self.overview_table.currentRow()
        name_item = self.overview_table.item(row, 0) if row >= 0 else None
        self._selected_file = name_item.text() if name_item else None
        if hasattr(self, "details_btn"):
            self.details_btn.setEnabled(bool(self._selected_file))
        if hasattr(self, "rerun_btn"):
            self.rerun_btn.setEnabled(bool(self._selected_file))

    def _show_file_details_dialog(self):
        """Open a dialog with the selected file's full details (was the old
        'File Details' tab; now opened per-selection from the overview)."""
        fn = getattr(self, "_selected_file", None)
        if not fn or fn not in self.all_files:
            return
        summary = self.adapter.get_file_summary(fn)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"File Details -- {fn}")
        dlg.resize(720, 520)
        lay = QVBoxLayout(dlg)
        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setText(summary)
        lay.addWidget(txt)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        lay.addWidget(bb)
        dlg.exec_()

    def _update_statistics(self):
        """Update statistics: a meaningful by-stage / review / version breakdown
        across the whole shown corpus (the old per-step validation counts only
        applied to videos currently sitting in Processing)."""
        from collections import Counter
        # The summary's rule: every video of every tray type, once; a recording
        # already fully cut is not a video here (its videos are counted).
        counted = {k: v for k, v in self.all_files.items()
                   if summary_mod.place_of(v) is not None}
        total = len(counted)
        state_counts = Counter(info.get("current_stage", "unknown") for info in counted.values())
        review_counts = Counter(info.get("review_status", "none") for info in counted.values())
        has_gt = sum(1 for info in counted.values() if info.get("ground_truths"))

        lines = [f"Total videos: {total}", "", "By stage:"]
        for state, n in sorted(state_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  {stage_label(state)[0]:24} {n}")

        lines += [
            "",
            "Review holds:",
            f"  Needs triage review:   {review_counts.get('triage', 0)}",
            f"  Needs re-segmentation: {review_counts.get('deep_review', 0)}",
            f"  Human review saved:    {review_counts.get('reviewed', 0)}",
            "",
            f"Ground truth files:      {has_gt}/{total}",
        ]

        # Version currency -- only once version data has been resolved (from the
        # version index, or the fallback scan behind 'Check versions').
        vs_fn = getattr(self.adapter, "version_status_for", None)
        if vs_fn is not None and getattr(self.adapter, "_version_status_map", None):
            vc = Counter(vs_fn(f) for f in counted)
            lines += [
                "",
                "Versions vs the shipped set:",
                f"  Current:   {vc.get('current', 0)}",
                f"  Outdated:  {vc.get('outdated', 0)}",
                f"  Unknown:   {vc.get('unknown', 0)}",
            ]

        self.stats_text.setText("\n".join(lines))

    def _on_status_cell_clicked(self, item: QTableWidgetItem):
        """Click a status cell: the Review cell opens the triage / deep review tool
        for that video (landing on its first held element); Seg/Reach/Outcome open
        the per-step review."""
        col = item.column()
        row = item.row()

        # Review column (9): open the review tool on this video's first held element
        if col == 9:
            name_item = self.overview_table.item(row, 0)
            if not name_item:
                return
            video_id = name_item.text()
            rtext = item.text()
            if rtext == "Triage":
                self._open_review_for_video(video_id, deep=False)
            elif rtext == "Deep":
                self._open_review_for_video(video_id, deep=True)
            return

        # Seg / Reach / Outcome columns (4, 5, 6): the per-step review launcher
        if col not in [4, 5, 6]:
            return
        status = item.toolTip()
        if status not in ["needs_review", "auto_approved"]:
            return
        video_id = item.data(Qt.UserRole)
        step = item.data(Qt.UserRole + 1)
        if not video_id or not step:
            return
        issue_location = self._find_first_issue(video_id, step)
        self._launch_review(video_id, step, jump_to=issue_location)

    def _open_review_for_video(self, video_id: str, deep: bool = False):
        """Open the triage (or deep) review tool on ONE video's bundle -- it lands
        on the first held/triaged element (triage_only walks triaged first)."""
        from mousereach.config import Paths
        root = Paths.DEEP_REVIEW if deep else Paths.TRIAGE_REVIEW
        bundle = (root / video_id) if root else None
        if not bundle or not bundle.exists():
            show_info(f"No {'re-segmentation' if deep else 'triage'} bundle found for {video_id}. "
                      f"(Use the Review Queues tab for the full queue.)")
            return
        try:
            import napari
            from mousereach.review.causal_review_io import bundle_manifest_path
            from mousereach.review.causal_review_widget import CausalReviewWidget
            mp = bundle_manifest_path(bundle, video_id)
            if not mp.exists():
                show_info(f"No review bundle manifest for {video_id}.")
                return
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            title = f"{'Deep' if deep else 'Triage'} Review -- {video_id}"
            v = napari.Viewer(title=title)
            from mousereach.review.small_screen import fit_review_window
            w = CausalReviewWidget(v, triage_only=(not deep), deep_review=deep)
            dock = v.window.add_dock_widget(w, name=title, area="right")
            fit_review_window(v, w, dock)   # fits a small screen
            w.load_from_manifest(manifest, bundle)
            self._review_windows = getattr(self, "_review_windows", [])
            self._review_windows.append((v, w))  # keep refs so the windows survive
        except Exception as e:
            show_error(f"Could not open review for {video_id}: {e}")

    def _find_first_issue(self, video_id: str, step: str) -> Optional[Dict]:
        """Find the first issue location for a video/step.

        Returns dict with location info (boundary_idx, segment, frame, etc.)
        or None if no specific issue found.
        """
        proc = Paths.PROCESSING

        try:
            if step == "seg":
                seg_file = proc / f"{video_id}_segments.json"
                if seg_file.exists():
                    with open(seg_file) as f:
                        data = json.load(f)
                    # Find first anomaly
                    for i, anom in enumerate(data.get("anomalies", [])):
                        if isinstance(anom, str):
                            # Parse boundary index from anomaly text
                            if "boundary" in anom.lower():
                                import re
                                match = re.search(r'boundary\s*(\d+)', anom.lower())
                                if match:
                                    return {"boundary_idx": int(match.group(1))}
                            return {"boundary_idx": i}
                    return None

            elif step == "reach":
                reach_file = proc / f"{video_id}_reaches.json"
                if reach_file.exists():
                    with open(reach_file) as f:
                        data = json.load(f)
                    # Find first segment with anomalous reach count
                    for seg in data.get("segments", []):
                        n_reaches = len(seg.get("reaches", []))
                        if n_reaches < 3 or n_reaches > 100:
                            return {"segment": seg.get("segment_num", 1)}
                    return None

            elif step == "outcome":
                outcome_file = proc / f"{video_id}_pellet_outcomes.json"
                if outcome_file.exists():
                    with open(outcome_file) as f:
                        data = json.load(f)
                    # Find first flagged or uncertain segment
                    for seg in data.get("segments", []):
                        if seg.get("flagged_for_review") or seg.get("outcome") == "uncertain":
                            return {"segment": seg.get("segment_num", 1)}
                    return None

        except Exception as e:
            print(f"Error finding issue: {e}")

        return None

    def _launch_review(self, video_id: str, step: str, jump_to: Optional[Dict] = None):
        """Launch the appropriate review tool for a video.

        Args:
            video_id: Video identifier
            step: "seg", "reach", or "outcome"
            jump_to: Optional location dict to jump to after loading
        """
        proc = Paths.PROCESSING

        # Find video file
        video_patterns = [
            proc / f"{video_id}.mp4",
            proc / f"{video_id}_preview.mp4",
        ]
        video_path = None
        for pattern in video_patterns:
            if pattern.exists():
                video_path = pattern
                break

        # Also check with DLC suffix
        if not video_path:
            dlc_videos = list(proc.glob(f"{video_id}*DLC*.mp4"))
            if dlc_videos:
                video_path = dlc_videos[0]

        if not video_path:
            show_error(f"Video file not found for {video_id}")
            return

        try:
            if step == "seg":
                from mousereach.segmentation.review_widget import SegmentationReviewWidget
                widget = SegmentationReviewWidget(self.viewer)
                widget._load_video_from_path(video_path)
                self.viewer.window.add_dock_widget(widget, name="Segmentation Review", area="right")

                # Jump to issue if specified
                location_msg = ""
                if jump_to and hasattr(widget, 'goto_boundary'):
                    boundary_idx = jump_to.get("boundary_idx", 0)
                    widget.goto_boundary(boundary_idx)
                    location_msg = f" → Jumped to boundary {boundary_idx}"

                show_info(f"Opened 'Segmentation Review' tab for {video_id}{location_msg}")

            elif step == "reach":
                from mousereach.reach.review_widget import ReachAnnotatorWidget
                widget = ReachAnnotatorWidget(self.viewer)
                widget._load_video_from_path(video_path)
                self.viewer.window.add_dock_widget(widget, name="Reach Review", area="right")

                # Jump to issue if specified
                location_msg = ""
                if jump_to and hasattr(widget, 'goto_segment'):
                    segment = jump_to.get("segment", 1)
                    widget.goto_segment(segment)
                    location_msg = f" → Jumped to segment {segment}"

                show_info(f"Opened 'Reach Review' tab for {video_id}{location_msg}")

            elif step == "outcome":
                from mousereach.outcomes.review_widget import PelletOutcomeAnnotatorWidget
                widget = PelletOutcomeAnnotatorWidget(self.viewer)
                widget._load_video_from_path(video_path)
                self.viewer.window.add_dock_widget(widget, name="Outcome Review", area="right")

                # Jump to issue if specified
                location_msg = ""
                if jump_to and hasattr(widget, 'goto_segment'):
                    segment = jump_to.get("segment", 1)
                    widget.goto_segment(segment)
                    location_msg = f" → Jumped to segment {segment}"

                show_info(f"Opened 'Outcome Review' tab for {video_id}{location_msg}")

        except Exception as e:
            show_error(f"Failed to launch review: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Launch dashboard standalone."""
    import napari
    viewer = napari.Viewer(title="MouseReach Pipeline Dashboard")
    dashboard = PipelineDashboard(viewer)
    viewer.window.add_dock_widget(dashboard, name="Dashboard", area="right")
    from mousereach.ui.idle_guard import run_app
    run_app("Pipeline Dashboard")


if __name__ == "__main__":
    main()

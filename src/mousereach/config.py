#!/usr/bin/env python3
"""
MouseReach Pipeline Configuration

Master configuration file with all paths, settings, and constants.
Paths are configurable via ~/.mousereach/config.json (preferred) or environment variables.

To configure: Run 'mousereach-setup' command
"""

import os
import json
import time
from pathlib import Path
from typing import Optional, List


# =============================================================================
# CONFIGURATION ERRORS AND THE SETTINGS-FILE READER
# =============================================================================
# Defined in mousereach.settings_file (which reads nothing on import) and
# re-exported here, so the error class is the same object everywhere.
from mousereach.settings_file import (  # noqa: E402,F401
    ConfigurationError, DamagedSettingsFile, read_settings_file,
)


# =============================================================================
# CONFIGURATION LOADING
# =============================================================================

def config_file_path() -> Path:
    """The per-user settings file every part of MouseReach reads.

    Resolved each time it is called (not once at import), so a test or tool that
    points the home folder elsewhere reads and writes the same file the watcher
    does. WHY a function: several writers (the CLI, the watcher panel) must write
    exactly the file WatcherConfig.load() reads, and a running watcher follows
    edits to it.
    """
    return Path.home() / ".mousereach" / "config.json"


# The last copy of each settings file this process read cleanly, by path:
# {path: dict}. And the (path, modification time) pairs already warned about.
_LAST_GOOD_CONFIG = {}
_CONFIG_DAMAGE_REPORTED = set()


def _load_config() -> dict:
    """This user's ~/.mousereach/config.json as a dict; {} when it does not exist.

    A file that exists but is damaged (read_settings_file):
      * if this process has never read it cleanly, raise DamagedSettingsFile,
        naming the file, the line and column, and the remedy. At import time
        that stops every MouseReach command with the message -- the person
        sees what is wrong at once instead of "MouseReach is not configured";
      * if it was read cleanly before (a running watcher whose file is being
        edited, or broke under it), keep using that last good copy and log a
        warning once per change of the file, so a running watcher is not
        stopped by a half-saved edit.

    WHY never {}: an empty dict means "never set up". Every path then read as
    unset, and the lab's shared settings (lab_setting) were looked up with no
    nas_root at all -- the hand-score check, for one, was silently skipped."""
    config_file = config_file_path()
    key = str(config_file)
    try:
        data = read_settings_file(config_file)
    except DamagedSettingsFile as e:
        if key not in _LAST_GOOD_CONFIG:
            raise
        try:
            mtime = config_file.stat().st_mtime
        except OSError:
            mtime = None
        if (key, mtime) not in _CONFIG_DAMAGE_REPORTED:
            _CONFIG_DAMAGE_REPORTED.add((key, mtime))
            import logging
            logging.getLogger(__name__).warning(
                "%s Using the settings as they were last read cleanly until then.", e)
        return dict(_LAST_GOOD_CONFIG[key])
    _LAST_GOOD_CONFIG[key] = data
    return dict(data)

_config = _load_config()


# =============================================================================
# THE SHARED LAB SETTINGS FILE (on the storage drive)
# =============================================================================
# Some settings are the same for everyone in a lab: where the lab's
# hand-scores file is, for example. Writing them into every person's own
# config.json on every PC means one person or one PC is always missing them,
# and then a feature quietly does nothing for that person. So a lab can keep
# such settings ONCE, in a file on the storage drive every MouseReach machine
# already reaches:
#
#     <nas_root>/mousereach_lab_config.json
#
# WHY found from nas_root and nothing else: every machine and every user that
# runs MouseReach has nas_root (nothing works without it), so the file is
# found with no environment variable, no per-user setting and no per-PC step.
# WHY a file of its own and not the lab profiles file (setup/lab_profiles):
# that file holds per-PC DEFAULTS that mousereach-setup copies into a PC's
# config.json once; it is found by an environment variable and matched by
# hostname. This file is the opposite: settings read LIVE, the same for every
# PC and person, never copied anywhere. Mixing the two would make it unclear
# whether editing a value changes anything without re-running setup.
#
# Precedence (lab_setting): the person's own config.json first, then this
# file, else unset. A top-level key in config.json replaces the whole of that
# key in the lab file (sections are not merged), so a person can still
# override one setting for themselves exactly as before.

LAB_CONFIG_NAME = "mousereach_lab_config.json"

_LAB_CONFIG_REPORTED = set()   # (path, problem) already said, so it is said once


def lab_config_path(user_config: Optional[dict] = None) -> Optional[Path]:
    """Where the shared lab settings file is: <nas_root>/mousereach_lab_config.json,
    or None when this user's config.json has no nas_root."""
    cfg = _load_config() if user_config is None else user_config
    root = cfg.get("nas_root")
    return Path(root) / LAB_CONFIG_NAME if root else None


def _say_once(path, problem: str, message: str) -> None:
    """Say a problem with the lab file once per run, as a log warning (which
    reaches the console when nothing else handles it). ASCII only."""
    key = (str(path), problem)
    if key in _LAB_CONFIG_REPORTED:
        return
    _LAB_CONFIG_REPORTED.add(key)
    import logging
    logging.getLogger(__name__).warning(message)


def _folder_visible(folder: Path) -> bool:
    """True when ``folder`` can be seen right now (False on any error)."""
    try:
        return Path(folder).is_dir()
    except OSError:
        return False


def load_lab_config(user_config: Optional[dict] = None, strict: bool = False) -> dict:
    """The shared lab settings file's contents. Read again on every call, so
    an edit reaches a running watcher.

    ``strict`` False (the default): {} when there is no file or it cannot be
    read, said once per run as a warning -- for settings whose absence only
    switches a convenience off.

    ``strict`` True: {} only when the file is really not there, i.e. the
    shared pipeline folder it lives in IS visible and holds no such file.
    Raises DamagedSettingsFile when the file exists but cannot be read, is
    empty, or is not a JSON object, and when the shared pipeline folder
    itself cannot be seen (so whether the file exists is not known). Empty
    counts as damaged here only (read_settings_file says why).

    WHY strict exists: some settings guard a check. The hand-score settings
    decide whether a video is compared with the bench before it can be filed,
    and the filing rules decide which folder a video is filed in. Read
    leniently, one bad edit of the lab file -- or the storage drive dropping
    for a moment -- read as "no such setting": the comparison was skipped and
    videos went on unchecked, or were filed under a fallback folder that no
    lookup searches. Such readers must be able to tell "not set" from "could
    not be read" and stop on the second."""
    path = lab_config_path(user_config)
    if path is None:
        return {}
    try:
        present = path.is_file()
    except OSError:
        present = False
    if not present:
        if strict and not _folder_visible(path.parent):
            raise DamagedSettingsFile(
                "The shared lab settings file %s cannot be checked: the shared pipeline "
                "folder %s cannot be reached. Check that the storage drive is connected; "
                "the work that needs these settings waits until it is." % (path, path.parent))
        _say_once(path, "missing",
                  "No shared lab settings file at %s. Settings that are not in "
                  "this user's own config.json are unset." % path)
        return {}
    try:
        return read_settings_file(path, blank_is_damaged=strict)
    except DamagedSettingsFile as e:
        if strict:
            raise
        _say_once(path, "unreadable",
                  "The shared lab settings file %s could not be read (%s). Settings "
                  "that are not in this user's own config.json are unset until it "
                  "is fixed." % (path, e))
        return {}


def lab_setting(key: str, default=None, strict: bool = False):
    """One setting, looked up in this order:

    1. this user's own ~/.mousereach/config.json, if it has ``key``;
    2. the shared lab settings file on the storage drive
       (<nas_root>/mousereach_lab_config.json), if it has ``key``;
    3. ``default`` (unset).

    A key in the user's config.json wins whole, even when its value is an
    empty section, so a person can switch a lab-wide setting off for
    themselves. Both files are read on every call.

    ``strict`` True: when the user's file does not have the key and the lab
    file cannot be read (or its folder cannot be reached), raise
    DamagedSettingsFile instead of answering ``default`` (load_lab_config
    says why)."""
    user = _load_config()
    if user.get(key) is not None:
        return user[key]
    lab = load_lab_config(user, strict=strict)
    if lab.get(key) is not None:
        return lab[key]
    return default

# =============================================================================
# DRIVE MAPPINGS - CONFIGURABLE VIA CONFIG FILE OR ENVIRONMENT VARIABLES
# =============================================================================
# NOTE: No hardcoded defaults! Users must run 'mousereach-setup' to configure.
# This ensures portability across different machines and labs.

# NAS (network storage) - raw videos and final outputs archive
# Priority: config.json > environment variable > None (requires setup)
_nas_drive = _config.get("nas_drive") or os.getenv("MouseReach_NAS_DRIVE")
NAS_DRIVE: Optional[Path] = Path(_nas_drive) if _nas_drive else None

# Processing root - location of all working pipeline folders
# Priority: config.json > environment variable > None (requires setup)
_processing_root = _config.get("processing_root") or os.getenv("MouseReach_PROCESSING_ROOT")
PROCESSING_ROOT: Optional[Path] = Path(_processing_root) if _processing_root else None


def require_processing_root() -> Path:
    """Get PROCESSING_ROOT, raising helpful error if not configured."""
    if PROCESSING_ROOT is None:
        raise ConfigurationError(
            "MouseReach is not configured.\n\n"
            "Run: mousereach-setup\n\n"
            "This will ask you where your pipeline folders are located."
        )
    return PROCESSING_ROOT


def require_nas_drive() -> Path:
    """Get NAS_DRIVE, raising helpful error if not configured."""
    if NAS_DRIVE is None:
        raise ConfigurationError(
            "NAS drive is not configured.\n\n"
            "Run: mousereach-setup\n\n"
            "This will ask you where your archive/NAS drive is located."
        )
    return NAS_DRIVE

# =============================================================================
# PIPELINE PATHS
# =============================================================================

class Paths:
    """All pipeline directory paths - derived from configurable environment variables.

    NOTE: Paths may be None if not configured. Use validate() to check, or
    use require_processing_root()/require_nas_drive() for safe access with errors.
    """

    # Root drives (from config/env - may be None if not configured)
    NAS_DRIVE = NAS_DRIVE
    PROCESSING_ROOT = PROCESSING_ROOT

    # --- Shared pipeline paths (derived from nas_root) ---
    # nas_root is the shared pipeline folder: the one holding Unanalyzed/,
    # Processing/, Analyzed/ and pipeline_versions.json. Every path below hangs
    # off it, and every one is None when it is not configured.
    # WHY no fallback: guessing an unset nas_root as a folder of an
    # older layout would point every derived path at the wrong place and a
    # node would look like it was working right up until someone went looking
    # for its output; the watcher refuses to start there, but the review tools
    # and intake commands make no such check. Unset means unset: each
    # tool says it is not configured and names mousereach-setup.
    _nas_root = _config.get("nas_root")
    NAS_ROOT = Path(_nas_root) if _nas_root else None
    NAS_ROOT_ORIGIN = 'config' if _nas_root else 'unset'

    # Raw 8-camera collage videos (ARCHIVE - NEVER DELETE)
    MULTI_ANIMAL_SOURCE = NAS_ROOT / "Unanalyzed" / "Multi-Animal" if NAS_ROOT else None

    # The originals of recordings brought to the right size
    # (watcher/recording_repair.py), kept unchanged. A sibling of the intake,
    # not inside it or inside a done folder, so nothing cuts or counts them.
    ORIGINAL_SIZE_FOLDER = "Multi-Animal_Original_Size"
    ORIGINAL_SIZE_KEPT = (NAS_ROOT / "Unanalyzed" / ORIGINAL_SIZE_FOLDER
                          if NAS_ROOT else None)

    # Cropped single-animal videos waiting for a pose. A folder is a place work
    # RESTS, named for what it waits for: a cut single is waiting to be posed, not
    # being worked, so it lives in Unanalyzed. WHY not Processing/Single_Animal:
    # that old name is now a guard FILE on the shared drive, so code still aimed
    # at it fails loudly instead of quietly rebuilding the retired folder.
    SINGLE_ANIMAL_OUTPUT = NAS_ROOT / "Unanalyzed" / "Single_Animal" if NAS_ROOT else None

    # Unsupported tray types (E/F) that got into pipeline by mistake
    # These require different algorithms and should be returned to NAS
    UNSUPPORTED_TRAY_RETURN = NAS_ROOT / "Unanalyzed" / "Unsupported_Tray_Type" if NAS_ROOT else None

    # Post-DLC staging: posed videos resting until a node claims them for the
    # MouseReach algorithms. Named for the state of the work (Posed), not for the
    # tool that produced it. WHY not Processing/DLC_Complete: that old name is now
    # a guard FILE on the shared drive (mkdir/listing it raises), and
    # 'dlc_complete' stays in use as a watcher DB state name -- only the folder
    # moved. Not to be confused with DLC_COMPLETE below (a LOCAL alias).
    DLC_STAGING = NAS_ROOT / "Processing" / "Posed" if NAS_ROOT else None

    # Re-pose requests: one small JSON per archived video that needs a NEW pose
    # from the declared DLC model. Written by whichever node runs the version
    # scan; picked up (pull, not push) by any GPU node's watcher, which copies
    # the archived mp4 into its own local DLC_Queue and poses it. Shared storage
    # is the only channel between nodes, so this works for a lab with one GPU
    # PC and a drive as well as for a server + GPU-PC pair (watcher/repose.py).
    REPOSE_QUEUE = NAS_ROOT / "Processing" / "Repose_Queue" if NAS_ROOT else None

    # Final validated outputs, organized by project/cohort (Step 6 destination)
    ANALYZED_OUTPUT = NAS_ROOT / "Analyzed" if NAS_ROOT else None

    # Which work comes first, for the WHOLE lab: an ordered list of projects
    # and, within each, an ordered list of cohorts. It lives on the shared
    # drive beside pipeline_versions.json rather than in each machine's own
    # config, because the queues it orders are shared too -- a per-machine
    # copy meant the processing node and the review tools could disagree
    # about what mattered, and nothing said so. Set once, read everywhere
    # (watcher/work_priority.py).
    LAB_PRIORITY = NAS_ROOT / "priority_order.json" if NAS_ROOT else None

    # --- Human-review queue roots (NAS -- cross-node visible) ---
    # A video only reaches kinematics + the central database when it is CLEAN. Anything
    # the algo cannot commit is held OUT of the archive+DB as a self-contained
    # bundle here until a human clears it. Two queues:
    #   TRIAGE_REVIEW (Processing/Review/triage) -- per-element "which reach / what
    #     outcome" questions the triage review tool answers quickly (<5s each).
    #   DEEP_REVIEW (Processing/Review/deep_review) -- segmentation FAILED,
    #     or a reviewer escalated a video that needs the causal/GT deep tools.
    #     Clearing a deep-review flag re-injects the video just after segmentation:
    #     the person's cuts are kept and reaches, outcomes, assignment and every
    #     check run again (watcher/resume_point.py).
    # The folder is named for the queue it is (deep_review, beside triage). WHY
    # not Processing/Review/flagged_for_review: that old folder name is now a
    # guard FILE on the shared drive, so stale code raises instead of reviving
    # it. 'flagged_for_review' is still a JSON field and a database column --
    # only the folder was renamed.
    REVIEW_ROOT = NAS_ROOT / "Processing" / "Review" if NAS_ROOT else None
    TRIAGE_REVIEW = REVIEW_ROOT / "triage" if REVIEW_ROOT else None
    DEEP_REVIEW = REVIEW_ROOT / "deep_review" if REVIEW_ROOT else None

    # --- Processing Pipeline Paths (derived from MouseReach_PROCESSING_ROOT) ---
    # These will be None if PROCESSING_ROOT is not configured
    #
    # NEW ARCHITECTURE (v2.3+):
    #   - Single "Processing" folder for all post-DLC files
    #   - Review status determined by validation_status in JSON files, not folder location
    #   - Files stay co-located (video + DLC + segments + reaches + outcomes)
    #   - Archive only when ALL validation_status == "validated"

    # Step 1: DLC processing queue (videos waiting for GPU machine)
    DLC_QUEUE = PROCESSING_ROOT / "DLC_Queue" if PROCESSING_ROOT else None

    # Step 2+: Single processing folder for ALL post-DLC work
    # Files have validation_status in their JSON: "needs_review", "auto_approved", "validated"
    PROCESSING = PROCESSING_ROOT / "Processing" if PROCESSING_ROOT else None

    # Processing errors requiring investigation -- shared NAS zone (being-worked,
    # cross-node visible), under the Processing zone.
    FAILED = NAS_ROOT / "Processing" / "Failed" if NAS_ROOT else None

    # Performance tracking logs (algorithm vs human comparison metrics)
    PERFORMANCE_LOGS = PROCESSING_ROOT / "performance_logs" if PROCESSING_ROOT else None

    # --- Legacy Aliases (for backwards compatibility) ---
    # These all point to PROCESSING now - status is in JSON metadata, not folder
    DLC_COMPLETE = PROCESSING  # After DLC, files go to Processing
    SEG_AUTO_REVIEW = PROCESSING
    SEG_NEEDS_REVIEW = PROCESSING
    SEG_VALIDATED = PROCESSING
    REACH_NEEDS_REVIEW = PROCESSING
    REACH_VALIDATED = PROCESSING
    OUTCOME_NEEDS_REVIEW = PROCESSING
    OUTCOME_VALIDATED = PROCESSING
    GROUND_TRUTH = PROCESSING  # GT files stored alongside video in Processing
    SCORE_NEEDS_REVIEW = PROCESSING
    SCORE_VALIDATED = PROCESSING
    STEP4_NEEDS_REVIEW = PROCESSING
    STEP4_VALIDATED = PROCESSING

    @classmethod
    def validate(cls) -> List[str]:
        """Check paths are configured correctly. Returns list of problems (empty = OK)."""
        problems = []

        if PROCESSING_ROOT is None:
            problems.append("PROCESSING_ROOT not configured - run 'mousereach-setup'")
        elif not PROCESSING_ROOT.exists():
            problems.append(f"PROCESSING_ROOT does not exist: {PROCESSING_ROOT}")

        if NAS_DRIVE is None:
            # NAS is optional for some workflows, so just note it
            problems.append("NAS_DRIVE not configured (optional for basic pipeline)")
        elif not NAS_DRIVE.exists():
            problems.append(f"NAS_DRIVE does not exist: {NAS_DRIVE}")

        return problems

    @classmethod
    def is_configured(cls) -> bool:
        """Check if minimum required paths are configured (PROCESSING_ROOT)."""
        return PROCESSING_ROOT is not None


# =============================================================================
# VIDEO CROPPING SETTINGS
# =============================================================================

class CropSettings:
    """Video cropping configuration."""
    
    # Collage dimensions (1920x1080)
    COLLAGE_WIDTH = 1920
    COLLAGE_HEIGHT = 1080
    
    # Grid layout: 4 columns x 2 rows
    GRID_COLS = 4
    GRID_ROWS = 2
    
    # Single cell dimensions
    CELL_WIDTH = 480   # 1920 / 4
    CELL_HEIGHT = 540  # 1080 / 2
    
    # Crop coordinates for each position (width, height, x_offset, y_offset)
    # Position mapping:
    #   1  2  3  4   (top row)
    #   5  6  7  8   (bottom row)
    CROP_COORDS = [
        (480, 540, 0, 0),      # Position 1: Top-left
        (480, 540, 480, 0),    # Position 2: Top-center-left
        (480, 540, 960, 0),    # Position 3: Top-center-right
        (480, 540, 1440, 0),   # Position 4: Top-right
        (480, 540, 0, 540),    # Position 5: Bottom-left
        (480, 540, 480, 540),  # Position 6: Bottom-center-left
        (480, 540, 960, 540),  # Position 7: Bottom-center-right
        (480, 540, 1440, 540)  # Position 8: Bottom-right
    ]


# =============================================================================
# DLC BODYPARTS
# =============================================================================

class DLCPoints:
    """DeepLabCut tracked bodyparts."""
    
    # All bodyparts tracked by the model
    ALL = [
        'Reference',
        'SATL', 'SABL', 'SABR', 'SATR',  # Scoring Area corners
        'BOXL', 'BOXR',                    # Box edges (slit)
        'Pellet', 'Pillar',                # Target objects
        'RightHand', 'RHLeft', 'RHOut', 'RHRight',  # Hand tracking
        'Nose', 'RightEar', 'LeftEar',     # Head
        'LeftFoot', 'TailBase'             # Body
    ]
    
    # Reference points (fixed, for calibration)
    REFERENCE = ['BOXL', 'BOXR', 'Reference']
    
    # Scoring area corners
    SCORING_AREA = ['SABL', 'SABR', 'SATL', 'SATR']
    
    # Primary SA anchors (most reliable)
    SA_ANCHORS = ['SABL', 'SABR']
    
    # Hand points for reach detection
    HAND = ['RightHand', 'RHLeft', 'RHOut', 'RHRight']
    
    # Primary hand point
    PRIMARY_HAND = 'RightHand'
    
    # Targets
    TARGETS = ['Pellet', 'Pillar']


# =============================================================================
# ANIMAL ID PARSING
# =============================================================================

class AnimalID:
    """Animal ID format: {letters}{cohort:2d}{subject:2d}
    
    Examples:
        CNT0101 = Control, cohort 01, subject 01
        ENCR0312 = ENCR experiment, cohort 03, subject 12
        CNT0001 = Blank (cohort 00 = skip)
    """
    
    # Known experiment prefixes
    EXPERIMENTS = ['CNT', 'ENCR', 'OPT', 'DREADD', 'LAT']
    
    # Cohort "00" means blank/skip position
    BLANK_COHORT = "00"
    
    @staticmethod
    def parse(animal_id: str) -> dict:
        """Parse animal ID into components."""
        # Find where letters end and numbers begin
        for i, c in enumerate(animal_id):
            if c.isdigit():
                letters = animal_id[:i]
                numbers = animal_id[i:]
                break
        else:
            return {'valid': False, 'error': 'No numbers found'}
        
        if len(numbers) < 4:
            return {'valid': False, 'error': 'Need at least 4 digits'}
        
        cohort = numbers[:2]
        subject = numbers[2:4]
        
        return {
            'valid': True,
            'experiment': letters,
            'cohort': cohort,
            'subject': subject,
            'is_blank': cohort == AnimalID.BLANK_COHORT,
            'full_id': animal_id
        }
    
    @staticmethod
    def is_blank(animal_id: str) -> bool:
        """Check if animal ID represents a blank position."""
        parsed = AnimalID.parse(animal_id)
        return parsed.get('is_blank', False)
    
    @staticmethod
    def get_experiment(animal_id: str) -> str:
        """Get experiment code from animal ID."""
        parsed = AnimalID.parse(animal_id)
        return parsed.get('experiment', 'UNKNOWN')

    @staticmethod
    def get_project_and_cohort(animal_id: str) -> tuple:
        """Get (project_folder, cohort_folder) for archive destination.

        The folders come from the lab's filing rules (``filing_rules``): the
        project folder may be several levels (``GrantA/PROJA``), and the cohort
        folder is the rule's template filled in. With the rules
        ``{"PROJA": {"folder": "GrantA/PROJA", "cohort_folder": "{CODE}_{NN}"}}``:

            PROJA0304 -> ('GrantA/PROJA', 'PROJA_03')

        A project with no rule files under its own code, with no per-cohort
        folders (``PROJB0102 -> ('PROJB', 'PROJB')``) -- what every project
        got before the rules existed, so nothing unconfigured moves.

        Returns:
            (project, cohort) tuple
        """
        parsed = AnimalID.parse(animal_id)
        experiment = parsed.get('experiment', '')

        if not experiment:
            # Fallback: extract letters manually for short IDs like H01
            for i, c in enumerate(animal_id):
                if c.isdigit():
                    experiment = animal_id[:i]
                    break
            if not experiment:
                return ('UNKNOWN', 'UNKNOWN')

        rule = filing_rules().get(experiment)
        if rule is None:
            return (experiment, experiment)
        cohort_num = parsed.get('cohort', '') if parsed.get('valid') else ''
        template = rule["cohort_folder"]
        if "{NN}" in template and not cohort_num:
            # An id too short to carry a cohort number (old lettered ids such
            # as H01): one folder for the code, never a folder named "H_".
            template = "{CODE}"
        return (rule["folder"], template.replace("{CODE}", experiment).replace("{NN}", cohort_num))


# =============================================================================
# FILING RULES -- which Analyzed folder each project's finished videos go in
# =============================================================================
# WHY THEY ARE SETTINGS: the folder a project files under is a fact about the
# lab (which grant a project belongs to, how its cohort folders are named), so
# it lives in the shared lab settings file on the storage drive, key "filing",
# never in this code:
#
#     "filing": {
#         "PROJA": {"folder": "GrantA/PROJA", "cohort_folder": "{CODE}_{NN}"},
#         "PROJB": {"folder": "GrantA/PROJB", "cohort_folder": "{CODE}_{NN}"},
#         "PROJC": {"folder": "PROJC",        "cohort_folder": "{CODE}"}
#     }
#
# "folder" is a path under Analyzed, one or more levels, "/" between them.
# "cohort_folder" names the folder inside it: {CODE} is the project code from
# the animal id, {NN} its two-digit cohort number. Every machine reads the same
# file, so a video is filed in the same place whichever machine archives it,
# and every reader that asks "where is this video's folder" gets one answer.
#
# Changing a rule does NOT move videos already filed. Move them with the rule
# (see docs/PIPELINE_AS_BUILT.md, "Filing folders come from the lab settings"):
# until they are moved, the reconcile report lists them as in the wrong place.

_FILING_TTL_S = 60.0
# "error": the message of a failed read while no rules were known yet; raised
# again (as a fresh DamagedSettingsFile) until "at" + _FILING_TTL_S without
# reading the file again.
_FILING_CACHE = {"at": 0.0, "rules": None, "error": None}
_FILING_FIELDS = ("folder", "cohort_folder")


def _check_filing_rule(code: str, rule) -> dict:
    """One rule, checked; ValueError (naming the code and what is wrong) if bad.

    WHY so strict: a rule that is wrong files videos somewhere nobody looks,
    silently. Refusing it stops the archive step with a message instead."""
    if not isinstance(rule, dict) or set(rule) - set(_FILING_FIELDS) \
            or not all(isinstance(rule.get(k), str) and rule[k].strip() for k in _FILING_FIELDS):
        raise ValueError("filing rule for %s must be {\"folder\": ..., \"cohort_folder\": ...}, "
                         "both non-empty text" % code)
    folder = rule["folder"].strip().replace("\\", "/").strip("/")
    parts = folder.split("/")
    if any(p in ("", ".", "..") for p in parts) or ":" in folder:
        raise ValueError("filing rule for %s: folder %r must be a plain path under Analyzed "
                         "(names separated by /, no drive, no . or ..)" % (code, rule["folder"]))
    template = rule["cohort_folder"].strip()
    leftover = template.replace("{CODE}", "").replace("{NN}", "")
    if any(ch in leftover for ch in "{}/\\:") or leftover in (".", ".."):
        raise ValueError("filing rule for %s: cohort_folder %r may hold only {CODE}, {NN} and "
                         "plain text" % (code, rule["cohort_folder"]))
    return {"folder": folder, "cohort_folder": template}


def filing_rules() -> dict:
    """``{project code: {"folder", "cohort_folder"}}`` from the lab settings
    ("filing"); {} when none are set. Raises ValueError for a malformed rule.

    ONLY the shared lab file, never a person's own config.json (unlike
    ``lab_setting``): a personal override would make one machine file videos
    where every other machine's lookups never look.

    Read at most once a minute: the work-priority sort asks for every item in
    every cycle, and each read is a round trip to the shared drive. An edit
    therefore reaches a running watcher within a minute.

    A lab file that exists but cannot be read, or a shared pipeline folder
    that cannot be reached (load_lab_config, strict): the rules last read
    cleanly in this process are kept, with a warning; when there are none,
    this raises DamagedSettingsFile (a ValueError, like a malformed rule), so
    the archive step stops with the message. WHY: read as "no rules", every
    project fell back to a folder under its own code -- a second place that
    no lookup asking the rules ever searches, and an earlier filed copy in
    the right folder was then never replaced."""
    now = time.monotonic()
    fresh = now - _FILING_CACHE["at"] < _FILING_TTL_S
    if fresh and _FILING_CACHE["rules"] is not None:
        return _FILING_CACHE["rules"]
    if fresh and _FILING_CACHE.get("error") is not None:
        # The failure is remembered for the same minute as good rules are.
        # WHY: the work-priority sort asks for the rules for every item in
        # every cycle; re-reading a damaged file -- or an unreachable share,
        # where each attempt can hang for seconds -- every time made a
        # watcher started in that state crawl, silently. Only the MESSAGE is
        # kept and a fresh exception raised each time: re-raising one stored
        # instance adds frames to its traceback on every call for the minute.
        raise DamagedSettingsFile(_FILING_CACHE["error"])
    try:
        lab = load_lab_config(strict=True)
    except DamagedSettingsFile as e:
        if _FILING_CACHE["rules"] is None:
            _say_once("filing", str(e),
                      "%s Filing stops until it is fixed (checked again every %d s)."
                      % (e, _FILING_TTL_S))
            _FILING_CACHE.update(at=now, error=str(e))
            raise
        _say_once("filing", str(e),
                  "%s Filing keeps the rules it last read until then." % e)
        _FILING_CACHE["at"] = now
        return _FILING_CACHE["rules"]
    raw = lab.get("filing") or {}
    if not isinstance(raw, dict):
        raise ValueError("the lab setting \"filing\" must map project codes to rules")
    rules = {str(code).strip(): _check_filing_rule(code, rule) for code, rule in raw.items()}
    _FILING_CACHE.update(at=now, rules=rules, error=None)
    return rules


# =============================================================================
# FILENAME CONVENTIONS
# =============================================================================

class FilePatterns:
    """Filename patterns and conventions."""

    # Multi-animal collage: 20250704_CNT0101,CNT0205,..._P1.mkv
    # Single-animal: 20250704_CNT0101_P1.mp4

    # Tray types
    TRAY_TYPES = {
        'P': 'Pillar',   # Full tracking
        'E': 'Easy',     # Limited tracking
        'F': 'Flat'      # Limited tracking
    }

    # Supported tray types (full DLC tracking available)
    SUPPORTED_TRAY_TYPES = ['P']

    # Unsupported tray types (require different algorithms)
    UNSUPPORTED_TRAY_TYPES = ['E', 'F']

    # NOTE: DLC files are auto-detected using glob patterns (*DLC*.h5)
    # Users must train their own DeepLabCut model for their specific setup.
    # See: https://deeplabcut.github.io/DeepLabCut/docs/intro.html

    # Pipeline output files
    SEGMENTS_SUFFIX = "_segments.json"
    SEG_VALIDATION_SUFFIX = "_seg_validation.json"
    REACHES_SUFFIX = "_reaches.json"
    REACHES_VALIDATION_SUFFIX = "_reaches_validation.json"
    OUTCOMES_SUFFIX = "_pellet_outcomes.json"
    OUTCOMES_VALIDATION_SUFFIX = "_outcomes_validation.json"
    DLC_QUALITY_SUFFIX = "_dlc_quality.json"

    # Ground truth files (human-verified for algorithm validation)
    SEG_GROUND_TRUTH_SUFFIX = "_seg_ground_truth.json"
    REACH_GROUND_TRUTH_SUFFIX = "_reach_ground_truth.json"
    OUTCOME_GROUND_TRUTH_SUFFIX = "_outcome_ground_truth.json"
    UNIFIED_GROUND_TRUTH_SUFFIX = "_unified_ground_truth.json"  # v2.4+ unified GT

    # Legacy ground truth (for backwards compatibility)
    LEGACY_GROUND_TRUTH_SUFFIX = "_ground_truth.json"  # ambiguous, avoid using


# =============================================================================
# ALGORITHM THRESHOLDS
# =============================================================================

class Thresholds:
    """Algorithm thresholds (all in ruler units unless noted)."""
    
    # DLC confidence thresholds
    DLC_HIGH_CONF = 0.9
    DLC_MIN_CONF = 0.6
    
    # Reference point stability (pixels)
    REF_STABLE_STD = 3.0   # Good
    REF_MAX_STD = 5.0      # Acceptable
    
    # Segmentation
    EXPECTED_BOUNDARIES = 21
    SEG_HIGH_CONF = 0.95   # Auto-review
    SEG_MIN_CONF = 0.85    # Needs review below this

    # Segmentation triage thresholds
    SEG_PERFECT_CV = 0.05         # Extremely consistent intervals
    SEG_GOOD_CV = 0.10             # Auto-approve threshold
    SEG_ACCEPTABLE_CV = 0.20       # Minor review threshold
    SEG_HIGH_CONFIDENCE = 0.85     # Mean confidence for auto-approval
    SEG_LOW_CONFIDENCE = 0.50      # Below this is critical
    SEG_PERFECT_COUNT = 21         # Expected boundaries
    SEG_ACCEPTABLE_MIN = 19        # Minimum to attempt segmentation
    SEG_PRIMARY_MIN = 18           # Minimum from primary method for auto-approval
    
    # Motion detection (ruler units)
    WIGGLE_NOISE = 0.02    # ~0.2mm, detection jitter
    STILL_THRESHOLD = 0.03 # ~0.3mm, "not moving"
    SIGNIFICANT_MOTION = 0.10  # ~0.9mm, meaningful
    SNAP_MAGNITUDE = 1.0   # ~9mm, pellet-to-pellet
    
    # Pellet position (ruler units)
    PELLET_ON_PILLAR = 0.25  # Max deviation when "home"

    # Pellet outcome detection (pixel distances)
    OUTCOME_SKIP_START_FRAMES = 20  # Skip first N frames for pellet analysis
    OUTCOME_SKIP_END_FRAMES = 30    # Skip last N frames for pellet analysis
    PAW_PROXIMITY_THRESHOLD = 30    # pixels - hand near pellet detection
    EATING_DISTANCE_THRESHOLD = 30  # pixels - hand-to-nose for eating detection
    STATIONARY_MOVEMENT_THRESHOLD = 3.0  # pixels - pellet stationary threshold
    TOWARD_BOX_THRESHOLD = 5.0      # pixels - pellet moving toward box
    TOWARD_SA_THRESHOLD = 5.0       # pixels - pellet moving toward scoring area
    PELLET_FALLING = 0.30    # Definitely off pillar


# =============================================================================
# PHYSICAL GEOMETRY
# =============================================================================

class Geometry:
    """Physical measurements from STL file (Pillar_Tray.stl)."""
    
    # The ruler: SABL to SABR distance
    RULER_MM = 9.0  # millimeters
    
    # Everything else in ruler units (multiply by 9mm for physical)
    SABR_TO_SATR_RULER = 1.667  # 15mm / 9mm
    PILLAR_DIAMETER_RULER = 0.458  # 4.125mm / 9mm
    PELLET_DIAMETER_RULER = 0.278  # ~2.5mm / 9mm
    PILLAR_TO_SA_RULER = 1.069  # 9.618mm / 9mm
    
    # Pillar geometry: forms 55° isoceles triangle with SABL/SABR
    PILLAR_APEX_ANGLE_DEG = 55.0
    PILLAR_PERP_DISTANCE_RULER = 0.944  # sqrt(1.069² - 0.5²)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_experiment_output_dir(animal_id: str) -> Path:
    """Get the final output directory for a video based on project/cohort:
    ``Analyzed/<project folder>/<cohort folder>/``, both from the lab's filing
    rules (see ``filing_rules``). E.g. PROJA0304 -> Analyzed/GrantA/PROJA/PROJA_03/.
    """
    project, cohort = AnimalID.get_project_and_cohort(animal_id)
    return Paths.ANALYZED_OUTPUT / project / cohort


def parse_tray_type(filename: str) -> dict:
    """Parse tray type from video filename.

    Filename format: {date}_{animalID}_{tray}{position}.mp4
    Example: 20251021_CNT0401_P4.mp4 -> tray='P', position=4

    Returns:
        dict with keys:
            - tray_type: str ('P', 'E', 'F') or None if not found
            - tray_name: str ('Pillar', 'Easy', 'Flat') or 'Unknown'
            - position: int or None
            - is_supported: bool - True if tray type is supported by MouseReach
            - video_id: str - extracted video ID
    """
    import re

    video_id = get_video_id(filename)

    # Pattern: ends with tray type letter followed by position number
    # e.g., "20251021_CNT0401_P4" or "20251021_CNT0401_E2"
    match = re.search(r'_([PEF])(\d+)$', video_id)

    if not match:
        # Unknown format - assume supported for backwards compatibility
        # Only explicitly identified E (Easy) and F (Flat) trays are unsupported
        return {
            'tray_type': None,
            'tray_name': 'Unknown',
            'position': None,
            'is_supported': True,  # Default to supported for unknown formats
            'video_id': video_id,
        }

    tray_type = match.group(1)
    position = int(match.group(2))

    return {
        'tray_type': tray_type,
        'tray_name': FilePatterns.TRAY_TYPES.get(tray_type, 'Unknown'),
        'position': position,
        'is_supported': tray_type in FilePatterns.SUPPORTED_TRAY_TYPES,
        'video_id': video_id
    }


def is_outcome_free_tray(video_id: str) -> bool:
    """True for an Easy or Flat tray video (``..._E2``, ``..._F1``).

    These are session-only: pellets are presented on them, but which pellet a
    reach went to and what became of it do not matter for these trays, so they
    are not segmented, no pellet outcome or kinematics are computed, and they
    are never held for a person -- what they need is the session's reaches. One test, used
    everywhere that treats them differently, so the rule cannot drift.
    """
    return parse_tray_type(f"{video_id}.mp4").get('tray_type') in FilePatterns.UNSUPPORTED_TRAY_TYPES


def is_supported_tray_type(filename: str) -> bool:
    """Check if filename represents a supported tray type (P=Pillar).

    Returns True for supported types (P), False for unsupported (E, F).
    """
    parsed = parse_tray_type(filename)
    return parsed['is_supported']


def get_video_id(filename: str) -> str:
    """Extract video ID from any filename in the pipeline.

    Video ID is everything before the extension or DLC suffix.
    Example: "20250704_CNT0101_P1" from any of:
        - 20250704_CNT0101_P1.mp4
        - 20250704_CNT0101_P1DLC_resnet50_....h5
        - 20250704_CNT0101_P1_segments.json
    """
    stem = Path(filename).stem
    
    # Remove DLC suffix if present
    if 'DLC_' in stem:
        stem = stem.split('DLC_')[0].rstrip('_')
    
    # Remove pipeline suffixes (order matters - longer suffixes first)
    for suffix in ['_seg_ground_truth', '_reach_ground_truth', '_outcome_ground_truth',
                   '_outcomes_ground_truth',  # legacy
                   '_seg_validation', '_reaches_validation', '_outcomes_validation',
                   '_pellet_outcomes', '_dlc_quality', '_ground_truth',
                   '_segments', '_reaches']:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]

    return stem


# =============================================================================
# PRINT CONFIG SUMMARY
# =============================================================================

def print_config():
    """Print configuration summary."""
    print("=" * 60)
    print("MouseReach Pipeline Configuration")
    print("=" * 60)
    print()
    print("ENVIRONMENT CONFIGURATION:")
    nas_drive_env = os.getenv("MouseReach_NAS_DRIVE", "(not set, using default)")
    proc_root_env = os.getenv("MouseReach_PROCESSING_ROOT", "(not set, using default)")
    print(f"  MouseReach_NAS_DRIVE:       {nas_drive_env}")
    print(f"  MouseReach_PROCESSING_ROOT: {proc_root_env}")
    print()
    print("PIPELINE ARCHITECTURE (v2.3+):")
    print("  Single 'Processing' folder - status in JSON metadata, not folder location")
    print()
    print("RESOLVED PATHS:")
    print(f"  NAS Drive:           {NAS_DRIVE}")
    print(f"  Processing Root:     {PROCESSING_ROOT}")
    print(f"  DLC Queue:           {Paths.DLC_QUEUE}")
    print(f"  Processing:          {Paths.PROCESSING}")
    print(f"  Failed:              {Paths.FAILED}")
    print(f"  Analyzed Output:     {Paths.ANALYZED_OUTPUT}")
    print()
    print("VALIDATION STATUS (in JSON files):")
    print("  needs_review   - Requires human review")
    print("  auto_approved  - High confidence, auto-approved")
    print("  validated      - Human reviewed and approved")
    print()
    print("DLC BODYPARTS:")
    print(f"  Total: {len(DLCPoints.ALL)}")
    print(f"  SA Anchors: {DLCPoints.SA_ANCHORS}")
    print(f"  Hand: {DLCPoints.HAND}")
    print()
    print("VIDEO:")
    print(f"  Collage: {CropSettings.COLLAGE_WIDTH}x{CropSettings.COLLAGE_HEIGHT}")
    print(f"  Single:  {CropSettings.CELL_WIDTH}x{CropSettings.CELL_HEIGHT}")
    print()
    print("CONFIGURATION:")
    print("  To change paths, run: mousereach-setup")
    print()


# =============================================================================
# WATCHER CONFIGURATION
# =============================================================================

# watcher.drain_seconds when the setting is absent: how long the processing
# node works through ready items between two scans (WatcherConfig.drain_seconds).
DEFAULT_DRAIN_SECONDS = 300.0
# The most a drain may last (watcher.drain_seconds above it counts as this): the
# scan phase finds new posed videos and returned reviews, and nothing may wait
# for it longer than this. 15 minutes.
MAX_DRAIN_SECONDS = 900.0


def drain_seconds_from(value, warn: bool = True) -> float:
    """The watcher.drain_seconds in force for a value read from the config file.

    * absent (None): DEFAULT_DRAIN_SECONDS;
    * a true/false value: refused, DEFAULT_DRAIN_SECONDS, with one warning (true
      would otherwise read as 1 second);
    * above MAX_DRAIN_SECONDS, or infinite: MAX_DRAIN_SECONDS, with one warning;
    * negative, not a number (text, NaN): 0, which is the loop with no drain;
    * otherwise the number.
    ``warn`` False for a caller that asks on every cycle and has already said it
    once at start. Never raises: a hand-edited value must not stop the watcher."""
    import logging
    import math
    log = logging.getLogger(__name__)
    if value is None:
        return DEFAULT_DRAIN_SECONDS
    if isinstance(value, bool):
        if warn:
            log.warning("watcher.drain_seconds is %r, which is not a number of seconds; "
                        "using the default, %d s", value, int(DEFAULT_DRAIN_SECONDS))
        return DEFAULT_DRAIN_SECONDS
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(seconds) or seconds < 0:
        return 0.0
    if seconds > MAX_DRAIN_SECONDS:      # includes infinity
        if warn:
            log.warning("watcher.drain_seconds is %r, above the most allowed (%d s); "
                        "using %d s", value, int(MAX_DRAIN_SECONDS), int(MAX_DRAIN_SECONDS))
        return MAX_DRAIN_SECONDS
    return seconds


# watcher.pipeline_lanes when the setting is absent: how many videos the
# processing node's drain runs through the pipeline at the same time
# (WatcherConfig.pipeline_lanes). 1 = one after another in the watcher's own
# process, the loop exactly as it was before lanes existed.
DEFAULT_PIPELINE_LANES = 1
# watcher.pipeline_lanes "auto" (what a loaded config says when the setting is
# absent): the watcher raises and lowers the number itself as the machine's
# load allows (watcher/lanes.py LaneController), within watcher.resource_share.
AUTO_PIPELINE_LANES = "auto"
# The most lanes a typed watcher.pipeline_lanes (or --lanes) may ask for (a
# larger one counts as this). WHY a cap: every lane is a separate process
# holding its own copy of the analysis code and one video's data, and the lanes
# share the machine with people reviewing on it.
MAX_PIPELINE_LANES = 16
# The most "auto" may reach. Its own ceiling follows the processors allowed and
# the memory (watcher/lanes.py lane_ceiling), which on the largest machine
# measured (92 processors allowed) gives 23 at the default share and 30 at 100
# percent: the typed cap would leave a quarter of that machine idle. Past 32
# the lanes wait on the shared drive and the shared record, not on processors.
MAX_AUTO_LANES = 32

# watcher.resource_share: how much of this computer MouseReach may use, a whole
# percent of the processors it is allowed and of the memory.
DEFAULT_RESOURCE_SHARE = 75
MIN_RESOURCE_SHARE = 10
MAX_RESOURCE_SHARE = 100


def validate_resource_share(value) -> int:
    """``value`` as a watcher.resource_share: a whole percent from 10 to 100
    (a number, or text holding one). Raises ValueError with a message for a
    person."""
    bad = ("the resource share is a whole percent from %d to %d, not %r"
           % (MIN_RESOURCE_SHARE, MAX_RESOURCE_SHARE, value))
    if isinstance(value, bool):
        raise ValueError(bad)
    try:
        if isinstance(value, str):
            share = int(value.strip().rstrip("%").strip())
        else:
            share = int(value)
            if share != value:
                raise ValueError(bad)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(bad) from None
    if not MIN_RESOURCE_SHARE <= share <= MAX_RESOURCE_SHARE:
        raise ValueError(bad)
    return share


def resource_share_from(value) -> int:
    """The watcher.resource_share in force for a value read from the config
    file: 75 when absent or unusable (with one warning). Never raises."""
    if value is None:
        return DEFAULT_RESOURCE_SHARE
    try:
        return validate_resource_share(value)
    except ValueError as e:
        import logging
        logging.getLogger(__name__).warning("watcher.resource_share: %s; using %d",
                                            e, DEFAULT_RESOURCE_SHARE)
        return DEFAULT_RESOURCE_SHARE


def pipeline_lanes_from(value, warn: bool = True) -> int:
    """The watcher.pipeline_lanes in force for a value read from the config file.

    * absent (None): DEFAULT_PIPELINE_LANES (1); a loaded WatcherConfig asks
      with "auto" instead;
    * "auto": "auto";
    * a true/false value, text, a fraction, NaN: refused, 1, with one warning
      (true would otherwise read as 1 and false as 0 without anyone meaning it);
    * below 1: 1 (there is always the one lane the watcher itself is);
    * above MAX_PIPELINE_LANES: MAX_PIPELINE_LANES, with one warning;
    * otherwise the whole number.
    ``warn`` False for a caller that asks again after the config was read.
    Never raises: a hand-edited value must not stop the watcher."""
    import logging
    log = logging.getLogger(__name__)
    if value is None:
        return DEFAULT_PIPELINE_LANES
    if isinstance(value, str) and value.strip().lower() == AUTO_PIPELINE_LANES:
        return AUTO_PIPELINE_LANES
    refused = isinstance(value, (bool, str, bytes))
    lanes = None
    if not refused:
        try:
            number = float(value)
            if number != number or number != int(number):      # NaN, or not whole
                refused = True
            else:
                lanes = int(number)
        except (TypeError, ValueError, OverflowError):
            refused = True
    if refused:
        if warn:
            log.warning("watcher.pipeline_lanes is %r, which is not a whole number of "
                        "lanes; using %d (one video at a time)", value,
                        DEFAULT_PIPELINE_LANES)
        return DEFAULT_PIPELINE_LANES
    if lanes < 1:
        return 1
    if lanes > MAX_PIPELINE_LANES:
        if warn:
            log.warning("watcher.pipeline_lanes is %r, above the most allowed (%d); "
                        "using %d", value, MAX_PIPELINE_LANES, MAX_PIPELINE_LANES)
        return MAX_PIPELINE_LANES
    return lanes


def _num(value, default, minimum):
    """A number from the config file, or ``default`` when it is missing or not a
    number; never below ``minimum``. WHY lenient: a hand-edited value that is
    not a number must not stop the watcher from starting."""
    try:
        return max(minimum, float(value)) if value is not None else default
    except (TypeError, ValueError):
        return default


# watcher.review_return_sweep_seconds when the setting is absent: the longest
# the processing node's review return goes without looking at any one bundle
# of the review queues in full (watcher/review_return_pace.py). Between two
# such looks a bundle is looked at again as soon as anything the return can see
# about it changes (its folder, its copy of record, its ground truth, its row,
# the hand scores). One hour.
DEFAULT_REVIEW_RETURN_SWEEP_SECONDS = 3600.0
# The most it may be (a larger value counts as this): a day. WHY a cap: the
# sweep is the safety net for what the cheap check cannot see (a file
# rewritten in place inside a bundle, say); a net that comes round less than
# once a day would leave such a bundle unseen for longer than a person waits.
MAX_REVIEW_RETURN_SWEEP_SECONDS = 86400.0


def review_return_sweep_seconds_from(value, warn: bool = True) -> float:
    """The watcher.review_return_sweep_seconds in force for a value read from
    the config file.

    * absent (None): DEFAULT_REVIEW_RETURN_SWEEP_SECONDS (3600);
    * 0 or a negative number: 0, which means every bundle on every return
      scan -- the return exactly as it ran before the sweep existed;
    * true/false, text, NaN: refused, the default, with one warning;
    * above MAX_REVIEW_RETURN_SWEEP_SECONDS (or infinite): the most, with one
      warning;
    * otherwise the number.
    ``warn`` False for a caller that asks again after the config was read.
    Never raises: a hand-edited value must not stop the watcher."""
    import logging
    import math
    log = logging.getLogger(__name__)
    if value is None:
        return DEFAULT_REVIEW_RETURN_SWEEP_SECONDS
    seconds = None
    if not isinstance(value, (bool, str, bytes)):
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            seconds = None
    if seconds is None or math.isnan(seconds):
        if warn:
            log.warning("watcher.review_return_sweep_seconds is %r, which is not a number "
                        "of seconds; using the default, %d s", value,
                        int(DEFAULT_REVIEW_RETURN_SWEEP_SECONDS))
        return DEFAULT_REVIEW_RETURN_SWEEP_SECONDS
    if seconds <= 0:
        return 0.0
    if seconds > MAX_REVIEW_RETURN_SWEEP_SECONDS:
        if warn:
            log.warning("watcher.review_return_sweep_seconds is %r, above the most allowed "
                        "(%d s); using %d s", value, int(MAX_REVIEW_RETURN_SWEEP_SECONDS),
                        int(MAX_REVIEW_RETURN_SWEEP_SECONDS))
        return MAX_REVIEW_RETURN_SWEEP_SECONDS
    return seconds


class WatcherConfig:
    """Configuration for the automated watcher pipeline.

    Loaded from the 'watcher' section of ~/.mousereach/config.json.
    All fields have sensible defaults — the watcher works out of the box
    after running mousereach-setup with watcher configuration.
    """

    def __init__(self, config_dict: dict = None):
        cfg = config_dict or {}
        self.enabled: bool = cfg.get('enabled', False)
        self.poll_interval_seconds: int = cfg.get('poll_interval_seconds', 30)
        self.stability_wait_seconds: int = cfg.get('stability_wait_seconds', 60)
        self.dlc_config_path: Optional[Path] = (
            Path(cfg['dlc_config_path']) if cfg.get('dlc_config_path') else None
        )
        self.dlc_gpu_device: int = cfg.get('dlc_gpu_device', 0)
        # Which trained shuffle in the DLC project to pose with. Left unset,
        # the shuffle is taken from pipeline_versions.json's declared
        # dlc_scorer so the producer and the version checker cannot disagree.
        # Set it here only to deliberately pose with something other than the
        # declared current model.
        self.dlc_shuffle: Optional[int] = (
            int(cfg['dlc_shuffle']) if cfg.get('dlc_shuffle') is not None else None
        )
        self.auto_archive_approved: bool = cfg.get('auto_archive_approved', False)
        self.quarantine_dir: Optional[Path] = (
            Path(cfg['quarantine_dir']) if cfg.get('quarantine_dir') else None
        )
        self.log_dir: Optional[Path] = (
            Path(cfg['log_dir']) if cfg.get('log_dir') else None
        )
        self.max_retries: int = cfg.get('max_retries', 3)
        # 'dlc_pc' (cut + pose), 'processing_server' (analyse + file) or
        # 'standalone' (one machine does both: watcher/standalone.py). The
        # default stays 'dlc_pc' for machines set up before roles existed;
        # mousereach-setup and the Setup tab now always write a role.
        self.mode: str = cfg.get('mode', 'dlc_pc')
        # How many posed videos the processing node keeps on its own disk
        # waiting for the pipeline. Small on purpose: intake is visited before
        # the pipeline, so with a large number the node takes videos in for
        # hours before analysing any, and
        # every video it holds is one no other node can take. A node takes in
        # only what it is about to start.
        self.max_local_pending: int = cfg.get('max_local_pending', 2)
        # A single machine's automatic watcher: how many new pipeline items it
        # takes while there is nothing to pose, before it looks for pose work
        # again (mousereach/watcher/pose_first.py).
        try:
            self.idle_pipeline_batch: int = max(1, int(cfg.get('idle_pipeline_batch', 4)))
        except (TypeError, ValueError):
            self.idle_pipeline_batch = 4
        # How long the processing node keeps working through ready work items
        # after one scan, before it scans again (seconds; 0 = one item per
        # scan, the loop as it was). WHY: the scan phase (new posed videos,
        # review returns, claims) costs from ten seconds to minutes, and was
        # paid again before every single item, so on a node with a backlog most
        # of the time went to scans, not to work. Read by the processing role
        # only; a graphics-card node (mode dlc_pc) ignores it, because one of
        # its items is a pose that takes many minutes. See
        # BaseOrchestrator.run and ProcessingOrchestrator._drain_budget_seconds.
        self.drain_seconds: float = drain_seconds_from(cfg.get('drain_seconds'))
        # How many videos a drain runs through the pipeline at the same time,
        # each in its own worker process (1 = one after another in the
        # watcher's own process, as before). WHY: on a node with a backlog the
        # pipeline steps themselves (outcome detection, routing, filing) were
        # the limit inside a drain, one video at a time on a machine with
        # dozens of free cores. Read by the processing role only, and only for
        # the 'pipeline' and 'archive' items of a drain; intake, re-runs of
        # filed videos and the scan phase stay as they are. See
        # mousereach/watcher/lanes.py and ProcessingOrchestrator._pipeline_lanes.
        # "auto" (the value when absent) or a fixed number, the override.
        lanes_value = cfg.get('pipeline_lanes')
        self.pipeline_lanes = pipeline_lanes_from(
            AUTO_PIPELINE_LANES if lanes_value is None else lanes_value)
        # How much of this computer MouseReach may use (percent); the ceiling
        # of automatic lanes.
        self.resource_share: int = resource_share_from(cfg.get('resource_share'))
        self.also_process: bool = cfg.get('also_process', False)  # GPU (dlc_pc) nodes also run seg/reach/outcomes
        # Whether this machine runs the version scan and asks for re-poses.
        # Unset (None): derived from the lab profiles, which name the one
        # processing server if the lab has one. Applies to the processing and
        # single-machine roles and to a dlc_pc with also_process on
        # (watcher/db_location.reprocessing_authority).
        hr = cfg.get('handles_reprocessing')
        self.handles_reprocessing: Optional[bool] = hr if isinstance(hr, bool) else None
        if hr is not None and not isinstance(hr, bool):
            import logging
            logging.getLogger(__name__).warning("watcher.handles_reprocessing must be true or false, "
                           "not %r; ignored", hr)
        # How many re-pose requests a GPU node keeps in flight at once. Each
        # one is a large copy into the local queue plus a full pose run, and a
        # request stays claimed until the pose comes back, so a small number
        # keeps claims short-lived and leaves requests for other GPU nodes.
        self.repose_batch: int = int(cfg.get('repose_batch', 2))
        self.db_path: Optional[Path] = (
            Path(cfg['db_path']) if cfg.get('db_path') else None
        )  # Local DB path to avoid SQLite-over-SMB issues
        self.staging_path: Optional[Path] = (
            Path(cfg['staging_path']) if cfg.get('staging_path') else None
        )  # Custom staging path for DLC output
        # Which work this node takes first, and which work waits until the
        # node has nothing else to do. Kept as the raw dict; it is validated
        # by mousereach.watcher.work_priority, which also documents the
        # shape and explains why an absent key is a default rather than a
        # hard stop (it is a preference, not a location).
        self.work_priority: Optional[dict] = cfg.get('work_priority')
        # Programs that, while running, pause this watcher: process names as
        # the operating system lists them (e.g. "recorder.exe"), matched
        # case-insensitively. WHY: a GPU node that also records videos must
        # never pose on top of a recording -- dropped frames cannot be filmed
        # again, a pose can be run later -- and a node cannot know a recording
        # schedule, only whether the recording program is open. EMPTY BY
        # DEFAULT, and empty means the watcher never checks for any program.
        # See mousereach.watcher.recording_guard.
        raw_pause = cfg.get('pause_while_running') or []
        if isinstance(raw_pause, str):
            # A hand-edited config that forgot the brackets still protects
            # the recording rather than silently doing nothing.
            raw_pause = [raw_pause]
        self.pause_while_running: List[str] = [
            str(n).strip() for n in raw_pause
            if isinstance(n, str) and n.strip()]
        # Resume only after no listed program has run for this many seconds.
        # WHY: operators often close the recording program and reopen it a
        # moment later; starting a many-minute pose in that gap would compete
        # with the next recording or be thrown away seconds later.
        try:
            self.pause_resume_grace_seconds: int = max(
                0, int(cfg.get('pause_resume_grace_seconds', 120)))
        except (TypeError, ValueError):
            self.pause_resume_grace_seconds = 120
        # Hours in which recording can happen at all, e.g. "08:00-18:00" (this
        # machine's clock). Outside them an open recording program does not
        # pause the watcher. WHY: the program is routinely left open after the
        # day's recording and the node then idled until someone closed it.
        # Empty = any hour, as before. See mousereach.watcher.recording_guard.
        hours = cfg.get('recording_hours')
        self.recording_hours: Optional[str] = (
            hours.strip() if isinstance(hours, str) and hours.strip() else None)
        # Days on which recording can happen at all, e.g. "Mon-Fri" (or a list
        # of day names). Empty = every day, as before. Same WHY as the hours.
        days = cfg.get('recording_days')
        if isinstance(days, (list, tuple)):
            days = ", ".join(str(d).strip() for d in days if str(d).strip())
        self.recording_days: Optional[str] = (
            days.strip() if isinstance(days, str) and days.strip() else None)
        # Pause for the WHOLE recording window above, whether or not a
        # recording program is open. WHY: an open program is a poor signal --
        # it is left open after the day's filming and kept the node idle all
        # day -- and a lab that films in fixed hours wants exactly "no work in
        # these hours, full work outside them". Off by default = the program
        # rule as before. Needs recording_hours and/or recording_days.
        self.pause_during_recording_hours: bool = bool(
            cfg.get('pause_during_recording_hours', False))
        # Say on this machine's screen when its work has actually stopped for a
        # recording program ("safe to record"), and when it starts stopping.
        # WHY: the pause is not instant -- the pose or crop running at that
        # moment is killed first -- and the operator cannot otherwise tell when
        # the GPU and disk are free. Only ever shown when programs are listed
        # above. See mousereach.watcher.record_notice.
        self.notify_safe_to_record: bool = bool(cfg.get('notify_safe_to_record', True))
        # The folder on a recording PC where people save and rename recordings.
        # Set = this watcher sends every recording in it whose name passes the
        # collage name check to the shared intake, outside recording time, and
        # deletes the local original once the copy on the shared drive is
        # verified. Unset (the default) = nothing is ever sent. WHY: a person's
        # rename is the check that a recording is what its name says; once
        # named, a recording left on the PC is simply never analyzed. See
        # mousereach.watcher.recording_outbox for every rule.
        outbox = cfg.get('recording_outbox')
        self.recording_outbox: Optional[Path] = (
            Path(outbox) if isinstance(outbox, str) and outbox.strip() else None)
        # How long a file's size and time must stay unchanged before it counts
        # as finished; after how many failed copies in a row a file is shown in
        # red. (What counts as a real recording is the recording check's three
        # settings below, shared with the intake.)
        self.recording_outbox_stable_minutes: float = _num(
            cfg.get('recording_outbox_stable_minutes'), 5.0, 0.0)
        self.recording_outbox_warn_after_failures: int = int(_num(
            cfg.get('recording_outbox_warn_after_failures'), 3, 1))
        # How long sending may take. The running watcher sends in slices of at
        # most recording_outbox_cycle_seconds at the start of each cycle, then
        # does the cycle's work item (WHY: one long pass per cycle once held a
        # recording PC's posing to one video per 30-45 minutes). A pass started
        # by hand (mousereach-send-recordings --once), which has no other work
        # to make room for, may take recording_outbox_pass_minutes. Both limit
        # when a file may be BEGUN; a begun file is finished.
        self.recording_outbox_pass_minutes: float = _num(
            cfg.get('recording_outbox_pass_minutes'), 30.0, 1.0)
        self.recording_outbox_cycle_seconds: float = _num(
            cfg.get('recording_outbox_cycle_seconds'), 120.0, 10.0)
        # The recording check (mousereach.watcher.recording_issue): a
        # multi-animal recording shorter than this many minutes, with fewer
        # frames than this, or smaller than this many kilobytes per second of
        # recording, is a RECORDING ISSUE -- a recording that failed. It is
        # set aside in Processing/Review/_Problematic with a reason file and
        # never cut. The same check, with the same settings, labels such a
        # file in the recording outbox before it is sent. WHY these defaults:
        # far below any real session recording, far above any recording that
        # stopped by accident; a lab with shorter sessions lowers them.
        self.recording_min_minutes: float = _num(cfg.get('recording_min_minutes'), 5.0, 0.0)
        self.recording_min_frames: int = int(_num(cfg.get('recording_min_frames'), 3000, 0))
        self.recording_min_kb_per_second: float = _num(
            cfg.get('recording_min_kb_per_second'), 5.0, 0.0)
        # The frame size a multi-animal recording must have to be cut, as
        # "WIDTHxHEIGHT"; unset = CropSettings (watcher/recording_size.py).
        self.collage_expected_size = cfg.get('collage_expected_size')
        # Check the recording program's own size settings (same module).
        self.recording_size_check: bool = bool(cfg.get('recording_size_check', True))
        # The longest the processing node's review return goes without looking
        # at a bundle in full (seconds; 0 = every bundle on every return scan,
        # as before). WHY: looking at every bundle of a queue of thousands on
        # every scan cost minutes of each cycle over the share, while between
        # two scans only a handful of bundles change; a scan now looks at
        # those, and at a share of the rest so that each is looked at in full
        # at least this often. Read by the processing role only. See
        # watcher/review_return_pace.py.
        self.review_return_sweep_seconds: float = review_return_sweep_seconds_from(
            cfg.get('review_return_sweep_seconds'))
        # The file these settings were read from, and its modified time then.
        # Set only by load(). WHY: a running watcher re-reads the two recording
        # settings above when that file changes (see
        # BaseOrchestrator._refresh_recording_settings), so a program added in
        # the panel or with mousereach-watch-recorders protects the very next
        # recording without a restart. A config built from a dict (tests, tools)
        # has no file and never changes under the caller.
        self.source_file: Optional[Path] = None
        self.source_mtime: Optional[float] = None

    @classmethod
    def load(cls) -> 'WatcherConfig':
        """Load watcher config from ~/.mousereach/config.json."""
        path = config_file_path()
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = None
        config = _load_config()
        cfg = cls(config.get('watcher', {}))
        cfg.source_file = path
        cfg.source_mtime = mtime
        return cfg

    def to_dict(self) -> dict:
        """Serialize to dict for saving to config.json."""
        d = {
            'enabled': self.enabled,
            'poll_interval_seconds': self.poll_interval_seconds,
            'stability_wait_seconds': self.stability_wait_seconds,
            'dlc_gpu_device': self.dlc_gpu_device,
            'auto_archive_approved': self.auto_archive_approved,
            'max_retries': self.max_retries,
            'mode': self.mode,
            'max_local_pending': self.max_local_pending,
            'idle_pipeline_batch': self.idle_pipeline_batch,
            'drain_seconds': self.drain_seconds,
            'also_process': self.also_process,
            'repose_batch': self.repose_batch,
            'pause_resume_grace_seconds': self.pause_resume_grace_seconds,
        }
        # Only when set: a file that never said anything about lanes or the
        # share keeps saying nothing.
        if getattr(self, 'pipeline_lanes', AUTO_PIPELINE_LANES) != AUTO_PIPELINE_LANES:
            d['pipeline_lanes'] = self.pipeline_lanes
        if getattr(self, 'resource_share', DEFAULT_RESOURCE_SHARE) != DEFAULT_RESOURCE_SHARE:
            d['resource_share'] = self.resource_share
        # Written only when set, so a node that never configured it keeps a
        # config file that says nothing about recording programs.
        if self.pause_while_running:
            d['pause_while_running'] = list(self.pause_while_running)
        if self.recording_hours:
            d['recording_hours'] = self.recording_hours
        if self.recording_days:
            d['recording_days'] = self.recording_days
        if self.pause_during_recording_hours:
            d['pause_during_recording_hours'] = True
        # Only when turned OFF: on is the default, and a file full of defaults
        # hides the settings someone actually chose.
        if not self.notify_safe_to_record:
            d['notify_safe_to_record'] = False
        # The sender's settings are written only when the outbox is set (or a
        # value differs from its default), so a node that does not send keeps a
        # config file that says nothing about it.
        if self.recording_outbox:
            d['recording_outbox'] = str(self.recording_outbox)
        for key, default in (('recording_outbox_stable_minutes', 5.0),
                             ('recording_outbox_warn_after_failures', 3),
                             ('recording_outbox_pass_minutes', 30.0),
                             ('recording_outbox_cycle_seconds', 120.0),
                             ('recording_min_minutes', 5.0),
                             ('recording_min_frames', 3000),
                             ('recording_min_kb_per_second', 5.0)):
            if getattr(self, key) != default:
                d[key] = getattr(self, key)
        if self.collage_expected_size:
            d['collage_expected_size'] = self.collage_expected_size
        if not self.recording_size_check:
            d['recording_size_check'] = False
        # Only when changed from the default, like the sender's settings.
        if self.review_return_sweep_seconds != DEFAULT_REVIEW_RETURN_SWEEP_SECONDS:
            d['review_return_sweep_seconds'] = self.review_return_sweep_seconds
        if self.dlc_shuffle is not None:
            d['dlc_shuffle'] = self.dlc_shuffle
        if self.dlc_config_path:
            d['dlc_config_path'] = str(self.dlc_config_path)
        if self.quarantine_dir:
            d['quarantine_dir'] = str(self.quarantine_dir)
        if self.log_dir:
            d['log_dir'] = str(self.log_dir)
        if self.db_path:
            d['db_path'] = str(self.db_path)
        if self.staging_path:
            d['staging_path'] = str(self.staging_path)
        if self.work_priority is not None:
            d['work_priority'] = self.work_priority
        return d

    def get_quarantine_dir(self) -> Path:
        """Get quarantine directory, defaulting to NAS_ROOT/Processing/Quarantine
        (the Processing zone -- quarantined videos are being-worked)."""
        if self.quarantine_dir:
            return self.quarantine_dir
        if Paths.NAS_ROOT:
            return Paths.NAS_ROOT / "Processing" / "Quarantine"
        return require_processing_root() / "Processing" / "Quarantine"

    def get_log_dir(self) -> Path:
        """Get log directory, defaulting to PROCESSING_ROOT/watcher_logs."""
        if self.log_dir:
            return self.log_dir
        return require_processing_root() / "watcher_logs"


if __name__ == "__main__":
    print_config()


def central_db_path():
    """Path of an OPTIONAL external (integrator) database, or None.

    MouseReach produces complete results on its own: per-video JSON under
    Analyzed plus its own CSV exports. Pushing reach rows into a central
    database is an INTEGRATION a lab may or may not run, so its location is
    configuration -- ``central_db`` in ~/.mousereach/config.json or the
    ``MOUSEREACH_CENTRAL_DB`` environment variable -- and there is NO built-in
    default. Unset means: no sync, no error, one log line saying so. (No
    absolute path is hardcoded here: that would tie the tool to a database
    it does not own.)
    """
    import os
    raw = os.environ.get("MOUSEREACH_CENTRAL_DB") or _load_config().get("central_db")
    return Path(raw) if raw else None

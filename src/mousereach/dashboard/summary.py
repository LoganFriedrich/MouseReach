"""The dashboard's headline: where the videos are, in a few lines.

WHAT IT IS
----------
One row per PLACE in the pipeline (recordings waiting to be cut, videos
waiting to be posed, posed and waiting for analysis, in progress, waiting for
a person -- re-segmentation and triage apart --, filed), each with how many
videos are there, for one project and one cohort or for all. A person looking
at the dashboard wants this first; the long per-video table is behind a click.

NO SECOND WAY OF COUNTING
-------------------------
* WHERE a video is: the dashboard's own folder scan
  (``folder_scan.scan_pipeline_folders``) decides it, once: when a video is in
  two folders the copy with the highest ``folder_scan._PRIORITY`` wins (a
  review-queue copy beats every other, then quarantine, Failed, the filed copy,
  the working folder, the posed folder, a parked bundle, the cut video, the
  recording), so a video both filed and in a review queue counts as waiting for
  a person. This module only names those places in plain words.
* The counting itself is the census's ``locate_sessions.tally``; the project of
  an animal is read as the census and the filing rules read it
  (``config.AnimalID``).
* A cohort whose letter encodes its number (the lab's lettered-cohort projects)
  is labelled by the tool's own decoding (``aspa.identity``), never by a table
  here: ``G (PROJECT_07)``.

AGAINST THE TRACKING SHEETS, WHEN THEY ARE KNOWN
------------------------------------------------
Progress is counted against the sessions scored in the tracking sheets (filed /
in processing / held for review / failed / not on the server yet), with videos
that have no sheet row listed on their own line. The only sheet information
this tool may read is the hand-scores file the lab names in its settings
(``watcher.hand_scores``): one row per hand-scored pellet, keyed by the session
as this pipeline names its video. So, when that file is set up:

* the rows still count every video found, by place (nothing found is left out,
  whatever the sheets say);
* WHAT IS SHOWN is one short line under the table (``Summary.note``): "Tracking
  sheets list N sessions; K have no video yet." (K: sheet sessions in no place
  and not inside a recording waiting to be cut). Its tooltip
  (``Summary.note_tooltip``) holds the rest: the videos with no sheet row, and
  the videos not expected on the sheets.
* the table itself shows one number per place, videos. The sessions-on-the-sheets
  count per place (``Row.sheet_count``, ``Summary.sheet_count``) is still
  computed -- other code and the tests use it -- but is not drawn: a second
  column of numbers was unreadable.
* "videos with no sheet row" counts only videos the file could cover: pillar
  trays (Easy and Flat trays are never hand-scored), in a project the lab
  requires scores for (when it names any), in a cohort that has a sheet (when
  the file says which), and not a session the lab suspended. Everything else
  is counted on its own ("not expected on the sheets"), so nothing is called
  missing that could never be there.

When no hand-scores file is set up there is no line at all. When it cannot be
read, the line says so and its tooltip says why.

THE FOCUS LIST
--------------
A lab may name a list of the animals (or sessions) that matter most in its
shared settings ("dashboard_focus"); tab 1 then offers one box that shows the
same places for those sessions only, in pellets and videos, with a "Left to
do" line. With the box off nothing changes; with no list there is no box. See
the section "The focus" below (summarise_focus).

This module has no Qt. The sheet file is read by ``read_sheet_info``, which the
caller runs on its worker thread (the settings can raise and the file's reader
can wait for a half-written pair).

ASCII-only console output (Windows cp1252).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

# --------------------------------------------------------------------------
# Places, in the order a video travels
# --------------------------------------------------------------------------

TO_CUT = "to_cut"
TO_POSE = "to_pose"
POSED = "posed"
IN_PROGRESS = "in_progress"
RESEG = "reseg"
TRIAGE = "triage"
FILED = "filed"
# Only shown when something is there:
NEW_POSE = "new_pose"
STOPPED = "stopped"
SET_ASIDE = "set_aside"
# A person decided the video is not usable and set it aside for good. Shown on
# its own line so it never reads as work that still has to happen, and never
# counted in what is left to do.
DECIDED = "decided"
OTHER = "other"
NO_VIDEO = "no_video"        # a sheet session with no video yet (sheet mode only)

# The folder scan's stage -> the place a person would name.
STAGE_TO_PLACE = {
    "raw_collage": TO_CUT,
    "cropped": TO_POSE,
    "dlc_complete": POSED,
    "processing": IN_PROGRESS,
    "deep_review": RESEG,
    "triage": TRIAGE,
    "analyzed": FILED,
    "parked_for_repose": NEW_POSE,
    "failed": STOPPED,
    "quarantined": SET_ASIDE,
    "set_aside_unusable": DECIDED,
    # The watcher database's own words, for the fallback sources that read it
    # instead of the folders.
    "discovered": TO_CUT,
    "validated": TO_CUT,
    "dlc_queued": TO_POSE,
    "dlc_running": TO_POSE,
    "processed": IN_PROGRESS,
    "archiving": IN_PROGRESS,
    "archived": FILED,
    "crystallized": FILED,
    "outdated": FILED,
    "unresolvable": STOPPED,
    "parked_repose_stopped": STOPPED,
    "unresolvable_decided": DECIDED,
}

MAIN_PLACES = [TO_CUT, TO_POSE, POSED, IN_PROGRESS, RESEG, TRIAGE, FILED]
EXTRA_PLACES = [NEW_POSE, STOPPED, SET_ASIDE, DECIDED, OTHER]
# Places where nothing is left to do: finished, or decided for good.
SETTLED_PLACES = (FILED, DECIDED)

# Plain words, no stage names.
LABELS: Dict[str, str] = {
    TO_CUT: "Recordings waiting to be cut",
    TO_POSE: "Videos waiting to be posed",
    POSED: "Posed, waiting for analysis",
    IN_PROGRESS: "In progress or stopped",
    RESEG: "Waiting for a person: re-segmentation",
    TRIAGE: "Waiting for a person: triage",
    FILED: "Filed (finished)",
    NEW_POSE: "Sent back to be posed again",
    STOPPED: "Stopped: in the Failed folder, needs a look",
    SET_ASIDE: "Set aside: the file could not be read",
    DECIDED: "Decided: not usable (set aside for good, nothing to do)",
    OTHER: "Somewhere not named here",
    NO_VIDEO: "On the sheets, no video yet",
}

TOOLTIPS: Dict[str, str] = {
    TO_CUT: "Eight-camera recordings in the intake folder that have not been cut "
            "into single-animal videos yet.",
    TO_POSE: "Single-animal videos waiting for pose tracking (DeepLabCut) on a "
             "graphics-card machine.",
    POSED: "Pose tracking is finished; the analysis has not started yet.",
    IN_PROGRESS: "In the working folder, past posing: the analysis steps are running "
                 "on these or have stopped on some of them. A video that stopped "
                 "there looks like any other until the watcher's own record is read, "
                 "which this summary does not do (it would be slow), so the two are "
                 "not told apart here. 'Stopped: needs a person' in the 'Every video' "
                 "section below lists the stopped ones.",
    RESEG: "Held for a person to fix where the video's segments are cut "
           "(Review Queues tab, re-segmentation).",
    TRIAGE: "Held for a person to answer questions about pellets "
            "(Review Queues tab, triage).",
    FILED: "Finished: the final results are in the final output folder.",
    NEW_POSE: "Taken out of a review queue so its pose can be made again.",
    STOPPED: "Videos in the Failed folder: the pipeline stopped on these. Others may "
             "have stopped inside 'In progress or stopped'; open 'Every video: Re-run "
             "video, Stopped: needs a person, ...' below and use the 'Stopped: needs a "
             "person' tab for every stopped video.",
    SET_ASIDE: "Set aside because the file or its name could not be read.",
    DECIDED: "A person decided these videos cannot be used (for example the wrong tray "
             "was filmed, or the recording stopped right after it started) and set "
             "them aside with the reason written down. Nothing is left to do on them. "
             "'mousereach-recording-issue --list' shows each one with its reason, and "
             "'--undo-video' puts one back.",
}

UNREADABLE_SHEETS_NOTE = "The tracking sheets could not be read."


def sheets_line(sheet_total: int, no_video: int) -> str:
    """The one line about the tracking sheets: "Tracking sheets list N sessions;
    K have no video yet."."""
    return "Tracking sheets list %s session%s; %s %s no video yet." % (
        format(sheet_total, ","), "" if sheet_total == 1 else "s",
        format(no_video, ","), "has" if no_video == 1 else "have")


def tray_listed_in_table(info: Mapping) -> bool:
    """Does the per-video table list this video? It lists only the tray types
    the pipeline supports; the summary and Statistics count every type."""
    return bool(info.get("tray_supported", True))


def place_of(info: Mapping) -> Optional[str]:
    """The place a scanned video is in, or None when it is not counted.

    A recording that is still in the intake folder but whose single-animal
    videos all exist further on has already been cut: those videos are counted
    where they are, and the recording is not "waiting to be cut" any more.
    """
    stage = info.get("current_stage")
    if stage == "raw_collage" and info.get("crop_state") == "cropped":
        return None
    return STAGE_TO_PLACE.get(stage, OTHER)


# --------------------------------------------------------------------------
# Who: project and cohort of a video (or of the animals in a recording)
# --------------------------------------------------------------------------

def _animal_tokens(stem: str) -> List[str]:
    """The animal ids in a video or recording name: ``20250704_ABC0101_P1`` ->
    ``[ABC0101]``; a recording's comma list gives every animal in it."""
    parts = (stem or "").split("_")
    if len(parts) < 2:
        return []
    return [t.strip() for t in parts[1].split(",") if t.strip()]


@lru_cache(maxsize=65536)
def identities(stem: str) -> Tuple[Tuple[str, Optional[str], str], ...]:
    """``((project, cohort number or None, cohort label), ...)`` for every animal
    in the name, blank positions left out (cohort 00 is a blank camera slot).
    Remembered per name: a name is read many times (every drop-down change
    counts every video again) and never changes.

    The label of an encoded cohort (a letter stands for its number) uses the
    tool's own decoding: ``G (PROJECT_07)``. Any other cohort is
    ``PROJECT_07``. An id too short to carry a cohort number has none.
    """
    from mousereach.config import AnimalID
    out = []
    for tok in _animal_tokens(stem):
        parsed = AnimalID.parse(tok)
        if not parsed.get("valid"):
            letters = "".join(ch for ch in tok if not ch.isdigit()) or "other"
            out.append((letters, None, letters))
            continue
        if parsed.get("is_blank"):
            continue
        project, nn = parsed["experiment"], parsed["cohort"]
        label = "%s_%s" % (project, nn)
        try:
            from mousereach.aspa.identity import cohort_letter, is_encoded
            if is_encoded(tok):
                label = "%s (%s)" % (cohort_letter(int(nn)), label)
        except Exception:
            pass
        out.append((project, nn, label))
    return tuple(out)


def matches(stem: str, project: Optional[str] = None, cohort: Optional[str] = None) -> bool:
    """Does this video (or any animal in this recording) belong to ``project``
    and, when given, ``cohort`` (a cohort number such as ``07``)? ``None``
    means "All"."""
    if project is None:
        return True
    for p, nn, _label in identities(stem):
        if p == project and (cohort is None or nn == cohort):
            return True
    return False


def build_catalog(stems: Iterable[str], extra_projects: Iterable[str] = ()) -> Dict[str, Dict[str, str]]:
    """``{project: {cohort number: label}}`` from the names found, plus the
    projects the lab's settings name (with no cohorts until some are found).
    Nothing here is a list in code: it is whatever the data and the settings
    hold."""
    cat: Dict[str, Dict[str, str]] = {}
    for stem in stems:
        for project, nn, label in identities(stem):
            cohorts = cat.setdefault(project, {})
            if nn is not None:
                cohorts.setdefault(nn, label)
    for p in extra_projects:
        if p:
            cat.setdefault(str(p), {})
    return cat


def settings_projects() -> List[str]:
    """Project codes the lab's settings name (its filing rules). A settings
    file that cannot be read adds none; the data still gives the projects."""
    try:
        from mousereach.config import filing_rules
        return sorted(filing_rules())
    except Exception:
        return []


# --------------------------------------------------------------------------
# The tracking sheets (the hand-scores file)
# --------------------------------------------------------------------------

@dataclass
class SheetInfo:
    """What the sheets say, as far as this tool may read them.

    ``status``: "none" (no hand-scores file is set up), "ok", or "unreadable"
    (``detail`` says why)."""
    status: str = "none"
    sessions: frozenset = frozenset()
    sheets_seen: Optional[frozenset] = None     # cohort ids with a sheet (None: not said)
    pellets: Mapping[str, int] = field(default_factory=dict)   # session -> pellets scored
    required_projects: Tuple[str, ...] = ()
    suspended: frozenset = frozenset()
    detail: str = ""

    @property
    def usable(self) -> bool:
        return self.status == "ok" and bool(self.sessions)


def read_sheet_info() -> SheetInfo:
    """Read the sheet information once. Run it on a worker thread: the settings
    can raise, and the file's reader waits a few seconds for a pair of files
    that is being rewritten. Never raises."""
    try:
        from mousereach.watcher import hand_scores
        cfg = hand_scores.settings()
    except Exception as e:
        return SheetInfo(status="unreadable", detail=str(e))
    path = (cfg or {}).get("path")
    if not path:
        return SheetInfo(status="none")
    try:
        from pathlib import Path
        scores, manifest = hand_scores.load(Path(path))
    except Exception as e:
        return SheetInfo(status="unreadable", detail=str(e))
    seen = (manifest or {}).get("sheets_seen")
    suspended = {str(e.get("video_key")) for e in (cfg.get("suspended_sessions") or [])
                 if isinstance(e, dict) and e.get("video_key")}
    pellets = {}
    for key, row in (scores or {}).items():
        try:
            pellets[key] = len(row)
        except TypeError:
            pass
    return SheetInfo(
        status="ok", sessions=frozenset(scores), pellets=pellets,
        sheets_seen=frozenset(seen) if seen is not None else None,
        required_projects=tuple(cfg.get("required_projects") or ()),
        suspended=frozenset(suspended))


def _cohort_id(stem: str) -> Optional[str]:
    """The id the sheets list a cohort under (PROJECT_CC), as the hand-score
    check derives it."""
    try:
        from mousereach.sync.database import parse_subject_id
        subject = parse_subject_id(stem) or ""
    except Exception:
        return None
    return "_".join(subject.split("_")[:2]) or None


def _is_outcome_free(stem: str) -> bool:
    try:
        from mousereach.config import is_outcome_free_tray
        return bool(is_outcome_free_tray(stem))
    except Exception:
        return False


def _expected_on_sheets(stem: str, sheet: SheetInfo) -> bool:
    """Could the hand-scores file hold a row for this video?"""
    if _is_outcome_free(stem) or stem in sheet.suspended:
        return False
    ids = identities(stem)
    if not ids:
        return False
    project = ids[0][0]
    if sheet.required_projects and project not in sheet.required_projects:
        return False
    if sheet.sheets_seen is not None and _cohort_id(stem) not in sheet.sheets_seen:
        return False
    return True


# --------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------

@dataclass
class Row:
    """One line of the summary. ``count`` is videos (None: not a video count),
    ``sheet_count`` is sessions on the tracking sheets (None: not a sheet
    count, or no sheet information)."""
    key: str
    label: str
    count: Optional[int]
    tooltip: str = ""
    sheet_count: Optional[int] = None
    pellets: Optional[int] = None          # focus summaries only (see summarise_focus)


@dataclass
class Summary:
    rows: List[Row] = field(default_factory=list)
    column: str = "Videos"
    sheet_column: Optional[str] = None     # "On the sheets" when sheet information is used
    against_sheets: bool = False
    note: str = ""                         # the one line about the tracking sheets ("" = none)
    note_tooltip: str = ""                 # what that line leaves out, for its tooltip
    scope_note: str = ""                   # the one line that says what the table leaves out
    unlisted: int = 0                      # videos counted here that the table does not list
    cut_recordings: int = 0                # recordings the table lists that are not counted here
    total: int = 0                         # videos: what the rows add up to
    sheet_total: int = 0                   # sessions on the sheets (for this project/cohort)
    sheet_lines: List[Row] = field(default_factory=list)
    # Focus summaries only (summarise_focus): what is left to do for the listed
    # animals, in pellets first and videos second.
    focus_label: str = ""
    pellets_left: int = 0
    videos_left: int = 0
    pellets_done: int = 0

    def _row(self, key):
        for r in self.rows + self.sheet_lines:
            if r.key == key:
                return r
        return None

    def shown_rows(self) -> List[Row]:
        """The rows the table draws: every main place, and an extra place only
        when a video is in it (a place that holds only sheet sessions is not
        drawn: the table counts videos)."""
        return [r for r in self.rows if not (r.key in EXTRA_PLACES and not r.count)]

    def count(self, key: str) -> int:
        """Videos in a place (or on a sheet line that counts videos)."""
        r = self._row(key)
        return int(r.count or 0) if r is not None else 0

    def sheet_count(self, key: str) -> int:
        """Sessions on the sheets in a place (or on a sheet line)."""
        r = self._row(key)
        return int(r.sheet_count or 0) if r is not None else 0


def _offspring_of_waiting_recordings(files: Mapping[str, Mapping]) -> Set[str]:
    """Single-animal video names that the recordings still waiting to be cut
    will make (from the recordings' own names, never from disk)."""
    from mousereach.video_prep.core.collage_provenance import expected_offspring
    out: Set[str] = set()
    for stem, info in files.items():
        if place_of(info) != TO_CUT:
            continue
        for child in expected_offspring(stem):
            if not child.get("blank") and child.get("offspring_stem"):
                out.add(child["offspring_stem"])
    return out


def scope_note(unlisted: int, cut_recordings: int = 0) -> str:
    """The plain line under the summary: it counts videos of every tray type,
    the per-video table lists only the supported types; and the table lists a
    recording already fully cut (with its cutting progress), which the summary
    does not count (its videos are counted where they are)."""
    if unlisted:
        text = ("Counts videos of every tray type, %s of them on Easy or Flat trays, which "
                "the per-video table below does not list (it lists only the tray types the "
                "pipeline supports)." % format(unlisted, ","))
    else:
        text = ("Counts videos of every tray type; the per-video table below lists only the "
                "tray types the pipeline supports (none of these videos is on another type).")
    if cut_recordings:
        text += (" The table also lists %s recording%s already cut, which %s not counted here "
                 "(their videos are)." % (format(cut_recordings, ","),
                                          "" if cut_recordings == 1 else "s",
                                          "is" if cut_recordings == 1 else "are"))
    return text


def summarise(files: Mapping[str, Mapping], project: Optional[str] = None,
              cohort: Optional[str] = None,
              sheet: Optional[SheetInfo] = None) -> Summary:
    """The summary for ``project`` / ``cohort`` (None = All) from the folder
    scan's result ``files`` (``{stem: info}``).

    The rows always count VIDEOS by place, every scanned video in exactly one
    row, so nothing found is left out whatever the sheets say. With usable
    sheet information the sessions on the sheets are also counted per place
    (``Row.sheet_count``) with lines for the sheets' own denominator, the
    sessions with no video yet and the videos with no sheet row; what the
    dashboard shows of it is the one line ``Summary.note`` and its tooltip.
    Without usable sheet information there is no line (or, if the file could
    not be read, a line that says so).
    """
    from mousereach.census.locate_sessions import tally

    sheet = sheet or SheetInfo()
    elements: Dict[str, str] = {}
    for stem, info in files.items():
        if not matches(stem, project, cohort):
            continue
        place = place_of(info)
        if place:
            elements[stem] = place
    counts = tally({}, elements)["by_element"]
    rows = _rows(counts)
    unlisted = sum(1 for stem in elements if not tray_listed_in_table(files[stem]))
    cut_recordings = sum(1 for stem, info in files.items()
                         if stem not in elements and matches(stem, project, cohort)
                         and place_of(info) is None and tray_listed_in_table(info))
    if sheet.usable:
        _add_sheet_counts(rows, files, project, cohort, sheet, tally)
        result = _against_sheets(rows, files, project, cohort, sheet)
        result.total = len(elements)
        result.unlisted = unlisted
        result.cut_recordings = cut_recordings
        result.scope_note = scope_note(unlisted, cut_recordings)
        return result
    if sheet.status == "unreadable":
        note = UNREADABLE_SHEETS_NOTE
        tip = "Why: %s" % (sheet.detail or "no reason given")
    else:
        note, tip = "", ""
    return Summary(rows=rows, column="Videos", against_sheets=False,
                   note=note, note_tooltip=tip, total=len(elements), unlisted=unlisted,
                   cut_recordings=cut_recordings,
                   scope_note=scope_note(unlisted, cut_recordings))


def _rows(counts: Mapping[str, int]) -> List[Row]:
    rows = []
    for key in MAIN_PLACES + EXTRA_PLACES:
        n = int(counts.get(key, 0) or 0)
        if key in EXTRA_PLACES and n == 0:
            continue
        rows.append(Row(key, LABELS[key], n, TOOLTIPS.get(key, "")))
    return rows


def _sheet_places(files, project, cohort, sheet, tally) -> Dict[str, int]:
    """Sessions on the sheets by place (NO_VIDEO: nothing anywhere yet)."""
    singles = {s: i for s, i in files.items() if "," not in s}
    waiting = _offspring_of_waiting_recordings(files)
    elements: Dict[str, str] = {}
    for key in sheet.sessions:
        if not matches(key, project, cohort):
            continue
        info = singles.get(key)
        if info is not None:
            place = place_of(info) or OTHER
        elif key in waiting:
            place = TO_CUT
        else:
            place = NO_VIDEO
        elements[key] = place
    return tally({}, elements)["by_element"]


def _add_sheet_counts(rows, files, project, cohort, sheet, tally) -> None:
    by_place = _sheet_places(files, project, cohort, sheet, tally)
    for r in rows:
        r.sheet_count = int(by_place.get(r.key, 0) or 0)
    have = {r.key for r in rows}
    for key, n in by_place.items():
        # A place with sheet sessions but no video row (an extra place that is
        # empty of videos) still shows, so the sheet column adds up.
        if key not in have and key != NO_VIDEO and n:
            rows.append(Row(key, LABELS.get(key, key), 0, TOOLTIPS.get(key, ""), int(n)))


def _against_sheets(rows, files, project, cohort, sheet) -> Summary:
    singles = [s for s in files if "," not in s]
    no_row, not_expected = 0, 0
    for stem in singles:
        if stem in sheet.sessions or not matches(stem, project, cohort):
            continue
        if _expected_on_sheets(stem, sheet):
            no_row += 1
        else:
            not_expected += 1
    sheet_total = sum(1 for k in sheet.sessions if matches(k, project, cohort))
    placed = sum(r.sheet_count or 0 for r in rows)
    no_video = sheet_total - placed
    lines = [
        Row("sheet_sessions", "Sessions on the sheets", None,
            "Sessions the tracking sheets list (hand-scores file), for the project "
            "and cohort chosen.", sheet_total),
        Row(NO_VIDEO, LABELS[NO_VIDEO], None,
            "Sessions the tracking sheets list that have no video on the server yet, "
            "and none waiting to be cut.", no_video),
        Row("no_sheet_row", "Videos with no sheet row", no_row,
            "Videos the hand-scores file could cover (pillar tray, a project and "
            "cohort with a sheet) that have no row in it."),
        Row("not_expected", "Videos not expected on the sheets", not_expected,
            "Videos the sheets cannot cover (Easy and Flat trays, projects or "
            "cohorts without a sheet, suspended sessions)."),
    ]
    return Summary(
        rows=rows, column="Videos", sheet_column="On the sheets", against_sheets=True,
        note=sheets_line(sheet_total, no_video),
        note_tooltip=(
            "Sessions are the ones the tracking sheets (the hand-scores file) list "
            "for the project and cohort chosen. 'No video yet' means no video on "
            "the server and none waiting inside a recording to be cut.\n"
            "Videos with no sheet row: %s (pillar trays the file could cover).\n"
            "Videos not expected on the sheets: %s (Easy and Flat trays, projects "
            "or cohorts without a sheet, suspended sessions)."
            % (format(no_row, ","), format(not_expected, ","))),
        sheet_total=sheet_total, sheet_lines=lines)


# --------------------------------------------------------------------------
# The focus: a lab's list of the animals (or sessions) that matter most
# --------------------------------------------------------------------------
# A lab can name, in its shared settings, a list of animals whose progress it
# wants to see on its own ("dashboard_focus": {"label": ..., "subjects_file":
# ..., "sessions_file": ...}; a relative path is read in the shared pipeline
# folder). WHICH animals is a lab fact: the list is a file the lab keeps, never
# part of this tool. The subjects file is read the way mousereach-aspa-feed
# reads its --subjects-file (aspa.feed.load_subjects: either spelling of an
# id), a sessions file the way it reads --sessions-file. When a sessions file
# is named, the focus is those sessions; otherwise every session of the
# listed animals.
#
# With the focus on, tab 1 shows the same places for those sessions only, in
# pellets first and videos second, and what is left to do:
# * a session is counted once, where it is: a video found by the folder scan in
#   its place; a session inside a recording still waiting to be cut as waiting
#   to be cut; a session on the tracking sheets (or in the sessions file) with
#   no video anywhere yet as "no video yet";
# * its pellets are the pellets the tracking sheets score for it, or a full
#   tray when it has no sheet row; an Easy or Flat tray has no pellets to decide
#   (it is never segmented or given outcomes) and counts as a video only;
# * a filed session's pellets are done. In triage the pellets still waiting for
#   an answer are the ones left (the review return's last check of the bundle,
#   kept by the watcher in its status cache -- read, never worked out here, so
#   the count stays as fast as before); a bundle the watcher has not checked
#   yet counts every pellet as left, and the tooltip says how many such videos
#   there are. Everywhere else every pellet is left.

FOCUS_SETTING = "dashboard_focus"
FOCUS_PREFIX = "focus:"          # saved-count key prefix of the focus summaries
FULL_TRAY_PELLETS = 20           # a run presents twenty pellets one at a time


@dataclass(frozen=True)
class Focus:
    """The lab's focus list, as read. ``status``: "none" (no list set up),
    "ok", or "unreadable" (``detail`` says why)."""
    status: str = "none"
    label: str = ""
    subjects: frozenset = frozenset()          # lab-form ids (aspa.feed.normalise_subject)
    sessions: Optional[frozenset] = None       # pipeline-form names, when a sessions file is set
    detail: str = ""

    @property
    def usable(self) -> bool:
        return self.status == "ok" and bool(self.subjects or self.sessions)


def _setting_path(value) -> Optional["object"]:
    from pathlib import Path
    if not value:
        return None
    p = Path(str(value))
    if not p.is_absolute():
        from mousereach.config import Paths
        root = getattr(Paths, "NAS_ROOT", None)
        if not root:
            raise ValueError("relative path %s and no shared pipeline folder" % p)
        p = Path(root) / p
    return p


def read_focus() -> Focus:
    """Read the focus list once (worker thread: the settings and the list are on
    the shared drive). Never raises."""
    try:
        from mousereach.config import lab_setting
        cfg = lab_setting(FOCUS_SETTING)
    except Exception as e:
        return Focus(status="unreadable", detail=str(e))
    if not isinstance(cfg, dict) or not (cfg.get("subjects_file") or cfg.get("sessions_file")):
        return Focus(status="none")
    label = str(cfg.get("label") or "the listed animals")
    try:
        from mousereach.aspa.feed import load_subjects
        subjects = frozenset()
        if cfg.get("subjects_file"):
            subjects = frozenset(load_subjects(path=_setting_path(cfg["subjects_file"])))
        sessions = None
        if cfg.get("sessions_file"):
            # Resolved and read exactly as the lab's work order reads a
            # session_list (watcher.work_priority), so the box counts the
            # sessions the watcher and the review tools put first -- but a
            # file that cannot be read is said here, not taken as empty.
            from mousereach.aspa.import_collages import read_sessions_file
            from mousereach.watcher.work_priority import session_list_path
            path = session_list_path(cfg["sessions_file"])
            if path is None:
                raise ValueError("no shared pipeline folder to find %s in"
                                 % cfg["sessions_file"])
            listed, _bad = read_sessions_file(path)
            sessions = frozenset(s.upper() for s in listed)
    except Exception as e:
        return Focus(status="unreadable", label=label, detail=str(e))
    return Focus(status="ok", label=label, subjects=subjects, sessions=sessions)


def in_focus(stem: str, focus: Focus) -> bool:
    """Is this single-animal video (or session name) one the focus counts?"""
    if focus.sessions is not None:
        return stem.upper() in focus.sessions
    return any(_lab_form(tok) in focus.subjects for tok in _animal_tokens(stem))


@lru_cache(maxsize=65536)
def _lab_form(token: str) -> str:
    from mousereach.aspa.feed import normalise_subject
    return normalise_subject(token)


def read_open_pellets() -> Dict[str, int]:
    """``{video: pellets still waiting for an answer}`` for every triage bundle
    the watcher's review return has checked, from its status cache on this
    machine (watcher.review_return), or {} when there is none or it was made by
    other rules than this code's. Worker thread; never raises."""
    try:
        from mousereach.watcher import review_return as rr
        path = rr.review_status_cache_path()
        if path is None or not path.is_file():
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            doc = _json.load(fh)
        section = (doc or {}).get("statuses") or {}
        if section.get("code") != rr._status_code_stamp():
            return {}
        out: Dict[str, int] = {}
        for ent in (section.get("entries") or {}).values():
            st = (ent or {}).get("s") or {}
            vid = st.get("video_id")
            if not vid or st.get("seg_failed") or st.get("seg_needs_human"):
                continue        # held for its cuts: every pellet is still to do
            out[str(vid)] = len(st.get("unresolved") or ())
        return out
    except Exception as e:
        _log.warning("could not read the review status cache for open pellets: %s", e)
        return {}


def _pellets_of(stem: str, sheet: SheetInfo) -> int:
    if _is_outcome_free(stem):
        return 0
    n = sheet.pellets.get(stem)
    return int(n) if n else FULL_TRAY_PELLETS


FOCUS_LABELS = dict(LABELS)
FOCUS_LABELS[TO_CUT] = "Inside recordings waiting to be cut"


def summarise_focus(files: Mapping[str, Mapping], focus: Focus,
                    project: Optional[str] = None, cohort: Optional[str] = None,
                    sheet: Optional[SheetInfo] = None,
                    open_pellets: Optional[Mapping[str, int]] = None) -> Summary:
    """The tab 1 summary for the focus sessions only (module comment above):
    per place, pellets (``Row.pellets``) and videos (``Row.count``), and the
    totals left to do."""
    from mousereach.census.locate_sessions import tally

    sheet = sheet or SheetInfo()
    open_pellets = open_pellets or {}
    places: Dict[str, str] = {}
    for stem, info in files.items():
        if "," in stem or not matches(stem, project, cohort) or not in_focus(stem, focus):
            continue
        place = place_of(info)
        if place:
            places[stem] = place
    waiting = _offspring_of_waiting_recordings(files)
    listed = set(focus.sessions) if focus.sessions is not None else set(
        k for k in (sheet.sessions if sheet.usable else ()) if in_focus(k, focus))
    for stem in sorted((waiting | listed) - set(places)):
        if not matches(stem, project, cohort) or not in_focus(stem, focus):
            continue
        places[stem] = TO_CUT if stem in waiting else NO_VIDEO
    videos = tally({}, places)["by_element"]

    pellets: Dict[str, int] = {}
    left = done = unchecked = 0
    for stem, place in places.items():
        n = _pellets_of(stem, sheet)
        if place == DECIDED:
            here = 0            # decided not usable: its pellets are neither left nor done
        elif place == FILED:
            here, done = n, done + n
        elif place == TRIAGE and stem in open_pellets:
            here = min(int(open_pellets[stem]), n) if n else 0
            left, done = left + here, done + (n - here)
        else:
            if place == TRIAGE:
                unchecked += 1
            here = n
            left += n
        pellets[place] = pellets.get(place, 0) + here

    rows: List[Row] = []
    for key in MAIN_PLACES + EXTRA_PLACES + [NO_VIDEO]:
        nv = int(videos.get(key, 0) or 0)
        if key not in MAIN_PLACES and nv == 0:
            continue
        tip = TOOLTIPS.get(key, "")
        if key == TO_CUT:
            tip = "Sessions inside eight-camera recordings that have not been cut yet."
        elif key == NO_VIDEO:
            tip = "Sessions listed (tracking sheets or the focus list) with no video yet."
        elif key == TRIAGE:
            tip += " Pellets: the ones still waiting for an answer."
        rows.append(Row(key, FOCUS_LABELS[key], nv, tip, pellets=pellets.get(key, 0)))
    videos_left = sum(n for k, n in videos.items() if k not in SETTLED_PLACES)
    note = "Left to do: %s pellets in %s videos (%s pellets done)." % (
        format(left, ","), format(videos_left, ","), format(done, ","))
    tip = ("Pellets: filed pellets are done; in triage the pellets still waiting for "
           "an answer are left; everywhere else every pellet is left. A video's "
           "pellets are those the tracking sheets score, or %d when it has none; Easy "
           "and Flat trays have none. Videos include sessions with no video yet."
           % FULL_TRAY_PELLETS)
    if unchecked:
        tip += ("\n%s video%s in triage not yet checked by the watcher: every pellet "
                "counted as left." % (format(unchecked, ","), "" if unchecked == 1 else "s"))
    return Summary(rows=rows, column="Videos", note=note, note_tooltip=tip,
                   total=len(places), focus_label=focus.label, pellets_left=left,
                   videos_left=videos_left, pellets_done=done)


def remaining_text(s: Optional[Summary]) -> str:
    """The always-visible focus box (tab 1 and the phone Progress tab): what of
    the focus list still waits for a person, pellets first and then videos,
    for triage and for re-segmentation. "" when ``s`` is not a focus summary."""
    if s is None or not s.focus_label:
        return ""

    def part(key, words):
        r = s._row(key)
        p, v = (int(r.pellets or 0), int(r.count or 0)) if r is not None else (0, 0)
        return "Waiting for %s: %s pellets, %s videos" % (words, format(p, ","),
                                                        format(v, ","))
    return "%s\n%s\n%s" % (s.focus_label, part(TRIAGE, "triage"),
                           part(RESEG, "resegmentation"))


REMAINING_TOOLTIP = (
    "The sessions of the lab's focus list that wait for a person. Triage: the "
    "pellets still waiting for an answer (every pellet of a bundle the watcher has "
    "not checked yet). Resegmentation: every pellet of the video. A video's pellets "
    "are those the tracking sheets score, or %d when it has none." % FULL_TRAY_PELLETS)


# --------------------------------------------------------------------------
# The last count, kept on disk
# --------------------------------------------------------------------------
# Counting walks the whole pipeline tree, which takes most of a minute over the
# network. So that the dashboard never opens on an empty "Counting..." table once
# a count has been made on this machine, every finished count is saved here, and
# the next launch shows it at once (with the time it was made) while the new count
# runs. The saved count is also made with no window open: a processing server
# runs ``mousereach-dashboard-recount`` (main_recount, below) on a schedule, so
# the file is never more than an hour or so old even when nobody presses
# "Refresh counts" (the phone Progress tab shows only the saved count).
# What is saved is what the summary table and its status line show: the
# summary for every project / cohort choice (computed from that count, so
# choosing a project needs no new count), the choices themselves, and when the
# count was made. The per-video table is not saved.
#
# One file per processing root (next to the other cache files). A machine's
# processing root is its own local disk, so that is one file per machine; where
# a processing root is shared, everyone using it reads and writes the same file
# and the newest count wins.
# A missing file, an unreadable one or one from another format is simply no
# saved count: one line in the log, nothing on the screen.

import json as _json
import logging as _logging
import os as _os
import time as _time

_log = _logging.getLogger(__name__)

COUNTS_FILE = "dashboard_counts.json"
COUNTS_FORMAT = 1


def counts_path(processing_root):
    """Where this machine's saved count lives, or None with no processing root."""
    if not processing_root:
        return None
    from pathlib import Path
    return Path(processing_root) / COUNTS_FILE


def filter_key(project: Optional[str], cohort: Optional[str]) -> str:
    """The saved summary's key for a project / cohort choice (None = All)."""
    return "%s|%s" % (project or "", cohort or "")


def summary_to_dict(s: "Summary") -> dict:
    from dataclasses import asdict
    return asdict(s)


def summary_from_dict(d: Mapping) -> "Summary":
    def rows(items):
        return [Row(**r) for r in items]
    d = dict(d)
    d["rows"] = rows(d.get("rows", []))
    d["sheet_lines"] = rows(d.get("sheet_lines", []))
    return Summary(**d)


def summaries_for_every_choice(files: Mapping[str, Mapping], catalog: Mapping[str, Mapping[str, str]],
                               sheet: Optional[SheetInfo] = None,
                               focus: Optional[Focus] = None,
                               open_pellets: Optional[Mapping[str, int]] = None) -> Dict[str, dict]:
    """The summary (as plain data) for All, for each project and for each of its
    cohorts, from one count ``files``; with a usable ``focus`` also the focus
    summary for each choice (key ``FOCUS_PREFIX`` + the choice's key)."""
    out: Dict[str, dict] = {}
    choices = [(None, None)]
    for project in sorted(catalog):
        choices.append((project, None))
        choices.extend((project, nn) for nn in sorted(catalog[project]))
    for project, cohort in choices:
        out[filter_key(project, cohort)] = summary_to_dict(
            summarise(files, project=project, cohort=cohort, sheet=sheet))
    if focus is not None and focus.usable:
        # The focus sessions (and the recordings that hold some) first, once:
        # each choice then counts a few thousand names, not the whole tree.
        mine = {s: i for s, i in files.items()
                if ("," in s and place_of(i) == TO_CUT) or ("," not in s and in_focus(s, focus))}
        # Only the choices that can hold a focus session are counted; any other
        # shows the empty focus summary (SavedCounts.summary_for).
        names = [s for s in mine if "," not in s]
        # Sessions still inside a recording waiting to be cut count too
        # (summarise_focus puts them in "waiting to be cut").
        names += [k for k in _offspring_of_waiting_recordings(mine)
                  if k not in mine and in_focus(k, focus)]
        names += [k for k in (focus.sessions or ()) if k not in mine]
        if sheet is not None and sheet.usable and focus.sessions is None:
            names += [k for k in sheet.sessions if k not in mine and in_focus(k, focus)]
        present = {(None, None)}
        for stem in names:
            for p, nn, _label in identities(stem):
                present.update({(p, None), (p, nn)})
        for project, cohort in choices:
            if (project, cohort) in present:
                out[FOCUS_PREFIX + filter_key(project, cohort)] = summary_to_dict(
                    summarise_focus(mine, focus, project, cohort, sheet, open_pellets))
    return out


SAVE_TRIES = 20              # swaps tried before a refused save gives up (about a second)
SAVE_RETRY_WAIT_S = 0.05


def save_counts(path, counted_at: float, catalog: Mapping, summaries: Mapping[str, dict]) -> None:
    """Write the saved count atomically (a temporary file, then a rename), so a
    reader never sees half a file. Raises on failure: the caller says so."""
    from pathlib import Path
    path = Path(path)
    data = {"format": COUNTS_FORMAT, "counted_at": float(counted_at),
            "catalog": {p: dict(c) for p, c in catalog.items()},
            "summaries": dict(summaries)}
    import threading
    tmp = path.with_name("%s.%d.tmp" % (path.name, threading.get_ident()))   # one per writer
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            _json.dump(data, fh)
        # On Windows the swap is refused while a reader has the file open (the
        # next launch, another login reading it): try again for a moment.
        for attempt in range(SAVE_TRIES):
            try:
                _os.replace(str(tmp), str(path))
                break
            except PermissionError:
                if attempt == SAVE_TRIES - 1:
                    raise
                _time.sleep(SAVE_RETRY_WAIT_S)
    except BaseException:
        # A save that fails (the file belongs to another login, the folder is
        # full) leaves nothing behind.
        try:
            _os.remove(str(tmp))
        except OSError:
            pass
        raise


def save_count(path, files: Mapping[str, Mapping], sheet: Optional[SheetInfo] = None,
               focus: Optional[Focus] = None,
               open_pellets: Optional[Mapping[str, int]] = None,
               counted_at: Optional[float] = None) -> None:
    """Keep one count ``files`` as the saved count tab 1 opens with: the
    choices it offers and the summary of each (with the focus summaries when
    a focus list is set up). Raises on failure."""
    catalog = build_catalog(files, extra_projects=settings_projects())
    summaries = summaries_for_every_choice(files, catalog, sheet, focus=focus,
                                           open_pellets=open_pellets)
    save_counts(path, _time.time() if counted_at is None else counted_at, catalog, summaries)


def recount(path, progress=None) -> Optional["SavedCounts"]:
    """The dashboard's count, without its window: read the pipeline folders
    (folder_scan.scan_pipeline_folders), the tracking sheets, the lab's focus
    list and the triage pellets still open, exactly as tab 1's Refresh counts
    does, save it to ``path`` and return it as loaded back. Slow (most of a
    minute): run it off the screen's thread. Raises when the count fails."""
    from .folder_scan import scan_pipeline_folders
    files = scan_pipeline_folders(progress=progress)
    sheet = read_sheet_info()
    focus = read_focus()
    open_pellets = read_open_pellets() if focus.usable else {}
    save_count(path, files, sheet, focus, open_pellets)
    return load_counts(path)


# The machine roles (watcher mode) that count the pipeline folders by
# themselves: the dashboard when it opens, and the scheduled count below. A
# graphics-card PC (mode dlc_pc) shares one network session between its watcher
# and everything else on it, and a walk of the whole pipeline tree from there
# starves the watcher: it counts only when a person presses "Count". An unknown
# role is treated as that one.
AUTO_COUNT_ROLES = ("processing_server", "standalone")


def auto_count_allowed() -> bool:
    """True when this machine's role is one that counts the pipeline folders by
    itself (the role is read the way the watcher reads it: WatcherConfig.load();
    unset reads as a graphics-card PC, and so does anything that cannot be read)."""
    try:
        from mousereach.config import WatcherConfig
        return WatcherConfig.load().mode in AUTO_COUNT_ROLES
    except Exception:
        return False


def main_recount(argv=None) -> int:
    """``mousereach-dashboard-recount``: make the dashboard's count with no
    window open and save it where tab 1 and the phone Progress tab read it.

    WHY: the saved count was only as new as the last time a person pressed
    "Refresh counts", so the numbers a reviewer opened on could be days old. A
    processing server runs this on a schedule (docs/REVIEW_TOOLS.md, "The last
    count is kept", gives the task). It is ``recount`` and nothing else: the
    same folders, the same rules, the same file.

    Exit code 0: counted and saved. 1: the count or the save failed (the
    saved count is left as it was, and the reason is printed). 2: this
    machine's role does not count by itself and ``--force`` was not given, or
    there is no processing root to save in.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="mousereach-dashboard-recount",
        description=("Count where the videos are (the pipeline dashboard's tab 1) "
                     "without opening the dashboard, and save the count the "
                     "dashboard and the phone Progress tab open with."))
    parser.add_argument("--out", default=None,
                        help="save to this file instead of dashboard_counts.json in "
                             "the processing root (to look at a count without "
                             "replacing the saved one)")
    parser.add_argument("--force", action="store_true",
                        help="count even on a machine whose role does not count by "
                             "itself (a graphics-card PC: the walk of the shared "
                             "drive slows that PC's watcher)")
    parser.add_argument("--quiet", action="store_true",
                        help="print one line for a finished count instead of the "
                             "steps and the table (a scheduled run's log stays short)")
    args = parser.parse_args(argv)

    if not args.force and not auto_count_allowed():
        print("[--] not counted: this machine's role does not count the pipeline "
              "folders by itself (use --force to count anyway)")
        return 2
    if args.out:
        path = args.out
    else:
        from mousereach.config import Paths
        path = counts_path(getattr(Paths, "PROCESSING_ROOT", None))
        if path is None:
            print("[!!] not counted: no processing root is set up to save the count in")
            return 2

    started = _time.time()

    def say(message):
        print("%6.1f s  %s" % (_time.time() - started, message), flush=True)

    try:
        saved = recount(path, progress=None if args.quiet else say)
        if saved is None:
            raise RuntimeError("the saved count could not be read back from %s" % path)
    except Exception as e:
        print("[!!] count failed after %.0f s: %s: %s"
              % (_time.time() - started, type(e).__name__, e))
        return 1
    everything = saved.summary_for(None, None)
    say("[OK] saved %s: %s videos" % (path, format(everything.total, ",")))
    if args.quiet:
        return 0
    for row in everything.shown_rows():
        print("    %-48s %7s" % (row.label, format(int(row.count or 0), ",")))
    box = saved.remaining_text()
    if box:
        print("    " + box.replace("\n", "\n    "))
    return 0


@dataclass
class SavedCounts:
    counted_at: float
    catalog: Dict[str, Dict[str, str]]
    summaries: Dict[str, "Summary"]

    def summary_for(self, project: Optional[str], cohort: Optional[str],
                    focus: bool = False) -> Optional["Summary"]:
        key = filter_key(project, cohort)
        if not focus:
            return self.summaries.get(key)
        hit = self.summaries.get(FOCUS_PREFIX + key)
        if hit is None and self.has_focus():
            # A choice that holds none of the focus sessions: every place empty.
            hit = summarise_focus({}, Focus(status="ok", label=self.focus_label()),
                                  project, cohort)
        return hit

    def has_focus(self) -> bool:
        return (FOCUS_PREFIX + filter_key(None, None)) in self.summaries

    def remaining_text(self) -> str:
        """The focus box for the whole list (every project and cohort)."""
        return remaining_text(self.summaries.get(FOCUS_PREFIX + filter_key(None, None)))

    def focus_label(self) -> str:
        s = self.summaries.get(FOCUS_PREFIX + filter_key(None, None))
        return s.focus_label if s is not None else ""


def _sane_time(value) -> float:
    """A saved count's time, or ValueError: a number that is finite, after the
    year 2001 and no more than a day ahead of now. Anything else makes the file
    count as unreadable, so the time can always be shown."""
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("counted_at is not a time: %r" % (value,))
    value = float(value)
    if not math.isfinite(value) or not (1e9 <= value <= _time.time() + 86400):
        raise ValueError("counted_at is not a sane time: %r" % (value,))
    _time.localtime(value)                  # raises if the platform cannot show it
    return value


def load_counts(path) -> Optional[SavedCounts]:
    """The saved count, or None when there is none that can be used (no file, a
    file that cannot be read, or one from another format). A bad file is said
    once in the log and ignored; it is never an error on the screen."""
    if path is None:
        return None
    from pathlib import Path
    path = Path(path)
    try:
        if not path.is_file():
            return None
        with open(path, "r", encoding="utf-8") as fh:
            data = _json.load(fh)
        if not isinstance(data, dict) or data.get("format") != COUNTS_FORMAT:
            _log.warning("saved dashboard count %s is from another format; ignored", path)
            return None
        summaries = {k: summary_from_dict(v) for k, v in data["summaries"].items()}
        if filter_key(None, None) not in summaries:
            raise ValueError("no summary for All")
        counted_at = _sane_time(data["counted_at"])
        return SavedCounts(counted_at,
                           {p: dict(c) for p, c in data["catalog"].items()}, summaries)
    except Exception as e:
        _log.warning("saved dashboard count %s could not be used (%s); ignored", path, e)
        return None


def format_when(stamp: float, now: Optional[float] = None) -> str:
    """"14:05" for a time today, "2026-12-01 14:05" for another day."""
    now = _time.time() if now is None else now
    day = _time.strftime("%Y-%m-%d", _time.localtime(stamp))
    if day == _time.strftime("%Y-%m-%d", _time.localtime(now)):
        return _time.strftime("%H:%M", _time.localtime(stamp))
    return "%s %s" % (day, _time.strftime("%H:%M", _time.localtime(stamp)))


if __name__ == "__main__":
    # ``python -m mousereach.dashboard.summary``: the same command without its
    # Scripts shim (a scheduled task must not depend on a shim an interrupted
    # reinstall can remove). Run through the imported module, so the count is
    # saved and read back by one copy of these classes.
    import sys as _sys
    from mousereach.dashboard.summary import main_recount as _main
    _sys.exit(_main())

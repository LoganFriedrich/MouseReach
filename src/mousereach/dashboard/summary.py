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
}

MAIN_PLACES = [TO_CUT, TO_POSE, POSED, IN_PROGRESS, RESEG, TRIAGE, FILED]
EXTRA_PLACES = [NEW_POSE, STOPPED, SET_ASIDE, OTHER]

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
    return SheetInfo(
        status="ok", sessions=frozenset(scores),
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
# The last count, kept on disk
# --------------------------------------------------------------------------
# Counting walks the whole pipeline tree, which takes a minute or more over the
# network. So that the dashboard never opens on an empty "Counting..." table once
# a count has been made on this machine, every finished count is saved here, and
# the next launch shows it at once (with the time it was made) while the new count
# runs. What is saved is what the summary table and its status line show: the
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
                               sheet: Optional[SheetInfo] = None) -> Dict[str, dict]:
    """The summary (as plain data) for All, for each project and for each of its
    cohorts, from one count ``files``."""
    out: Dict[str, dict] = {}
    choices = [(None, None)]
    for project in sorted(catalog):
        choices.append((project, None))
        choices.extend((project, nn) for nn in sorted(catalog[project]))
    for project, cohort in choices:
        out[filter_key(project, cohort)] = summary_to_dict(
            summarise(files, project=project, cohort=cohort, sheet=sheet))
    return out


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
        _os.replace(str(tmp), str(path))
    except BaseException:
        # A save that fails (the file belongs to another login, the folder is
        # full) leaves nothing behind.
        try:
            _os.remove(str(tmp))
        except OSError:
            pass
        raise


@dataclass
class SavedCounts:
    counted_at: float
    catalog: Dict[str, Dict[str, str]]
    summaries: Dict[str, "Summary"]

    def summary_for(self, project: Optional[str], cohort: Optional[str]) -> Optional["Summary"]:
        return self.summaries.get(filter_key(project, cohort))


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

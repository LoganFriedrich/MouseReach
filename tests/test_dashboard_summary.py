"""The dashboard's headline summary: where the videos are, by place.

WHY: a person opening the dashboard wants to know how many videos are waiting
to be cut, posed, analyzed, reviewed or filed -- not scroll one row per video.
The counts come from the dashboard's own folder scan (one place per video, the
highest folder_scan._PRIORITY winning) and the census's tally; this module only names the
places in plain words, filters them by project and cohort, and, when the lab
has told the tool about its tracking sheets, counts against the sessions on
the sheets.

Everything here is built from invented names under tmp_path; no real folder,
database or sheet is read.
"""
import json
from types import SimpleNamespace

import pytest

from mousereach.dashboard import summary as sm


def _f(stage, **kw):
    info = {"current_stage": stage}
    info.update(kw)
    return info


def _v(i, project="PROJA", cohort=1, tray="P"):
    return "2099%04d_%s%02d%02d_%s1" % (i, project, cohort, (i % 90) + 1, tray)


def _files(**by_stage):
    """{stem: info} with n videos per stage, project PROJA cohort 01."""
    out, i = {}, 0
    for stage, n in by_stage.items():
        for _ in range(n):
            i += 1
            out[_v(i)] = _f(stage)
    return out


def _recording(date, project="PROJA", cohort=1):
    """A multi-animal recording's name: eight animals of one cohort."""
    animals = ",".join("%s%02d%02d" % (project, cohort, n) for n in range(1, 9))
    return "%s_%s_P1" % (date, animals)


def _labels(summary):
    return {r.key: r.count for r in summary.rows}


# --- the places ---------------------------------------------------------------

def test_one_row_per_place_in_the_order_a_video_travels():
    files = _files(raw_collage=2, cropped=3, dlc_complete=4, processing=1,
                   deep_review=5, triage=6, analyzed=7)
    s = sm.summarise(files)
    assert [r.key for r in s.rows] == [
        "to_cut", "to_pose", "posed", "in_progress", "reseg", "triage", "filed"]
    assert [r.count for r in s.rows] == [2, 3, 4, 1, 5, 6, 7]
    assert s.total == 28 == len(files)
    assert s.column == "Videos" and not s.against_sheets


def test_waiting_for_a_person_names_re_segmentation_and_triage_apart():
    s = sm.summarise(_files(deep_review=1, triage=2))
    labels = {r.key: r.label for r in s.rows}
    assert labels["reseg"] == "Waiting for a person: re-segmentation"
    assert labels["triage"] == "Waiting for a person: triage"


def test_stopped_and_odd_places_show_only_when_something_is_there():
    s = sm.summarise(_files(analyzed=1))
    assert [r.key for r in s.rows] == sm.MAIN_PLACES
    s = sm.summarise(_files(failed=2, quarantined=1, parked_for_repose=3))
    counts = _labels(s)
    assert counts["stopped"] == 2 and counts["set_aside"] == 1 and counts["new_pose"] == 3
    assert s.total == 6


def test_every_scanned_video_is_in_exactly_one_row():
    files = _files(raw_collage=1, cropped=2, dlc_complete=3, processing=4, deep_review=5,
                   triage=6, analyzed=7, failed=8, quarantined=9, parked_for_repose=10,
                   some_new_stage=11)
    s = sm.summarise(files)
    assert sum(r.count for r in s.rows) == s.total == len(files)
    assert _labels(s)["other"] == 11


def test_a_recording_already_cut_is_not_waiting_to_be_cut():
    files = {
        "20990101_PROJA0101,PROJA0102_P1": _f("raw_collage", crop_state="cropped"),
        "20990102_PROJA0101,PROJA0102_P1": _f("raw_collage", crop_state="partial"),
        "20990103_PROJA0101,PROJA0102_P1": _f("raw_collage", crop_state="uncropped"),
        "20990104_PROJA0101,PROJA0102_P1": _f("raw_collage"),
    }
    s = sm.summarise(files)
    assert _labels(s)["to_cut"] == 3
    assert s.total == 3


def test_a_video_in_two_folders_is_counted_once_where_the_scan_puts_it(tmp_path, monkeypatch):
    """A video that sits in the posed folder AND has a review bundle is one
    video, in the review queue (the scan keeps the highest-priority copy)."""
    import mousereach.config as cfg
    from mousereach.config import Paths
    from mousereach.dashboard import folder_scan
    nas = tmp_path / "nas"
    dirs = {"NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed",
            "MULTI_ANIMAL_SOURCE": nas / "Unanalyzed" / "Multi-Animal",
            "SINGLE_ANIMAL_OUTPUT": nas / "Unanalyzed" / "Single_Animal",
            "DLC_STAGING": nas / "Processing" / "Posed",
            "FAILED": nas / "Processing" / "Failed",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
            "PROCESSING": tmp_path / "work" / "Processing",
            # Named so the scan never looks at this machine's real folder.
            "REPOSE_QUEUE": nas / "Processing" / "Repose_Queue"}
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, d, raising=False)

    class _NoQuarantine:
        @staticmethod
        def load():
            raise RuntimeError("no watcher config in tests")
    monkeypatch.setattr(cfg, "WatcherConfig", _NoQuarantine)
    both, posed_only = "20990101_PROJA0101_P1", "20990101_PROJA0102_P1"
    for stem in (both, posed_only):
        (dirs["DLC_STAGING"] / f"{stem}.mp4").write_text("v")
    (dirs["TRIAGE_REVIEW"] / both).mkdir()

    s = sm.summarise(folder_scan.scan_pipeline_folders())
    counts = _labels(s)
    assert counts["triage"] == 1 and counts["posed"] == 1
    assert s.total == 2


def test_the_copy_that_wins_when_a_video_is_in_two_places_is_the_documented_order():
    """docs/REVIEW_TOOLS.md and summary.py state this order; the scan's
    _PRIORITY is what really decides. Not 'the furthest along': a review-queue
    copy beats a filed one."""
    from mousereach.dashboard import folder_scan
    order = sorted(folder_scan._PRIORITY, key=lambda k: -folder_scan._PRIORITY[k])
    assert order == ["set_aside_unusable", "deep_review", "triage", "failed", "analyzed",
                     "quarantined", "processing", "dlc_complete", "parked_for_repose",
                     "cropped", "raw_collage"]


# --- project and cohort ---------------------------------------------------------

def _mixed():
    files = {}
    for i in range(3):
        files[_v(i, "PROJA", 1)] = _f("analyzed")
    for i in range(3, 5):
        files[_v(i, "PROJA", 2)] = _f("triage")
    for i in range(5, 9):
        files[_v(i, "PROJB", 1)] = _f("cropped")
    files["20990201_PROJA0101,PROJB0101_P1"] = _f("raw_collage")
    return files


def test_all_is_the_default():
    s = sm.summarise(_mixed())
    assert s.total == 10


def test_a_project_narrows_the_counts_to_that_project():
    s = sm.summarise(_mixed(), project="PROJB")
    counts = _labels(s)
    assert counts["to_pose"] == 4 and counts["filed"] == 0
    assert counts["to_cut"] == 1                  # the recording holds a PROJB animal
    assert s.total == 5


def test_a_cohort_narrows_further():
    s = sm.summarise(_mixed(), project="PROJA", cohort="02")
    assert _labels(s)["triage"] == 2 and s.total == 2


def test_a_recording_belongs_to_every_project_it_holds():
    rec = "20990201_PROJA0101,PROJB0101_P1"
    assert sm.matches(rec, "PROJA") and sm.matches(rec, "PROJB")
    assert not sm.matches(rec, "PROJC")
    assert sm.matches(rec, "PROJB", "01") and not sm.matches(rec, "PROJB", "02")


def test_projects_and_cohorts_come_from_the_data_and_the_settings():
    files = _mixed()
    cat = sm.build_catalog(files, extra_projects=["PROJZ"])
    assert sorted(cat) == ["PROJA", "PROJB", "PROJZ"]
    assert sorted(cat["PROJA"]) == ["01", "02"]
    assert cat["PROJZ"] == {}                    # named by the settings, none found yet
    # A project nobody listed in code shows up because it is in the names.
    cat = sm.build_catalog(["20990101_QQQ0301_P1"])
    assert cat == {"QQQ": {"03": "QQQ_03"}}


def test_a_lettered_cohort_is_labelled_with_its_letter_and_its_number():
    # The tool's own decoding of encoded cohorts (aspa.identity): the 7th
    # alphabet position is G.
    cat = sm.build_catalog(["20990101_ASPA0711_P1", "20990101_ASPA1011_P1",
                            "20990101_PROJA0301_P1"])
    assert cat["ASPA"]["07"] == "G (ASPA_07)"
    assert cat["ASPA"]["10"] == "J (ASPA_10)"
    assert cat["PROJA"]["03"] == "PROJA_03"      # not encoded: no letter


def test_a_blank_camera_slot_is_not_a_cohort():
    cat = sm.build_catalog(["20990101_PROJA0001,PROJA0201_P1"])
    assert cat == {"PROJA": {"02": "PROJA_02"}}


def test_settings_projects_come_from_the_filing_rules(monkeypatch):
    import mousereach.config as cfg
    monkeypatch.setattr(cfg, "filing_rules", lambda: {"PROJB": {}, "PROJA": {}})
    assert sm.settings_projects() == ["PROJA", "PROJB"]

    def broken():
        raise ValueError("damaged settings")
    monkeypatch.setattr(cfg, "filing_rules", broken)
    assert sm.settings_projects() == []          # the data still gives the projects


# --- the tracking sheets --------------------------------------------------------

def test_with_no_sheet_the_rows_are_video_counts_and_there_is_no_sheet_line():
    s = sm.summarise(_files(analyzed=2), sheet=sm.SheetInfo(status="none"))
    assert s.note == "" and s.note_tooltip == ""
    assert s.column == "Videos" and not s.against_sheets and not s.sheet_lines


def test_an_unreadable_sheet_says_why_and_still_shows_video_counts():
    s = sm.summarise(_files(analyzed=2),
                     sheet=sm.SheetInfo(status="unreadable", detail="file is locked"))
    assert s.note == sm.UNREADABLE_SHEETS_NOTE and "file is locked" in s.note_tooltip
    assert s.total == 2 and not s.against_sheets


def _sheet(keys, **kw):
    return sm.SheetInfo(status="ok", sessions=frozenset(keys), **kw)


def test_against_the_sheets_every_video_is_still_in_a_row_and_a_second_column_counts_sessions():
    on_sheet = [_v(i) for i in range(1, 7)]
    files = {
        on_sheet[0]: _f("analyzed"), on_sheet[1]: _f("analyzed"),
        on_sheet[2]: _f("triage"), on_sheet[3]: _f("processing"),
        on_sheet[4]: _f("analyzed"),            # a video the sheets do not list
    }
    # on the sheets, no video of its own yet, but its recording waits in intake
    waiting_session = "20990301_PROJA0101_P1"
    files[_recording("20990301")] = _f("raw_collage", crop_state="uncropped")
    never_arrived = "20990302_PROJA0109_P1"
    keys = on_sheet[:4] + [waiting_session, never_arrived]
    s = sm.summarise(files, sheet=_sheet(keys))
    assert s.against_sheets and s.column == "Videos" and s.sheet_column == "On the sheets"
    # The video column: every scanned video, in exactly one row.
    assert s.count("filed") == 3 and s.count("triage") == 1 and s.count("in_progress") == 1
    assert s.count("to_cut") == 1                        # the recording
    assert s.total == len(files) == sum(r.count for r in s.rows)
    # The sheet column: the sessions the sheets list, in the same places.
    assert s.sheet_count("filed") == 2 and s.sheet_count("triage") == 1
    assert s.sheet_count("in_progress") == 1
    assert s.sheet_count("to_cut") == 1                  # in its recording, waiting to be cut
    assert s.sheet_count("no_video") == 1                # the session with nothing anywhere
    assert s.sheet_count("sheet_sessions") == s.sheet_total == len(keys)
    assert (sum(r.sheet_count for r in s.rows) + s.sheet_count("no_video")) == len(keys)
    # What is shown: one short line, and the rest in its tooltip.
    assert s.note == "Tracking sheets list 6 sessions; 1 has no video yet."
    assert "Videos with no sheet row: 1" in s.note_tooltip
    assert "not expected on the sheets: 0" in s.note_tooltip
    # The table draws one number per place: extra places with no video are left out.
    assert all(r.key not in sm.EXTRA_PLACES or r.count for r in s.shown_rows())


def test_a_project_with_no_sheet_rows_still_shows_its_videos_by_place():
    files = {_v(1, "PROJA"): _f("analyzed"), _v(2, "PROJB"): _f("triage"),
             _v(3, "PROJB"): _f("triage")}
    s = sm.summarise(files, project="PROJB", sheet=_sheet([_v(1, "PROJA")]))
    assert s.count("triage") == 2 and s.total == 2
    assert s.sheet_count("triage") == 0 and s.sheet_total == 0


def test_videos_with_no_sheet_row_are_their_own_line_and_only_what_could_have_one():
    files = {
        "20990101_PROJA0101_P1": _f("analyzed"),            # on the sheets
        "20990102_PROJA0102_P1": _f("analyzed"),            # pillar tray, cohort has a sheet: missing
        "20990103_PROJA0103_E1": _f("analyzed"),            # easy tray: never hand-scored
        "20990104_PROJA0201_P1": _f("analyzed"),            # cohort with no sheet
        "20990105_PROJC0101_P1": _f("analyzed"),            # a project the lab does not require
        "20990106_PROJA0104_P1": _f("analyzed"),            # suspended session
    }
    sheet = _sheet(["20990101_PROJA0101_P1"], sheets_seen=frozenset({"PROJA_01"}),
                   required_projects=("PROJA",),
                   suspended=frozenset({"20990106_PROJA0104_P1"}))
    s = sm.summarise(files, sheet=sheet)
    assert s.count("no_sheet_row") == 1
    assert s.count("not_expected") == 4
    assert s.count("filed") == 6 and s.sheet_count("filed") == 1


def test_the_sheet_column_follows_the_project_and_cohort_chosen():
    files = {_v(1, "PROJA", 1): _f("analyzed"), _v(2, "PROJB", 1): _f("triage")}
    sheet = _sheet(list(files))
    s = sm.summarise(files, project="PROJB", sheet=sheet)
    assert s.total == 1 and s.count("triage") == 1 and s.sheet_count("triage") == 1
    assert s.count("filed") == 0 and s.sheet_count("filed") == 0 and s.sheet_total == 1


def test_sheet_information_is_read_through_the_hand_scores_settings(monkeypatch, tmp_path):
    from mousereach.watcher import hand_scores
    path = tmp_path / "scores.csv"
    path.write_text("video_key,pellet,score\n")
    monkeypatch.setattr(hand_scores, "settings", lambda: {
        "path": str(path), "required_projects": ["PROJA"],
        "suspended_sessions": [{"video_key": "20990101_PROJA0101_P1"}]})
    monkeypatch.setattr(hand_scores, "load", lambda p: (
        {"20990101_PROJA0102_P1": {1: 2}}, {"sheets_seen": ["PROJA_01"]}))
    info = sm.read_sheet_info()
    assert info.usable
    assert info.sessions == {"20990101_PROJA0102_P1"}
    assert info.sheets_seen == {"PROJA_01"} and info.required_projects == ("PROJA",)
    assert info.suspended == {"20990101_PROJA0101_P1"}


def test_no_hand_scores_file_set_up_means_no_sheet(monkeypatch):
    from mousereach.watcher import hand_scores
    monkeypatch.setattr(hand_scores, "settings", lambda: {})
    assert sm.read_sheet_info().status == "none"


def test_reading_the_sheet_never_raises(monkeypatch):
    from mousereach.watcher import hand_scores

    def boom(*a, **k):
        raise RuntimeError("share not reachable")
    monkeypatch.setattr(hand_scores, "settings", boom)
    info = sm.read_sheet_info()
    assert info.status == "unreadable" and "share not reachable" in info.detail
    monkeypatch.setattr(hand_scores, "settings", lambda: {"path": "x.csv"})
    monkeypatch.setattr(hand_scores, "load", boom)
    info = sm.read_sheet_info()
    assert info.status == "unreadable" and not info.usable


def test_the_sheet_line_reads_plainly_for_one_and_for_many():
    assert sm.sheets_line(1, 1) == "Tracking sheets list 1 session; 1 has no video yet."
    assert sm.sheets_line(1200, 3) == "Tracking sheets list 1,200 sessions; 3 have no video yet."
    assert sm.sheets_line(5, 0) == "Tracking sheets list 5 sessions; 0 have no video yet."


# --- the saved count: failed saves, and a time that cannot be shown ----------

def _saved_payload(counted_at, summaries=None):
    import json
    files = {_v(1): _f("analyzed")}
    catalog = sm.build_catalog(files)
    return json.dumps({"format": sm.COUNTS_FORMAT, "counted_at": counted_at,
                       "catalog": catalog,
                       "summaries": summaries or sm.summaries_for_every_choice(files, catalog)})


def test_a_save_that_fails_leaves_nothing_behind(tmp_path, monkeypatch):
    files = {_v(1): _f("analyzed")}
    catalog = sm.build_catalog(files)
    summaries = sm.summaries_for_every_choice(files, catalog)
    path = tmp_path / sm.COUNTS_FILE
    sm.save_counts(path, 1.7e9, catalog, summaries)             # a good file is there
    before = path.read_text()

    def refused(src, dst):
        raise PermissionError("the file belongs to another login")

    monkeypatch.setattr(sm._os, "replace", refused)             # the rename is refused
    with pytest.raises(PermissionError):
        sm.save_counts(path, 1.7e9 + 5, catalog, summaries)
    assert path.read_text() == before                           # the old file is untouched
    assert [p.name for p in tmp_path.iterdir()] == [sm.COUNTS_FILE]   # no temporary file left
    monkeypatch.undo()
    with pytest.raises(OSError):                                # the write itself fails
        sm.save_counts(tmp_path / "no_such_folder" / sm.COUNTS_FILE, 1.7e9, catalog, summaries)
    assert [p.name for p in tmp_path.iterdir()] == [sm.COUNTS_FILE]


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "-5", "0", "9e99", "1e12",
                                 '"yesterday"', "null", "true", "[1]"])
def test_a_saved_count_with_a_time_that_is_not_a_sane_time_is_ignored_with_one_log_line(
        tmp_path, caplog, bad):
    path = tmp_path / sm.COUNTS_FILE
    path.write_text(_saved_payload("@@").replace('"@@"', bad))
    with caplog.at_level("WARNING"):
        assert sm.load_counts(path) is None
    assert len([r for r in caplog.records if "saved dashboard count" in r.getMessage()]) == 1


def test_a_sane_time_is_kept_and_can_always_be_shown(tmp_path):
    import time
    for stamp in (1.7e9, time.time(), time.time() + 3600, 1e9):
        path = tmp_path / sm.COUNTS_FILE
        path.write_text(_saved_payload(stamp))
        saved = sm.load_counts(path)
        assert saved is not None and saved.counted_at == stamp
        assert sm.format_when(saved.counted_at)                 # never raises

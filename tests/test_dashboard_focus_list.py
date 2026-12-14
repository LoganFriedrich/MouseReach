"""Tab 1 can show only the lab's focus list: what is left to do for the
animals (or sessions) that matter most, in pellets first and videos second.

WHY: a lab finishing a paper needs to see how much of ITS animals' work is
left, not the whole pipeline's. Which animals is a lab fact: the list is a file
the lab keeps, named in its shared settings ("dashboard_focus"), never part of
the tool. With the box off, tab 1 is exactly as before; with no list set up
there is no box at all.

Everything here is built from invented names under tmp_path; no real folder,
database, sheet or settings file is read.
"""
import json
import time

import pytest

from mousereach.dashboard import summary as sm


def _v(i, animal="PROJA0101", tray="P1"):
    return "2099%04d_%s_%s" % (i, animal, tray)


def _f(stage):
    return {"current_stage": stage, "tray_type": "P", "ground_truths": [],
            "timestamps": {}, "locations": []}


FOCUS = sm.Focus(status="ok", label="the paper animals", subjects=frozenset({"PROJA0101"}))


def _rows(s):
    return {r.key: (r.pellets, r.count) for r in s.rows}


# --- reading the list -----------------------------------------------------------

def _settings(monkeypatch, tmp_path, value):
    import mousereach.config as cfg
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)
    real = cfg.lab_setting
    monkeypatch.setattr(cfg, "lab_setting", lambda key, default=None, strict=False:
                        value if key == sm.FOCUS_SETTING else real(key, default, strict))


def test_the_list_is_a_file_the_lab_keeps_read_like_the_feeder_reads_it(monkeypatch, tmp_path):
    (tmp_path / "animals.txt").write_text("# the paper set\nPROJA0101, PROJA0102\n\nproja0103\n")
    _settings(monkeypatch, tmp_path, {"label": "the paper animals",
                                      "subjects_file": "animals.txt"})   # in the pipeline folder
    f = sm.read_focus()
    assert f.usable and f.label == "the paper animals"
    assert f.subjects == {"PROJA0101", "PROJA0102", "PROJA0103"} and f.sessions is None


def test_no_list_set_up_means_no_focus(monkeypatch, tmp_path):
    _settings(monkeypatch, tmp_path, None)
    assert sm.read_focus().status == "none"


def test_a_list_that_cannot_be_read_says_so(monkeypatch, tmp_path):
    _settings(monkeypatch, tmp_path, {"label": "x", "subjects_file": "missing.txt"})
    f = sm.read_focus()
    assert f.status == "unreadable" and not f.usable and f.detail


def test_a_sessions_file_makes_the_focus_those_sessions(monkeypatch, tmp_path):
    (tmp_path / "sessions.txt").write_text("%s\n%s\n" % (_v(1), _v(2)))
    _settings(monkeypatch, tmp_path, {"label": "x", "sessions_file": "sessions.txt"})
    f = sm.read_focus()
    assert f.usable and f.sessions == {_v(1), _v(2)}
    files = {_v(1): _f("analyzed"), _v(3): _f("analyzed")}     # 3: same animal, not listed
    s = sm.summarise_focus(files, f)
    rows = _rows(s)
    assert rows["filed"][1] == 1 and rows["no_video"][1] == 1   # 2: listed, no video yet


# --- what the focus summary counts ----------------------------------------------

def test_places_pellets_and_what_is_left_for_the_focus_animals_only():
    files = {
        _v(1): _f("analyzed"),                     # filed: 18 pellets on the sheet, done
        _v(2): _f("triage"),                       # triage: 3 still open (watcher's check)
        _v(3): _f("triage"),                       # triage, not checked yet: all 20 left
        _v(4): _f("deep_review"),                  # re-segmentation: all left
        _v(5): _f("processing"),
        _v(6, tray="E1"): _f("analyzed"),          # Easy tray: a video, no pellets
        _v(7, animal="PROJA0199"): _f("triage"),   # not a focus animal
    }
    sheet = sm.SheetInfo(status="ok", sessions=frozenset({_v(1), _v(2), _v(8)}),
                         pellets={_v(1): 18, _v(2): 20, _v(8): 20})   # 8: no video yet
    s = sm.summarise_focus(files, FOCUS, sheet=sheet, open_pellets={_v(2): 3})
    rows = _rows(s)
    assert rows["filed"] == (18, 2)
    assert rows["triage"] == (3 + 20, 2)
    assert rows["reseg"] == (20, 1) and rows["in_progress"] == (20, 1)
    assert rows["no_video"] == (20, 1)
    assert s.pellets_left == 3 + 20 + 20 + 20 + 20 and s.videos_left == 5
    assert s.pellets_done == 18 + 17
    assert s.note == "Left to do: 83 pellets in 5 videos (35 pellets done)."
    assert "1 video in triage not yet checked" in s.note_tooltip
    assert s.total == 7 and s.focus_label == "the paper animals"


def test_a_focus_session_inside_a_recording_still_to_cut_counts_as_waiting_to_be_cut():
    rec = "20990101_%s_P1" % ",".join("PROJA01%02d" % n for n in range(1, 9))
    s = sm.summarise_focus({rec: _f("raw_collage")}, FOCUS)
    assert _rows(s)["to_cut"] == (20, 1)


def test_the_focus_box_says_what_waits_for_triage_and_resegmentation():
    files = {_v(1): _f("triage"), _v(2): _f("triage"), _v(3): _f("deep_review"),
             _v(4): _f("analyzed"), _v(5, animal="PROJA0199"): _f("deep_review")}
    s = sm.summarise_focus(files, FOCUS, open_pellets={_v(1): 3})
    assert sm.remaining_text(s) == ("the paper animals\n"
                                    "Waiting for triage: 23 pellets, 2 videos\n"
                                    "Waiting for resegmentation: 20 pellets, 1 videos")
    assert sm.remaining_text(sm.summarise(files)) == ""      # not a focus summary


def test_project_and_cohort_still_narrow_the_focus():
    files = {_v(1): _f("analyzed"), _v(2, animal="PROJB0201"): _f("analyzed")}
    focus = sm.Focus(status="ok", label="x", subjects=frozenset({"PROJA0101", "PROJB0201"}))
    assert sm.summarise_focus(files, focus, project="PROJB").total == 1


def test_open_pellets_come_from_the_watchers_last_check_made_by_this_code(monkeypatch, tmp_path):
    from mousereach.config import Paths
    from mousereach.watcher import review_return as rr
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", tmp_path, raising=False)
    entries = {"b1": {"s": {"video_id": _v(1), "unresolved": [2, 5], "seg_failed": False}},
               "b2": {"s": {"video_id": _v(2), "unresolved": [], "seg_failed": True}}}
    doc = {"format": 2, "statuses": {"code": rr._status_code_stamp(), "entries": entries}}
    rr.review_status_cache_path().write_text(json.dumps(doc))
    assert sm.read_open_pellets() == {_v(1): 2}      # held for its cuts: not counted as checked
    doc["statuses"]["code"] = "older rules"
    rr.review_status_cache_path().write_text(json.dumps(doc))
    assert sm.read_open_pellets() == {}


def test_the_saved_count_keeps_the_focus_summaries(tmp_path):
    files = {_v(1): _f("analyzed"), _v(2, animal="PROJB0201"): _f("triage")}
    catalog = sm.build_catalog(files)
    path = sm.counts_path(tmp_path)
    sm.save_counts(path, time.time(), catalog,
                   sm.summaries_for_every_choice(files, catalog, focus=FOCUS))
    saved = sm.load_counts(path)
    assert saved.has_focus() and saved.focus_label() == "the paper animals"
    assert saved.summary_for(None, None, focus=True).count("filed") == 1
    assert saved.summary_for(None, None).count("triage") == 1        # the plain one unchanged
    assert saved.remaining_text().startswith("the paper animals\nWaiting for triage: ")
    empty = saved.summary_for("PROJB", None, focus=True)             # holds no focus session
    assert empty.total == 0 and all(not r.count for r in empty.rows)


def test_saved_and_live_agree_when_focus_sessions_are_only_inside_recordings_to_cut(tmp_path):
    # Cohort 02's focus animals exist only inside two recordings still to be
    # cut; cohort 01 has one filed session. Every choice's saved focus
    # numbers must be the numbers a live count gives.
    def rec(day):
        return "209901%02d_%s_P1" % (day, ",".join("PROJA02%02d" % n for n in range(1, 9)))
    files = {rec(1): _f("raw_collage"), rec(2): _f("raw_collage"), _v(1): _f("analyzed")}
    focus = sm.Focus(status="ok", label="x", subjects=frozenset({"PROJA0101", "PROJA0203"}))
    catalog = sm.build_catalog(files)
    path = sm.counts_path(tmp_path)
    sm.save_counts(path, time.time(), catalog,
                   sm.summaries_for_every_choice(files, catalog, focus=focus))
    saved = sm.load_counts(path)
    for project, cohort in [(None, None), ("PROJA", None), ("PROJA", "01"), ("PROJA", "02")]:
        live = sm.summarise_focus(files, focus, project, cohort)
        kept = saved.summary_for(project, cohort, focus=True)
        assert (kept.note, _rows(kept)) == (live.note, _rows(live)), (project, cohort)
    assert _rows(saved.summary_for("PROJA", "02", focus=True))["to_cut"] == (40, 2)


# --- the saved count's swap on Windows ----------------------------------------

def _refusing_replace(monkeypatch, refusals):
    import os
    real = os.replace
    calls = []

    def replace(src, dst):
        calls.append(1)
        if len(calls) <= refusals:
            raise PermissionError(5, "Access is denied")
        return real(src, dst)
    monkeypatch.setattr(sm._os, "replace", replace)
    monkeypatch.setattr(sm._time, "sleep", lambda s: None)
    return calls


def test_a_save_refused_for_a_moment_is_tried_again(tmp_path, monkeypatch):
    path = sm.counts_path(tmp_path)
    sm.save_counts(path, time.time() - 60, {}, {sm.filter_key(None, None): {}})
    calls = _refusing_replace(monkeypatch, 3)
    sm.save_counts(path, time.time(), {"PROJA": {}}, {sm.filter_key(None, None): {}})
    assert len(calls) == 4
    assert json.loads(path.read_text())["catalog"] == {"PROJA": {}}   # the new count
    assert not list(tmp_path.glob("*.tmp"))


def test_a_save_refused_too_often_fails_and_leaves_the_old_file(tmp_path, monkeypatch):
    path = sm.counts_path(tmp_path)
    sm.save_counts(path, time.time() - 60, {"OLD": {}}, {sm.filter_key(None, None): {}})
    before = path.read_text()
    calls = _refusing_replace(monkeypatch, sm.SAVE_TRIES)
    with pytest.raises(PermissionError):
        sm.save_counts(path, time.time(), {"NEW": {}}, {sm.filter_key(None, None): {}})
    assert len(calls) == sm.SAVE_TRIES
    assert path.read_text() == before                      # the old count is intact
    assert not list(tmp_path.glob("*.tmp"))


# --- the box on tab 1 -----------------------------------------------------------

pytest.importorskip("napari")
from test_dashboard_counts_on_a_thread import _keys, _pump, rig  # noqa: E402,F401


def _cells(d, col):
    t = d.summary_table
    return [t.item(i, col).text() for i in range(t.rowCount())]


def test_with_no_list_there_is_no_box_and_tab_1_is_as_before(rig, monkeypatch):
    # No list set up (never the machine's own lab settings, which may name one).
    monkeypatch.setattr(sm, "read_focus", lambda: sm.Focus(status="none"))
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert d.focus_check.isHidden() and not d._focus_on()
    assert d.focus_box.isHidden()
    assert d.summary_table.columnCount() == 2


def test_the_box_shows_the_focus_in_pellets_and_videos_and_off_restores_tab_1(rig, monkeypatch):
    monkeypatch.setattr(sm, "read_focus", lambda: sm.Focus(
        status="ok", label="the paper animals", subjects=frozenset({"PROJA0101"})))
    monkeypatch.setattr(sm, "read_open_pellets", lambda: {})
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    before = (_keys(d), _cells(d, 1))
    # The focus box is on show without any tick: pellets, then videos.
    assert not d.focus_box.isHidden() and not d.focus_check.isChecked()
    assert d.focus_box.text().splitlines() == [
        "the paper animals", "Waiting for triage: 0 pellets, 0 videos",
        "Waiting for resegmentation: 0 pellets, 0 videos"]
    assert not d.focus_check.isHidden() and "the paper animals" in d.focus_check.text()
    d.focus_check.setChecked(True)
    t = d.summary_table
    assert [t.horizontalHeaderItem(i).text() for i in range(3)] == ["Where", "Pellets", "Videos"]
    filed = _keys(d).index("filed")
    assert _cells(d, 1)[filed] == "60" and _cells(d, 2)[filed] == "3"   # 3 filed, 20 pellets each
    assert d.summary_note.text() == "Left to do: 0 pellets in 0 videos (60 pellets done)."
    assert "the paper animals" in d.summary_status.text()
    d.focus_check.setChecked(False)
    assert d.summary_table.columnCount() == 2 and (_keys(d), _cells(d, 1)) == before


def test_a_list_that_cannot_be_read_is_said_not_hidden(rig, monkeypatch):
    monkeypatch.setattr(sm, "read_focus", lambda: sm.Focus(status="unreadable",
                                                           detail="no such file"))
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert not d.focus_check.isHidden() and not d.focus_check.isEnabled()
    assert "could not be read" in d.focus_check.text()
    assert "no such file" in d.focus_check.toolTip()

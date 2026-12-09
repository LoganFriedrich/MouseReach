"""The dashboard opens on the last count made on this machine, with its time,
while a new count runs.

WHY: a count walks the whole pipeline tree and takes a minute or more; the
dashboard used to open on "Counting..." with nothing in the table every time.
Each finished count is now kept in a small file in the processing root, and the
next launch shows those numbers at once with "as of HH:MM" until the count made
now replaces them. Saved numbers are never presented as current: their time is
on the status line for as long as they are on show.
"""
import json
import time

import pytest

from test_dashboard_counts_on_a_thread import (SlowAdapter, _keys, _pump, _stem,  # noqa: F401
                                                rig)
from mousereach.dashboard import summary as sm


def _files(n_filed, project="PROJA", extra=()):
    out = {_stem(i): {"current_stage": "analyzed", "tray_type": "P", "ground_truths": [],
                      "timestamps": {}, "locations": []} for i in range(1, n_filed + 1)}
    for i, (proj, stage) in enumerate(extra, start=100):
        out["2099%04d_%s0101_P1" % (i, proj)] = {
            "current_stage": stage, "tray_type": "P", "ground_truths": [],
            "timestamps": {}, "locations": []}
    return out


def _save(tmp_path, files, counted_at=None):
    catalog = sm.build_catalog(files)
    path = sm.counts_path(tmp_path / "proc")
    sm.save_counts(path, counted_at or time.time() - 120, catalog,
                   sm.summaries_for_every_choice(files, catalog))
    return path


def _filed(d):
    t = d.summary_table
    keys = _keys(d)
    return int(t.item(keys.index("filed"), 1).text().replace(",", ""))


def test_the_saved_numbers_are_on_screen_at_once_with_their_time_while_the_count_runs(rig, tmp_path):
    stamp = time.time() - 120
    _save(tmp_path, _files(7), stamp)                    # last time: 7 filed
    d, seconds = rig.build()
    assert seconds < 1.0
    assert "counting" not in _keys(d) and _filed(d) == 7  # no empty "Counting..." table
    when = sm.format_when(stamp)
    assert "as of %s" % when in d.summary_status.text()
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)   # the count runs
    _pump(rig.app, 0.3)
    assert not d._scan_finished and _filed(d) == 7
    assert "as of %s" % when in d.summary_status.text()     # still labelled while counting
    rig.adapter.gate.set()                                # this count finds 3 filed
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert _filed(d) == 3
    assert d.summary_status.text().startswith("Counted")
    assert "as of" not in d.summary_status.text()


def test_every_finished_count_is_saved_for_the_next_launch(rig, tmp_path):
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    path = sm.counts_path(tmp_path / "proc")
    assert _pump(rig.app, 5, until=path.is_file)
    saved = sm.load_counts(path)
    assert saved is not None and abs(saved.counted_at - time.time()) < 60
    assert saved.summary_for(None, None).count("filed") == 3
    assert "PROJA" in saved.catalog and saved.summary_for("PROJA", None).count("filed") == 3
    assert not list(path.parent.glob("*.tmp"))             # written atomically


@pytest.mark.parametrize("content", [
    None,                                                                   # no file yet
    "this is not json",                                                     # unreadable
    json.dumps({"format": 0, "counted_at": 1, "catalog": {}, "summaries": {}}),   # older format
    json.dumps({"format": sm.COUNTS_FORMAT, "counted_at": 1, "catalog": {}, "summaries": {}}),
    json.dumps({"format": sm.COUNTS_FORMAT}),                               # cut short
    "[1, 2, 3]",
])
def test_a_missing_or_bad_saved_count_is_ignored_and_the_present_behaviour_stays(
        rig, tmp_path, caplog, content):
    path = sm.counts_path(tmp_path / "proc")
    if content is not None:
        path.write_text(content)
    with caplog.at_level("WARNING"):
        d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)
    assert _keys(d) == ["counting"]                        # as before: nothing to show yet
    assert d.summary_status.text().startswith("Counting")
    warnings = [r for r in caplog.records if "saved dashboard count" in r.getMessage()]
    assert len(warnings) == (0 if content is None else 1)  # one log line, nothing on screen
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert _pump(rig.app, 5, until=lambda: sm.load_counts(path) is not None)   # the bad file is replaced


def test_on_a_graphics_card_pc_the_saved_numbers_show_with_their_time_and_the_count_button(rig, tmp_path):
    stamp = time.time() - 3600
    _save(tmp_path, _files(7), stamp)
    rig.roles["counts"] = False
    d, _ = rig.build()
    _pump(rig.app, 0.6)
    assert rig.adapter.calls == 0 and not d._scanning       # nothing is walked by itself
    assert _filed(d) == 7
    text = d.summary_status.text()
    assert "as of %s" % sm.format_when(stamp) in text and "Press Count" in text
    assert d.refresh_counts_btn.text() == "Count"
    d.refresh_counts_btn.click()
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert _filed(d) == 3


def test_choosing_a_project_while_the_saved_numbers_are_on_show_uses_the_saved_numbers(rig, tmp_path):
    files = _files(5, extra=[("PROJB", "triage")] * 4)
    _save(tmp_path, files)
    d, _ = rig.build()
    assert [d.project_combo.itemText(i) for i in range(d.project_combo.count())] == [
        "All", "PROJA", "PROJB"]                           # the choices come with the saved count
    assert not d._scan_finished
    d.project_combo.setCurrentIndex(d.project_combo.findText("PROJB"))
    keys = _keys(d)
    t = d.summary_table
    assert int(t.item(keys.index("triage"), 1).text()) == 4
    assert int(t.item(keys.index("filed"), 1).text()) == 0
    assert "as of" in d.summary_status.text()               # still labelled as saved
    d.project_combo.setCurrentIndex(d.project_combo.findText("PROJA"))
    assert _filed(d) == 5
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)


def test_a_failed_count_with_saved_numbers_on_show_says_which_numbers_these_are(rig, tmp_path):
    stamp = time.time() - 300
    _save(tmp_path, _files(7), stamp)
    rig.adapter.fail = "the share is away"
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_error is not None)
    _pump(rig.app, 0.2)
    assert d.summary_status.text() == "Count failed (showing %s numbers)." % sm.format_when(stamp)
    assert "the share is away" in d.summary_status.toolTip()
    assert _filed(d) == 7


def test_the_time_is_a_clock_time_today_and_a_date_and_time_on_another_day():
    now = time.mktime((2026, 12, 8, 15, 0, 0, 0, 0, -1))
    assert sm.format_when(time.mktime((2026, 12, 8, 9, 5, 0, 0, 0, -1)), now) == "09:05"
    assert sm.format_when(time.mktime((2026, 12, 7, 23, 59, 0, 0, 0, -1)), now) == "2026-12-07 23:59"


def test_the_saved_file_round_trips_and_is_replaced_atomically(tmp_path):
    files = _files(2, extra=[("PROJB", "triage")])
    path = tmp_path / sm.COUNTS_FILE
    catalog = sm.build_catalog(files)
    sm.save_counts(path, 1.7e9, catalog, sm.summaries_for_every_choice(files, catalog))
    sm.save_counts(path, 1.7e9 + 100, catalog, sm.summaries_for_every_choice(files, catalog))
    saved = sm.load_counts(path)
    assert saved.counted_at == 1.7e9 + 100
    assert saved.summary_for("PROJB", None).count("triage") == 1
    assert saved.summary_for(None, None).total == 3
    assert [p.name for p in tmp_path.iterdir()] == [sm.COUNTS_FILE]

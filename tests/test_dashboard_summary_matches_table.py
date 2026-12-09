"""The dashboard's summary and its per-video table and Statistics agree, under
one stated rule.

WHY: the summary counts every video the folder scan found; the per-video table
used to drop the tray types the pipeline does not support, and Statistics
counted a recording that was already fully cut as a video of its own, so three
numbers on one screen could differ with nothing saying why. The rule now is:

* every video is counted once, where the scan puts it (a video in two folders
  is one video);
* a recording whose single-animal videos all exist further on is counted
  nowhere as a recording (its videos are counted where they are) -- in the
  summary and in Statistics; the per-video table still lists it, with its
  cutting progress (that is where it is retired);
* the summary and Statistics count videos of EVERY tray type; the per-video
  table lists only the supported tray types (it hides the others);
* a plain line under the summary says how many videos the table leaves out
  and how many recordings it lists that the summary does not count.

So: summary total = table rows + videos on other tray types - recordings
already cut.

A small tree of invented videos is built under tmp_path, the real folder scan
reads it, and the real dashboard window is built on that scan (Qt offscreen).
"""
import os
import re

import pytest

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_dashboard_opens_light import FakeAdapter, _pump, _until  # noqa: E402


# Eight camera slots, six of them blank: two animals, both already cut.
COLLAGE = "20990102_PROJA0201,PROJA0202" + ",PROJA0000" * 6 + "_P1"


def _tree(tmp_path, monkeypatch):
    import mousereach.config as cfg
    from mousereach.config import Paths
    nas = tmp_path / "nas"
    dirs = {"NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed",
            "MULTI_ANIMAL_SOURCE": nas / "Unanalyzed" / "Multi-Animal",
            "SINGLE_ANIMAL_OUTPUT": nas / "Unanalyzed" / "Single_Animal",
            "DLC_STAGING": nas / "Processing" / "Posed",
            "FAILED": nas / "Processing" / "Failed",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
            "PROCESSING": tmp_path / "work" / "Processing",
            "PROCESSING_ROOT": tmp_path / "work",
            "REPOSE_QUEUE": nas / "Processing" / "Repose_Queue"}
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, d, raising=False)

    class _NoWatcherConfig:
        @staticmethod
        def load():
            raise RuntimeError("no watcher config in tests")
    monkeypatch.setattr(cfg, "WatcherConfig", _NoWatcherConfig)

    def media(folder, stem, ext=".mp4"):
        (dirs[folder] / (stem + ext)).write_text("v")

    d = "20990101_PROJA01"
    for n, tray in ((1, "P"), (2, "P"), (3, "E")):          # cut, waiting for a pose
        media("SINGLE_ANIMAL_OUTPUT", "%s%02d_%s1" % (d, n, tray))
    media("DLC_STAGING", d + "04_P1")                        # posed
    media("DLC_STAGING", d + "05_F1")                        # posed, a flat tray
    (dirs["PROCESSING"] / (d + "06_P1_reaches.json")).write_text("{}")   # being analysed
    media("FAILED", d + "07_P1")                             # failed
    media("DLC_STAGING", d + "08_P1")                        # in two places ...
    (dirs["TRIAGE_REVIEW"] / (d + "08_P1")).mkdir()          # ... posed AND in triage
    # A recording whose two animals' videos are both cut already.
    media("MULTI_ANIMAL_SOURCE", COLLAGE, ".mkv")
    media("SINGLE_ANIMAL_OUTPUT", "20990102_PROJA0201_P1")
    media("SINGLE_ANIMAL_OUTPUT", "20990102_PROJA0202_P1")
    return dirs


@pytest.fixture
def window(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    _tree(tmp_path, monkeypatch)
    from mousereach.dashboard import folder_scan, summary as sm
    from mousereach.watcher import attention, health, node_status, recording_issue, stopped
    import mousereach.dashboard.widget as w
    files = folder_scan.scan_pipeline_folders()
    for mod, name, ret in ((attention, "read_items", []), (node_status, "held_recordings", []),
                           (node_status, "stopped_lines", []),
                           (recording_issue, "attention_items", []),
                           (health, "health_report", ["ok"]), (stopped, "read_stopped", [])):
        monkeypatch.setattr(mod, name, lambda *a, _r=ret, **k: _r)
    monkeypatch.setattr(w.PipelineDashboard, "_watcher_db", lambda self: object())
    monkeypatch.setattr(w, "_make_dashboard_adapter", lambda: FakeAdapter(files, {}))
    monkeypatch.setattr(w, "FolderScanAdapter", FakeAdapter)
    monkeypatch.setattr(sm, "read_sheet_info", lambda: sm.SheetInfo(status="none"))
    monkeypatch.setattr(sm, "settings_projects", lambda: [])
    monkeypatch.setattr(w, "show_info", lambda *a, **k: None)
    monkeypatch.setattr(w, "show_error", lambda *a, **k: None)
    monkeypatch.setattr(w, "auto_count_allowed", lambda: True)    # a counting role
    dash = w.PipelineDashboard(None)
    yield type("T", (), dict(d=dash, app=app, files=files))
    if getattr(dash, "_attention_timer", None) is not None:
        dash._attention_timer.stop()
    dash.close()
    dash.deleteLater()
    _pump(app, 0.2)


def _rows(d):
    t = d.summary_table
    return {t.item(i, 0).data(0x0100): (t.item(i, 0).text(), int(t.item(i, 1).text()))
            for i in range(t.rowCount())}


def _open_details(t):
    _pump(t.app, 0.6)
    assert _until(t.app, lambda: t.d._scan_finished)
    t.d.details_section.toggle.setChecked(True)
    assert _until(t.app, lambda: hasattr(t.d, "overview_table")
                  and t.d.overview_table.rowCount() > 0)
    _pump(t.app, 0.5)


def test_the_scan_found_what_the_tree_holds(window):
    # 8 distinct videos + the 2 cut videos of the recording, and the recording.
    assert len(window.files) == 11
    assert window.files[COLLAGE]["crop_state"] == "cropped"
    assert window.files["20990101_PROJA0108_P1"]["current_stage"] == "triage"


def test_summary_table_and_statistics_totals_agree_under_the_stated_rule(window):
    t = window
    _open_details(t)
    d = t.d
    rows = _rows(d)
    summary_total = sum(n for _label, n in rows.values())
    # Ten videos: the recording is nobody's row; the video in two places is one.
    assert summary_total == 10 == d._summary.total
    assert d._summary.cut_recordings == 1

    # The table lists the supported tray types only: the easy and flat trays
    # (found by their names, not by the code under test) are the difference.
    other_trays = [s for s in t.files if re.search(r"_[EF]\d+$", s)]
    assert len(other_trays) == 2
    cut_recordings = [s for s in t.files if "," in s and t.files[s].get("crop_state") == "cropped"]
    assert cut_recordings == [COLLAGE]
    assert d.overview_table.rowCount() == (
        summary_total - len(other_trays) + len(cut_recordings)) == 9
    shown = {d.overview_table.item(i, 0).text() for i in range(d.overview_table.rowCount())}
    assert not any(s in shown for s in other_trays)
    assert COLLAGE in shown                          # listed, with its cutting progress

    # Statistics counts every tray type, and the recording is not a video there.
    m = re.search(r"Total videos: (\d+)", d.stats_text.text())
    assert m and int(m.group(1)) == summary_total

    # The line under the summary says what the table leaves out.
    assert "every tray type" in d.summary_scope.text().lower()
    line = d.summary_scope.toolTip()          # the full sentence is the tooltip
    assert "every tray type" in line and "2 of them" in line and "table" in line
    assert "1 recording already cut" in line


def test_the_in_progress_row_does_not_claim_a_stopped_video_is_running(window):
    t = window
    _pump(t.app, 0.6)
    assert _until(t.app, lambda: t.d._scan_finished)
    label, n = _rows(t.d)["in_progress"]
    assert n == 1
    assert "stopped" in label.lower()          # telling them apart needs the watcher's record

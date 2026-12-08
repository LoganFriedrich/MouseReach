"""The Pipeline Dashboard opens on a summary and does the heavy reading only
when a person asks for it.

WHY: the tab used to open with one row per video and, behind it, a red panel
fed by the attention lists, the stopped-videos table and the version index --
every one of them read at open, over the network, whether or not anybody
wanted them. Now the headline is a short summary, and the per-video table, the
statistics, the stopped videos, the publication lock and the problem lists sit
in sections that stay closed: nothing in them is computed, loaded or shown
until the person opens the section, and then once.

The test builds the real dashboard (Qt offscreen) on a stand-in folder scan,
puts a counter on every function that reads for those sections, lets every
timer the dashboard sets at open run (they fire at 0, 100 and 400 ms), and
counts. The folder scan itself runs once at open: it is what the summary is
made from.
"""
import os
import time

import pytest

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _stem(i, project="PROJA", cohort=1):
    return "2099%04d_%s%02d%02d_P1" % (i, project, cohort, (i % 90) + 1)


class FakeAdapter:
    """What FolderScanAdapter offers, over a fixed result."""

    def __init__(self, files, log):
        from pathlib import Path
        self.processing_root = Path(".")
        self.files = {}
        self._files = files
        self.log = log

    def scan(self):
        return self.files

    def refresh_scan(self, progress=None):
        self.log["scan"] = self.log.get("scan", 0) + 1
        self.files = dict(self._files)
        return self.files

    def _ensure_version_data(self, force=False):
        self.log["versions"] = self.log.get("versions", 0) + 1
        self._version_status_map = {}

    def version_status_for(self, v):
        return "unknown"

    def dlc_model_for(self, v):
        return None

    def get_file_summary(self, f):
        return f


@pytest.fixture
def dash(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])

    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)

    import mousereach.dashboard.widget as w
    from mousereach.dashboard import summary as sm
    from mousereach.watcher import attention, node_status, recording_issue, health, stopped
    from mousereach.pipeline import batch_widget

    files = {}
    for i in range(1, 4):
        files[_stem(i)] = {"current_stage": "analyzed", "tray_type": "P", "ground_truths": [],
                           "timestamps": {}, "locations": []}
    for i in range(4, 6):
        files[_stem(i, "PROJB", 2)] = {"current_stage": "triage", "tray_type": "P",
                                       "ground_truths": [], "timestamps": {}, "locations": []}
    log = {}
    calls = {}

    def count(name, ret):
        def f(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            return ret() if callable(ret) else ret
        return f

    # Everything the closed sections read, counted. Each returns "nothing".
    monkeypatch.setattr(attention, "read_items", count("read_items", []))
    monkeypatch.setattr(node_status, "held_recordings", count("held_recordings", []))
    monkeypatch.setattr(node_status, "stopped_lines", count("stopped_lines", []))
    monkeypatch.setattr(recording_issue, "attention_items", count("attention_items", []))
    monkeypatch.setattr(health, "health_report", count("health_report", ["ok"]))
    monkeypatch.setattr(stopped, "read_stopped", count("read_stopped", []))
    for meth in ("_update_overview_table", "_update_statistics", "_refresh_locks"):
        real = getattr(w.PipelineDashboard, meth)
        monkeypatch.setattr(w.PipelineDashboard, meth,
                            (lambda real, meth: lambda self, *a, **k: (
                                calls.__setitem__(meth, calls.get(meth, 0) + 1),
                                real(self, *a, **k))[1])(real, meth))
    # A database stand-in that holds nothing (the real file is never opened).
    monkeypatch.setattr(w.PipelineDashboard, "_watcher_db", lambda self: object())
    monkeypatch.setattr(w, "_make_dashboard_adapter", lambda: FakeAdapter(files, log))
    monkeypatch.setattr(w, "FolderScanAdapter", FakeAdapter)
    monkeypatch.setattr(sm, "read_sheet_info", lambda: sm.SheetInfo(status="none"))
    monkeypatch.setattr(sm, "settings_projects", lambda: [])
    shown = []
    monkeypatch.setattr(w, "show_info", shown.append)
    monkeypatch.setattr(w, "show_error", shown.append)

    d = w.PipelineDashboard(None)
    yield type("T", (), dict(d=d, app=app, calls=calls, log=log, shown=shown,
                             files=files, w=w, bw=batch_widget))
    if getattr(d, "_attention_timer", None) is not None:
        d._attention_timer.stop()
    d.close()
    d.deleteLater()
    _pump(app, 0.2)       # delete it while events are still pumped


def _pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


def _until(app, pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return False


READS = ("read_items", "held_recordings", "stopped_lines", "attention_items",
         "health_report", "read_stopped", "_update_overview_table",
         "_update_statistics", "_refresh_locks")


def test_opening_the_tab_reads_nothing_for_the_closed_sections(dash):
    t = dash
    _pump(t.app, 0.7)                       # past every timer set at open (0 / 100 / 400 ms)
    assert _until(t.app, lambda: getattr(t.d, "_scan_thread", None) is not None
                  and not t.d._scan_thread.is_alive())
    _pump(t.app, 0.3)
    # The folder scan ran once: the summary is made from it.
    assert t.log.get("scan") == 1
    # Nothing else was read, computed or shown.
    assert {k: t.calls.get(k, 0) for k in READS} == {k: 0 for k in READS}
    assert t.log.get("versions", 0) == 0
    # The summary is there.
    assert t.d.summary_table.rowCount() >= 7


def test_opening_a_section_reads_once_and_closing_and_reopening_reads_nothing_more(dash):
    t = dash
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: t.log.get("scan") == 1 and t.d.summary_table.rowCount() > 0)
    _pump(t.app, 0.3)

    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.7)
    t.d.details_section.toggle.setChecked(True)
    assert _until(t.app, lambda: t.log.get("versions", 0) >= 1)
    _pump(t.app, 0.7)

    assert t.log["scan"] == 1                       # the scan is not run again
    assert t.log["versions"] == 1
    for name in ("read_items", "held_recordings", "stopped_lines", "attention_items",
                 "health_report", "read_stopped", "_update_statistics", "_refresh_locks"):
        assert t.calls.get(name, 0) == 1, name
    # The table is drawn from the scan already made: once for the section
    # opening (the stopped list refreshes it once more).
    assert t.calls["_update_overview_table"] >= 1
    assert t.d.overview_table.rowCount() == len(t.files)

    before = dict(t.calls)
    for section in (t.d.problems_section, t.d.details_section):
        section.toggle.setChecked(False)
        _pump(t.app, 0.1)
        section.toggle.setChecked(True)
        _pump(t.app, 0.1)
    assert t.calls == before
    assert t.log["scan"] == 1 and t.log["versions"] == 1


def test_a_closed_section_has_not_been_built_at_all(dash):
    t = dash
    _pump(t.app, 0.7)
    assert not t.d.details_section.built and not t.d.problems_section.built
    assert not hasattr(t.d, "overview_table")
    assert not hasattr(t.d, "stopped_table")
    assert not hasattr(t.d, "attention_label")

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

ONE EXCEPTION, ON PURPOSE: the title of the "Needs your attention" section
carries a count, "Needs your attention (3)", so a person sees that something
needs them without opening anything. That count is made from the small files
only -- the watchers' attention lists and the nodes' status files -- by the
scan's own worker thread (never the screen's), once per scan. Everything else
the section reads (the recording-issue reason files) and everything the other
section reads (stopped videos, health, the table, Statistics, the lock list)
still waits for the click; the tests below assert exactly which reads happen.
"""
import os
import threading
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
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", tmp_path / "proc", raising=False)
    (tmp_path / "proc").mkdir(exist_ok=True)       # where the last count is kept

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
    threads = {}          # which threads each counted function ran on
    returns = {}          # what a test wants a counted function to return

    def count(name, ret):
        def f(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            threads.setdefault(name, set()).add(threading.current_thread().name)
            return returns.get(name, ret)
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

    monkeypatch.setattr(w, "auto_count_allowed", lambda: True)    # a counting role
    d = w.PipelineDashboard(None)
    yield type("T", (), dict(d=d, app=app, calls=calls, log=log, shown=shown,
                             files=files, w=w, bw=batch_widget, threads=threads,
                             returns=returns))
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


# What opening the tab may read: the small files behind the attention count,
# on the scan's worker thread. Everything else waits for a click.
CHEAP = ("read_items", "held_recordings", "stopped_lines")
HEAVY = ("attention_items", "health_report", "read_stopped", "_update_overview_table",
         "_update_statistics", "_refresh_locks")
READS = CHEAP + HEAVY


def test_opening_the_tab_reads_only_the_small_attention_files_and_nothing_heavy(dash):
    t = dash
    _pump(t.app, 0.7)                       # past every timer set at open (0 / 100 / 400 ms)
    assert _until(t.app, lambda: getattr(t.d, "_scan_thread", None) is not None
                  and not t.d._scan_thread.is_alive())
    _pump(t.app, 0.3)
    # The folder scan ran once: the summary is made from it.
    assert t.log.get("scan") == 1
    # Exactly the cheap reads, once each, and none of the heavy ones.
    assert {k: t.calls.get(k, 0) for k in READS} == {
        "read_items": 1, "held_recordings": 1, "stopped_lines": 1,
        "attention_items": 0, "health_report": 0, "read_stopped": 0,
        "_update_overview_table": 0, "_update_statistics": 0, "_refresh_locks": 0}
    # ... and the cheap ones ran on the scan's worker thread, not the screen's.
    for name in CHEAP:
        assert t.threads[name] == {"folder-scan"}, (name, t.threads[name])
    assert t.log.get("versions", 0) == 0
    # The summary is there.
    assert t.d.summary_table.rowCount() >= 7


def test_opening_a_section_reads_once_and_closing_and_reopening_reads_nothing_more(dash):
    t = dash
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: t.log.get("scan") == 1 and t.d._scan_finished)
    _pump(t.app, 0.3)

    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.7)
    t.d.details_section.toggle.setChecked(True)
    assert _until(t.app, lambda: t.log.get("versions", 0) >= 1)
    _pump(t.app, 0.7)

    assert t.log["scan"] == 1                       # the scan is not run again
    assert t.log["versions"] == 1
    # The three small attention reads: once at the scan, once when the section
    # opened (its panel lists the items). The rest: once, on opening.
    for name in CHEAP:
        assert t.calls.get(name, 0) == 2, name
    for name in ("attention_items", "health_report", "read_stopped", "_update_statistics",
                 "_refresh_locks"):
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


def _title(t):
    return t.d.problems_section.toggle.text()


def test_the_attention_title_carries_the_count_and_is_marked_when_above_zero(dash):
    t = dash
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: t.log.get("scan") == 1 and t.d._scan_finished)
    _pump(t.app, 0.3)
    # Nothing needs a person: no number, not marked.
    assert _title(t).startswith("Needs your attention") and "(" not in _title(t)
    assert t.d.problems_section.marked is False

    # Three things need a person (a list's item, a held recording, a failed
    # video on a node); a list item that only waits is not counted.
    t.returns["read_items"] = [{"needs_person": True, "says": "a"},
                               {"needs_person": False, "says": "waits"}]
    t.returns["held_recordings"] = ["PC-1: recording held on this PC -- x"]
    t.returns["stopped_lines"] = ["PC-2: 2 video(s) FAILED there"]
    t.d._start_folder_scan()                          # Refresh counts
    assert _until(t.app, lambda: "(3)" in _title(t))
    assert _title(t).startswith("Needs your attention (3)")
    assert t.d.problems_section.marked is True
    # The section is still closed and empty: only the title changed.
    assert not t.d.problems_section.built
    # The count came from the three small reads, on the worker thread.
    assert t.calls.get("attention_items", 0) == 0
    assert t.threads["read_items"] == {"folder-scan"}

    # Back to nothing: the number and the mark go.
    t.returns.clear()
    t.d._start_folder_scan()
    assert _until(t.app, lambda: "(" not in _title(t))
    assert t.d.problems_section.marked is False


def test_the_title_and_the_panel_agree_once_the_section_is_open(dash):
    t = dash
    t.returns["read_items"] = [{"needs_person": True, "says": "one"},
                               {"needs_person": True, "says": "two"}]
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: "(2)" in _title(t))
    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.3)
    assert "Needs your attention (2)" in t.d.attention_label.text()
    assert "(2)" in _title(t)


def test_a_closed_section_has_not_been_built_at_all(dash):
    t = dash
    _pump(t.app, 0.7)
    assert not t.d.details_section.built and not t.d.problems_section.built
    assert not hasattr(t.d, "overview_table")
    assert not hasattr(t.d, "stopped_table")
    assert not hasattr(t.d, "attention_label")

def test_the_title_count_is_made_off_the_screens_thread_also_without_a_folder_scan(dash):
    """When the state source is the watcher database or the index (no folder
    scan), the title still gets its number, from a worker thread."""
    t = dash
    w = t.w

    class PlainAdapter:                      # not a FolderScanAdapter: no scan thread
        from pathlib import Path
        processing_root = Path(".")
        _version_status_map = {}

        def scan(self):
            return dict(t.files)

        def version_status_for(self, v):
            return "unknown"

        def dlc_model_for(self, v):
            return None

        def get_file_summary(self, f):
            return f

    _pump(t.app, 0.7)
    t.returns["read_items"] = [{"needs_person": True, "says": "a"},
                               {"needs_person": True, "says": "b"}]
    t.calls.clear()
    t.threads.clear()
    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(w, "_make_dashboard_adapter", lambda: PlainAdapter())
    mp.setattr(w, "auto_count_allowed", lambda: True)
    d2 = w.PipelineDashboard(None)
    try:
        assert _until(t.app, lambda: "(2)" in d2.problems_section.toggle.text())
        assert d2.problems_section.marked is True
        assert t.calls["read_items"] == 1
        assert "folder-scan" not in t.threads["read_items"]
        assert t.threads["read_items"] != {threading.main_thread().name}
        assert not d2.problems_section.built
    finally:
        mp.undo()
        d2.close()
        d2.deleteLater()
        _pump(t.app, 0.2)



def test_the_attention_timer_stops_when_the_section_is_closed_and_restarts_when_opened(
        dash, monkeypatch):
    """The panel is kept fresh by a timer only while a person can see it: closed,
    the timer is stopped and reads nothing; opened again, it runs again."""
    t = dash
    monkeypatch.setattr(t.w.PipelineDashboard, "ATTENTION_EVERY_MS", 60)
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: t.log.get("scan") == 1 and t.d._scan_finished)
    assert getattr(t.d, "_attention_timer", None) is None       # nothing before the first opening

    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.1)
    timer = t.d._attention_timer
    assert timer.isActive() and timer.interval() == 60
    reads_open = t.calls["read_items"]
    _pump(t.app, 0.4)
    assert t.calls["read_items"] > reads_open                    # open: it keeps the panel fresh

    t.d.problems_section.toggle.setChecked(False)
    _pump(t.app, 0.1)
    assert not timer.isActive()                                  # closed: stopped ...
    reads_closed = t.calls["read_items"]
    _pump(t.app, 0.4)
    assert t.calls["read_items"] == reads_closed                 # ... and reading nothing

    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.1)
    assert timer.isActive()                                      # opened again: running again
    after_reopen = t.calls["read_items"]
    _pump(t.app, 0.4)
    assert t.calls["read_items"] > after_reopen
    assert t.d._attention_timer is timer                         # the one timer, not a second


def test_a_panel_that_went_stale_while_closed_is_read_once_when_opened_again(dash, monkeypatch):
    t = dash
    monkeypatch.setattr(t.w.PipelineDashboard, "ATTENTION_EVERY_MS", 300)
    _pump(t.app, 0.7)
    assert _until(t.app, lambda: t.log.get("scan") == 1 and t.d._scan_finished)
    t.d.problems_section.toggle.setChecked(True)
    _pump(t.app, 0.1)
    t.d.problems_section.toggle.setChecked(False)
    _pump(t.app, 0.5)                                    # longer than one period, closed
    before = t.calls["read_items"]
    t.d.problems_section.toggle.setChecked(True)         # no timer tick has happened yet
    assert t.calls["read_items"] == before + 1
    # Closed and opened again at once: nothing stale, nothing read.
    t.d.problems_section.toggle.setChecked(False)
    t.d.problems_section.toggle.setChecked(True)
    assert t.calls["read_items"] == before + 1

"""The Pipeline Dashboard is drawn at once and counts the pipeline folders on a
worker thread.

WHY: it is the first tab of the window, so its count runs at launch; a count that
took a minute over the network must not hold up the window. The tab shows
"Counting..." in its table, the numbers fill in when the thread finishes, a
failed count says so (the reason is the tooltip), and what the scan is doing is
one quiet status line inside the tab, never a pop-up notification.
"""
import os
import threading
import time

import pytest

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _stem(i):
    return "2099%04d_PROJA0101_P1" % i


class SlowAdapter:
    """What FolderScanAdapter offers; the scan waits for the test's gate."""

    def __init__(self):
        from pathlib import Path
        self.processing_root = Path(".")
        self.files = {}
        self.gate = threading.Event()
        self.calls = 0
        self.fail = None
        self.thread = None

    def scan(self):
        return self.files

    def refresh_scan(self, progress=None):
        self.calls += 1
        self.thread = threading.current_thread()
        if progress:
            progress("Scanning the working folder...")
        self.gate.wait(20)
        if self.fail:
            raise OSError(self.fail)
        self.files = {_stem(i): {"current_stage": "analyzed", "tray_type": "P",
                                 "ground_truths": [], "timestamps": {}, "locations": []}
                      for i in range(1, 4)}
        return self.files

    def _ensure_version_data(self, force=False):
        pass

    def version_status_for(self, v):
        return "unknown"

    def dlc_model_for(self, v):
        return None

    def get_file_summary(self, f):
        return f


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    # Watcher panels left over from earlier tests in this process poll the
    # machine's own watcher folders (a timer and a pending first read); the test
    # guard would refuse that during these long-waiting tests and blame them.
    # They are abandoned, so delete them.
    from PyQt5 import sip
    from mousereach.watcher.control_widget import WatcherControlWidget
    for leftover in list(app.allWidgets()):
        if isinstance(leftover, WatcherControlWidget):
            sip.delete(leftover)
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)
    import mousereach.dashboard.widget as w
    from mousereach.dashboard import summary as sm
    adapter = SlowAdapter()
    shown = []
    monkeypatch.setattr(w.PipelineDashboard, "_watcher_db", lambda self: object())
    monkeypatch.setattr(w, "_make_dashboard_adapter", lambda: adapter)
    monkeypatch.setattr(w, "FolderScanAdapter", SlowAdapter)
    monkeypatch.setattr(sm, "read_sheet_info", lambda: sm.SheetInfo(status="none"))
    monkeypatch.setattr(sm, "settings_projects", lambda: [])
    monkeypatch.setattr(w, "show_info", shown.append)
    monkeypatch.setattr(w, "show_error", shown.append)
    made = []

    def build():
        t0 = time.time()
        d = w.PipelineDashboard(None)
        made.append(d)
        return d, time.time() - t0

    yield type("Rig", (), dict(app=app, adapter=adapter, shown=shown, build=staticmethod(build)))
    adapter.gate.set()
    for d in made:
        d._closed = True
        if getattr(d, "_attention_timer", None) is not None:
            d._attention_timer.stop()
        d._run_btn_timer.stop()
        d.close()
        d.deleteLater()
    _pump(app, 0.3)


def _pump(app, seconds, until=None):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


def _keys(d):
    t = d.summary_table
    return [t.item(i, 0).data(0x0100) for i in range(t.rowCount())]


def test_the_dashboard_is_drawn_at_once_with_counting_while_the_scan_is_slow(rig):
    d, seconds = rig.build()
    assert seconds < 1.0                              # the scan has not been waited for
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)
    _pump(rig.app, 0.3)
    assert not d._scan_finished
    assert _keys(d) == ["counting"]
    assert d.summary_table.item(0, 0).text() == "Counting..."
    assert d.summary_status.text().startswith("Counting")
    assert rig.adapter.thread is not threading.main_thread()      # a worker thread
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert "counting" not in _keys(d) and "filed" in _keys(d)
    assert d.summary_status.text().startswith("Counted")


def test_what_the_scan_is_doing_is_a_status_line_never_a_pop_up(rig):
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: "Scanning the working folder" in d.summary_status.text())
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert rig.shown == []                                         # no notifications at all


def test_a_failed_count_says_so_with_the_reason_as_its_tip_and_can_be_tried_again(rig):
    rig.adapter.fail = "the share is away"
    rig.adapter.gate.set()
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: d._scan_error is not None)
    assert not d._scan_finished
    assert _keys(d) == ["count_failed"]
    assert d.summary_table.item(0, 0).text() == "Count failed"
    assert d.summary_status.text().startswith("Count failed")
    assert "the share is away" in d.summary_status.toolTip()
    assert rig.shown == []
    rig.adapter.fail = None
    d._refresh_clicked()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert d.summary_status.toolTip() == "" and "filed" in _keys(d)


def test_a_second_request_while_counting_does_not_start_a_second_scan(rig):
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)
    d._start_folder_scan()
    d._start_folder_scan()
    assert rig.adapter.calls == 1
    assert d.summary_status.text().startswith("Already counting")
    rig.adapter.gate.set()
    assert _pump(rig.app, 10, until=lambda: d._scan_finished)
    assert rig.adapter.calls == 1


def test_a_scan_that_ends_after_the_tab_is_closed_changes_nothing_and_raises_nothing(rig, monkeypatch):
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args))
    d, _ = rig.build()
    assert _pump(rig.app, 10, until=lambda: rig.adapter.calls == 1)
    d.close()                                          # the tab goes away mid-count
    rig.adapter.gate.set()
    _pump(rig.app, 1.0)
    assert errors == []
    assert not d._scan_finished

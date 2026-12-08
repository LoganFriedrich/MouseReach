"""One "Run the pipeline now": the tab's button and any other button end in the
same code.

WHY: running the pipeline by hand must do exactly what the watcher's pass does,
and a second button (the dashboard's "Run pipeline") must not grow a second
implementation that drifts. Both go through ``run_the_pipeline_now`` and end in
the Run Pipeline widget's own ``_run_once``. The widget keeps the running
state, so the second button must reach the SAME widget, not a private copy
that would believe nothing runs.

No pass is started: ``_run_once`` is stood in by a recorder.
"""
import os

import pytest

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _pump(app, seconds):
    import time
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.02)


@pytest.fixture
def tab(tmp_path, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.watcher import control_widget
    from mousereach.pipeline import batch_widget
    from mousereach.watcher import health
    monkeypatch.setattr(health, "watcher_running", lambda: None)
    calls = []
    monkeypatch.setattr(control_widget.WatcherControlWidget, "_run_once",
                        lambda self: calls.append(self))
    monkeypatch.setattr(batch_widget, "_LIVE_WIDGETS", [])
    monkeypatch.setattr(batch_widget, "_STANDALONE", [])
    # The tab's own refresh reads this machine's watcher folders; not here.
    monkeypatch.setattr(batch_widget.UnifiedPipelineWidget, "_refresh", lambda self: None)
    made = []
    real_init = batch_widget.UnifiedPipelineWidget.__init__

    def init(self, viewer=None):
        real_init(self, viewer)
        made.append(self)
    monkeypatch.setattr(batch_widget.UnifiedPipelineWidget, "__init__", init)
    widget = batch_widget.UnifiedPipelineWidget(None)
    _pump(app, 0.4)                     # the widget's own start-up timers run here
    yield widget, calls, batch_widget
    # Every widget made here: its timers stopped and the widget deleted while
    # the event loop is still being pumped, so nothing is left pending after
    # the test (a timer firing on a deleted widget crashes a later Qt test).
    for w in made:
        w._poll.stop()
        w.close()
        w.deleteLater()
    _pump(app, 0.2)


def test_the_tab_button_goes_through_the_shared_entry_point(tab, monkeypatch):
    widget, calls, bw = tab
    seen = []
    real = bw.run_the_pipeline_now
    monkeypatch.setattr(bw, "run_the_pipeline_now",
                        lambda *a, **k: (seen.append(k), real(*a, **k))[1])
    widget.run_btn.setEnabled(True)
    widget.run_btn.click()
    assert seen and seen[0].get("widget") is widget
    assert calls == [widget]


def test_the_shared_entry_point_runs_the_tabs_own_widget(tab):
    """A second button reaches the window's Run Pipeline widget, so a pass
    started from either place is one pass of one widget."""
    widget, calls, bw = tab
    ran_on = bw.run_the_pipeline_now()
    assert ran_on is widget
    widget.run_btn.setEnabled(True)
    widget.run_btn.click()
    assert calls == [widget, widget]


def test_with_no_tab_a_widget_is_made_once_and_reused(tab, monkeypatch):
    widget, calls, bw = tab
    monkeypatch.setattr(bw, "_LIVE_WIDGETS", [])        # as if no tab existed
    first = bw.run_the_pipeline_now()
    second = bw.run_the_pipeline_now()
    assert first is second and first is not widget
    assert calls == [first, first]


def test_a_new_widget_is_docked_into_the_given_window(tab, monkeypatch):
    widget, calls, bw = tab
    docked = []

    class Window:
        def add_dock_widget(self, w, name=None, area=None):
            docked.append((w, name))

    class Viewer:
        window = Window()

    monkeypatch.setattr(bw, "_LIVE_WIDGETS", [])        # as if no tab existed
    made = bw.run_the_pipeline_now(viewer=Viewer())
    assert docked == [(made, "Run Pipeline")]

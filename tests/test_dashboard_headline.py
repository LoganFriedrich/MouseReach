"""The real dashboard window: the summary on top, the two drop-downs, the Run
pipeline button, and every older feature still reachable behind a click.

Built on the same stand-in folder scan as test_dashboard_opens_light.py (Qt
offscreen, invented names, nothing read from this machine's folders).
"""
import os

import pytest

from test_dashboard_opens_light import _pump, _stem, _until, dash  # noqa: F401  (fixture)

pytest.importorskip("napari")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ready(t):
    _pump(t.app, 0.5)
    assert _until(t.app, lambda: t.d.summary_table.rowCount() > 0)
    return t.d


def _rows(d):
    t = d.summary_table
    return {t.item(i, 0).data(0x0100): int(t.item(i, 1).text().replace(",", ""))
            for i in range(t.rowCount())}


def _texts(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def test_the_headline_is_the_summary_not_one_row_per_video(dash):
    d = _ready(dash)
    rows = _rows(d)
    assert rows["filed"] == 3 and rows["triage"] == 2
    assert d.summary_table.rowCount() < len(dash.files) + 7
    labels = [d.summary_table.item(i, 0).text() for i in range(d.summary_table.rowCount())]
    assert labels[0] == "Recordings waiting to be cut"
    assert "Waiting for a person: re-segmentation" in labels
    assert "Waiting for a person: triage" in labels
    assert d.summary_table.horizontalHeaderItem(1).text() == "Videos"


def test_with_no_sheet_there_is_no_sheet_line(dash):
    d = _ready(dash)
    assert d.summary_note.text() == ""
    assert d.summary_note.isHidden()


def test_with_no_sheet_the_header_says_these_are_video_counts(dash):
    d = _ready(dash)
    tip = d.summary_table.horizontalHeaderItem(1).toolTip()
    assert "video counts" in tip.lower() and "not counts against the tracking sheets" in tip


def test_the_attention_text_copies_as_the_exact_text(dash):
    from qtpy.QtWidgets import QLabel
    d = _ready(dash)
    d.problems_section.toggle.setChecked(True)
    path = r"Y:\Some\Very\Long\Folder\Name\That\Goes\On\20250704_ABC0101_P1_extra_long.mkv"
    text = "Held in " + path
    d.attention_label.setText(text)
    assert QLabel.text(d.attention_label) == text
    d.attention_label.setSelection(0, len(text))
    assert d.attention_label.selectedText() == text


def test_with_the_sheets_known_one_short_line_says_what_they_list(dash, monkeypatch):
    from mousereach.dashboard import summary as sm
    on_sheet = [k for k in dash.files if k.endswith("_P1")][:2]
    monkeypatch.setattr(sm, "read_sheet_info",
                        lambda: sm.SheetInfo(status="ok", sessions=frozenset(on_sheet)))
    d = dash.d
    d._refresh_clicked()
    assert _until(dash.app, lambda: d.summary_note.text() != "")
    t = d.summary_table
    # one number per place: no second column, and no sheet rows in the table
    assert t.columnCount() == 2
    assert [t.horizontalHeaderItem(i).text() for i in range(2)] == ["Where", "Videos"]
    keys = [t.item(i, 0).data(0x0100) for i in range(t.rowCount())]
    assert not {"sheet_sessions", "no_video", "no_sheet_row", "not_expected"} & set(keys)
    assert int(t.item(keys.index("filed"), 1).text()) == 3     # every video still counted
    assert d.summary_note.text() == "Tracking sheets list 2 sessions; 0 have no video yet."
    assert "Videos with no sheet row" in d.summary_note.toolTip()
    assert "not expected on the sheets" in d.summary_note.toolTip()


def test_the_drop_downs_default_to_all_and_list_what_the_data_holds(dash):
    d = _ready(dash)
    assert d.project_combo.currentText() == "All" and d.cohort_combo.currentText() == "All"
    assert _texts(d.project_combo) == ["All", "PROJA", "PROJB"]
    assert not d.cohort_combo.isEnabled()           # a cohort is chosen within a project


def test_choosing_a_project_narrows_the_counts_and_offers_its_cohorts(dash):
    d = _ready(dash)
    d.project_combo.setCurrentIndex(d.project_combo.findText("PROJB"))
    assert _texts(d.cohort_combo) == ["All", "PROJB_02"]
    assert d.cohort_combo.isEnabled()
    rows = _rows(d)
    assert rows["triage"] == 2 and rows["filed"] == 0
    d.project_combo.setCurrentIndex(d.project_combo.findText("PROJA"))
    assert _texts(d.cohort_combo) == ["All", "PROJA_01"]
    assert _rows(d)["filed"] == 3
    d.cohort_combo.setCurrentIndex(d.cohort_combo.findText("PROJA_01"))
    assert _rows(d)["filed"] == 3
    d.project_combo.setCurrentIndex(0)              # back to All
    assert d.cohort_combo.currentText() == "All" and _rows(d)["filed"] == 3


def test_a_lettered_cohort_is_shown_with_its_letter_and_number(dash):
    dash.files["20990110_ASPA0711_P1"] = {"current_stage": "analyzed", "tray_type": "P",
                                         "ground_truths": [], "timestamps": {}, "locations": []}
    dash.d.adapter._files = dash.files
    dash.d._refresh_clicked()
    assert _until(dash.app, lambda: "ASPA" in _texts(dash.d.project_combo))
    dash.d.project_combo.setCurrentIndex(dash.d.project_combo.findText("ASPA"))
    assert _texts(dash.d.cohort_combo) == ["All", "G (ASPA_07)"]


def test_the_run_pipeline_button_is_the_run_pipeline_tabs_own_code(dash, monkeypatch):
    """Both buttons end in the one function (run_the_pipeline_now) and in the
    one widget method (_run_once), on the one widget."""
    from mousereach.watcher import control_widget, health
    bw = dash.bw
    monkeypatch.setattr(health, "watcher_running", lambda: None)
    ran = []
    monkeypatch.setattr(control_widget.WatcherControlWidget, "_run_once",
                        lambda self: ran.append(self))
    via = []
    real = bw.run_the_pipeline_now
    monkeypatch.setattr(bw, "run_the_pipeline_now",
                        lambda *a, **k: (via.append(k), real(*a, **k))[1])
    monkeypatch.setattr(bw, "_LIVE_WIDGETS", [])
    monkeypatch.setattr(bw, "_STANDALONE", [])
    # The tab's own refresh reads this machine's watcher folders; not here.
    monkeypatch.setattr(bw.UnifiedPipelineWidget, "_refresh", lambda self: None)
    tab = bw.UnifiedPipelineWidget(None)
    d = _ready(dash)

    d.run_pipeline_btn.click()
    tab.run_btn.setEnabled(True)
    tab.run_btn.click()

    assert len(via) == 2                      # both went through the one function
    assert ran == [tab, tab]                  # and ran the one widget's own method
    tab._poll.stop()
    tab.close()
    tab.deleteLater()
    _pump(dash.app, 0.2)


def test_every_older_feature_is_still_there_after_one_click(dash):
    d = _ready(dash)
    d.details_section.toggle.setChecked(True)
    _pump(dash.app, 0.8)
    titles = [d._details_tabs.tabText(i) for i in range(d._details_tabs.count())]
    assert titles == ["Pipeline Overview", "Statistics", "Stopped: needs a person",
                      "Publication Lock"]
    # The per-video tools: re-run one video, its details, the other buttons.
    for name in ("rerun_btn", "details_btn", "overview_table", "stopped_table"):
        assert hasattr(d, name), name
    from qtpy.QtWidgets import QPushButton
    buttons = {b.text() for b in d.details_section.findChildren(QPushButton)}
    for text in ("Re-run video", "File Details", "Refresh", "Rebuild Index", "Check versions",
                 "Reprocess outdated", "Import archive", "Change folders", "Retire collages",
                 "Restart processor", "Re-run selected",
                 "Lock this cohort's archived videos"):
        assert text in buttons, text
    d.problems_section.toggle.setChecked(True)
    _pump(dash.app, 0.3)
    assert hasattr(d, "attention_label") and hasattr(d, "resolve_btn")


def test_the_dashboards_run_button_is_enabled_exactly_when_the_tabs_is(dash, monkeypatch):
    """One condition, one source: the Run Pipeline tab's button is enabled when
    no pass of the tab is running and no watcher runs outside it; the
    dashboard's button follows that button and never has a rule of its own."""
    from mousereach.watcher import control_widget, health
    import mousereach.config as cfg
    bw = dash.bw
    monkeypatch.setattr(health, "watcher_running", lambda: None)

    class _NoConfig:
        @staticmethod
        def load():
            raise RuntimeError("no watcher config in tests")
    monkeypatch.setattr(cfg, "WatcherConfig", _NoConfig)
    monkeypatch.setattr(bw, "_LIVE_WIDGETS", [])
    monkeypatch.setattr(bw, "_STANDALONE", [])
    # The tab's real _refresh (the one that sets its button), with what it
    # would read from this machine stood in.
    for name in ("_refresh_stats", "_show_priority"):
        monkeypatch.setattr(bw.UnifiedPipelineWidget, name, lambda self: None)
    monkeypatch.setattr(bw.UnifiedPipelineWidget, "_current_pause_reason",
                        lambda self, c: None)
    state = {"running": False, "external": None}
    monkeypatch.setattr(bw.UnifiedPipelineWidget, "_is_running", lambda self: state["running"])
    monkeypatch.setattr(bw.UnifiedPipelineWidget, "_external_watcher_pid",
                        lambda self: state["external"])
    tab = bw.UnifiedPipelineWidget(None)
    d = _ready(dash)
    try:
        def agree(expected):
            tab._refresh()
            d._sync_run_button()
            assert tab.run_btn.isEnabled() is expected
            assert d.run_pipeline_btn.isEnabled() is expected

        agree(True)
        state["external"] = 4242                    # a watcher runs outside the tab
        agree(False)
        state["external"] = None
        state["running"] = True                     # a pass of the tab itself runs
        agree(False)
        state["running"] = False
        agree(True)
        # With the timer alone (no direct call) it catches up within a moment.
        state["external"] = 4242
        tab._refresh()
        assert _until(dash.app, lambda: not d.run_pipeline_btn.isEnabled(), timeout=5.0)
        state["external"] = None
        tab._refresh()
        assert _until(dash.app, lambda: d.run_pipeline_btn.isEnabled(), timeout=5.0)
    finally:
        tab._poll.stop()
        tab.close()
        tab.deleteLater()
        _pump(dash.app, 0.2)

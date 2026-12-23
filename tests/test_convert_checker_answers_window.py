"""The window's "Convert old checker answers..." previews, asks, then calls the command's own function."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_the_button_previews_then_converts_after_a_yes(monkeypatch):
    from qtpy.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    from mousereach.checker_answers import convert as conv
    from mousereach.pipeline import batch_widget as bw
    from mousereach.watcher import health
    # the tab's own refresh reads this machine's watcher folders; not here
    monkeypatch.setattr(health, "watcher_running", lambda: None)
    monkeypatch.setattr(bw.UnifiedPipelineWidget, "_refresh", lambda self: None)
    monkeypatch.setattr(bw, "_LIVE_WIDGETS", [])
    monkeypatch.setattr(bw, "_STANDALONE", [])
    calls = []

    def fake(ids, dry_run=False, progress=None):
        calls.append((list(ids), dry_run))
        return {"records": [{"converted": [1, 2]}], "lines": ["2 segment(s)"]}
    monkeypatch.setattr(conv, "convert", fake)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = bw.UnifiedPipelineWidget(None)
    assert w.convert_btn.text() == bw.CONVERT_BUTTON_TEXT
    w.convert_checker_answers(["20200101_ABC9901_P1"], dry_run=True)
    w._chosen_thread.join(30)
    app.processEvents()
    app.processEvents()
    w._chosen_thread.join(30)
    app.processEvents()
    assert [d for _i, d in calls] == [True, False]
    w._poll.stop()
    w.close()
    w.deleteLater()
    app.processEvents()

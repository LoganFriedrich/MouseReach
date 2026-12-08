"""The small pieces the launcher's panel fitting and lazy tabs are made of.

WrapLabel / FitCombo / fit_panel (mousereach/ui/panel_fit.py) keep a tool's
text from widening the side panel; LazyTab (mousereach/ui/lazy_tab.py) holds a
tab's place until it is first shown. No napari window is needed.
"""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Qt's offscreen platform has no fonts of its own; the system's give real widths.
_fonts = os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\Fonts"
if os.path.isdir(_fonts):
    os.environ.setdefault("QT_QPA_FONTDIR", _fonts)
pytest.importorskip("qtpy")

from qtpy.QtWidgets import (QApplication, QComboBox, QFormLayout, QLabel, QLineEdit,  # noqa: E402
                            QScrollArea, QVBoxLayout, QWidget)

from mousereach.ui import lazy_tab, panel_fit  # noqa: E402

PATH = ("Y:\\Some\\Very\\Long\\Folder\\Name\\That\\Goes\\On\\"
        "20250704_ABC0101_P1_extra_long_identifier.mkv")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, seconds=0.2, until=None):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


# ----------------------------------------------------------------- labels

def test_a_label_keeps_the_text_it_was_given(app):
    label = panel_fit.WrapLabel("Data folder: " + PATH)
    assert label.text() == "Data folder: " + PATH
    label.setText("other " + PATH)
    assert label.text() == "other " + PATH
    label.clear()
    assert label.text() == ""


def test_a_long_path_in_a_label_does_not_set_the_width(app):
    wrapping = panel_fit.WrapLabel(PATH)
    plain = QLabel(PATH)
    plain.setWordWrap(True)
    # A wrapped plain label still cannot break inside the path.
    assert wrapping.minimumSizeHint().width() < plain.minimumSizeHint().width() / 2


def test_short_text_and_ordinary_sentences_are_left_alone():
    assert panel_fit.with_break_points("Status: unknown") == "Status: unknown"
    sentence = "Clear the pipeline's human-review queues. Each opens in its own window."
    assert panel_fit.with_break_points(sentence) == sentence


def test_break_points_are_invisible_and_only_inside_long_unbroken_runs():
    out = panel_fit.with_break_points(PATH)
    assert out.replace(panel_fit.ZWSP, "") == PATH
    assert panel_fit.ZWSP in out
    assert panel_fit.with_break_points(out) == out        # idempotent


def test_rich_text_keeps_its_tags(app):
    html = "<b>Folder</b> <span style=\"color: #888;\">" + PATH + "</span>"
    out = panel_fit.with_break_points(html)
    assert out.replace(panel_fit.ZWSP, "") == html
    label = panel_fit.WrapLabel(html)
    assert label.text() == html
    plain = QLabel(html)
    plain.setWordWrap(True)
    assert label.minimumSizeHint().width() < plain.minimumSizeHint().width() / 2


# ------------------------------------------------------------- drop-downs

LONG_ENTRY = "Single machine -- the only MouseReach PC in the lab: cuts, poses, analyses, takes reviews back"


def test_a_drop_down_does_not_take_its_longest_entrys_width(app):
    plain = QComboBox()
    plain.addItem(LONG_ENTRY)
    fit = panel_fit.FitCombo()
    fit.addItem(LONG_ENTRY)
    assert fit.minimumSizeHint().width() < plain.minimumSizeHint().width() / 2
    # the whole entry stays available
    assert fit.itemText(0) == LONG_ENTRY
    assert fit.toolTip() == "" or fit.toolTip() == LONG_ENTRY


def test_the_chosen_entry_is_the_tip_but_a_tip_set_on_purpose_stays(app):
    fit = panel_fit.FitCombo()
    fit.addItems(["first entry", "second entry"])
    fit.setCurrentIndex(1)
    assert fit.toolTip() == "second entry"
    fit.setToolTip("Chosen on purpose")
    fit.setCurrentIndex(0)
    assert fit.toolTip() == "Chosen on purpose"


def test_the_chosen_entry_can_be_said_in_full_beside_the_drop_down(app):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    fit = panel_fit.FitCombo()
    fit.addItems([LONG_ENTRY, "short"])
    layout.addWidget(fit)
    line = panel_fit.show_choice_in_full(fit, layout)
    assert line.text() == LONG_ENTRY
    fit.setCurrentIndex(1)
    assert line.text() == "short"
    assert line.wordWrap()


def test_the_list_opens_wide_enough_for_every_entry(app):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    fit = panel_fit.FitCombo()
    fit.addItems([LONG_ENTRY, "short"])
    layout.addWidget(fit)
    holder.resize(240, 120)
    holder.show()
    pump(app)
    fit.showPopup()
    pump(app)
    try:
        assert fit.view().minimumWidth() >= fit.view().sizeHintForColumn(0)
    finally:
        fit.hidePopup()
        holder.close()


# -------------------------------------------------------- a finished tree

def _finished_tree():
    """A tool panel built the old way: a sentence that cannot wrap, a drop-down
    sized to its longest entry, a form row with a long label."""
    root = QWidget()
    layout = QVBoxLayout(root)
    label = QLabel("A long sentence that is not allowed to wrap and so forces the width " * 2)
    combo = QComboBox()
    combo.addItem(LONG_ENTRY)
    layout.addWidget(label)
    layout.addWidget(combo)
    form_holder = QWidget()
    form = QFormLayout(form_holder)
    form.addRow("a row label that is quite long indeed", QLineEdit())
    layout.addWidget(form_holder)
    return root, label


def test_fit_panel_makes_a_finished_widget_narrow(app):
    # (two copies: a drop-down remembers the size it was first asked for)
    old_way, _ = _finished_tree()
    before = old_way.minimumSizeHint().width()
    root, label = _finished_tree()
    panel_fit.fit_panel(root)
    pump(app)
    assert label.wordWrap()
    assert root.minimumSizeHint().width() < before / 2


def test_content_min_width_sees_into_a_scroll_area(app):
    outer = QWidget()
    layout = QVBoxLayout(outer)
    area = QScrollArea()
    area.setWidgetResizable(True)
    inner = QWidget()
    QVBoxLayout(inner).addWidget(QLabel("x" * 120))
    area.setWidget(inner)
    layout.addWidget(area)
    # the scroll area hides its content's width from the outer layout
    assert outer.minimumSizeHint().width() < inner.minimumSizeHint().width()
    assert panel_fit.content_min_width(outer) >= inner.minimumSizeHint().width()


# --------------------------------------------------------------- LazyTab

def _lazy(build, **kw):
    return lazy_tab.LazyTab("Test tab", build, **kw)


def test_a_lazy_tab_builds_nothing_until_asked(app):
    built = []
    tab = _lazy(lambda: built.append(1) or QLabel("content"))
    assert built == [] and not tab.built
    assert "opens when you click" in tab._note.text()


def test_a_lazy_tab_builds_once_when_asked_and_puts_the_widget_in_place(app):
    built, opened = [], []
    tab = _lazy(lambda: built.append(1) or QLabel("content"))
    tab.opened.connect(opened.append)
    tab.request()
    tab.request()
    assert pump(app, 2.0, until=lambda: tab.built)
    pump(app, 0.1)
    assert built == [1]
    assert len(opened) == 1 and tab.scroll.widget() is opened[0] is tab.widget
    tab.request()
    tab.build_now()
    pump(app, 0.1)
    assert built == [1]


def test_a_tab_that_cannot_be_built_says_why_in_its_place(app):
    failures = []

    def build():
        raise ImportError("No module named 'something_missing'")

    tab = _lazy(build)
    tab.failed.connect(failures.append)
    tab.build_now()
    assert tab.state == lazy_tab.FAILED and not tab.built
    assert "something_missing" in failures[0]
    assert "could not be opened" in tab._note.text()
    tab.request()
    tab.build_now()
    assert len(failures) == 1


def test_the_prepare_step_runs_first_and_off_the_screens_thread(app):
    import threading
    order = []
    threads = {}

    def prepare():
        order.append("prepare")
        threads["prepare"] = threading.current_thread()

    def build():
        order.append("build")
        threads["build"] = threading.current_thread()
        return QLabel("content")

    tab = _lazy(build, prepare=prepare, preparing_note="Getting it ready...")
    tab.request()
    pump(app, 0.05)
    assert "Getting it ready" in tab._note.text() or tab.built
    assert pump(app, 5.0, until=lambda: tab.built)
    assert order == ["prepare", "build"]
    assert threads["prepare"] is not threading.main_thread()
    assert threads["build"] is threading.main_thread()


def test_a_failing_prepare_step_does_not_stop_the_tab_opening(app, capsys):
    def prepare():
        raise OSError("the share is away")

    tab = _lazy(lambda: QLabel("content"), prepare=prepare)
    tab.request()
    assert pump(app, 5.0, until=lambda: tab.built)
    assert "the share is away" in capsys.readouterr().out


def test_building_at_once_while_a_prepare_is_running_builds_only_once(app):
    import threading
    gate = threading.Event()
    built = []

    def prepare():
        gate.wait(5)

    tab = _lazy(lambda: built.append(1) or QLabel("content"), prepare=prepare)
    tab.request()
    pump(app, 0.1)
    tab.build_now()
    gate.set()
    pump(app, 0.5)
    assert built == [1]

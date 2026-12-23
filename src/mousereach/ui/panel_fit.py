"""
Widgets that fit a narrow side panel
====================================

Every MouseReach tool sits in a side panel next to the video. The panel is a
third of the window wide, and a tool whose contents insist on being wider than
that gets a horizontal scroll bar: the person has to drag the panel wider (or
scroll sideways) to read it.

What forces a panel wider, and the fix kept here:

* A label that is not allowed to wrap sets its width by its longest line.
  ``WrapLabel`` always wraps. A path or a file name is one long "word" that
  Qt cannot break, so ``WrapLabel`` offers break points after the separators
  (a zero-width space, invisible, never in what ``text()`` returns).
* A drop-down sizes itself to its longest entry. ``FitCombo`` takes a small
  fixed width, shows the chosen entry cut off with the whole entry in a
  tooltip, and opens its list wide enough to read every entry.
* A button or check box cannot wrap its caption. A caption stays short; the
  sentence that explains it goes in a wrapped label beside it or in the
  tooltip.

``fit_panel`` applies the first two to a finished widget tree, for the
widgets that were not built from these classes.
"""

import re

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QFormLayout, QLabel, QWidget

# The width the launcher asks for the side panel (launcher.py), less the
# vertical scroll bar and the frame around it. A tool's minimum content width
# has to stay within this.
DEFAULT_PANEL_WIDTH = 360
PANEL_CONTENT_WIDTH = 340

ZWSP = "​"          # zero-width space: a place where a line may break

# A run of characters with no space in it, at least this long, gets break
# points; shorter runs already fit.
_LONG_RUN = 20
_BREAK_AFTER = set("\\/_-.,;:=&|")
_TAG = re.compile(r"(<[^>]*>)")
_RUN = re.compile(r"\S{%d,}" % _LONG_RUN)


def _break_run(match):
    run = match.group(0)
    out = []
    for i, ch in enumerate(run):
        out.append(ch)
        if ch in _BREAK_AFTER and i + 1 < len(run) and run[i + 1] != ZWSP:
            out.append(ZWSP)
    return "".join(out)


def with_break_points(text):
    """The text with a line-break point after the separators of every long
    unbroken run (a path, a file name, an id list). Text that Qt reads as rich
    text is changed outside its tags only. Idempotent."""
    if not text or len(text) < _LONG_RUN:
        return text
    if ZWSP in text:
        return text
    if Qt.mightBeRichText(text):
        parts = _TAG.split(text)
        return "".join(p if p.startswith("<") and p.endswith(">")
                       else _RUN.sub(_break_run, p) for p in parts)
    return _RUN.sub(_break_run, text)


# What a selectable label is allowed to ask for in width when its text holds a
# long unbroken run (see WrapLabel).
SELECTABLE_MIN_WIDTH = 120


class WrapLabel(QLabel):
    """A label that wraps and can break inside a long path. ``text()`` returns
    what was set, without the invisible break points.

    A label whose text a person can select and copy gets NO break points: a
    copied folder path must be the exact path, and the invisible characters
    would travel with it. Such a label still does not widen the panel (its
    minimum width is capped, so a long unbroken run is cut at the edge of the
    label) and its tooltip says the whole text."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._set_text = super().text()
        self.setWordWrap(True)
        self._apply_text()

    def _selectable(self):
        return bool(self.textInteractionFlags()
                    & (Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard))

    def _apply_text(self):
        text = self._set_text
        if not text:
            # Cleared text must leave the screen too, not only text().
            super().setText("")
            return
        if self._selectable():
            super().setText(text)
            if _RUN.search(text) and not self.toolTip():
                self.setToolTip(text)
        else:
            super().setText(with_break_points(text))

    def setText(self, text):
        self._set_text = text if isinstance(text, str) else str(text)
        self._apply_text()

    def setTextInteractionFlags(self, flags):
        super().setTextInteractionFlags(flags)
        self._apply_text()

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self._selectable() and _RUN.search(self._set_text or ""):
            hint.setWidth(min(hint.width(), SELECTABLE_MIN_WIDTH))
        return hint

    def text(self):
        return self._set_text

    def clear(self):
        self._set_text = ""
        super().clear()


def _list_width(combo):
    """The width the open list needs to show every entry whole."""
    view = combo.view()
    return view.sizeHintForColumn(0) + 2 * view.frameWidth() + 24


def _tip_whole_entry(combo):
    """The chosen entry is cut off in a narrow box; the whole entry is the tip.
    A tip somebody set on purpose is left alone."""
    tip = combo.toolTip()
    if not tip or tip == getattr(combo, "_auto_tip", None):
        combo._auto_tip = combo.currentText()
        combo.setToolTip(combo._auto_tip)


class FitCombo(QComboBox):
    """A drop-down whose width does not follow its longest entry."""

    CONTENT_CHARS = 20

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(self.CONTENT_CHARS)
        self.currentIndexChanged.connect(lambda _i: _tip_whole_entry(self))

    def showPopup(self):
        # The list opens at least as wide as its widest entry.
        try:
            self.view().setMinimumWidth(max(self.width(), _list_width(self)))
        except Exception:
            pass
        super().showPopup()


def short_note(short, full, title="More", style="color: #888;"):
    """One short grey line with a "?" button beside it that opens the rest.

    A tab that opens on a paragraph of explanation above its controls buries
    the controls; the line says what the tab is, the "?" (and the line's tooltip)
    say everything the paragraph said. Returns the row widget; the label is
    ``row.line``."""
    from qtpy.QtWidgets import QHBoxLayout
    from mousereach.ui.utils import create_help_button
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    line = WrapLabel(short)
    line.setStyleSheet(style)
    line.setToolTip(full)
    lay.addWidget(line, 1)
    lay.addWidget(create_help_button(full, title), 0)
    row.line = line
    return row


def group_note(text):
    """A grey wrapped line for the inside of a group box. WHY: a group's title
    cannot wrap, so the part of a long title in brackets goes here and the
    title stays short."""
    note = WrapLabel(text)
    note.setStyleSheet("color: #888;")
    return note


def show_choice_in_full(combo, layout, index=None):
    """Put a wrapped line under a drop-down that says the chosen entry in full
    (the box itself cuts a long entry off). The line follows the choice.
    Returns the label."""
    line = WrapLabel(combo.currentText())
    line.setStyleSheet("color: #888;")
    combo.currentIndexChanged.connect(lambda _i: line.setText(combo.currentText()))
    if index is None:
        layout.addWidget(line)
    else:
        layout.insertWidget(index, line)
    return line


def fit_panel(root):
    """Make a finished widget tree fit a narrow panel: every label wraps, every
    drop-down stops following its longest entry. Idempotent; widgets built
    from WrapLabel and FitCombo are already right."""
    for label in root.findChildren(QLabel):
        if label.pixmap() is not None or label.movie() is not None:
            continue
        if not label.wordWrap():
            label.setWordWrap(True)
    for form in root.findChildren(QFormLayout):
        # A label that does not fit beside its field goes above it.
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        # The owner of the layout caches its size; tell it the layout changed.
        form.invalidate()
        owner = form.parentWidget()
        if owner is not None:
            owner.updateGeometry()
    for combo in root.findChildren(QComboBox):
        if isinstance(combo, FitCombo):
            continue
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(FitCombo.CONTENT_CHARS)
        _tip_whole_entry(combo)
        combo.currentIndexChanged.connect(lambda _i, c=combo: _tip_whole_entry(c))
    root.updateGeometry()


def content_min_width(widget):
    """The narrowest width at which the widget's contents show without a
    horizontal scroll bar: its own minimum, or that of the contents of any
    scroll area inside it (a scroll area hides its content's width from the
    outer layout)."""
    from qtpy.QtWidgets import QScrollArea
    widest = widget.minimumSizeHint().width()
    for area in widget.findChildren(QScrollArea):
        inner = area.widget()
        if inner is not None:
            widest = max(widest, inner.minimumSizeHint().width())
    return widest

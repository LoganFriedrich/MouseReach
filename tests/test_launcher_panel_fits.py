"""Every launcher tab is readable at the side panel's default width, without
a horizontal scroll bar.

WHY: the tools sit in a side panel a third of the window wide. Labels that
could not wrap, drop-downs sized to their longest entry, rows of many buttons
and group titles that were whole sentences made tabs insist on being wider
than the panel, so a person had to drag the panel wider (or scroll sideways) to
read them.

The launcher is run for real, offscreen, with the system's fonts (Qt's
offscreen platform has none of its own, which makes text about twice as wide as
on a screen), in a throw-away process (tests/launcher_probe_script.py). Each tab
is built, and with the dashboard's two closed sections opened, its content's
minimum width is read: the width below which the tab would need a horizontal
scroll bar. A tab's labels are also given a very long unbroken path and a
long sentence, to show that the text a tab shows later cannot widen it.

What these cannot show: how it looks on the screen of a person's machine (the
fonts, the display scaling). Someone has to look.
"""
import pytest

pytest.importorskip("napari")

from launcher_probe_runner import HAVE_FONTS, run_probe  # noqa: E402

pytestmark = pytest.mark.skipif(
    not HAVE_FONTS, reason="widths are only meaningful with the system's fonts")


@pytest.fixture(scope="module")
def launched(tmp_path_factory):
    return run_probe(tmp_path_factory.mktemp("panel_fit"))


def test_the_panel_budget_is_the_launchers_width_less_the_scroll_bar(launched):
    default, budget = launched["panel_default"]
    assert default == 360
    assert 0 < budget < default


def test_every_tab_fits_the_default_panel_width(launched):
    _, budget = launched["panel_default"]
    too_wide = {name: w for name, w in launched["widths"].items() if w > budget}
    assert len(launched["widths"]) == 13
    assert too_wide == {}, "tabs wider than %d px at the default panel width: %s" % (budget, too_wide)


def test_long_text_shown_later_cannot_widen_a_tab(launched):
    _, budget = launched["panel_default"]
    too_wide = {name: w for name, w in launched["stress"].items() if w > budget}
    assert too_wide == {}, "a long path or sentence in a label widened: %s" % too_wide


def test_every_long_label_wraps(launched):
    not_wrapping = {n: t for n, t in launched["unwrapped"].items() if t}
    assert not_wrapping == {}


def test_every_label_is_one_that_wraps_inside_a_path(launched):
    # Labels built from plain QLabel cannot break a long path; WrapLabel can.
    plain = {n: t for n, t in launched["plain"].items() if t}
    assert plain == {}

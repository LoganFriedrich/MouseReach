"""Importing a small helper from a tab's package loads no GUI.

WHY: the launcher's tab packages (dashboard, video_prep, dlc, kinematics)
imported their whole widget in __init__, so any import of one small helper
(the dashboard's folder scan reaching video_prep.core.collage_provenance, for
one) loaded napari, Qt and the other tab's module with it -- into the launcher
before that tab was shown, and into every command and scheduled job that only
needed the helper. The names still resolve on first use.
"""
import subprocess
import sys
from pathlib import Path

import pytest

import mousereach

SRC = str(Path(mousereach.__file__).resolve().parents[1])
GUI = ("napari", "qtpy", "PyQt5", "vispy", "magicgui")

HELPERS = [
    ("mousereach.video_prep.core.collage_provenance", "mousereach.video_prep.widget"),
    ("mousereach.dashboard.summary", "mousereach.dashboard.widget"),
    ("mousereach.dashboard.version_currency", "mousereach.dashboard.widget"),
    ("mousereach.dashboard.attention_count", "mousereach.dashboard.widget"),
]


@pytest.mark.parametrize("helper,widget", HELPERS)
def test_a_helper_import_loads_no_gui_and_no_widget(helper, widget):
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import %s\n"
        "print(','.join(m for m in %r if m in sys.modules) + '|' + ('YES' if %r in sys.modules else 'NO'))\n"
        % (SRC, helper, GUI, widget))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr
    gui, _, widget_loaded = out.stdout.strip().partition("|")
    assert gui == "", "importing %s loaded: %s" % (helper, gui)
    assert widget_loaded == "NO"


@pytest.mark.parametrize("package,name", [
    ("mousereach.dashboard", "PipelineDashboard"),
    ("mousereach.dashboard", "IndexAdapter"),
    ("mousereach.video_prep", "VideoPrepWidget"),
    ("mousereach.dlc", "DLCWidget"),
    ("mousereach.kinematics", "DataViewerWidget"),
])
def test_the_public_names_still_resolve(package, name):
    import importlib
    pkg = importlib.import_module(package)
    assert name in pkg.__all__
    assert getattr(pkg, name).__name__ == name


def test_an_unknown_name_is_an_attribute_error():
    import mousereach.dlc
    with pytest.raises(AttributeError):
        mousereach.dlc.NoSuchThing

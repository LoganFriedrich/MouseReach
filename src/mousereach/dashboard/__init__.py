"""MouseReach Pipeline Dashboard - Complete pipeline overview."""

# The package's public names load on first use, not at import. WHY: importing
# ANY submodule of this package runs this file first, and eagerly importing
# the widget loaded napari and Qt into everything that only needed a small
# helper, and loaded this tab's whole module into the launcher before the tab
# was shown (pipeline/__init__.py says the same). `from mousereach.dashboard import
# PipelineDashboard` still works; napari.yaml and the launcher name the widget module
# directly and are unaffected.
_LAZY = {
    'PipelineDashboard': 'mousereach.dashboard.widget',
    'IndexAdapter': 'mousereach.dashboard.widget',
}

__all__ = list(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value

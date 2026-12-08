"""Refresh the pipeline index in the background for a screen that lists
videos from it, and list again if the refresh found changes.

The screen lists what the saved index holds at once; this runs the refresh
(index/refresh.py) on a thread and, only when folders had changed, calls the
screen's ``repopulate`` on the screen's thread.
"""
from qtpy.QtCore import QObject, Signal


class _Relay(QObject):
    refreshed = Signal(int)


def refresh_index_then(owner, repopulate):
    """``owner``: the screen (keeps the relay alive); ``repopulate``: its
    method that lists the videos again."""
    from mousereach.index.refresh import refresh_once
    relay = _Relay(owner)
    relay.refreshed.connect(lambda n: repopulate() if n else None)
    owner._index_relay = relay
    refresh_once(lambda n: relay.refreshed.emit(n))

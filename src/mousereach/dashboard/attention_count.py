"""The cheap "needs your attention" count: what can be read without waiting.

WHAT IT IS
----------
The dashboard's "Needs your attention" section stays closed and empty until a
person opens it, but its title carries a number ("Needs your attention (3)") so
that a person sees something needs them without opening anything. That number
is made here from the SMALL files only:

* the watchers' attention lists, ``<NAS root>/attention/*.json``
  (``watcher.attention.read_items``);
* the recordings a recording PC holds and cannot send, and the videos failed
  on any machine, both from the nodes' status files
  (``watcher.node_status.held_recordings`` / ``stopped_lines``).

The recording-issue reason files (``watcher.recording_issue``) are NOT read
for the title: they are a folder of their own, listed only when the section is
opened. A recording-issue reason file that cannot be read is an alarm, and
counts once the section has been opened (the title then shows the panel's own
number).

The caller runs this on the folder scan's WORKER thread, never the screen's,
once per scan. The panel's ``_update_attention`` uses ``cheap_items`` too, so
the title and the panel are made by one piece of code.

No Qt in this module. ASCII-only console output (Windows cp1252).
"""
from __future__ import annotations

from typing import List, Optional


def cheap_items(nas_root) -> List[dict]:
    """Every attention item from the three small sources, as the panel lists
    them (``needs_person`` True = red). A list that cannot be read is one item
    saying so. Never raises."""
    items: List[dict] = []
    try:
        # without_repeats: every GPU node lists the same stuck crop claim; a
        # person sees it once.
        from mousereach.watcher.attention import read_items, without_repeats
        items = without_repeats(read_items(nas_root)) if nas_root else []
    except Exception as e:
        items = [{"needs_person": True,
                  "says": "The attention lists could not be read (%s)." % e}]
    # Recordings a recording PC holds and cannot send (node status): red too,
    # because nothing brings such a recording in until a person acts.
    try:
        from mousereach.watcher.node_status import held_recordings
        items = list(items) + [{"needs_person": True, "says": line}
                               for line in (held_recordings(nas_root) if nas_root else [])]
    except Exception:
        pass
    # Videos FAILED on any machine (its status report's "stopped" counts): red,
    # because a failed video waits for a person.
    try:
        from mousereach.watcher.node_status import stopped_lines
        items = list(items) + [{"needs_person": True, "says": line}
                               for line in (stopped_lines(nas_root) if nas_root else [])]
    except Exception:
        pass
    return items


def cheap_count(nas_root) -> Optional[int]:
    """How many of those need a person, or None when it could not be counted."""
    try:
        return sum(1 for i in cheap_items(nas_root) if i.get("needs_person"))
    except Exception:
        return None

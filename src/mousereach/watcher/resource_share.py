"""How much of this computer MouseReach may use: what the setup window calls.

``watcher.resource_share`` (a whole percent, 10 to 100, default 75) is the one
knob; ``watcher.pipeline_lanes`` as a typed number is the override that fixes
the lane count whatever the share says. The count itself is the watcher's
(watcher/lanes.py LaneController), which notes it in
``<processing folder>/lanes_status.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from mousereach.config import validate_resource_share  # noqa: F401  (public here)

STATUS_NAME = "lanes_status.json"
# A note older than this is from a watcher that is no longer running lanes.
STATUS_STALE_S = 24 * 3600.0


def _status_path() -> Path:
    from mousereach.config import require_processing_root
    return require_processing_root() / STATUS_NAME


def write_status(status: Optional[dict]) -> None:
    """The watcher's note of its lanes. Raises what the write raises."""
    if status:
        from mousereach.pipeline.fsutil import write_text_atomic
        write_text_atomic(_status_path(), json.dumps(dict(status, at=time.time())))


def _read_status() -> Optional[dict]:
    try:
        doc = json.loads(_status_path().read_text(encoding="utf-8"))
        return doc if time.time() - float(doc["at"]) < STATUS_STALE_S else None
    except Exception:
        return None


def current_resource_use(config=None) -> dict:
    """The values in force: ``{"share", "allowed_processors", "lanes_now"
    (None: no watcher has said), "lanes_ceiling", "mode" ("auto" or "fixed"),
    "reason"}``. ``config`` None loads the watcher settings. The watcher's own
    note is preferred, because the processors it is allowed may be fewer than
    those of the window asking."""
    import psutil
    from mousereach.config import WatcherConfig, pipeline_lanes_from
    from mousereach.watcher import lanes
    cfg = WatcherConfig.load() if config is None else config
    share = cfg.resource_share
    fixed = pipeline_lanes_from(cfg.pipeline_lanes, warn=False)
    note = _read_status()
    if note and note.get("share") != share:
        note = None                                 # said under another share
    processors = note["processors"] if note else len(lanes.allowed_processors())
    out = {"share": share, "allowed_processors": processors}
    if fixed != "auto":
        out.update(lanes_now=fixed, lanes_ceiling=fixed, mode="fixed",
                   reason="watcher.pipeline_lanes is set to %d" % fixed)
        return out
    ceiling = lanes.lane_ceiling(processors, psutil.virtual_memory().total, share)
    out.update(lanes_now=note["now"] if note else None,
               lanes_ceiling=note["ceiling"] if note else ceiling, mode="auto",
               reason=note["reason"] if note else "no watcher has run lanes with this share yet")
    return out

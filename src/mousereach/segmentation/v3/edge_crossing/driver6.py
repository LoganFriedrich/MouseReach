"""Step 6 of the chain (version v6a): a jump that lands past the middle is the next area arriving even when shorter than a full area, when the tray
number says the tray advanced.

driver6.segment_video = driver5.segment_video (steps 1 to 5, the v5a chain) + a list of CANDIDATES for step 6: the events still unresolved at the end of the
chain for which check 6 (check_landed_by_number: check 5 without its size floor) gives a frame. The candidates are NOT placed here: whether the tray
advanced (flicker or not) is decided by the number guard (development\edgesteps6_run.py, which needs the video), and an accepted candidate is moved from
`unresolved` to `placed` there.

Pure pose here; no number, no person's cut is used.
"""
from __future__ import annotations

from . import check_landed_by_number as C6
from . import driver5 as D5
from . import events as E
from . import pass2 as Q
from .signals import Geometry

EXTRA5 = ["check_landed_nearest_middle"]          # step 3, as in v5a


def segment_video(p, delta=0):
    out = D5.segment_video(p, delta=delta, extra_checks=EXTRA5)
    g = Geometry(p)
    open_frames = {u["frame"] for u in out["unresolved"]}
    cands = []
    for ev in E.tray_change_events(g):
        if ev["s"] not in open_frames:
            continue
        d = Q.describe(g, ev)
        pl = C6.resolve(g, ev, d)
        if pl is not None:
            cands.append(dict(jump=int(ev["s"]), frame=int(pl.frame), size_r=round(float(ev["size_r"]), 3), note=pl.note))
    out["candidates6"] = cands
    return out


stretches = D5.stretches

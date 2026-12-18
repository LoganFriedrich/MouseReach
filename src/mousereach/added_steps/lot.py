"""What the added outcome and reach steps did for a lot of videos, read from the videos' own files, and the guard that pauses a lot.

A video's outcomes file says it all (apply.py): ``added_steps_run`` = the steps had their turn (pellets decided; pellets NOT SURE, each with its
rule); ``added_steps_could_not_run`` without it = the steps COULD NOT RUN (the cause); neither = they have not run on this file yet. The file is
looked for where the video is now: Processing, the triage queue, the re-segmentation queue, the filed folder.

THE PAUSE (paused): a lot stops sending further videos when more than MAX_VIDEOS of the videos it has sent, or more than MAX_SHARE of the lot,
could not run. It guards against repeating one fault across a lot; the person running the lots fixes the cause and sends the rest again.

ASCII-only text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import COULD_NOT_RUN_KEY, RUN_KEY, STEPS_KEY

MAX_VIDEOS = 3
MAX_SHARE = 0.05
DONE, COULD_NOT_RUN, NOT_YET = "done", "could not run", "not run yet"


def _places(video_id: str) -> List[Tuple[str, Path]]:
    from mousereach.config import Paths
    out = []
    if getattr(Paths, "PROCESSING", None):
        out.append(("Processing", Path(Paths.PROCESSING)))
    if getattr(Paths, "TRIAGE_REVIEW", None):
        out.append(("the triage queue", Path(Paths.TRIAGE_REVIEW) / video_id))
    if getattr(Paths, "DEEP_REVIEW", None):
        out.append(("the re-segmentation queue", Path(Paths.DEEP_REVIEW) / video_id))
    try:
        from mousereach.archive.core import get_archive_destination
        dest = get_archive_destination(video_id)
        if dest:
            out.append(("filed", Path(dest)))
    except Exception:
        pass
    return out


def video_record(video_id: str, places=None) -> Dict:
    """``{"video", "where", "state" (DONE / COULD_NOT_RUN / NOT_YET), "decided", "not_sure": {rule: n}, "cause", "calls"}`` for one video."""
    rec = {"video": video_id, "where": "nowhere", "state": NOT_YET, "decided": 0, "not_sure": {}, "cause": "", "calls": ""}
    for where, folder in (places if places is not None else _places(video_id)):
        p = Path(folder) / ("%s_pellet_outcomes.json" % video_id)
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        rec["where"] = where
        run, could = doc.get(RUN_KEY), doc.get(COULD_NOT_RUN_KEY)
        if isinstance(run, dict):
            rec["state"] = DONE
            rec["calls"] = str((run.get("calls") or {}).get("source") or "")
            rec["decided"] = sum(1 for s in doc.get("segments") or [] if isinstance(s, dict) and isinstance(s.get(STEPS_KEY), dict))
            for x in run.get("left_with_a_person") or []:
                rule = str(x.get("reason") or "").split(" (")[0]
                rec["not_sure"][rule] = rec["not_sure"].get(rule, 0) + 1
        elif isinstance(could, dict):
            rec["state"] = COULD_NOT_RUN
            rec["cause"] = str(could.get("cause") or "")
        break
    return rec


def lot_report(video_ids, places_of=None) -> Dict:
    """The lot's result: ``{"records", "videos_done", "decided", "not_sure": {rule: n}, "could_not_run": {cause: [videos]}, "not_yet": [videos],
    "lines": [...]}``. ``lines`` is the text a person reads."""
    records = [video_record(v, places_of(v) if places_of else None) for v in video_ids]
    not_sure: Dict[str, int] = {}
    could: Dict[str, List[str]] = {}
    for r in records:
        for rule, n in r["not_sure"].items():
            not_sure[rule] = not_sure.get(rule, 0) + n
        if r["state"] == COULD_NOT_RUN:
            could.setdefault(r["cause"] or "no cause recorded", []).append(r["video"])
    done = [r for r in records if r["state"] == DONE]
    not_yet = [r["video"] for r in records if r["state"] == NOT_YET]
    n_could = sum(len(v) for v in could.values())
    lines = ["ADDED OUTCOME AND REACH STEPS, lot of %d video(s)" % len(records),
             "videos run: %d (stored calls %d, chain run %d, no open pellet %d)" % (
                 len(done), sum(1 for r in done if r["calls"] == "precomputed"), sum(1 for r in done if r["calls"] == "computed"),
                 sum(1 for r in done if r["calls"] not in ("precomputed", "computed"))),
             "pellets decided: %d" % sum(r["decided"] for r in done),
             "pellets NOT SURE (judged, held back by a rule; left with a person): %d" % sum(not_sure.values())]
    lines += ["    %-45s %d" % (rule, n) for rule, n in sorted(not_sure.items(), key=lambda kv: -kv[1])]
    lines.append("videos that COULD NOT RUN (nothing judged; not done, tried again when sent again): %d" % n_could)
    for cause, vids in sorted(could.items(), key=lambda kv: -len(kv[1])):
        lines.append("    %d video(s): %s" % (len(vids), cause))
        lines += ["        %s" % v for v in vids]
    lines.append("videos the steps have not run on yet: %d" % len(not_yet))
    lines += ["        %s" % v for v in not_yet[:50]]
    return {"records": records, "videos_done": len(done), "decided": sum(r["decided"] for r in done), "not_sure": not_sure,
            "could_not_run": could, "not_yet": not_yet, "lines": lines}


def paused(sent_ids, lot_size: int, places_of=None) -> Optional[str]:
    """Why the lot stops sending further videos, or None: more than MAX_VIDEOS of the videos sent so far, or more than MAX_SHARE of the lot, could
    not run."""
    could: Dict[str, int] = {}
    for v in sent_ids:
        r = video_record(v, places_of(v) if places_of else None)
        if r["state"] == COULD_NOT_RUN:
            could[r["cause"] or "no cause recorded"] = could.get(r["cause"] or "no cause recorded", 0) + 1
    n = sum(could.values())
    if n > MAX_VIDEOS or (lot_size and n > MAX_SHARE * lot_size):
        return ("the lot is paused: the added steps could not run on %d of the %d video(s) sent so far (limit: %d videos or %d%% of the lot of %d). "
                "Causes: %s. Fix the cause and send the rest again."
                % (n, len(list(sent_ids)), MAX_VIDEOS, int(MAX_SHARE * 100), lot_size,
                   "; ".join("%d x %s" % (k, c) for c, k in sorted(could.items(), key=lambda kv: -kv[1]))))
    return None

"""What the checker answers did for a lot of videos, read from the videos' own files.

A video's outcomes file says it all (apply.py): ``checker_answers_run`` = the writer had its turn (segments written; rows NOT WRITTEN, each with its
reason); ``checker_answers_could_not_run`` without a later run = the answers COULD NOT be written (the cause; send the video again); neither = the
writer has not run on this file yet. The file is looked for where the video is now: Processing, the triage queue, the re-segmentation queue, the
filed folder (added_steps/lot.py: _places, the same places the added steps' lot report reads).

A video the take-back did not send because none of its rows could be written has no record; when the answers are given again to the report
(``--lot-report --checker-answers``), it is listed as NOTHING TO WRITE with its reasons, never as "not run yet".

ASCII-only text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from . import BLOCK_KEY, COULD_NOT_RUN_KEY, RUN_KEY, STAGE_PREFIX

DONE, COULD_NOT_RUN, NOT_YET, NOTHING = "done", "could not run", "not run yet", "nothing to write"


def video_record(video_id: str, places=None, rows: Optional[List[dict]] = None) -> Dict:
    """``{"video", "where", "state", "written", "by_stage": {stage: n}, "not_written": {why: n}, "set_aside": [NOT WRITTEN entries of answers that no
    longer fit], "cause"}`` for one video. ``rows`` (its rows of the
    answers table, when the report was given the table): a video with no record of a run and no row that could be written where it lies now is
    NOTHING, with the reasons the plan gives."""
    from mousereach.added_steps.lot import _places
    from .apply import MISFIT_WHYS
    rec = {"video": video_id, "where": "nowhere", "state": NOT_YET, "written": 0, "by_stage": {}, "not_written": {}, "set_aside": [], "cause": ""}
    for where, folder in (places if places is not None else _places(video_id)):
        p = Path(folder) / ("%s_pellet_outcomes.json" % video_id)
        try:
            doc = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        rec["where"] = where
        run, could = doc.get(RUN_KEY), doc.get(COULD_NOT_RUN_KEY)
        if isinstance(could, dict):
            rec["state"] = COULD_NOT_RUN
            rec["cause"] = str(could.get("cause") or "")
        elif isinstance(run, dict):
            rec["state"] = DONE
            for s in doc.get("segments") or []:
                block = s.get(BLOCK_KEY) if isinstance(s, dict) else None
                if isinstance(block, dict) and str(s.get("stage") or "").startswith(STAGE_PREFIX):
                    rec["written"] += 1
                    stage = str(block.get("stage") or "?")
                    rec["by_stage"][stage] = rec["by_stage"].get(stage, 0) + 1
            for x in run.get("not_written") or []:
                why = str(x.get("why") or x.get("reason") or "no reason recorded")
                rec["not_written"][why] = rec["not_written"].get(why, 0) + 1
                if why in MISFIT_WHYS:
                    rec["set_aside"].append(x)
        elif rows is not None:
            from . import apply
            try:
                p_ = apply.plan(Path(folder), video_id, rows)
            except Exception:
                p_ = None
            if p_ is not None and not p_["could_not_run"] and not p_["write"]:
                rec["state"] = NOTHING
                for x in p_["not_written"]:
                    rec["not_written"][x["why"]] = rec["not_written"].get(x["why"], 0) + 1
                    if x["why"] in MISFIT_WHYS:
                        rec["set_aside"].append(x)
        break
    if rows is not None and not rows and rec["state"] in (NOT_YET, NOTHING):
        rec["state"] = NOTHING
        rec["not_written"]["the answers file holds no row for the video"] = 1
    return rec


def lot_report(video_ids, places_of=None, by_video: Optional[Dict[str, List[dict]]] = None) -> Dict:
    """The lot's result: ``{"records", "videos_done", "written", "by_stage", "not_written": {why: n}, "could_not_run": {cause: [videos]}, "not_yet":
    [videos], "nothing": [videos], "lines": [...]}``. ``lines`` is the text a person reads."""
    records = [video_record(v, places_of(v) if places_of else None, (by_video.get(v, []) if by_video is not None else None)) for v in video_ids]
    not_written: Dict[str, int] = {}
    by_stage: Dict[str, int] = {}
    could: Dict[str, List[str]] = {}
    for r in records:
        for why, n in r["not_written"].items():
            not_written[why] = not_written.get(why, 0) + n
        for stage, n in r["by_stage"].items():
            by_stage[stage] = by_stage.get(stage, 0) + n
        if r["state"] == COULD_NOT_RUN:
            could.setdefault(r["cause"] or "no cause recorded", []).append(r["video"])
    done = [r for r in records if r["state"] == DONE]
    not_yet = [r["video"] for r in records if r["state"] == NOT_YET]
    nothing = [r["video"] for r in records if r["state"] == NOTHING]
    written = sum(r["written"] for r in done)
    lines = ["CHECKER ANSWERS, lot of %d video(s)" % len(records),
             "videos run: %d (with a segment written: %d)" % (len(done), sum(1 for r in done if r["written"])),
             "segments written as decided by checkers: %d%s" % (written, (" (%s)" % ", ".join("%s: %d" % kv for kv in sorted(by_stage.items())))
                                                                 if by_stage else ""),
             "rows NOT WRITTEN: %d" % sum(not_written.values())]
    lines += ["    %-75s %d" % (why, n) for why, n in sorted(not_written.items(), key=lambda kv: -kv[1])]
    aside = [(r["video"], x) for r in records for x in r["set_aside"]]
    lines.append("answers set aside because they no longer fit (the segment is left for a person): %d" % len(aside))
    lines += ["        %s frames %s-%s: %s" % (v, x.get("seg_start"), x.get("seg_end"), x.get("reason")) for v, x in aside]
    lines.append("videos for which the answers COULD NOT be written (nothing judged; send them again): %d" % sum(len(v) for v in could.values()))
    for cause, vids in sorted(could.items(), key=lambda kv: -len(kv[1])):
        lines.append("    %d video(s): %s" % (len(vids), cause))
        lines += ["        %s" % v for v in vids]
    lines.append("videos not sent because no row of theirs could be written: %d" % len(nothing))
    lines += ["        %s" % v for v in nothing[:50]]
    lines.append("videos the writer has not run on yet: %d" % len(not_yet))
    lines += ["        %s" % v for v in not_yet[:50]]
    return {"records": records, "videos_done": len(done), "written": written, "by_stage": by_stage, "not_written": not_written,
            "could_not_run": could, "not_yet": not_yet, "nothing": nothing, "lines": lines}

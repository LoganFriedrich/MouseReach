"""What the checker answers did for a lot of videos, read from the videos' own files.

An answer saved as the checkers' is in the video's review under their name (apply.py); a file written the old way says it in its outcomes file. The
video is looked for where it is now: Processing, the triage queue, the re-segmentation queue, the filed folder (added_steps/lot.py: _places). When
the report is given the answers table again, each row not saved is listed with the reason a save would give now.

ASCII-only text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from . import BLOCK_KEY, decided_by_checkers

DONE, COULD_NOT_RUN, NOT_YET, NOTHING = "done", "could not run", "not run yet", "nothing to write"


def saved_segments(video_id: str, folder) -> List[dict]:
    """The segments of the video in ``folder`` that stand as decided by the checkers: ``[{"segment_num", "outcome", "frames", "stage"}]``
    (frames and stage None where a file does not say)."""
    from mousereach.review import causal_review_io as io
    from mousereach.review.triage_answers import CHECKER_LABEL
    folder = Path(folder)

    def _json(name):
        try:
            return json.loads((folder / ("%s%s" % (video_id, name))).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}

    out: Dict[int, dict] = {}
    for s in _json("_pellet_outcomes.json").get("segments") or []:
        if decided_by_checkers(s):
            block = s[BLOCK_KEY]
            out[int(s["segment_num"])] = {"segment_num": int(s["segment_num"]), "outcome": s.get("outcome"), "frames": None,
                                          "stage": block.get("stage")}
    seg_doc = _json("_segments.json") or None
    doc = io.effective_review(video_id, io.review_dirs(video_id, folder), seg_doc) or {}
    for r in doc.get("segments") or []:
        if io.is_answered(r) and io.segment_reviewer(r, doc)[0] == CHECKER_LABEL:
            span = r.get("segment_span") or {}
            out[int(r["segment_num"])] = {"segment_num": int(r["segment_num"]), "outcome": (r.get("human") or {}).get("outcome"),
                                          "frames": (span.get("start"), span.get("end")), "stage": None}
    return [out[n] for n in sorted(out)]


def video_record(video_id: str, places=None, rows: Optional[List[dict]] = None) -> Dict:
    """``{"video", "where", "state", "written", "segments": [...], "by_stage": {stage: n}, "not_written": {why: n}, "set_aside": [NOT WRITTEN entries of
    answers that no longer fit], "cause"}`` for one video.
    ``rows`` (its rows of the answers table, when the report was given the table): the rows not saved are counted by reason; a video with nothing
    saved and nothing that could be is NOTHING."""
    from mousereach.added_steps.lot import _places
    rec = {"video": video_id, "where": "nowhere", "state": NOT_YET, "written": 0, "segments": [], "by_stage": {}, "not_written": {}, "set_aside": [], "cause": ""}
    for where, folder in (places if places is not None else _places(video_id)):
        if not (Path(folder) / ("%s_pellet_outcomes.json" % video_id)).is_file():
            continue
        rec["where"] = where
        try:
            rec["segments"] = saved_segments(video_id, folder)
        except Exception as e:
            rec.update(state=COULD_NOT_RUN, cause=str(e))
            break
        rec["written"] = len(rec["segments"])
        if rec["written"]:
            rec["state"] = DONE
        if rows:
            from . import apply
            res = apply.save_rows(Path(folder), video_id, rows, dry_run=True)
            if res["could_not_run"]:
                rec.update(state=COULD_NOT_RUN, cause=res["could_not_run"])
                break
            for x in res["not_written"]:
                rec["not_written"][x["why"]] = rec["not_written"].get(x["why"], 0) + 1
                if x["why"] in apply.MISFIT_WHYS:
                    rec["set_aside"].append(x)
            if not rec["written"] and not res["write"]:
                rec["state"] = NOTHING
            stages = {(r.get("seg_start"), int(r["seg_end"]) - 1 if r.get("seg_end") is not None else None): r.get("stage") for r in rows}
            for s in rec["segments"]:
                s["stage"] = s["stage"] or (stages.get(tuple(s["frames"])) if s["frames"] else None)
        for s in rec["segments"]:
            if s["stage"]:
                rec["by_stage"][s["stage"]] = rec["by_stage"].get(s["stage"], 0) + 1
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
             "segments saved as decided by the checkers: %d%s" % (written, (" (%s)" % ", ".join("%s: %d" % kv for kv in sorted(by_stage.items())))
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
    for r in done:
        lines += ["    %s segment %d: %s%s" % (r["video"], s["segment_num"], s["outcome"], (" (%s)" % s["stage"]) if s["stage"] else "")
                  for s in r["segments"]]
    return {"records": records, "videos_done": len(done), "written": written, "by_stage": by_stage, "not_written": not_written,
            "could_not_run": could, "not_yet": not_yet, "nothing": nothing, "lines": lines}

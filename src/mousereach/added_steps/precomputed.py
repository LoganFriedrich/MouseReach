"""Stored calls of the frozen chain, used instead of running it when they are the calls for the files in front of the step.

WHY. One video through the chain takes minutes. For videos the chain has already been run on in bulk (the lab's queue run), its calls are on file. The
take-back can name that folder (``--calls-from``); the step then writes the stored calls for a video -- seconds -- when they demonstrably belong to the
video's present files, and runs the chain as always when anything differs or nothing is stored. The writer, the checks and the gate are the same either way.

THE FOLDER holds the chain's own final tables:
    DECIDED_all.csv            pellet_id, outcome, reach_start, reach_end, deciding_step ("outcome: <steps>; reach: <steps>"), batch
    LEFT_WITH_PERSON_all.csv   pellet_id, reason, state, sent_reason_today, batch
and, per batch, the scored table ``<batch>/JOINTS_rows*<batch>*.csv`` whose modified time is when that batch was scored.

WHEN STORED CALLS ARE USED (lookup; every test must hold, else the chain runs):
  * the tables name the video;
  * every stored pellet of the video is a segment of the video's present cuts (pellet id = video|first frame of the segment), and the stored pellets
    are all of one batch;
  * every pellet the tool calls open now is among the stored pellets (the stored run saw at least what is open);
  * every decided pellet's reach is one of that segment's reaches in the present assignments file, by identical frames;
  * none of the video's input files -- video, pose, segments, reaches, outcomes, assignments -- changed after the stored run scored the video (the batch's
    scored table, else the final table). A file's time is its modified time; a copy or move that keeps it is the same file.
What cannot be compared from the tables: the pose file's content and size at the time of the stored run. The time test stands in for it.

What is written records the source: ``added_steps_run.calls`` = {"source": "precomputed", folder, batch, the tables' sha256}.

ASCII-only text.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

DECIDED, LEFT = "DECIDED_all.csv", "LEFT_WITH_PERSON_all.csv"
_INPUT_SUFFIXES = ("_segments.json", "_reaches.json", "_pellet_outcomes.json", "_reach_assignments.json")
_cache: Dict[tuple, dict] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tables(folder: Path) -> dict:
    """The two tables, read once per change: ``{"by_video": {video: {pellet_id: row}}, "sha": {...}, "mtime": ...}``."""
    d, l = folder / DECIDED, folder / LEFT
    key = (str(folder), d.stat().st_mtime, l.stat().st_mtime)
    if key in _cache:
        return _cache[key]
    by_video: Dict[str, Dict[str, dict]] = {}
    with open(d, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pid = (r.get("pellet_id") or "").strip()
            if not pid:
                continue
            step = r.get("deciding_step") or ""
            o_by, _, r_by = step.partition("; reach: ")
            rs, re_ = (r.get("reach_start") or "").strip(), (r.get("reach_end") or "").strip()
            by_video.setdefault(pid.split("|")[0], {})[pid] = {
                "pellet_id": pid, "state": "freed", "outcome": (r.get("outcome") or "").strip(),
                "reach": (int(float(rs)), int(float(re_))) if rs and re_ else None,
                "outcome_by": o_by.replace("outcome: ", "", 1).strip(), "reach_by": r_by.strip(), "deciding_step": step,
                "batch": (r.get("batch") or "").strip()}
    with open(l, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pid = (r.get("pellet_id") or "").strip()
            if pid:
                by_video.setdefault(pid.split("|")[0], {})[pid] = {
                    "pellet_id": pid, "state": (r.get("state") or "person: " + (r.get("reason") or "not decided")).strip(),
                    "sent_reason_today": r.get("sent_reason_today") or "", "batch": (r.get("batch") or "").strip()}
    out = {"by_video": by_video, "sha": {DECIDED: _sha256(d), LEFT: _sha256(l)}, "mtime": min(d.stat().st_mtime, l.stat().st_mtime)}
    _cache.clear()
    _cache[key] = out
    return out


def _scored_at(folder: Path, batch: str, fallback: float) -> float:
    """When the stored run scored this batch: the modified time of the batch's scored table, else of the final tables."""
    name = batch.split("+")[0]
    found = sorted((folder / name).glob("JOINTS_rows*%s*.csv" % name)) if name and (folder / name).is_dir() else []
    return min([p.stat().st_mtime for p in found] + [fallback])


def lookup(calls_folder, folder, video_id: str) -> Tuple[Optional[dict], str]:
    """``(result, "")`` when the stored calls are the calls for the video's present files -- ``result`` has the form of runner.run_chain's, with ``calls``
    naming the source -- else ``(None, why)``: the chain is run instead. Reads only; never raises."""
    try:
        calls_folder, folder = Path(calls_folder), Path(folder)
        if not (calls_folder / DECIDED).is_file() or not (calls_folder / LEFT).is_file():
            return None, "the folder of stored calls does not hold %s and %s" % (DECIDED, LEFT)
        t = _tables(calls_folder)
        rows = t["by_video"].get(video_id)
        if not rows:
            return None, "no stored call for it"
        batches = {r["batch"] for r in rows.values()}
        if len(batches) != 1:
            return None, "its stored calls come from more than one batch"
        batch = batches.pop()
        seg = json.loads((folder / ("%s_segments.json" % video_id)).read_text(encoding="utf-8"))
        asg = json.loads((folder / ("%s_reach_assignments.json" % video_id)).read_text(encoding="utf-8"))
        from .apply import _bounds, segment_of
        bounds = _bounds(seg)
        by_seg = {}
        for pid, r in rows.items():
            n = segment_of(pid, video_id, bounds)
            if n is None:
                return None, "a stored pellet (%s) is not a segment of its present cuts" % pid
            by_seg[n] = r
        from mousereach.review.triage_status import triage_status
        missing = sorted(int(n) for n in triage_status(folder, video_id).unresolved if int(n) not in by_seg)
        if missing:
            return None, "pellet(s) %s are open now and the stored run has no call for them" % ", ".join(map(str, missing))
        for n, r in by_seg.items():
            if r["state"] == "freed" and r.get("reach") is not None:
                hits = [x for x in asg.get("reaches") or [] if x.get("segment_num") == n
                        and (x.get("start_frame"), x.get("end_frame")) == r["reach"]]
                if len(hits) != 1:
                    return None, "a stored reach (%s-%s, pellet %d) is not one of that pellet's present reaches" % (r["reach"] + (n,))
        scored = _scored_at(calls_folder, batch, t["mtime"])
        from mousereach.pipeline.fsutil import files_of_video, without_run_markers
        inputs = [Path(f) for f in without_run_markers(files_of_video(folder, video_id), video_id)
                  if Path(f).name.endswith(_INPUT_SUFFIXES) or Path(f).suffix.lower() in (".mp4", ".h5")]
        if len(inputs) < len(_INPUT_SUFFIXES) + 2:
            return None, "not all of its input files are there to compare"
        for f in inputs:
            if f.stat().st_mtime > scored:
                return None, "%s changed after the stored run scored the video" % f.name
        return ({"rows": rows, "chain_sha256": "",
                 "calls": {"source": "precomputed", "folder": str(calls_folder), "batch": batch, "tables_sha256": t["sha"]}}, "")
    except Exception as e:
        return None, "the stored calls could not be compared (%s)" % e

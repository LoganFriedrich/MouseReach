"""Write the added steps' sure calls into a video's own outcome and reach-assignment files, as the output of those two algorithms.

WHAT IS WRITTEN, AND ONLY THIS
    For a pellet the chain decided, that the tool's own rule still calls open (review/triage_status.triage_status: the one definition the gate, the return
    scan and the triage windows share; a pellet a person answered is not open), and whose named reach is one of the segment's detected reaches:
      * outcomes file, that segment: ``outcome`` = the call ("displaced" is written as displaced_sa: the tool never needs to call displaced-outside),
        ``flagged_for_review`` false, ``stage`` = ``added_steps:<the outcome steps that decided>``, and an ``added_steps`` block:
        ``outcome_decided_by`` (the pellet outcome algorithm and its step names), ``reach_decided_by`` (the causal reach assignment algorithm and its step
        names; empty for untouched), ``reach``, and ``before`` (everything the segment said before: outcome, stage, flag, reason, frames);
      * assignments file, that segment's reaches: the named reach ``causal_<outcome>`` / ``is_causal``, every other reach of the segment "miss"; for an
        untouched call every reach of the segment is a miss.
    The interaction frame is kept only when it lies inside the named reach; otherwise it is empty (the chain names a reach, not a frame; an invented frame
    would be read downstream as a fact).
    The outcomes file carries ``added_steps_run``: the chain's name and hash, where the calls came from (``calls``: computed now, or precomputed
    with the folder, batch and table hashes: precomputed.py), when it ran, how many pellets were open, how many were decided, and why each
    other one stays with a person. That record is also how the pipeline knows the steps had their turn on this file.

WHAT IS NEVER WRITTEN
    A review record. A segment a person answered, or that is not open. A segment whose file says a person checked it. Anything for a pellet the chain left
    open: its records stay what the earlier steps wrote.

THE FILES REPLACED ARE KEPT FIRST (review/hand_cuts.archive_dir_for, ``outcomes_before_added_steps_<time>``) when a pellet is decided; when the copy cannot
be kept nothing is written.

ASCII-only text.
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from . import CHAIN_NAME, COULD_NOT_RUN_KEY, RUN_KEY, STEPS_KEY

logger = logging.getLogger(__name__)

OUTCOME_WRITTEN = {"untouched": "untouched", "displaced": "displaced_sa", "retrieved": "retrieved"}
STAGE_PREFIX = "added_steps:"
ARCHIVE_KIND = "outcomes_before_added_steps"
# The two algorithms the steps belong to, as a decided pellet names them: which algorithm's step(s) decided the outcome, which named the reach.
OUTCOME_ALGORITHM = "pellet outcome algorithm"
REACH_ALGORITHM = "causal reach assignment algorithm"
# A pellet left without a call has exactly one of two kinds of reason. NOT SURE: the chain judged it and a rule held it back (the designed result).
# COULD NOT RUN: nothing was judged for it. They are never mixed: a video with any could-not-run pellet is not marked done (see write_decisions).
NOT_SURE, COULD_NOT_RUN = "not sure", "could not run"
_KEPT_FIELDS = ("outcome", "stage", "flagged_for_review", "flag_reason", "interaction_frame", "outcome_known_frame")


def _steps(joined) -> List[str]:
    """The chain's step names of one decision ("incell_v1+segstart_v3b") as a list."""
    return [x for x in str(joined or "").split("+") if x]


def _read(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("%s is not a record" % Path(path).name)
    return doc


def _paths(folder: Path, video_id: str):
    return (folder / ("%s_segments.json" % video_id), folder / ("%s_pellet_outcomes.json" % video_id),
            folder / ("%s_reach_assignments.json" % video_id))


def _bounds(seg_doc: dict) -> List[int]:
    return [int(b) if not isinstance(b, dict) else int(b.get("frame", 0)) for b in (seg_doc.get("boundaries") or [])]


def segment_of(pellet_id: str, video_id: str, bounds: List[int]) -> Optional[int]:
    """The segment number of a chain pellet id (``<video>|<first frame of the segment>``) on these cuts, or None when no segment starts there."""
    vid, _, frame = pellet_id.partition("|")
    if vid != video_id or not frame.lstrip("-").isdigit():
        return None
    try:
        n = bounds.index(int(frame)) + 1
    except ValueError:
        return None
    return n if n <= len(bounds) - 1 else None


def _keep_copies(files: List[Path], seg_path: Path, archive_dir=None) -> Path:
    from mousereach.review.hand_cuts import archive_dir_for
    dest = Path(archive_dir) if archive_dir is not None else archive_dir_for(seg_path, kind=ARCHIVE_KIND)
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)
        if (dest / f.name).stat().st_size != f.stat().st_size:
            raise OSError("the copy of %s is not the same size" % f.name)
    return dest


def _set_reaches(assign_doc: dict, seg_num: int, outcome: str, reach) -> bool:
    """Label the reaches of ``seg_num`` for a decision. False (nothing changed) when a touched outcome's reach is not one of the segment's reaches."""
    mine = [r for r in (assign_doc.get("reaches") or []) if isinstance(r, dict) and r.get("segment_num") == seg_num and not r.get("before_first_cut")]
    causal = None
    if outcome != "untouched":
        hits = [r for r in mine if reach is not None and (r.get("start_frame"), r.get("end_frame")) == (int(reach[0]), int(reach[1]))]
        if len(hits) != 1:
            return False
        causal = hits[0]
    for r in mine:
        is_c = r is causal
        r["label"] = ("causal_%s" % outcome) if is_c else "miss"
        r["is_causal"] = bool(is_c)
        r["segment_outcome"] = outcome
        ifr = r.get("segment_ifr")
        if causal is None or ifr is None or not (int(causal["start_frame"]) <= int(ifr) <= int(causal["end_frame"])):
            r["segment_ifr"] = None
        r.pop("triage_reason", None)
        r[STEPS_KEY] = True
    return True


def open_recheck_segments(folder, video_id: str, bounds: List[int]) -> set:
    """The segment numbers on which a person's "are you sure?" is still open in some copy of the video's review (nobody has answered it since). The steps
    never decide such a pellet: a person is asking about it, and an algorithm's call must not close that question."""
    try:
        from mousereach.review.causal_review_io import review_copies, review_dirs, open_recheck, _span_of
        copies = review_copies(video_id, review_dirs(video_id, folder))
    except Exception:
        return set()
    n_seg, out = max(0, len(bounds) - 1), set()
    for doc in copies:
        for rec in (doc.get("segments") or []) if isinstance(doc, dict) else []:
            if not open_recheck(rec):
                continue
            span = _span_of(rec)
            if span is None:
                if isinstance(rec.get("segment_num"), int):
                    out.add(int(rec["segment_num"]))
                continue
            out |= {n for n in range(1, n_seg + 1) if bounds[n - 1] <= span[1] and span[0] < bounds[n]}
    return out


def kind_of(state) -> str:
    """NOT_SURE or COULD_NOT_RUN for a chain row's state (None: the chain gave no row). The chain says "step could not run (...)" or "sent reason
    unreadable" for a pellet none of its rules judged; every other state is a rule that held the pellet back."""
    s = str(state or "")
    if NO_READING in s:
        return NOT_SURE
    return COULD_NOT_RUN if (not s or "could not run" in s or "sent reason unreadable" in s) else NOT_SURE


# The chain's state for an open pellet whose id the picture step's own tables do not hold (its cut of the video differs by a few frames from the
# bundle's, so it has no reading and no bracket row for it). Every run of the chain, in a batch or alone, gives it; nothing failed, the picture
# step has nothing to read for that pellet: it is judged and not sure, never a reason to keep the whole video from being done.
NO_READING = "no picture-net reading / bracket row"
NO_READING_REASON = "no reading of the picture step for this pellet (its cut differs from the bundle's)"


def _stamp_versions(out_doc: dict, asg_doc: Optional[dict]) -> None:
    """The added steps had their turn completely: the two files carry the versions of the algorithms with their added steps."""
    from mousereach.outcomes.v6_cascade import VERSION as outcome_v
    from mousereach.assignment.v2.assign import VERSION as assign_v
    out_doc["detector_version"] = outcome_v
    if asg_doc is not None and "assignment_failed" not in asg_doc:
        asg_doc["version"] = assign_v


def note_run(folder, video_id: str, note: dict, chain_sha256: str = "") -> None:
    """Write into the outcomes file that the added steps had their turn on it (``added_steps_run``) and raise the two files' version stamps, without
    changing anything else. Used when no pellet was open (the chain was not called); write_decisions writes the same record with its decisions."""
    from mousereach.pipeline.fsutil import write_json_atomic
    _seg, out_path, asg_path = _paths(Path(folder), video_id)
    doc, asg = _read(out_path), _read(asg_path)
    doc[RUN_KEY] = _run_note(note, chain_sha256)
    doc.pop(COULD_NOT_RUN_KEY, None)
    asg_before = json.dumps(asg, sort_keys=True)
    _stamp_versions(doc, asg)
    write_json_atomic(out_path, doc, indent=2)
    if json.dumps(asg, sort_keys=True) != asg_before:
        write_json_atomic(asg_path, asg, indent=2)


def note_could_not_run(folder, video_id: str, cause: str, pellets=None) -> None:
    """Record in the outcomes file that the added steps COULD NOT RUN on it, and why (``added_steps_could_not_run``): the cause, and per open pellet
    the kind "could not run" with its cause (``pellets``: [{segment_num, cause}]; default: every pellet open now, with ``cause``). Nothing else
    changes: no decision, no ``added_steps_run`` (the file is not done, so the steps are tried again at the video's next pass) and no raised version.
    The file keeps its modified time: the note is not a change of the algorithm's output, and a later pass must still be able to tell that the
    output is the one a stored run read (precomputed.lookup). Never raises."""
    import os
    try:
        from mousereach.pipeline.fsutil import write_json_atomic
        folder = Path(folder)
        out_path = _paths(folder, video_id)[1]
        doc = _read(out_path)
        if pellets is None:
            from mousereach.review.triage_status import triage_status
            pellets = [{"segment_num": int(n), "cause": cause} for n in sorted(triage_status(folder, video_id).unresolved)]
        doc[COULD_NOT_RUN_KEY] = {"at": datetime.now().isoformat(timespec="seconds"), "chain": CHAIN_NAME, "cause": cause,
                                  "pellets": [dict(p, kind=COULD_NOT_RUN) for p in pellets]}
        st = out_path.stat()
        write_json_atomic(out_path, doc, indent=2)
        os.utime(out_path, (st.st_atime, st.st_mtime))
    except Exception as e:
        logger.warning("%s: could not record in the outcomes file that the added steps could not run (%s)", video_id, e)


def _run_note(note: dict, chain_sha256: str, env_fingerprint: str = "") -> dict:
    """The ``added_steps_run`` record: which chain (name and hash list), in which environment (runner.env_fingerprint; left out when it is not known),
    when, and the note."""
    rec = {"chain": CHAIN_NAME, "chain_sha256": chain_sha256 or "", "ran_at": datetime.now().isoformat(timespec="seconds")}
    if env_fingerprint:
        rec["env_fingerprint"] = env_fingerprint
    return dict(rec, **note)


def write_decisions(folder, video_id: str, result: dict, archive_dir=None) -> dict:
    """Write the chain's decided pellets (``result`` of runner.run_chain) into the video's files in ``folder``. Returns ``{"n_open", "decided": [...],
    "left": [...], "kept_in"}``: one dict per open pellet with ``segment_num``, ``pellet_id`` and, decided, ``outcome`` / ``reach`` / ``outcome_by`` /
    ``reach_by``, or, left, ``reason``. Raises when a file cannot be read, kept or written. The outcomes file is the record: reapply_reaches finishes an
    interrupted write of the assignments file."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.review.triage_status import triage_status
    folder = Path(folder)
    seg_path, out_path, asg_path = _paths(folder, video_id)
    seg_doc, out_doc, asg_doc = _read(seg_path), _read(out_path), _read(asg_path)
    bounds = _bounds(seg_doc)
    open_now = {int(n) for n in triage_status(folder, video_id).unresolved}
    asked = open_recheck_segments(folder, video_id, bounds)
    by_seg: Dict[int, dict] = {}
    stray: List[dict] = []
    for pid, row in (result.get("rows") or {}).items():
        n = segment_of(pid, video_id, bounds)
        if n is None:
            stray.append({"pellet_id": pid, "reason": "the chain's pellet is not a segment of these cuts"})
        else:
            by_seg[n] = row
    segs = {int(s["segment_num"]): s for s in (out_doc.get("segments") or []) if isinstance(s, dict) and s.get("segment_num") is not None}
    decided: List[dict] = []
    left: List[dict] = []
    for n in sorted(open_now):
        row = by_seg.get(n)
        pid = "%s|%s" % (video_id, bounds[n - 1]) if 1 <= n <= len(bounds) - 1 else "%s|seg%d" % (video_id, n)
        rec = {"segment_num": n, "pellet_id": pid}
        seg = segs.get(n)
        if row is None:
            left.append(dict(rec, kind=COULD_NOT_RUN, reason="the chain gave no row for it"))
        elif row.get("state") != "freed":
            kind = kind_of(row.get("state"))
            reason = NO_READING_REASON if NO_READING in str(row.get("state") or "") else str(row.get("state") or "not decided").replace("person: ", "")
            left.append(dict(rec, kind=kind, reason=reason))
        elif row.get("outcome") not in OUTCOME_WRITTEN:
            left.append(dict(rec, kind=COULD_NOT_RUN, reason="the chain's call (%s) is not an outcome" % row.get("outcome")))
        elif seg is None:
            left.append(dict(rec, kind=COULD_NOT_RUN, reason="the outcomes file has no record of the segment"))
        elif n in asked:
            left.append(dict(rec, kind=NOT_SURE, reason="a person's question (are you sure?) on it is still open"))
        elif any(seg.get(k) for k in ("human_verified", "human_corrected", "triage_cleared")):
            left.append(dict(rec, kind=NOT_SURE, reason="a person's check is saved on the segment"))
        else:
            outcome = OUTCOME_WRITTEN[row["outcome"]]
            reach = row.get("reach") if outcome != "untouched" else None
            if not _set_reaches(json.loads(json.dumps(asg_doc)), n, outcome, reach):       # asked on a copy: nothing changes unless every part can
                left.append(dict(rec, kind=NOT_SURE, reason="reach open (the reach the chain names, %s, is not one of the segment's detected reaches)" % (reach,)))
                continue
            decided.append(dict(rec, outcome=outcome, reach=list(reach) if reach else None, outcome_by=_steps(row.get("outcome_by")),
                                reach_by=_steps(row.get("reach_by")) if reach else []))
    could_not = [x for x in left if x["kind"] == COULD_NOT_RUN]
    summary = {"n_open": len(open_now), "decided": decided, "left": left + stray, "kept_in": None, "could_not_run": could_not}
    if could_not:
        # Nothing was judged for at least one open pellet: the video is not done. No decision is written and no version raised; the causes are recorded
        # and the steps are tried again at the video's next pass.
        summary["decided"] = []
        note_could_not_run(folder, video_id, "; ".join(sorted({x["reason"] for x in could_not})),
                           [{"segment_num": x["segment_num"], "cause": x["reason"]} for x in could_not])
        return summary
    note = {"calls": result.get("calls") or {"source": "computed"}, "open_pellets": len(open_now), "decided": len(decided),
            "left_with_a_person": [{"segment_num": x.get("segment_num"), "kind": x["kind"], "reason": x["reason"]} for x in left]}
    if decided:
        summary["kept_in"] = str(_keep_copies([out_path, asg_path], seg_path, archive_dir))
    for d in decided:
        seg = segs[d["segment_num"]]
        before = {k: seg.get(k) for k in _KEPT_FIELDS if k in seg}
        seg["outcome"] = d["outcome"]
        seg["flagged_for_review"] = False
        seg.pop("flag_reason", None)
        seg["stage"] = STAGE_PREFIX + "+".join(d["outcome_by"])
        ifr = seg.get("interaction_frame")
        if d["reach"] is None or ifr is None or not (d["reach"][0] <= int(ifr) <= d["reach"][1]):
            seg["interaction_frame"] = None
        seg[STEPS_KEY] = {"outcome_decided_by": {"algorithm": OUTCOME_ALGORITHM, "steps": d["outcome_by"]},
                          "reach_decided_by": ({"algorithm": REACH_ALGORITHM, "steps": d["reach_by"]} if d["reach"] else None),
                          "reach": d["reach"], "before": before}
    out_doc[RUN_KEY] = _run_note(note, result.get("chain_sha256") or "", result.get("env_fingerprint") or "")
    out_doc.pop(COULD_NOT_RUN_KEY, None)
    asg_before = json.dumps(asg_doc, sort_keys=True)
    _stamp_versions(out_doc, asg_doc)
    write_json_atomic(out_path, out_doc, indent=2)
    if json.dumps(asg_doc, sort_keys=True) != asg_before:
        write_json_atomic(asg_path, asg_doc, indent=2)
    reapply_reaches(folder, video_id)
    return summary


def reapply_reaches(folder, video_id: str) -> int:
    """Put the added steps' reach decisions, as the outcomes file records them, on the assignments file. Returns the number of segments set. No write when the
    outcomes file carries no decision or the assignments file already agrees. Called after every pass of the assignment step (which writes the file anew
    from the outcomes file and would otherwise name its own reach, or none, for a pellet these steps decided)."""
    from mousereach.pipeline.fsutil import write_json_atomic
    folder = Path(folder)
    _seg_path, out_path, asg_path = _paths(folder, video_id)
    if not out_path.is_file() or not asg_path.is_file():
        return 0
    out_doc = _read(out_path)
    if not isinstance(out_doc.get(RUN_KEY), dict):
        return 0
    asg_doc = _read(asg_path)
    before = json.dumps(asg_doc, sort_keys=True)
    n = 0
    for seg in out_doc.get("segments") or []:
        block = seg.get(STEPS_KEY) if isinstance(seg, dict) else None
        if not isinstance(block, dict) or not str(seg.get("stage") or "").startswith(STAGE_PREFIX):
            continue
        if _set_reaches(asg_doc, int(seg["segment_num"]), seg.get("outcome"), block.get("reach")):
            n += 1
        else:
            logger.warning("%s: segment %s: the reach %s the added steps named is no longer one of its reaches; the assignment step's own call stands",
                           video_id, seg.get("segment_num"), block.get("reach"))
    if n:
        asg_doc[STEPS_KEY] = True
    _stamp_versions({}, asg_doc)            # the assignment step wrote the file anew with its own stamp; the steps' turn on this video stands
    if json.dumps(asg_doc, sort_keys=True) != before:
        write_json_atomic(asg_path, asg_doc, indent=2)
    return n

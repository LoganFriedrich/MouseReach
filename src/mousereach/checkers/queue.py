"""Which segments of the triage queue the checkers may be shown, in the queue's own order.

The queue is the set of bundle folders in the triage folder; a segment is open by the tool's ONE definition (review.triage_status), never by a
rule of this package. Read-only: nothing here writes into a bundle.

Order: the lab's work priority (watcher.work_priority, the order review windows hand videos out in), video by video; segments the hand-scored
sheet disagrees with ("bench-held") come after every other segment. Left out, each with its reason: a video a review window holds, a video
held for segmentation or waiting for re-segmentation, a segment too short to be a presentation, a segment whose cuts an earlier answer puts in
doubt, a segment an unfinished batch already carries, a segment that sat in ``max_failed_tries`` failed batches (it stays for a person).

ASCII-only text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from . import state


def open_of_video(bundle: Path) -> List[dict]:
    """One row per open segment of one queue bundle: video, dir, pellet_id (video|first frame), seg, sf, ef, reason, bench, skip."""
    from mousereach.review.triage_status import triage_status, held_for_segmentation
    from mousereach.review.triage_answers import is_bench_mismatch
    from mousereach.review import review_claims
    v, d = bundle.name, bundle
    base = dict(video=v, dir=str(d))
    try:
        st = triage_status(d, v)
        if not st.unresolved:
            return []
        with open(d / (v + "_reaches.json"), encoding="utf-8") as f:
            J = json.load(f)
        with open(d / (v + "_pellet_outcomes.json"), encoding="utf-8") as f:
            O = json.load(f)
        segs = {int(s["segment_num"]): s for s in J["segments"]}
        outs = {int(s["segment_num"]): s for s in O["segments"] if s.get("segment_num") is not None}
        held = held_for_segmentation(d, v, st)
    except Exception as ex:
        return [dict(base, pellet_id=v + "|?", seg=-1, sf=-1, ef=-1, reason="unreadable", bench=False, skip="unreadable: %s" % type(ex).__name__)]
    try:
        claimed = review_claims.holder(d) is not None
    except Exception:
        claimed = True                 # who holds it cannot be told: leave it to the person
    rows = []
    for n in sorted(st.unresolved):
        o = outs.get(n, {})
        fr = str(o.get("flag_reason") or "")
        bench = bool(is_bench_mismatch(fr))
        if bench:
            reason = "bench / hand-score disagreement"
        elif o.get("outcome") == "triaged" or o.get("flagged_for_review"):
            reason = "outcome not decided: " + (fr.split(":")[0].split(" (")[0].strip()[:60] or "no reason stored")
        else:
            reason = "outcome decided, causal reach not named"
        s = segs.get(n)
        skip = ""
        if claimed:
            skip = "a review window holds this video"
        elif held:
            skip = "video held: segmentation failed"
        elif st.seg_pending_reseg:
            skip = "video waits for re-segmentation"
        elif n in st.too_short:
            skip = "segment too short to be a presentation"
        elif n in st.reach_outside:
            skip = "an earlier answer puts the cuts in doubt"
        elif s is None:
            skip = "segment not in reaches file"
        sf, ef = (int(s["start_frame"]), int(s["end_frame"])) if s else (-1, -1)
        rows.append(dict(base, pellet_id="%s|%d" % (v, sf), seg=n, sf=sf, ef=ef, reason=reason, bench=bench, skip=skip))
    return rows


def _ordered_bundles(queue: Path) -> List[Path]:
    bundles = sorted(p for p in queue.iterdir() if p.is_dir() and not p.name.startswith("."))
    try:
        from mousereach.watcher.work_priority import order_items
        return order_items(bundles)
    except Exception:
        return bundles                 # the order cannot be read: name order, never no plan


def history(work_dir) -> Dict[str, dict]:
    """{pellet_id: {"in_flight": bool, "failed": n, "written": bool}} from this work folder's batches."""
    out: Dict[str, dict] = {}
    for b in state.batch_dirs(work_dir):
        key = state.read_json(b / "key.json", {}) or {}
        if key.get("purpose") != "production":
            continue
        st = state.state_of(b)
        for k in key.get("items", []):
            if k.get("kind") != "case":
                continue
            h = out.setdefault(k["pellet_id"], {"in_flight": False, "failed": 0, "written": False})
            if st == state.FAILED:
                h["failed"] += 1
            elif st == state.WRITTEN:
                h["written"] = True
            else:
                h["in_flight"] = True
    return out


def open_segments(queue_dir, work_dir=None, max_failed_tries: int = 2, bundles: Optional[List[Path]] = None) -> List[dict]:
    """Every open segment of the queue as rows (open_of_video), in the order they would be taken: not bench-held first, each in the queue's
    priority order. ``skip`` is "" for a segment the checkers may be shown; otherwise it says why not."""
    queue = Path(queue_dir)
    if bundles is None:
        if not queue.is_dir():
            raise FileNotFoundError("the triage queue folder %s cannot be seen" % queue)
        bundles = _ordered_bundles(queue)
    hist = history(work_dir) if work_dir else {}
    rows = []
    for b in bundles:
        for r in open_of_video(Path(b)):
            h = hist.get(r["pellet_id"])
            if not r["skip"] and h:
                if h["in_flight"]:
                    r["skip"] = "an unfinished batch carries this segment"
                elif h["written"]:
                    r["skip"] = "the checkers already had it (answered and handed over, or they did not agree)"
                elif h["failed"] >= max_failed_tries:
                    r["skip"] = "it sat in %d failed batch(es): left for a person" % h["failed"]
            rows.append(r)
    return [r for r in rows if not r["bench"]] + [r for r in rows if r["bench"]]


def takeable(rows: List[dict]) -> List[dict]:
    return [r for r in rows if not r["skip"]]


def plan_lines(rows: List[dict], batch_cases: int, max_batches: int) -> List[str]:
    take = takeable(rows)
    skips: Dict[str, int] = {}
    for r in rows:
        if r["skip"]:
            w = r["skip"].split(":")[0]
            skips[w] = skips.get(w, 0) + 1
    n_batches = -(-len(take) // batch_cases) if take else 0
    lines = ["open segments in the queue: %d (in %d video(s))" % (len(rows), len({r["video"] for r in rows})),
             "segments the checkers may be shown: %d (bench-held, taken last: %d)" % (len(take), sum(1 for r in take if r["bench"])),
             "batches that makes: %d; this run takes at most %d" % (n_batches, max_batches)]
    lines += ["left out, %-58s %d" % (w + ":", n) for w, n in sorted(skips.items(), key=lambda kv: -kv[1])]
    lines.append("first segments in order:")
    lines += ["    %-40s frames %d-%d  %s%s" % (r["video"], r["sf"], r["ef"], r["reason"], "  [bench-held]" if r["bench"] else "") for r in take[:batch_cases * max_batches][:40]]
    return lines

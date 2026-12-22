"""Hidden test pellets (controls): segments a PERSON answered, shown unmarked among the cases.

The pool is read from the folders the lab names (checkers.control_sources): every video there that has its reaches file, its video and a
person's answers (the video's review file beside it or its durable copy; ground truth beside it). An answer counts only when a person gave it:
a record whose reviewer names an algorithm or the checkers is left out, as is a control whose causal reach is not exactly one detected reach
of its segment (it cannot be scored).

Handing out: least used first (control_usage.json in the work folder), a video at most once per batch, a control never twice in a batch, never
a segment that is a case of the batch. The mix follows the pilot: 3 displaced, 3 retrieved, 2 untouched of 8, filled from what there is.

ASCII-only text.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from . import pictures, state

SHORT = {"displaced_sa": "displaced", "displaced_outside": "displaced", "retrieved": "retrieved", "untouched": "untouched"}


def by_a_person(reviewer) -> bool:
    r = str(reviewer or "").strip().lower()
    return bool(r) and not r.startswith("algo") and "checker" not in r and r not in ("auto", "pipeline", "algorithm")


def _json(p: Path) -> Optional[dict]:
    try:
        with open(p, encoding="utf-8-sig") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _folders(sources: List[str]) -> List[Path]:
    out = []
    for s in sources:
        if s.endswith("*"):
            base = Path(s.rstrip("*").rstrip("\\/"))
            out += [base] + (sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else [])
        else:
            out.append(Path(s))
    return out


def controls_of_video(folder: Path, video: str) -> List[dict]:
    """The usable person-answered segments of one video: pellet_id, video, dir, sf, outcome (retrieved / displaced / untouched), reach
    ((first, last) of the person's causal reach, None for untouched), source."""
    from mousereach.review import truth_resolver as tr
    reaches = _json(folder / (video + "_reaches.json"))
    if not reaches or not (folder / (video + ".mp4")).is_file():
        return []
    segs = reaches.get("segments") or []
    by_num = {int(s["segment_num"]): s for s in segs if s.get("segment_num") is not None}
    found: Dict[int, dict] = {}
    review = _json(folder / (video + "_causal_review.json"))
    if review is None:
        try:
            from mousereach.review.causal_review_io import durable_review_path
            p = durable_review_path(video)
            review = _json(p) if p else None
        except Exception:
            review = None
    if review:
        try:
            for sn, o in tr._seg_overrides_from_review(review, "review", current_segments=segs).items():
                if by_a_person(o.get("reviewer")):
                    found[int(sn)] = dict(outcome=o.get("outcome"), frames=[x for x in (o.get("review_reach_bounds"), o.get("pick_frames")) if x],
                                          reach_id=o.get("causal_reach_id"), source="review")
        except Exception:
            pass
    gt = _json(folder / (video + "_unified_ground_truth.json"))
    if gt:
        try:
            over, _ = tr._seg_overrides_from_gt(gt, current_segments=segs)
            for sn, o in over.items():
                if by_a_person(o.get("reviewer")):
                    seg = by_num.get(int(sn)) or {}
                    hold = tr._reach_holding_frame(seg.get("reaches") or [], o.get("interaction_frame")) if o.get("interaction_frame") is not None else None
                    found[int(sn)] = dict(outcome=o.get("outcome"), reach_id=None, source="ground truth",
                                          frames=[(int(hold["start_frame"]), int(hold["end_frame"]))] if hold else [])
        except Exception:
            pass
    out = []
    for sn, a in sorted(found.items()):
        seg = by_num.get(sn)
        if seg is None or a["outcome"] not in SHORT:
            continue
        outcome = SHORT[a["outcome"]]
        frames = [tuple(int(x) for x in f) for f in a["frames"]]
        if a.get("reach_id") is not None:
            frames += [(int(r["start_frame"]), int(r["end_frame"])) for r in seg.get("reaches") or [] if r.get("reach_id") == a["reach_id"]]
        if outcome != "untouched" and not frames:
            continue
        sf = int(seg["start_frame"])
        out.append(dict(pellet_id="%s|%d" % (video, sf), video=video, dir=str(folder), sf=sf, outcome=outcome,
                        reach=frames if outcome != "untouched" else None, source=a["source"]))
    return out


def pool(sources: List[str]) -> List[dict]:
    out = []
    for folder in _folders(sources):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*_reaches.json")):
            out += controls_of_video(folder, p.name[:-len("_reaches.json")])
    return out


def truth_reach(control: dict, meta: dict) -> Optional[str]:
    """R label of the person's reach among the pictured segment's reaches, "none" for untouched, None when the control cannot be scored (the
    reach is not one of the segment's detected reaches or starts outside the segment: the stored answer belongs to another presentation)."""
    R = [tuple(r) for r in meta["reaches"]]
    if not R:
        return None
    if control["outcome"] == "untouched":
        return "none"
    for w in control["reach"] or []:
        if tuple(w) in R and meta["sf"] <= w[0] <= meta["ef"]:
            return "R%d" % (R.index(tuple(w)) + 1)
    return None


class Controls:
    """Hands out controls least used first, pictures them on demand and drops the ones that cannot be used."""

    def __init__(self, pool_rows: List[dict], work_dir, seed: int = 0, pose_contains=()):
        rng = random.Random(seed)
        self.rows = list(pool_rows)
        rng.shuffle(self.rows)
        self.usage_path = Path(work_dir) / "control_usage.json"
        self.pose_contains = tuple(pose_contains)
        self.bad = set()

    def uses(self) -> Dict[str, int]:
        return state.read_json(self.usage_path, {}) or {}

    def take(self, n: int, not_in, out_dir: Path, prefix_of) -> List[dict]:
        """Up to ``n`` controls pictured into ``out_dir``: each ``{"control", "meta", "truth_reach", "prefix"}``. ``prefix_of(i)`` names the
        i-th control's picture files (they are renamed once the batch order is drawn)."""
        uses = self.uses()
        want = {"displaced": (3 * n + 7) // 8, "retrieved": (3 * n + 7) // 8, "untouched": n - 2 * ((3 * n + 7) // 8)}
        got: List[dict] = []

        def fill(kind: Optional[str], need: int):
            cands = sorted((c for c in self.rows if (kind is None or c["outcome"] == kind)), key=lambda c: uses.get(c["pellet_id"], 0))
            for c in cands:
                if need <= 0:
                    break
                if (c["pellet_id"] in self.bad or c["pellet_id"] in not_in or c["video"] in {g["control"]["video"] for g in got}
                        or c["video"] in {p.split("|")[0] for p in not_in}):
                    continue
                prefix = prefix_of(len(got))
                try:
                    meta = pictures.render_item(c, out_dir, prefix, self.pose_contains)
                except pictures.PictureError:
                    self.bad.add(c["pellet_id"])
                    continue
                t = truth_reach(c, meta)
                if t is None:
                    self.bad.add(c["pellet_id"])
                    for kind_ in ("_closeup.png", "_wide.png", "_pose.npz"):
                        try:
                            (out_dir / (prefix + kind_)).unlink()
                        except OSError:
                            pass
                    continue
                got.append({"control": c, "meta": meta, "truth_reach": t, "prefix": prefix})
                need -= 1

        for kind, need in want.items():
            fill(kind, max(0, need))
        if len(got) < n:                      # a kind ran short: fill with whatever there is
            fill(None, n - len(got))
        return got

    def count_used(self, pellet_ids: List[str]) -> None:
        uses = self.uses()
        for p in pellet_ids:
            uses[p] = uses.get(p, 0) + 1
        state.write_json(self.usage_path, uses)

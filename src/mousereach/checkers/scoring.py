"""The rule by which checker answers count. Pure functions: no file, no clock, no provider.

THE RULE (fixed before the first look; ported unchanged from the pilot's score_batch.py and escalate.py):
    PASS      a batch counts only if EVERY checker has EVERY control right, outcome AND causal reach (an untouched control: outcome only).
    ANSWERED  a case of a passed batch on which all checkers gave the same outcome (not "cannot tell") and the same LISTED reach
              (untouched: none).
    A failed batch gives nothing. A case of a passed batch the three did not agree on is DISPUTED and goes to two stronger checkers in a batch
    of its own with its own controls; there the same two rules hold for the two.

Shapes: a key item is a dict with item, kind ("case" / "control"), truth_outcome, truth_reach, reaches ([[first, last], ...] in R1, R2 order)
and whatever else the caller keeps on it; a checker's answers are {item: {"outcome", "causal_reach", "reason"}}.

ASCII-only text.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

OUTCOMES = ("retrieved", "displaced", "untouched")
CANNOT_TELL = "cannot tell"
STAGE_THREE = "three agreed"
STAGE_TWO = "two stronger agreed"


class MissingAnswers(Exception):
    """A checker left items without a row; ``missing`` is {checker number (1-based): [items]}."""

    def __init__(self, missing: Dict[int, List[str]]):
        super().__init__("missing answers: %s" % missing)
        self.missing = missing


def norm_outcome(x) -> str:
    x = str(x).strip().lower()
    if x.startswith("displaced"):
        return "displaced"
    return x if x in ("retrieved", "untouched") else CANNOT_TELL


def norm_reach(x, outcome: str) -> str:
    if outcome == "untouched":
        return "none"
    m = re.fullmatch(r"\s*[Rr](\d+)\s*", str(x))
    return "R%d" % int(m.group(1)) if m else str(x).strip().lower()


def reach_names(key_item: dict) -> Dict[str, List[int]]:
    return {"R%d" % (i + 1): [int(a), int(b)] for i, (a, b) in enumerate(key_item.get("reaches") or [])}


def missing_items(key_items: Sequence[dict], answers: Sequence[dict]) -> Dict[int, List[str]]:
    out = {}
    for n, a in enumerate(answers, 1):
        miss = [k["item"] for k in key_items if k["item"] not in a or not str(a[k["item"]].get("outcome") or "").strip()]
        if miss:
            out[n] = miss
    return out


def _said(key_item: dict, answers: Sequence[dict]):
    vs = []
    for a in answers:
        r = a[key_item["item"]]
        o = norm_outcome(r.get("outcome"))
        vs.append((o, norm_reach(r.get("causal_reach"), o), str(r.get("reason") or "")))
    return vs


def _right(key_item: dict, o: str, r: str) -> bool:
    return o == key_item.get("truth_outcome") and (o == "untouched" or r == key_item.get("truth_reach"))


def unanimous(key_item: dict, said) -> bool:
    """All gave one outcome (not cannot tell) and one listed reach (untouched: none)."""
    o, r = said[0][:2]
    return len({(x[0], x[1]) for x in said}) == 1 and o in OUTCOMES and (o == "untouched" or r in reach_names(key_item))


def score(key_items: Sequence[dict], answers: Sequence[dict]) -> dict:
    """``{"passed", "rows"}`` for one batch and its checkers' answers (three at the first stage, two at the second). Raises MissingAnswers when
    a checker has no row for an item: a batch is never scored on part of its answers."""
    miss = missing_items(key_items, answers)
    if miss:
        raise MissingAnswers(miss)
    rows = []
    for k in key_items:
        said = _said(k, answers)
        un = unanimous(k, said)
        o, r = said[0][:2]
        R = reach_names(k)
        row = {"item": k["item"], "kind": k["kind"], "unanimous": un, "outcome": o if un else "", "reach": r if un else "",
               "reach_start": R[r][0] if un and r in R else None, "reach_end": R[r][1] if un and r in R else None,
               "says": ["%s/%s" % (x[0], x[1]) for x in said], "why": [x[2] for x in said]}
        if k["kind"] == "control":
            row["outcome_right"] = [x[0] == k.get("truth_outcome") for x in said]
            row["right"] = [_right(k, x[0], x[1]) for x in said]
        rows.append(row)
    passed = batch_passes(rows)
    for row in rows:
        row["batch_passed"] = passed
        row["answered"] = row["kind"] == "case" and row["unanimous"] and passed
    return {"passed": passed, "rows": rows}


def batch_passes(rows: Sequence[dict]) -> bool:
    controls = [r for r in rows if r["kind"] == "control"]
    return bool(controls) and all(all(r["right"]) for r in controls)


def disputed(rows: Sequence[dict]) -> List[dict]:
    """The cases of a PASSED batch the checkers did not give one answer on. A failed batch has none: it gives nothing."""
    return [r for r in rows if r["kind"] == "case" and r["batch_passed"] and not r["unanimous"]]


def control_agreement(rows: Sequence[dict], key_items: Sequence[dict]):
    """``(unanimous controls, of which agree with the person)``: the measure the qualification gate and the drift check use."""
    by = {k["item"]: k for k in key_items}
    un = [r for r in rows if r["kind"] == "control" and r["unanimous"]]
    return len(un), sum(1 for r in un if _right(by[r["item"]], r["outcome"], r["reach"]))


def dispute_text(key_item: dict, says: Sequence[str], rng) -> str:
    """What is in dispute about an item, in neutral words, never who said what. At least two outcomes and (when the segment has them) two
    reaches are named, so the true answer of a control is never the only candidate. ``rng`` is a random.Random."""
    pairs = [s.split("/", 1) for s in says]
    oc = {o for o, _ in pairs if o in OUTCOMES}
    rc = {x for _, x in pairs if x.startswith("R")}
    if key_item["kind"] == "control":
        if key_item.get("truth_outcome"):
            oc.add(key_item["truth_outcome"])
        if str(key_item.get("truth_reach") or "").startswith("R"):
            rc.add(key_item["truth_reach"])
    R = list(reach_names(key_item))
    if len(oc) < 2:
        oc.add(rng.choice([x for x in ("displaced", "retrieved", "untouched") if x not in oc]))
    if len(rc) < 2 and len(R) > len(rc):
        near = sorted([x for x in R if x not in rc], key=lambda x: min([abs(int(x[1:]) - int(y[1:])) for y in rc] or [0]))
        rc.add(near[rng.randrange(min(2, len(near)))])
    return "candidate outcomes: %s; candidate reaches: %s" % (" or ".join(sorted(oc)), " or ".join(sorted(rc, key=lambda x: int(x[1:]))) or "none named")


def answer_rows(batch_id: str, key_items: Sequence[dict], rows: Sequence[dict], stage: str, source_items: Optional[dict] = None) -> List[dict]:
    """The rows of the answers table (one per item shown) as the checker-answers writer reads them (mousereach.checker_answers.answers):
    video, seg_start, seg_end, kind, batch, item, outcome, reach, reach_start, reach_end, batch_passed, answered, stage and ``unanimous``
    (first stage) or ``agreed`` (second stage). ``source_items``: for a second-stage batch, {item: first-stage item} kept for the record."""
    by = {k["item"]: k for k in key_items}
    out = []
    for r in rows:
        k = by[r["item"]]
        out.append({"video": k.get("video", ""), "pellet_id": k.get("pellet_id", ""), "seg_start": k.get("sf"), "seg_end": k.get("ef"),
                    "kind": r["kind"], "batch": batch_id, "item": r["item"], "first_stage_item": (source_items or {}).get(r["item"], ""),
                    "outcome": r["outcome"], "reach": r["reach"],
                    "reach_start": "" if r["reach_start"] is None else r["reach_start"], "reach_end": "" if r["reach_end"] is None else r["reach_end"],
                    "batch_passed": bool(r["batch_passed"]), "answered": bool(r["answered"]), "stage": stage,
                    "unanimous": bool(r["unanimous"]) if stage == STAGE_THREE else "", "agreed": bool(r["unanimous"]) if stage == STAGE_TWO else "",
                    "bench_held": bool(k.get("bench_held")), "queue_reason": k.get("reason", ""),
                    "says": " | ".join(r["says"]), "why": " | ".join(r["why"])})
    return out

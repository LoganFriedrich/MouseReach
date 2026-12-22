"""Read the checkers' answers table and say, for one row alone, whether it is an answer at all.

THE TABLE (``answers_all.csv``, written by the checkers' scoring script; one row per segment shown in a batch). Columns read here:
    video           the video's name
    seg_start       first frame of the segment the checkers saw
    seg_end         its end AS THE REACHES FILE STORES IT: the next cut (the frame after the segment's last one)
    kind            "case" (an open triage segment) or "control" (a hidden test pellet with a known answer)
    batch, item     the batch id and the item's number in it
    outcome         the agreed outcome in the checkers' words: retrieved / displaced / untouched; empty when they did not agree
    reach           the agreed causal reach as the batch named it (R1, R2, ...; "none" for untouched)
    reach_start, reach_end   that reach's first and last frame; empty for untouched
    batch_passed    True when every checker answered every test pellet of the batch right
    answered        True for a case of a passed batch on which the checkers agreed
    unanimous       (first stage) True when all three checkers gave the same outcome and reach
    agreed          (second stage) True when the two stronger checkers gave the same outcome and reach
    bench_held      True when the segment was open because the hand-scored sheet disagrees (written like any other answer; recorded in the block)
A ``stage`` column, when the table has one, names the stage itself ("1" / "three agreed", "2" / "two stronger agreed"); otherwise the stage is told
from which of ``unanimous`` / ``agreed`` the table carries.

A ROW IS AN ANSWER (row_refusal gives None) only when it is a case, its batch passed, the checkers of its stage agreed, the table marks it answered,
its outcome is one this pipeline writes and it names a reach exactly when the pellet was touched. Everything else is never written, whatever the
video's files say.

``--checker-answers`` takes the table itself or a folder: ``answers_all.csv`` in that folder and in each folder directly inside it (one per run).

ASCII-only text.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional

from . import STAGE_THREE, STAGE_TWO

TABLE_NAME = "answers_all.csv"
# The checkers' outcome words and what this pipeline writes for them. "displaced" is written as displaced_sa, the name the added steps write: the
# tool never needs to call displaced-outside (added_steps/apply.py: OUTCOME_WRITTEN).
OUTCOME_WRITTEN = {"untouched": "untouched", "displaced": "displaced_sa", "retrieved": "retrieved"}
REQUIRED_COLUMNS = ("video", "seg_start", "seg_end", "kind", "batch", "outcome", "reach", "reach_start", "reach_end", "batch_passed", "answered")

# Why a row or a segment is NOT WRITTEN, as short fixed words (the lot report counts by them; the full sentence is recorded beside).
WHY_CONTROL = "a control (hidden test pellet), not a case"
WHY_BATCH_FAILED = "its batch failed a test pellet"
WHY_CANNOT_TELL = "the checkers did not agree (cannot tell)"
WHY_NO_STAGE = "the table does not say how many checkers agreed"
WHY_OUTCOME = "the outcome is not one the pipeline writes"
WHY_ROW = "the row is incomplete"


def _true(x) -> bool:
    return str(x).strip().lower() == "true"


def _int(x) -> Optional[int]:
    try:
        return int(float(str(x).strip()))
    except (TypeError, ValueError):
        return None


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_of(raw: dict) -> Optional[str]:
    named = str(raw.get("stage") or "").strip().lower()
    if named in ("1", "stage1", "stage 1", STAGE_THREE):
        return STAGE_THREE
    if named in ("2", "stage2", "stage 2", STAGE_TWO):
        return STAGE_TWO
    if named:
        return None
    first, second = str(raw.get("unanimous") or "").strip(), str(raw.get("agreed") or "").strip()
    if "unanimous" in raw and (first or "agreed" not in raw) and not second:
        return STAGE_THREE
    if "agreed" in raw and (second or "unanimous" not in raw) and not first:
        return STAGE_TWO
    return None


def _row(raw: dict, path: str, sha: str) -> dict:
    stage = _stage_of(raw)
    agreed = _true(raw.get("unanimous")) if stage == STAGE_THREE else (_true(raw.get("agreed")) if stage == STAGE_TWO else False)
    return {"video": str(raw.get("video") or "").strip(), "seg_start": _int(raw.get("seg_start")), "seg_end": _int(raw.get("seg_end")),
            "kind": str(raw.get("kind") or "").strip().lower(), "batch": str(raw.get("batch") or "").strip(), "item": str(raw.get("item") or "").strip(),
            "outcome": str(raw.get("outcome") or "").strip().lower(), "reach": str(raw.get("reach") or "").strip(),
            "reach_start": _int(raw.get("reach_start")), "reach_end": _int(raw.get("reach_end")),
            "passed": _true(raw.get("batch_passed")), "answered": _true(raw.get("answered")), "agreed": agreed, "stage": stage,
            "bench_held": _true(raw.get("bench_held")), "file": path, "sha256": sha}


def tables_in(path) -> List[Path]:
    """The answers tables ``path`` names: the file itself, or ``answers_all.csv`` in the folder and in each folder directly inside it."""
    p = Path(path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise ValueError("%s is neither an answers file nor a folder" % p)
    found = [p / TABLE_NAME] if (p / TABLE_NAME).is_file() else []
    found += sorted(d / TABLE_NAME for d in p.iterdir() if d.is_dir() and (d / TABLE_NAME).is_file())
    if not found:
        raise ValueError("no %s in %s or in a folder directly inside it" % (TABLE_NAME, p))
    return found


def load(path) -> Dict:
    """``{"files": [{"path", "sha256", "rows"}], "by_video": {video: [row, ...]}}`` for an answers table or a folder of them (tables_in). Raises
    ValueError when a table cannot be read or lacks a column this writer needs: nothing is guessed from a table of another shape."""
    files, by_video = [], {}
    for p in tables_in(path):
        sha = sha256_of(p)
        try:
            with open(p, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                cols = reader.fieldnames or []
                missing = [c for c in REQUIRED_COLUMNS if c not in cols]
                if missing:
                    raise ValueError("it has no column %s" % ", ".join(missing))
                raws = list(reader)
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            raise ValueError("the answers file %s cannot be read (%s)" % (p, e))
        except ValueError as e:
            raise ValueError("the answers file %s cannot be used: %s" % (p, e))
        for raw in raws:
            row = _row(raw, str(p), sha)
            if row["video"]:
                by_video.setdefault(row["video"], []).append(row)
        files.append({"path": str(p), "sha256": sha, "rows": len(raws)})
    return {"files": files, "by_video": by_video}


def row_refusal(row: dict) -> Optional[tuple]:
    """None when this row alone is an answer; else ``(why, sentence)``: why it is never written, whatever the video's files say."""
    if row.get("kind") != "case":
        return WHY_CONTROL, "it is a control (a hidden test pellet), not an open segment of the queue"
    if not row.get("passed"):
        return WHY_BATCH_FAILED, "batch %s failed a test pellet, so it gives no answer" % (row.get("batch") or "?")
    if row.get("stage") is None:
        return WHY_NO_STAGE, "the answers file does not say at which stage (how many checkers) it was agreed"
    if not row.get("agreed") or not row.get("answered") or row.get("outcome") in ("", "cannot tell", "no answer"):
        return WHY_CANNOT_TELL, "the checkers of batch %s did not give one answer (cannot tell)" % (row.get("batch") or "?")
    if row.get("outcome") not in OUTCOME_WRITTEN:
        return WHY_OUTCOME, "the outcome \"%s\" is not one of retrieved, displaced, untouched" % row.get("outcome")
    if row.get("seg_start") is None or row.get("seg_end") is None:
        return WHY_ROW, "the row does not give the segment's frames"
    touched = row["outcome"] != "untouched"
    if touched and (row.get("reach_start") is None or row.get("reach_end") is None):
        return WHY_ROW, "a %s pellet needs a causal reach and the row names none with frames" % row["outcome"]
    if not touched and (row.get("reach_start") is not None or row.get("reach_end") is not None
                        or str(row.get("reach") or "").strip().lower() not in ("", "none")):
        return WHY_ROW, "an untouched pellet has no causal reach and the row names one (%s)" % row.get("reach")
    return None


def marker_rows(rows: List[dict]) -> List[dict]:
    """The rows as the run marker carries them (what apply.py reads; the checkers' free-text reasons stay in the table)."""
    keep = ("video", "seg_start", "seg_end", "kind", "batch", "item", "outcome", "reach", "reach_start", "reach_end", "passed", "answered",
            "agreed", "stage", "bench_held", "file", "sha256")
    return [{k: r.get(k) for k in keep} for r in rows]

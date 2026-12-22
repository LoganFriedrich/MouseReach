"""Hand a batch's answers to the checker-answers writer. The only way out of this package into a video's files, and it is not this package's.

What this module writes itself: the answers table of ONE batch, ``work_dir/answers/<batch id>/answers_all.csv``, in the columns the
checker-answers writer reads (mousereach.checker_answers.answers: video, seg_start, seg_end, kind, batch, item, outcome, reach, reach_start,
reach_end, batch_passed, answered, stage, unanimous / agreed, bench_held). Controls and unanswered cases are in the table too; the writer
refuses them by its own rules. Writing the table twice gives the same file.

Then it calls the writer when this MouseReach has it. The writer stores an answer as DECIDED BY CHECKERS (its own source, below every person's
answer), applies each row once per segment and batch, and refuses what no longer fits the video's files. This package NEVER writes a review
record (an answered review record reads as a person's answer whoever wrote it) and never writes into a queue bundle.

When this MouseReach has no checker-answers writer, or the writer has no hand-over for a scheduled run, WriterUnavailable says so in plain
words; the batch keeps its write intent and the next run hands it over again.

ASCII-only text.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import List

COLUMNS = ("video", "pellet_id", "seg_start", "seg_end", "kind", "batch", "item", "first_stage_item", "outcome", "reach", "reach_start", "reach_end",
           "batch_passed", "answered", "stage", "unanimous", "agreed", "bench_held", "queue_reason", "says", "why")
HAND_OVER = "take_back_table"          # mousereach.checker_answers.take_back_table(table_path, batch_id=...) -> dict


class WriterUnavailable(Exception):
    pass


class WriterError(Exception):
    pass


def table_path(settings, batch_id: str) -> Path:
    return settings.work / "answers" / batch_id / "answers_all.csv"


def write_table(settings, batch_id: str, rows: List[dict]) -> Path:
    from mousereach.pipeline.fsutil import write_text_atomic
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    p = table_path(settings, batch_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(p, buf.getvalue())
    return p


def write_answers(settings, batch_id: str, rows: List[dict]) -> dict:
    """Write the batch's table and hand it to the checker-answers writer. Returns what the writer said. Raises WriterUnavailable / WriterError."""
    p = write_table(settings, batch_id, rows)
    try:
        import mousereach.checker_answers as ca
        from mousereach.checker_answers import answers as ca_answers
    except ImportError:
        raise WriterUnavailable("this MouseReach has no checker-answers writer (mousereach.checker_answers); the answers of batch %s are ready in %s "
                                "and are handed over by the next run once it is installed" % (batch_id, p))
    try:
        ca_answers.load(p)                       # the writer's own reading of the table: a table it cannot read is never handed over
    except ValueError as e:
        raise WriterError("the checker-answers writer cannot read the table of batch %s: %s" % (batch_id, e))
    hook = getattr(ca, HAND_OVER, None)
    if hook is None:
        raise WriterUnavailable("the checker-answers writer of this MouseReach has no hand-over for a scheduled run (checker_answers.%s); the answers "
                                "of batch %s are ready in %s: a person takes them back with  mousereach-rerun-from-segmentation --checker-answers \"%s\""
                                % (HAND_OVER, batch_id, p, p.parent))
    try:
        return dict(hook(p, batch_id=batch_id) or {})
    except Exception as e:
        raise WriterError("the checker-answers writer failed on batch %s: %s" % (batch_id, e))

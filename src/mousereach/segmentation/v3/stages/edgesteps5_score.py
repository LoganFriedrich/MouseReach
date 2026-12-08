"""Table step of the chain (edgesteps5_score): adds the columns of its chain version to the per-segment table. Only the table functions the segmenter calls are kept; the evaluation report
this step had during development is not part of the package."""
import csv
import sys

import numpy as np

from . import edgesteps_common as S
from . import edgesteps_score as SC


def rows_of(label):
    return list(csv.DictReader(open(S.OUT / ("per_segment_%s.csv" % label), encoding="utf-8")))


def add_step_column():
    sys.argv = ["edgesteps_score.py", "--label", "v5a"]
    SC.main()
    old = {(r["video"], r["segment"]): r for r in rows_of("v3b")}
    rows = rows_of("v5a")
    keys = list(rows[0]) + ["step_completed"]
    n5 = 0
    for r in rows:
        if r["placed"] == "True":
            o = old[(r["video"], r["segment"])]
            if o["placed"] != "True":
                r["step_completed"], r["number_stage"] = "5", "5"
                n5 += 1
            else:
                r["step_completed"] = r["completed_by_step"]
        else:
            r["step_completed"] = ""
    with open(S.OUT / "per_segment_v5a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    return n5



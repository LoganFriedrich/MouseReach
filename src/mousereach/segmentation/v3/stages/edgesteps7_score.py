"""Table step of the chain (edgesteps7_score): adds the columns of its chain version to the per-segment table. Only the table functions the segmenter calls are kept; the evaluation report
this step had during development is not part of the package."""
import collections
import csv
import json
import sys

import numpy as np

from . import edgesteps_common as S
from . import edgesteps_score as SC

LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v7a"
BASE = "v6a"


def rows_of(label):
    return list(csv.DictReader(open(S.OUT / ("per_segment_%s.csv" % label), encoding="utf-8")))


def add_step_column():
    sys.argv = ["edgesteps_score.py", "--label", LABEL]
    SC.main()
    old = {(r["video"], r["segment"]): r for r in rows_of(BASE)}
    rows = rows_of(LABEL)
    keys = list(rows[0]) + (["step_completed"] if "step_completed" not in rows[0] else [])
    n6 = 0
    for r in rows:
        if r["placed"] == "True":
            o = old[(r["video"], r["segment"])]
            if o["placed"] != "True":
                r["step_completed"], r["number_stage"] = "7", "7"
                n6 += 1
            else:
                r["step_completed"] = o["step_completed"]
                r["number_stage"] = o["number_stage"]
        else:
            r["step_completed"] = ""
    with open(S.OUT / ("per_segment_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    return n6



"""Table step of the chain (edgesteps11_score): adds the columns of its chain version to the per-segment table. Only the table functions the segmenter calls are kept; the evaluation report
this step had during development is not part of the package."""
import collections
import csv
import json
import sys

import numpy as np

from . import edgesteps_common as S
from . import edgesteps_score as SC
from . import seg_report_steps as SR

LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v11a"
BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "v9a"
STEP = 11


def rows_of(label):
    return list(csv.DictReader(open(S.OUT / ("per_segment_%s.csv" % label), encoding="utf-8")))


def step9_flags():
    """(video, segment) -> True when the number check of the segment's stretch rests on a step-9 read (as edgesteps9_score)"""
    st = list(csv.DictReader(open(S.OUT / ("chain_stretches_%s.csv" % LABEL), encoding="utf-8")))
    by = {}
    for r in st:
        if r["ja"] != "" and r["jb"] != "" and int(r["jb"]) == int(r["ja"]) + 1:
            by[(r["video"], int(r["jb"]))] = r
    nums, flag = {}, {}
    for (v, k), r in by.items():
        if v not in nums:
            nums[v] = json.loads((S.OUT / "_numbers" / LABEL / (v + ".json")).read_text(encoding="utf-8"))
        n = nums[v]
        i = r["i"]
        used = False
        s = n["stretches"].get(i)
        if s is not None and s.get("step9"):
            used = True
        sub = n["sub"].get(i)
        if sub is not None and r["merged"] == "True":
            used = used or any(x.get("step9") for x in sub["subs"])
        flag[(v, k)] = used
    return flag


def add_columns():
    sys.argv = ["edgesteps_score.py", "--label", LABEL]
    SC.main()
    old = {(r["video"], r["segment"]): r for r in rows_of(BASE)}
    rows = rows_of(LABEL)
    flag = step9_flags()
    n_new = n10 = 0
    for r in rows:
        key = (r["video"], r["segment"])
        if r["placed"] == "True":
            o = old[key]
            if o["placed"] == "True":
                r["step_completed"], r["number_stage"] = o["step_completed"], o["number_stage"]
            elif r["chain_cut_k_check"].startswith("11_") or r["chain_cut_k1_check"].startswith("11_"):
                r["step_completed"], r["number_stage"] = str(STEP), str(STEP)
                n_new += 1
                n10 += 1
            else:
                r["step_completed"] = r["completed_by_step"]
                n_new += 1
        else:
            r["step_completed"] = ""
        r["number_from_step9"] = str(bool(flag.get((r["video"], int(r["segment"])), False)))
    keys = list(rows[0])
    with open(S.OUT / ("per_segment_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    return n_new, n10



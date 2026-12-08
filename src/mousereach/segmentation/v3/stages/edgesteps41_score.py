"""Table step of the chain (edgesteps41_score): adds the columns of its chain version to the per-segment table. Only the table functions the segmenter calls are kept; the evaluation report
this step had during development is not part of the package."""
import collections
import csv
import json
import sys

import numpy as np

from . import edgesteps_common as S
from . import edgesteps_score as SC
from . import seg_report_steps as SR
SR.COUNT_OVERRIDES_VERSIONS.update(["v33a", "v33b", "v33c", "v34a", "v36b", "v36c", "v36f", "v39b", "v40b", "v41a"])
SR.TAIL_COUNT_VERSIONS.add("v41a")      # v41a = the v40b chain classified with the tray-end count for segment 20      # the project's short-area answer applies to v33a and v33b only

LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v36b"
BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "v32a"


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
    n_new = 0
    newcut = new_cut_frames()
    for r in rows:
        key = (r["video"], r["segment"])
        if r["placed"] == "True":
            o = old[key]
            if o["placed"] == "True":
                r["step_completed"], r["number_stage"] = o["step_completed"], o["number_stage"]
            else:
                steps = []
                for fr, ck in ((r["chain_cut_k"], r["chain_cut_k_check"]), (r["chain_cut_k1"], r["chain_cut_k1_check"])):
                    if fr != "" and (r["video"], int(fr)) in newcut:
                        steps.append(SR.step_of_check(ck))
                st = str(max(steps)) if steps else r["completed_by_step"]
                r["step_completed"], r["number_stage"] = st, st
                n_new += 1
        else:
            r["step_completed"] = ""
        r["number_from_step9"] = str(bool(flag.get((r["video"], int(r["segment"])), False)))
    keys = list(rows[0])
    with open(S.OUT / ("per_segment_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    return n_new, 0


def new_cut_frames():
    """(video, frame) of every cut in the LABEL chain that the BASE chain does not have"""
    out = set()
    c1, c0 = S.load_chain(LABEL), S.load_chain(BASE)
    for v, c in c1.items():
        old = {q["frame"] for q in c0[v]["placed"]}
        for q in c["placed"]:
            if q["frame"] not in old:
                out.add((v, q["frame"]))
    return out



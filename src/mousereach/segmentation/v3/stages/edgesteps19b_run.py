"""edgesteps 19b: v19a with the resting rule of v17b applied to the wall right BEFORE the passage, not only inside the bracket = version v19b (base v18a).

Why: with the wall-placed reading of v19a a tray parked 0.05-0.15 cell widths right of the middle is read as n, so the n run reaches up to the passage and the bracket holds only
the passage; v17b's pause test (40+ consecutive frames within 0.15 cell widths of the middle, inside the bracket) then never sees the parking. Two v19a cuts are exactly the two
borderline cuts v17b sent to a person (<video> 27967, <video> 30595). Change: the pause test runs over [A - LOOKBACK, B] (LOOKBACK = 2 x 40 frames),
so a wall resting near the middle just before it passes goes to a person whatever the bracket's edge. Nothing else changes (reads, brackets, resolve, precondition as v19a).
Only the videos where v19a placed a cut are recomputed (a stricter test can only remove cuts); every other video keeps v18a.

Arguments (read from sys.argv by the runner): [--workers 2]
"""
import json
import os
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgesteps19_run  # noqa: F401  (patches the wall-placed reading as v19a)
from . import edgesteps17b_run as R17B
from . import edgesteps17_wall2 as W
from . import edgesteps_common as S

LOOKBACK = 2 * R17B.PAUSE_N
_base_resolve = R17B._resolve


def resolve_c(vw, A, B, margin=30):
    r = _base_resolve(vw, A, B, margin)
    if not r["accepted"]:
        return r
    lo, u, _ = vw.window(A - LOOKBACK, B)
    near = np.isfinite(u) & (np.abs(u) <= R17B.PAUSE_P * vw.pitch)
    run = best = 0
    for x in near:
        run = run + 1 if x else 0
        best = max(best, run)
    if best >= R17B.PAUSE_N:
        r.update(accepted=False, frame=None, kind="paused_on_middle",
                 reason="the wall rests within %.2f cell widths of the middle for %d consecutive frames (looked from %d frames before the bracket)" % (R17B.PAUSE_P, best, LOOKBACK))
    return r


R17B.resolve_b = resolve_c
W.resolve = resolve_c


def one(args):
    from . import edgesteps18_run as R18
    from . import edgesteps7_run as R7
    video, rec, model, cf = args
    try:
        res, rows, runs, const = R18.compute(video, rec, model, cf, "v18a")
        rp = S.OUT / "_step18_rows" / "v19b" / (video + ".json")
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(dict(rows=rows, runs=runs, const=const)), encoding="utf-8")
        if any(r.get("accepted") is True for r in rows):
            op = S.OUT / "_chain" / "v19b0" / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return video, rows
    except Exception:
        return video, traceback.format_exc()


def _init():
    R17B._below()
    R17B.resolve_b = resolve_c
    W.resolve = resolve_c


def main():
    import csv
    from . import edgesteps_numbers as EN
    from . import edgesteps7_run as R7
    a = sys.argv
    workers = min(2, int(a[a.index("--workers") + 1])) if "--workers" in a else 2
    changed = sorted(p.stem for p in (S.OUT / "_chain" / "v19a0").glob("*.json"))
    recs = {r["video"]: r for r in S.trusted()}
    sp = S.reader_split()
    cf = R7.clean_flags("v18a")
    jobs = [(v, recs[v], EN.model_name(v, sp), cf.get(v, {})) for v in changed]
    allrows = []
    with SerialExecutor(max_workers=workers, initializer=_init) as ex:
        for v, rows in ex.map(one, jobs):
            if isinstance(rows, str):
                print("ERROR", v, rows)
                continue
            allrows += rows
    from . import edgesteps18_run as R18
    with open(S.OUT / "step18_brackets_v19b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, R18.KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    # videos without a v19a cut keep v18a: their bracket rows are copied from v19a for the record
    br = [r for r in allrows if r.get("place_outcome") == "bracket"]
    print("recomputed %d videos; brackets %d, accepted %d" % (len(changed), len(br), sum(bool(r.get("accepted")) for r in br)))
    for r in br:
        if r.get("kind") in ("one passage", "paused_on_middle"):
            print(r["video"], r["A"], r["B"], r["kind"], r.get("frame"), r.get("reason", "")[:90])


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

"""edgesteps 9a: the number check of v7b with step 9 (tray_number_still.py) added where the stored reading could not read = version v9a.

Chain: exactly the stored v7b chain (copied to _chain\\v9a, nothing re-run, no cut placed or moved). Numbers: the stored v7b reads (_numbers\\v7b) are kept as they are; where a
stretch's (or a candidate-cut sub-stretch's) stored read is "cannot read", the step-9 reading is tried on that stretch with the same model that read it
(calib, test, unsplit by model_clean.pt, train by the cross-fitted fold model) and, if it gives a number, replaces the "cannot read" and is marked step9 = true.
A read the stored reading gave is never touched, so a segment v7b proved by its own reading keeps its number. Reader, thresholds and models unchanged.

Arguments (read from sys.argv by the runner): --label v9a [--base v7b] [--workers 3] [--redo]
Writes <steps folder>\\_chain\\<label>\\<video>.json (copy of the base chain) and _numbers\\<label>\\<video>.json.
"""
import json
import os
import shutil
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps_numbers as EN
from . import tray_number_still as ST


def one(args):
    video, rec, label, base, model, redo = args
    out = S.OUT / "_numbers" / label / (video + ".json")
    if out.exists() and not redo:
        return video, "skip", {}
    try:
        EC.below_normal()
        chain = json.loads((S.OUT / "_chain" / label / (video + ".json")).read_text(encoding="utf-8"))
        nums = json.loads((S.OUT / "_numbers" / base / (video + ".json")).read_text(encoding="utf-8"))
        todo = []
        for i, st in enumerate(chain["stretches"]):
            if st["clean"]:
                r = nums["stretches"].get(str(i))
                if r is not None and not r["decided"]:
                    todo.append(("stretch", str(i), None, st["a"], st["b"]))
            else:
                sub = nums["sub"].get(str(i))
                if sub:
                    for t, x in enumerate(sub["subs"]):
                        if not x["decided"]:
                            todo.append(("sub", str(i), t, x["a"], x["b"]))
        stats = dict(tried=len(todo), read=0, refused=0)
        if todo:
            rec2 = dict(rec)
            ctx = ST.Ctx(rec2)
            for kind, i, t, a, b in todo:
                r = ST.read_stretch(ctx, int(a), int(b), model)
                new = dict(n_frames=r["n_frames"], read=r["read"], margin=r["margin"], agree=r["agree"], decided=r["decided"], frames=r["frames"],
                           step9=True, step9_note=r["note"], step9_runs=[dict(start=x["start"], end=x["end"], read=x["read"], margin=x["margin"], decided=x["decided"],
                                                                                 share=x["share"]) for x in r["runs"]])
                if kind == "stretch":
                    if r["decided"]:
                        nums["stretches"][i] = new
                else:
                    if r["decided"]:
                        sub = nums["sub"][i]["subs"][t]
                        new.update(a=sub["a"], b=sub["b"])
                        nums["sub"][i]["subs"][t] = new
                stats["read" if r["decided"] else "refused"] += 1
        nums["model"] = model
        nums["base"] = base
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(nums), encoding="utf-8")
        os.replace(tmp, out)
        return video, "ok", stats
    except Exception:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return video, "error", {}


def main():
    a = sys.argv
    label = a[a.index("--label") + 1]
    base = a[a.index("--base") + 1] if "--base" in a else "v7b"
    workers = min(4, int(a[a.index("--workers") + 1])) if "--workers" in a else 3
    redo = "--redo" in a
    sp = S.reader_split()
    dst = S.OUT / "_chain" / label
    dst.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / base).glob("*.json"):
        if not (dst / p.name).exists():
            shutil.copyfile(p, dst / p.name)
    trusted = S.trusted()
    jobs = [(r["video"], r, label, base, EN.model_name(r["video"], sp), redo) for r in trusted if (dst / (r["video"] + ".json")).exists()]
    t0 = time.time()
    counts, tot = {}, dict(tried=0, read=0, refused=0)
    with SerialExecutor(max_workers=workers, initializer=EC.below_normal) as ex:
        for i, (v, st, stats) in enumerate(ex.map(one, jobs, chunksize=1)):
            counts[st] = counts.get(st, 0) + 1
            for k in tot:
                tot[k] += stats.get(k, 0)
            if (i + 1) % 20 == 0:
                print("%d/%d %.0fs %s %s" % (i + 1, len(jobs), time.time() - t0, counts, tot), flush=True)
    print("done %d videos in %.0f s: %s; stretches and sub-stretches tried %s" % (len(jobs), time.time() - t0, counts, tot))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

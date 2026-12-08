"""Runs the stages of the tray-chain segmenter on ONE video, in this process, in the order the chain was developed in.

This is the small internal runner. A stage is a module of mousereach.segmentation.v3.stages: the runner imports it (a fresh import: every module of the stages package is dropped
from the module table before and after each stage, so that a stage starts with no state of an earlier one, as if it were a command of its own), sets sys.argv to the arguments the
stage takes, calls its entry function (stage_main, or the named table function) and collects what it printed. A stage that wrote an error.txt has failed.

The stages still read their arguments from sys.argv and hand their results to the next one as tables in the call's work folder; turning each into a function with explicit arguments
and results is remaining work (see the package's __init__).
"""
import contextlib
import importlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

W = "--workers"
STAGES_PKG = __package__ + ".stages"

LOADED = set()          # names of the stage modules that ran (segment_video reads it)


class SegmenterError(RuntimeError):
    """a stage of the segmenter failed; the message names the sub-step and carries the stage's own error text"""


# ---------------------------------------------------------------------------------------------------------------- the sub-step lists of the chain
def num(label):
    return ("run", "edgesteps_numbers", ["--label", label, W, "1"])


def step9(label, base):
    return ("run", "edgesteps9_numbers", ["--label", label, "--base", base, W, "1"])


def fin16(label, base):
    return ("run", "edgesteps16_finalize", ["--label", label, "--base", base])


def score(script, label, base, func="add_columns"):
    argv = ["--label", label] + (["--base", base] if base else [])
    return ("call", script, argv, func)


def std_tail(label, base, score_script):
    return [num(label + "0"), step9(label + "1", label + "0"), fin16(label, base), score(score_script, label, base)]


def run13_tail(script, label, base, score_script, extra=()):
    return [num(label + "0"), step9(label + "1", label + "0"),
            ("run", script, ["numbers13"] + list(extra)), ("run", script, ["finalize"] + list(extra)), score(score_script, label, base)]


LINEAGE = [
    ("v3a", None, [("run", "edgesteps_run", ["--label", "v3a", W, "1"]), num("v3a"), ("call", "edgesteps_score", ["--label", "v3a"], "main")]),
    ("v3b", "v3a", [("run", "edgesteps_run", ["--label", "v3b", "--extra", "check_landed_nearest_middle", W, "1"]), num("v3b"),
                    ("call", "edgesteps_score", ["--label", "v3b", "--base", "v3a"], "main")]),
    ("v5a", "v3b", [("run", "edgesteps5_run", ["--label", "v5a", W, "1"]), num("v5a"), ("call", "edgesteps5_score", [], "add_step_column")]),
    ("v6a", "v5a", [("run", "edgesteps6_run", ["--label", "v6a", W, "1"]), num("v6a"), ("call", "edgesteps6_score", [], "add_step_column")]),
    ("v7b", "v6a", [("run", "edgesteps7_run", ["--label", "v7b", W, "1"]), num("v7b"), ("call", "edgesteps7_score", ["--label", "v7b"], "add_step_column")]),
    ("v9a", "v7b", [("run", "edgesteps9_numbers", ["--label", "v9a", W, "1"]), score("edgesteps9_score", "v9a", "v7b")]),
    ("v11a", "v9a", [("run", "edgesteps11_extract", [W, "1"]), ("run", "edgesteps11_run", []), num("v11a0"), step9("v11a1", "v11a0"),
                     ("run", "edgesteps11_finalize", []), score("edgesteps11_score", "v11a", "v9a")]),
    ("v16a", "v11a", [("run", "edgesteps16_run", ["--label", "v16a", "--base", "v11a", W, "1"])] + std_tail("v16a", "v11a", "edgesteps16_score")),
    ("v17b", "v16a", [("run", "edgesteps17b_run", ["--label", "v17b", "--base", "v16a", W, "1"])] + std_tail("v17b", "v16a", "edgesteps17_score")),
    ("v18a", "v17b", [("run", "edgesteps18_run", ["--label", "v18a", "--base", "v17b", W, "1"])] + std_tail("v18a", "v17b", "edgesteps18_score")),
    ("v19a", "v18a", [("run", "edgesteps19_run", [W, "1"])] + std_tail("v19a", "v18a", "edgesteps18_score")),
    ("v19b", "v18a", [("run", "edgesteps19b_run", [W, "1"])] + std_tail("v19b", "v18a", "edgesteps18_score")),
    ("v20a", "v19b", [("run", "edgesteps20_run", [W, "1"])] + std_tail("v20a", "v19b", "edgesteps20_score")),
    ("v21a", "v20a", [("run", "edgesteps21_run", [W, "1"])] + std_tail("v21a", "v20a", "edgesteps21_score")),
    ("v22a", "v21a", [("run", "edgesteps22_run", [W, "1"])] + std_tail("v22a", "v21a", "edgesteps22_score")),
    ("v23b", "v22a", [("run", "edgesteps23b_run", [W, "1"])] + std_tail("v23b", "v22a", "edgesteps23_score")),
    ("v30a", "v23b", [("run", "edgesteps30_numbers", ["apply"]), score("edgesteps30_score", "v30a", "v23b")]),
    ("v31a", "v30a", [("run", "edgesteps31_run", ["run"])] + run13_tail("edgesteps31_run", "v31a", "v30a", "edgesteps31_score")),
    ("v32a", "v31a", [("run", "edgesteps32_run", ["run"])] + run13_tail("edgesteps32_run", "v32a", "v31a", "edgesteps32_score")),
    ("v33a", "v32a", [("run", "edgesteps33_run", ["run"])] + run13_tail("edgesteps33_run", "v33a", "v32a", "edgesteps33_score")),
    ("v33c", "v33a", [("run", "edgesteps33c_run", ["run"])] + run13_tail("edgesteps33c_run", "v33c", "v33a", "edgesteps33_score")),
    ("v34a", "v33c", [("run", "edgesteps34_run", ["run"])] + run13_tail("edgesteps34_run", "v34a", "v33c", "edgesteps34_score")),
    ("v36f", "v34a", [("run", "edgesteps36_run", ["read"]), ("run", "edgesteps36_run", ["run", "--label", "v36f"])]
     + [num("v36f0"), step9("v36f1", "v36f0"), ("run", "edgesteps36_run", ["numbers13", "--label", "v36f"]), ("run", "edgesteps36_run", ["finalize", "--label", "v36f"]),
        score("edgesteps36_score", "v36f", "v34a")]),
    ("v40b", "v36f", [("run", "edgesteps40_run", ["run", "--label", "v40b"])]
     + [num("v40b0"), step9("v40b1", "v40b0"), ("run", "edgesteps40_run", ["numbers13", "--label", "v40b"]), ("run", "edgesteps40_run", ["finalize", "--label", "v40b"]),
        score("edgesteps40_score", "v40b", "v36f")]),
    ("v41a", "v40b", [("copy", "v40b", "v41a"), score("edgesteps41_score", "v41a", "v40b")]),
]


def prep_pose(rec):
    """the pose copy: the arrays the chain reads (BOXL, BOXR, SABL, SATL, SABR, SATR with likelihoods) of the pose file, cached as float32 in the work folder (EC.get_pose)"""
    from .stages import edgeseg_common as EC
    EC.get_pose(rec["video"], rec["pose_path"])


def step_v50(rec):
    from .stages import grid_run as GR
    from .stages import grid_v46 as V46
    GR.idle_priority()
    V46.main("v50a", "v41a")
    V46.main("v50", "v50a")


def make_learned_cuts(rec):
    """place the end cuts v50 left to a person with the end-cut models fitted on a corpus of trusted videos (the model file is read, nothing is refitted)"""
    import pickle
    from .stages import grid_end_cuts as GE
    from .stages import grid_run as GR
    from . import run_env
    GR.idle_priority()
    model_file = Path(run_env.end_models_path())
    d = pickle.loads(model_file.read_bytes())
    models, theta = d["models"], d["theta"]
    info = GE.table()
    cache = {}
    cuts = {}
    for v, di in sorted(info.items()):
        for head, need, key in ((0, di["need0"], "cut0"), (20, di["need20"], "cut20")):
            if not need or theta.get(head) is None or di[key] is not None:
                continue
            sw, why, _ = GE.infer(models, v, info, head, cache, theta[head])
            if sw is not None:
                cuts.setdefault(v, {})[str(head)] = [sw, 0, "51_learned_end_cut"]
    (GE.OUT).mkdir(parents=True, exist_ok=True)
    (GE.OUT / "learned_cuts_v51a.json").write_text(json.dumps(dict(theta={str(k): v for k, v in theta.items()}, cuts=cuts, models=str(model_file), models_commit=d.get("commit"))), encoding="utf-8")


def step_v51a(rec):
    from .stages import grid_run as GR
    from .stages import grid_v46 as V46
    GR.idle_priority()
    V46.main("v51a", "v50")


def step_v55a(rec):
    """the one-pellet re-offer of rows v51a left undecided (grid_v46.main('v55a', 'v51a'))"""
    from .stages import grid_run as GR
    from .stages import grid_v46 as V46
    GR.idle_priority()
    V46.main("v55a", "v51a")


CACHE_PASS = [
    ("py", "pose_copy", prep_pose),
    ("run", "grid_pose_cache", []),
    ("run", "late_tray_wall", [W, "1"]),
    ("run", "grid_run", [W, "1"]),
    ("run", "grid_numbers", [W, "1"]),
    ("run", "grid_revote", []),
]
GRID_STEPS = [
    ("py", "v50a_v50", step_v50),
    ("py", "learned_end_cuts", make_learned_cuts),
    ("py", "v51a", step_v51a),
    ("py", "v55a_one_pellet", step_v55a),
]


def chain_substeps():
    subs = []
    for _label, _base, ss in LINEAGE:
        subs += ss
    return subs


GROUPS = [("cache", CACHE_PASS), ("chain", None), ("grid", GRID_STEPS)]


# ---------------------------------------------------------------------------------------------------------------- running a stage
def purge():
    """drop every module of the stages package from the module table (and from the package's attributes, which `from . import x` would otherwise answer from), so that the next
    stage imports them fresh. The edge_crossing package and run_env are not touched: they hold no state of a stage."""
    pkg = sys.modules.get(STAGES_PKG)
    for name in [n for n in sys.modules if n.startswith(STAGES_PKG + ".")]:
        LOADED.add(name[len(STAGES_PKG) + 1:])
        del sys.modules[name]
        if pkg is not None and hasattr(pkg, name[len(STAGES_PKG) + 1:]):
            delattr(pkg, name[len(STAGES_PKG) + 1:])
    importlib.invalidate_caches()


def stage(name):
    """the stage module of that name, freshly imported"""
    return importlib.import_module("%s.%s" % (STAGES_PKG, name))


def _run(fn, argv0, argv):
    """call fn() with sys.argv as the stage's author gave it and stdout captured; returns (ok, stdout, error text)"""
    purge()
    old_argv = sys.argv
    sys.argv = [argv0] + list(argv)
    buf = io.StringIO()
    err, ok = "", True
    try:
        with contextlib.redirect_stdout(buf):
            try:
                fn()
            except SystemExit as e:
                if e.code not in (None, 0):
                    ok, err = False, "SystemExit %r" % (e.code,)
    except BaseException:
        ok, err = False, traceback.format_exc()
    finally:
        sys.argv = old_argv
        purge()
    return ok, buf.getvalue(), err


def do_substep(case, rec, sub):
    import shutil
    kind = sub[0]
    if kind in ("run", "call"):
        LOADED.add(sub[1])
    if kind == "run":
        return _run(lambda: stage(sub[1]).stage_main(), sub[1] + ".py", sub[2])
    if kind == "call":
        return _run(lambda: getattr(stage(sub[1]), sub[3])(), sub[1] + ".py", sub[2])
    if kind == "py":
        return _run(lambda: sub[2](rec), "run_env", [])
    if kind == "copy":
        steps = case / "steps"
        for d in ("_chain", "_numbers"):
            src, dst = steps / d / sub[1], steps / d / sub[2]
            dst.mkdir(parents=True, exist_ok=True)
            for p in src.glob("*.json"):
                shutil.copyfile(p, dst / p.name)
        return True, "", ""
    raise ValueError(kind)


def sub_name(i, sub):
    if sub[0] == "py":
        return "%03d_py_%s" % (i, sub[1])
    if sub[0] == "copy":
        return "%03d_copy_%s_%s" % (i, sub[1], sub[2])
    return "%03d_%s_%s" % (i, sub[1], "_".join(str(x) for x in sub[2])[:60].replace("\\", "").replace("/", ""))


def _error_files(case):
    out = set()
    for root, _dirs, files in os.walk(case):
        for fn in files:
            if fn.endswith("error.txt"):
                out.add(os.path.join(root, fn))
    return out


def run_all(case, rec, log=None, groups=("cache", "chain", "grid")):
    """the three groups in the order they were developed in; returns {sub-step name: seconds}. Raises SegmenterError at the first failing sub-step"""
    case = Path(case)
    secs = {}
    for gname, subs in GROUPS:
        if gname not in groups:
            continue
        subs = chain_substeps() if subs is None else subs
        t_group = time.time()
        for i, sub in enumerate(subs):
            name = "%s_%s" % (gname, sub_name(i, sub))
            before = _error_files(case)
            t0 = time.time()
            ok, out, err = do_substep(case, rec, sub)
            dt = time.time() - t0
            new_err = sorted(_error_files(case) - before)
            if new_err:
                ok = False
                err = (err + "\n" + "\n".join("%s:\n%s" % (p, open(p, encoding="utf-8").read()[-1500:]) for p in new_err[:2])).strip()
            secs[name] = round(dt, 2)
            if log:
                log("   %s %s %.0f s" % (name, "ok" if ok else "FAILED", dt))
            if not ok:
                raise SegmenterError("sub-step %s failed after %.0f s: %s" % (name, dt, err[-1500:]))
        secs["group_" + gname] = round(time.time() - t_group, 2)
    return secs

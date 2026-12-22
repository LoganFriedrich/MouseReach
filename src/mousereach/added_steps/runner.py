"""Call the frozen chain for ONE video and read what it decided.

THE CHAIN IS CALLED WHERE IT LIES. It is a folder of scripts, models and thresholds frozen by a hash list; this module holds no rule of it. The lab's settings
(section ``added_steps``) say where it is and how it is started:

    chain_dir              the folder of the frozen chain
    hash_file              its hash list ("<sha256>  <path>" per line); default: the one *.sha256 named FROZEN_*prod3* in chain_dir
    python                 the command that starts one of its scripts, as a list (the lab's core-limiting wrapper, the chain's interpreter, its flags)
    score_python           the command that starts the LAST stage, as a list: the chain's interpreter and flags with no wrapper (default: ``python``). The
                           chain's own drivers start that stage this way, because its options hold characters a .cmd wrapper reads as its own ("|")
    run_root               a LOCAL folder for run folders (default: the system's temporary folder)
    score_options          the options of the chain's last stage (the joint count), as a list of strings
    extra_hash_files       further hash lists in the same form, verified the same way before each run: the chain's inputs that lie outside its own list
                           (caches and tables it reads by fixed paths)
    video_lists            list files of the chain's own tree that name videos it knows from earlier work; the chain reads a NAMED video from the place
                           the list gives, not from the folder it is handed. For such a video the runner gives the chain a copy of each list without
                           the video (chain_launch.py), so it reads the bundle's own files like any other video; the chain's files are untouched
    cached_video_lists     lists of videos the chain ALSO holds in its own per-video cache (its working list). The cache is read by parts of the chain
                           the runner cannot redirect, so for a video named there the steps could not run (cause recorded; the video goes on)
    restore_missing_inputs a mapping {path the chain reads: permanent copy}. The chain reads a few small files by fixed paths in a folder that is not
                           permanent (a session's scratch folder). Before each run a file of the mapping that is missing is put back from its permanent
                           copy, but only when the copy's sha256 is the one a hash list of these settings records for the path the chain reads
                           (restore_missing_inputs below); a copy that does not match, or a path no hash list names, restores nothing and the steps
                           could not run, with that as the cause
    attempts               how often a run is tried when a stage fails or runs out of time (default 2: a locked file or a share hiccup passes)
    time_limit_s           the most one video may take (default 5400)
    keep_run_folder        true: keep the whole run folder (default: only its logs and result tables are kept)
    keep_run_days          how many days a run folder's logs and tables are kept under run_root (default 14; sweep_run_root)
    retry_wait_minutes     how long a video whose steps could not run waits before the watcher tries them again (default 30; read by the watcher)

WHAT A RUN DOES
    0. a file of ``restore_missing_inputs`` that is missing is put back from its permanent copy, verified by hash;
    1. every file of the hash list is hashed and compared: one difference and nothing runs (StepsUnavailable);
    2. a run folder is made under run_root; the video's files (video, pose, segments, reaches, outcomes, assignments, review) are COPIED into
       ``<run>/q/<video>/``, the form the chain reads a queue video in. The bundle itself is never given to the chain;
    3. the stages run in the frozen order (STAGES: the order of the chain's own queue drivers, one shard), each with its log in ``<run>/ep/logs``;
       a stage that ends with an error stops the run: nothing is decided for the video;
    4. the last stage's rows are read: per open pellet "freed" (outcome, reach, deciding steps) or the reason it stays with a person.

The result is returned; writing it into the video's files is apply.py's.

ASCII-only text.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_TIME_LIMIT_S = 5400.0
RUN_TAG = "one"


class StepsUnavailable(Exception):
    """The chain could not be run for this video (not set up, not verified, a stage failed, no result). Nothing was changed."""


class StageFailed(StepsUnavailable):
    """A stage of the chain ended with an error or ran out of time: the kind of failure a second attempt can pass (a locked file, the share)."""


class NotSetUp(StepsUnavailable):
    """The settings name no chain at all: the steps are not part of this machine's pipeline. Not a fault of the machinery, so the watcher does not hold
    the video for it (a lab without the chain would otherwise hold every video with an open pellet for ever)."""


class NamedInChainLists(StepsUnavailable):
    """The chain holds this video in its own per-video cache (``cached_video_lists``). A fact about the video that no later try changes, so the watcher
    does not hold the video for it: it goes on to a person as it did before these steps."""


# ------------------------------------------------------------------------------------------------------------------------------ the frozen order
# One entry per stage: (log name, how, arguments, extra environment). ``how``: "py" = the settings' python command + script; "py_table" = the same for the stage that lists the open pellets,
# which ends with an error AFTER writing its table when the video has no open pellet (an empty table has no column for its last print): its exit
# code is not asked, the table is (the next step fails when there is none, and an empty one means no open pellet); "cmd" = a .cmd of the chain through
# cmd /c (the chain's own wrapper for its picture steps); "open_pellets" / "recover" = the two small steps the chain's drivers do inline; "features_check" = the
# forest's feature table holds rows for a video that has reaches (see _features_check); "measure_columns" =
# a table with a header and no row (see _measure_columns: the one thing a run of ONE video needs that a batch of a hundred has by itself). Placeholders: {EP} the
# run's working folder, {O} its track-B output folder, {TAG}. The order is that of the chain's queue drivers (stage A, then stage B), with one shard.
_TB = {"PROD_TRACKB_OUT": "{O}", "PROD_TRACKB_EXTRACT": "{EP}\\trackb\\extract"}
STAGES = (
    ("v1_0", "py", ["extract_v1_prod.py", "1", "0", "0", "1"], {"GOAL10_GROUP": "0"}),
    ("today", "py_table", ["queue_today.py"], {}),
    ("open_pellets", "open_pellets", [], {}),
    ("ep_0", "py", ["ep_run_prod.py", "shard", "0", "1"], {}),
    ("quiet_0", "py", ["quiet_run_prod.py", "shard", "0", "1"], {}),
    ("recover", "recover", [], {}),
    ("v1_repair", "py", ["v1_repair.py"], {}),
    ("chain", "py", ["ep_chain_prod.py"], {}),
    ("footing", "py_footing", ["ep_footing_prod.py"], {}),
    ("arrival", "py", ["arrival2_prod.py"], {}),
    ("ssx_0", "py", ["ss_extract_prod.py", "0", "1"], {}),
    ("ssx3b_0", "py", ["ss_extract3b_prod.py", "0", "1"], {}),
    ("features", "py_features", ["forest/piles_features_prod.py"], {}),
    ("features_check", "features_check", [], {}),
    ("u1b", "py", ["-B", "forest/u1b_prod.py"], {}),
    ("tb_extract_0", "cmd", ["trackb\\sb_prod.cmd", "trackb\\extract_prod.py", "--shard", "0/1"], _TB),
    ("tb_pellets", "py", ["trackb/finish_prod.py", "pellets"], _TB),
    ("tb_chain", "cmd_trackb", ["trackb\\sb_prod.cmd", "trackb\\run_chain_prod.py", "{EP}\\trackb\\extract", "{EP}\\trackb\\pellets.txt", "{O}", "prod_{TAG}",
                         "--workers", "2"], _TB),
    ("tb_gone2", "py_trackb", ["trackb/prod_exec.py", "trackB_rule_gone_v2.py", "{O}\\measure.csv", "{O}\\pose.csv", "{O}\\calls_gone2.csv"], _TB),
    ("tb_gone3", "py_trackb", ["trackb/trackB_rule_gone_v3_prod.py", "{O}\\calls_gone2.csv", "{O}\\calls_gone3.csv"], _TB),
    ("tb_finish", "py", ["trackb/finish_prod.py", "calls"], _TB),
    ("ss_reach", "py", ["ss_run3b_prod.py", "reach"], _TB),
    ("ss_outcome", "py", ["ss_run3b_prod.py", "outcome"], _TB),
    ("measure_columns", "measure_columns", [], {}),
    ("ssret", "py", ["ss_ret_prod.py", "{EP}\\calls_ssret_v1.csv"], dict(_TB, PROD_MEASURE="{O}\\measure.csv,{EP}\\measure_columns.csv")),
    ("forest_calls", "py_forest", ["forest/forest_calls_prod.py", "run"], _TB),
    ("score_calls_prod", "score", ["joint_count_prod.py", "trackb\\calls_incell.csv", "--today-csv", "{EP}\\queue_today.csv", "--today-stage8"],
     dict(_TB, PROD_FOREST="calls_prod.csv")),
)


# ------------------------------------------------------------------------------------------------------------------------------ settings and verification
def _chain_dir(cfg: dict) -> Path:
    d = cfg.get("chain_dir")
    if not d:
        raise NotSetUp("the settings name no frozen chain (added_steps.chain_dir)")
    d = Path(d)
    if not d.is_dir():
        raise StepsUnavailable("the frozen chain's folder cannot be reached (%s)" % d)
    return d


def hash_file_of(cfg: dict) -> Path:
    chain = _chain_dir(cfg)
    if cfg.get("hash_file"):
        return Path(cfg["hash_file"])
    found = sorted(chain.glob("FROZEN_*prod3*.sha256"))
    if len(found) != 1:
        raise StepsUnavailable("the settings name no hash list (added_steps.hash_file) and %s holds %d candidate(s)" % (chain, len(found)))
    return found[0]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _list_entries(hf: Path) -> List[tuple]:
    """``[(sha256, path), ...]`` as a hash list names them. Raises StepsUnavailable when the list or one of its lines cannot be read."""
    try:
        lines = Path(hf).read_text(encoding="utf-8-sig").splitlines()
    except OSError as e:
        raise StepsUnavailable("the hash list %s cannot be read (%s)" % (hf, e))
    out = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        want, _, name = line.partition(" ")
        name = name.strip().lstrip("*")
        if len(want) != 64 or not name:
            raise StepsUnavailable("a line of the hash list %s cannot be read (%s)" % (Path(hf).name, line[:80]))
        out.append((want, name))
    return out


def _same_path(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def restore_missing_inputs(cfg: dict) -> List[str]:
    """Put back the files of ``restore_missing_inputs`` that are missing where the chain reads them, each from its permanent copy. Returns the paths
    restored ([] when none was missing or the settings name none).

    A file is put back only when the copy's sha256 is the one a hash list of the settings (``hash_file``, ``extra_hash_files``) records for the path the
    chain reads: the copy is hashed, copied beside the target, hashed again there and moved into place in one step. Anything else restores nothing
    and raises StepsUnavailable with the cause (the steps could not run): a path no hash list names, a copy that cannot be read, a copy whose hash is
    not the recorded one. A file that is present is left alone here; verify_chain judges it. One WARNING names what was restored."""
    wanted = cfg.get("restore_missing_inputs") or {}
    if not isinstance(wanted, dict):
        raise StepsUnavailable("the setting added_steps.restore_missing_inputs is not a mapping of a path the chain reads to its permanent copy")
    missing = [(Path(t), Path(s)) for t, s in wanted.items() if not Path(t).is_file()]
    if not missing:
        return []
    recorded = {}
    for hf in [hash_file_of(cfg)] + [Path(x) for x in cfg.get("extra_hash_files") or []]:
        for want, name in _list_entries(hf):
            recorded[_same_path(name)] = want.lower()
    restored = []
    for target, source in missing:
        want = recorded.get(_same_path(target))
        if not want:
            raise StepsUnavailable("the chain's input %s is missing and no hash list of the settings names it, so its permanent copy (%s) cannot be "
                                   "verified; nothing was restored" % (target, source))
        try:
            have = _sha256(source)
        except OSError as e:
            raise StepsUnavailable("the chain's input %s is missing and its permanent copy %s cannot be read (%s); nothing was restored" % (target, source, e))
        if have.lower() != want:
            raise StepsUnavailable("the chain's input %s is missing and its permanent copy %s does not match the hash list (the copy is not the "
                                   "frozen file); nothing was restored" % (target, source))
        tmp = target.with_name("%s.restoring_%d_%d" % (target.name, os.getpid(), time.time_ns()))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(tmp))
            if _sha256(tmp).lower() != want:
                raise OSError("the restored file does not hash to the recorded value")
            os.replace(str(tmp), str(target))
        except OSError as e:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise StepsUnavailable("the chain's input %s is missing and could not be restored from %s (%s)" % (target, source, e))
        restored.append(str(target))
    logger.warning("the frozen chain's input file(s) were missing where it reads them and were restored from the permanent copy, each verified "
                   "against the hash list: %s", "; ".join(restored))
    return restored


def _verify_list(hf: Path) -> int:
    """Hash every file a hash list names and compare. Returns how many files it names; raises StepsUnavailable naming the first that differ or are missing."""
    bad: List[str] = []
    n = 0
    for want, name in _list_entries(hf):
        n += 1
        try:
            have = _sha256(Path(name))
        except OSError:
            have = "missing"
        if have.lower() != want.lower():
            bad.append("%s (%s)" % (name, "missing" if have == "missing" else "changed"))
    if n == 0:
        raise StepsUnavailable("the hash list %s names no file" % hf)
    if bad:
        raise StepsUnavailable("%d of the %d files of the hash list %s differ from it: %s" % (len(bad), n, Path(hf).name, "; ".join(bad[:5])))
    return n


def hash_label(cfg: dict) -> str:
    """The sha256 of the chain's hash list (the label of which chain's calls are written), or "" when it cannot be read. Verifies nothing."""
    try:
        return _sha256(hash_file_of(cfg))
    except Exception:
        return ""


def verify_chain(cfg: dict) -> str:
    """Verify the chain's own hash list and every further one the settings name (``extra_hash_files``). Returns the sha256 of the chain's hash list (the
    label of what ran). Raises StepsUnavailable when a file differs or is missing: a chain that is not the frozen one, or whose inputs moved, never runs."""
    hf = hash_file_of(cfg)
    _verify_list(hf)
    for extra in cfg.get("extra_hash_files") or []:
        _verify_list(Path(extra))
    return _sha256(hf)


def _names(video_id: str, path) -> bool:
    try:
        return video_id in Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise StepsUnavailable("the chain's list %s cannot be read (%s)" % (path, e))


def cached_elsewhere(video_id: str, cfg: dict) -> Optional[str]:
    """The cached-video list that names this video (the chain would read parts of it from its own cache, not from the bundle), or None."""
    for p in cfg.get("cached_video_lists") or []:
        if _names(video_id, p):
            return str(p)
    return None


def lists_without(video_id: str, cfg: dict, dest: Path) -> dict:
    """For every list of ``video_lists`` that names the video: a copy without it, written into ``dest``. Returns ``{original: copy}`` ({} when no list
    names it: the chain is then started exactly as its own drivers start it). A .json list is a mapping keyed by video; any other list is lines, and
    every line that holds the video's name is left out."""
    out = {}
    for i, p in enumerate(cfg.get("video_lists") or []):
        if not _names(video_id, p):
            continue
        src = Path(p)
        dest.mkdir(parents=True, exist_ok=True)
        copy = dest / ("%d_%s" % (i, src.name))
        if src.suffix.lower() == ".json":
            doc = json.loads(src.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise StepsUnavailable("the chain's list %s is not a mapping by video; the video cannot be taken out of a copy of it" % src.name)
            doc.pop(video_id, None)
            copy.write_text(json.dumps(doc), encoding="utf-8")
        else:
            with open(src, encoding="utf-8", errors="replace", newline="") as f, open(copy, "w", encoding="utf-8", newline="") as g:
                for line in f:
                    if video_id not in line:
                        g.write(line)
        out[str(src)] = str(copy)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ one run
def _stage_files(folder: Path, video_id: str, dest: Path) -> None:
    """Copy the video's files into ``dest`` (the chain's queue-video form). Run markers and leftovers of a write are not the video's files."""
    from mousereach.pipeline.fsutil import files_of_video, without_run_markers
    dest.mkdir(parents=True, exist_ok=True)
    files = without_run_markers(files_of_video(folder, video_id), video_id)
    if not files:
        raise StepsUnavailable("no file of %s in %s" % (video_id, folder))
    for f in files:
        f = Path(f)
        if f.is_file() and not f.name.endswith(".tmp"):
            shutil.copy2(f, dest / f.name)


def _fill(text: str, ep: Path, tag: str) -> str:
    return text.replace("{O}", str(ep / "trackb" / "chain_out")).replace("{EP}", str(ep)).replace("{TAG}", tag)


def _through_launcher(args: List[str]) -> List[str]:
    """``args`` (interpreter flags, script, arguments) with the launcher put before the script (chain_launch.py)."""
    k = next((i for i, a in enumerate(args) if not a.startswith("-")), 0)
    return args[:k] + [str(Path(__file__).with_name("chain_launch.py"))] + args[k:]


def _command(how: str, args: List[str], cfg: dict, chain: Path, launcher: bool = False) -> List[str]:
    if how == "cmd":
        return ["cmd", "/c", args[0]] + (_through_launcher(args[1:]) if launcher else args[1:])
    if launcher:
        args = _through_launcher(args)
    py = (cfg.get("score_python") if how == "score" else None) or cfg.get("python")
    if isinstance(py, str):
        py = [py]
    if not py:
        raise StepsUnavailable("the settings name no command to start the chain's scripts (added_steps.python)")
    extra = [str(x) for x in (cfg.get("score_options") or [])] + ["--tag", RUN_TAG] if how == "score" else []
    return [str(x) for x in py] + args + extra


def _open_pellets(ep: Path) -> int:
    """The chain driver's inline step: the pellet ids of queue_today.csv, one per line, into open_pellets.txt. Returns how many."""
    p = ep / "queue_today.csv"
    if not p.is_file():
        raise StageFailed("the chain wrote no list of open pellets (queue_today.csv; log: %s)" % (ep / "logs" / "today.log"))
    with open(p, newline="", encoding="utf-8") as f:
        ids = [row["pellet_id"] for row in csv.DictReader(f) if row.get("pellet_id")]
    (ep / "open_pellets.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return len(ids)


def _recover(ep: Path) -> None:
    """The chain driver's inline step: a full-resolution file left as .tmp.npz by a failed rename is loaded (it must be whole) and renamed."""
    for p in (ep / "fullres").glob("*.tmp.npz") if (ep / "fullres").is_dir() else []:
        final = Path(str(p)[:-8] + ".npz")
        if final.exists():
            continue
        import numpy as np
        np.load(p).close()
        os.replace(p, final)


FOOTING_COLUMNS = ("pellet_id,n_bad_a,n_bad_b,step_base,cs_base,step_a,cs_a,step_b,cs_b,step_ab,cs_ab,group,step,cs,result")


def _footing_without_calls(ep: Path) -> bool:
    """True, and an empty footing table written, when the chain's footing stage failed ONLY because the bracket chain named no reach in this run.

    WHY: the footing stage re-checks each call of the bracket chain (the rows of chain.csv that carry a step) and joins its rows to that table. A batch of a
    hundred videos always has such a call; one video often has none, and the stage then ends with an error on a table without columns. In a batch that
    video adds no row to footing.csv, and the scoring step reads footing.csv only for the pellets whose call lost its footing: a table with the columns
    and no row says exactly that for this video. Any other failure of the stage stays a failure."""
    try:
        import pandas as pd
        chain = pd.read_csv(ep / "chain.csv")
    except Exception:
        return False
    if "step" not in chain.columns:
        return False
    step = chain["step"]
    if (step.notna() & (step.astype(str) != "")).any():
        return False
    (ep / "footing.csv").write_text(FOOTING_COLUMNS + "\n", encoding="utf-8")
    return True


# Tables a stage of the chain would write for a run in which it has nothing to work on, with the real columns (checked against the tables of a batch).
# A batch of a hundred videos always has something for each of these stages; one video often has not, and the stage then ends with an error on a table
# without columns. For such a video the batch's tables hold no row, so an empty table with the real header says exactly the same.
MEASURE_COLUMNS = ("ton_from_sf,toff_to_end,nfail,n_pre,bracket,ys_u,pitch_u,pitch_src,xl_u,xr_u,by_u,glow,pel_level,A_p,tray_shift_bracket_u,t_move_after_toff,"
                   "noise_tray,noise_tray90,n_blocks,n_post_frames,span_s,first_block_t,reg_shift_max_u,struct_p95_max,struct_p95_med,gain_min,gain_max,"
                   "big_area_max,big_blocks,seat_drop_rel,blk_max_any,blk_max_tray,blk_max_lip,blk_max_cellnb,blk_max_big,tracks,n_tracks,n_early_frames,"
                   "n_early_pawfree,first_pawfree_after_toff,last_paw_after_toff,early_max_any,early_max_tray,early_max_lip,early_max_active,early_obj,"
                   "corner_l_below_box_u,corner_r_below_box_u,lip_p75,lip_p10,refl_gain,cells_p10,active_p10,active_p50,pellet_id,video")
EMPTY_TABLES = {
    "tb_chain": (("measure.csv", MEASURE_COLUMNS), ("pose.csv", "pellet_id,pose_n,pose_hi_frac,pose_x,pose_y,pose_spread,pose_d_pillar"),
                 ("calls_union3.csv", "pellet_id,call")),
    "tb_gone2": (("calls_gone2.csv", "pellet_id,call,why,refusal"),),
    "tb_gone3": (("calls_gone3.csv", "pellet_id,call,why,refusal,refusal3,why3,call_v2"),),
}
FOREST_CALLS_COLUMNS = "pellet_id,video,fold,n,pmax,ta,tb,p2,margin,call,cs,ce"


def _detected_reaches(staged: Path, video_id: str) -> int:
    try:
        doc = json.loads((staged / ("%s_reach_assignments.json" % video_id)).read_text(encoding="utf-8"))
        return sum(1 for r in doc.get("reaches") or [] if isinstance(r, dict) and r.get("segment_num") is not None)
    except (OSError, ValueError):
        return -1


def _features_without_reaches(ep: Path, staged: Path, video_id: str) -> bool:
    """True, and the table of errors written (no error), when the forest's feature stage failed ONLY because the video has no detected reach: it builds a
    row per reach, and on no row at all it ends with an error on a table without columns. No row is what the batch's table holds for such a video (and
    what the check after the stage accepts); the forest then has nothing to choose (see _forest_without_reaches)."""
    if _detected_reaches(staged, video_id) != 0:
        return False
    (ep / "forest").mkdir(parents=True, exist_ok=True)
    (ep / "forest" / "features_errors.csv").write_text("video,error\n", encoding="utf-8")
    return True


def _forest_without_reaches(ep: Path, staged: Path, video_id: str) -> bool:
    """True, and empty call tables written, for a video with no detected reach whose feature stage wrote no table (see _features_without_reaches)."""
    if (ep / "forest" / "features.parquet").is_file() or _detected_reaches(staged, video_id) != 0:
        return False
    (ep / "forest" / "calls_prod.csv").write_text(FOREST_CALLS_COLUMNS + "\n", encoding="utf-8")
    (ep / "forest" / "calls_fold.csv").write_text(FOREST_CALLS_COLUMNS + ",fold_used\n", encoding="utf-8")
    return True


def _trackb_without_pellets(ep: Path, outd_tb: Path, name: str) -> bool:
    """True, and the stage's empty tables written, when the picture cut of track B holds no pellet in this run (the bracket chain named no reach to cut)."""
    lst = ep / "trackb" / "pellets.txt"
    try:
        if any(l.strip() for l in lst.read_text(encoding="utf-8").splitlines()):
            return False
    except OSError:
        return False
    outd_tb.mkdir(parents=True, exist_ok=True)
    for fname, cols in EMPTY_TABLES[name]:
        (outd_tb / fname).write_text(cols + "\n", encoding="utf-8")
    return True


POSE_COLUMNS = ("pose_x", "pose_y", "pose_spread", "pose_d_pillar")


def _trackb_pose_columns(ep: Path, log: Path) -> bool:
    """True, and the pose table given its position columns (empty for every pellet), when the track-B stage failed ONLY because that table lacks them.

    WHY: the chain's pose step writes ``pose_x, pose_y, pose_spread, pose_d_pillar`` only for a pellet whose pose point was confident; the table has the columns only when
    at least one pellet of the run had such a point, and a later step of the chain reads them for every pellet. A batch of a hundred videos always has one;
    one video with a single pellet often has none, and the step then ends with an error on the missing column. In a batch the pellet without a confident
    point has an empty value in those columns, which is what is written here: the step's reading of the pellet is the same, and no file of the chain is
    changed (the chain's stage is run again and skips what it already wrote)."""
    pose = Path(_fill("{O}", ep, RUN_TAG)) / "pose.csv"
    try:
        if not any("pose_x" in l for l in log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]):
            return False
        import pandas as pd
        table = pd.read_csv(pose)
    except Exception:
        return False
    missing = [c for c in POSE_COLUMNS if c not in table.columns]
    if not missing or "pellet_id" not in table.columns:
        return False
    for c in missing:
        table[c] = float("nan")
    table.to_csv(pose, index=False)
    return True


def _measure_columns(ep: Path) -> None:
    """A measure table with the columns ``pellet_id, stop, tracks`` and no row, given to the chain's ssret stage beside the run's own measure table (the stage
    takes a comma list and joins the tables).

    WHY: the track-B measure table has a ``stop`` column only when at least one pellet of the run was stopped early; the ssret stage reads that column for
    every pellet it checks. A batch of a hundred videos always has a stopped pellet; one video often has none, and the stage then ends with an error on the
    missing column. Joined with this table the column is there and empty for every pellet, which is what the batch's table says for a pellet that was not
    stopped: the stage's reading of each pellet is the same, and no file of the chain is changed."""
    (ep / "measure_columns.csv").write_text("pellet_id,stop,tracks\n", encoding="utf-8")


def _features_check(ep: Path, staged: Path, video_id: str) -> None:
    """The forest's feature table must hold rows for a video that has detected reaches.

    WHY: the table has one row per detected reach, and the features stage ends without an error when it wrote none. For a video with NO detected reach
    that is right -- there is no reach for the forest to choose, it says nothing, and the chain's other steps judge the pellets (in the lab's sealed
    runs every video without feature rows was such a video). For a video WITH reaches, no rows means the stage did not do its work: the pellets would
    be judged with the forest silently absent. That is a stage that failed (the run is tried again, then the steps could not run), not a judgement."""
    try:
        doc = json.loads((staged / ("%s_reach_assignments.json" % video_id)).read_text(encoding="utf-8"))
        n_reaches = sum(1 for r in doc.get("reaches") or [] if isinstance(r, dict) and r.get("segment_num") is not None)
    except (OSError, ValueError):
        n_reaches = 0
    if n_reaches == 0:
        return
    table = ep / "forest" / "features.parquet"
    try:
        import pandas as pd
        n_rows = int((pd.read_parquet(table, columns=["video"]).video == video_id).sum()) if table.is_file() else 0
    except Exception as e:
        raise StageFailed("the forest's feature table could not be read (%s)" % e)
    if n_rows == 0:
        raise StageFailed("the forest features stage wrote no row for %s although the video has %d detected reach(es) (log: %s)"
                          % (video_id, n_reaches, ep / "logs" / "features.log"))


def _run_stage(cmd: List[str], env: dict, cwd: Path, log: Path, limit_s: float) -> int:
    with open(log, "w", encoding="utf-8", errors="replace") as out:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            return proc.wait(timeout=max(1.0, limit_s))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise StageFailed("stage %s ran past the time limit and was stopped" % log.stem)


def read_rows(rows_csv: Path) -> Dict[str, dict]:
    """The chain's result table as ``{pellet_id: row}``; a freed row gains ``outcome`` (untouched / displaced / retrieved), ``reach`` ((start, end) or None),
    ``outcome_by`` / ``reach_by`` (the chain's step names that decided the outcome and named the reach, joined by "+") and ``deciding_step`` (both, in
    the words of the chain's own final table)."""
    out: Dict[str, dict] = {}
    with open(rows_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row.get("pellet_id") or ""
            if not pid:
                continue
            rec = {"pellet_id": pid, "state": row.get("state") or "", "sent_reason_today": row.get("reason_group") or ""}
            if rec["state"] == "freed":
                rc = (row.get("reach_call") or "").strip()
                rec["outcome"] = row.get("outcome_call") or ""
                rec["reach"] = tuple(int(float(x)) for x in rc.split("-")) if rc else None
                rb = (row.get("reach_by") or "").strip()
                rec["outcome_by"] = (row.get("outcome_by") or "").strip()
                rec["reach_by"] = rb
                rec["deciding_step"] = "outcome: " + rec["outcome_by"] + ("; reach: " + rb if rb else "")
            out[pid] = rec
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the chain's environment
_FINGERPRINTS: Dict[str, str] = {}


def chain_interpreter(cfg: dict) -> Optional[str]:
    """The interpreter that runs the chain's scripts: the first word of ``score_python`` (the chain's interpreter with no wrapper), else the first word
    of ``python`` whose file name starts with "python". None when the settings name none."""
    for key in ("score_python", "python"):
        cmd = cfg.get(key)
        if isinstance(cmd, str):
            cmd = [cmd]
        for word in cmd or []:
            if Path(str(word)).name.lower().startswith("python"):
                return str(word)
    return None


def _freeze(interpreter: str) -> str:
    """The interpreter's installed packages, one "name==version" per line (pip's own listing). Raises OSError / CalledProcessError / TimeoutExpired."""
    return subprocess.run([interpreter, "-I", "-m", "pip", "list", "--format=freeze", "--disable-pip-version-check"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=300, check=True, text=True).stdout


def env_fingerprint(cfg: dict, freeze=None) -> str:
    """The sha256 of the sorted "name==version" list of the packages in the chain's environment, or "" when it cannot be read. Read once per interpreter
    per process (a watcher reads it once per start) and kept.

    WHY: the hash lists say the chain's FILES are the frozen ones; they say nothing of the packages the chain's interpreter imports (torch, scikit-learn,
    numpy). Two machines, or one machine before and after an upgrade, whose fingerprints differ are not known to give the same calls. The fingerprint is
    written with each video's calls and into the node's status report, so a difference is seen. ``freeze`` is the test seam for the package listing."""
    interpreter = chain_interpreter(cfg)
    if not interpreter:
        return ""
    if interpreter in _FINGERPRINTS:
        return _FINGERPRINTS[interpreter]
    try:
        lines = sorted({l.strip().lower() for l in (freeze or _freeze)(interpreter).splitlines() if l.strip() and not l.startswith("#")})
        value = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest() if lines else ""
    except Exception as e:
        logger.warning("the package list of the chain's environment (%s) could not be read (%s); no environment fingerprint", interpreter, e)
        return ""                   # not kept: asked again at the next run
    _FINGERPRINTS[interpreter] = value
    return value


def preflight(cfg: dict) -> Optional[str]:
    """None when the chain is set up and verified on this machine (its folder, its hash lists, a command to start it), else why not. What a lot asks
    once before it sends any video."""
    try:
        _chain_dir(cfg)
        if not cfg.get("python"):
            raise StepsUnavailable("the settings name no command to start the chain's scripts (added_steps.python)")
        restore_missing_inputs(cfg)
        verify_chain(cfg)
    except StepsUnavailable as e:
        return str(e)
    return None


def run_chain(folder, video_id: str, cfg: dict, stages=STAGES) -> dict:
    """Run the frozen chain on the files of ``video_id`` in ``folder``. Returns ``{"rows": {pellet_id: row}, "chain_sha256": ..., "run_folder": ...,
    "seconds": ...}``; an empty ``rows`` means the chain found no open pellet. Raises StepsUnavailable (nothing to write) on anything else. A stage
    that fails or runs out of time is tried again in a fresh run folder (``attempts``)."""
    attempts = max(1, int(cfg.get("attempts") or 2))
    for k in range(attempts):
        try:
            return _run_once(folder, video_id, cfg, stages)
        except StageFailed as e:
            if k + 1 >= attempts:
                raise StepsUnavailable("%s; tried %d time(s)" % (e, attempts))
            logger.warning("%s: %s; trying the chain again", video_id, e)
            time.sleep(float(cfg.get("retry_wait_s") or 5))


def _run_once(folder, video_id: str, cfg: dict, stages) -> dict:
    folder = Path(folder)
    chain = _chain_dir(cfg)
    restore_missing_inputs(cfg)         # before the lists are read: one of them is among the files that can go missing
    cached = cached_elsewhere(video_id, cfg)
    if cached:
        raise NamedInChainLists("the chain holds %s in its own per-video cache (%s names it) and would read parts of it from there, not from the "
                                "bundle's own files" % (video_id, Path(cached).name))
    label = verify_chain(cfg)
    t0 = time.time()
    limit = float(cfg.get("time_limit_s") or DEFAULT_TIME_LIMIT_S)
    root = Path(cfg.get("run_root") or tempfile.gettempdir())
    run = root / ("added_steps_%s_%s" % (video_id, datetime.now().strftime("%Y%m%dT%H%M%S_%f")))
    ep, q, outd = run / "ep", run / "q", run / "out"
    for d in (ep / "logs", ep / "trackb" / "logs", outd):
        d.mkdir(parents=True, exist_ok=True)
    try:
        _stage_files(folder, video_id, q / video_id)
        (run / "videos.txt").write_text(video_id + "\n", encoding="utf-8")
        replaced = lists_without(video_id, cfg, run / "lists")
        if replaced:
            (run / "overlay.json").write_text(json.dumps({"replace": replaced}), encoding="utf-8")
        env = dict(os.environ, PROD_EP=str(ep), PROD_VIDEOS=str(run / "videos.txt"), PROD_QUEUE="1", PROD_QDIR=str(q), PROD_OUT=str(outd),
                   EXTRACT_THREADS="2")
        for k in ("PROD_FILED_LISTING", "PROD_FILED_ONLY", "PROD_QUEUE_ONLY", "PROD_PELLETS", "PROD_FOREST", "PROD_MEASURE", "ADDED_STEPS_OVERLAY"):
            env.pop(k, None)
        if replaced:
            env["ADDED_STEPS_OVERLAY"] = str(run / "overlay.json")
        n_open = None
        for name, how, args, extra in stages:
            if how == "open_pellets":
                n_open = _open_pellets(ep)
                env["PROD_PELLETS"] = str(ep / "open_pellets.txt")
                if n_open == 0:
                    return {"rows": {}, "chain_sha256": label, "env_fingerprint": env_fingerprint(cfg), "run_folder": str(run),
                            "seconds": time.time() - t0}
                continue
            if how == "recover":
                _recover(ep)
                continue
            if how == "features_check":
                _features_check(ep, q / video_id, video_id)
                continue
            if how == "measure_columns":
                _measure_columns(ep)
                continue
            stage_env = dict(env, **{k: _fill(v, ep, RUN_TAG) for k, v in extra.items()})
            if how in ("cmd_trackb", "py_trackb") and _trackb_without_pellets(ep, Path(_fill("{O}", ep, RUN_TAG)), name):
                logger.info("%s: no pellet for the track-B picture cut; stage %s has nothing to do (empty tables written)", video_id, name)
                continue
            if how == "py_forest" and _forest_without_reaches(ep, q / video_id, video_id):
                logger.info("%s: no detected reach for the forest to choose; empty call tables written", video_id)
                continue
            cmd = _command({"py_table": "py", "py_footing": "py", "py_features": "py", "py_trackb": "py", "py_forest": "py", "cmd_trackb": "cmd"}.get(how, how), [_fill(a, ep, RUN_TAG) for a in args], cfg, chain, launcher=bool(replaced))
            code = _run_stage(cmd, stage_env, chain, ep / "logs" / (name + ".log"), limit - (time.time() - t0))
            if code != 0 and how == "cmd_trackb" and _trackb_pose_columns(ep, ep / "logs" / (name + ".log")):
                logger.info("%s: the pose table of the track-B picture step lacked its position columns (no confident pose point); given empty ones, the stage is run again", video_id)
                code = _run_stage(cmd, stage_env, chain, ep / "logs" / (name + ".log"), limit - (time.time() - t0))
            if code != 0 and how == "py_footing" and _footing_without_calls(ep):
                logger.info("%s: the bracket chain named no reach; the footing stage has nothing to check (empty table written)", video_id)
                continue
            if code != 0 and how == "py_features" and _features_without_reaches(ep, q / video_id, video_id):
                logger.info("%s: no detected reach; the forest's feature stage has no row to write", video_id)
                continue
            if code != 0 and how != "py_table":
                raise StageFailed("stage %s of the chain ended with error %s (log: %s)" % (name, code, ep / "logs" / (name + ".log")))
        found = sorted(outd.glob("JOINTS_rows*.csv"))
        if len(found) != 1:
            raise StepsUnavailable("the chain's last stage left %d result table(s) in %s" % (len(found), outd))
        rows = read_rows(found[0])
        return {"rows": rows, "chain_sha256": label, "env_fingerprint": env_fingerprint(cfg), "run_folder": str(run), "seconds": time.time() - t0,
                "lists_replaced": sorted(replaced)}
    finally:
        if not cfg.get("keep_run_folder"):
            _trim(run, ep)
        sweep_run_root(cfg, every_s=SWEEP_EVERY_S)


def _trim(run: Path, ep: Path) -> None:
    """Keep the run's logs and result tables, remove the copies of the video's files and the picture stores."""
    for d in [run / "q"] + [p for p in (ep.iterdir() if ep.is_dir() else []) if p.is_dir() and p.name != "logs"]:
        shutil.rmtree(d, ignore_errors=True)


RUN_FOLDER_PREFIX = "added_steps_"
DEFAULT_KEEP_RUN_DAYS = 14
SWEEP_EVERY_S = 6 * 3600.0
_last_sweep: Dict[str, float] = {}


def sweep_run_root(cfg: dict, every_s: float = 0.0, now: Optional[float] = None) -> int:
    """Remove the run folders under ``run_root`` that are older than ``keep_run_days`` (default 14). Returns how many were removed; never raises.

    Only when the settings name a run_root (the system's temporary folder is never swept), only folders this module made (their name starts with
    "added_steps_"), judged by the folder's own modified time. ``every_s``: do nothing when this run_root was swept less than that long ago in this
    process (a run sweeps at most every SWEEP_EVERY_S; the watcher sweeps once at its start).

    WHY: every video leaves a folder of logs and result tables there, kept so a could-not-run can be looked into; nothing removed them, so the folder grew
    for as long as the watcher ran."""
    try:
        root = cfg.get("run_root")
        if not root:
            return 0
        root = Path(root)
        now = time.time() if now is None else now
        key = _same_path(root)
        if every_s and now - _last_sweep.get(key, 0.0) < every_s:
            return 0
        _last_sweep[key] = now
        days = float(cfg.get("keep_run_days") or DEFAULT_KEEP_RUN_DAYS)
        if days <= 0 or not root.is_dir():
            return 0
        removed = 0
        for d in root.iterdir():
            try:
                if d.name.startswith(RUN_FOLDER_PREFIX) and d.is_dir() and now - d.stat().st_mtime > days * 86400.0:
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 0 if d.exists() else 1
            except OSError:
                continue
        if removed:
            logger.info("added outcome / reach steps: %d run folder(s) older than %g days removed from %s", removed, days, root)
        return removed
    except Exception as e:
        logger.warning("the added steps' run folders could not be trimmed (%s)", e)
        return 0

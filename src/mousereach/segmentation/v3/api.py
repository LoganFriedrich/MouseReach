"""segment_video: the one entry point of the tray-chain segmenter."""
import json
import shutil
import tempfile
from pathlib import Path

from . import config as cfgmod
from . import result as resultmod
from . import run_env, runner
from .config import Config


def _n_frames(pose_path):
    import pandas as pd
    return len(pd.read_hdf(pose_path))


def check_fitted_files(model_dir):
    """the fitted files are there, and the installed libraries are the ones they need (a pickle of scikit-learn models loads only under the version that wrote it)"""
    model_dir = Path(model_dir)
    for name in (cfgmod.END_MODELS_FILE, cfgmod.LENGTH_RANGES_FILE, cfgmod.READER_NET_FILE):
        if not (model_dir / name).is_file():
            raise FileNotFoundError("fitted model file missing: %s" % (model_dir / name))
    meta = model_dir / cfgmod.META_FILE
    if meta.is_file():
        import importlib.metadata as md
        for fname, info in json.loads(meta.read_text(encoding="utf-8")).get("files", {}).items():
            for lib, need in info.get("needs", {}).items():
                if need and need[0].isdigit():          # an exact version; ">=" ranges are the package metadata's business
                    have = md.version(lib)
                    if have != need:
                        raise runner.SegmenterError("%s needs %s %s, installed is %s" % (fname, lib, need, have))


def segment_video(video_path, pose_path, work_dir=None, config=None):
    """Cut one tray video into pellet stretches.

    video_path  the video file (mp4); its file stem is the video id (it seeds the frame sampling of the number reader: do not rename a file between runs)
    pose_path   the pose file of that video (DeepLabCut .h5)
    work_dir    a folder for the run's scratch tables (about 14 MB, 300 files); default: a temporary folder, removed after a successful run. A reused work folder must be empty:
                stages skip outputs that exist.
    config      Config (model folder, priority, logging); default: the package's own fitted files

    Needs nothing but those two files and the fitted model files: no list of cuts, no list of videos. One call at a time per process (the stages keep their state in the process).
    Returns a SegmentResult (see result.py). Raises SegmenterError when a stage fails (the work folder is then kept) and FileNotFoundError when an input or a fitted file is missing.
    """
    cfg = config or Config()
    runner.LOADED.clear()
    video_path, pose_path = Path(video_path), Path(pose_path)
    for p in (video_path, pose_path):
        if not p.is_file():
            raise FileNotFoundError(str(p))
    model_dir = cfg.resolved_model_dir()
    check_fitted_files(model_dir)
    own_dir = work_dir is None
    case = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="segv3_"))
    case.mkdir(parents=True, exist_ok=True)
    video_id = video_path.stem
    n = _n_frames(pose_path)
    # the one-line record the stages read about their video: its name, its pose file and its length; nothing else is known
    rec = dict(video=video_id, pose_path=str(pose_path), n_frames=n, truth_cuts=None, segments_json="", algo_cuts=[], project="", cohort="", where="", truth_source="",
               both_sources=False, fold=0, corrected_by="", group="", kind="", split_set="")
    man = case / "edgeseg" / "_manifest"
    man.mkdir(parents=True, exist_ok=True)
    (man / "trusted.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (case / "steps").mkdir(exist_ok=True)
    run_env.configure(case, video_path, model_dir, cfg.priority)
    secs = runner.run_all(case, rec, log=cfg.log)
    table = case / "steps" / "grid_backbone" / ("per_segment_%s.csv" % resultmod.TABLE)
    rows = resultmod.classified_rows(table)
    keep = cfg.keep_work or not own_dir
    res = resultmod.build(rows, video_id=video_id, n_frames=n, seconds=secs, work_dir=str(case) if keep else None)
    res.modules_loaded = sorted(runner.LOADED)
    if not keep:
        shutil.rmtree(case, ignore_errors=True)
    return res

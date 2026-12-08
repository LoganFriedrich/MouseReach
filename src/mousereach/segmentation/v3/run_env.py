"""run_env: the one place where the stage modules find what is specific to the call that is running (its work folder, its video, the folder of the fitted files).

segment_video() calls configure() once per video; the stage modules only ever read. The state is process-wide: one call at a time per process.
"""
import ctypes
import json
import os
from pathlib import Path

from . import config

_S = {"case": None, "video": None, "model_dir": None, "priority": "unchanged", "frozen": None}

# What the stage modules read, while they are imported, when no call has configured the environment (the test that imports every module of the tool does that). The name has
# characters no file name may have, so a stage that ran without a configured call fails at once instead of writing into the folder it happens to be started in.
_NOT_CONFIGURED = Path("<segmenter work folder not set>")


def configure(case_dir, video_path, model_dir, priority="unchanged"):
    _S.update(case=str(case_dir), video=str(video_path), model_dir=str(model_dir), priority=priority, frozen=None)


def reset():
    """forget the call (the state a fresh process starts with)"""
    _S.update(case=None, video=None, model_dir=None, priority="unchanged", frozen=None)


def eseg_dir():
    """folder of the per-video record, the pose cache and the first tables"""
    return (Path(_S["case"]) if _S["case"] else _NOT_CONFIGURED) / "edgeseg"


def steps_dir():
    """folder of the tables the chain writes, one per step"""
    return (Path(_S["case"]) if _S["case"] else _NOT_CONFIGURED) / "steps"


def video_path():
    """the video file of the call"""
    return _S["video"]


def reader_model_name(video):
    """file name of the number-reader net for this video: the same net reads every video"""
    return config.READER_NET_FILE


def reader_model_path(name):
    return os.path.join(_S["model_dir"], name)


def end_models_path():
    return os.path.join(_S["model_dir"], config.END_MODELS_FILE)


def set_priority():
    """lower the process priority class only when the caller asked for it (Config.priority == 'idle'); Windows only"""
    if _S["priority"] != "idle":
        return
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k.SetPriorityClass.restype = ctypes.c_int
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)     # IDLE_PRIORITY_CLASS
    except Exception:
        pass


def script_commit(*names):
    """the cache stamps of a step name the version of its code; the work folder of one call is fresh, so a constant names the code version"""
    return ["%s@v57a" % n for n in names]


def frozen_ranges():
    """usual stretch length range per chain version (a statistic of the corpus the chain was built on, frozen so that a run does not depend on which videos are run)"""
    if _S["frozen"] is None:
        d = json.loads(Path(_S["model_dir"], config.LENGTH_RANGES_FILE).read_text(encoding="utf-8"))
        if "v51a" in d:
            d.setdefault("v55a", d["v51a"])
        _S["frozen"] = d
    return _S["frozen"]

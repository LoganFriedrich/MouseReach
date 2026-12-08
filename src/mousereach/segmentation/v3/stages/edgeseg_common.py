"""edgeseg: shared helpers (paths, manifests, pose cache, scoring, priority). No analysis here."""
from .. import run_env
import ctypes
import json
import os
from pathlib import Path

import numpy as np


OUT = run_env.eseg_dir()
CACHE = OUT / "_cache"


def below_normal():
    run_env.set_priority()


def load_trusted():
    return [json.loads(l) for l in open(OUT / "_manifest" / "trusted.jsonl", encoding="utf-8")]


def get_pose(video, pose_path, use_cache=True):
    """The needed pose arrays of one video; trusted videos are cached locally as float32 (rebuildable)."""
    from ..edge_crossing.signals import load_pose_arrays
    f = CACHE / (video + ".npz")
    if use_cache and f.exists():
        z = np.load(f)
        return {tuple(k.split("|")): z[k].astype(float) for k in z.files}
    p = load_pose_arrays(pose_path)
    if use_cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = CACHE / (video + ".tmp.npz")
        np.savez_compressed(tmp, **{"|".join(k): v.astype(np.float32) for k, v in p.items()})
        os.replace(tmp, f)
    return p

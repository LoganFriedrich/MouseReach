"""late-tray study: wall trace -> unwrapped tray position -> rests, movement episodes, and a description of the tray change around each person's cut.
Measurement and description only (no check, no rule for the segmenter).

Units: cell widths (the lattice pitch of the video), position of the wall nearest the slit middle, positive right of the middle, the tray slides LEFT, so
the tray's advance is -dX. X is the wrapped trace unwrapped by continuity (per video).

Parameters (fixed here, before the classes were looked at beyond the first ten videos):
  DESPIKE      a single sample off its neighbours by more than 0.15 cell, neighbours agreeing within 0.10, is a tracker slip and dropped
  REST_RANGE   a rest = a run of seen samples whose range is at most 0.10 cell, lasting at least REST_MIN frames (60), unseen stretches inside it up to 120 frames if the
               positions agree within 0.06
  FULL         an advance of at least 0.8 cell counts as one full cell (clean advances measure 0.9-1.1)
  PASSED       the cut wall counts as passed when it rests at least 0.2 cell left of the middle
  REVERSAL     a rightward excursion of at least 0.35 cell is a push back (the arrival bounce of a clean advance is 0.15-0.30)
"""
from .. import run_env
import numpy as np


# ---------------------------------------------------------------------------------------------------------------------------------
# cache stamps: every cache file carries the development code commit of the script (and of the tracker code) that made it and the path, date and size of each input it read;
# a cache is reused only when all of these still match (and never when the script has uncommitted changes)
# ---------------------------------------------------------------------------------------------------------------------------------
import os


def script_commit(*names):
    return run_env.script_commit(*names)


def mean3(x):
    """x[..., 0:3] uint8 -> float32 grey, identical to x.astype(np.float32).mean(axis=2): the sum of three uint8 is an exact integer in float32 (at most 765), numpy divides the float32
    sum by 3 in float32; here the same integer sum is made in uint16 (faster) and divided in float32 the same way. Checked bit for bit by tools\\speed\\check_mean3.py."""
    s = x[..., 0].astype(np.uint16)
    s += x[..., 1]
    s += x[..., 2]
    return s.astype(np.float32) / np.float32(3)


def input_stamp(paths):
    """['<path>|<mtime seconds>|<size>'] for each input file"""
    return ["%s|%d|%d" % (p, int(os.path.getmtime(p)), os.path.getsize(p)) for p in paths]


def stamp_matches(npz, commits, inputs, params):
    """True when the cache file carries exactly this stamp"""
    try:
        z = np.load(npz, allow_pickle=False)
        return (list(z["stamp_commits"]) == list(commits) and list(z["stamp_inputs"]) == list(inputs) and str(z["stamp_params"]) == params
                and not any(c.endswith("@uncommitted") for c in commits))
    except Exception:
        return False

"""Tray number as a reality check on a segmenter's cuts (development only, read-only on lab data).

For each video and each set of 21 cuts (the trusted cuts, the earlier segmenter's stored
original cuts, the edge-crossing chain's delivered cuts v1 and v2f), read the tray number inside
each of the 20 segments with the existing reader (tray_number_*.py, thresholds unchanged: margin 8,
60 percent of frames agree, at least 3 frames) and compare it with the segment's own number.

Two frame choices:
  orig  the reader's sampler: frames at least 150 from both cuts (same random jitter as
        tray_number_extract.py, so the trusted/orig reads reproduce the reader's own tables)
  new   the margin scales with the segment: min(150, max(30, 0.2 x length)); a segment of 750
        frames or more gets exactly the orig frames, a shorter one its own draw.

Model per video: calib and test videos are read by model_clean.pt (never trained on them);
train videos by the two-fold cross-fitted model that did not see them (model_fold<i % 2>.pt, i the
video's place in the sorted train list, as in tray_number_eval.py).

Nothing is written outside the results folder <folder>. No held-out
video is opened (only the reader's videos). No segmenter is run.

usage:
  tray_number_reality_check.py read <workers>     per video: frames, strips, per-cell probabilities
                                                  (_per_video\\<video>.npz; resumable, low priority)
  tray_number_reality_check.py score              tables + summary.txt
  tray_number_reality_check.py sheets             picture sheets of the contradictions to look at
"""
from .. import run_env
import collections
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

from . import tray_number_common as C

TM, TA, MIN_FRAMES = 8.0, 0.6, 3            # the reader's thresholds, unchanged
N_PER = 6
NEW_FLOOR, NEW_FRAC, LONG = 30, 0.2, 750
N_CELLS = 7
LOG21 = float(np.log(21.0))


def low_priority():
    run_env.set_priority()


_NETS = {}


def net_of(name):
    import torch
    from . import tray_number_train as T
    if name not in _NETS:
        n = T.Net()
        n.load_state_dict(torch.load(run_env.reader_model_path(name), map_location="cpu"))
        n.eval()
        _NETS[name] = n
    return _NETS[name]


# ------------------------------------------------------------------------------------------------
# scoring
# ------------------------------------------------------------------------------------------------

def label_table():
    from . import tray_number_train as T
    lab = np.full((20, N_CELLS), -1)
    for n in range(1, 21):
        for j in range(N_CELLS):
            lab[n - 1, j] = T.label(n, j)
    return lab


def evidence(lp, lab):
    ev = np.zeros((lp.shape[0], 20), np.float32)
    for n in range(20):
        for j in range(N_CELLS):
            if lab[n, j] >= 0:
                ev[:, n] += lp[:, j, lab[n, j]] + LOG21
    return ev


def read_segment(ev_rows):
    if len(ev_rows) == 0:
        return dict(n_frames=0, read=0, margin=0.0, agree=0.0, decided=False)
    S = ev_rows.mean(0)
    o = np.argsort(-S)
    agree = float((ev_rows.argmax(1) == o[0]).mean())
    margin = float(S[o[0]] - S[o[1]])
    dec = len(ev_rows) >= MIN_FRAMES and margin >= TM and agree >= TA
    return dict(n_frames=len(ev_rows), read=int(o[0]) + 1, margin=margin, agree=agree, decided=bool(dec))


# ------------------------------------------------------------------------------------------------
# picture sheets
# ------------------------------------------------------------------------------------------------


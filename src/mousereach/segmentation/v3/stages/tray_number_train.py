"""Step 2b: train the per-cell number classifier from scratch on the self-labelled strips (CPU),
and write per-cell class probabilities for every strip of every video.

A strip shows the scoring area in front of the slit (cell 0) and its right-hand neighbours
(cells 1..6). In segment k, cell j shows number k+j; k+j == 21 is the tray end (class 0);
beyond that the picture is the neighbouring tray or the bench and is not used.

Split by video, fixed seed: train / calib (thresholds are chosen here) / test (looked at once).

usage: tray_number_train.py <epochs> <threads> [first|clean] [transform]
   transform: raw (default) or a name from tray_number_transforms.py; output files carry it in the tag
   clean: drop train segments listed in <steps folder>\\train_label_drops.csv (written by
          tray_number_eval.py from a first model) before training.
"""
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from . import tray_number_common as C

N_CELLS = 7
PITCH = 1.16                                  # cell pitch in ruler units, measured on the sheets
CELL_W = 62
X0 = -C.X_LO * C.PX_PER_RULER                 # strip x of the middle of cell 0


def cell_x(j):
    return int(round(X0 + j * PITCH * C.PX_PER_RULER - CELL_W / 2))


def cells_of(strips, dx=0):
    """(n, H, W) uint8 -> (n, N_CELLS, H, CELL_W) float32, each cell standardised."""
    out = np.zeros((len(strips), N_CELLS, C.CROP_H, CELL_W), np.float32)
    for j in range(N_CELLS):
        a = cell_x(j) + dx
        a = max(0, min(strips.shape[2] - CELL_W, a))
        out[:, j] = strips[:, :, a:a + CELL_W]
    m = out.mean(axis=(2, 3), keepdims=True)
    s = out.std(axis=(2, 3), keepdims=True) + 4.0
    return (out - m) / s


def label(k, j):
    d = k + j
    return d if d <= 20 else (0 if d == 21 else -1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.f = nn.Sequential(blk(1, 24), nn.MaxPool2d(2), blk(24, 48), nn.MaxPool2d(2),
                               blk(48, 96), nn.MaxPool2d(2), blk(96, 128))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * 2, 21))

    def forward(self, x):
        x = self.f(x)
        x = torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)
        return self.head(x)



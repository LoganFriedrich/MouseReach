"""Step 13: the reader also uses the cells LEFT of the slit (upper row) and the second row below (development only; read-only on lab data).

New file. The shared modules (tray_number_common, tray_number_train, tray_number_reality_check, tray_number_still) are imported and not changed: the model, the per-cell
network, the thresholds (margin 8, 60 percent of the frames agree, at least 3 frames) and the 7 original cells are exactly as before.

What is new
  * a WIDE crop: the same warp as the reader's (SABL to SABR horizontal, 48 px per ruler) with its origin moved left by a whole number of rulers (5 x 48 = 240 px), so the
    7 original cells are taken from exactly the same source pixels as before (reproduced exactly by the checkpoint in tray_number_step13_check.py), and with more rows below,
    so that the second row is inside it;
  * left cells: the upper-row cells j = -1, -2, ... (j counted from the cell in front of the slit, same pitch and cell box as the trained cells);
  * second-row cells: the other side of the tray, upside down. By eye on trusted videos with readable digits in both rows (on every tray colour seen) the cell below the upper cell j shows the number 21 - (n + j) when the cell in front of the slit shows n; each lower cell box is cut at the column of the
    upper cell j and rotated by 180 degrees before the per-cell model;
  * an ADDED cell is used only if its whole box (and the 2 px the cubic warp reaches beyond it) lies inside the frame, on every frame (the reader's own 7 cells are always used, as
    before); for a hypothesis whose expected number for a cell does not exist (n + j < 1 for a left cell, 21 - (n + j) < 1 for a second-row cell) the cell is skipped for that hypothesis,
    as the original reader skips cells beyond the tray end, so hypotheses near 1 and near 20 sum fewer cells;
  * the evidence of hypothesis n is the sum over the used cells of log(21 x p(cell shows the number the hypothesis expects)), as before, averaged over the frames.
All constants of the extension are set in the block below, before any trusted segment of the videos was scored.
"""
import os

import cv2
import numpy as np

from . import tray_number_common as TC
from . import tray_number_train as T

# ---- constants of the extension (fixed in the commit that precedes the gate run; see pilot_train in the step13 folder for how they were chosen) --------------------------
PPR = TC.PX_PER_RULER                    # 48
SHIFT_RULER = 5                          # whole rulers the wide strip reaches further left than the reader's strip
SHIFT = SHIFT_RULER * PPR                # 240 px
X_LO_W = TC.X_LO - SHIFT_RULER           # -5.8
Y_HI_W = 2.4                             # wide strip reaches this far below the bottom edge of the scoring area (ruler)
W_W = int(round((TC.X_HI - X_LO_W) * PPR))
H_W = int(round((Y_HI_W - TC.Y_LO) * PPR))
CELL_H = TC.CROP_H                       # 55
CELL_W = T.CELL_W                        # 62
LOG21 = float(np.log(21.0))

# positions of the added cells, from the pilot on 50 train videos (pilot_train/pilot_summary.txt): the grid of the trained cells (dx 0) for both groups; the box of a
# second-row cell starts 52 px (1.08 ruler) below the top of the upper-row box (best accuracy and mean log probability of the expected class over the dy grid 40..100; at
# 52 the whole box is inside the frame in 82 percent of the frames).
LEFT_DX = 0
LOWER_DX = 0
LOWER_DY_PX = 52
# cells used (j counted from the cell in front of the slit), chosen on 50 train videos only (pilot_train\pilot_sets.txt: of the sets tried, the one that refuses the fewest
# segments; no set produced a new wrong read there):
#   left cells j = -1 and -3. j = -2 is never used: the bright square fixed to the box covers it (arg max right in 5 percent of the frames, mean log p of the expected class -3.3).
#   j = -4 is never wholly inside the frame (0 of 1,952 pilot frames), so it can not be used.
#   second-row cells j = 0..4 (accuracy 0.85 to 0.92); j = -3..-1 (0.76 to 0.83) and j = 5, 6 (0.75, 0.59) are left out.
LEFT_J = (-3, -1)
LOWER_J = (0, 1, 2, 3, 4)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def wide_warp(img, g):
    """(gray uint8 (H_W, W_W), valid bool (H_W, W_W)). The reader's warp with the origin moved SHIFT px to the left and more rows below. valid: every source pixel the cubic
    interpolation needs lies inside the frame."""
    bl, br = g["SABL"], g["SABR"]
    v = br - bl
    ruler = float(np.linalg.norm(v))
    ux = v / ruler
    uy = np.array([-ux[1], ux[0]], np.float32)
    c = (bl + br) / 2
    s = ruler / PPR
    o = c + ux * s * X_LO_W * PPR + uy * s * TC.Y_LO * PPR
    M = np.array([[ux[0] * s, uy[0] * s, o[0]], [ux[1] * s, uy[1] * s, o[1]]], np.float32)
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    w = cv2.warpAffine(gray, M, (W_W, H_W), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(gray.shape, 255, np.uint8)
    m = cv2.warpAffine(ones, M, (W_W, H_W), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.erode((m == 255).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return w, valid


def cell_x_wide(j, dx=0):
    """left edge (px) of the 62 px wide box of the cell j (counted from the cell in front of the slit) in the wide strip"""
    return T.cell_x(j) + SHIFT + dx


def cell_box(row, j, dy=0.0, dx=0):
    """(x0, y0, x1, y1) of a cell box in the wide strip. row 'U' = upper row, 'L' = second row (lower cell under the upper cell j; dy = start of its box below the top of the
    upper box, px)"""
    x0 = cell_x_wide(j, dx)
    y0 = 0 if row == "U" else int(round(dy))
    return x0, y0, x0 + CELL_W, y0 + CELL_H


def cut_cells(w, valid, specs):
    """specs: list of (row, j, dx, dy). -> cells float32 (n, CELL_H, CELL_W), standardised as T.cells_of does, and ok bool (n,) (box wholly inside the frame)."""
    cells = np.zeros((len(specs), CELL_H, CELL_W), np.float32)
    ok = np.zeros(len(specs), bool)
    for i, (row, j, dx, dy) in enumerate(specs):
        x0, y0, x1, y1 = cell_box(row, j, dy, dx)
        if x0 < 0 or x1 > W_W or y0 < 0 or y1 > H_W:
            continue
        if not valid[y0:y1, x0:x1].all():
            continue
        c = w[y0:y1, x0:x1].astype(np.float32)
        if row == "L":
            c = c[::-1, ::-1]
        cells[i] = (c - c.mean()) / (c.std() + 4.0)
        ok[i] = True
    return cells, ok


def log_probs_cells(net, cells):
    """(n, CELL_H, CELL_W) -> (n, 21) log-probabilities"""
    import torch
    if len(cells) == 0:
        return np.zeros((0, 21), np.float32)
    with torch.no_grad():
        x = torch.from_numpy(cells.reshape(-1, 1, CELL_H, CELL_W))
        return torch.log_softmax(net(x), 1).numpy().astype(np.float32)


# ---- labels ----------------------------------------------------------------------------------------------------------------------------------------------------------
def label_upper(n, j):
    """class the upper cell j shows when the cell in front of the slit shows n: numbers 1..20, 21 = the tray end (class 0, trained); anything else unused (-1). For j >= 0 this is
    exactly the reader's own table; for j < 0 only n + j >= 1."""
    d = n + j
    if 1 <= d <= 20:
        return d
    if d == 21 and j >= 0:
        return 0
    return -1


def label_lower(n, j):
    """class the second-row cell under the upper cell j shows: 21 - (n + j) when that is 1..20, else unused"""
    v = 21 - (n + j)
    return v if 1 <= v <= 20 else -1


def label_tables(specs_rows_j):
    """specs_rows_j: list of (row, j). -> int array (20, n_specs) with the class each hypothesis n = 1..20 expects (-1 unused)"""
    lab = np.full((20, len(specs_rows_j)), -1, int)
    for n in range(1, 21):
        for i, (row, j) in enumerate(specs_rows_j):
            lab[n - 1, i] = label_upper(n, j) if row == "U" else label_lower(n, j)
    return lab


def evidence_ext(lp, ok, lab):
    """lp (F, S, 21) log-probabilities, ok (F, S) cell usable on that frame, lab (20, S). -> ev (F, 20): sum over the usable cells whose expected label is defined of
    lp[label] + log 21"""
    F, S, _ = lp.shape
    ev = np.zeros((F, 20), np.float32)
    for n in range(20):
        for i in range(S):
            l = lab[n, i]
            if l >= 0:
                ev[:, n] += np.where(ok[:, i], lp[:, i, l] + LOG21, 0.0)
    return ev

"""Tray number reader, readability test (development only, read-only on lab data).

Shared pieces: the trusted video list with its cuts, the pose loader, the choice of sample frames
well inside a segment, and the scale-normalised crop around the scoring area in front of the slit.

Nothing here writes outside the work folder.
"""
import json
import os

import cv2
import numpy as np
import pandas as pd

MARGIN = 150          # frames a sample must keep from either cut
from ..apparatus import CROP_H, CROP_W, PARTS, PX_PER_RULER, X_HI, X_LO, Y_HI, Y_LO  # noqa: F401  (the crop of the number reader: see apparatus.py)


def load_pose(path):
    df = pd.read_hdf(path)
    df.columns = ["_".join(str(c) for c in col[1:]) for col in df.columns]
    keep = [p + s for p in PARTS for s in ("_x", "_y", "_likelihood")]
    return df[keep].astype(np.float32)


def frame_geometry(df, f, half=2):
    """Median corner positions over frames f-half..f+half. Returns dict or None when not usable."""
    a, b = max(0, f - half), min(len(df), f + half + 1)
    w = df.iloc[a:b]
    g = {}
    for p in ("SABL", "SABR", "SATL", "SATR"):
        g[p] = np.array([w[p + "_x"].median(), w[p + "_y"].median()], np.float32)
        g[p + "_lik"] = float(w[p + "_likelihood"].min())
        g[p + "_move"] = float(w[p + "_x"].max() - w[p + "_x"].min())
    return g


def usable(g, mid_x):
    """Corners confident, tray at rest, rectangle sane and in front of the slit."""
    if min(g[p + "_lik"] for p in ("SABL", "SABR", "SATL", "SATR")) < 0.9:
        return False
    if max(g[p + "_move"] for p in ("SABL", "SABR", "SATL", "SATR")) > 1.5:
        return False
    ruler = float(np.linalg.norm(g["SABR"] - g["SABL"]))
    top = float(np.linalg.norm(g["SATR"] - g["SATL"]))
    if not (22 < ruler < 50) or abs(top - ruler) > 0.25 * ruler:
        return False
    centre = (g["SABL"][0] + g["SABR"][0]) / 2
    return abs(centre - mid_x) < 0.35 * ruler


def crop(img, g):
    """Similarity-warp the frame so SABL->SABR is horizontal and PX_PER_RULER long. Grey uint8."""
    bl, br = g["SABL"], g["SABR"]
    v = br - bl
    ruler = float(np.linalg.norm(v))
    ux = v / ruler
    uy = np.array([-ux[1], ux[0]], np.float32)      # 90 degrees, pointing down in the image
    c = (bl + br) / 2
    s = ruler / PX_PER_RULER                        # source pixels per crop pixel
    # source = c + ux*s*(u + X_LO*PPR) + uy*s*(v + Y_LO*PPR)
    o = c + ux * s * X_LO * PX_PER_RULER + uy * s * Y_LO * PX_PER_RULER
    M = np.array([[ux[0] * s, uy[0] * s, o[0]], [ux[1] * s, uy[1] * s, o[1]]], np.float32)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.warpAffine(img, M, (CROP_W, CROP_H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample_frames(df, cuts, k, n_want, mid_x, rng=None):
    """Up to n_want usable frames inside segment k (1..20), at least MARGIN from either cut,
    spread over the segment. Returns list of (frame, geometry)."""
    a, b = cuts[k - 1] + MARGIN, cuts[k] - MARGIN
    if b <= a:
        return []
    cand = np.linspace(a, b, max(n_want * 4, 8)).astype(int)
    if rng is not None:
        cand = np.unique(np.clip(cand + rng.integers(-20, 21, len(cand)), a, b))
    good = []
    for f in cand:
        g = frame_geometry(df, int(f))
        if usable(g, mid_x):
            good.append((int(f), g))
    if len(good) > n_want:
        idx = np.linspace(0, len(good) - 1, n_want).astype(int)
        good = [good[i] for i in idx]
    return good


def slit_mid_x(df):
    return float((df["BOXL_x"].median() + df["BOXR_x"].median()) / 2)

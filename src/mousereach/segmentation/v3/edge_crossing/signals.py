"""Per-frame geometry of one video from its pose file alone (edge-crossing segmenter, development).

Everything here is measured in the video's own ruler (SABL to SABR distance) where a distance is needed, and
relative to the slit middle (midpoint of the fixed points BOXL and BOXR) where a position is needed.

Lost tracking is lost: a corner point whose likelihood is below GATE has NO value at that frame (NaN). Nothing
here interpolates through such frames; the smoothing is a 5-frame running median that is itself missing
wherever the frame's own corner is missing or fewer than 3 of the 5 frames are present.

Pixels remain in two places, on purpose: the likelihood gate (a likelihood belongs to one pose model, and the
development pose files all give the corners ~1.0 on ~99 percent of frames, so 0.9 removes dropouts and almost no real
frames) and the 'lost corner' offsets of one corner from another, which are expressed in ruler units too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GATE = 0.9
SMOOTH = 5
CORNERS = ("SABL", "SATL", "SABR", "SATR")
NEEDED = ("BOXL", "BOXR") + CORNERS


def load_pose_arrays(path):
    """The needed body parts of one pose .h5 (by explicit path): {(bodypart, coord): float array}."""
    df = pd.read_hdf(path)
    out = {}
    for (_, bp, co) in df.columns:
        if bp in NEEDED:
            out[(bp, co)] = df[(_, bp, co)].to_numpy(dtype=float)
    return out


def smooth(a):
    """5-frame running median; missing where the frame itself is missing or fewer than 3 of 5 are present."""
    s = pd.Series(a).rolling(SMOOTH, center=True, min_periods=3).median().to_numpy()
    s[~np.isfinite(a)] = np.nan
    return s


class Geometry:
    """Everything the checks need, computed once per video."""

    def __init__(self, p, consistent=False):
        n = len(p[("SABL", "x")])
        self.n = n
        # slit middle: fixed points, median over confident frames
        box = {}
        for bp in ("BOXL", "BOXR"):
            lk = p[(bp, "likelihood")]
            ok = lk >= GATE
            if ok.sum() < 20:
                ok = lk >= 0.5
            if ok.sum() < 20:
                ok = np.ones(n, bool)
            box[bp] = (float(np.median(p[(bp, "x")][ok])), float(np.median(p[(bp, "y")][ok])))
        self.mid_x = (box["BOXL"][0] + box["BOXR"][0]) / 2
        self.slit_y = (box["BOXL"][1] + box["BOXR"][1]) / 2
        self.slit_w = box["BOXR"][0] - box["BOXL"][0]
        self.lik = {bp: p[(bp, "likelihood")] for bp in CORNERS}
        good = {bp: self.lik[bp] >= GATE for bp in CORNERS}
        self.good = good
        self.x = {bp: np.where(good[bp], p[(bp, "x")] - self.mid_x, np.nan) for bp in CORNERS}
        self.y = {bp: np.where(good[bp], p[(bp, "y")], np.nan) for bp in CORNERS}
        # ruler: the video's median SABL-SABR distance over frames where both are confident
        both = good["SABL"] & good["SABR"]
        d = np.hypot(p[("SABR", "x")] - p[("SABL", "x")], p[("SABR", "y")] - p[("SABL", "y")])
        self.ruler = float(np.median(d[both])) if both.sum() >= 50 else float("nan")
        self.xs = {bp: smooth(self.x[bp]) for bp in CORNERS}
        # the left edge: mean of SABL and SATL where both are present at the frame
        self.left_ok = good["SABL"] & good["SATL"]
        edge = (self.xs["SABL"] + self.xs["SATL"]) / 2
        edge[~(np.isfinite(self.xs["SABL"]) & np.isfinite(self.xs["SATL"]))] = np.nan
        # second pass: the two left corners must agree (their usual offset, per video) for the edge to be present; when
        # one flickers to another place at high likelihood the frame is treated as lost
        both_ok = np.isfinite(self.xs["SABL"]) & np.isfinite(self.xs["SATL"])
        if both_ok.sum() >= 50 and np.isfinite(self.ruler):
            off = float(np.median((self.xs["SATL"] - self.xs["SABL"])[both_ok]))
            if consistent:
                bad = both_ok & (np.abs((self.xs["SATL"] - self.xs["SABL"]) - off) > 0.15 * self.ruler)
                edge = edge.copy()
                edge[bad] = np.nan
        self.edge = edge
        # the conservative left edge: the right-most of the two left corners (where only one is present, that one). One
        # corner flickering far to the left at high likelihood cannot fake a crossing in it.
        xb0, xt0 = self.xs["SABL"], self.xs["SATL"]
        emax = np.fmax(xb0, xt0)
        self.edge_max = emax
        self.all4 = good["SABL"] & good["SATL"] & good["SABR"] & good["SATR"]
        self.lik4min = np.min(np.stack([self.lik[bp] for bp in CORNERS], axis=1), axis=1)
        # fixed offset of SATL from SABL (ruler units) for a rebuilt edge when one left corner is lost
        both_l = np.isfinite(self.xs["SABL"]) & np.isfinite(self.xs["SATL"])
        if both_l.sum() >= 50 and np.isfinite(self.ruler):
            self.satl_minus_sabl_r = float(np.median((self.xs["SATL"] - self.xs["SABL"])[both_l]) / self.ruler)
        else:
            self.satl_minus_sabl_r = 0.0

        # the left edge when ONE of the two left corners is lost: the other corner plus/minus half their usual offset
        # (a fixed per-video offset, never a value carried across lost frames)
        half = self.satl_minus_sabl_r * self.ruler / 2 if np.isfinite(self.ruler) else 0.0
        xb, xt = self.xs["SABL"], self.xs["SATL"]
        e2 = edge.copy()
        only_b = np.isfinite(xb) & ~np.isfinite(xt)
        only_t = np.isfinite(xt) & ~np.isfinite(xb)
        e2[only_b] = xb[only_b] + half
        e2[only_t] = xt[only_t] - half
        self.edge2 = e2

    def r(self, px):
        """pixels -> ruler units"""
        return px / self.ruler

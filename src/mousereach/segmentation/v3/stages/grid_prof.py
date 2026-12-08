"""grid backbone, part A0: the per-video SETUP and the column PROFILES (decoded once from the video; the cache _profiles\<video>.npz).

Picture only. Per video the setup measures (from ~40 frames spread over the recording; the only non-picture inputs are the slit middle and slit line = the fixed points BOXL / BOXR,
and the old tracker's stored pitch as the starting value):
  mask       columns of the fixed bright square (magenta in the temporal median image), widened
  rows       the upper band (just below the slit line down to the horizontal wall between the two rows) and the second-row band (below that wall to the frame bottom)
  height     the wall ridge height h of the video (median ridge height at the teeth near the slit); one z unit = REL_UNIT * h
  lens       the smooth deviation of the measured tooth positions from a rigid comb (px, polynomial of the distance from the slit middle, per row): the columns are resampled so that
             the lattice is a uniform comb of pitch p0 (rectification); when too few teeth are measurable only the columns within 4 pitches of the slit middle are used
  delta      phase of the second row's walls minus that of the upper row's walls (px, rectified), circular median over frames where both rows show a clear comb; the second row is
             used only when the spread of that relation over the frames is at most DELTA_SD_MAX
Profile of a frame: P(x) = the 20th percentile over the band rows (every second row) of the gray value, smoothed 3 columns (a wall is a light vertical ridge over the whole cell
height; a pellet or a digit is bright or dark in only some rows); stored as uint8 for the upper and the second band on every STRIDE-th frame.
Cache stamp: the development code commit of grid_prof.py and late_tray_lib.py and path|mtime|size of each input; reused only when all match (never with uncommitted changes).
"""
from .. import run_env
import functools
import json
import os
import sys

import numpy as np

import ctypes

from . import late_tray_lib as L

EDGE = 3                  # columns at the left/right frame edge not used
RIDGE_D = 0.30            # ridge compares the wall with the floor this far (pitch) to either side
WALL_PCT = 20
REL_UNIT = 0.5           # one z unit = this fraction of the video's wall ridge height (so a wall is z = 2, a tooth is present at z >= ZPRESENT)
REL_SCALE = 0.50         # one z unit = this fraction of the dark floor of the profile (its REF_PCT-th percentile: the cell floor, not the bright plate beside the tray)
SCALE_FLOOR = 6.0         # grey levels: the reference is not taken below this (black trays)
REF_PCT = 10
ZCAP = 3.0                # a tooth z-score counts at most this much in the phase score
PEAK_WIN = 2.5            # px: window around the expected tooth for the sub-pixel peak
DELTA_SD_MAX = 1.5        # px: the second row is used only when its phase relation to the upper row is this steady over the sample frames
MASK_PAD = 5              # px added on both sides of the bright square's columns


def pct_cols(B, q):
    """q-th percentile (linear interpolation, as numpy) along axis 0 of a (h, w) array"""
    h = B.shape[0]
    pos = (h - 1) * q / 100.0
    lo = int(np.floor(pos))
    hi = min(lo + 1, h - 1)
    P = np.partition(B, (lo, hi), axis=0)
    fr = pos - lo
    return P[lo] * (1.0 - fr) + P[hi] * fr


def smooth3(P):
    Q = P.copy()
    Q[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
    return Q


def profile(im, y0, y1):
    """smoothed 20th percentile profile of the gray values of rows y0..y1 (float32, one value per column)"""
    # every second row is enough for a percentile. v53a speed: float32(s / 3) is strictly increasing in the integer s (sum of the three channels), so the k-th smallest values of the
    # float grey picture are float32(k-th smallest s / 3); the partition is made on the integers (uint16) and only the two rows used are converted. Bit for bit equal (check_profile.py).
    S3 = im[y0:y1:2]
    s = S3[..., 0].astype(np.uint16)
    s += S3[..., 1]
    s += S3[..., 2]
    h = s.shape[0]
    pos = (h - 1) * WALL_PCT / 100.0
    lo = int(np.floor(pos))
    hi = min(lo + 1, h - 1)
    P = np.partition(s, (lo, hi), axis=0)
    fr = pos - lo
    a = P[lo].astype(np.float32) / np.float32(3)
    b = P[hi].astype(np.float32) / np.float32(3)
    return smooth3((a * (1.0 - fr) + b * fr).astype(np.float32))


def ridge(P, pitch):
    d = max(2, int(round(RIDGE_D * pitch)))
    R = np.zeros_like(P)
    R[d:-d] = P[d:-d] - 0.5 * (P[:-2 * d] + P[2 * d:])
    return R


def zscale(R, cols):
    r = R[cols]
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    return float(s) + 0.5


class Setup:
    """per-video constants (see the module docstring). attributes: pitch, mask (bool, W), y0u, y1u, y0l, y1l, delta, delta_sd, mid_x, slit_y, W, H, n_delta"""

    def to_dict(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


def _comb_sum(Z, pitch, phases, shift=0.0):
    """plain sum of Z over the teeth (phase + shift + k pitch) inside the frame, for every phase (vectorised); used for the pitch refinement and the second-row offset only"""
    W = len(Z)
    xs = np.arange(W)
    kmax = int(np.ceil(W / pitch)) + 1
    k = np.arange(-1, kmax + 1)
    x = ((phases[:, None] + shift) % pitch) + k[None, :] * pitch
    m = (x >= EDGE + 2) & (x <= W - 1 - EDGE - 2)
    V = np.interp(x.ravel(), xs, Z).reshape(x.shape)
    return (V * m).sum(axis=1)


def _peaks(R, scale, usable_col, xpos, W):
    """sub-pixel ridge peak near every expected tooth position xpos (F, n_k): -> off (peak - expected, px), z (peak height in z units), masked (tooth under the square)"""
    F, n_k = xpos.shape
    xr = np.rint(xpos).astype(int)
    offs = np.arange(-3, 4)
    idx = np.clip(xr[..., None] + offs, 1, W - 2)                                   # (F, n_k, 7)
    fidx = np.arange(F)[:, None, None]
    win = R[fidx, idx] / scale[:, None, None]
    far = np.abs(idx - xpos[..., None]) > PEAK_WIN
    win = np.where(far, -1e9, win)
    j = np.argmax(win, axis=-1)
    pk = np.take_along_axis(idx, j[..., None], -1)[..., 0]
    z = np.take_along_axis(win, j[..., None], -1)[..., 0]
    a_ = R[np.arange(F)[:, None], np.clip(pk - 1, 0, W - 1)] / scale[:, None]
    c_ = R[np.arange(F)[:, None], np.clip(pk + 1, 0, W - 1)] / scale[:, None]
    den = a_ - 2 * z + c_
    sub = np.where(den < 0, 0.5 * (a_ - c_) / np.where(den < 0, den, -1.0), 0.0)
    sub = np.clip(sub, -1, 1)
    off = pk + sub - xpos
    masked = ~usable_col[np.clip(xr, 0, W - 1)]
    return off.astype(np.float32), z.astype(np.float32), masked


def circ_median(x, p):
    """circular median of values mod p (px) and the median absolute deviation"""
    x = np.asarray(x, float)
    ang = 2 * np.pi * x / p
    m = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * p / (2 * np.pi)
    d = ((x - m + p / 2) % p) - p / 2
    med = np.median(d)
    m = m + med
    d = ((x - m + p / 2) % p) - p / 2
    return float(m % p), float(np.median(np.abs(d)) * 1.4826)


def make_setup(cap, n_frames, mid_x, slit_y, p0, n_samp=40):
    """measure the per-video constants from n_samp frames spread over the recording (cap: an open cv2.VideoCapture)"""
    import cv2
    ims = []
    for f in np.linspace(300, max(400, n_frames - 300), n_samp).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if ok:
            ims.append(im)
    S = Setup()
    S.mid_x, S.slit_y, S.p0 = float(mid_x), float(slit_y), float(p0)
    if len(ims) < 10:
        S.ok = False
        return S, ims
    ims = np.array(ims)
    H, W = ims.shape[1:3]
    S.W, S.H = int(W), int(H)
    med = np.median(ims, axis=0).astype(np.float32)
    gm = med.mean(axis=2)
    # the bright square fixed to the box: magenta in the median image
    R_, G_, B_ = med[..., 2], med[..., 1], med[..., 0]
    pink = (R_ - G_ > 40) & (B_ - G_ > 25)
    pk = pink[int(slit_y):int(slit_y + 1.4 * p0)]
    colsum = pk.sum(axis=0)
    cols = np.where(colsum >= 8)[0]
    mask = np.zeros(W, bool)
    if len(cols):
        mask[max(0, cols.min() - MASK_PAD):cols.max() + MASK_PAD + 1] = True
    S.mask = mask
    S.mask_cols = (int(cols.min()), int(cols.max())) if len(cols) else None
    # the horizontal wall between the two rows: the brightest row of the median image 1.3 .. 1.8 pitch below the slit line (columns right of the slit)
    xs = slice(int(mid_x + 0.5 * p0), W - 20)
    rp = gm[:, xs].mean(axis=1)
    ya, yb = int(slit_y + 1.3 * p0), min(H - 6, int(slit_y + 1.8 * p0))
    wy = ya + int(np.argmax(rp[ya:yb]))
    S.wall_y = int(wy)
    S.y0u, S.y1u = int(round(slit_y + 0.2 * p0)), int(wy - 4)
    S.y0l, S.y1l = int(wy + 0.15 * p0), int(H)
    S.delta, S.delta_sd, S.n_delta = None, None, 0
    S.pitch = float(p0)
    # profiles of the sample frames
    PU = np.array([profile(im, S.y0u, S.y1u) for im in ims])
    PL = np.array([profile(im, S.y0l, S.y1l) for im in ims]) if S.y1l - S.y0l >= 12 else None
    cols_all = np.arange(W)
    inframe = (cols_all >= EDGE) & (cols_all < W - EDGE)
    S.pitch = float(p0)
    S.use_lo, S.use_hi = 0, W - 1
    # lens distortion: the tooth positions measured against a rigid comb of the near-slit teeth deviate smoothly with the distance from the slit middle (the same in every video of a
    # camera: -1 px at the frame edges, +0.4 px 2 cells from the middle). e(x) = c1 u + c2 u^2 + c3 u^3, u = (x - mid) / 100, measured per row on the sample frames; the profiles are
    # resampled to the rectified column s = x - e(x), where the lattice is a uniform comb of pitch p0.
    S.cal = {}
    for tag, P, usable_row in (("U", PU, (~mask) & inframe), ("L", PL, inframe)):
        if P is None:
            continue
        S.cal[tag] = calibrate_row(P, p0, mid_x, W, usable_row)
    hu = S.cal.get("U", {}).get("h", np.nan)
    hl = S.cal.get("L", {}).get("h", np.nan)
    S.zunit_u = float(REL_UNIT * hu) if np.isfinite(hu) and hu > 0 else None
    S.zunit_l = float(REL_UNIT * hl) if np.isfinite(hl) and hl > 0 else None
    if S.zunit_u is None:
        S.ok = False
        S.reason = "no wall height"
        return S, ims
    S.rect_u = rect_map(S.cal.get("U"), mid_x, W)
    S.rect_l = rect_map(S.cal.get("L"), mid_x, W)
    ok_u = S.cal.get("U", {}).get("ok", False)
    if not ok_u:
        # not enough teeth to measure the distortion: the fit then uses only the columns within 4 pitches of the slit middle, where the distortion is under 0.5 px
        S.use_lo, S.use_hi = int(max(0, mid_x - 4 * p0)), int(min(W - 1, mid_x + 4 * p0))
    RU = rectify(PU, S.rect_u)
    RLp = rectify(PL, S.rect_l) if PL is not None else None
    # second row phase relation (rectified columns)
    S.mask_s = mask[np.clip(np.rint(S.rect_u).astype(int), 0, W - 1)]
    if RLp is not None:
        dl = []
        usable_s = (~S.mask_s) & inframe
        for Pu, Pl in zip(RU, RLp):
            au, su_ = near_phase(Pu, p0, mid_x, W, usable_s, half=9)
            al, sl_ = near_phase(Pl, p0, mid_x, W, inframe, half=9)
            if su_ > 2.0 and sl_ > 2.0:
                dl.append(((al - au + p0 / 2) % p0) - p0 / 2)
        S.n_delta = len(dl)
        if len(dl) >= 8:
            S.delta, S.delta_sd = circ_median(dl, p0)
            if S.delta_sd > DELTA_SD_MAX:
                S.delta = None
    S.ok = True
    return S, ims


def near_phase(P, p, mid, W, usable, half=3.2):
    """plain comb phase (px, in [0, p)) of one profile from the teeth within `half` pitches of the slit middle, and its strength (best score / median score over the phases)"""
    R = ridge(P, p)
    zs = REL_SCALE * max(float(np.percentile(P[usable], REF_PCT)), SCALE_FLOOR)
    Z = np.clip(R / zs, 0, ZCAP) * usable
    cols = np.arange(W)
    Z = Z * (np.abs(cols - mid) <= half * p)
    ph = np.arange(0.0, p, 0.25)
    sc = _comb_sum(Z, p, ph)
    j = int(np.argmax(sc))
    return float(ph[j]), float(sc[j] / max(np.median(sc), 1e-6))


def calibrate_row(P, p, mid, W, usable):
    """(1) the height h of a wall ridge in this video (median ridge height at the teeth within 3 pitches of the slit middle, frames where the near-slit comb is clear), and
    (2) the polynomial deviation e(u) of the measured tooth positions from the rigid comb, over the frames P (F, W). -> dict(ok, h, c (c1, c2, c3), n, rms)"""
    F = len(P)
    a = np.zeros(F)
    st = np.zeros(F)
    for i in range(F):
        a[i], st[i] = near_phase(P[i], p, mid, W, usable)
    good = st > 2.0
    res = dict(ok=False, h=np.nan, c=[0.0, 0.0, 0.0], n=0, rms=np.nan, n_frames=int(good.sum()))
    if good.sum() < 8:
        return res
    Pg = P[good].astype(np.float32)
    d = max(2, int(round(RIDGE_D * p)))
    R = np.zeros_like(Pg)
    R[:, d:-d] = Pg[:, d:-d] - 0.5 * (Pg[:, :-2 * d] + Pg[:, 2 * d:])
    kk = np.arange(-1, int(np.ceil(W / p)) + 1)
    xpos = a[good][:, None] + kk[None] * p
    inb = (xpos > 8) & (xpos < W - 8)
    ones = np.ones(len(Pg), np.float32)
    off, z, mk = _peaks(R, ones, usable, np.where(inb, xpos, 0.0), W)        # z here = the raw ridge height (scale 1)
    near = inb & ~mk & (np.abs(xpos - mid) <= 3 * p)
    if near.sum() < 30:
        return res
    h = float(np.median(z[near]))
    res["h"] = h
    if h <= 0:
        return res
    zu = z / (REL_UNIT * h)
    sel = inb & ~mk & (zu >= 1.2) & (np.abs(off) <= 4.0)
    X, O = xpos[sel], off[sel]
    if len(X) < 120:
        res["n"] = int(len(X))
        return res
    u = (X - mid) / 100.0
    A = np.stack([u, u ** 2, u ** 3], axis=1)
    keep = np.ones(len(X), bool)
    for _ in range(4):
        c, *_ = np.linalg.lstsq(A[keep], O[keep], rcond=None)
        r = O - A @ c
        keep = np.abs(r) <= 1.2
    res.update(ok=bool(keep.sum() >= 100), c=[float(x) for x in c], n=int(keep.sum()), rms=float(np.sqrt(np.mean(r[keep] ** 2))))
    return res


def _e(c, x, mid):
    u = (x - mid) / 100.0
    return c[0] * u + c[1] * u ** 2 + c[2] * u ** 3


def rect_map(cal, mid, W):
    """x(s) for every rectified column s (image column the rectified column is taken from): the inverse of s = x - e(x)"""
    s = np.arange(W, dtype=float)
    if not cal or not cal.get("ok"):
        return s
    c = cal["c"]
    x = s.copy()
    for _ in range(4):
        x = s + _e(c, x, mid)
    return x


def rectify(P, xmap):
    """profiles (F, W) resampled to the rectified columns: P'(s) = P(x(s))"""
    if P is None:
        return None
    P = np.asarray(P, np.float32)
    xm = np.clip(xmap, 0, P.shape[1] - 1.001)
    i0 = np.floor(xm).astype(int)
    fr = (xm - i0).astype(np.float32)
    return P[:, i0] * (1 - fr) + P[:, i0 + 1] * fr


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# the runner part: profiles of one video (decodes the video once)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
from . import edgeseg_common as EC  # noqa: E402
from . import edgesteps_common as S  # noqa: E402
from pathlib import Path  # noqa: E402

DEV = "--dev" in sys.argv        # development runs (scratch folder): a profile cache is reused whenever it exists, nothing is stamped
OLD_WALL = S.OUT / "late_tray_sheets_v41a" / "_wall"
STRIDE = 2
SCRIPTS_PROF = ("grid_prof.py", "late_tray_lib.py")


@functools.lru_cache(maxsize=None)
def commits_of(names):
    """development commit of each script (git on the network share is slow: asked once per process)"""
    if DEV:
        return ["dev@uncommitted"]          # development runs: no git call, never reusable
    return L.script_commit(*names)


def idle_priority():
    """Idle priority class for this process (the handle must be passed as a pointer-sized value: with ctypes' default int conversion SetPriorityClass fails with 'invalid handle')"""
    run_env.set_priority()


def savez_retry(final, **kw):
    """write an .npz next to its final name and move it into place; the share sometimes refuses a file in a folder another worker has just created, so a few retries"""
    import time
    final = Path(final)
    tmp = final.with_suffix(".tmp.npz")
    for attempt in range(6):
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tmp, **kw)
            os.replace(tmp, final)
            return
        except (FileNotFoundError, PermissionError, OSError):
            if attempt == 5:
                raise
            time.sleep(2.0 * (attempt + 1))


def mp4_of(rec):
    return run_env.video_path()


def stamp_inputs(rec):
    ins = [mp4_of(rec), str(EC.CACHE / (rec["video"] + ".npz")), rec["pose_path"]]
    old = OLD_WALL / (rec["video"] + ".npz")
    if old.exists():
        ins.append(str(old))
    return L.input_stamp(ins)


def build_profiles(rec, out_dir, stride, redo=False):
    """-> (status, path). Decodes the video once."""
    import cv2
    from ..edge_crossing.signals import Geometry
    video = rec["video"]
    fn = Path(out_dir) / "_profiles" / (video + ".npz")
    commits = commits_of(SCRIPTS_PROF)
    inputs = stamp_inputs(rec)
    params = "stride=%d" % stride
    if fn.exists() and not redo and (DEV or L.stamp_matches(fn, commits, inputs, params)):
        return "skip", fn
    fn.parent.mkdir(parents=True, exist_ok=True)
    g = Geometry(EC.get_pose(video, rec["pose_path"]))
    zold = np.load(OLD_WALL / (video + ".npz"))
    p0 = float(zold["pitch"])
    cap = cv2.VideoCapture(mp4_of(rec))
    nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(p0):
        np.savez_compressed(fn, f=np.zeros(0, np.int32), setup=json.dumps(dict(ok=False, reason="no pitch")), stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)
        return "no_pitch", fn
    Sx, _ = make_setup(cap, nvid, g.mid_x, g.slit_y, p0)
    if not Sx.ok:
        np.savez_compressed(fn, f=np.zeros(0, np.int32), setup=json.dumps(dict(ok=False, reason="setup failed")), stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)
        return "setup_failed", fn
    n = min(nvid, int(g.n) + 50)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fs, PU, PL = [], [], []
    prev = None
    for i in range(n):
        if i % stride:
            if not cap.grab():
                break
            continue
        ok, im = cap.read()
        if not ok:
            break
        sub = L.mean3(im[Sx.y0u:, ::2][::2])
        if prev is not None and sub.shape == prev.shape and float(np.abs(sub - prev).max()) < 1.0:
            PU.append(PU[-1])
            PL.append(PL[-1])
        else:
            PU.append(np.clip(np.rint(profile(im, Sx.y0u, Sx.y1u)), 0, 255).astype(np.uint8))
            PL.append(np.clip(np.rint(profile(im, Sx.y0l, Sx.y1l)), 0, 255).astype(np.uint8) if Sx.y1l - Sx.y0l >= 12 else np.zeros(Sx.W, np.uint8))
        prev = sub
        fs.append(i)
    cap.release()
    savez_retry(fn, f=np.array(fs, np.int32), PU=np.array(PU, np.uint8), PL=np.array(PL, np.uint8), setup=json.dumps(Sx.to_dict()),
                stamp_commits=np.array(commits), stamp_inputs=np.array(inputs), stamp_params=params)
    return "ok", fn


def load_setup(z):
    d = json.loads(str(z["setup"]))
    Sx = Setup()
    for k, v in d.items():
        setattr(Sx, k, np.array(v) if k in ("mask", "mask_s", "rect_u", "rect_l") else v)
    return Sx

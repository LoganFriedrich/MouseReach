"""grid backbone, part A (fit): one rigid lattice per frame, fitted jointly to every visible wall of the upper row (right AND left of the slit, the bright square masked) and
of the second row, from the cached profiles of grid_prof (rectified columns).

  phase      the lattice phase a (px) maximising the sum, over the teeth a + k pitch of ONE contiguous run around the slit middle (a tooth under the square is skipped, more than one
             missing tooth in a row ends the run), of the clipped ridge z-scores of the upper row plus the second row at a + delta; a missing wall adds nothing, so the walls that
             exist decide and the plain plate before area 1, the tray end and the neighbouring tray's lattice (another phase, behind a gap) do not take part;
             then refined: the median offset of the individual tooth peaks, teeth farther than RESID_MAX px dropped, the run recomputed from the inlier tooth nearest the middle
  quality    teeth used (left of the slit, right of it, second row), rms residual of the kept teeth (px), ambiguity = (best other phase at least AMB_MIN_SEP pitch away - median
             score) / (best score - median score); the second candidate is refined the same way (u2, rms2) so that the tracker can choose between the two by continuity
All thresholds are fixed before any cut was looked at (set on the development videos from tiles of random frames and the old traces' wall heights).
"""
import numpy as np

from .grid_prof import EDGE, RIDGE_D, ZCAP, PEAK_WIN, _peaks, rectify  # noqa: F401

ZPRESENT = 1.0           # a tooth is present when its ridge z-score reaches this (half a wall height)
RESID_MAX = 1.6           # px: a tooth farther than this from the fit is not on the lattice
PHASE_STEP = 0.5          # px
AMB_MIN_SEP = 0.2         # pitch
NMIN_TEETH = 3
RMS_VALID = 1.5          # px: a candidate phase is usable by the tracker (continuity) when the residual of its teeth is at most this (blur raises it during a move)
SEEN_RMS = 1.0            # px
SEEN_AMB = 0.90           # ambiguity (prominence of the second best phase over the best) must stay under this


def _grid_x(pitch, phases, shift, W):
    kmax = int(np.ceil(W / pitch)) + 1
    k = np.arange(-1, kmax + 1)
    x = ((phases[:, None] + shift) % pitch) + k[None, :] * pitch
    m = (x >= EDGE + 2) & (x <= W - 1 - EDGE - 2)
    return x, m


def run_mask(present, msk, inb, kmid):
    """contiguous run of teeth around the slit middle. present, msk, inb: bool (..., n_k) (tooth present / under the bright square / inside the frame); kmid (...): index of the
    tooth nearest the middle. From that tooth outward, each direction goes on while at most one tooth in a row is missing (a tooth under the square is skipped, a tooth outside
    the frame ends the run). kmid must be a present tooth (the present tooth nearest the middle). Returns bool (..., n_k): the teeth of the run that are present."""
    n_k = present.shape[-1]
    lead = present.shape[:-1]
    run = np.zeros(present.shape, bool)
    km = kmid[..., None]
    pm = np.take_along_axis(present, km, -1)[..., 0]
    mm = np.take_along_axis(msk, km, -1)[..., 0]
    np.put_along_axis(run, km, pm[..., None], -1)
    for direction in (-1, 1):
        miss = (~pm & ~mm).astype(int)          # a missing anchor tooth counts once for each side
        alive = np.ones(lead, bool)
        for s in range(1, n_k):
            k = kmid + direction * s
            valid = (k >= 0) & (k < n_k)
            kk = np.clip(k, 0, n_k - 1)[..., None]
            ib = np.take_along_axis(inb, kk, -1)[..., 0]
            pr = np.take_along_axis(present, kk, -1)[..., 0]
            ms = np.take_along_axis(msk, kk, -1)[..., 0]
            alive = alive & valid & ib
            miss = np.where(alive & ~pr & ~ms, miss + 1, np.where(alive & pr, 0, miss))
            alive = alive & (miss <= 1)
            cur = np.take_along_axis(run, kk, -1)[..., 0] | (alive & pr)
            np.put_along_axis(run, kk, cur[..., None], -1)
            if not alive.any():
                break
    return run


def _maxf(Z):
    """local maximum over 3 columns (the phase grid is 0.5 px and the ridge peaks are 3-4 px wide)"""
    M = Z.copy()
    M[:, 1:] = np.maximum(M[:, 1:], Z[:, :-1])
    M[:, :-1] = np.maximum(M[:, :-1], Z[:, 1:])
    return M


def _interp_rows(Z, x):
    """Z (F, W), x (..., ) positions -> Z interpolated linearly at x for every frame: (F, ...)"""
    W = Z.shape[1]
    xf = np.clip(x, 0, W - 1.001)
    i0 = np.floor(xf).astype(int)
    fr = (xf - i0).astype(np.float32)
    return Z[:, i0] * (1 - fr) + Z[:, i0 + 1] * fr


def row_scores(Zc, Zr, maskcol, pitch, phases, shift, mid):
    """score of every phase for every frame: the clipped ridge z-scores summed over the teeth of ONE contiguous run around the slit middle. Zc, Zr: (F, W). -> (F, n_ph)"""
    F, W = Zc.shape
    x, inb = _grid_x(pitch, phases, shift, W)
    V = _interp_rows(Zc, x)                          # (F, n_ph, n_k)
    Vr = _interp_rows(Zr, x)
    xi = np.clip(np.rint(x).astype(int), 0, W - 1)
    msk = maskcol[xi] & inb
    present = (Vr >= ZPRESENT) & inb[None] & ~msk[None]
    dist = np.where(inb, np.abs(x - mid), np.inf)                    # the run starts at the tooth nearest the slit middle (a missing middle tooth counts as one miss)
    kmid = np.broadcast_to(np.argmin(dist, axis=1)[None], (F, len(phases)))
    run = run_mask(present, np.broadcast_to(msk[None], present.shape), np.broadcast_to(inb[None], present.shape), kmid)
    return (V * run).sum(axis=2)


def _stage2(a0, R, RL, zs, zl, usable, inframe, use_low, S, W):
    """teeth, inliers, contiguous run and the refined phase for the lattice phase a0 (F,). -> dict(a, u, rms, ntot, npres, n_left, n_right, n_low)"""
    F = len(a0)
    p, mid = S.pitch, S.mid_x
    rows = [("U", 0.0, R, zs, usable)]
    if use_low:
        rows.append(("L", S.delta, RL, zl, inframe))
    kmax = int(np.ceil(W / p)) + 1
    kk = np.arange(-1, kmax + 1)
    T = {}
    for tag, shift, RR, zz, us in rows:
        xpos = ((a0 + shift) % p)[:, None] + kk[None] * p
        inb = (xpos >= EDGE + 2) & (xpos <= W - 1 - EDGE - 2)
        off, z, masked = _peaks(RR, zz, us, np.where(inb, xpos, 0.0), W)
        masked = masked & inb
        T[tag] = dict(x=xpos, inb=inb, off=off, z=z, masked=masked)
    allpres = np.concatenate([np.where(T[t]["inb"] & ~T[t]["masked"] & (T[t]["z"] >= ZPRESENT), T[t]["off"], np.nan) for t in T], axis=1)
    with np.errstate(all="ignore"):
        off_c = np.nanmedian(allpres, axis=1)
    off_c = np.where(np.isfinite(off_c), off_c, 0.0)
    npres = np.isfinite(allpres).sum(axis=1)
    for it in range(3):
        wsum = np.zeros(F)
        osum = np.zeros(F)
        for tag in T:
            t = T[tag]
            ok = t["inb"] & ~t["masked"] & (t["z"] >= ZPRESENT) & (np.abs(t["off"] - off_c[:, None]) <= RESID_MAX)
            dist = np.where(ok, np.abs(t["x"] - mid), np.inf)          # the run starts at the inlier tooth nearest the slit middle
            kmid = np.argmin(dist, axis=1)
            run = run_mask(ok, t["masked"], t["inb"], kmid) & ok
            t["run"] = run
            w = np.minimum(t["z"], ZCAP) * run
            wsum += w.sum(axis=1)
            osum += (w * np.where(run, t["off"], 0.0)).sum(axis=1)
        good = wsum > 0
        off_c = np.where(good, osum / np.where(good, wsum, 1.0), off_c)
    wsum = np.zeros(F)
    r2 = np.zeros(F)
    ntot = np.zeros(F)
    nl = np.zeros(F)
    nr = np.zeros(F)
    nw = np.zeros(F)
    for tag in T:
        t = T[tag]
        w = np.minimum(t["z"], ZCAP) * t["run"]
        wsum += w.sum(axis=1)
        r2 += (w * np.where(t["run"], t["off"] - off_c[:, None], 0.0) ** 2).sum(axis=1)
        n_t = t["run"].sum(axis=1)
        ntot += n_t
        if tag == "U":
            left = (t["x"] + off_c[:, None]) < mid
            nl = (t["run"] & left).sum(axis=1)
            nr = (t["run"] & ~left).sum(axis=1)
        else:
            nw = n_t
    rms = np.sqrt(r2 / np.where(wsum > 0, wsum, 1.0))
    a = (a0 + off_c) % p
    u = ((a - mid + p / 2.0) % p) - p / 2.0
    has = (ntot >= NMIN_TEETH) & (npres >= NMIN_TEETH)
    # the phase each group of teeth gives on its own, relative to the joint fit (px): left of the slit, right of it, second row (needs 2 teeth); the rigidity check of the lattice
    grp = {}
    tu, tl_ = T["U"], T.get("L")
    left = (tu["x"] + off_c[:, None]) < mid
    for name, rn, w_, o_ in (("d_left", tu["run"] & left, np.minimum(tu["z"], ZCAP), tu["off"]), ("d_right", tu["run"] & ~left, np.minimum(tu["z"], ZCAP), tu["off"]),
                             ("d_low", tl_["run"] if tl_ is not None else None, np.minimum(tl_["z"], ZCAP) if tl_ is not None else None, tl_["off"] if tl_ is not None else None)):
        if rn is None:
            grp[name] = np.full(F, np.nan)
            continue
        ws = (w_ * rn).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (w_ * rn * o_).sum(axis=1) / ws - off_c
        grp[name] = np.where(rn.sum(axis=1) >= 2, m, np.nan)
    dnear = np.where(tu["run"], np.abs(tu["x"] + off_c[:, None] - mid), np.inf).min(axis=1)       # px: the inlier tooth of the run nearest the slit middle (upper row)
    dnear = np.where(np.isfinite(dnear), dnear, np.nan)
    return dict(a=np.where(has, a, np.nan), u=np.where(has, u, np.nan), rms=np.where(has, rms, np.nan), ntot=ntot, npres=npres, n_left=nl, n_right=nr, n_low=nw,
                near_d=np.where(has, dnear, np.nan), valid=has & (rms <= RMS_VALID), **grp)


def fit_batch(PU, PL, S):
    """lattice fit of F frames at once. PU, PL: (F, W) band profiles (PL may be None). -> dict of arrays (F,): seen (clear best phase), a, u, n_left, n_right, n_low, rms, amb,
    score; and for the best other phase (at least AMB_MIN_SEP pitch away): u2, rms2, valid2, and valid1 (the best phase passes the tooth and residual tests whatever its ambiguity).
    The tracker uses a frame that is not `seen` only to continue a track, and only when exactly one of its two candidate phases fits the track's motion."""
    PU = rectify(PU, S.rect_u)
    PL = rectify(PL, S.rect_l) if PL is not None else None
    F, W = PU.shape
    p, mid = S.pitch, S.mid_x
    cols = np.arange(W)
    inframe = (cols >= EDGE) & (cols < W - EDGE) & (cols >= S.use_lo) & (cols <= S.use_hi)
    maskcol = np.asarray(S.mask_s)
    usable = (~maskcol) & inframe
    d = max(2, int(round(RIDGE_D * p)))
    R = np.zeros_like(PU)
    R[:, d:-d] = PU[:, d:-d] - 0.5 * (PU[:, :-2 * d] + PU[:, 2 * d:])
    zs = np.full(F, S.zunit_u, np.float32)
    Zr_u = _maxf(R / zs[:, None])
    Zc_u = np.clip(Zr_u, 0, ZCAP) * usable
    use_low = PL is not None and S.delta is not None and np.isfinite(S.delta) and S.zunit_l is not None
    phases = np.arange(0.0, p, PHASE_STEP)
    sc = row_scores(Zc_u, Zr_u, maskcol, p, phases, 0.0, mid)
    RL = zl = None
    if use_low:
        PL = PL.astype(np.float32)
        RL = np.zeros_like(PL)
        RL[:, d:-d] = PL[:, d:-d] - 0.5 * (PL[:, :-2 * d] + PL[:, 2 * d:])
        zl = np.full(F, S.zunit_l, np.float32)
        Zr_l = _maxf(RL / zl[:, None])
        Zc_l = np.clip(Zr_l, 0, ZCAP) * inframe
        sc = sc + row_scores(Zc_l, Zr_l, np.zeros(W, bool), p, phases, S.delta, mid)
    j = np.argmax(sc, axis=1)
    best = sc[np.arange(F), j]
    dd = np.abs(((phases[None] - phases[j][:, None] + p / 2) % p) - p / 2)
    far = dd >= AMB_MIN_SEP * p
    base = np.median(sc, axis=1)
    scf = np.where(far, sc, -np.inf)
    j2 = np.argmax(scf, axis=1)
    second = scf[np.arange(F), j2]
    with np.errstate(invalid="ignore", divide="ignore"):
        amb = np.where(best > base, (second - base) / (best - base), 1.0)
    r1 = _stage2(phases[j], R, RL, zs, zl, usable, inframe, use_low, S, W)
    r2 = _stage2(phases[j2], R, RL, zs, zl, usable, inframe, use_low, S, W)
    out = {}
    out["a"] = r1["a"].astype(np.float32)
    out["u"] = r1["u"].astype(np.float32)
    out["rms"] = r1["rms"].astype(np.float32)
    out["n_left"], out["n_right"], out["n_low"] = r1["n_left"].astype(np.float32), r1["n_right"].astype(np.float32), r1["n_low"].astype(np.float32)
    out["amb"] = amb.astype(np.float32)
    out["score"] = best.astype(np.float32)
    out["valid1"] = r1["valid"]
    out["seen"] = r1["valid"] & (r1["rms"] <= SEEN_RMS) & (amb <= SEEN_AMB)
    for k in ("d_left", "d_right", "d_low", "near_d"):
        out[k] = np.where(r1["valid"], r1[k], np.nan).astype(np.float32)
    out["u2"] = r2["u"].astype(np.float32)
    out["rms2"] = r2["rms"].astype(np.float32)
    out["valid2"] = r2["valid"] & (second > base)
    return out



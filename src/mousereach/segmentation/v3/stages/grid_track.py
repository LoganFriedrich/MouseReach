"""grid backbone, part B: unwrap the per-frame lattice phase into a continuous tray position in cell units (picture only, no pose point).

Input: _fit\\<video>.npz of grid_run (per frame: u = signed distance, px, from the slit middle to the nearest lattice tooth of the upper row; seen flag).
x = u / pitch in [-0.5, 0.5). Samples are seen frames (stride 2). A TRACK is a run of seen samples joined by continuity:
  * between two seen samples `gap` frames apart the wrapped step d allows the true steps d - 1, d, d + 1; those within VMAX * gap + TOL are feasible (VMAX: the fastest step
    per frame measured on the fitted traces). Exactly one feasible: the step is unambiguous and is bridged (for a gap of 2 frames always; for a still tray up to about 15 frames:
    a whole cell cannot be crossed that fast). None feasible: the sample is an outlier, dropped (not used, not bridged over);
  * two feasible (a longer gap): NOT bridged: the position after it is unknown (a whole-cell move inside it would look identical), a new track starts, and its integer offset
    is found by the number vote (grid_numbers). Nothing is guessed across an unseen gap;
  * three outlier samples in a row that agree with each other (the tray is somewhere else, faster than allowed) also start a new track.
Position: X(t) = the unwrapped position of one physical wall (cells, positive right of the slit middle, the tray slides left so X falls by 1 per area); the area exposed is
  round(m + 0.5 - X) with m an integer per track (set by the number vote); P(t) = m + 0.5 - X(t) is the position in area units (15.0 = area 15 centred).
Rests: runs of samples whose range is at most REST_RANGE cells lasting at least REST_MIN frames.
"""
import numpy as np

VMAX = 0.06          # cells per frame: above the fastest advance measured on the fitted traces (see grid_stage1: 99.9th percentile of the step per frame)
TOL = 0.05           # cells (fit noise)
VMAX_BACK = 0.04     # cells per frame: the fastest move AGAINST the conveyor (the bounce after an advance, 0.15-0.30 cell in a few frames; a push back)
AMB_SECOND = 0.5      # a clear frame offers its second candidate phase too when the second is this close to the best (ambiguity above)
OUT_RUN = 3          # this many mutually agreeing outliers in a row start a new track
REST_RANGE = 0.04
REST_MIN = 60


def wrap(d):
    return d - np.round(d)


def unwrap_tracks(f, u, seen, pitch, valid1=None, u2=None, valid2=None, amb=None, rest_step=None):
    """-> X (cells, NaN where unseen / dropped), track (int, -1 where unseen), tracks (list of dict(id, s, e, n)), stats.
    Every frame offers up to two candidate phases: its best phase u (valid1) and the best other phase u2 (valid2; offered to a clear frame only when its ambiguity amb > AMB_SECOND,
    always to an unclear one). `seen` frames (clear best phase) may start a track and may restart it; the others only continue one.
    From the last accepted sample, every candidate allows the steps d - 1, d, d + 1 (d = the wrapped step); a step is FEASIBLE when it lies between -(VMAX * gap + TOL) (the conveyor's direction, the fastest motor
    advance measured) and +(VMAX_BACK * gap + TOL) (against it: the bounce after an advance, a push back). Exactly one feasible step over all candidates: taken (a gap of two frames, the normal case, always leaves at most one: the candidates are at least 0.2 cell apart).
    rest_step (None = the original behaviour): an unclear frame, which is only admitted while the tray rests, may take a step of at most rest_step cells; a larger step waits for a clear
    frame (a phantom phase such as a fixed edge could otherwise carry the track by half a cell at a rest, twice, and the whole cell would be a slip that the number reads contradict).
    Two or more (a longer gap: the tray may have moved by a part of a cell or the other phase may be the true one): the step is AMBIGUOUS. An ambiguous unclear frame is skipped; an
    ambiguous clear frame starts a NEW TRACK (the position across the gap is unknown; its integer offset comes from the number vote). None feasible: a clear frame is an outlier (three
    agreeing outliers in a row restart the track), an unclear frame is skipped. Nothing is ever chosen by preferring the smaller step: a tray moving at the motor speed would then lose to a
    still phantom phase and a whole cell would be lost."""
    n = len(f)
    X = np.full(n, np.nan)
    tr = np.full(n, -1, int)
    x1 = u / pitch
    x2 = (u2 / pitch) if u2 is not None else np.full(n, np.nan)
    v1 = np.asarray(valid1, bool) & np.isfinite(x1) if valid1 is not None else np.isfinite(x1) & np.asarray(seen, bool)
    v2 = np.asarray(valid2, bool) & np.isfinite(x2) if valid2 is not None else np.zeros(n, bool)
    strict = np.asarray(seen, bool) & np.isfinite(x1)
    ambv = np.asarray(amb, float) if amb is not None else np.ones(n)
    idx = np.flatnonzero(strict | v1 | v2)
    tracks = []
    stats = dict(outliers=0, restarts_gap=0, restarts_jump=0, unique_step=0, second_candidate_used=0, skipped_ambiguous=0, skipped_infeasible=0, skipped_moving=0)
    cur = None            # (last index, X value, track id, phase of the last accepted sample)
    pend = []             # consecutive outliers
    recent = []           # (frame, X) of the last accepted samples of the track

    def new_track(i, x):
        tid = len(tracks)
        tracks.append(dict(id=tid, s=int(f[i]), e=int(f[i]), n=1))
        X[i], tr[i] = x, tid
        recent.clear()
        recent.append((int(f[i]), x))
        return (i, x, tid, x)

    for i in idx:
        cands = []
        if v1[i]:
            cands.append((x1[i], 1))
        if v2[i] and (not strict[i] or ambv[i] > AMB_SECOND):
            cands.append((x2[i], 2))
        if cur is None:
            if strict[i]:
                cur = new_track(i, x1[i])
            continue
        i0, X0, tid, xl = cur
        g = int(f[i] - f[i0])
        lim = VMAX * g + TOL                # leftward (the conveyor's direction: X falls)
        lim_back = VMAX_BACK * g + TOL      # rightward

        def feasible(cs):
            out = []
            for xc, which in cs:
                d = float(wrap(xc - xl))
                out += [(c, xc, which) for c in (d - 1.0, d, d + 1.0) if -lim <= c <= lim_back]
            return out
        if strict[i]:
            # a clear frame: its best phase decides; the second candidate only when the best one has no feasible step
            opts = feasible(cands[:1])
            if not opts and len(cands) > 1:
                opts = feasible(cands[1:])
        else:
            # an unclear frame continues a track only while the tray is at rest: during or right after a move such a frame may be a phantom phase (blur, a fixed edge) that
            # stays put while the lattice moves on; a clear frame must re-anchor the track
            rec = [x for fr_, x in recent if fr_ >= f[i0] - 12]
            if len(rec) >= 2 and np.ptp(rec) > REST_RANGE:
                stats["skipped_moving"] += 1
                continue
            opts = feasible(cands)
            if rest_step is not None:
                opts = [o for o in opts if abs(o[0]) <= rest_step]
        if len(opts) == 1:
            c, xc, which = opts[0]
            X[i], tr[i] = X0 + c, tid
            tracks[tid]["e"] = int(f[i])
            tracks[tid]["n"] += 1
            cur = (i, X0 + c, tid, xc)
            recent.append((int(f[i]), X0 + c))
            del recent[:-8]
            stats["unique_step"] += 1
            stats["second_candidate_used"] += which == 2
            pend = []
        elif len(opts) >= 2:
            if strict[i]:
                stats["restarts_gap"] += 1
                cur = new_track(i, x1[i])
                pend = []
            else:
                stats["skipped_ambiguous"] += 1
        else:
            if not strict[i]:
                stats["skipped_infeasible"] += 1
                continue
            stats["outliers"] += 1
            pend.append(i)
            if len(pend) >= OUT_RUN:
                ok = all(abs(wrap(x1[pend[k + 1]] - x1[pend[k]])) <= VMAX * (f[pend[k + 1]] - f[pend[k]]) + TOL for k in range(len(pend) - 1))
                if ok:
                    stats["restarts_jump"] += 1
                    j0 = pend[0]
                    cur = new_track(j0, x1[j0])
                    tid = cur[2]
                    Xc, jprev = x1[j0], j0
                    for j in pend[1:]:
                        Xc = Xc + float(wrap(x1[j] - x1[jprev]))
                        jprev = j
                        X[j], tr[j] = Xc, tid
                        tracks[tid]["n"] += 1
                        tracks[tid]["e"] = int(f[j])
                    cur = (jprev, Xc, tid, x1[jprev])
                    pend = []
                else:
                    pend = pend[1:]
    return X, tr, tracks, stats


def rests(f, X, tr, min_frames=REST_MIN, rng=REST_RANGE):
    """settled rests: list of dict(track, s, e, x (median X, cells), n). A run of samples of one track whose range stays within `rng` cells and lasts at least min_frames."""
    out = []
    n = len(f)
    i = 0
    while i < n:
        if not np.isfinite(X[i]):
            i += 1
            continue
        j = i
        lo = hi = X[i]
        while j + 1 < n and np.isfinite(X[j + 1]) and tr[j + 1] == tr[i] and f[j + 1] - f[j] <= 6:
            nlo, nhi = min(lo, X[j + 1]), max(hi, X[j + 1])
            if nhi - nlo > rng:
                break
            lo, hi = nlo, nhi
            j += 1
        if f[j] - f[i] >= min_frames:
            out.append(dict(track=int(tr[i]), s=int(f[i]), e=int(f[j]), x=float(np.median(X[i:j + 1])), n=int(j - i + 1)))
        i = j + 1
    return out

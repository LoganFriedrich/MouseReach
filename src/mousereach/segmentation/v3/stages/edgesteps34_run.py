"""edgesteps 34: several areas passing FAST between two readings, followed by the tray's SHIFT in the picture = version v34a (on v33c). No person's cut is read.

Shared cause (leftover sheets v33c, the largest group: tray changes next to an area shorter than 996 frames; sheets 016, 020 by eye): near the tray end the last areas run out
in a fast burst (e.g. reading 16, then 20 about 60-80 frames later). During the burst the picture is blurred, the wall ridge is lost on most frames and moves more than half a
cell between seen frames, so the wall tracker cannot follow it (step 29/35 refuse: the unwrapped motion does not match). The tray's SHIFT between consecutive new frames is
still measurable from the whole band profile (cross-correlation), blurred or not.
Statement: between a reading n at rest (end A) and the next reading m at rest (start B), m > n + 1, no placed cut inside: X(t) = the tray's cumulative leftward shift from A,
summed over consecutive new frames, each step the shift that maximises the normalised correlation of the band's mean profile (rows of edgesteps17_wall2's band, columns mid -
1.1 cell .. mid + 3 cells) within +-SHIFT_MAX; every step's peak correlation must be at least CORR_MIN. The border n+j|n+j+1 (j = 0 .. m-n-1) is at right_a + j*pitch - X(t),
right_a = the right wall of cell n at A from the wall tracker. Accepted when X(B) matches the numbers (right_a - left_b + (m-n-1)*pitch, left_b = the left wall of cell m at B)
within a quarter cell, and each border crosses the middle once (first frame within T after which it stays within T or left until B; never left of -T and back), in order.
Each crossing is a cut. Constants fixed before scoring: CORR_MIN 0.8, SHIFT_MAX 0.6 cell, step 0.25 px; T and the quarter cell as steps 20/29.

Arguments (read from sys.argv by the runner): run | numbers13 | finalize
"""
import csv
import json
import shutil
import sys
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S

LABEL, BASE = "v34a", "v33c"
CORR_MIN = 0.8
SHIFT_MAX = 0.6
STEP = 0.25


def profile(G, g, p):
    from . import edgesteps17_wall2 as W
    y0, y1 = W.band_rows(g.slit_y, p, G.shape[0])
    x0 = max(0, int(g.mid_x - 1.1 * p))
    x1 = min(G.shape[1], int(g.mid_x + 3 * p))
    return G[y0:y1, x0:x1].mean(axis=0).astype(np.float64)


def shift_of(P0, P1, p):
    """leftward shift (px) of P1 relative to P0 and its normalised correlation"""
    n = len(P0)
    xs = np.arange(n, dtype=float)
    best = (-2.0, 0.0)
    m = int(np.ceil(SHIFT_MAX * p)) + 1
    for s in np.arange(-SHIFT_MAX * p, SHIFT_MAX * p + 1e-9, STEP):
        # P1(x) ~ P0(x + s): a leftward move by s
        lo, hi = m, n - m
        a = P0[lo:hi]
        b = np.interp(xs[lo:hi] - s, xs, P1)
        a0, b0 = a - a.mean(), b - b.mean()
        den = np.sqrt((a0 * a0).sum() * (b0 * b0).sum())
        c = float((a0 * b0).sum() / den) if den > 0 else -1.0
        if c > best[0]:
            best = (c, float(s))
    return best[1], best[0]


def resolve(vw, A, B, k):
    import cv2
    from . import edgesteps17_wall2 as W
    from . import edgesteps20_run as E20
    g, p, T = vw.g, vw.pitch, E20.T_PX
    _, ua, _ = vw.window(A, A)
    _, ub, _ = vw.window(B, B)
    if not (np.isfinite(ua[0]) and np.isfinite(ub[0])):
        return None, "the wall is not seen at the ends"
    right_a = ua[0] if ua[0] > 0 else ua[0] + p
    left_b = ub[0] if ub[0] < 0 else ub[0] - p
    vw.cap.set(cv2.CAP_PROP_POS_FRAMES, A)
    X = np.zeros(B - A + 1)
    prevG = prevP = None
    for i in range(B - A + 1):
        ok, im = vw.cap.read()
        if not ok:
            return None, "video ends"
        G = W.gray(im[: int(g.slit_y + W.BAND_BOT * p) + 2])
        if prevG is not None and float(np.abs(G[::4, ::4] - prevG[::4, ::4]).max()) < 1.0:
            X[i] = X[i - 1]
            continue
        P = profile(G, g, p)
        if prevP is None:
            X[i] = 0.0
        else:
            s, c = shift_of(prevP, P, p)
            if c < CORR_MIN:
                return None, "the shift is not measurable at frame %d (correlation %.2f)" % (A + i, c)
            X[i] = X[i - 1] + s
        prevG, prevP = G, P
    need = right_a - left_b + (k - 1) * p
    if abs(X[-1] - need) > 0.25 * p:
        return None, "the shift %.1f px does not match %d areas (%.1f px)" % (X[-1], k, need)
    cuts = []
    for j in range(k):
        b = right_a + j * p - X
        f = None
        for i in range(len(b)):
            if b[i] <= T and np.all(b[i:] <= T):
                f = i
                break
        if f is None:
            return None, "border %d never stays past the middle" % (j + 1)
        if np.any(b[:f] < -T):
            return None, "border %d passes back" % (j + 1)
        cuts.append(A + f)
    if any(c2 <= c1 for c1, c2 in zip(cuts, cuts[1:])):
        return None, "the crossings are not in order"
    return cuts, "%d crossings from the tray's shift (%.1f px over %d frames)" % (k, X[-1], B - A)


def one(args):
    video, rec = args
    try:
        EC.below_normal()
        from . import edgesteps17_wall2 as W
        from . import edgesteps33_run as E33
        from ..edge_crossing.signals import Geometry
        chain = json.loads((S.OUT / "_chain" / BASE / (video + ".json")).read_text(encoding="utf-8"))
        placed = [q["frame"] for q in chain["placed"]]
        d = E33.runs_of(video)
        if not d:
            return []
        R = sorted([r for r in d["runs"] if r["decided"]], key=lambda r: r["start"])
        wins = []
        for r1, r2 in zip(R, R[1:]):
            n, m = int(r1["read"]), int(r2["read"])
            A, B = int(r1["end"]), int(r2["start"])
            if m > n + 1 and m - n <= 5 and not any(A <= f <= B for f in placed) and B - A <= 3000:
                wins.append((A, B, n, m))
        if not wins:
            return []
        vw = W.VideoWall(rec, Geometry(EC.get_pose(video, rec["pose_path"])))
        out, res = [], None
        try:
            for A, B, n, m in wins:
                cuts, why = resolve(vw, A, B, m - n)
                out.append(dict(video=video, A=A, B=B, n=n, m=m, accepted=cuts is not None, cuts=cuts, reason=why))
                if cuts:
                    if res is None:
                        res = json.loads(json.dumps(chain))
                    for j, f in enumerate(cuts):
                        res["placed"].append(dict(frame=int(f), check="36_fast_areas_by_shift", role="interior", note="%s; %d of %d" % (why, j + 1, m - n), bracket=[A, B]))
        finally:
            vw.close()
        if res is not None:
            from ..edge_crossing import driver6 as D6
            res["placed"].sort(key=lambda q: q["frame"])
            res["stretches"] = D6.stretches(res)
            op = S.OUT / "_chain" / (LABEL + "0") / (video + ".json")
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res), encoding="utf-8")
        return out
    except Exception:
        return [dict(video=video, accepted=False, reason="ERROR " + traceback.format_exc()[-300:])]


def cmd_run():
    from . import edgesteps16_run as R16
    jobs = [(r["video"], r) for r in S.trusted() if (S.OUT / "_chain" / BASE / (r["video"] + ".json")).exists()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(one, jobs, chunksize=4):
            rows += rr
    with open(S.OUT / ("step36_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "A", "B", "n", "m", "accepted", "cuts", "reason"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(S.OUT / ("step18_brackets_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "place_outcome", "accepted", "frame", "A", "B", "nL", "nR", "gap", "on_frames"])
        for r in rows:
            if r.get("accepted"):
                for j, f in enumerate(r["cuts"]):
                    w.writerow([r["video"], "bracket", "True", f, r["A"], r["B"], r["n"] + j, r["n"] + j + 1, "", ""])
    print("windows %d, accepted %d, cuts %d" % (len(rows), sum(bool(r.get("accepted")) for r in rows), sum(len(r["cuts"]) for r in rows if r.get("accepted"))))
    for r in rows:
        print("  ", r["video"], r.get("A"), r.get("B"), r.get("n"), r.get("m"), r.get("accepted"), r.get("cuts"), r["reason"][:110])


def cmd_numbers13():
    sys.argv += ["--label", LABEL]
    from . import edgesteps33_run as E33
    E33.LABEL = LABEL
    E33.cmd_numbers13()


def cmd_finalize():
    changed = {p.stem for p in (S.OUT / "_chain" / (LABEL + "0")).glob("*.json")}
    dc, dn = S.OUT / "_chain" / LABEL, S.OUT / "_numbers" / LABEL
    dc.mkdir(parents=True, exist_ok=True)
    dn.mkdir(parents=True, exist_ok=True)
    for p in (S.OUT / "_chain" / BASE).glob("*.json"):
        v = p.stem
        if v in changed:
            shutil.copyfile(S.OUT / "_chain" / (LABEL + "1") / (v + ".json"), dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / (LABEL + "2") / (v + ".json"), dn / (v + ".json"))
        else:
            shutil.copyfile(p, dc / (v + ".json"))
            shutil.copyfile(S.OUT / "_numbers" / BASE / (v + ".json"), dn / (v + ".json"))
    print("videos with a new cut", len(changed))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    {"run": cmd_run, "numbers13": cmd_numbers13, "finalize": cmd_finalize}[sys.argv[1]]()


if __name__ == "__main__":
    stage_main()

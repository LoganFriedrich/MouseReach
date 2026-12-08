"""edgesteps 17 (second tracker, v17b wall): the wall between two cells found as a VERTICAL line over the whole cell height, in the picture only.
Seen on tiles of random frames (no cut) on dark, light, black and the usual trays: the wall top between two cells is a LIGHT vertical ridge over the whole cell height (the
cells beside it are darker); a dark-bar search finds the dark floor between bright pellets on light trays instead. So the comb looks for the ridge that stays bright at a LOW
percentile over the band rows (pellets and digits are bright or dark in only some rows).

Placement (no corner point): the slit middle x = midpoint of the fixed points BOXL and BOXR; the slit line y = their mean y. The cell band of the strand being run lies just
below the slit line. Rows of the band: slit_y + BAND_TOP * p .. slit_y + BAND_BOT * p, p = the lattice pitch of the video.
Pitch (from the picture): on frames sampled through the video, the mean gray profile of a provisional band (slit_y + 8 .. slit_y + 48 px, columns mid - 46 .. mid + 126) is autocorrelated; the pitch is the lag
of the highest autocorrelation peak between 28 and 64 px; median over the sampled frames.
Per frame: P(x) = the WALL_PCT-th percentile of the gray value over the band rows in column x (a wall column is bright over the whole cell height, so it stays bright at a low
percentile; pellets are bright in only some rows). Only columns from mid - LEFT_P * p to mid + RIGHT_P * p are used (left of that sits the
bright square fixed to the box). The lattice phase a is the one maximising the mean of P at a + k p (comb, 0.25 px steps, linear interpolation); u = signed distance from the
slit middle to the nearest comb tooth (positive right). Seen when the comb is brighter than the median of P by at least MIN_CONTRAST of that median AND at least MIN_TEETH teeth are
individually brighter than the median by half of that. Repeated frames reuse the previous value.
Limits scaled to the pitch: H = 0.10 p (crossing hysteresis and the "on the middle" band). Other limits as edgesteps17_wall (40 frames on the middle, unseen gap 20, view share 0.6).
All constants fixed before any cut was looked at (from the geometry of the tiles of random frames).
"""
from .. import run_env
import numpy as np

from . import cutkey_lib as K

BAND_TOP, BAND_BOT = 0.20, 1.25
WALL_PCT = 20
LEFT_P, RIGHT_P = 1.1, 3.0
MIN_CONTRAST = 0.12
MIN_TEETH = 3
H_P = 0.10
ON_MAX = 40
MAX_UNSEEN = 20
GAP_MOVE_P = 0.10
VIS_MIN = 0.6
NAME = "17_pixel_wall_passage"


def mp4_of(rec):
    return run_env.video_path()


def gray(im):
    """v53a speed: the sum of the three uint8 channels is an exact integer (uint16), divided in float32 by 3 = numpy's float32 mean over 3 values (bit for bit; see check_mean3.py)"""
    s = im[..., 0].astype(np.uint16)
    s += im[..., 1]
    s += im[..., 2]
    return s.astype(np.float32) / np.float32(3)


def autocorr_pitch(prof):
    x = prof - prof.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = 28, 64
    seg = ac[lo:hi + 1]
    k = int(np.argmax(seg))
    if k == 0 or k == len(seg) - 1 or seg[k] < 0.2:
        return None
    # parabolic refinement
    a, b, c = seg[k - 1], seg[k], seg[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den != 0 else 0.0
    return lo + k + off


def band_rows(slit_y, p, H):
    y0 = int(round(slit_y + BAND_TOP * p))
    y1 = int(round(slit_y + BAND_BOT * p))
    return max(0, y0), min(H, y1)


def wall_u_im(im, R, mid_x, slit_y, p):
    """wall_u(gray(im[:R]), ...) without making the grey picture of the whole frame: the band and the columns wall_u takes from it are the same elements (same values: mean3), the rest is
    wall_u's own code. R = the number of rows gray was given."""
    Hh = min(R, im.shape[0])
    y0, y1 = band_rows(slit_y, p, Hh)
    x0 = max(1, int(mid_x - LEFT_P * p))
    x1 = min(im.shape[1] - 2, int(mid_x + RIGHT_P * p))
    s = im[y0:y1, x0 - 1:x1 + 2, 0].astype(np.uint16)
    s += im[y0:y1, x0 - 1:x1 + 2, 1]
    s += im[y0:y1, x0 - 1:x1 + 2, 2]
    Gb = s.astype(np.float32) / np.float32(3)
    Pc = np.percentile(Gb, WALL_PCT, axis=0)
    P = (Pc[:-2] + Pc[1:-1] + Pc[2:]) / 3.0                       # columns x0..x1
    xs = np.arange(x0, x1 + 1)
    med = float(np.median(P))
    if med <= 1:
        return np.nan, False, 0.0
    a_all = np.arange(0.0, p, 0.25)
    kk = np.arange(0, int((x1 - x0) / p) + 1)
    T = x0 + a_all[:, None] + p * kk[None, :]
    M = T <= x1
    V = np.interp(T.ravel(), xs, P).reshape(T.shape)
    cnt = M.sum(axis=1)
    mean = np.where(cnt >= MIN_TEETH, (V * M).sum(axis=1) / np.maximum(cnt, 1), -np.inf)
    j = int(np.argmax(mean))
    if not np.isfinite(mean[j]):
        return np.nan, False, 0.0
    m, a, v = float(mean[j]), float(a_all[j]), V[j][M[j]]
    con = (m - med) / med
    teeth = int(np.sum(v >= med * (1 + MIN_CONTRAST / 2)))
    seen = con >= MIN_CONTRAST and teeth >= MIN_TEETH
    ph = x0 + a
    u = ((ph - mid_x + p / 2.0) % p) - p / 2.0
    return float(u), bool(seen), float(con)


def wall_u(G, mid_x, slit_y, p):
    """-> (u, seen, contrast) for one gray frame"""
    y0, y1 = band_rows(slit_y, p, G.shape[0])
    x0 = max(1, int(mid_x - LEFT_P * p))
    x1 = min(G.shape[1] - 2, int(mid_x + RIGHT_P * p))
    # only the used columns (plus one each side for the 3-column smoothing): same values as smoothing the full row
    Pc = np.percentile(G[y0:y1, x0 - 1:x1 + 2], WALL_PCT, axis=0)
    P = (Pc[:-2] + Pc[1:-1] + Pc[2:]) / 3.0                       # columns x0..x1
    xs = np.arange(x0, x1 + 1)
    med = float(np.median(P))
    if med <= 1:
        return np.nan, False, 0.0
    a_all = np.arange(0.0, p, 0.25)
    kk = np.arange(0, int((x1 - x0) / p) + 1)
    T = x0 + a_all[:, None] + p * kk[None, :]
    M = T <= x1
    V = np.interp(T.ravel(), xs, P).reshape(T.shape)
    cnt = M.sum(axis=1)
    mean = np.where(cnt >= MIN_TEETH, (V * M).sum(axis=1) / np.maximum(cnt, 1), -np.inf)
    j = int(np.argmax(mean))                                       # first maximum, as the loop's strict '>'
    if not np.isfinite(mean[j]):
        return np.nan, False, 0.0
    m, a, v = float(mean[j]), float(a_all[j]), V[j][M[j]]
    con = (m - med) / med
    teeth = int(np.sum(v >= med * (1 + MIN_CONTRAST / 2)))
    seen = con >= MIN_CONTRAST and teeth >= MIN_TEETH
    ph = x0 + a
    u = ((ph - mid_x + p / 2.0) % p) - p / 2.0
    return float(u), bool(seen), float(con)


class VideoWall:
    def __init__(self, rec, g):
        import cv2
        self.g = g
        self.cap = cv2.VideoCapture(mp4_of(rec))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ps = []
        for f in np.linspace(300, max(400, self.n - 300), 25).astype(int):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, im = self.cap.read()
            if not ok:
                continue
            G = gray(im)
            y0, y1 = int(round(g.slit_y + 8)), int(round(g.slit_y + 48))
            xa, xb = max(0, int(g.mid_x - 46)), min(G.shape[1], int(g.mid_x + 126))      # the band's columns for a 42 px pitch (LEFT_P, RIGHT_P)
            prof = G[y0:y1, xa:xb].mean(axis=0)
            pp = autocorr_pitch(prof)
            if pp is not None:
                ps.append(pp)
        self.pitch = float(np.median(ps)) if len(ps) >= 5 else float("nan")
        self.H = H_P * self.pitch
        self.ruler_eq = self.pitch      # the limits are in pitch units

    def window(self, lo, hi):
        import cv2
        lo, hi = max(0, int(lo)), min(self.n, int(hi) + 1)
        n = hi - lo
        u = np.full(n, np.nan)
        con = np.zeros(n)
        if not np.isfinite(self.pitch):
            return lo, u, np.full(n, np.nan)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        prev = None
        R = int(self.g.slit_y + BAND_BOT * self.pitch) + 2      # rows down to the band's bottom only
        for i in range(n):
            ok, im = self.cap.read()
            if not ok:
                break
            Gs = gray(im[:R:4, ::4])          # = gray(im[:R])[::4, ::4]
            if prev is not None and i > 0 and float(np.abs(Gs - prev).max()) < 1.0:
                u[i], con[i] = u[i - 1], con[i - 1]
            else:
                uu, seen, c = wall_u_im(im, R, self.g.mid_x, self.g.slit_y, self.pitch)
                u[i] = uu if seen else np.nan
                con[i] = c
            prev = Gs
        return lo, u, np.full(n, self.pitch)

    def close(self):
        self.cap.release()


def crossings(u, pitch, f0, H):
    return K.crossings(u, pitch, f0, H=H)


def resolve(vw, A, B, margin=30):
    """as edgesteps17_wall.resolve, with the limits in pitch units"""
    lo, u, pitch = vw.window(A - margin, B + margin)
    H = vw.H
    t = np.arange(lo, lo + len(u))
    inb = (t >= A) & (t <= B)
    cr = [c for c in crossings(u, pitch, lo, H) if A <= c["frame"] <= B]
    L = [c for c in cr if c["dir"] == "left"]
    Rt = [c for c in cr if c["dir"] == "right"]
    fin = np.isfinite(u)
    on = int(np.sum(inb & fin & (np.abs(u) <= H)))
    valid = float(np.mean(fin[inb])) if inb.any() else 0.0
    out = dict(accepted=False, frame=None, n_left=len(L), n_right=len(Rt), on_frames=on, valid_share=round(valid, 3), gap=None,
               crossings=" ".join("%s%d" % (c["dir"][0], c["frame"]) for c in cr), H_px=round(H, 2))
    hidden = []
    idx = np.flatnonzero(fin & inb)
    for a_, b_ in zip(idx[:-1], idx[1:]):
        if b_ - a_ - 1 >= MAX_UNSEEN:
            p = vw.pitch
            d = ((u[b_] - u[a_] + p / 2.0) % p) - p / 2.0
            if abs(d) > GAP_MOVE_P * p:
                hidden.append((int(t[a_]), int(t[b_])))
    if idx.size == 0:
        out.update(kind="untracked", reason="the wall is not seen in the window")
        return out
    if len(L) == 0 and len(Rt) == 0:
        out.update(kind="none", reason="no passage of the middle seen in the window")
        return out
    if len(L) != 1 or Rt:
        out.update(kind="several", reason="the wall crosses the middle more than once (%s)" % out["crossings"])
        return out
    c = L[0]
    out["gap"] = c["gap"]
    f = c["frame"]
    k = f - lo
    vis = float(np.mean(fin[max(0, k - 8):k + 9]))
    if c["gap"] >= MAX_UNSEEN or vis < VIS_MIN:
        out.update(kind="unseen", reason="the passage is not seen (gap %d frames, seen share around it %.2f)" % (c["gap"], vis))
        return out
    if on > ON_MAX:
        out.update(kind="on_middle", reason="the wall rests on the middle (%d frames within 0.10 pitch)" % on)
        return out
    if hidden:
        out.update(kind="hidden", reason="an unseen stretch hides motion: %s" % hidden[:3])
        return out
    out.update(accepted=True, frame=int(f), kind="one passage",
               reason="the wall (vertical dark line, pixels) passes the slit middle once, leftward, at %d (unseen gap %d, %d frames on the middle)" % (f, c["gap"], on))
    return out

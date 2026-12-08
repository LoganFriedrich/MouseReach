"""cutkey: the pixel answer key for segment cuts - tray tracking from the video image, independent of the segmenter and of
the SA corner pose points.

What is measured: in a strip of the image just below the slit (rows STRIP_Y0..STRIP_Y1, the upper band of the cell row nearest the
slit) the dividers between scoring areas are the darkest, narrow, vertical bars. In every new frame they are located (dark runs),
a lattice (pitch, phase) is fitted to them, and u(t) = the signed horizontal distance from the slit middle to the nearest divider
(positive = divider right of the middle). The tray slides left, so u falls; a CROSSING is the first frame at which u is at or left of
zero after being right of it. Frames where fewer than 3 dividers are found have no u (nothing is interpolated through them).
The slit middle is the midpoint of the fixed points BOXL and BOXR (pose, fixed points only; checked against the visible slit on
contact sheets). No SA corner point, no segmenter output and no person's frame is used to find a crossing.

Pixels remain here (the strip, a dark threshold relative to the strip's median); the pitch is measured per frame, not assumed.
"""
import numpy as np

STRIP_Y0, STRIP_Y1 = 412, 424
STRIP_X0, STRIP_X1 = 120, 478
PITCH_LO, PITCH_HI = 28.0, 64.0


def crossings(u, pitch, f0, H=6.0, max_gap=6):
    """crossings of the slit middle with hysteresis: the nearest divider must be more than H px on one side and then more than H px on
    the other (jitter around zero is not a crossing). Leftward = from right to left. The frame is the first frame at or left of zero
    (leftward) / right of zero (rightward) after the last frame on the old side. -> list of dict(frame, dir, gap, frac, frame_prev)."""
    out = []
    side = 0
    last_old = None          # index of the last frame confidently on `side`
    for i in range(len(u)):
        if not np.isfinite(u[i]):
            continue
        p = pitch[i] if np.isfinite(pitch[i]) else 43.0
        s = 1 if u[i] > H else (-1 if u[i] < -H else 0)
        if s == 0:
            continue
        if side == 0:
            side, last_old = s, i
            continue
        if s == side:
            last_old = i
            continue
        # flipped: continuity (not a wrap of the lattice)
        if abs(u[i] - u[last_old]) >= p / 2.0:
            side, last_old = s, i
            continue
        k = last_old + 1
        if side > 0:
            while k < i and not (np.isfinite(u[k]) and u[k] <= 0):
                k += 1
        else:
            while k < i and not (np.isfinite(u[k]) and u[k] > 0):
                k += 1
        a, b = u[last_old], u[k]
        nan_between = int(np.sum(~np.isfinite(u[last_old:i + 1])))
        out.append(dict(frame=f0 + k, dir=("left" if side > 0 else "right"), gap=nan_between, frame_prev=f0 + last_old,
                        frac=float(abs(a) / (abs(a) + abs(b))) if (abs(a) + abs(b)) > 0 else 0.0))
        side, last_old = s, i
    return out

"""The one renderer: the two standard pictures of an item (case or control alike) and every extra look a checker asks for.

    render_item   close-up rows of the active scoring area with the pose points (rows around the candidate reaches, across the moment the pose
                  model first finds the pillar bare, before / start / later / end) and a wide picture of the whole tray at 6 moments.
    render_look   any frames of the item's segment (plus 2 s either side) at a view and zoom the checker chooses: "look as needed" is what made
                  the checkers accurate.
    payload_parts a picture as it is sent to a provider: cut between rows so no part is taller than the limit, encoded as JPEG.

Cases and controls go through the same code and come out unmarked. No picture and no message carries a file or animal name. The layout is
ported unchanged from the pilot (build_batches.py, look.py); LAYOUT_VERSION is part of the prompt hash, so a change here ends every model's
qualification until it is gated again.

ASCII-only text.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LAYOUT_VERSION = "pilot-2026-12-21/1"
LOOK_MARGIN = 120                      # frames a look may reach outside the segment (2 s at 60 frames/s)
VIEWS = ("sa", "tray", "box")
# most frames one look picture can hold, per view and zoom (beyond it the tiles are too many to read)
LOOK_MAX = {"sa": {1: 40, 2: 12, 3: 6}, "box": {1: 40, 2: 12, 3: 6}, "tray": {1: 8, 2: 3, 3: 2}}
DOTS = [("Pellet", (0, 0, 255)), ("Pillar", (255, 0, 255)), ("RightHand", (0, 170, 0)), ("RHLeft", (0, 170, 0)),
        ("RHOut", (0, 170, 0)), ("RHRight", (0, 170, 0)), ("SATL", (0, 140, 255)), ("SATR", (0, 140, 255)),
        ("SABL", (0, 140, 255)), ("SABR", (0, 140, 255))]
_PARTS = ("Pellet", "Pillar", "RightHand", "RHLeft", "RHOut", "RHRight", "SATL", "SATR", "SABL", "SABR", "BOXL")


class PictureError(Exception):
    """An item cannot be pictured (the words say why); it is left out of the batch, never shown half."""


class LookRefused(Exception):
    """A look that cannot be made as asked; the words go back to the checker so it can ask again."""


def find_pose(folder, video: str, contains=()) -> Path:
    """The video's pose table: ``<video>DLC*.h5`` in ``folder``, not a filtered one; ``contains`` narrows it when there are several."""
    hs = [p for p in Path(folder).glob(video + "DLC*.h5") if "filtered" not in p.name.lower() and all(w in p.name for w in contains)]
    if len(hs) != 1:
        raise PictureError("pose files found: %d (one is needed)" % len(hs))
    return hs[0]


def load_pose(path):
    from mousereach.review.triage_answers import read_pose
    P = read_pose([Path(path)])
    if P is None or "Pellet_x" not in P.columns:
        raise PictureError("the pose file cannot be read")
    return P


def departure(P, sf: int, ef: int, u: float):
    """Pose guess of the frame the pellet leaves its pillar (it only chooses which frames are shown)."""
    import numpy as np
    a0, b0 = sf + 20, min(len(P), ef) - 30
    if b0 - a0 < 60:
        return None
    lk = (P["Pillar_likelihood"].to_numpy(float)[a0:b0] >= 0.9).astype(float)
    c = np.convolve(lk, np.ones(30))[29:]
    i = np.flatnonzero((lk > 0) & (c >= 24))
    if len(i):
        return a0 + int(i[0])
    pl = P["Pellet_likelihood"].to_numpy(float)[a0:b0] >= 0.9
    x, y = P["Pellet_x"].to_numpy(float)[a0:b0], P["Pellet_y"].to_numpy(float)[a0:b0]
    e = pl[:90]
    if e.sum() < 10:
        return None
    on = pl & (np.hypot(x - np.median(x[:90][e]), y - np.median(y[:90][e])) < 0.25 * u)
    last = int(np.flatnonzero(on)[-1])
    return a0 + last + 1 if last < len(on) - 5 else None


def _grab(mp4, frames) -> Dict[int, "object"]:
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    G, pos = {}, -10 ** 9
    try:
        for f in frames:
            if not (0 <= f - pos <= 120):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                pos = f
            while pos < f:
                cap.grab()
                pos += 1
            ok, im = cap.read()
            pos += 1
            if ok:
                G[f] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    return G


def _png(im) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", im, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise PictureError("the picture could not be encoded")
    return buf.tobytes()


def render_item(item: dict, out_dir, prefix: str, pose_contains=()) -> dict:
    """Picture one segment. ``item``: video, dir (the folder holding <video>.mp4, <video>_reaches.json and the pose file), sf (the segment's
    first frame), optionally pose (the pose file's name). Writes <prefix>_closeup.png, <prefix>_wide.png and <prefix>_pose.npz into ``out_dir``
    and returns the meta a look needs: sf, ef, departure, reaches, cx, cy, u, mp4. Raises PictureError."""
    import json
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    v, d, sf = item["video"], Path(item["dir"]), int(item["sf"])
    h5 = d / item["pose"] if item.get("pose") else find_pose(d, v, pose_contains)
    try:
        with open(d / (v + "_reaches.json"), encoding="utf-8") as f:
            J = json.load(f)
    except (OSError, ValueError) as e:
        raise PictureError("the reaches file cannot be read (%s)" % type(e).__name__)
    P = load_pose(h5)
    sg = [s for s in J["segments"] if int(s["start_frame"]) == sf]
    if len(sg) != 1:
        raise PictureError("segment not in reaches file")
    ef = int(sg[0]["end_frame"])
    u = float(sg[0].get("ruler_pixels") or np.nan)
    if not np.isfinite(u):
        u = float(np.nanmedian([float(s.get("ruler_pixels") or np.nan) for s in J["segments"]]))
    if not np.isfinite(u):
        raise PictureError("the reaches file gives no ruler length")
    allr = sorted({(int(r["start_frame"]), int(r["end_frame"])) for s in J["segments"] for r in s["reaches"]})
    reaches = [r for r in allr if sf - 30 <= r[0] <= ef]
    name = {r: "R%d" % (k + 1) for k, r in enumerate(reaches)}
    n = len(P)
    fr0, fr1 = max(0, sf - 30), min(n - 1, ef)
    if fr1 - fr0 < 120:
        raise PictureError("segment too short to show")
    col = {c: P[c].to_numpy(float) for c in P.columns if c.split("_")[0] in _PARTS}
    if any(p + "_x" not in col for p in _PARTS):
        raise PictureError("the pose file lacks a point the pictures need")
    w = slice(fr0, fr1 + 1)
    # one fixed crop centre per segment: the confident pillar (seen once bare), else the early pellet on it
    lk = col["Pillar_likelihood"][w] >= 0.9
    if lk.sum() >= 30:
        cx, cy = float(np.median(col["Pillar_x"][w][lk])), float(np.median(col["Pillar_y"][w][lk]))
    else:
        pl = col["Pellet_likelihood"][w] >= 0.9
        i = np.flatnonzero(pl)[:300]
        if len(i):
            cx, cy = float(np.median(col["Pellet_x"][w][i])), float(np.median(col["Pellet_y"][w][i]))
        else:
            cx, cy = float(np.median(col["Pillar_x"][w])), float(np.median(col["Pillar_y"][w]))
    sx = col["SATL_x"][w]
    good = col["SATL_likelihood"][w] >= 0.9
    steady = (np.abs(sx - np.median(sx[good])) < 0.15 * u) & good if good.sum() > 30 else np.ones(len(sx), bool)
    paw = np.zeros(len(sx), bool)
    for h in ("RightHand", "RHLeft", "RHOut", "RHRight"):
        paw |= (col[h + "_likelihood"][w] >= 0.8) & (col[h + "_y"][w] > col["BOXL_y"][w] - 0.1 * u)
    ok = steady & ~paw
    cl = lambda f: int(min(fr1, max(fr0, f)))

    def free(f, lo=fr0, hi=fr1, reach=90):
        """Nearest frame to f (within reach, inside lo..hi) with a still tray and no paw out; else f."""
        f = cl(f)
        a, b = max(fr0, lo, f - reach), min(fr1, hi, f + reach)
        i = np.flatnonzero(ok[a - fr0:b - fr0 + 1]) + a
        return int(i[np.argmin(np.abs(i - f))]) if len(i) else f

    dep = departure(P, sf, ef, u)
    if dep is not None:
        before = [r for r in reaches if r[0] <= dep + 3]
        cand = sorted(before, key=lambda r: max(0, dep - r[1]))[:3]
        if len(cand) < 3:
            cand += sorted([r for r in reaches if r not in cand], key=lambda r: abs(r[0] - dep))[:3 - len(cand)]
    else:
        cand = sorted(reaches, key=lambda r: r[0] - r[1])[:3]     # the longest reaches
    cand = sorted(cand)
    start = free(sf + 20, sf, fr1, 200)
    end = free(fr1 - 20, sf, fr1, 400)
    rows = []
    for a, b in cand:
        mid = [int(round(x)) for x in np.linspace(a, b, 4)]
        rows.append(("Around reach %s (frames %d-%d)" % (name[(a, b)], a, b),
                     [(cl(a - 6), "before"), (cl(a - 2), "before")] + [(cl(f), "during") for f in mid] +
                     [(cl(b + 2), "right after"), (cl(b + 6), "right after")]))
    if dep is not None:
        rows.append(("Across the moment the pose model first finds the pillar bare (about frame %d; a guess)" % dep,
                     [(cl(dep + o), "%+d frames" % o) for o in (-12, -8, -5, -3, -1, 0, 2, 5)]))
        m = (dep + end) // 2
        later = [(free(dep + 60, dep), "about 1 s later"), (free(dep + 180, dep), "about 3 s later"),
                 (free(m, dep), "middle of the rest"), (free((m + end) // 2, dep), "later"),
                 (free(end - 60, dep), "near the end")]
    else:
        rows.append(("Frames spread over the segment (the pose model finds no moment at which the pillar becomes bare)",
                     [(free(int(round(x))), "spread") for x in np.linspace(sf + 60, end - 30, 8)]))
        later = [(free(sf + (end - sf) * k // 6), "%d/6 of the segment" % k) for k in (1, 2, 3, 4, 5)]
    rows.append(("Before and after: just before the segment starts, its start, then later frames and its end",
                 [(max(0, sf - 10), "just before the segment"), (start, "segment start")] + later + [(end, "segment end")]))
    if dep is not None:
        wide = [(free(dep - 90, sf, max(sf, dep - 1)), "before"), (cl(dep - 12), "just before"),
                (free(dep + 45, dep), "after"), (free(dep + 180, dep), "after"),
                (free(end - 90, dep), "near the end"), (end, "segment end")]
    else:
        wide = [(start, "segment start"), (free(sf + (end - sf) // 4), "1/4"), (free(sf + (end - sf) // 2), "1/2"),
                (free(sf + 3 * (end - sf) // 4), "3/4"), (free(end - 90), "near the end"), (end, "segment end")]

    need = sorted({f for _, fl in rows for f, _ in fl} | {f for f, _ in wide})
    mp4 = d / (v + ".mp4")
    G = _grab(mp4, need)
    if len(G) < 0.9 * len(need):
        raise PictureError("frames could not be read")

    F = cv2.FONT_HERSHEY_SIMPLEX
    XH, YU, YD = 0.85, 1.35, 1.25
    TW = 236
    K = TW / (2 * XH * u)
    TH = int(round((YU + YD) * u * K))
    ox, oy = cx - XH * u, cy - YU * u
    out_rows = []
    for k, (title, fl) in enumerate(rows, 1):
        tiles = []
        for f, lab in fl:
            if f in G:
                M = np.float32([[K, 0, -ox * K], [0, K, -oy * K]])
                t = cv2.cvtColor(cv2.warpAffine(G[f], M, (TW, TH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_GRAY2BGR)
                for part, c in DOTS:
                    l = col[part + "_likelihood"][f]
                    X, Y = int(round((col[part + "_x"][f] - ox) * K)), int(round((col[part + "_y"][f] - oy) * K))
                    if 0 <= X < TW and 0 <= Y < TH and (l >= 0.5 or part in ("Pellet", "Pillar")):
                        cv2.circle(t, (X, Y), 4, c, -1 if l >= 0.5 else 1, cv2.LINE_AA)
            else:
                t = np.zeros((TH, TW, 3), np.uint8)
            rk = [name[r] for r in reaches if r[0] <= f <= r[1]]
            head = np.full((42, TW, 3), 255, np.uint8)
            cv2.putText(head, "f%d%s" % (f, "  in " + rk[0] if rk else ""), (3, 17), F, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(head, lab, (3, 36), F, 0.48, (0, 0, 160), 1, cv2.LINE_AA)
            tiles += [np.vstack([head, t]), np.full((TH + 42, 6, 3), 255, np.uint8)]
        row = np.hstack(tiles[:-1])
        hd = np.full((30, row.shape[1], 3), 210, np.uint8)
        cv2.putText(hd, "Row %d. %s" % (k, title), (6, 21), F, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        out_rows.append(np.vstack([hd, row, np.full((8, row.shape[1], 3), 255, np.uint8)]))
    W = out_rows[0].shape[1]
    leg = np.full((30, W, 3), 255, np.uint8)
    cv2.putText(leg, "Pose guesses (can be wrong): red = Pellet, magenta = Pillar (ring = low confidence), green = paw, orange = scoring-area corners",
                (6, 21), F, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / (prefix + "_closeup.png")).write_bytes(_png(np.vstack([leg] + out_rows)))
    fw = next(iter(G.values())).shape[1]
    Z = 2
    WH = int(round(3.4 * u * Z))
    wt = []
    for f, lab in wide:
        M = np.float32([[Z, 0, 0], [0, Z, -(cy - 1.7 * u) * Z]])
        t = cv2.warpAffine(G[f], M, (fw * Z, WH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) if f in G else np.zeros((WH, fw * Z), np.uint8)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        head = np.full((34, t.shape[1], 3), 255, np.uint8)
        rk = [name[r] for r in reaches if r[0] <= f <= r[1]]
        cv2.putText(head, "f%d  %s%s" % (f, lab, "  in " + rk[0] if rk else ""), (6, 23), F, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(head, (int(round(cx * Z)), 22), (0, 0, 220), cv2.MARKER_TRIANGLE_DOWN, 18, 3)
        wt.append(np.vstack([head, t]))
    sep = np.full((wt[0].shape[0], 10, 3), 0, np.uint8)
    grid = [np.hstack([wt[i], sep, wt[i + 1]]) for i in (0, 2, 4)]
    hb = np.full((32, grid[0].shape[1], 3), 210, np.uint8)
    cv2.putText(hb, "Whole tray at 6 moments (read left to right, then down). The red triangle marks the active scoring area.",
                (6, 22), F, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    gap = np.full((8, grid[0].shape[1], 3), 0, np.uint8)
    (out_dir / (prefix + "_wide.png")).write_bytes(_png(np.vstack([hb, grid[0], gap, grid[1], gap, grid[2]])))
    lo, hi = max(0, sf - LOOK_MARGIN), min(n - 1, ef + LOOK_MARGIN)
    np.savez(out_dir / (prefix + "_pose.npz"), lo=lo, **{part + "_" + q: col[part + "_" + q][lo:hi + 1] for part, _ in DOTS for q in ("x", "y", "likelihood")})
    return dict(sf=sf, ef=ef, departure=dep, reaches=[[a, b] for a, b in reaches], cx=cx, cy=cy, u=u, mp4=str(mp4))


def look_frames(sf: int, ef: int, frames: str, step: int, view: str, zoom: int, max_tiles: int) -> Tuple[List[int], int, int, int]:
    """The frames one look shows: ``(frames, first, last, step)``. Raises LookRefused with words the checker can act on."""
    if view not in VIEWS:
        raise LookRefused("view must be one of: sa, tray, box")
    if zoom not in (1, 2, 3):
        raise LookRefused("zoom must be 1, 2 or 3")
    lo, hi = max(0, sf - LOOK_MARGIN), ef + LOOK_MARGIN
    try:
        text = str(frames).strip()
        fa, fb = (int(x) for x in text.split("-")) if "-" in text else (int(text), int(text))
    except ValueError:
        raise LookRefused("frames must be like 12340-12360")
    fa, fb = max(lo, fa), min(hi, fb)
    if fb < fa:
        raise LookRefused("frames outside this item: allowed %d-%d" % (lo, hi))
    maxn = min(LOOK_MAX[view][zoom], max(1, int(max_tiles)))
    step = int(step or 0) or max(1, -(-(fb - fa + 1) // maxn))
    fr = list(range(fa, fb + 1, step))
    if len(fr) > maxn:
        raise LookRefused("%d frames asked, at most %d in one picture at this view and zoom: use step %d or a shorter range"
                          % (len(fr), maxn, -(-(fb - fa + 1) // maxn)))
    return fr, fa, fb, step


def render_look(key_item: dict, pose_npz, frames: str, step: int = 0, view: str = "sa", zoom: int = 1, points: bool = True,
                max_tiles: int = 40) -> Tuple[bytes, dict]:
    """One extra picture of an item: ``(png bytes, {"first", "last", "step", "tiles"})``. ``key_item`` is the item's key record (sf, ef,
    reaches, cx, cy, u, mp4). Raises LookRefused."""
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    sf, ef = int(key_item["sf"]), int(key_item["ef"])
    fr, fa, fb, step = look_frames(sf, ef, frames, step, view, zoom, max_tiles)
    Z = zoom
    per_row = {"sa": 8 // Z if Z < 3 else 3, "box": 8 // Z if Z < 3 else 3, "tray": 2 if Z == 1 else 1}[view]
    cx, cy, u = float(key_item["cx"]), float(key_item["cy"]), float(key_item["u"])
    z = np.load(str(pose_npz))
    plo = int(z["lo"])
    P = {k: z[k] for k in z.files if k != "lo"}
    rr = [("R%d" % (i + 1), (int(a), int(b))) for i, (a, b) in enumerate(key_item.get("reaches") or [])]
    G = _grab(key_item["mp4"], fr)
    if not G:
        raise LookRefused("frames could not be read")
    W0 = next(iter(G.values())).shape[1]
    if view == "sa":
        ox, oy, w, h = cx - 0.85 * u, cy - 1.35 * u, 1.7 * u, 2.6 * u
        K = 236 * Z / w
    elif view == "box":
        ox, oy, w, h = cx - 1.5 * u, cy - 3.0 * u, 3.0 * u, 2.6 * u
        K = 236 * Z / w
    else:
        ox, oy, w, h = 0.0, cy - 1.7 * u, float(W0), 3.4 * u
        K = 2.0 * Z
    TW, TH = int(round(w * K)), int(round(h * K))
    F = cv2.FONT_HERSHEY_SIMPLEX
    tiles = []
    for f in fr:
        if f in G:
            t = cv2.warpAffine(G[f], np.float32([[K, 0, -ox * K], [0, K, -oy * K]]), (TW, TH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
            i = f - plo
            if points and view != "tray" and 0 <= i < len(P["Pellet_x"]):
                for part, c in DOTS:
                    l = P[part + "_likelihood"][i]
                    X, Y = int(round((P[part + "_x"][i] - ox) * K)), int(round((P[part + "_y"][i] - oy) * K))
                    if 0 <= X < TW and 0 <= Y < TH and (l >= 0.5 or part in ("Pellet", "Pillar")):
                        cv2.circle(t, (X, Y), 4, c, -1 if l >= 0.5 else 1, cv2.LINE_AA)
        else:
            t = np.zeros((TH, TW, 3), np.uint8)
        head = np.full((30, TW, 3), 255, np.uint8)
        rk = [nm for nm, (x, y) in rr if x <= f <= y]
        note = "  in " + rk[0] if rk else ("  before segment" if f < sf else "  after segment" if f > ef else "")
        cv2.putText(head, "f%d%s" % (f, note), (3, 21), F, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([head, t]))
    while len(tiles) % per_row and len(tiles) > per_row:
        tiles.append(np.full_like(tiles[0], 255))
    rows = []
    for j in range(0, len(tiles), per_row):
        parts = []
        for t in tiles[j:j + per_row]:
            parts += [t, np.full((t.shape[0], 6, 3), 0, np.uint8)]
        line = np.hstack(parts[:-1])
        rows += [line, np.full((6, line.shape[1], 3), 0, np.uint8)]
    width = max(r.shape[1] for r in rows)
    rows = [r if r.shape[1] == width else np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    return _png(np.vstack(rows[:-1])), {"first": fa, "last": fb, "step": step, "tiles": len(fr)}


def _row_cuts(im) -> List[int]:
    """The y of each full-width band that starts a row or separates two (the grey row headings of a standard picture, the black separators of a
    look): the places a picture may be cut without cutting a frame."""
    import numpy as np
    g = im if im.ndim == 2 else im[:, :, 0]
    cuts = []
    for value in (210, 0):
        band = (g == value).mean(axis=1) > 0.6
        y = 1
        while y < len(band):
            if band[y] and not band[y - 1]:
                cuts.append(y)
            y += 1
    return sorted(set(cuts))


def payload_parts(png: bytes, max_edge: int = 2000, quality: int = 90) -> List[Tuple[str, bytes]]:
    """The picture as sent: ``[(media type, bytes), ...]``. A picture taller than ``max_edge`` is cut BETWEEN rows into parts that fit (never
    through a frame; a single row that is still too tall, or a picture too wide, is scaled down). JPEG, because a batch's pictures as PNG are
    larger than a provider takes in one request. Deterministic: the same picture and settings give the same bytes."""
    import numpy as np
    import cv2
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise PictureError("a picture could not be read back")
    parts, h = [], im.shape[0]
    if h > max_edge:
        cuts = [c for c in _row_cuts(im) if 0 < c < h]
        top = 0
        while h - top > max_edge:
            fit = [c for c in cuts if top < c <= top + max_edge]
            if not fit:
                break
            parts.append(im[top:fit[-1]])
            top = fit[-1]
        parts.append(im[top:])
    else:
        parts = [im]
    out = []
    for p in parts:
        k = min(1.0, max_edge / max(p.shape[0], p.shape[1]))
        if k < 1.0:
            p = cv2.resize(p, (max(1, int(p.shape[1] * k)), max(1, int(p.shape[0] * k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise PictureError("a picture could not be encoded")
        out.append(("image/jpeg", buf.tobytes()))
    return out

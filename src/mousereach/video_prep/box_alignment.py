"""Box alignment: is every camera of the 4x2 recording picture zoomed and aimed
the way the cut step and the pose model expect?

WHAT IT CHECKS
--------------
Every box has a coloured reference square with a crosshair, fixed to the
apparatus. In the recording picture (see CropSettings: eight tiles of 480x540
in a 1920x1080 frame) that square says two things about the box's camera:

* the place of its CROSSHAIR says where the camera's view sits in the tile;
* its WIDTH says the zoom (how many pixels the apparatus takes).

When a tray is in front of the box, the spacing of the tray's cells (its
PITCH, a repeating pattern many cells long) is measured as well and is used
for the zoom instead of the square's width: it is a larger and sharper size
standard (it repeats to a twentieth of a pixel between stills, the square's
width to a pixel or two, and the squares are not all the same apparent size).
Every box has ONE common target: the apparatus must look the same size and sit
in the same place in all of them, because later steps use raw pixel positions.

Both drift: a camera is bumped, swapped for another kind, or its source in the
recording program is re-made. The singles are still cut, they just show the
apparatus at another size or place than the videos before, which nobody sees
until the analysis is off.

THREE STEPS, each a plain function
----------------------------------
1. ``measure_frame`` / ``measure_tile``: find the square in each tile BY COLOUR
   AND SHAPE. Nothing is assumed about where it is, so a camera that is far off
   is still measured; a square that cannot be found for sure is "not found",
   never a guess. Paper labels on the boxes can be red or orange: they are told
   apart by size, shape, the dark tray around the square and its crosshair.
   Only the width is used for zoom: glare often washes out the square's lower
   edge, so its height reads short.
2. ``compare``: against the target (box_alignment_targets.json beside this
   file, or a lab's own file: one common target, with optional overrides per
   PC and box) with a tolerance.
3. ``propose``: from the box's CURRENT scale, crop and position in the recording
   program's scene collection (OBS: a JSON file, READ ONLY here) the scale and
   crop that would bring the box onto target -- zoom first, then position.
   Cameras of different kinds sit at different scales, which is why the current
   values are read and never assumed. NOTHING IS WRITTEN to the recording
   program's files: a person types the numbers in.

THE INPUT PICTURE
-----------------
One or more frames of the true recording picture at its full size (1920x1080):
a frame of a recording, or a still saved by the recording program at canvas
size. NOT a screenshot of the recording program's window: that is scaled and
has borders, so every pixel number would be wrong. A picture of another size
is refused. Several frames of one recording may be given; each box then gets
the median of its measurements, which steadies them against a mouse or a hand
covering the square in one frame. Instead, eight tile pictures (480x540, in
box order 1-8) may be given.

All text written to a terminal is ASCII.
"""
from __future__ import annotations

import argparse
import json
import socket
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

TARGETS_FILE = Path(__file__).with_name("box_alignment_targets.json")

# Lab setting (config.lab_setting) with this lab's facts, all optional:
#   {"hosts": {"<computer name>": "<PC name in the targets file>"},
#    "targets_file": "<path to a targets file>"}
LAB_SETTING = "box_alignment"

# The camera picture as the recording program receives it, unless the scene
# collection says another size for a source.
CAMERA_SIZE = (1920, 1080)

# --- finding the square ------------------------------------------------------
# Lab colour space, a* and b* counted from 0 (neutral). The square is pink to
# red: strongly positive a*, and a* above b*. Orange and yellow paper has b*
# above a*; skin (ears, tails, paws) is weakly coloured.
MIN_A = 18
MIN_A_OVER_B = 4
# Width limits in pixels. The target is about 50; a camera of the other kind
# on a source tuned for this kind shows it at about 0.7 or 1.45 times that.
MIN_WIDTH, MAX_WIDTH = 20, 110
# Height may be cut short by glare, never much taller than wide.
MIN_SHAPE, MAX_SHAPE = 0.45, 1.25
MIN_FILL = 0.6
# Mean a* of the blob: paint is strong, skin is not.
MIN_STRENGTH = 24
# Two squares in one tile: the better must beat the other by this, else "not
# found" (which one is the reference cannot be told).
CLEAR_WIN = 1.5
# A patch this much paler (a*) than the strongest one in the tile is not paint.
PALE_RIVAL = 0.6

# The tray's cell pitch, looked for between these multiples of the square's
# width (it is about 0.8 of it), in the row of cells the square sits in.
PITCH_RANGE = (0.55, 1.15)
# The repeat must be this clear (autocorrelation at the pitch, 0-1): a tray
# that is out, covered or moving gives no pitch, and the square's width is used.
MIN_PITCH_CLEAR = 0.4
# The widest empty strip, in pixels of the box's picture, still offered as the
# answer when the camera's own picture ends before the wanted view.
MAX_EMPTY = 60

ON_TARGET = "on target"
OFF_TARGET = "off target"
NOT_FOUND = "not found"
NO_TARGET = "no target"


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


class InputError(Exception):
    """The input cannot be used; the message says why in plain words."""


# =============================================================================
# 1. MEASURING
# =============================================================================

@dataclass
class Square:
    """The reference square of one tile, in tile pixels."""
    found: bool
    width: Optional[float] = None
    height: Optional[float] = None
    x: Optional[float] = None           # crosshair centre
    y: Optional[float] = None
    crosshair_seen: bool = False        # False: x, y are the square's middle
    touches_edge: bool = False          # cut by the tile's edge: width too small
    pitch: Optional[float] = None       # the tray's cell spacing; None: not seen
    why: str = ""                       # when not found
    frames: int = 1                     # frames this is the median of


def _pinkness(tile):
    """(a*, b*) of the tile counted from the tile's own typical colour, so a
    picture with a colour cast (a pink or purple light on everything) does
    not read as pink all over."""
    import cv2
    import numpy as np
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB).astype(np.int16)
    a, b = lab[:, :, 1] - 128, lab[:, :, 2] - 128
    return a - int(np.median(a)), b - int(np.median(b))


def _candidates(tile):
    """Every pink, squarish, well-filled blob in the tile, best first, as
    (score, x0, y0, width, height). ``tile`` is a BGR picture."""
    import cv2
    import numpy as np
    a, b = _pinkness(tile)
    grey = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    mask = ((a >= MIN_A) & (a - b >= MIN_A_OVER_B)).astype(np.uint8)
    # Closing bridges the crosshair's lines; opening drops specks and tails.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    dark_level = _dark_level(grey)
    out = []
    for i in range(1, count):
        x0, y0, w, h, area = (int(v) for v in stats[i])
        if not (MIN_WIDTH <= w <= MAX_WIDTH) or not (MIN_SHAPE <= h / w <= MAX_SHAPE):
            continue
        blob = (labels[y0:y0 + h, x0:x0 + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blob, contours, -1, 1, -1)
        # A rectangle fills its own outline's box; an ear, a tail or a paw
        # does not.
        fill = float(blob.sum()) / (w * h)
        if fill < MIN_FILL:
            continue
        strength = float(a[y0:y0 + h, x0:x0 + w][blob > 0].mean())
        if strength < MIN_STRENGTH:
            continue
        # The square usually sits on the dark tray: the band to its left,
        # right and above is then dark. (Below it glare can be white.) With
        # the tray out the band is grey, so this only adds to the score.
        m = max(4, w // 4)
        bands = [grey[y0:y0 + h, max(x0 - m, 0):x0], grey[y0:y0 + h, x0 + w:x0 + w + m],
                 grey[max(y0 - m, 0):y0, x0:x0 + w]]
        bands = [band for band in bands if band.size]
        around = float(np.mean([(band < dark_level).mean() for band in bands])) if bands else 0.0
        out.append((fill * strength * (0.5 + around), x0, y0, w, h, strength))
    out.sort(reverse=True)
    # Skin against a dark coat (an ear, a tail, a nose) can pass as a small
    # pinkish patch; it is far paler than the square's paint.
    strongest = max((c[5] for c in out), default=0.0)
    return [c[:5] for c in out if c[5] >= PALE_RIVAL * strongest]


def _dark_level(grey) -> float:
    """The grey level under which a pixel is tray or crosshair ink: halfway
    between the picture's dark and bright ends, so a dim camera still works."""
    import numpy as np
    low, high = np.percentile(grey, (5, 95))
    return float(low + 0.45 * (high - low))


def _refine(tile, x0: int, y0: int, w: int, h: int) -> Square:
    """Exact edges and the crosshair of the candidate at (x0, y0, w, h)."""
    import cv2
    import numpy as np
    height, width = tile.shape[:2]
    pad = max(8, w // 3)
    left, top = max(x0 - pad, 0), max(y0 - pad, 0)
    right, bottom = min(x0 + w + pad, width), min(y0 + h + pad, height)
    window = tile[top:bottom, left:right]
    a = _pinkness(tile)[0][top:bottom, left:right].astype(np.float32)
    inside = np.zeros(a.shape, bool)
    inside[y0 - top:y0 - top + h, x0 - left:x0 - left + w] = True
    # Edge = halfway between the square's colour and what surrounds it.
    square_level = float(np.percentile(a[inside], 60))
    around_level = float(np.percentile(a[~inside], 50)) if (~inside).any() else 0.0
    if square_level - around_level < 8:
        return Square(False, why="a pink patch, but too pale against its surroundings")
    mask = (a > around_level + 0.5 * (square_level - around_level)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return Square(False, why="a pink patch, but no clear square")
    overlap = np.bincount(labels[inside], minlength=count)
    overlap[0] = 0
    i = int(np.argmax(overlap))
    if overlap[i] == 0:
        return Square(False, why="a pink patch, but no clear square")
    bx, by, bw, bh = (int(v) for v in stats[i][:4])
    blob = (labels == i).astype(np.uint8)
    holes = blob.copy()
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(holes, contours, -1, 1, -1)

    def extent(filled, low: int, size: int) -> Tuple[float, float]:
        # Median first and last pixel over the middle three fifths: corners,
        # a tail across one edge or a bitten corner do not move it.
        ends = []
        for k in range(low + size // 5, low + size - size // 5):
            where = np.flatnonzero(filled[k])
            if len(where):
                ends.append((where[0], where[-1]))
        ends = np.array(ends)
        return float(np.median(ends[:, 0])), float(np.median(ends[:, 1]))

    try:
        x_first, x_last = extent(holes, by, bh)
        y_first, y_last = extent(holes.T, bx, bw)
    except IndexError:
        return Square(False, why="a pink patch, but no clear square")
    sq_w, sq_h = x_last - x_first + 1, y_last - y_first + 1
    if not (MIN_WIDTH <= sq_w <= MAX_WIDTH) or not (MIN_SHAPE <= sq_h / sq_w <= MAX_SHAPE):
        return Square(False, why="a pink patch of %d x %d pixels, not a square"
                                 % (round(sq_w), round(sq_h)))
    touches = bool(left + x_first <= 1 or top + y_first <= 1
                   or left + x_last >= width - 2 or top + y_last >= height - 2)

    # The crosshair: ink inside the square, i.e. pixels well inside its edges
    # that are darker or less pink than the paint, weighted by how much. It is
    # looked for round the place a whole square would have it: with the lower
    # edge washed out by glare the square's own middle is too high, so that
    # place is taken from the top edge and the width.
    cx, cy = (x_first + x_last) / 2.0, min(y_first + (sq_w - 1) / 2.0, y_last)
    lab = cv2.cvtColor(window, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    edge = 0.15 * sq_w
    interior = ((xx >= x_first + edge) & (xx <= x_last - edge)
                & (yy >= y_first + edge) & (yy <= max(y_last - edge, cy + 0.2 * sq_w))
                & (np.hypot(xx - cx, yy - cy) <= 0.36 * sq_w))
    seen = False
    if interior.sum() >= 30:
        light = lab[:, :, 0]
        ring = (xx >= x_first + edge) & (xx <= x_last - edge) & (yy >= y_first + edge) \
            & (yy <= y_last - edge) & ~interior
        paint_light = float(np.median(light[ring])) if ring.sum() >= 10 else float(
            np.percentile(light[interior], 75))
        # Darker than the paint by a clear step, or clearly less pink.
        weight = np.clip(paint_light - light - 12, 0, None) \
            + np.clip(0.6 * square_level - a, 0, None)
        weight = np.where(interior, weight, 0.0)
        strong = weight > 0
        if strong.sum() >= max(6, int(0.004 * sq_w * sq_w)):
            seen = True
            total = float(weight.sum())
            cx, cy = float((xx * weight).sum() / total), float((yy * weight).sum() / total)
    return Square(True, width=float(sq_w), height=float(sq_h), x=float(left + cx),
                  y=float(top + cy),
                  crosshair_seen=seen, touches_edge=touches)


def measure_tile(tile) -> Square:
    """The reference square of one tile picture (BGR, any size; pixel numbers
    are in that picture)."""
    found = _candidates(tile)
    if not found:
        return Square(False, why="no pink square found in this box's picture (covered, "
                                 "washed out, or out of view)")
    if len(found) > 1 and found[0][0] < CLEAR_WIN * found[1][0]:
        return Square(False, why="more than one pink square in this box's picture; "
                                 "which is the reference cannot be told")
    square = _refine(tile, *found[0][1:])
    if square.found:
        square.pitch = tray_pitch(tile, square)
    return square


def tray_pitch(tile, square: Square) -> Optional[float]:
    """The spacing of the tray's cells in pixels, or None when no clear repeat
    is seen. Read from the brightness along the row of cells right of the
    square: the walls between cells repeat at the pitch, and the lag at which
    that row best matches itself is the pitch (refined over several cells)."""
    import cv2
    import numpy as np
    grey = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
    half = 0.3 * square.width
    y0, y1 = int(max(square.y - half, 0)), int(min(square.y + half, grey.shape[0]))
    x0 = int(square.x + 0.75 * square.width)
    low, high = (int(round(f * square.width)) for f in PITCH_RANGE)
    if y1 - y0 < 4 or grey.shape[1] - x0 < 4 * high or low < 4:
        return None
    row = grey[y0:y1, x0:].mean(axis=0)
    row = row - cv2.GaussianBlur(row.reshape(1, -1), (0, 0), high)[0]
    row = row - row.mean()
    n = len(row)
    if float(np.dot(row, row)) <= 0:
        return None
    match = np.array([np.dot(row[:n - k], row[k:]) / (n - k)
                      for k in range(min(n - 10, 4 * high))])
    match = match / match[0]
    at = low + int(np.argmax(match[low:high]))
    if match[at] < MIN_PITCH_CLEAR:
        return None
    best = float(at)
    for cells in (1, 2, 3, 4):          # the same peak, several cells on
        near = int(round(best * cells))
        if near + 3 >= len(match) or near - 3 < 1:
            break
        j = near - 3 + int(np.argmax(match[near - 3:near + 4]))
        if 0 < j < len(match) - 1:
            bend = match[j - 1] - 2 * match[j] + match[j + 1]
            shift = 0.0 if bend == 0 else 0.5 * (match[j - 1] - match[j + 1]) / bend
            best = (j + max(-1.0, min(1.0, shift))) / cells
    return float(best)


def tile_boxes() -> List[Tuple[int, int, int, int]]:
    """(x, y, width, height) of box 1-8 in the recording picture."""
    from mousereach.config import CropSettings
    return [(x, y, w, h) for (w, h, x, y) in CropSettings.CROP_COORDS]


def frame_size() -> Tuple[int, int]:
    from mousereach.config import CropSettings
    return CropSettings.COLLAGE_WIDTH, CropSettings.COLLAGE_HEIGHT


def split_frame(frame) -> list:
    """The eight tile pictures of one recording picture. InputError when it is
    not the recording picture's size."""
    want = frame_size()
    got = (frame.shape[1], frame.shape[0])
    if got != want:
        raise InputError(
            "the picture is %dx%d, not %dx%d. Give a frame of a recording, or a still the "
            "recording program saved at its full size. A screenshot of the recording "
            "program's window cannot be used: it is scaled, so every number would be wrong."
            % (got + want))
    return [frame[y:y + h, x:x + w] for (x, y, w, h) in tile_boxes()]


def combine(squares: Sequence[Square]) -> Square:
    """One Square from the same box in several frames: the median of the frames
    that found it. Found in fewer than half of them is "not found"."""
    squares = list(squares)
    if len(squares) == 1:
        return squares[0]
    good = [s for s in squares if s.found]
    if not good or 2 * len(good) < len(squares):
        why = next((s.why for s in squares if not s.found), "")
        return Square(False, why="found in %d of %d frames only%s"
                                 % (len(good), len(squares), "; " + why if why else ""),
                      frames=len(squares))
    med = statistics.median
    pitches = [s.pitch for s in good if s.pitch]
    return Square(True, width=med(s.width for s in good), height=med(s.height for s in good),
                  x=med(s.x for s in good), y=med(s.y for s in good),
                  crosshair_seen=2 * sum(s.crosshair_seen for s in good) >= len(good),
                  touches_edge=any(s.touches_edge for s in good), frames=len(good),
                  pitch=(med(pitches) if 2 * len(pitches) >= len(good) and pitches
                         else None))


def measure_frames(frames: Sequence) -> List[Square]:
    """Box 1-8 from one or more recording pictures (BGR arrays)."""
    per_frame = [[measure_tile(tile) for tile in split_frame(frame)] for frame in frames]
    return [combine([one[box] for one in per_frame]) for box in range(len(tile_boxes()))]


def measure_frame(frame) -> List[Square]:
    return measure_frames([frame])


def read_pictures(paths: Sequence) -> list:
    """The pictures at ``paths`` as BGR arrays. A video gives its middle frame."""
    import cv2
    import numpy as np
    out = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise InputError("no such file: %s" % path)
        # Read through numpy: cv2.imread fails on some network and non-ASCII paths.
        picture = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            capture = cv2.VideoCapture(str(path))
            try:
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if count > 0:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, count // 2)
                ok, picture = capture.read()
            finally:
                capture.release()
            if not ok:
                raise InputError("cannot be read as a picture or a video: %s" % path)
        out.append(picture)
    return out


def read_frames(paths: Sequence) -> List[list]:
    """The picture files as frames, each a list of the eight box pictures: from
    recording pictures (each the full size), or from exactly eight box pictures
    in box order (one frame)."""
    pictures = read_pictures(paths)
    tile = tile_boxes()[0][2:]
    sizes = {(p.shape[1], p.shape[0]) for p in pictures}
    if len(pictures) == len(tile_boxes()) and sizes == {tile}:
        return [list(pictures)]
    return [split_frame(p) for p in pictures]


def measure_tiles(frames: Sequence[Sequence]) -> List[Square]:
    """Box 1-8 from frames already split into box pictures (read_frames)."""
    per_frame = [[measure_tile(tile) for tile in tiles] for tiles in frames]
    return [combine([one[box] for one in per_frame]) for box in range(len(tile_boxes()))]


def measure_paths(paths: Sequence) -> List[Square]:
    """Box 1-8 from picture files (see read_frames)."""
    return measure_tiles(read_frames(paths))


# =============================================================================
# 2. COMPARING WITH THE TARGETS
# =============================================================================

@dataclass
class Target:
    x: float
    y: float
    width: float
    pitch: Optional[float]
    pitch_mm: Optional[float]           # the same spacing on the real tray
    tol_x: float
    tol_y: float
    tol_width: float
    tol_pitch: float


TOLERANCE = {"x": 8, "y": 8, "width": 4, "pitch": 1.2}


def load_targets(path=None) -> dict:
    """The targets file as a dict (see box_alignment_targets.json). ``path``
    None: the lab's own file when the lab setting names one, else the file
    shipped beside this module."""
    if path is None:
        path = _lab().get("targets_file") or TARGETS_FILE
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise InputError("the targets file %s cannot be read (%s)" % (path, _ascii(e)))
    if not isinstance(data, dict) or not (isinstance(data.get("target"), dict)
                                          or isinstance(data.get("pcs"), dict)):
        raise InputError("the targets file %s has neither a \"target\" nor a \"pcs\" "
                         "section" % path)
    return data


def target_for(targets: dict, pc: str, box: int) -> Optional[Target]:
    """The target of one box: the common "target", with what "pcs" > PC > box
    says in its place. None when neither gives x, y and width."""
    entry = dict(targets.get("target") or {})
    entry.update(((targets.get("pcs") or {}).get(pc) or {}).get(str(box)) or {})
    if not all(k in entry for k in ("x", "y", "width")):
        return None
    tol = dict(TOLERANCE, **(targets.get("tolerance") or {}))
    pitch = entry.get("pitch")
    return Target(float(entry["x"]), float(entry["y"]), float(entry["width"]),
                  float(pitch) if pitch else None,
                  float(entry["pitch_mm"]) if entry.get("pitch_mm") else None,
                  float(entry.get("tol_x", tol["x"])), float(entry.get("tol_y", tol["y"])),
                  float(entry.get("tol_width", tol["width"])),
                  float(entry.get("tol_pitch", tol["pitch"])))


def _lab() -> dict:
    try:
        from mousereach.config import lab_setting
        value = lab_setting(LAB_SETTING, {})
    except Exception:
        value = {}
    return value if isinstance(value, dict) else {}


def resolve_pc(pc: str, targets: dict, hostname: Optional[str] = None) -> str:
    """The PC name as the targets file has it. "auto": looked up from this
    computer's name in the lab setting ``box_alignment.hosts``. Which PC it
    is matters only when the targets file has targets of its own for some PC;
    with the common target alone an unknown PC is simply named as given."""
    names = sorted((targets.get("pcs") or {}))
    common = isinstance(targets.get("target"), dict)
    if pc and pc.lower() != "auto":
        for name in names:
            if name.lower() == pc.lower():
                return name
        if common:
            return pc
        raise InputError("no targets for a PC called '%s'. The targets file has: %s"
                         % (_ascii(pc), ", ".join(names) or "none"))
    hostname = hostname or socket.gethostname()
    hosts = {str(k).lower(): v for k, v in (_lab().get("hosts") or {}).items()}
    name = hosts.get(hostname.lower())
    if name in names or (name and common):
        return str(name)
    if common and not names:
        return hostname
    raise InputError(
        "which recording PC this is cannot be told from this computer's name (%s): the lab "
        "setting \"%s\": {\"hosts\": {...}} does not list it, and the targets file has "
        "targets of their own for: %s. Say which with --pc"
        % (_ascii(hostname), LAB_SETTING, ", ".join(names) or "none"))


@dataclass
class BoxResult:
    box: int
    status: str
    square: Square
    target: Optional[Target] = None
    d_width: Optional[float] = None     # measured minus target, pixels
    d_pitch: Optional[float] = None     # measured minus target; None: no pitch
    zoom_by: str = ""                   # "pitch" or "width": what the zoom is judged by
    zoom: Optional[float] = None        # factor that would bring it to target
    dx: Optional[float] = None          # + = the crosshair is right of target
    dy: Optional[float] = None          # + = the crosshair is below target
    zoom_ok: Optional[bool] = None
    position_ok: Optional[bool] = None
    proposal: Optional[dict] = None
    says: str = ""


def compare(squares: Sequence[Square], targets: dict, pc: str) -> List[BoxResult]:
    out = []
    for box, square in enumerate(squares, start=1):
        target = target_for(targets, pc, box)
        if not square.found:
            out.append(BoxResult(box, NOT_FOUND, square, target))
            continue
        if target is None:
            out.append(BoxResult(box, NO_TARGET, square))
            continue
        result = BoxResult(box, ON_TARGET, square, target,
                           d_width=square.width - target.width,
                           dx=square.x - target.x, dy=square.y - target.y)
        if square.pitch and target.pitch:
            result.zoom_by = "pitch"
            result.d_pitch = square.pitch - target.pitch
            result.zoom = target.pitch / square.pitch
            result.zoom_ok = bool(abs(result.d_pitch) <= target.tol_pitch)
        else:
            result.zoom_by = "width"
            result.zoom = target.width / square.width
            result.zoom_ok = bool(abs(result.d_width) <= target.tol_width
                                  and not square.touches_edge)
        result.position_ok = bool(abs(result.dx) <= target.tol_x
                                  and abs(result.dy) <= target.tol_y)
        if not (result.zoom_ok and result.position_ok):
            result.status = OFF_TARGET
        out.append(result)
    return out


# =============================================================================
# 3. THE RECORDING PROGRAM'S SCENE (read only) AND THE CORRECTION
# =============================================================================

@dataclass
class Source:
    """How one box's camera is placed in the recording picture."""
    name: str
    scale_x: float
    scale_y: float
    pos_x: float
    pos_y: float
    left: int
    top: int
    right: int
    bottom: int
    camera: Tuple[int, int] = CAMERA_SIZE
    filter_name: str = ""
    cannot: str = ""                    # why a correction cannot be computed


def read_scene(path) -> Dict[int, Source]:
    """{box: Source} from an OBS scene collection file. READ ONLY. The box of a
    source is the tile its middle falls in; the scene looked at is the one the
    file names as current. A box with no source, or two, is left out or marked
    (Source.cannot)."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        sources = {s.get("uuid") or s.get("name"): s for s in data["sources"]}
        by_name = {s.get("name"): s for s in data["sources"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise InputError("the scene file %s cannot be read as a scene collection (%s)"
                         % (path, _ascii(e)))
    scene = by_name.get(data.get("current_scene"))
    if not scene or scene.get("id") != "scene":
        scenes = [s for s in data["sources"] if s.get("id") == "scene"]
        if len(scenes) != 1:
            raise InputError("the scene file %s does not say which scene is in use" % path)
        scene = scenes[0]
    full_w, full_h = frame_size()
    boxes = tile_boxes()
    out: Dict[int, Source] = {}
    for item in (scene.get("settings") or {}).get("items") or []:
        source = sources.get(item.get("source_uuid")) or by_name.get(item.get("name"))
        if not source or not item.get("visible", True):
            continue
        kind = str(source.get("id") or "")
        if "input" not in kind and "capture" not in kind:
            continue                    # pictures, grids, text: not a camera
        settings = source.get("settings") or {}
        camera = CAMERA_SIZE
        if settings.get("res_type") == 1 and settings.get("resolution"):
            from mousereach.watcher.recording_size import parse_size
            camera = parse_size(settings.get("resolution")) or CAMERA_SIZE
        crops = [f for f in source.get("filters") or []
                 if f.get("id") == "crop_filter" and f.get("enabled", True)]
        crop = (crops[0].get("settings") or {}) if crops else {}
        scale, pos = item.get("scale") or {}, item.get("pos") or {}
        one = Source(name=_ascii(source.get("name") or item.get("name") or "?"),
                     scale_x=float(scale.get("x", 1.0)), scale_y=float(scale.get("y", 1.0)),
                     pos_x=float(pos.get("x", 0.0)), pos_y=float(pos.get("y", 0.0)),
                     left=int(crop.get("left", 0)), top=int(crop.get("top", 0)),
                     right=int(crop.get("right", 0)), bottom=int(crop.get("bottom", 0)),
                     camera=camera,
                     filter_name=_ascii(crops[0].get("name") or "") if crops else "")
        if len(crops) > 1:
            one.cannot = "its source has more than one crop filter"
        elif crop.get("relative") is False:
            one.cannot = "its crop filter is set to a fixed size, not to margins"
        elif item.get("rot") or item.get("bounds_type") or item.get("align", 5) != 5 or any(
                item.get(k) for k in ("crop_left", "crop_top", "crop_right", "crop_bottom")):
            one.cannot = ("its source is rotated, cropped in the scene itself, or placed "
                          "by a bounding box")
        elif one.scale_x <= 0 or one.scale_y <= 0:
            one.cannot = "its source is flipped or has no size"
        shown_w = one.scale_x * (camera[0] - one.left - one.right)
        shown_h = one.scale_y * (camera[1] - one.top - one.bottom)
        mid_x, mid_y = one.pos_x + shown_w / 2, one.pos_y + shown_h / 2
        if not (0 <= mid_x < full_w and 0 <= mid_y < full_h):
            continue
        box = 1 + next(i for i, (x, y, w, h) in enumerate(boxes)
                       if x <= mid_x < x + w and y <= mid_y < y + h)
        if box in out:
            out[box].cannot = "two camera sources lie on this box"
        else:
            out[box] = one
    return out


def _words(result: BoxResult) -> str:
    """What is off, for a person: "zoom in 12%, move view 30 px left, 8 px up"."""
    parts = []
    if result.zoom_ok is False:
        change = 100.0 * (result.zoom - 1)
        if abs(change) >= 0.5:
            parts.append("zoom %s %.*f%%" % ("in" if change > 0 else "out",
                                             0 if abs(change) >= 10 else 1, abs(change)))
        if result.zoom_by == "width" and result.square.touches_edge:
            parts.append("the square is cut by the picture's edge, so its width is not sure")
    if result.position_ok is False:
        # The crosshair right of target: the picture has to go left.
        moves = []
        if round(abs(result.dx)) >= 1:
            moves.append("%d px %s" % (round(abs(result.dx)),
                                       "left" if result.dx > 0 else "right"))
        if round(abs(result.dy)) >= 1:
            moves.append("%d px %s" % (round(abs(result.dy)),
                                       "up" if result.dy > 0 else "down"))
        parts.append("move view " + ", ".join(moves))
    return ", ".join(parts)


def _current(source: Source) -> dict:
    return {"scale_x": round(source.scale_x, 5), "scale_y": round(source.scale_y, 5),
            "left": source.left, "top": source.top, "right": source.right,
            "bottom": source.bottom, "pos_x": source.pos_x, "pos_y": source.pos_y}


def propose(result: BoxResult, source: Source, box_rect: Tuple[int, int, int, int]) -> dict:
    """The scale and crop that put the box on target, from the source's current
    ones. Zoom is corrected only when it is out of tolerance (chasing a
    difference inside the measurement's own scatter would only add noise);
    the position is then set for the new zoom.

    How: where the crosshair is in the CAMERA's own picture follows from the
    current crop and scale. The new scale is the old times target over measured
    size (tray pitch, else square width); the new crop is the part of the camera's picture that, at
    that scale, fills the tile with the crosshair on its target. Margins are
    whole pixels, so the scale is then set to fill the tile exactly."""
    bx, by, bw, bh = box_rect
    sq, t = result.square, result.target
    cam_w, cam_h = source.camera
    zoom = 1.0 if result.zoom_ok else result.zoom
    # The crosshair in the camera's picture.
    cam_x = source.left + (bx + sq.x - source.pos_x) / source.scale_x
    cam_y = source.top + (by + sq.y - source.pos_y) / source.scale_y
    scale_x, scale_y = source.scale_x * zoom, source.scale_y * zoom
    view_w, view_h = bw / scale_x, bh / scale_y     # camera pixels the tile shows
    want_left, want_top = cam_x - t.x / scale_x, cam_y - t.y / scale_y
    # Where the wanted view goes past the camera's picture there is nothing to
    # show: that side is not cropped, the picture is drawn further inside the
    # tile and the tile keeps an EMPTY STRIP there. The crosshair still lands
    # on target and the scale is not touched.
    def axis(want, view, cam, scale, size, target_at, cam_at):
        low, high = int(round(max(want, 0.0))), int(round(max(cam - want - view, 0.0)))
        pad_low = max(-want, 0.0) * scale
        pad_high = max(want + view - cam, 0.0) * scale
        drawn = (cam - low - high) * scale
        if pad_low < 0.5 and pad_high < 0.5:
            # Margins are whole pixels: the scale that then fills the tile exactly.
            return low, high, size / float(cam - low - high), 0.0, 0.0, 0.0
        if pad_low >= 0.5 and pad_high < 0.5:
            offset = size - drawn               # ends exactly at the tile's far edge
        elif pad_high >= 0.5 and pad_low < 0.5:
            offset = 0.0
        else:
            offset = target_at - cam_at * scale  # smaller than the tile: by the crosshair
        return low, high, scale, offset, pad_low, pad_high

    left, right, new_sx, off_x, pad_left, pad_right = axis(
        want_left, view_w, cam_w, scale_x, bw, t.x, cam_x)
    top, bottom, new_sy, off_y, pad_top, pad_bottom = axis(
        want_top, view_h, cam_h, scale_y, bh, t.y, cam_y)
    pads = {"top": pad_top, "bottom": pad_bottom, "left": pad_left, "right": pad_right}
    pads = {side: int(round(px)) for side, px in pads.items() if px >= 0.5}
    if pads:
        # With a strip the picture is not sized to the tile any more: the scale
        # stays what it is on both axes, so the picture is not distorted.
        new_sx = new_sx if (pad_left >= 0.5 or pad_right >= 0.5) else scale_x
        new_sy = new_sy if (pad_top >= 0.5 or pad_bottom >= 0.5) else scale_y
    out = {
        "source": source.name,
        "current": _current(source),
        "keep": False,
        "new": {"left": left, "top": top, "right": right, "bottom": bottom,
                "scale_x": round(new_sx, 5), "scale_y": round(new_sy, 5),
                # The recording program keeps positions to half a pixel.
                "pos_x": round(2 * (bx + off_x)) / 2.0, "pos_y": round(2 * (by + off_y)) / 2.0},
        # The empty strips the new values leave in the tile, in tile pixels.
        "empty": pads,
        # The same, as what a move of the camera would have to do instead
        # (+ = the apparatus would have to come higher / further left).
        "left_over_x": round(pad_right - pad_left, 1),
        "left_over_y": round(pad_bottom - pad_top, 1),
    }
    over_x, over_y = out["left_over_x"], out["left_over_y"]
    moves = []
    if abs(over_y) >= 1:
        moves.append("%d px %s" % (round(abs(over_y)), "higher" if over_y > 0 else "lower"))
    if abs(over_x) >= 1:
        moves.append("%d px further %s" % (round(abs(over_x)),
                                           "left" if over_x > 0 else "right"))
    # Only a move of the camera would fill the tile; it is a note, not the answer.
    out["camera_move"] = ("the apparatus would have to come %s in the picture"
                          % " and ".join(moves)) if moves else ""
    # An empty strip wider than MAX_EMPTY is no answer any more.
    out["camera_must_move"] = out["camera_move"] if (
        pads and max(pads.values()) > MAX_EMPTY) else ""
    return out


def _strips(empty: dict) -> str:
    return " and ".join("%d px at the %s" % (px, side) for side, px in empty.items())


def _mm(result: BoxResult, pixels: float) -> str:
    """ " (about N mm at the tray)" when the targets file says the pitch in mm."""
    t = result.target
    if not (t and t.pitch and t.pitch_mm and pixels >= 1):
        return ""
    return " (about %d mm at the tray)" % round(pixels * t.pitch_mm / t.pitch)


def describe(results: Sequence[BoxResult], scene: Optional[Dict[int, Source]] = None
             ) -> List[BoxResult]:
    """Fill in each result's plain-words line and, with a scene, its proposal."""
    boxes = tile_boxes()
    for r in results:
        if r.status == NOT_FOUND:
            r.says = "Box %d: square not found -- %s" % (r.box, r.square.why)
        elif r.status == NO_TARGET:
            r.says = "Box %d: no target for this box in the targets file" % r.box
        elif r.status == ON_TARGET:
            r.says = "Box %d: on target" % r.box
            source = (scene or {}).get(r.box)
            if source is not None and not source.cannot:
                # Nothing to change: its values as they are, so that the list
                # of values to set is complete for all boxes.
                now = _current(source)
                r.proposal = {"source": source.name, "current": now, "new": dict(now),
                              "keep": True, "empty": {}, "left_over_x": 0.0,
                              "left_over_y": 0.0, "camera_move": "", "camera_must_move": ""}
        else:
            r.says = "Box %d: %s" % (r.box, _words(r))
            source = (scene or {}).get(r.box)
            if scene is not None and source is None:
                r.says += " (no camera source found on this box in the scene file)"
            elif source is not None and source.cannot:
                r.says += " (new values not computed: %s)" % source.cannot
            elif source is not None:
                r.proposal = propose(r, source, boxes[r.box - 1])
                need = r.proposal["camera_must_move"]
                empty = r.proposal["empty"]
                mm = _mm(r, max(abs(r.proposal["left_over_x"]),
                                abs(r.proposal["left_over_y"])))
                if need:
                    # Too far for an empty strip to be an answer.
                    r.says = ("Box %d: CAMERA MUST BE MOVED (the camera's picture ends more "
                              "than %d px short): %s%s. The new values below would leave "
                              "the box's picture empty for %s. [%s]"
                              % (r.box, MAX_EMPTY, need, mm, _strips(empty), _words(r)))
                elif empty:
                    # The camera's own picture ends before the wanted view: the
                    # picture is drawn lower (or aside) and the rest stays empty.
                    r.says = ("Box %d: fix in the recording program, leaving %s EMPTY (the "
                              "camera's picture ends there; new values below): %s. [To fill "
                              "it instead the camera would have to be moved: %s%s]"
                              % (r.box, _strips(empty), _words(r),
                                 r.proposal["camera_move"], mm))
                else:
                    r.says = "Box %d: fix in the recording program (new values below): %s" \
                             % (r.box, _words(r))
        if r.status in (ON_TARGET, OFF_TARGET) and r.zoom_by == "width" and r.target.pitch:
            r.says += " [no tray pitch seen; zoom judged by the square's width, less exact]"
        if r.square.found and not r.square.crosshair_seen:
            r.says += " [crosshair not seen; the square's middle is used]"
    return list(results)


def check(paths: Sequence, pc: str = "auto", scene_path=None, targets_path=None
          ) -> Tuple[str, List[BoxResult]]:
    """The whole check, for the command and the window: (PC name, results)."""
    targets = load_targets(targets_path)
    name = resolve_pc(pc, targets)
    scene = read_scene(scene_path) if scene_path else None
    return name, describe(compare(measure_paths(paths), targets, name), scene)


def check_all(paths: Sequence, pc: str = "auto", scene_path=None, targets_path=None,
              identity: bool = True, references=None):
    """The alignment check and, with ``identity``, the box identity check
    (box_identity.py) on the same pictures: (PC name, results, identity report
    or None). ``references``: a folder of reference marks other than this
    user's own."""
    targets = load_targets(targets_path)
    name = resolve_pc(pc, targets)
    scene = read_scene(scene_path) if scene_path else None
    frames = read_frames(paths)
    results = describe(compare(measure_tiles(frames), targets, name), scene)
    report = None
    if identity:
        from mousereach.video_prep import box_identity
        report = box_identity.identify(frames, name, references)
    return name, results, report


def save_references(paths: Sequence, pc: str = "auto", targets_path=None, references=None,
                    force: bool = False):
    """Save the reference marks of the box identity check from the FIRST picture:
    (PC name, results, lines to show). Boxes off target are refused unless
    ``force``."""
    from mousereach.video_prep import box_identity
    targets = load_targets(targets_path)
    name = resolve_pc(pc, targets)
    frames = read_frames(paths)
    results = describe(compare(measure_tiles(frames), targets, name))
    first = describe(compare(measure_tiles(frames[:1]), targets, name))
    for one, whole in zip(first, results):
        # Place from the first picture, verdict from all of them.
        one.status = whole.status if one.square.found else one.status
    lines = box_identity.save_references(frames[0], first, name, references, force,
                                         source=str(paths[0]))
    return name, results, lines


def full_report(pc: str, results, identity=None) -> str:
    """The alignment table and, when it was made, the box identity part."""
    text = table(pc, results)
    if identity is not None:
        from mousereach.video_prep import box_identity
        text += "\n\n" + box_identity.table(identity)
    return text


# =============================================================================
# THE REPORT
# =============================================================================

def _num(value, signed: bool = False) -> str:
    if value is None:
        return "-"
    return ("%+d" if signed else "%d") % round(value)


def _dec(value, signed: bool = False) -> str:
    return "-" if value is None else ("%+.1f" if signed else "%.1f") % value


def table(pc: str, results: Sequence[BoxResult]) -> str:
    """The ASCII report."""
    lines = ["Box alignment, %s (pixels in each box's 480x540 picture)" % _ascii(pc),
             "box  pitch target  diff | width target diff | cross x,y  target x,y  right  down | result",
             "---  ----- ------  ---- | ----- ------ ---- | ---------  ----------  -----  ---- | ------"]
    for r in results:
        s, t = r.square, r.target
        lines.append("%-3d  %5s %6s %5s | %5s %6s %4s | %9s  %10s  %5s %5s | %s" % (
            r.box, _dec(s.pitch), _dec(t.pitch if t else None), _dec(r.d_pitch, True),
            _num(s.width), _num(t.width if t else None), _num(r.d_width, True),
            "%s,%s" % (_num(s.x), _num(s.y)) if s.found else "-",
            "%s,%s" % (_num(t.x), _num(t.y)) if t else "-",
            _num(r.dx, True), _num(r.dy, True), r.status.upper()))
    lines.append("")
    lines.extend(_ascii(r.says) for r in results)
    proposals = [r for r in results if r.proposal]
    if proposals:
        size = tile_boxes()[0][2:]
        lines += ["", "Values of every box for the recording program (type the 'new' ones in by "
                      "hand; nothing was changed).",
                  "Crop first, then set the source's SIZE to exactly %dx%d (the scale shown "
                  "is that size over the cropped picture)," % size,
                  "then its position. A box that keeps an EMPTY strip is not %dx%d: leave "
                  "its scale as shown and" % size,
                  "set only crop and position (the picture then ends at the tile's "
                  "opposite edge):",
                  "box source       scale x   scale y   crop left  top  right bottom   position",
                  "--- ----------  --------  --------   ---------  ---  ----- ------   --------"]
        for r in proposals:
            rows = (("keep", r.proposal["current"]),) if r.proposal.get("keep") else \
                (("now", r.proposal["current"]), ("new", r.proposal["new"]))
            for label, v in rows:
                lines.append("%-3s %-10s  %8.5f  %8.5f   %9d  %3d  %5d %6d   %g,%g  %s%s" % (
                    r.box if label != "new" else "", r.proposal["source"][:10] if
                    label != "new" else "", v["scale_x"], v["scale_y"], v["left"], v["top"],
                    v["right"], v["bottom"], v["pos_x"], v["pos_y"], label,
                    "  (empty: %s)" % _strips(r.proposal["empty"])
                    if label == "new" and r.proposal["empty"] else ""))
    bad = [r for r in results if r.status != ON_TARGET]
    lines += ["", "All %d boxes on target." % len(results) if not bad else
              "%d of %d boxes need attention: %s." % (
                  len(bad), len(results), ", ".join(str(r.box) for r in bad))]
    return "\n".join(lines)


def as_json(pc: str, results: Sequence[BoxResult]) -> dict:
    return {"pc": pc, "all_on_target": all(r.status == ON_TARGET for r in results),
            "boxes": [asdict(r) for r in results]}


# =============================================================================
# THE COMMAND
# =============================================================================

HELP_END = """\
what it needs:
  A picture of the whole recording picture at its full size (%dx%d). On the recording
  PC, in OBS: right-click the preview > "Screenshot (Preview)" (or the same under a
  source or scene), which saves the canvas at full size. A frame saved from a
  recording, or a recording itself (its middle frame is used), also works. Two or
  three stills give steadier numbers. Take them with the trays in front of the boxes
  and the lights as for recording, nothing covering the squares: the zoom is then
  judged by the spacing of the tray's cells, which is far more exact than the square.
  NOT a screenshot of the recording program's window made with the screen-capture
  key: that is scaled, and is refused when its size differs.

what it says per box:
  on target | fix in the recording program (with --scene: the crop, scale and
  position to set, listed for all eight boxes, "keep" where nothing changes) |
  fix in the recording program, leaving N px at the top EMPTY (the camera's own
  picture ends before the wanted view: the picture is drawn N px lower in its box
  and cropped so that it still ends at the box's lower edge; the strip above stays
  black, the crosshair is on target, the scale is not touched) |
  CAMERA MUST BE MOVED (only when that strip would be wider than %d px) |
  square not found (covered, washed out, out of view).

box identity (the second part of the report; --no-identity leaves it out):
  Is each camera in its own box? Cameras of one make can be handed to the wrong
  source after a restart or a re-plug. The handwritten mark on the strip above each
  square is too blurred to read, so the strip is compared with a saved picture of
  it. Save those ONCE, on a day the boxes are known to be in order and on target:
      mousereach-check-box-alignment still.png --save-references
  (again after a mark is redrawn or a camera is set anew; older ones are kept).
  Per box it then says: is box N (margin M) | LOOKS LIKE BOX K - WRONG CAMERA? |
  cannot confirm. It never guesses: without a clear margin it says "cannot confirm",
  which is not a wrong camera, only no proof of the right one.

what it changes:
  Nothing in the recording program. It reads the picture(s), the targets file and,
  when given, the recording program's scene collection (the OBS .json), and prints.
  The new scale and crop are for a person to type into the recording program. Only
  --save-references writes: small pictures of the strips, in a dated folder under
  this user's MouseReach settings folder (box_identity/<PC>/), or under --references.

exit code: 0 when every box is on target and no box shows a wrong camera, 1 when any
box is off or not found or shows a WRONG CAMERA ("cannot confirm" alone does not make
it 1), 2 when the input cannot be used.

examples:
  mousereach-check-box-alignment still.png
  mousereach-check-box-alignment still1.png still2.png --scene "Multi.json"
  mousereach-check-box-alignment still.png --pc PC2 --json
  mousereach-check-box-alignment still.png --save-references
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mousereach-check-box-alignment",
        description="Check that each of the eight cameras of the recording picture is "
                    "zoomed and aimed alike, from the coloured reference square and "
                    "the tray in each box, and say what to change in the recording "
                    "program or on the camera. Also check that each box shows its own "
                    "camera, by comparing the mark above each square with saved "
                    "reference marks.",
        epilog=HELP_END % (frame_size() + (MAX_EMPTY,)), formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pictures", nargs="+", metavar="PICTURE",
                        help="one or more full-size frames of the recording picture "
                             "(or exactly eight 480x540 box pictures, in box order)")
    parser.add_argument("--pc", default="auto",
                        help="which recording PC the picture is from. Only matters when "
                             "the targets file has targets of their own for some PC "
                             "(the shipped one has a single target for every box). "
                             "Default 'auto': from this computer's name, through the lab "
                             "setting \"box_alignment\": {\"hosts\": {\"<computer "
                             "name>\": \"<PC name>\"}}")
    parser.add_argument("--scene", metavar="JSON",
                        help="the recording program's scene collection file (OBS: "
                             "<settings folder>/basic/scenes/<name>.json). Read only. "
                             "With it, the crop, scale and position to set are printed "
                             "for every box. The program writes this file when a "
                             "setting changes or it closes: use the file as it is now")
    parser.add_argument("--targets", metavar="JSON",
                        help="a targets file to use instead of the lab's or the one "
                             "shipped with MouseReach")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON instead of the table")
    parser.add_argument("--no-identity", action="store_true",
                        help="leave out the box identity part (is each camera in its "
                             "own box)")
    parser.add_argument("--save-references", action="store_true",
                        help="save the mark above each square of the (first) picture as "
                             "that box's reference for the box identity part, instead "
                             "of checking it. Only with the boxes known to be in order. "
                             "A box that is off target is not saved")
    parser.add_argument("--force", action="store_true",
                        help="with --save-references: also save boxes that are off "
                             "target")
    parser.add_argument("--references", metavar="FOLDER",
                        help="keep or look for the reference marks in this folder "
                             "instead of this user's MouseReach settings folder")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.force and not args.save_references:
        print("Cannot check: --force only goes with --save-references", file=sys.stderr)
        return 2
    identity, saved = None, None
    try:
        if args.save_references:
            pc, results, saved = save_references(args.pictures, args.pc, args.targets,
                                                 args.references, args.force)
        else:
            pc, results, identity = check_all(args.pictures, args.pc, args.scene,
                                              args.targets, not args.no_identity,
                                              args.references)
    except InputError as e:
        print("Cannot check: %s" % _ascii(e), file=sys.stderr)
        return 2
    if args.json:
        out = as_json(pc, results)
        if identity is not None:
            from mousereach.video_prep import box_identity
            out["identity"] = box_identity.as_json(identity)
        if saved is not None:
            out["references_saved"] = saved
        print(json.dumps(out, indent=2))
    else:
        print(full_report(pc, results, identity))
        if saved is not None:
            print("\nReference marks for the box identity check:")
            print("\n".join(_ascii(line) for line in saved))
    wrong = identity is not None and identity.any_wrong
    return 0 if all(r.status == ON_TARGET for r in results) and not wrong else 1


if __name__ == "__main__":
    sys.exit(main())

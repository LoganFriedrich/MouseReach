"""Does each box of the recording picture show the camera of THAT box?

Cameras of one make can share a serial number, so the recording program can
hand a source the wrong camera after a restart or a re-plug: the picture looks
fine and every later number is filed under the wrong box. Each box carries a
handwritten mark on the pale strip above its coloured reference square. The
marks are far too blurred to be read, so they are not read: the strip of each
box is COMPARED with a picture of it saved on a day the boxes were known to be
in order (the reference marks).

  save_references   cut the strip of each box out of a still, placed from the
                    measured crosshair, and file it with the date -- outside
                    the repository, in this user's MouseReach folder.
  identify          compare each box of a still with all saved references and
                    say per box: is box N | LOOKS LIKE BOX K | cannot confirm.

It never guesses. A box is named only when its best likeness is high AND
clearly above its likeness to every other reference; everything else is
"cannot confirm". Part of ``mousereach-check-box-alignment`` (box_alignment.py)
and of its window.

What is compared (measured on stills of two recording PCs, 16 boxes): the grey
picture of the strip with the slow shading and the pixel noise filtered out
(a band-pass), so that the room light and the camera's exposure do not count,
matched with a small search for the best place. A box against its own
reference half an hour later scored 0.99-1.00, after a 3 % zoom change 0.92 or
more (once 0.73: cannot confirm); against another box at most 0.76.
"""
from __future__ import annotations

import datetime
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from mousereach.video_prep import box_alignment as ba

# The strip, in pixels from the crosshair: (left, right, top, bottom). It holds
# the mark, the older marks left of it and the texture of the strip around them.
REGION = (-75, 45, -130, -42)
# How far, in pixels, the strip may sit from where the crosshair says.
SEARCH = 8
# The band kept of the grey picture: detail finer than FINE (noise) and shading
# slower than COARSE (light, exposure) are dropped. In pixels.
FINE, COARSE = 1.5, 6.0
# A box is named only at a likeness of at least MIN_SCORE to one reference that
# is at least MIN_MARGIN above its likeness to every other reference.
MIN_SCORE = 0.85
MIN_MARGIN = 0.15
# The margin under which a box's mark is too like another's to rely on, and
# should be redrawn bolder: reported when references are saved.
WEAK_MARGIN = 0.35

IS_BOX = "is this box"
WRONG = "wrong camera"
UNSURE = "cannot confirm"
NO_REFERENCE = "no reference"

FOLDER = "box_identity"
INDEX_FILE = "saved.json"


# =============================================================================
# THE STRIP AND ITS LIKENESS
# =============================================================================

def mark_patch(tile, square: ba.Square):
    """The strip above the square of one box picture (BGR), cut from the measured
    crosshair with SEARCH pixels to spare all round; None without a square.
    Where the strip runs out of the picture it is filled with its usual colour."""
    import numpy as np
    if not square.found:
        return None
    x, y = int(round(square.x)), int(round(square.y))
    left, right = x + REGION[0] - SEARCH, x + REGION[1] + SEARCH
    top, bottom = y + REGION[2] - SEARCH, y + REGION[3] + SEARCH
    x0, x1 = max(left, 0), min(right, tile.shape[1])
    y0, y1 = max(top, 0), min(bottom, tile.shape[0])
    if x1 - x0 < (right - left) * 0.75 or y1 - y0 < (bottom - top) * 0.75:
        return None
    inside = tile[y0:y1, x0:x1]
    patch = np.empty((bottom - top, right - left, 3), np.uint8)
    patch[:] = np.median(inside.reshape(-1, 3), axis=0)
    patch[y0 - top:y1 - top, x0 - left:x1 - left] = inside
    return patch


def _band(patch):
    import cv2
    import numpy as np
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(grey, (0, 0), FINE) - cv2.GaussianBlur(grey, (0, 0), COARSE)


def likeness(reference, patch) -> float:
    """How alike two strips are: 1 the same, about 0 unrelated. The reference's
    middle is looked for within SEARCH pixels in the other strip."""
    import cv2
    if reference is None or patch is None or reference.shape != patch.shape:
        return float("nan")
    middle = _band(reference)[SEARCH:-SEARCH, SEARCH:-SEARCH]
    if float(middle.std()) < 1e-3:
        return float("nan")
    return float(cv2.matchTemplate(_band(patch), middle, cv2.TM_CCOEFF_NORMED).max())


# =============================================================================
# THE SAVED REFERENCES
# =============================================================================

def store_root() -> Path:
    """Where reference marks are kept: beside this user's MouseReach settings."""
    from mousereach.config import config_file_path
    return config_file_path().parent / FOLDER


def _root(root) -> Path:
    return Path(root) if root else store_root()


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)) or "pc"


@dataclass
class Reference:
    box: int
    patch: object
    saved: str          # when, as in the folder name
    path: str


def load_references(pc: str, root=None) -> Dict[int, Reference]:
    """The newest saved reference of each box of ``pc``."""
    import cv2
    import numpy as np
    folder = _root(root) / _safe(pc)
    out: Dict[int, Reference] = {}
    if not folder.is_dir():
        return out
    for dated in sorted((d for d in folder.iterdir() if d.is_dir()), reverse=True):
        for box in range(1, len(ba.tile_boxes()) + 1):
            file = dated / ("box%d.png" % box)
            if box in out or not file.is_file():
                continue
            patch = cv2.imdecode(np.fromfile(str(file), dtype=np.uint8), cv2.IMREAD_COLOR)
            if patch is not None:
                out[box] = Reference(box, patch, dated.name, str(file))
    return out


def save_references(tiles: Sequence, results: Sequence[ba.BoxResult], pc: str, root=None,
                    force: bool = False, now: Optional[datetime.datetime] = None,
                    source: str = "") -> List[str]:
    """Save the strip of each box as its reference mark; one plain line per box.

    A box that is not on target is NOT saved unless ``force``: its strip would be
    cut at another zoom or place than the checks to come. A box whose square was
    not found cannot be saved at all. Older references are kept (a dated folder
    per save); the newest of each box is the one used."""
    import cv2
    now = now or datetime.datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H%M%S")
    folder = _root(root) / _safe(pc) / stamp
    lines, saved, patches = [], {}, {}
    for tile, result in zip(tiles, results):
        patch = mark_patch(tile, result.square)
        if patch is None:
            lines.append("Box %d: NOT saved - %s." % (
                result.box, "the strip above the square is cut off by the picture's edge"
                if result.square.found else "its square was not found"))
        elif result.status != ba.ON_TARGET and not force:
            lines.append("Box %d: NOT saved - the box is %s; set it right first, or "
                         "save anyway with --force." % (result.box, result.status))
        else:
            patches[result.box] = patch
    if patches:
        folder.mkdir(parents=True, exist_ok=True)
        for box, patch in patches.items():
            ok, data = cv2.imencode(".png", patch)
            (folder / ("box%d.png" % box)).write_bytes(data.tobytes())
            saved[str(box)] = "box%d.png" % box
        (folder / INDEX_FILE).write_text(json.dumps(
            {"saved": now.isoformat(timespec="seconds"), "pc": pc, "from": Path(source).name,
             "region": list(REGION), "search": SEARCH, "boxes": saved}, indent=2),
            encoding="ascii", errors="replace")
    # How far apart the saved marks are from each other, so a weak one shows now.
    for box in sorted(patches):
        rivals = {other: likeness(patches[other], patches[box])
                  for other in patches if other != box}
        rivals = {k: v for k, v in rivals.items() if v == v}
        line = "Box %d: saved" % box
        if rivals:
            nearest = max(rivals, key=rivals.get)
            margin = 1.0 - rivals[nearest]
            line += " (margin %.2f to box %d)" % (margin, nearest)
            if margin < MIN_MARGIN:
                line += " - TOO LIKE BOX %d: it cannot be told apart; redraw the mark " \
                        "bolder and different, then save again" % nearest
            elif margin < WEAK_MARGIN:
                line += " - rather like box %d: a bolder mark would be safer" % nearest
        lines.append(line + ".")
    lines.sort(key=lambda s: int(s.split()[1].rstrip(":")))
    lines.append("Reference marks of %d box(es) saved in %s." % (len(patches), folder)
                 if patches else "No reference marks saved.")
    return lines


def forget_references(pc: str, root=None) -> None:
    """Remove every saved reference of ``pc`` (used by tests)."""
    shutil.rmtree(_root(root) / _safe(pc), ignore_errors=True)


# =============================================================================
# THE CHECK
# =============================================================================

@dataclass
class Identity:
    box: int
    verdict: str
    looks_like: Optional[int] = None    # the reference it is most like
    score: Optional[float] = None       # likeness to that reference
    margin: Optional[float] = None      # ... above the next most alike
    own: Optional[float] = None         # likeness to this box's own reference
    says: str = ""


@dataclass
class IdentityReport:
    boxes: List[Identity] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    references: str = ""

    @property
    def any_wrong(self) -> bool:
        return any(b.verdict == WRONG for b in self.boxes)

    @property
    def unsure(self) -> List[int]:
        return [b.box for b in self.boxes if b.verdict in (UNSURE, NO_REFERENCE)]


def score_table(frames: Sequence[Sequence], references: Dict[int, Reference]):
    """Likeness of every box (row) to every reference (column, in ``sorted``
    order of the boxes that have one): the median over the frames."""
    import numpy as np
    order = sorted(references)
    count = len(ba.tile_boxes())
    stack = np.full((len(frames), count, len(order)), np.nan)
    for f, tiles in enumerate(frames):
        for i, tile in enumerate(tiles):
            patch = mark_patch(tile, ba.measure_tile(tile))
            for j, box in enumerate(order):
                stack[f, i, j] = likeness(references[box].patch, patch)
    seen = ~np.isnan(stack).all(axis=0)
    table = np.full(stack.shape[1:], np.nan)
    for i, j in zip(*np.nonzero(seen)):
        table[i, j] = np.nanmedian(stack[:, i, j])
    return order, table


def identify(frames: Sequence[Sequence], pc: str, root=None,
             references: Optional[Dict[int, Reference]] = None) -> IdentityReport:
    """Which box each box picture of ``frames`` (lists of the eight box pictures)
    shows, against the saved references of ``pc``."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if references is None:
        references = load_references(pc, root)
    report = IdentityReport(references=str(_root(root) / _safe(pc)))
    count = len(ba.tile_boxes())
    if not references:
        report.boxes = [Identity(b, NO_REFERENCE, says="Box %d: no reference mark saved." % b)
                        for b in range(1, count + 1)]
        report.notes.append(
            "No reference marks are saved for %s, so which camera is in which box was NOT "
            "checked. With the boxes known to be in order, save them once: "
            "mousereach-check-box-alignment STILL --save-references" % ba._ascii(pc))
        return report
    order, table = score_table(frames, references)
    filled = np.where(np.isnan(table), -1.0, table)
    rows, cols = linear_sum_assignment(-filled)
    paired = {int(r) + 1: order[int(c)] for r, c in zip(rows, cols) if filled[r, c] > -1}

    for i in range(count):
        box = i + 1
        row = table[i]
        one = Identity(box, UNSURE)
        if box in references:
            own = row[order.index(box)]
            one.own = None if np.isnan(own) else float(own)
        if np.isnan(row).all():
            one.says = "Box %d: cannot confirm - the strip above its square was not found." % box
            report.boxes.append(one)
            continue
        ranked = sorted(((float(v), order[j]) for j, v in enumerate(row) if not np.isnan(v)),
                        reverse=True)
        one.score, one.looks_like = ranked[0]
        one.margin = one.score - ranked[1][0] if len(ranked) > 1 else one.score
        sure = one.score >= MIN_SCORE and one.margin >= MIN_MARGIN
        if box not in references and not sure:
            one.verdict = NO_REFERENCE
            one.says = "Box %d: no reference mark saved for it." % box
        elif not sure:
            why = ("margin too small: %.2f like box %d, %.2f like box %d"
                   % (one.score, one.looks_like, ranked[1][0], ranked[1][1])
                   if one.score >= MIN_SCORE and len(ranked) > 1 else
                   "it is like no saved mark (best %.2f, box %d; %.2f is needed)"
                   % (one.score, one.looks_like, MIN_SCORE))
            one.says = ("Box %d: cannot confirm (%s)." if why.startswith("margin")
                        else "Box %d: cannot confirm - %s.") % (box, why)
        elif one.looks_like == box:
            one.verdict = IS_BOX
            one.says = "Box %d: is box %d (margin %.2f)." % (box, box, one.margin)
        else:
            one.verdict = WRONG
            one.says = ("Box %d: LOOKS LIKE BOX %d - WRONG CAMERA? (likeness %.2f, margin "
                        "%.2f%s)." % (box, one.looks_like, one.score, one.margin,
                                      "; its own mark %.2f" % one.own
                                      if one.own is not None else ""))
        report.boxes.append(one)

    wrong = {b.box: b.looks_like for b in report.boxes if b.verdict == WRONG}
    told = set()
    for box, like in sorted(wrong.items()):
        if wrong.get(like) == box and box < like:
            report.notes.append("Boxes %d and %d are SWAPPED: each shows the other's camera. "
                                "Exchange the cameras of the two sources in the recording "
                                "program." % (box, like))
            told.update((box, like))
    for box, like in sorted(wrong.items()):
        if box in told:
            continue
        twice = [b.box for b in report.boxes
                 if b.box != box and b.looks_like == like and b.verdict in (IS_BOX, WRONG)]
        if twice:
            report.notes.append("Box %d shows the same camera as box %d (that of box %d): "
                                "one camera is used twice." % (box, twice[0], like))
        else:
            report.notes.append("Box %d shows the camera of box %d." % (box, like))
    # The best pairing of all boxes with all references at once (each reference
    # used once) is a second opinion: where it differs from a box's own verdict,
    # say so rather than hide it.
    for b in report.boxes:
        other = paired.get(b.box)
        if b.verdict == IS_BOX and other is not None and other != b.box:
            report.notes.append("Box %d is confirmed by its own mark, though pairing all "
                                "boxes at once would give it the mark of box %d: look at it."
                                % (b.box, other))
    if report.unsure and not wrong:
        report.notes.append(
            "Could NOT confirm box %s. That is not a wrong camera, only no proof of the "
            "right one: check that nothing covers the strip above the square and that the "
            "box is on target; if the mark was redrawn, save the references again."
            % ", ".join(str(b) for b in report.unsure))
    return report


def table(report: IdentityReport) -> str:
    """The ASCII "box identity" part of the report."""
    lines = ["Box identity (is each camera in its own box? compared with the saved "
             "reference marks)",
             "box  looks like  likeness  margin  own mark | result",
             "---  ----------  --------  ------  -------- | ------"]
    num = lambda v: "-" if v is None else "%.2f" % v
    for b in report.boxes:
        lines.append("%-3d  %10s  %8s  %6s  %8s | %s" % (
            b.box, "box %d" % b.looks_like if b.looks_like else "-", num(b.score),
            num(b.margin), num(b.own), b.verdict.upper()))
    lines.append("")
    lines.extend(ba._ascii(b.says) for b in report.boxes)
    if report.notes:
        lines.append("")
        lines.extend(ba._ascii(n) for n in report.notes)
    lines.append("")
    if report.any_wrong:
        lines.append("WRONG CAMERA in box %s. Do not record until it is put right." % ", ".join(
            str(b.box) for b in report.boxes if b.verdict == WRONG))
    elif not report.unsure:
        lines.append("Every box shows its own camera.")
    else:
        lines.append("No wrong camera seen; %d of %d boxes confirmed." % (
            sum(b.verdict == IS_BOX for b in report.boxes), len(report.boxes)))
    return "\n".join(lines)


def as_json(report: IdentityReport) -> dict:
    return {"any_wrong": report.any_wrong, "not_confirmed": report.unsure,
            "references": report.references, "notes": report.notes,
            "boxes": [asdict(b) for b in report.boxes]}

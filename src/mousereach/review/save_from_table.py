"""Save a person's review work for many videos from a table.

WHY THIS EXISTS
---------------
The segmentation fixer saves one video's cuts at a time. When the answers are
already written down (a spreadsheet of boundary frames), typing them in one
video at a time adds nothing and invites slips. This reads the table, checks
each video, and saves it through the fixer's own save
(hand_cuts.save_fixer_cuts), so a video saved here is the video the fixer would
have saved: the same marks, the same archive, the same release rule.

The command (``mousereach-save-from-table``) and the window action on the
Review Queues tab (save_from_table_dialog.py) call the same functions here.

THE CUTS TABLE
--------------
A CSV file (Excel: Save As "CSV"), one row per boundary::

    video,boundary,frame
    20250101_ABC0101_P1,1,212
    20250101_ABC0101_P1,2,2015
    ...                                  (boundaries 1 to 21)

or one row per video, the video and then its 21 frames in order::

    video,frame1,frame2, ... ,frame21

One bad video is refused with its reason; the others are still saved.

Qt-free. ASCII-only console output.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from . import filming_problem, hand_cuts, review_claims

# A table frame this close to a cut already on file, and not equal to it, is
# recorded as that cut MOVED; farther, as one cut removed and another added.
# About a sixth of the usual stretch between two tray moves.
MOVED_WITHIN_FRAMES = 300

SAVED, WOULD_SAVE, REFUSED = "saved", "would save", "refused"


class TableError(ValueError):
    """The table as a whole cannot be read (no such file, wrong columns)."""


@dataclass
class Result:
    video: str
    status: str
    message: str = ""
    lines: List[str] = field(default_factory=list)   # per segment

    @property
    def refused(self) -> bool:
        return self.status == REFUSED


class Refused(Exception):
    """This one video is not saved; the message says why."""


# ---------------------------------------------------------------- the table

def clean_video_name(text) -> str:
    """The video's name as the folders carry it: no path, no file ending."""
    name = str(text or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\.(mp4|avi|mkv)$", "", name, flags=re.IGNORECASE)


def read_rows(path) -> List[List[str]]:
    """The non-empty rows of a CSV file as Excel writes it (with or without a
    byte-order mark; comma, semicolon or tab between cells)."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252")
    except OSError as e:
        raise TableError("The table cannot be read: %s" % e)
    head = text.split("\n", 1)[0]
    delimiter = max((",", ";", "\t"), key=head.count)
    rows = [[c.strip() for c in r] for r in csv.reader(text.splitlines(), delimiter=delimiter)]
    return [r for r in rows if any(r)]


def _whole(text) -> Optional[int]:
    m = re.fullmatch(r"(\d+)(\.0*)?", str(text).strip())
    return int(m.group(1)) if m else None


def read_cuts_table(path) -> Dict[str, object]:
    """``{video: [frame of boundary 1, 2, ...]}`` in the table's order of
    videos. A video whose rows are wrong maps to a ``Refused`` instead."""
    rows = read_rows(path)
    if len(rows) < 2:
        raise TableError("The table has no rows under its heading.")
    head = [h.lower() for h in rows[0]]
    if not head or head[0] != "video":
        raise TableError("The first column must be headed 'video'.")
    long_form = "boundary" in head and "frame" in head
    if not long_form and len(head) < 3:
        raise TableError("The columns must be video, boundary, frame (one row per "
                         "boundary), or video followed by one column per boundary.")
    given: Dict[str, dict] = {}
    bad: Dict[str, str] = {}
    for line, row in enumerate(rows[1:], start=2):
        video = clean_video_name(row[0])
        if not video:
            raise TableError("Row %d names no video." % line)
        cuts = given.setdefault(video, {})
        if long_form:
            cell = dict(zip(head, row))
            pairs = [(_whole(cell.get("boundary", "")), _whole(cell.get("frame", "")))]
        else:
            values = row[1:]
            while values and not values[-1]:
                values.pop()
            pairs = [(i, _whole(v)) for i, v in enumerate(values, start=1)]
        for number, frame in pairs:
            if number is None or frame is None:
                bad.setdefault(video, "row %d: boundary and frame must be whole numbers" % line)
            elif number in cuts:
                bad.setdefault(video, "row %d: boundary %d is listed twice" % (line, number))
            else:
                cuts[number] = frame
    out: Dict[str, object] = {}
    for video, cuts in given.items():
        if video in bad:
            out[video] = Refused(bad[video])
        elif sorted(cuts) != list(range(1, len(cuts) + 1)):
            out[video] = Refused("the boundaries must be numbered 1, 2, 3 ... with none "
                                 "left out")
        else:
            out[video] = [cuts[n] for n in range(1, len(cuts) + 1)]
    return out


def choose(table: dict, videos: Optional[Iterable[str]]) -> List[str]:
    """The videos to work on: all of the table's, or the named ones."""
    if not videos:
        return list(table)
    return list(dict.fromkeys(clean_video_name(v) for v in videos))


# ---------------------------------------------------------------- cuts

def _video_length(bundle: Path, stem: str, seg: dict) -> int:
    """The video's frame count: the segments file's, else the pose file's (as
    the segmenter counts it), else the video's own. 0 when none can be read."""
    n = int(seg.get("total_frames") or 0)
    if n:
        return n
    video = bundle / ("%s.mp4" % stem)
    if not video.is_file():
        try:
            man = json.loads((bundle / ("%s_manifest.json" % stem)).read_text())
            video = Path(man["canonical_video_path"])
        except Exception:
            pass
    try:
        pose = hand_cuts.find_pose_file(bundle, stem, video.parent)
        if pose is not None:
            import pandas as pd
            return len(pd.read_hdf(pose))
    except Exception:
        pass
    if video.is_file():
        import cv2
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    return max(n, 0)


def _check_frames(frames: List[int]) -> None:
    """In order, none doubled, and a finished set by the same check the fixer's
    Save asks (hand_cuts.finished_cuts)."""
    for i, (a, b) in enumerate(zip(frames, frames[1:]), start=1):
        if b <= a:
            raise Refused("the frames are not in order: boundary %d is at frame %d, "
                          "boundary %d at %d" % (i, a, i + 1, b))
        if b - a <= hand_cuts.DOUBLED_CUT_FRAMES:
            raise Refused("boundaries %d and %d are almost on the same frame (%d and %d), "
                          "usually one tray move listed twice" % (i, i + 1, a, b))
    try:
        hand_cuts.finished_cuts(frames)
    except filming_problem.ProblemError as e:
        raise Refused("%s A video with fewer segments has a filming problem: save it "
                      "in the segmentation fixer." % e)


def _cut_calls(old: List[int], new: List[int], carried: dict, by: str) -> list:
    """The boundary_calls records the fixer would store for a person who made
    ``old`` into ``new``: accepted, moved, added, and removed. A cut a person
    already called on this visit keeps its record."""
    now = hand_cuts.datetime.now

    def record(frame, action, shown=None):
        rec = {"frame": int(frame), "action": action, "by": by, "at": now().isoformat()}
        if shown is not None:
            rec["shown_frame"] = int(shown)
        return rec

    unused = set(old) - set(new)
    calls = {}
    for f in new:
        if f in carried:
            calls[f] = carried[f]
        elif f in old:
            calls[f] = record(f, "accepted", f)
        else:
            near = min(unused, key=lambda o: abs(o - f), default=None)
            if near is not None and abs(near - f) <= MOVED_WITHIN_FRAMES:
                unused.discard(near)
                calls[f] = record(f, "moved", near)
            else:
                calls[f] = record(f, "added")
    return ([calls[f] for f in sorted(calls)]
            + [record(f, "removed") for f in sorted(unused)])


def _plan_cuts(bundle: Path, stem: str, frames: List[int], by: str, replace_own: bool) -> dict:
    """Everything the fixer would check before saving ``frames`` into
    ``bundle``; raises Refused. Writes nothing."""
    from mousereach.config import is_outcome_free_tray
    from .resegmented import carried_calls, resegmented_since_entry
    if not bundle.is_dir():
        raise Refused("not in the re-segmentation queue (cuts are only set there)")
    if is_outcome_free_tray(stem):
        raise Refused("Easy and Flat trays are not segmented")
    refusal = hand_cuts.save_refusal(bundle, stem)
    if refusal:
        raise Refused(refusal)
    seg_path = bundle / ("%s_segments.json" % stem)
    if seg_path.is_file():
        try:
            seg = json.loads(seg_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise Refused("its segments file cannot be read (%s)" % e)
    elif hand_cuts.is_uncut_bundle(bundle):
        seg = {}
    else:
        raise Refused("it has no segments file and nothing says why it is in the queue")
    if seg.get(filming_problem.KEY) or filming_problem.suggestion(bundle, stem):
        raise Refused("it has a filming problem recorded or suggested: save it in the "
                      "segmentation fixer, which asks about it")
    notes = []
    done, _why = resegmented_since_entry(bundle, stem)
    mine = seg.get("corrected_by") == by
    if done:
        already = "%s saved its cuts on %s, since it was sent here" % (
            seg.get("corrected_by"), seg.get("corrected_at"))
        if not (replace_own and mine):
            raise Refused(already + ("; they are not replaced" if not mine else
                                     "; use --replace-own to replace your own"))
        if (bundle / ("%s_deep_review_cleared.json" % stem)).exists():
            raise Refused(already + " and the video has been released from the queue")
        notes.append("replaces your cuts of %s" % seg.get("corrected_at"))
    elif seg.get("boundary_source") == "human":
        notes.append("replaces cuts set by %s on %s, before it was sent back"
                     % (seg.get("corrected_by"), seg.get("corrected_at")))

    _check_frames(frames)
    length = _video_length(bundle, stem, seg)
    if length <= 0:
        raise Refused("the video's length is not known (no pose file or video to read)")
    outside = [f for f in frames if not 0 <= f < length]
    if outside:
        raise Refused("frame %d is outside the video (0 to %d)" % (outside[0], length - 1))

    old = sorted(filming_problem.persons_cuts(seg))
    carried = {} if done or not seg else carried_calls(bundle, stem, seg)
    carried = {f: r for f, r in carried.items() if f in old}
    lost = sorted(set(carried) - set(frames))
    if lost:
        others = sorted({str(carried[f].get("by")) for f in lost} - {by})
        if others or not replace_own:
            raise Refused("it moves or removes boundaries already answered by %s (frames "
                          "%s)%s" % (", ".join(others) or by,
                                     ", ".join(map(str, lost[:10])),
                                     "" if others else "; use --replace-own if they are yours"))
        carried = {f: r for f, r in carried.items() if f in frames}
    calls = _cut_calls(old, frames, carried, by)

    lines = []
    for i, (a, b) in enumerate(zip(frames, frames[1:]), start=1):
        note = []
        for which, f in (("starts", a), ("next starts", b)):
            if f not in old:
                note.append("%s on a new frame" % which)
        lines.append("segment %2d: frames %d to %d%s"
                     % (i, a, b - 1, "  (%s)" % "; ".join(note) if note else ""))
    from .release_cli import _names_segmentation, _routing_reason
    reason = _routing_reason(bundle, stem)
    if (bundle / ("%s_routing.json" % stem)).is_file() and _names_segmentation(reason):
        notes.append("saving releases it from the queue")
    else:
        notes.append("saving does NOT release it: it was routed for '%s'"
                     % (reason or "an unrecorded reason"))
    return {"seg": seg, "seg_path": seg_path, "old": old, "calls": calls,
            "length": length, "lines": lines, "notes": notes}


def _save_one_video(bundle: Path, stem: str, frames: List[int], by: str,
                    dry_run: bool, replace_own: bool) -> Result:
    if dry_run:
        plan = _plan_cuts(bundle, stem, frames, by, replace_own)
        holder = review_claims.holder(bundle)
        if holder:
            plan["notes"].append("open in a review window (%s); close it before saving" % holder)
        return Result(stem, WOULD_SAVE, "; ".join(plan["notes"]), plan["lines"])

    if not bundle.is_dir():
        raise Refused("not in the re-segmentation queue (cuts are only set there)")
    held = (str(review_claims.claims_dir(bundle)), stem) in review_claims._held
    if held or not review_claims.claim(bundle):
        raise Refused("open in a review window (%s)" % (review_claims.holder(bundle) or "here"))
    try:
        plan = _plan_cuts(bundle, stem, frames, by, replace_own)
        try:
            _removed, words = hand_cuts.save_fixer_cuts(
                plan["seg_path"], stem, plan["seg"], frames, plan["old"], plan["calls"], by,
                length=plan["length"], cleared_by=by)
        except hand_cuts.HandCutsNotSaved as e:
            raise Refused(str(e))
        released = (bundle / ("%s_deep_review_cleared.json" % stem)).exists()
        message = ("released. " if released else "not released. ") + words.strip()
        return Result(stem, SAVED, message, plan["lines"])
    finally:
        review_claims.release(bundle)


def default_cuts_queue() -> Optional[Path]:
    from mousereach.config import Paths
    queue = getattr(Paths, "DEEP_REVIEW", None)
    return Path(queue) if queue else None


def save_cuts_from_table(table_path, answered_by: str, videos=None, dry_run: bool = False,
                         replace_own: bool = False, queue_dir=None,
                         progress: Optional[Callable[[Result], None]] = None) -> List[Result]:
    """Check, and unless ``dry_run`` save, the cuts of each chosen video of the
    table. One Result per video; a refused video does not stop the others."""
    by = str(answered_by or "").strip()
    if not by:
        raise TableError("Say who these answers are from (the answered-by label).")
    queue = Path(queue_dir) if queue_dir else default_cuts_queue()
    if queue is None or not queue.is_dir():
        raise TableError("The re-segmentation queue folder was not found (%s)." % queue)
    table = read_cuts_table(table_path)
    results = []
    for stem in choose(table, videos):
        try:
            frames = table.get(stem)
            if frames is None:
                raise Refused("not in the table")
            if isinstance(frames, Refused):
                raise frames
            result = _save_one_video(queue / stem, stem, frames, by, dry_run, replace_own)
        except Refused as e:
            result = Result(stem, REFUSED, str(e))
        except Exception as e:       # one broken video must not stop the rest
            result = Result(stem, REFUSED, "could not be saved: %s: %s" % (type(e).__name__, e))
        results.append(result)
        if progress:
            progress(result)
    return results


# ---------------------------------------------------------------- report

def report(results: List[Result], dry_run: bool) -> str:
    """The outcome in plain lines: each video, its segments on a dry run, and
    the count."""
    out = []
    for r in results:
        out.append("%s: %s%s" % (r.video, r.status.upper(), " - " + r.message if r.message else ""))
        if dry_run:
            out += ["    " + line for line in r.lines]
    refused = sum(1 for r in results if r.refused)
    out.append("%d video(s) %s, %d refused.%s"
               % (len(results) - refused, "would be saved" if dry_run else "saved", refused,
                  " Dry run: nothing was written." if dry_run else ""))
    return "\n".join(out)


# ---------------------------------------------------------------- command

CUTS_HELP = """\
Save segment cuts for many videos from a table, as the segmentation fixer
(mousereach-fix-segmentation) saves them one video at a time.

TABLE (CSV; in Excel use Save As "CSV"), one row per boundary:
    video,boundary,frame
    20250101_ABC0101_P1,1,212
    20250101_ABC0101_P1,2,2015
    ...  (boundaries 1 to 21 for each video)
or one row per video:  video,frame1,frame2,...,frame21
A boundary is the frame where the wall is on the slit middle.

A video is refused, with the reason, and the others are still saved, when:
it is not in the re-segmentation queue; it does not have 21 boundaries; the
frames are not in increasing order, are (almost) doubled or lie outside the
video; a person has saved its cuts since it was sent there; it moves a
boundary a person has already answered; a review window has it open; or it has
a filming problem (use the fixer for that).

SAVING CHANGES, for each video, exactly what the fixer changes: the segments
file is replaced (the old one is archived), reaches, outcomes, assignments and
features computed from the old cuts are archived and removed, and the video is
released from the queue when it was sent there for its cuts. People's review
answers are kept. Videos not named, and refused videos, are left alone.

example:
    mousereach-save-from-table cuts cuts.csv --answered-by "my name" --dry-run
    mousereach-save-from-table cuts cuts.csv --answered-by "my name"
"""


def _common_arguments(p) -> None:
    p.add_argument("table", type=Path, help="the CSV table (see above)")
    p.add_argument("--answered-by", required=True, metavar="LABEL",
                   help="who these answers are from; stored with them (required)")
    p.add_argument("--video", nargs="+", metavar="VIDEO", default=None,
                   help="only these videos of the table (default: every video in it)")
    p.add_argument("--dry-run", action="store_true",
                   help="check and print per video and segment what would be saved; "
                        "write nothing")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mousereach-save-from-table",
        description="Save review work for many videos from a table, through the same "
                    "save the review windows use. The same action is on the Review "
                    "Queues tab.")
    sub = ap.add_subparsers(dest="what", required=True, metavar="{cuts}")
    cuts = sub.add_parser("cuts", help="segment cuts (boundary frames)",
                          description=CUTS_HELP,
                          formatter_class=argparse.RawDescriptionHelpFormatter)
    _common_arguments(cuts)
    cuts.add_argument("--replace-own", action="store_true",
                      help="also replace cuts or boundary answers that were saved under "
                           "this same --answered-by label, on a video still waiting in "
                           "the queue. Another person's are never replaced.")
    cuts.add_argument("--queue-dir", type=Path, default=None,
                      help="the queue folder (default: the re-segmentation queue)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    def say(text):
        print(str(text).encode("ascii", "replace").decode("ascii"))

    try:
        results = save_cuts_from_table(
            args.table, args.answered_by, videos=args.video, dry_run=args.dry_run,
            replace_own=args.replace_own, queue_dir=args.queue_dir)
    except TableError as e:
        say(e)
        return 2
    say(report(results, args.dry_run))
    return 1 if any(r.refused for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())

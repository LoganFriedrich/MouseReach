"""The phone reviewer's walk through the re-segmentation queue.

Everything that decides WHICH video is next, WHAT is on file for it and WHAT a
save writes is the segmentation fixer's own code:

- the queue, its order and the state of a video: review/reseg_state.py;
- the claim: review/review_claims.py, so a video open on the phone is never
  handed to a desktop window and the reverse;
- the calls on boundaries, the unfinished draft, the gates and the save:
  review/hand_cuts.py;
- filming problems: review/filming_problem.py.

Every change is written at once to the video's unfinished draft, the file the
segmentation fixer reads and writes, so a dropped connection loses nothing and
either tool can carry on where the other stopped.

Nothing here is Qt or napari; a window turns these calls into buttons.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, List, Optional

from mousereach.review import filming_problem as fp
from mousereach.review import hand_cuts as hc
from mousereach.review import reseg_state, review_claims

logger = logging.getLogger(__name__)

# "Here" within this many frames of a boundary moves that boundary.
OVERRIDE_WINDOW = 90
# A video left untouched this long is let go (as the phone triage window).
IDLE_RELEASE_S = 30 * 60
CLAIM_TOUCH_EVERY_S = 60
UNDO_DEPTH = 200
# The expected next boundary is looked for this far around one typical
# stretch after the last (a part of the typical stretch).
PREDICT_WITHIN = 0.25
DEFAULT_FPS = 60.0
DEFAULT_STRETCH_S = 30

NO_VIDEO = "No video is open."


def probe_video(path: Path) -> tuple:
    """(frame count, frames per second) the video file says it has."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        return (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                float(cap.get(cv2.CAP_PROP_FPS) or 0.0))
    finally:
        cap.release()


class ResegSession:
    """One reviewer's walk through the re-segmentation queue ``queue_dir``
    (default: the configured re-segmentation queue)."""

    def __init__(self, queue_dir: Optional[Path] = None, group: Optional[str] = None,
                 override_window: int = OVERRIDE_WINDOW,
                 video_probe: Callable = probe_video):
        if queue_dir is None:
            from mousereach.config import Paths
            queue_dir = getattr(Paths, "DEEP_REVIEW", None)
            if queue_dir is None:
                raise ValueError("No re-segmentation queue is configured.")
        self.queue_dir = Path(queue_dir)
        self.group = (group or "").strip() or None
        self.override_window = int(override_window)
        self._probe = video_probe
        self.lock = threading.RLock()
        self.last_used = time.time()
        self._queue: Optional[List[Path]] = None
        self.message = ""           # why next_video last gave nothing
        self.saved_here = 0
        self._clear_video()

    # ------------------------------------------------------------------ queue

    def _clear_video(self) -> None:
        self.bundle: Optional[Path] = None
        self.stem: Optional[str] = None
        self.seg_path: Optional[Path] = None
        self.video_path: Optional[Path] = None
        self.seg: dict = {}
        self.uncut = False
        self.n_frames = 0
        self.fps = DEFAULT_FPS
        self.frame = 0
        self.candidates: List[dict] = []
        self.original_boundaries: List[int] = []
        self.problem: Optional[dict] = None
        self.why_short = ""
        self.why_full = ""
        self.draft_loaded = False
        self.autosave_error = ""
        self._kept: List[int] = []
        self._calls: Dict[int, dict] = {}
        self._removed: List[dict] = []
        self._landed: Optional[int] = None
        self._undo: List[tuple] = []
        self._note = ""
        self._claim_touched = 0.0

    def refresh_queue(self) -> int:
        """List the queue again; returns how many videos wait."""
        with self.lock:
            if not self.queue_dir.is_dir():
                self.message = "Queue not found: %s" % self.queue_dir
                self._queue = []
            else:
                self._queue, _ = reseg_state.queue_listing(self.queue_dir, self.group)
            return len(self._queue)

    def remaining(self) -> int:
        """Videos left in the list, the open one included."""
        return len(self._queue or [])

    def next_video(self) -> bool:
        """Open the next video that needs its cuts set, by the segmentation
        fixer's order, and claim it. The open one is left as it is (a typed
        note is written). False when nothing is left, or when the note could
        not be written (``message`` says which)."""
        with self.lock:
            self.last_used = time.time()
            self.message = ""
            if self.bundle is not None:
                if not self._keep_note():
                    return False
                left = self.bundle
                self._let_go()
                self._queue = [b for b in self._queue or [] if b != left]
            if self._queue is None:
                self.refresh_queue()
            while self._queue:
                b = self._queue[0]
                if not reseg_state.still_waiting(b):
                    self._queue.pop(0)
                    continue
                if not review_claims.claim(b):
                    logger.info("Phone re-segmentation: skipped %s, open in a review "
                                "window (%s)", b.name, review_claims.holder(b) or "unknown")
                    self._queue.pop(0)
                    continue
                try:
                    self._open(b)
                    return True
                except Exception as err:
                    logger.warning("Phone re-segmentation: could not open %s: %s",
                                   b.name, err)
                    self._queue.pop(0)
                    review_claims.release(b)
                    self._clear_video()
            self.message = self.message or "Nothing in the queue needs its cuts checked."
            return False

    def skip(self) -> bool:
        """Leave the video as it is and open the next one."""
        return self.next_video()

    def set_group(self, group: Optional[str]) -> None:
        """Offer only ``group``'s videos from now on (None: all)."""
        with self.lock:
            self.release()
            self.group = (group or "").strip() or None
            self._queue = None

    def _open(self, bundle: Path) -> None:
        state = reseg_state.load_state(bundle)
        self.bundle = Path(bundle)
        self.stem = state["stem"]
        self.seg_path = state["seg_path"]
        self.seg = state["seg"]
        self.uncut = state["uncut"]
        self.candidates = state["candidates"]
        self.original_boundaries = state["original_boundaries"]
        self.problem = state["problem"]
        self.why_short, self.why_full = state["why_short"], state["why_full"]
        self.draft_loaded = bool(state["draft"])
        self._kept = list(state["boundaries"])
        self._calls = dict(state["calls"])
        self._removed = list(state["removed_calls"])
        self.n_frames = state["n_frames"]
        self.fps = float(self.seg.get("fps") or DEFAULT_FPS)
        self.video_path = reseg_state.find_video_file(self.bundle, self.stem)
        if not self.n_frames and self.video_path is not None:
            try:
                self.n_frames = int(self._probe(self.video_path)[0])
            except Exception as err:
                logger.warning("Could not read the length of %s: %s", self.stem, err)
        self.frame = self._kept[0] if self._kept else 0
        self._landed = None

    def _let_go(self) -> None:
        if self.bundle is not None:
            review_claims.release(self.bundle)
        self._clear_video()

    def release(self) -> None:
        """Let the video go (a typed note is written first)."""
        with self.lock:
            if self.bundle is not None:
                self._keep_note()
            self._let_go()

    close = release

    def release_if_idle(self, now: Optional[float] = None) -> bool:
        """Release the video when nothing used it for IDLE_RELEASE_S."""
        now = time.time() if now is None else now
        with self.lock:
            if self.bundle is not None and now - self.last_used > IDLE_RELEASE_S:
                logger.info("Phone re-segmentation: %s let go after %d idle minutes",
                            self.stem, IDLE_RELEASE_S // 60)
                self.release()
                return True
        return False

    def keep_claim(self) -> None:
        """Looking is use: keep the claim fresh, at most once a minute."""
        with self.lock:
            now = self.last_used = time.time()
            if self.bundle is not None and now - self._claim_touched >= CLAIM_TOUCH_EVERY_S:
                self._claim_touched = now
                review_claims.touch(self.bundle)

    def _refusal(self) -> str:
        """Why nothing may be written for the open video, '' when it may."""
        if self.bundle is None:
            return NO_VIDEO
        if not self.bundle.is_dir():
            return ("%s is no longer in the re-segmentation queue (the watcher or "
                    "another window moved it). Nothing was saved." % self.stem)
        if not review_claims.claim(self.bundle):
            return ("%s is now open in another review window (%s). Nothing was saved."
                    % (self.stem, review_claims.holder(self.bundle) or "unknown"))
        return ""

    # ------------------------------------------------------------- boundaries

    def boundaries(self) -> List[dict]:
        """Every boundary in frame order, removed ones included:
        ``{"index", "frame", "origin": "algorithm"|"placed",
        "call": None|"accepted"|"moved"|"added"|"removed", "shown_frame"}``."""
        with self.lock:
            out = []
            for f in self._kept:
                rec = self._calls.get(f) or {}
                action = rec.get("action")
                out.append({"frame": f, "call": action,
                            "origin": "placed" if action == "added" else "algorithm",
                            "shown_frame": rec.get("shown_frame")})
            kept = set(self._kept)
            gone = {int(r["frame"]) for r in self._removed} - kept
            out += [{"frame": f, "call": "removed", "origin": "algorithm",
                     "shown_frame": None} for f in gone]
            out.sort(key=lambda d: d["frame"])
            for i, d in enumerate(out):
                d["index"] = i
            return out

    def kept_frames(self) -> List[int]:
        with self.lock:
            return list(self._kept)

    def goto(self, frame: int) -> int:
        """The video is on ``frame`` now; returns it, held inside the video."""
        with self.lock:
            self.frame = self._clamp(frame)
            self._landed = None
            self.keep_claim()
            return self.frame

    def jump(self, index: int) -> Optional[int]:
        """Go to boundary ``index``; returns its frame, None for no such one."""
        with self.lock:
            all_ = self.boundaries()
            if not 0 <= index < len(all_):
                return None
            self.frame = all_[index]["frame"]
            self._landed = index
            self.keep_claim()
            return self.frame

    def current(self) -> Optional[int]:
        """Index of the boundary the person is on: the one a jump landed on,
        else the nearest at or before the current frame; None before the first."""
        with self.lock:
            if self._landed is not None:
                return self._landed
            before = [d["index"] for d in self.boundaries() if d["frame"] <= self.frame]
            return before[-1] if before else None

    def next_uncalled(self, after: Optional[int] = None) -> Optional[int]:
        """Index of the first boundary nobody answered after ``after`` (else
        the first anywhere); None when every one is answered."""
        with self.lock:
            left = [d["index"] for d in self.boundaries() if d["call"] is None]
            later = [i for i in left if after is not None and i > after]
            return (later or left or [None])[0]

    def _clamp(self, frame: int) -> int:
        frame = max(0, int(frame))
        return min(frame, self.n_frames - 1) if self.n_frames > 0 else frame

    def _index_of(self, frame: int) -> Optional[int]:
        return next((d["index"] for d in self.boundaries() if d["frame"] == frame), None)

    def _too_close(self, frame: int, but: Optional[int] = None) -> Optional[int]:
        return next((b for b in self._kept
                     if b != but and abs(b - frame) <= hc.DOUBLED_CUT_FRAMES), None)

    def _refused(self, reason: str) -> Dict[str, Any]:
        return {"ok": False, "action": None, "reason": reason, "frame": None,
                "index": None, "from": None}

    def _snapshot(self) -> None:
        self._undo.append((list(self._kept), dict(self._calls), list(self._removed),
                           self.frame))
        del self._undo[:-UNDO_DEPTH]

    def _done(self, action: str, frame: int, moved_from: Optional[int] = None) -> Dict[str, Any]:
        self.frame = frame
        self._landed = self._index_of(frame)
        self._autosave()
        return {"ok": True, "action": action, "reason": self.autosave_error,
                "frame": frame, "index": self._landed, "from": moved_from}

    def place_here(self, frame: int) -> Dict[str, Any]:
        """"The wall is on the slit middle here": move the boundary within
        ``override_window`` frames to ``frame``, else add one there. Returns
        ``{"ok", "action": "moved"|"added"|None, "frame", "index", "from",
        "reason"}``."""
        with self.lock:
            self.last_used = time.time()
            why = self._refusal()
            if why:
                return self._refused(why)
            frame = int(frame)
            if frame < 0 or (self.n_frames and frame >= self.n_frames):
                return self._refused("Frame %d is not in this video." % frame)
            near = [b for b in self._kept if abs(b - frame) <= self.override_window]
            old = min(near, key=lambda b: abs(b - frame)) if near else None
            close = self._too_close(frame, but=old)
            if close is not None:
                return self._refused("There is already a boundary at frame %d: two cannot "
                                     "be %d frames or less apart." % (close, hc.DOUBLED_CUT_FRAMES))
            self._snapshot()
            if old is None:
                self._kept = sorted(self._kept + [frame])
                self._calls[frame] = hc.call_record(frame, "added")
                return self._done("added", frame)
            was = self._calls.pop(old, None) or {}
            self._kept = sorted([b for b in self._kept if b != old] + [frame])
            if was.get("action") == "added":
                self._calls[frame] = hc.call_record(frame, "added")
                return self._done("moved", frame, old)
            self._calls[frame] = hc.call_record(frame, "moved", shown=old)
            return self._done("moved", frame, old)

    def accept(self, index: int) -> Dict[str, Any]:
        """"Yes": the boundary is right where it is. A removed one comes back."""
        with self.lock:
            self.last_used = time.time()
            why = self._refusal()
            if why:
                return self._refused(why)
            all_ = self.boundaries()
            if not 0 <= index < len(all_):
                return self._refused("There is no boundary %d." % (index + 1))
            d = all_[index]
            frame = d["frame"]
            if d["origin"] == "placed":
                self._landed = index
                return self._refused("That boundary was placed by a person already.")
            if d["call"] == "removed":
                close = self._too_close(frame)
                if close is not None:
                    return self._refused("There is already a boundary at frame %d." % close)
            self._snapshot()
            if d["call"] == "removed":
                self._kept = sorted(self._kept + [frame])
                self._removed = [r for r in self._removed if int(r["frame"]) != frame]
            self._calls[frame] = hc.call_record(frame, "accepted", shown=frame)
            return self._done("accepted", frame)

    def remove(self, index: int) -> Dict[str, Any]:
        """"None": there is no boundary here."""
        with self.lock:
            self.last_used = time.time()
            why = self._refusal()
            if why:
                return self._refused(why)
            all_ = self.boundaries()
            if not 0 <= index < len(all_) or all_[index]["call"] == "removed":
                return self._refused("There is no boundary to remove there.")
            d = all_[index]
            frame = d["frame"]
            self._snapshot()
            self._kept.remove(frame)
            self._calls.pop(frame, None)
            if d["origin"] != "placed":
                self._removed.append(hc.removal_record(frame))
            return self._done("removed", frame)

    def clear_all(self) -> Dict[str, Any]:
        """Start over: the algorithm's boundaries are removed, placed ones
        dropped."""
        with self.lock:
            self.last_used = time.time()
            why = self._refusal()
            if why:
                return self._refused(why)
            self._snapshot()
            for f in self._kept:
                if (self._calls.get(f) or {}).get("action") != "added":
                    self._removed.append(hc.removal_record(f))
            self._kept, self._calls = [], {}
            self._landed = None
            self._autosave()
            return {"ok": True, "action": "cleared", "reason": self.autosave_error,
                    "frame": self.frame, "index": None, "from": None}

    def undo(self) -> Dict[str, Any]:
        """Take back the last place, accept, remove or clear."""
        with self.lock:
            self.last_used = time.time()
            why = self._refusal()
            if why:
                return self._refused(why)
            if not self._undo:
                return self._refused("Nothing to undo.")
            self._kept, self._calls, self._removed, self.frame = self._undo.pop()
            self._landed = None
            self._autosave()
            return {"ok": True, "action": "undone", "reason": self.autosave_error,
                    "frame": self.frame, "index": self.current(), "from": None}

    def can_undo(self) -> bool:
        return bool(self._undo)

    def last_boundary(self, frame: int) -> Optional[int]:
        """Frame of the nearest kept boundary before ``frame``."""
        with self.lock:
            before = [b for b in self._kept if b < frame]
            return before[-1] if before else None

    def next_boundary(self, frame: int) -> Optional[int]:
        """Frame of the nearest kept boundary after ``frame``."""
        with self.lock:
            return next((b for b in self._kept if b > frame), None)

    def typical_spacing(self) -> int:
        """Median frames between boundaries: of the kept ones when there are at
        least three, else of the algorithm's, else 30 s of video."""
        with self.lock:
            for cuts in (self._kept, self.original_boundaries):
                if len(cuts) >= 3:
                    return int(median(b - a for a, b in zip(cuts, cuts[1:])))
            return int(DEFAULT_STRETCH_S * self.fps)

    def _proposed(self) -> List[int]:
        return sorted(set(self.original_boundaries)
                      | {int(c["frame"]) for c in self.candidates})

    def predicted_next(self, frame: int) -> int:
        """Where the boundary after the last kept one at or before ``frame`` is
        expected."""
        with self.lock:
            before = [b for b in self._kept if b <= frame]
            if not before:
                if self.original_boundaries:
                    return self._clamp(self.original_boundaries[0])
                proposed = self._proposed()
                return self._clamp(proposed[0]) if proposed else 0
            last, step = before[-1], self.typical_spacing()
            target = last + step
            near = [f for f in self._proposed()
                    if f > last and abs(f - target) <= PREDICT_WITHIN * step]
            return self._clamp(min(near, key=lambda f: abs(f - target)) if near else target)

    def spacing_report(self) -> List[dict]:
        """For each kept boundary ``{"index", "frame", "gap_frames", "gap_s",
        "flag": "short"|"long"|"ok"}``: the stretch since the one before."""
        with self.lock:
            gaps = [b - a for a, b in zip(self._kept, self._kept[1:])]
            usual = float(median(gaps)) if gaps else 0.0
            out = []
            for i, f in enumerate(self._kept):
                gap = gaps[i - 1] if i else None
                out.append({"index": self._index_of(f), "frame": f, "gap_frames": gap,
                            "gap_s": None if gap is None else gap / self.fps,
                            "flag": "ok" if gap is None else
                            reseg_state.stretch_flag(gap, usual)})
            return out

    def counts(self) -> Dict[str, int]:
        with self.lock:
            return {"kept": len(self._kept), "needed": fp.FULL_BOUNDARIES,
                    "uncalled": len(hc.uncalled_cuts(self._kept, self._calls))}

    def doubtful_frames(self) -> List[int]:
        """Kept cuts the segmenter itself left to a person."""
        from mousereach.review.resegmented import doubtful_frames
        with self.lock:
            return doubtful_frames(self.seg, self._kept)

    # ------------------------------------------------------- draft and notes

    def _autosave(self) -> None:
        self.autosave_error = ""
        try:
            self._write_unfinished()
        except OSError as e:
            logger.warning("Could not keep the unfinished cuts of %s: %s", self.stem, e)
            self.autosave_error = "The unfinished cuts were not saved: %s" % e

    def _write_unfinished(self) -> None:
        hc.save_unfinished(
            self.bundle, self.stem, self.seg, self._kept,
            [self._calls[f] for f in sorted(self._calls) if f in self._kept],
            self._removed, hc.login_name(), self.problem)

    def set_notes(self, text: str) -> None:
        """What is typed in Notes; written to the video's review by save, skip
        and release."""
        with self.lock:
            self.last_used = time.time()
            self._note = str(text or "")

    def notes(self) -> str:
        return self._note

    def earlier_notes(self) -> List[str]:
        with self.lock:
            if self.bundle is None or not self.bundle.is_dir():
                return []
            try:
                return hc.video_notes(self.bundle, self.stem)
            except Exception as e:
                logger.warning("Could not read the notes of %s: %s", self.stem, e)
                return ["The notes of this video could not be read."]

    def _keep_note(self) -> bool:
        """Write the typed note. False when it could not be; it is then kept."""
        text = self._note.strip()
        if not text or self.bundle is None or not self.bundle.is_dir():
            return True
        try:
            hc.add_video_note(self.bundle, self.stem, text, self.seg)
        except Exception as e:
            logger.warning("Could not save the note of %s: %s", self.stem, e)
            self.message = "Your note could not be saved (%s)." % e
            return False
        self._note = ""
        return True

    # ------------------------------------------------------- filming problem

    def problem_words(self) -> str:
        doc = self.problem
        if not doc:
            return ""
        if doc.get("from_video"):
            source = ("Said in triage" if doc.get("from_video") == self.stem
                      else "Suggested from %s" % doc.get("from_video"))
            return "%s: %s Check it." % (source, fp.words(doc))
        return "%s Applied when you save." % fp.words(doc)

    def others_of_recording(self) -> List[str]:
        """The recording's other videos that are still in a review queue."""
        with self.lock:
            if self.stem is None:
                return []
            return [s for s in fp.same_recording(self.stem)
                    if fp.where(s)[0].endswith("queue")]

    def set_problem(self, kind: Optional[str], pellets: str = "", note: str = "",
                    others=(), close_video: Optional[Callable] = None) -> Dict[str, Any]:
        """The person's filming-problem answer (filming_problem.CHOICES;
        ``kind`` None removes it). "unusable" sets the video aside at once and
        opens the next one; ``close_video`` must then let go of the video file
        (an open file cannot be moved). ``others`` are videos of the recording
        with the same problem. Returns ``{"ok", "reason", "message", "next"}``."""
        with self.lock:
            self.last_used = time.time()
            out = {"ok": False, "reason": "", "message": "", "next": False}
            why = self._refusal()
            if why:
                return dict(out, reason=why)
            if kind is None:
                self.problem = None
                self._autosave()
                return dict(out, ok=True, message="Answer removed.")
            by = hc.login_name()
            stem, db = self.stem, None
            try:
                if kind == fp.UNUSABLE:
                    if not str(note or "").strip():
                        raise fp.ProblemError("Write a short note saying what is wrong "
                                              "with the video.")
                    doc = fp.record(kind, "", note, by)
                    from mousereach.watcher.db_location import open_watcher_db_if_present
                    db, _ = open_watcher_db_if_present()
                    if close_video is not None:
                        close_video()
                    self._keep_note()
                    fp.set_aside(self.bundle, stem, doc["note"], by, db=db)
                else:
                    doc = fp.record(kind, pellets, note, by,
                                    fp.plan(self._kept, kind, pellets))
                    self.problem = doc
                    self._autosave()
            except fp.ProblemError as e:
                return dict(out, reason=str(e))
            message = doc and fp.words(doc)
            if others:
                done = fp.apply_to_recording(stem, doc, list(others), db=db)
                message += "".join(" %s: %s." % (k, ", ".join(v))
                                   for k, v in done.items() if v)
            if kind == fp.UNUSABLE:
                self._note = ""
                return dict(out, ok=True, message="Set aside: %s." % stem,
                            next=self.next_video())
            return dict(out, ok=True, message=message)

    # ------------------------------------------------------------------- save

    def all_there_is_guess(self) -> str:
        """Which segments the kept boundaries are, to start the answer from."""
        with self.lock:
            return fp.first_guess(max(0, len(self._kept) - 1), self.problem)

    def check_first(self) -> List[str]:
        """Where a boundary may be missing, to show before "this is all"."""
        with self.lock:
            return fp.check_first(self._kept, self.n_frames)

    def needs_all_there_is(self) -> bool:
        """True when a finished save needs "this is all the video has"."""
        with self.lock:
            return (len(self._kept) >= 2
                    and hc.must_ask_all_there_is(len(self._kept), self.problem))

    def _length(self) -> int:
        """The video's length for a first segments file: from its pose file, as
        the segmenter takes it; else the video's own frame count."""
        if not self.uncut:
            return self.n_frames
        try:
            pose = hc.find_pose_file(self.bundle, self.stem,
                                     self.video_path.parent if self.video_path else None)
            if pose is not None:
                import pandas as pd
                return int(len(pd.read_hdf(pose)))
        except Exception as e:
            logger.warning("Could not read the pose file of %s: %s", self.stem, e)
        return int(self.n_frames or 0)

    def _checked(self, all_there_is: bool, pellets: Optional[str], allow_doubled: bool,
                 drop_suggestion: bool):
        """The segmentation fixer's gates, in its order: ``(reasons, cuts to
        write, problem, whether it was named now)``."""
        cuts = list(self._kept)
        if not cuts:
            return ["Nothing to save."], None, None, False
        if len(cuts) < 2:
            return ["At least two cuts are needed to make a segment."], None, None, False
        reasons = []
        left = hc.uncalled_cuts(cuts, self._calls)
        if left:
            reasons.append(
                "%d of %d boundaries have not been accepted or moved yet (frames %s)."
                % (len(left), len(cuts),
                   ", ".join(str(f) for f in left[:10]) + (" ..." if len(left) > 10 else "")))
        doubled = hc.doubled_cuts(cuts)
        if doubled and not allow_doubled:
            reasons.append("These cuts are almost on the same frame: %s."
                           % "; ".join("%d and %d" % d for d in doubled))
        problem, named_now, to_write = self.problem, False, None
        if hc.must_ask_all_there_is(len(cuts), problem):
            if not all_there_is:
                reasons.append("%d of %d boundaries. Add the missing ones, say this is all "
                               "the video has, or save as unfinished."
                               % (len(cuts), fp.FULL_BOUNDARIES))
                return reasons, None, None, False
            try:
                problem, _ = fp.all_there_is(
                    cuts, pellets or fp.first_guess(len(cuts) - 1, problem), hc.login_name())
                named_now = True
            except fp.ProblemError as e:
                return reasons + [str(e)], None, None, False
        if problem and problem.get("from_video"):
            if not drop_suggestion:
                reasons.append("Suggested problem not checked: %s Answer it, or save "
                               "without it." % self.problem_words())
            problem = None
        try:
            to_write, problem = hc.finished_cuts(cuts, problem)
        except fp.ProblemError as e:
            reasons.append(str(e))
        return reasons, to_write, problem, named_now

    def can_save(self, finished: bool = True, all_there_is: bool = False,
                 pellets: Optional[str] = None, allow_doubled: bool = False,
                 drop_suggestion: bool = False) -> List[str]:
        """Why Save would be refused, in plain words; empty when it would not."""
        with self.lock:
            why = self._refusal()
            if why:
                return [why]
            if not finished:
                return []
            reasons, _, _, _ = self._checked(all_there_is, pellets, allow_doubled,
                                             drop_suggestion)
            if self.uncut and self._length() <= 0:
                reasons.append("This video has no segments file and its video could not be "
                               "opened, so its length is not known.")
            return reasons

    def save(self, finished: bool = True, all_there_is: bool = False,
             pellets: Optional[str] = None, allow_doubled: bool = False,
             drop_suggestion: bool = False) -> Dict[str, Any]:
        """The segmentation fixer's Save (``finished``) or "Save as unfinished,
        finish later", then the next video is opened.

        Returns ``{"saved", "finished", "released", "stem", "short", "message",
        "reasons", "next"}``; when not saved, ``reasons`` says why and the video
        stays open."""
        with self.lock:
            self.last_used = time.time()
            out = {"saved": False, "finished": finished, "released": False,
                   "stem": self.stem, "short": "", "message": "", "reasons": [],
                   "next": False}

            def refused(reasons):
                return dict(out, reasons=reasons, short="Not saved.",
                            message=" ".join(reasons))

            why = self._refusal()
            if why:
                return refused([why])
            if not self._keep_note():
                return refused([self.message])
            stem, bundle, n = self.stem, self.bundle, len(self._kept)
            if not finished:
                try:
                    self._write_unfinished()
                except OSError as e:
                    return refused(["The unfinished cuts were not saved: %s" % e])
                short, message = hc.unfinished_words(stem, n)
                self.saved_here += 1
                return dict(out, saved=True, short=short, message=message,
                            next=self.next_video())
            reasons = self.can_save(True, all_there_is, pellets, allow_doubled, drop_suggestion)
            if reasons:
                return refused(reasons)
            _, to_write, problem, named_now = self._checked(
                all_there_is, pellets, allow_doubled, drop_suggestion)
            cuts, original = list(self._kept), list(self.original_boundaries)
            try:
                removed, release_words = hc.save_fixer_cuts(
                    self.seg_path, stem, self.seg, to_write, original,
                    hc.calls_to_store(cuts, self._calls, self._removed), hc.login_name(),
                    problem=problem, length=self._length())
            except hc.HandCutsNotSaved as e:
                return refused([str(e)])
            except hc.AnswersNotMarked as e:
                return refused(["The cuts are saved, but the pellets that cannot be used "
                                "could not be marked (%s). Press Save again." % e])
            message = hc.saved_words(stem, cuts, original, removed, release_words)
            released = hc.is_released(bundle, stem)
            if named_now:
                hc.suggest_to_recording(stem, problem)
            self.saved_here += 1
            return dict(out, saved=True, released=released, message=message,
                        short="Saved %d cuts. %s." % (
                            len(cuts), "Released" if released else "Not released"),
                        next=self.next_video())

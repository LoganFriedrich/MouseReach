"""The phone reviewer's walk through the triage queue.

Everything that decides WHAT is asked and WHAT an answer is comes from
review/triage_answers.py, the code the desktop review window runs:

- the next video: the queue folder's bundles, the lab's priority order and a
  random draw inside the group (pick_by_priority), the window's eligibility
  rules (triage_bundle_eligible), and the window's claim (review_claims), so a
  video open on the phone is never handed to a desktop window and the reverse;
- the pellets asked: build_segment_list, restore_saved_review, open_pellets;
- the question: segment_triage with the same reach candidates (the same pose,
  candidate_reach_ids), outcome_default, reach_choices;
- the record and its checks: triage_record, answer_check, double_check;
- the save: write_review, after every answer (the desktop's "Save").

Nothing here is Qt; window.py turns these calls into the window.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from mousereach.review import review_claims
from mousereach.review import triage_answers as ta

logger = logging.getLogger(__name__)

# A video left untouched this long is let go (its claim released, its
# pictures dropped): the lab's tools close themselves after 30 minutes
# without activity so an idle tool holds no memory, and a phone left in a
# pocket must not keep a video from the desktop reviewers. The window closes
# itself after the same time (window.IDLE_CLOSE_S), which lets the video go.
IDLE_RELEASE_S = 30 * 60
CLAIM_TOUCH_EVERY_S = 60

NOT_RECORDED_TEXT = (
    "Nothing was recorded for this pellet.\n\nIf what you see really happens "
    "to a different pellet than the one shown, the cuts are wrong here: do not "
    "answer -- write what you saw in the notes and press \"Resegment\". "
    "Otherwise choose a reach inside this pellet's frames.")


class PhoneTriageError(Exception):
    """Something the person must be told; nothing was saved."""


class TriageSession:
    """One reviewer's walk through the triage queue ``pending_dir`` (the queue
    folder that holds one bundle folder per video)."""

    def __init__(self, pending_dir: Path, group: Optional[str] = None,
                 frame_source=None):
        from .frames import FrameSource
        self.pending_dir = Path(pending_dir)
        self.group = group
        self._frame_source_cls = frame_source or FrameSource
        self.lock = threading.RLock()
        self.seen: set = set()          # bundles passed this session
        self.bundle: Optional[Path] = None
        self.frames = None
        self.last_used = time.time()
        self._clear_video()

    # ------------------------------------------------------------------ video

    def _clear_video(self) -> None:
        self.stem = None
        self.manifest = None
        self.video_path = None
        self.algo: Dict[str, Any] = {}
        self.segment_list: List[Dict[str, Any]] = []
        self.records: Dict[int, Dict[str, Any]] = {}
        self.unmatched: List[Dict[str, Any]] = []
        self.restore_notes: List[str] = []
        self.walk: List[int] = []       # segment indices asked, in order
        self.pos = 0                    # index in ``walk`` of the pellet shown
        self.dlc_df = None
        self._cand_cache: Dict[int, Any] = {}
        self.tier = None
        self.saved_here = 0
        self.review_seen = None         # the review file as last read or written here
        self._claim_touched = 0.0

    def release(self) -> None:
        """Let the video go: its claim, its file, its pictures."""
        with self.lock:
            if self.frames is not None:
                try:
                    self.frames.close()
                except Exception:
                    pass
                self.frames = None
            if self.bundle is not None:
                review_claims.release(self.bundle)
                self.bundle = None
            self._clear_video()

    def release_if_idle(self, now: Optional[float] = None) -> bool:
        """Release the video when nothing used it for IDLE_RELEASE_S."""
        now = time.time() if now is None else now
        with self.lock:
            if self.bundle is not None and now - self.last_used > IDLE_RELEASE_S:
                logger.info("Phone triage: %s let go after %d idle minutes",
                            self.stem, IDLE_RELEASE_S // 60)
                self.release()
                return True
        return False

    def set_group(self, group: Optional[str]) -> None:
        """Offer only ``group``'s videos from now on (None: all of them, in the
        lab's order). The open video is let go like any other video left."""
        with self.lock:
            self.release()
            self.group = (group or "").strip() or None

    def _pool(self) -> List[Path]:
        """The queue folder's bundles by name (the window lists the folder the
        same way: _review_pool_paths_unfiltered), narrowed to the group."""
        from mousereach.review.queue_groups import filter_bundles
        out = []
        try:
            with os.scandir(self.pending_dir) as it:
                for e in it:
                    if e.is_dir() and not e.name.startswith((".", "_")):
                        out.append(Path(e.path))
        except OSError:
            pass
        return filter_bundles(out, self.group)

    def next_video(self) -> bool:
        """Open the next video that needs a person: the lab's priority order
        picks a group, a random draw a video inside it, and that video is
        checked with the window's rules and claimed. False when nothing is
        left."""
        with self.lock:
            if self.bundle is not None:
                self.seen.add(str(self.bundle))
            self.release()
            pool = [b for b in self._pool() if str(b) not in self.seen]
            while pool:
                b, tier = ta.pick_by_priority(pool)
                pool.remove(b)
                if not ta.triage_bundle_eligible(b):
                    self.seen.add(str(b))
                    continue
                if not review_claims.claim(b):
                    logger.info("Phone triage: skipped %s, open in a review window (%s)",
                                b.name, review_claims.holder(b) or "unknown")
                    continue
                try:
                    if self._open(b):
                        self.tier = tier
                        return True
                except Exception as err:
                    logger.warning("Phone triage: could not open %s: %s", b.name, err)
                self.seen.add(str(b))
                review_claims.release(b)
                self.bundle = None
                self._clear_video()
            return False

    def _open(self, bundle: Path) -> bool:
        """Load ``bundle`` (already claimed). False when it has no open pellet."""
        from mousereach.review.bundle_media import resolve_bundle_video
        from mousereach.review.causal_review_io import bundle_manifest_path
        manifest = json.loads(bundle_manifest_path(bundle).read_text(encoding="utf-8"))
        video = resolve_bundle_video(manifest, bundle)
        if video is None:
            raise RuntimeError("no video at the manifest's path and none in the bundle")
        self.bundle = Path(bundle)
        self.manifest = dict(manifest)
        self.video_path = Path(video)
        self.stem = ta.video_stem_of(video)
        self.algo = ta.load_algo_files(self.bundle, self.stem)
        self.segment_list, _other = ta.build_segment_list(
            self.algo["segments"], self.algo["reaches"], self.algo["outcomes"],
            self.algo["assignments"])
        # A checker's suggestions for the open pellets: what the window starts
        # on, never an answer (as the desktop, attach_video_suggestions).
        ta.attach_video_suggestions(self.segment_list, self.stem, _other)
        candidates = [self.bundle]
        if self.video_path.parent not in candidates:
            candidates.append(self.video_path.parent)
        restored = ta.restore_saved_review(self.stem, candidates, self.segment_list,
                                           self.algo["segments"])
        self.records = restored.records
        self.unmatched = restored.unmatched
        self.restore_notes = list(restored.notes)
        self.walk = ta.open_pellets(ta.triaged_indices(self.segment_list),
                                    self.segment_list, restored, self.stem, candidates)
        self.pos = 0
        if not self.walk:
            return False
        self.dlc_df = ta.read_pose(ta.pose_candidates(
            self.video_path, self.stem, self.manifest, self.bundle))
        shown, _scale = ta.display_video(self.video_path)
        self.frames = self._frame_source_cls(shown)
        review_claims.touch(self.bundle)
        self.review_seen = self._review_signature()
        self.last_used = time.time()
        self._fill_current()
        return True

    def _review_file(self) -> Path:
        return self.bundle / ("%s_causal_review.json" % self.stem)

    def _review_signature(self):
        """The bundle's review file as it is now: (size, mtime_ns), or None."""
        try:
            st = self._review_file().stat()
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _keep_claim(self) -> None:
        """Touch the claim while the reviewer works on one pellet, so a long
        look without a save does not let the claim go idle for a window.
        At most once a minute (frames are asked many times a second)."""
        now = time.time()
        if self.bundle is not None and now - self._claim_touched >= CLAIM_TOUCH_EVERY_S:
            review_claims.touch(self.bundle)
            self._claim_touched = now

    def _fill_current(self) -> None:
        seg = self.current_segment()
        if seg is not None and self.frames is not None:
            try:
                self.frames.fill(seg["start_frame"], seg["end_frame"])
            except Exception as err:
                logger.warning("Phone triage: could not start decoding %s: %s",
                               self.stem, err)

    # ----------------------------------------------------------------- pellet

    def current_segment(self) -> Optional[Dict[str, Any]]:
        if not self.walk or self.pos >= len(self.walk):
            return None
        return self.segment_list[self.walk[self.pos]]

    def _cand_ids(self, seg):
        sn = seg["segment_num"]
        if sn not in self._cand_cache:
            ta.note_when_the_pellet_left(seg, self.dlc_df)
            self._cand_cache[sn] = ta.candidate_reach_ids(seg, self.dlc_df)
        return self._cand_cache[sn]

    def ensure_video(self) -> bool:
        """A video with an open pellet is open (one is picked if not)."""
        with self.lock:
            self.last_used = time.time()
            if self.current_segment() is not None:
                return True
            return self.next_video()

    def state(self) -> Dict[str, Any]:
        """Everything the window shows for the pellet on screen."""
        with self.lock:
            if not self.ensure_video():
                return {"done": True,
                        "message": ("No %s videos left to triage in this queue." % self.group
                                    if self.group else
                                    "Nothing left to triage in this queue.")}
            self._keep_claim()
            seg = self.current_segment()
            cand_ids = self._cand_ids(seg)
            kind, cands = ta.segment_triage(seg, cand_ids)
            rec = self.records.get(seg["segment_num"])
            choices = ta.reach_choices(seg, cand_ids, rec)
            require = ta.requires_outcome_pick(kind)
            sentinel, preselected = ta.outcome_default(seg, require)
            pinned = cands[0] if (kind == "outcome_uncertain" and cands) else None
            n = self.frames.n_frames if self.frames is not None else 0
            reaches = []
            for i, r in enumerate(choices.ordered):
                reaches.append({"index": i, "start": r["start"], "end": r["end"],
                                "reach_id": r.get("reach_id"),
                                "candidate": i < choices.n_candidates,
                                "likely": i == choices.best,
                                "suggested": i == choices.suggested})
            # The one likely reach: named in the text, selected in the list and
            # shown on load (relevant_reach, as reach_choices' default).
            chosen = (None if ta.opens_at_end(seg, rec)
                      else ta.relevant_reach(seg, rec, cand_ids))
            named = choices.ordered[choices.default] if choices.default is not None else chosen
            same = lambda r: bool(r and chosen) and (
                r.get("start"), r.get("end")) == (chosen["start"], chosen["end"])
            earlier = same(((rec or {}).get("human") or {}).get("causal_reach"))
            return {
                "done": False,
                "video": self.stem,
                "pellet_index": self.pos + 1,
                "pellet_count": len(self.walk),
                "segment_num": seg["segment_num"],
                "pellet_num": seg["pellet_num"],
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "opening_frame": ta.opening_frame(seg, rec, cand_ids, n),
                "untouched_frame": ta.untouched_frame(seg, n),
                "n_frames": n,
                "fps": self.frames.fps if self.frames is not None else 60.0,
                "kind": kind,
                "algo_outcome": seg.get("outcome"),
                "flag_reason": ta.plain_flag_reason(seg.get("flag_reason")),
                "suggested_reach": ({"start": named["start"], "end": named["end"],
                                     "reach_id": named.get("reach_id")}
                                    if named else None),
                "reach_basis": ta.starting_reach_basis(seg, rec, cand_ids),
                "suggestion_is_algo_call": same(seg.get("causal_reach")),
                "suggestion_is_earlier_answer": earlier,
                # an earlier answer's reach that is not a listed one (typed)
                "default_typed": ([chosen["start"], chosen["end"]]
                                  if earlier and choices.default is None else None),
                "checker_suggestion": ta.suggestion_label(seg) or None,
                "outcome_choices": list(ta.OUTCOME_CHOICES),
                "outcome_required": bool(sentinel),
                "outcome_preselected": preselected,
                "reaches": reaches,
                "default_reach": choices.default,
                "pinned_reach": pinned,
                "no_reach_outcomes": list(ta.OUTCOMES_WITHOUT_A_REACH),
                "earlier": list(self.restore_notes),
            }

    def _reach_pick(self, seg, choices, reach: Optional[Dict[str, Any]]):
        """The reach the window named, as the desktop picker reads it
        (_read_reach_pick): a listed reach by its index, or typed frames
        snapped to a detected reach (snap_to_detected_reach)."""
        if not reach:
            return None
        if reach.get("typed") is not None:
            s, e = (int(x) for x in reach["typed"])
            return ta.snap_to_detected_reach(s, e, seg.get("all_reaches") or [])
        i = int(reach["index"])
        if not 0 <= i < len(choices.ordered):
            raise PhoneTriageError("That reach is not in this pellet's list.")
        r = choices.ordered[i]
        return {"start": r["start"], "end": r["end"], "reach_id": r.get("reach_id")}

    def answer(self, segment_num: int, outcome: Optional[str],
               reach: Optional[Dict[str, Any]], bounds: Optional[Dict[str, int]],
               notes: str = "", keep: bool = False,
               advance: bool = True) -> Dict[str, Any]:
        """Record the answer to the pellet on screen and save the review.

        ``outcome`` one of OUTCOME_CHOICES or None (nothing picked);
        ``reach`` {"index": i} for a listed reach, {"typed": [first, last]} for
        one the person added, None for no reach; ``bounds`` the causal reach's
        first and last frame as the person confirmed them ("start here" /
        "end here"); ``keep`` the person already chose "Keep my answer".

        Returns {"saved": True, ...} and moves to the next pellet, or
        {"ask": text} (double check: nothing saved), or raises
        PhoneTriageError (nothing saved)."""
        with self.lock:
            self.last_used = time.time()
            seg = self.current_segment()
            if seg is None or int(segment_num) != seg["segment_num"]:
                raise PhoneTriageError("The pellet on screen is out of date; nothing was saved.")
            if outcome is not None and outcome not in ta.OUTCOME_CHOICES:
                raise PhoneTriageError("Unknown outcome: %s" % outcome)
            if not review_claims.claim(self.bundle):
                raise PhoneTriageError(
                    "%s is now open in a review window (%s); nothing was saved. "
                    "Close the window to let it go." % (
                        self.stem, review_claims.holder(self.bundle) or "unknown"))
            if self._review_signature() != self.review_seen:
                # Someone else saved this video's review since the phone read
                # it: saving now would write over their answers.
                raise PhoneTriageError(
                    "%s was saved elsewhere since the phone opened it; nothing was "
                    "saved. Close the window to let it go." % self.stem)
            cand_ids = self._cand_ids(seg)
            kind, cands = ta.segment_triage(seg, cand_ids)
            choices = ta.reach_choices(seg, cand_ids)
            pinned = cands[0] if (kind == "outcome_uncertain" and cands) else None
            # An outcome that cannot have a causal reach clears the reach, as
            # the desktop's picker does (_sync_reach_picker_to_outcome).
            if outcome in ta.OUTCOMES_WITHOUT_A_REACH:
                reach = None
            pick = self._reach_pick(seg, choices, reach)
            # The causal reach's first and last frame: as confirmed in the
            # window, else the named reach's own frames (the desktop fills its
            # bounds row the same way, _fill_causal_bounds).
            named = pick if pick is not None else pinned
            if named is None:
                confirmed = None
            elif bounds:
                confirmed = {"start": int(bounds["start"]), "end": int(bounds["end"])}
            else:
                fr = named.get("typed") or (named["start"], named["end"])
                confirmed = {"start": int(fr[0]), "end": int(fr[1])}
            require = ta.requires_outcome_pick(kind)
            sentinel, _pre = ta.outcome_default(seg, require)
            if outcome is None:
                outcome_text = ta.OUTCOME_PICK_SENTINEL if sentinel else seg.get("outcome")
            else:
                outcome_text = outcome
            rec = ta.triage_record(seg, kind, outcome_text=outcome_text,
                                   reach_pick=pick, pinned_reach=pinned,
                                   abnormal_ranges=[], notes=notes or "",
                                   bounds=confirmed)
            problem, recorded = ta.answer_check(
                rec, ta.segmentation_is_human(self.algo.get("segments")))
            if problem and not recorded:
                raise PhoneTriageError("%s\n\n%s" % (problem, NOT_RECORDED_TEXT))
            warnings = []
            if problem:
                warnings.append("%s\n\n%s" % (problem, ta.RESEG_NOTE))
            question = ta.double_check(rec, self.records, self.algo.get("outcomes"),
                                       self.stem)
            if question is not None:
                if not keep:
                    return {"ask": question.text}
                ta.keep_answer(rec, question)
            from mousereach.review.causal_review_io import ReviewFolderGone
            self.records[rec["segment_num"]] = rec
            problems: List[str] = []
            try:
                saved = ta.write_review(
                    video_stem=self.stem, review_dir=self.bundle, algo_dir=self.bundle,
                    segment_list=self.segment_list, review_records=self.records,
                    unmatched_answers=self.unmatched,
                    segments_data=self.algo.get("segments"), video_path=self.video_path,
                    in_queue_bundle=True, problems=problems)
            except ReviewFolderGone as gone:
                # The desktop's words (causal_review_widget._save_review).
                logger.warning("%s: %s", self.stem, gone)
                raise PhoneTriageError("\n\n".join(
                    ["[NOT SAVED IN THE QUEUE] %s" % self.stem] + problems + [str(gone)]))
            self.review_seen = self._review_signature()
            self.saved_here += 1
            review_claims.touch(self.bundle)
            warnings.extend(saved.problems)
            if saved.index_error:
                warnings.append("Your answer is saved. The shared review index was "
                                "not updated (%s); it is written again with the "
                                "next save." % saved.index_error)
            from mousereach.review.causal_review_io import is_answered
            answered = is_answered(rec)
            if advance:
                self._advance()
            return {"saved": True, "answered": answered,
                    "segment_num": rec["segment_num"], "warnings": warnings,
                    "file": saved.path.name}

    def needs_desktop(self, segment_num: int) -> Dict[str, Any]:
        """Leave the pellet on screen for the desktop: nothing is saved for
        it, it stays in the queue, and the next pellet is shown."""
        with self.lock:
            self.last_used = time.time()
            seg = self.current_segment()
            if seg is None or int(segment_num) != seg["segment_num"]:
                raise PhoneTriageError("The pellet on screen is out of date; nothing was saved.")
            self._advance()
            return {"skipped": True, "segment_num": seg["segment_num"]}

    def send_for_resegmentation(self, note: str = "") -> Dict[str, Any]:
        """The desktop triage window's "Escalate: bad segmentation ->
        re-segmentation" (causal_review_widget._escalate_to_deep_review), by
        its own functions: the watcher database opened as it opens it, the
        notes text after its reason, the video file let go, then
        review_gate.escalate_to_deep_review moves the whole video to the
        re-segmentation queue. Answers already saved travel with the bundle.
        Returns {"message": the desktop's words}; raises PhoneTriageError when
        nothing moved."""
        from mousereach.review.causal_review_widget import (CausalReviewWidget,
                                                            _record_note)
        from mousereach.watcher.review_gate import (ESCALATED_FOR_SEGMENTATION,
                                                    escalate_to_deep_review)
        with self.lock:
            self.last_used = time.time()
            if self.bundle is None:
                raise PhoneTriageError("No video is open.")
            if not review_claims.claim(self.bundle):
                raise PhoneTriageError(
                    "%s is now open in a review window (%s); nothing was moved."
                    % (self.stem, review_claims.holder(self.bundle) or "unknown"))
            note = (note or "").strip()
            reason = ESCALATED_FOR_SEGMENTATION + (" -- %s" % note if note else "")
            db, db_note = CausalReviewWidget._watcher_db_for_move()
            if self.frames is not None:        # the open mp4 cannot be moved
                try:
                    self.frames.close()
                except Exception:
                    pass
                self.frames = None
            stem, bundle = self.stem, self.bundle
            report: Dict[str, Any] = {}
            try:
                escalate_to_deep_review(stem, Path(bundle), reason, db=db, report=report)
            except Exception as e:
                logger.exception("Phone triage: escalate to re-segmentation failed")
                raise PhoneTriageError("Could not escalate %s: %s" % (stem, e))
            logger.info("Phone triage: %s escalated to re-segmentation", stem)
            self.seen.add(str(bundle))
            review_claims.release(bundle)
            self.bundle = None
            self._clear_video()
            return {"message": "%s moved to the re-segmentation queue (re-segmentation)."
                               % stem + (db_note or _record_note(report))}

    def _advance(self) -> None:
        self.pos += 1
        if self.current_segment() is None:
            self.next_video()
        else:
            self._fill_current()

    def picture(self, n: int) -> bytes:
        """Frame ``n`` of the video on screen, inside the pellet's stretch."""
        with self.lock:
            self.last_used = time.time()
            self._keep_claim()
            seg = self.current_segment()
            frames = self.frames
        if seg is None or frames is None:
            raise PhoneTriageError("No video is open.")
        if not seg["start_frame"] <= int(n) <= seg["end_frame"]:
            raise PhoneTriageError("Frame %d is outside this pellet." % int(n))
        return frames.picture(int(n))

"""mousereach-rerun-from-segmentation -- treat chosen TRIAGE videos as if they were coming out of segmentation.

WHAT IT DOES
------------
A person names videos that sit in the TRIAGE queue (a list file, or a project). Each one is taken back from the queue and run again from the
segmentation step: the segmenter (tray-chain, 3.0.0) cuts it again (a precomputed result is used when it is valid, segmentation/core/records.py), and it continues through reach
detection, outcomes, reach assignment, the quality check, the hand-score check and the review gate, and ends filed or in a queue again. For every video the command
says what it did.

IT REUSES, IT DOES NOT PARALLEL
-------------------------------
  * the take-back is review_return._return_to_processing, the function the return scan uses for a reviewed video: the same bundle claim, the same durable copy of
    the review, the same all-or-nothing move, the same row ('processing'). The only difference is where the run resumes (``resume_from='segmentation'``) -- the row's
    ``resume_stage``, which the pipeline already reads (orchestrator._resume_point). A review that is NOT finished does not stop it: a person is asking for it.
  * the run by hand is watcher/run_one.run_one_video, the "Run chosen videos" code: the watcher's own steps (_dispatch_work), with the same guards. It is called when no
    watcher runs on this machine. When a watcher runs, the video is taken back and QUEUED FOR THE WATCHER: it picks the row up as work at its next pass (run_one would
    refuse: a running watcher does the video by itself).
  * the refusals are the ones every route into and out of a queue has: a crystallized video (db.crystallized_refusal), a video the watcher is working on
    (route_cli.IN_FLIGHT_STATES), a bundle another process is moving (the return claim) or a review window has open (review/review_claims).

WHAT HAPPENS TO THE ANSWERS A PERSON ALREADY GAVE
-------------------------------------------------
The bundle's review travels with it. A marker file (``<video>_rerun_from_segmentation.json``) travels with it too; the segmentation step reads it, tells the segmenter's
re-cut record to keep the answers by their FRAMES (causal_review_io.SEGMENTER_RECUT_BY_FRAMES_KEY) and notes in the marker that its cuts are written. The marker stays in
Processing until the run has ended (filed, or back in a queue) and is removed there; a later pass of the step keeps the segmenter's cuts (segmentation/core/batch.py). Every reader then applies each answer to
the stretch its frames fall in (causal_review_io.index_review_by_segment: the pellet number on the answer is not evidence). An answer whose frames no longer fall in one
stretch of the new cuts (a split, a merge, a named reach now in another stretch) stays in the review file as a record and its pellet is asked again
(causal_review_io.recut_voided_segments; the gate flags it and sends the video to triage, where the window shows the earlier answer in words on that pellet:
causal_review_io.earlier_answers_on). No copy of the review is deleted or replaced by the run: the bundle's travels with the video and the durable copy is only
merged into (review_return._ensure_durable_review, a backup first). Answers and notes therefore never refuse a video; an open "are you sure?" recheck does, and
so does a copy of the review that cannot be read (_review_records_of_a_person). Every later re-cut of it -- a person's in the segment fixer after the re-run
hands it back, or the segmenter's -- follows the answers and notes by their frames too (as every re-cut of every video does; the re-run is also recorded in the
video's history, causal_review_io.ORDERED_RERUN_KEY, as a record only), and one that cannot be placed (also one past the end of the new cuts) is asked on the nearest pellet with the earlier answer or note shown. Only an answer follows
its frames on the new cuts: a PERSON'S WORK in the other files is never replaced. A bundle whose segments file is a
person's cuts (``boundary_source: human``) or carries ``cuts_confirmed``, or whose reach, outcome or assignment file carries a person's mark (the tool's own
``review_routing.is_person_file``), or one of those files cannot be read, is refused before anything moves, with the reason named per video. For a bundle that is
taken back, a copy of every output file the run replaces is kept first in the folder the segmentation fixer keeps what a person's cuts replace (``_archived`` beside
the review queues, ``segmentation_before_rerun_<time>``); when the copy cannot be kept nothing is moved.

VIDEOS IN THE RE-SEGMENTATION QUEUE (--from-resegmentation, off by default)
--------------------------------------------------------------------------
Without the flag a video in the re-segmentation queue is refused, as before. With it, a NAMED video there is taken back the same way when no person set or confirmed
its boundaries there, nobody is at work on it, and it was sent there for a reason a new cut answers: "Escalate: bad segmentation" (with or without the reviewer's
note), a failed segmentation, or cuts too close for a pellet to be answered (resegmentation_refusal lists every refusal: a person's cuts, confirmation, clear or other
file, a review copy that cannot be read, a claim, a change in the last 30 minutes, a second folder in triage, a video the segmenter already cut, any other reason). A
person's ANSWERS AND NOTES in any copy of its review do not refuse it: they are tied to frames, not to boundaries, and are put back by frame after the new cuts as
for a triage video (above); one that cannot be placed sends its pellet to a person with the earlier answer shown. The routing record is dropped when a video leaves a
queue, so the reason it was there -- the reviewer's note included -- is first copied into ``<video>_reason_before_rerun_<time>.json`` in the bundle
(review_routing.KEPT_REASON_INFIX); being a person's file by name, it goes with the video into Processing and on to the next queue or the filed folder, and the
review windows show it. The run goes on like a triage re-run: clean cuts flow on; cuts the segmenter leaves to a person send the video back to the re-segmentation
queue with the segmenter's record.

THE COMMAND AND THE BUTTON ARE ONE FUNCTION
-------------------------------------------
    mousereach-rerun-from-segmentation --list videos.txt
    mousereach-rerun-from-segmentation --project NAME
    mousereach-rerun-from-segmentation VIDEO [VIDEO ...]       (add --preview to only say what would be taken back)
    mousereach-rerun-from-segmentation --from-resegmentation --list videos.txt      (also named videos of the re-segmentation queue, see above)
The Run Pipeline tab's "Re-run triage videos from segmentation..." button calls rerun_from_segmentation, as this does.

THROUGH THE ADDED OUTCOME AND REACH STEPS (--added-steps, off by default)
-------------------------------------------------------------------------
    mousereach-rerun-from-segmentation --added-steps --list videos.txt [--preview]
The added steps of the pellet outcome algorithm and the causal reach assignment algorithm (mousereach/added_steps) run in normal processing; a video already
waiting in triage does not move by itself. With the flag every video taken back carries their run marker (pipeline/fsutil.ADDED_STEPS_MARKER_SUFFIX), so its
run passes them after reach assignment and before the checks and the gate, whatever the settings' switch says. Where the run STARTS is read from the bundle's own segments file (entry_for):
  * cuts made by the tray-chain segmenter already (engine.is_tray_chain_cut): the video is NOT cut again. It resumes at the checks (resume_point: 'checks'), so its cuts,
    reaches, outcomes and assignments are the ones in the bundle, and only the added steps, the checks and the gate run;
  * boundaries set or confirmed by a PERSON (``boundary_source: human`` or ``cuts_confirmed``): the same entry. A person's boundaries are the best there are and
    the video must not be re-segmented; it is not cut again, and a person's answers, marks and open questions in its files stay as they are (the steps touch only
    the pellets the tool calls open, never one a person marked, and never one on which a person's "are you sure?" is still open: apply.open_recheck_segments);
  * neither a person's boundaries nor the version 3 segmenter's cuts: the run of this command as it always was, from segmentation with the version 3 segmenter, then
    reach, outcome, assignment -- and then the added steps.
--preview says per video which entry it would be and why. With the first two entries the refusal "a person's work in its files" and the refusal "its review
still asks 'are you sure?'" do not apply (nothing is replaced and the question stays); every other refusal (someone at work on the video in a review window,
an unreadable copy of its review, a watcher at work on it, a crystallized video) is the same with and without the flag, and the plain command without the
flag refuses as it always did; a filed video is never taken (it is not in a queue).

WITH THE ANSWERS OF THE CHECKERS (--checker-answers FILE_OR_FOLDER, off by default)
------------------------------------------------------------------------------------------
    mousereach-rerun-from-segmentation --checker-answers answers_all.csv --list videos.txt [--preview]
    mousereach-rerun-from-segmentation --lot-report --checker-answers answers_all.csv --list videos.txt      (after the watcher has passed)
Open triage segments that the checkers answered (mousereach/checker_answers says when an answer counts) are written into the video's own
outcome and assignment files as DECIDED BY CHECKERS -- never as a person's answer, never as a review record, and told apart from the added steps' calls.
Each named video that is taken back carries a run marker with its rows of the answers table (pipeline/fsutil.CHECKER_ANSWERS_MARKER_SUFFIX); its run
writes them after reach assignment, before the added steps, the checks and the gate. The entry is chosen as for --added-steps (entry_for):
  * cuts of the version 3 segmenter, or boundaries a person set or confirmed: entry NEW STEPS ONLY. Nothing is cut again or replaced, the run resumes at
    the checks, and a person's answers, marks and open questions stay as they are (the writer never touches a segment a person answered, marked or asks
    about: checker_answers/apply.py lists every rule);
  * neither: the run of this command as it always was, FROM SEGMENTATION -- and then the video gets NO checker answer, because the answers were given on
    the segments as they were cut before. --preview says so.
--preview also says, per video, how many of its answers would be written and why each other one would not (the writer's own rules, read on the bundle
where it lies). An answer that no longer fits its segment (no segment has exactly its frames, or its reach is not exactly one detected reach of it) is
set aside by itself: the video's other answers are written, that segment stays open for a person, and the command and --lot-report name it with the
reason. A video none of whose rows could be written is not taken back at all ("nothing to write"). The refusals are those of --added-steps: a
video open in a review window, an unreadable copy of its review, a watcher at work on it, a crystallized video.

ASCII-only text (it is printed on Windows consoles).
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

from mousereach.pipeline.fsutil import RERUN_MARKER_SUFFIX as MARKER_SUFFIX      # one definition, shared with segmentation.core.batch
RESUME_AT = "segmentation"
# Where a video already cut by the version 3 segmenter resumes when it is ordered through the added outcome and reach steps (--added-steps): after every
# algorithm step. Those steps sit just before the checks (watcher/orchestrator.py: _added_steps).
RESUME_AT_STEPS = "checks"
ENTRY_SEGMENTATION, ENTRY_STEPS = "segmentation", "added steps"


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


# ------------------------------------------------------------------------------------------------------------------------------ choosing the videos
def read_list_file(path) -> List[str]:
    """Video ids from a list file: one per line, a video file name or an id; blank lines and lines starting with # are skipped; a line may carry more after a comma or
    a tab (a table's first column is the id)."""
    ids: List[str] = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first = line.replace("\t", ",").split(",")[0].strip().strip('"')
        if not first:
            continue
        p = Path(first)
        vid = p.stem if p.suffix.lower() in (".mp4", ".avi", ".mkv") else p.name
        if vid and vid not in ids:
            ids.append(vid)
    return ids


def triage_videos(group: Optional[str] = None) -> List[str]:
    """Every video with a bundle in the triage queue (belonging to ``group``, a project or cohort name, when given), by name."""
    from mousereach.config import Paths
    from mousereach.review.queue_groups import in_group
    root = getattr(Paths, "TRIAGE_REVIEW", None)
    if not root or not Path(root).is_dir():
        return []
    out = []
    for b in sorted(Path(root).iterdir()):
        if b.is_dir() and not b.name.startswith((".", "_")) and in_group(b.name, group):
            out.append(b.name)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the re-segmentation queue
# A video waiting in the RE-SEGMENTATION queue is taken only when the person asks for it (``--from-resegmentation``), and only one whose boundaries no person has
# set or confirmed there and that nobody is at work on: a bundle holding a person's cuts, a confirmation, a clear, a claim or a recent save stays where it is. A
# person's answers and notes do not keep it there: they are tied to frames, not to the boundaries, and are put back by frame after the new cuts.
# What makes a bundle eligible is asked by resegmentation_refusal (it reads, it writes nothing); refusal() adds the checks every take-back makes.
RECENT_ACTIVITY_S = 30 * 60        # a bundle a file of which changed this recently may be in a person's hands (a window saving, a fixer at work): left alone


def _reason_this_rerun_answers(reason: str) -> Optional[str]:
    """None when the queue's routing reason is one the version 3 segmenter's re-cut answers: the reviewer's "Escalate: bad segmentation" (with or without a note), the
    current segmenter failing (``segmentation_failed``, with or without its own words), or cuts so close that a pellet cannot be answered (triage_status's short-segment
    reason). Else why not, in words. Every other reason -- a person's verdict on the cuts, a quality-check hold, a flagged session, an answer that contradicts the cuts,
    cuts saved with boundaries still unwalked -- is a question for a person that a new cut does not settle."""
    from mousereach.watcher.review_gate import ESCALATED_FOR_SEGMENTATION
    from mousereach.review.triage_status import is_short_segment_reason
    from mousereach.segmentation.core.engine import TO_A_PERSON_PREFIX, PLACED_NO_CUT
    r = (reason or "").strip()
    if not r:
        return "no reason for its stay in the queue was recorded, so what it waits for cannot be told"
    if TO_A_PERSON_PREFIX in r or PLACED_NO_CUT in r:
        return "the version 3 segmenter already ran on it and left it to a person (%s)" % r
    if r.startswith(ESCALATED_FOR_SEGMENTATION) or r == "segmentation_failed" or r.startswith("segmentation_failed:") or is_short_segment_reason(r):
        return None
    return "it was sent there for a reason a new cut does not settle (%s)" % r


def _routing_record(bundle: Path, video_id: str):
    """(the bundle's routing record, None) or (None, why it cannot be used)."""
    p = Path(bundle) / ("%s_routing.json" % video_id)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "it has no routing record, so why it is in the queue cannot be told"
    except (OSError, ValueError) as e:
        return None, "its routing record cannot be read (%s)" % e
    if not isinstance(doc, dict):
        return None, "its routing record is not a record"
    return doc, None


def _review_records_of_a_person(bundle: Path, video_id: str, rechecks_refuse: bool = True):
    """(the number of answered pellet records in every copy of the video's review -- the bundle's, the durable one, any other: causal_review_io.review_copies --,
    None) or (None, why a copy cannot be read).

    WHY answers and notes do not refuse a video: an answer or a note is tied to the frames it was given on and says nothing about where the boundaries are. The
    re-run keeps every copy of the review (the bundle's travels with the video, the durable copy is only ever merged into, never replaced by fewer answers) and the
    new cuts put each answer back by its frames (causal_review_io.recut_verdict, SEGMENTER_RECUT_BY_FRAMES_KEY); one that cannot be placed stays on record and its
    pellet goes to a person with the earlier answer shown. A copy that cannot be READ still refuses: what it holds could not be put back.

    An OPEN RECHECK still refuses too: a pellet sent back with "are you sure?" that nobody has answered since (_open_rechecks). WHY: it is no answer, so the new
    cuts cannot place it as one, and while the question is open a person is already being asked about that pellet; refusing is the choice that cannot lose it
    (the person answers it in the review window of the queue the video is in, then the video can be re-run).

    WHY an unreadable copy refuses in both queues: the answers in it cannot be read, so they cannot be put back after the new cuts, and the next save of the
    review rewrites the durable copy from the copies it CAN read (causal_review_io.save_causal_review) -- an unreadable durable copy would be overwritten
    without its answers. The alternative loses answers, so the video waits until the copy is repaired."""
    from mousereach.review.causal_review_io import review_copies, review_dirs, is_answered
    try:
        copies = review_copies(video_id, review_dirs(video_id, bundle), strict=True)
    except Exception as e:
        return None, "a copy of its review cannot be read (%s), so its answers could not be put back after the new cuts" % e
    answered = 0
    for doc in copies:
        records = (doc.get("segments") or []) if isinstance(doc, dict) else []
        answered += sum(1 for rec in records if isinstance(rec, dict) and is_answered(rec))
    rechecks = _open_rechecks(copies) if rechecks_refuse else []
    if rechecks:
        return answered, ("its review still asks \"are you sure?\" about frames %s and nobody has answered that since; open the video in the review window "
                          "of the queue it is in, answer the pellet(s) on those frames and save, then re-run it" % ", ".join(rechecks))
    return answered, None


def _open_rechecks(copies) -> List[str]:
    """The frames ("100-199") of every recheck in some copy of the review that no answer has settled since; empty when there is none.

    SETTLED BY FRAMES: a recheck is settled by answers given after it was asked whose frames, together, cover its frames -- on whatever cuts they were given.
    WHY not "an answer with the same frames": after a later re-cut the person answers the new pellets, whose frames differ, and the recheck stayed open for
    ever although its footage was answered."""
    from mousereach.review.causal_review_io import open_recheck, is_answered, segment_reviewer, _when, _span_of
    answers = []
    for doc in copies or []:
        if not isinstance(doc, dict):
            continue
        for rec in list(doc.get("segments") or []) + list(doc.get("unmatched_answers") or []):
            if isinstance(rec, dict) and is_answered(rec):
                answers.append((_span_of(rec), rec.get("segment_num"), _when(segment_reviewer(rec, doc)[1])))
    open_ = []
    for doc in copies or []:
        if not isinstance(doc, dict):
            continue
        for rec in list(doc.get("segments") or []) + list(doc.get("unmatched_answers") or []):
            if not open_recheck(rec):
                continue
            asked = _when(((rec.get("answers") or {}).get("recheck") or {}).get("asked_at"))
            span, num = _span_of(rec), rec.get("segment_num")
            later = [(sp, n) for sp, n, when in answers if when is not None and (asked is None or when > asked)]
            if span is None:
                settled = any(n == num for _sp, n in later)
            else:
                settled = _covered(span, [sp for sp, _n in later if sp is not None])
            if not settled:
                words = ("%d-%d" % span) if span is not None else "pellet %s" % num
                if words not in open_:
                    open_.append(words)
    return open_


def _covered(span, spans) -> bool:
    """Do ``spans`` (first, last) together cover every frame of ``span``?"""
    at = span[0]
    for a, b in sorted(spans):
        if a > at:
            break
        at = max(at, b + 1)
        if at > span[1]:
            return True
    return at > span[1]


def _file_server_now(bundle: Path) -> Optional[float]:
    """'Now' by the file server's clock (causal_review_io._share_now: a probe file, written and deleted at once, in the review claims folder, else the queue
    folder; both are skipped by every queue reader as dot-names). None when it cannot be told.

    WHY not this machine's clock: the files' modified times are set by the file server, so "changed in the last 30 minutes" must be measured on its clock; a file
    server running behind this machine makes a save of a minute ago look old (review_claims judges an idle claim the same way)."""
    from mousereach.review.causal_review_io import _share_now
    from mousereach.review import review_claims
    for folder in (review_claims.claims_dir(bundle), Path(bundle).parent):
        try:
            if Path(folder).is_dir():
                now = _share_now(Path(folder))
                if now is not None:
                    return now
        except OSError:
            continue
    return None


def resegmentation_refusal(video_id: str, now: Optional[float] = None, own_claim: bool = False) -> Optional[str]:
    """Why this re-segmentation queue video may NOT be re-run from segmentation, or None when it may. Opens no database; writes nothing but the file server's clock
    probe (_file_server_now). ``own_claim``: the caller holds the video's review claim itself (take_back), so that claim is not a window's.

    Refused: a video that also has a triage folder; one with any file a person made in the bundle (a person's cuts or confirmation in the segments file, a mark in the
    reach, outcome or assignment file, a clear, an earlier clear set aside, ground truth, any file the tool does not know -- review_routing.is_person_file; the review
    file and this tool's own kept reasons are read separately); a copy of its review that cannot be read; a claim by a review window or by a mover; a file changed in
    the last RECENT_ACTIVITY_S; a video the version 3 segmenter already cut (its segments file says so, a run marker is there, or its routing reason is the segmenter's
    hand-off); a routing reason a new cut does not settle (_reason_this_rerun_answers); a pellet sent back with "are you sure?" that nobody has answered yet.

    NOT refused: a person's answers, "uncertain" calls, notes, segment-number statements or ignore windows in any copy of its review. They are tied to frames and
    say nothing about where the boundaries are; they are kept and put back by frame after the new cuts (_review_records_of_a_person)."""
    import time
    from mousereach.config import Paths
    from mousereach.watcher.review_routing import (is_queue_bundle, is_person_file, is_queue_record, is_input_file, LEFT_NOTE, KEPT_REASON_INFIX)
    from mousereach.pipeline.fsutil import is_run_marker
    from mousereach.segmentation.core.engine import is_tray_chain_cut
    deep_root, triage_root = getattr(Paths, "DEEP_REVIEW", None), getattr(Paths, "TRIAGE_REVIEW", None)
    bundle = Path(deep_root) / video_id if deep_root else None
    if bundle is None or not is_queue_bundle(bundle):
        return "it is not in the re-segmentation queue"
    if triage_root and (Path(triage_root) / video_id).exists():
        return "it also has a folder in the triage queue (a video is in one place only); a person sorts that out first"
    routing, why = _routing_record(bundle, video_id)
    if why:
        return why
    reason = str(routing.get("routed_reason") or "")
    why = _reason_this_rerun_answers(reason)
    if why:
        return why
    if now is None:
        now = _file_server_now(bundle)
        if now is None:
            return "the file server's clock cannot be read, so whether a person saved into it in the last %d minutes cannot be told" % (RECENT_ACTIVITY_S // 60)
    found: List[str] = []
    newest = 0.0
    review_name = "%s_causal_review.json" % video_id
    try:
        entries = list(bundle.iterdir())
    except OSError as e:
        return "its folder cannot be listed (%s)" % e
    for f in entries:
        name = f.name
        try:
            st = f.stat()
            newest = max(newest, st.st_mtime)
        except OSError:
            pass
        if not f.is_file():
            found.append("a folder %s inside it" % name)
            continue
        if name == review_name or is_queue_record(video_id, name) or is_input_file(video_id, name):
            continue
        if name == LEFT_NOTE:
            found.append("a note left for a person (%s)" % name)
            continue
        if is_run_marker(name, video_id):
            found.append("a run marker of an earlier re-run (%s): the version 3 segmenter already ran on it" % name)
            continue
        if name.startswith(video_id + KEPT_REASON_INFIX):
            found.append("it was re-run from segmentation before (%s)" % name)
            continue
        try:
            if is_person_file(f, video_id):
                found.append("%s is a person's file" % name)
        except Exception as e:
            found.append("%s cannot be read (%s)" % (name, e))
    seg = Path(bundle) / ("%s_segments.json" % video_id)
    if seg.is_file():
        try:
            doc = json.loads(seg.read_text(encoding="utf-8"))
            if is_tray_chain_cut(doc):
                found.append("its cuts are the version 3 segmenter's already")
        except (OSError, ValueError) as e:
            found.append("its segments file cannot be read (%s)" % e)
    if newest and now - newest < RECENT_ACTIVITY_S:
        found.append("a file in it changed %d minute(s) ago (a person may be at work on it)" % max(0, int((now - newest) // 60)))
    # A person's answers and notes in its review do NOT refuse it (_review_records_of_a_person says why); only a copy that cannot be read does.
    _answered, why = _review_records_of_a_person(bundle, video_id)
    if why:
        found.append(why)
    from mousereach.review import review_claims
    try:
        held = None if own_claim else review_claims.holder(bundle)
    except Exception as e:
        held = "its claim cannot be read (%s)" % e
    if held:
        found.append("it is open in a review window (%s)" % held)
    return "; ".join(found) if found else None


def _keep_reason(bundle: Path, video_id: str, routing: dict) -> Path:
    """Copy why the video was in the re-segmentation queue into a file of its own beside it (review_routing.KEPT_REASON_INFIX): the queue's routing record is
    dropped when the video leaves the queue, and a reviewer's escalation and note must stay. Returns the file."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.watcher.review_routing import KEPT_REASON_INFIX
    at = datetime.now()
    path = Path(bundle) / ("%s%s%s.json" % (video_id, KEPT_REASON_INFIX, at.strftime("%Y%m%dT%H%M%S")))
    write_json_atomic(path, {"what": "why this video was in a review queue before a person-started re-run from segmentation took it back",
                             "queue": "re-segmentation",
                             "routed_reason": routing.get("routed_reason", ""),
                             "routed_at": routing.get("routed_at", ""),
                             "taken_back_at": at.isoformat(timespec="seconds"),
                             "routing_record": routing}, indent=2)
    return path


# ------------------------------------------------------------------------------------------------------------------------------ one video
def refusal(video_id: str, db, from_resegmentation: bool = False, added_steps: bool = False) -> Optional[str]:
    """Why this video is not taken back, or None. Nothing is moved or written here.

    EVERY refusal is asked here, before the bundle leaves its queue: the video's own (crystallized, in flight, open in a window, a person's work in it) and the ones
    the chosen run makes about the machine (its role, a stop request, the one-watcher lock, the watcher database: run_one.preflight_refusal). A video refused here is
    exactly where it was. ``from_resegmentation`` lets a video in the re-segmentation queue through when resegmentation_refusal finds nothing against it.
    ``added_steps``: a triage video whose entry is ENTRY_STEPS (entry_and_why: the segmenter's cuts or a person's boundaries) is not re-cut and nothing of it is replaced, so
    neither "a person's work in its files" nor an open "are you sure?" refuses it; the claim of a review window and every other refusal stay."""
    from mousereach.watcher.db import crystallized_refusal
    from mousereach.watcher.route_cli import IN_FLIGHT_STATES
    from mousereach.watcher.review_routing import is_queue_bundle
    from mousereach.config import Paths
    locked = crystallized_refusal(db, video_id, "re-run from segmentation")
    if locked:
        return locked
    triage_root, deep_root = getattr(Paths, "TRIAGE_REVIEW", None), getattr(Paths, "DEEP_REVIEW", None)
    bundle = Path(triage_root) / video_id if triage_root else None
    if bundle is None or not is_queue_bundle(bundle):
        in_deep = bool(deep_root and is_queue_bundle(Path(deep_root) / video_id))
        if in_deep and from_resegmentation:
            why = resegmentation_refusal(video_id)
            if why:
                return ("%s stays in the re-segmentation queue: %s. Only a video whose boundaries no person set or confirmed there, and that nobody is at work "
                        "on, is re-run from segmentation (answers and notes do not keep it there); a person cuts the others." % (video_id, why))
            bundle = Path(deep_root) / video_id
        else:
            where = "in the re-segmentation queue (a person cuts it there)" if in_deep else "not in the triage queue"
            return ("%s is %s. Only a video waiting in the triage queue is re-run from segmentation here; a filed video is re-run with \"Re-run video\" on the dashboard."
                    % (video_id, where))
    else:
        # A triage folder of a video that is also in the re-segmentation queue is a copy every reader ignores (deep review supersedes triage,
        # review_routing.superseded_by_deep_review): taking it back would run the video from that stale copy while its live bundle stays in the other queue.
        from mousereach.watcher.review_routing import in_deep_review
        if in_deep_review(video_id):
            return ("%s also has a bundle in the re-segmentation queue, which supersedes its triage folder (a video is in one place only); nothing was done. "
                    "A person sorts out the two folders first." % video_id)
    row = {}
    try:
        row = db.get_video(video_id) or {}
    except Exception as e:
        return "%s: its watcher record could not be read (%s); nothing was done" % (video_id, e)
    if row.get("state") in IN_FLIGHT_STATES:
        return "%s is being worked on by the watcher (state '%s'); try again when that step is over" % (video_id, row.get("state"))
    from mousereach.review import review_claims
    held = review_claims.holder(bundle)
    if held:
        return "%s is open in a review window (%s); close it there first" % (video_id, held)
    steps_only = bool(added_steps) and entry_for(bundle, video_id) == ENTRY_STEPS and Path(bundle).parent == Path(triage_root)
    work = [] if steps_only else persons_work(bundle, video_id)
    if work:
        return ("%s holds a person's work, which a re-run from segmentation would replace, so nothing was done (%s). Finish it from the Review Queues tab instead: the review "
                "tools keep a person's cuts and marks." % (video_id, "; ".join(work)))
    # A copy of the review that cannot be read, or an open recheck, refuses in either queue (_review_records_of_a_person says why); answers and notes do not.
    _answered, why = _review_records_of_a_person(bundle, video_id, rechecks_refuse=not steps_only)
    if why:
        return "%s was not taken back: %s." % (video_id, why)
    from mousereach.watcher import run_one
    why = run_one.preflight_refusal(video_id, watcher_runs_here=_watcher_is_running())
    if why:
        return "%s was not taken back: %s" % (video_id, why)
    return None


# The files the run replaces: the machine outputs of the video (archive.supersede._ALGO_SUFFIXES); the person's own files, the video and the pose are never among them.
PERSONS_WORK_FILES = ("_segments.json", "_reaches.json", "_pellet_outcomes.json", "_reach_assignments.json")


def _why_a_persons_file(path: Path) -> str:
    """In words: what makes this file a person's (it is one: review_routing.is_person_file)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return "it cannot be read (%s), so what it holds cannot be told" % e
    from mousereach.review.causal_review_io import cuts_confirmed, segmentation_is_human
    if isinstance(doc, dict) and segmentation_is_human(doc):
        return "its cuts were set by a person"
    if isinstance(doc, dict) and cuts_confirmed(doc):
        return "its cuts were confirmed by a person"
    return "a person's check or correction is saved in it"


def persons_work(bundle, video_id: str) -> List[str]:
    """One sentence per file of the bundle that holds a person's work the re-run would replace (``PERSONS_WORK_FILES``); empty when there is none. Reads only."""
    from mousereach.watcher.review_routing import is_person_file
    out = []
    for suffix in PERSONS_WORK_FILES:
        p = Path(bundle) / ("%s%s" % (video_id, suffix))
        if p.is_file() and is_person_file(p, video_id):
            out.append("%s: %s" % (p.name, _why_a_persons_file(p)))
    return out


def _keep_copy_of_outputs(bundle: Path, video_id: str, processing_dir) -> Optional[str]:
    """Copy every output file of the bundle that the run replaces into the archive folder (review/hand_cuts.archive_dir_for). None on success, else why not
    (a file that could not be copied, or whose copy is not the same size); then nothing has been moved."""
    import shutil
    from mousereach.archive.supersede import _ALGO_SUFFIXES
    from mousereach.review.hand_cuts import archive_dir_for
    files = [Path(bundle) / ("%s%s" % (video_id, s)) for s in _ALGO_SUFFIXES]
    files = [f for f in files if f.is_file()]
    if not files:
        return None
    dest = archive_dir_for(Path(processing_dir) / ("%s_segments.json" % video_id), kind="segmentation_before_rerun")
    try:
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)
            if (dest / f.name).stat().st_size != f.stat().st_size:
                raise OSError("the copy of %s is not the same size" % f.name)
    except Exception as e:
        return ("%s: a copy of its output files could not be kept in %s (%s); the run would replace them, so nothing was moved. Make room or fix the folder, then run "
                "it again." % (video_id, dest, e))
    return None


def entry_and_why(bundle, video_id: str):
    """(where a video ordered through the added outcome and reach steps starts, why in words), read from the bundle's own segments file. ENTRY_STEPS when its cuts
    are the tray-chain segmenter's already (engine.is_tray_chain_cut) or its boundaries were set or confirmed by a person: it is not cut again and resumes at the checks.
    Else ENTRY_SEGMENTATION (the version 3 segmenter cuts it first). A segments file that is missing or cannot be read is neither: the run starts at segmentation,
    where a missing file is made."""
    from mousereach.segmentation.core.engine import is_tray_chain_cut
    from mousereach.review.causal_review_io import cuts_confirmed, segmentation_is_human
    try:
        doc = json.loads((Path(bundle) / ("%s_segments.json" % video_id)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ENTRY_SEGMENTATION, "its segments file is missing or cannot be read"
    if not isinstance(doc, dict):
        return ENTRY_SEGMENTATION, "its segments file is not a record"
    if segmentation_is_human(doc):
        return ENTRY_STEPS, "its boundaries were set by a person, who is never overruled by a re-cut"
    if cuts_confirmed(doc):
        return ENTRY_STEPS, "its boundaries were confirmed by a person, who is never overruled by a re-cut"
    if is_tray_chain_cut(doc):
        return ENTRY_STEPS, "its cuts are the version 3 segmenter's already"
    return ENTRY_SEGMENTATION, "no person set or confirmed its boundaries and the version 3 segmenter has not cut it"


def entry_for(bundle, video_id: str) -> str:
    """The entry of entry_and_why alone."""
    return entry_and_why(bundle, video_id)[0]


def _write_steps_marker(bundle: Path, video_id: str, entry: str, calls_from=None) -> Path:
    """The added steps' run marker (mousereach/added_steps): while it lies beside the video's files in Processing they run after reach assignment, whatever the
    settings' switch says."""
    from mousereach.pipeline.fsutil import write_json_atomic, ADDED_STEPS_MARKER_SUFFIX
    path = Path(bundle) / ("%s%s" % (video_id, ADDED_STEPS_MARKER_SUFFIX))
    write_json_atomic(path, {"what": "run through the added steps of the pellet outcome algorithm and the causal reach assignment algorithm, started by a person",
                             "starts_at": entry,
                             "calls_from": str(calls_from) if calls_from else None,
                             "requested_by": os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
                             "requested_at": datetime.now().isoformat(timespec="seconds")}, indent=2)
    return path


def _write_checker_marker(bundle: Path, video_id: str, entry: str, rows, files) -> Path:
    """The checker answers' run marker (mousereach/checker_answers): it carries this video's rows of the answers table, so the run writes what the
    person ordered whatever happens to the table afterwards. ``entry`` ENTRY_SEGMENTATION tells the writer the video is cut again first, so none of
    the rows is written (they were given on the earlier segments)."""
    from mousereach.pipeline.fsutil import write_json_atomic, CHECKER_ANSWERS_MARKER_SUFFIX
    from mousereach.checker_answers import answers as _answers
    path = Path(bundle) / ("%s%s" % (video_id, CHECKER_ANSWERS_MARKER_SUFFIX))
    write_json_atomic(path, {"what": "write the answers of the checkers for this video's open segments as decided by checkers, ordered by a person",
                             "starts_at": entry,
                             "answers_files": [{"path": f.get("path"), "sha256": f.get("sha256")} for f in (files or [])],
                             "answers": _answers.marker_rows(rows or []),
                             "requested_at": datetime.now().isoformat(timespec="microseconds")}, indent=2)
    return path


def _write_marker(bundle: Path, video_id: str, earlier: Optional[dict] = None) -> Path:
    from mousereach.pipeline.fsutil import write_json_atomic
    path = Path(bundle) / ("%s%s" % (video_id, MARKER_SUFFIX))
    doc = {"what": "re-run from the segmentation step, started by a person",
           "answers": "kept with the pellets their frames fall in",
           "answers_follow_frames_since": datetime.now().isoformat(timespec="seconds"),
           "history_recorded_in": "the segments file and every copy of the review (causal_review_io.ORDERED_RERUN_KEY)",
           "requested_by": os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
           "requested_at": datetime.now().isoformat(timespec="seconds")}
    if earlier is not None:
        doc.update(taken_from="re-segmentation queue", earlier_reason=earlier.get("routed_reason", ""), earlier_routed_at=earlier.get("routed_at", ""))
    write_json_atomic(path, doc, indent=2)
    return path


def _record_rerun_history(bundle: Path, video_id: str) -> List[tuple]:
    """Record, at take-back, that this video is taken by an ordered re-run (causal_review_io.ORDERED_RERUN_KEY = now): in the bundle's segments file and in EVERY
    copy of its review (the bundle's, the durable one, any other: review_copy_paths). Returns ``[(path, the bytes it held)]`` so a take-back that fails can put
    every file back (_undo_history). A file that already records it is left alone.

    WHY here and not only in the segmenter: the segmenter writes the history only into a new segments file, and a re-run whose segmenter places no cut writes
    none (the old file stays), and a video with no segments file gets its first one from the fixer. The review copies are where the answers are; every writer
    of a review keeps the field (causal_review_io.review_rerun_history). A record only: the re-cut rule is the same on every video and reads no history."""
    from mousereach.pipeline.fsutil import write_json_atomic
    from mousereach.review.causal_review_io import ORDERED_RERUN_KEY, review_copy_paths, review_dirs
    now = datetime.now().isoformat(timespec="seconds")
    targets = [Path(bundle) / ("%s_segments.json" % video_id)]
    for p in review_copy_paths(video_id, review_dirs(video_id, bundle)):
        if Path(p) not in targets:
            targets.append(Path(p))
    done: List[tuple] = []
    try:
        for p in targets:
            if not p.is_file():
                continue
            raw = p.read_bytes()
            doc = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(doc, dict) or doc.get(ORDERED_RERUN_KEY):
                continue
            doc[ORDERED_RERUN_KEY] = now
            done.append((p, raw))
            write_json_atomic(p, doc, indent=2)
    except Exception:
        _undo_history(done)
        raise
    return done


def _undo_history(marked) -> None:
    """Put back the files _record_rerun_history changed, as they were (a take-back that failed moved nothing)."""
    for p, raw in reversed(list(marked or [])):
        try:
            tmp = Path(str(p) + ".undo.tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, p)
        except OSError as e:
            logger.error("re-run from segmentation: %s could not be put back as it was (%s)", p, e)


def _queue_bundle(video_id: str) -> Path:
    """The video's bundle: in the triage queue when it is there, else in the re-segmentation queue (refusal has said which one may be taken)."""
    from mousereach.config import Paths
    from mousereach.watcher.review_routing import is_queue_bundle
    t = Path(Paths.TRIAGE_REVIEW) / video_id
    if is_queue_bundle(t) or not getattr(Paths, "DEEP_REVIEW", None):
        return t
    return Path(Paths.DEEP_REVIEW) / video_id


def take_back(video_id: str, db, processing_dir, from_resegmentation: bool = False, added_steps: bool = False, calls_from=None,
              checker_answers: Optional[dict] = None) -> Optional[str]:
    """Take one video back from its queue to Processing, to run from segmentation (the triage queue; with ``from_resegmentation`` also an eligible video of the
    re-segmentation queue). None on success, else why not (nothing moved). ``added_steps``: the video also carries the added steps' marker, and one whose cuts
    are the version 3 segmenter's already starts at the checks instead (entry_for). ``checker_answers`` (``{"rows", "files"}``: this video's rows of the
    checkers' answers table): the video carries the checker answers' marker and takes the same entry."""
    from mousereach.watcher import review_return
    why = refusal(video_id, db, from_resegmentation=from_resegmentation, added_steps=added_steps or checker_answers is not None)
    if why:
        return why
    bundle = _queue_bundle(video_id)
    from mousereach.config import Paths
    from_deep = bool(getattr(Paths, "DEEP_REVIEW", None)) and Path(bundle).parent == Path(Paths.DEEP_REVIEW)
    if not from_deep:
        return _move_back(bundle, video_id, db, processing_dir, None, added_steps=added_steps, calls_from=calls_from, checker_answers=checker_answers)
    if checker_answers is not None:
        return ("%s is in the re-segmentation queue; checker answers are written only for a video waiting in the triage queue (they were given on its "
                "segments there); nothing was moved" % video_id)
    # A re-segmentation video is a person's to cut. From here to the end of the move this command holds the video's review claim (review/review_claims), so a
    # review window picking its next video passes it by, and the eligibility is asked once more under that claim. WHY: between the check above and the move a
    # reviewer could open the video in the fixer and start setting cuts that the move would then take away from under the window.
    from mousereach.review import review_claims
    if not review_claims.claim(bundle):
        return ("%s stays in the re-segmentation queue: it was just opened in a review window (%s); nothing was moved"
                % (video_id, review_claims.holder(bundle) or "unknown"))
    try:
        why = resegmentation_refusal(video_id, own_claim=True)
        if why:
            return "%s stays in the re-segmentation queue: %s; nothing was moved" % (video_id, why)
        routing, why = _routing_record(bundle, video_id)
        if why:
            return "%s: %s; nothing was moved" % (video_id, why)
        return _move_back(bundle, video_id, db, processing_dir, routing, added_steps=added_steps, calls_from=calls_from)
    finally:
        review_claims.release(bundle)


def _move_back(bundle: Path, video_id: str, db, processing_dir, routing: Optional[dict], added_steps: bool = False, calls_from=None,
               checker_answers: Optional[dict] = None) -> Optional[str]:
    """The move of take_back, once every refusal has been asked: keep a copy of the outputs, write the kept reason (``routing`` given: a re-segmentation video) and
    the run marker into the bundle, and return it to Processing all or nothing. None on success, else why not (nothing moved, nothing written left behind)."""
    from mousereach.watcher import review_return
    from_deep = routing is not None
    # Ordered through the added steps and already cut by the version 3 segmenter: no re-cut, so no segmentation marker and no re-cut history; the run resumes at
    # the checks with the added steps' marker alone. Every other video goes the way it always did, plus that marker when the added steps were asked for.
    # A video ordered for checker answers takes the same entry with its own marker.
    steps_only = bool(added_steps or checker_answers is not None) and not from_deep and entry_for(bundle, video_id) == ENTRY_STEPS
    why = _keep_copy_of_outputs(bundle, video_id, processing_dir)
    if why:
        return why
    written: List[Path] = []
    marked: List[tuple] = []
    try:
        if from_deep:
            written.append(_keep_reason(bundle, video_id, routing))    # inside the bundle: it moves with the files, all or nothing
        if added_steps:
            # stored calls belong to the cuts the stored run read: they are offered only to a video that is not cut again
            written.append(_write_steps_marker(bundle, video_id, ENTRY_STEPS if steps_only else ENTRY_SEGMENTATION,
                                               calls_from=calls_from if steps_only else None))
        if checker_answers is not None:
            written.append(_write_checker_marker(bundle, video_id, ENTRY_STEPS if steps_only else ENTRY_SEGMENTATION,
                                                 checker_answers.get("rows"), checker_answers.get("files")))
        if not steps_only:
            written.append(_write_marker(bundle, video_id, earlier=routing))
            marked = _record_rerun_history(bundle, video_id)
    except Exception as e:
        for p in written:
            try:
                p.unlink()
            except OSError:
                pass
        _undo_history(marked)
        return "%s: the files the take-back writes into its bundle could not be written (%s); nothing was moved" % (video_id, e)
    ok = False
    try:
        ok = review_return._return_to_processing(bundle, video_id, Path(processing_dir), db,
                                                 ("rerun_through_added_steps" if added_steps else "rerun_through_checker_answers") if steps_only
                                                 else "rerun_from_segmentation",
                                                 resume_from=RESUME_AT_STEPS if steps_only else RESUME_AT)
    except Exception as e:
        logger.exception("re-run from segmentation: take-back of %s failed", video_id)
        why = "the take-back failed (%s)" % e
    if not ok:
        for p in written:
            try:
                p.unlink()
            except OSError:
                pass
        _undo_history(marked)
        return why or ("%s could not be taken back (another process holds its bundle, or a file of it is in use, or a different file of the same name is already in "
                       "the processing folder); nothing was moved. The watcher log says which." % video_id)
    return None


def _watcher_is_running() -> bool:
    try:
        from mousereach.watcher.health import watcher_running
        pid = watcher_running()
        return bool(pid and pid != os.getpid())
    except Exception as e:
        logger.debug("running-watcher check unavailable: %s", e)
        return False


# ------------------------------------------------------------------------------------------------------------------------------ the command
def _steps_preflight() -> Optional[str]:
    """None when the added steps' chain is set up and verified on this machine (asked once per lot, before any video is sent), else why not."""
    from mousereach import added_steps as steps
    from mousereach.added_steps import runner
    return runner.preflight(steps.settings())


def _lot_paused(sent: List[str], lot_size: int) -> Optional[str]:
    from mousereach.added_steps import lot
    return lot.paused(sent, lot_size)


def _preview_words(vid: str, from_deep: bool, added_steps: bool = False) -> str:
    if not from_deep and added_steps:
        from mousereach.config import Paths
        entry, why = entry_and_why(Path(Paths.TRIAGE_REVIEW) / vid, vid)
        if entry == ENTRY_STEPS:
            return ("%s is in the triage queue and %s: entry ADDED STEPS ONLY, it is not cut again and can be taken back to run the ADDED OUTCOME AND REACH STEPS ONLY "
                    "(its cuts, reaches, outcomes and assignments, and any person's answers, marks and open questions, are kept; the steps touch only the pellets "
                    "the tool calls open; then the checks and the gate)." % (vid, why))
        return ("%s is in the triage queue and %s: entry FROM SEGMENTATION, it can be taken back to run FROM SEGMENTATION with the version 3 segmenter "
                "segmenter (then reach, outcome, assignment), THEN THE ADDED OUTCOME AND REACH STEPS, the checks and the gate." % (vid, why))
    if not from_deep:
        return "%s is in the triage queue and can be taken back to run from segmentation." % vid
    from mousereach.config import Paths
    from mousereach.watcher.review_routing import KEPT_REASON_INFIX
    bundle = Path(Paths.DEEP_REVIEW) / vid
    routing, _ = _routing_record(bundle, vid)
    answered, _ = _review_records_of_a_person(bundle, vid)
    kept = ""
    if answered:
        kept = (" Its %d earlier answered pellet record(s) stay on record and are put back on the new cuts by their frames; a pellet whose answer cannot be placed "
                "is asked again with the earlier answer shown." % answered)
    return ("%s is in the re-segmentation queue and no person set or confirmed its boundaries there, so it can be taken back: the reason it is there (%s) is kept "
            "in %s%s<time>.json, which goes with the video wherever it ends; the version 3 segmenter cuts it again; clean cuts go on through reaches, outcomes, assignment "
            "and the review gate like a triage re-run (filed, or the triage queue); cuts the segmenter is unsure of send it back to the re-segmentation queue with the "
            "segmenter's record.%s%s" % (vid, (routing or {}).get("routed_reason") or "none recorded", vid, KEPT_REASON_INFIX, kept,
                                     " With clean cuts the added outcome and reach steps run after reach assignment." if added_steps else ""))


def _checker_plan(bundle, vid: str, rows, entry: str) -> Dict:
    """What the checker answers' writer would do with this video's rows on the bundle where it lies (checker_answers/apply.plan: reads only)."""
    from mousereach.checker_answers import apply as _apply, STARTS_AT_SEGMENTATION, STARTS_AT_STEPS
    return _apply.plan(Path(bundle), vid, rows, starts_at=STARTS_AT_STEPS if entry == ENTRY_STEPS else STARTS_AT_SEGMENTATION)


def _checker_words(vid: str, entry: str, why_entry: str, plan: Dict) -> str:
    """The preview sentence of one video ordered for checker answers."""
    not_written = "; ".join("frames %s-%s NOT WRITTEN: %s" % (x.get("seg_start"), x.get("seg_end"), x.get("reason")) for x in plan["not_written"])
    if entry != ENTRY_STEPS:
        return ("%s is in the triage queue and %s: entry FROM SEGMENTATION, it can be taken back to run FROM SEGMENTATION with the version 3 segmenter "
                "(then reach, outcome, assignment, the checks and the gate), and it gets NO CHECKER ANSWER: its segments change, and its %d row(s) of the "
                "answers file were given on the segments as they are cut now.%s" % (vid, why_entry, plan["n_rows"], (" " + not_written) if not_written else ""))
    if plan["could_not_run"]:
        return ("%s is in the triage queue and %s: entry NEW STEPS ONLY, but its checker answers could not be written now: %s."
                % (vid, why_entry, plan["could_not_run"]))
    written = "; ".join("segment %d (frames %s-%s): %s%s, batch %s, %s"
                        % (w["segment_num"], w["row"].get("seg_start"), w["row"].get("seg_end"), w["outcome"],
                           (" by reach %d-%d" % tuple(w["reach"])) if w["reach"] else "", w["row"].get("batch"), w["row"].get("stage"))
                        for w in plan["write"])
    return ("%s is in the triage queue and %s: entry NEW STEPS ONLY, it is not cut again and can be taken back to have its CHECKER ANSWERS written (its "
            "cuts, reaches, outcomes and assignments, and any person's answers, marks and open questions, are kept; then the checks and the gate). Of its "
            "%d row(s) of the answers file %d would be WRITTEN as decided by checkers%s%s"
            % (vid, why_entry, plan["n_rows"], len(plan["write"]), (": " + written) if written else "", (". " + not_written) if not_written else ""))


def _set_aside_words(plan: Optional[Dict]) -> str:
    """The end of a taken-back video's sentence: which of its answers were set aside, so the person knows without asking for a report."""
    from mousereach.checker_answers.apply import MISFIT_WHYS
    aside = [x for x in (plan or {}).get("not_written") or [] if x.get("why") in MISFIT_WHYS]
    if not aside:
        return ""
    return (" %d answer(s) set aside, left for a person: " % len(aside)
            + "; ".join("frames %s-%s NOT WRITTEN: %s" % (x.get("seg_start"), x.get("seg_end"), x.get("reason")) for x in aside))


def rerun_from_segmentation(video_ids, progress: Optional[Callable[[str, str], None]] = None, preview: bool = False,
                            from_resegmentation: bool = False, added_steps: bool = False, calls_from=None,
                            checker_answers: Optional[Dict] = None) -> List[Dict]:
    """Take each named triage video back and run it from segmentation. Returns one dict per video: ``video``, ``did`` ('refused', 'would take back', 'taken back and
    queued for the watcher', 'taken back and run by hand'), ``said`` (one sentence for a person) and, for a run by hand, ``run`` (run_one's summary). Never raises.
    ``from_resegmentation`` (off unless a person asks): a named video waiting in the RE-SEGMENTATION queue is taken too, when no person set or confirmed its
    boundaries there and nobody is at work on it (resegmentation_refusal; answers and notes do not refuse it); the reason it was there is kept beside it (_keep_reason).
    ``added_steps`` (off unless a person asks): every video taken back runs through the added outcome and reach steps; one the version 3 segmenter already cut
    starts at the checks and is not cut again (entry_for; ``entry`` in its dict says which).
    ``checker_answers`` (off unless a person asks; the checkers' answers table as checker_answers.answers.load gives it): every video taken back carries
    its rows of the table and has them written as decided by checkers on its way (mousereach/checker_answers); the entry is chosen as for
    ``added_steps``, a video that is cut again gets no answer, and one none of whose rows could be written is not taken back (``did`` 'nothing to
    write'). ``plan`` in a video's dict is what the writer would do (checker_answers/apply.plan)."""
    from mousereach.watcher import run_one
    out: List[Dict] = []

    def _say(stage, msg=""):
        if progress:
            try:
                progress(stage, msg)
            except Exception:
                pass

    try:
        from mousereach.config import Paths
        from mousereach.watcher.db_location import open_watcher_db_or_say_why
        db, _reason, says = open_watcher_db_or_say_why()
        processing_dir = Path(Paths.PROCESSING) if getattr(Paths, "PROCESSING", None) else None
    except Exception as e:
        db, says, processing_dir = None, "MouseReach is not set up on this machine (%s)" % e, None
    if db is None or processing_dir is None:
        why = "%s Nothing was done." % (says or "no watcher database or processing folder")
        return [{"video": run_one.video_id_of(v), "did": "refused", "said": why} for v in video_ids]

    video_ids = list(video_ids)
    sent: List[str] = []
    stop = None
    if added_steps:
        # Asked once, before anything moves: is the chain set up and the frozen one? A fault here would repeat on every video of the lot.
        try:
            stop = _steps_preflight()
        except Exception as e:
            stop = "the added steps' chain could not be checked (%s)" % e
        if stop:
            stop = "the added outcome and reach steps could not run on this machine: %s. Nothing was sent; fix that and run the lot again." % stop
    for v in video_ids:
        vid = run_one.video_id_of(v)
        rec: Dict = {"video": vid, "did": "refused", "said": ""}
        out.append(rec)
        taken = False
        try:
            if added_steps and not stop and not preview and sent:
                stop = _lot_paused(sent, len(video_ids))
            if stop:
                rec.update(did="not sent", said="%s was not sent: %s" % (vid, stop))
                continue
            rows = None
            if checker_answers is not None:
                rows = list((checker_answers.get("by_video") or {}).get(vid) or [])
                if not rows:
                    rec.update(did="nothing to write", said="%s: the answers file holds no row for it; nothing was done" % vid)
                    continue
            why = refusal(vid, db, from_resegmentation=from_resegmentation, added_steps=added_steps or checker_answers is not None)
            if why:
                rec["said"] = why
                _say(vid, why)
                continue
            from_deep = Path(_queue_bundle(vid)).parent == Path(Paths.DEEP_REVIEW) if getattr(Paths, "DEEP_REVIEW", None) else False
            queue = "the re-segmentation queue" if from_deep else "the triage queue"
            start = "segmentation"
            if added_steps or checker_answers is not None:
                rec["entry"] = ENTRY_SEGMENTATION if from_deep else entry_for(_queue_bundle(vid), vid)
            if added_steps:
                start = ("the added outcome and reach steps (its cuts, reaches, outcomes and assignments kept)" if rec["entry"] == ENTRY_STEPS
                         else "segmentation, then through the added outcome and reach steps")
            checker = None
            if checker_answers is not None:
                if from_deep:
                    rec["said"] = ("%s is in the re-segmentation queue; checker answers are written only for a video waiting in the triage queue (they "
                                   "were given on its segments there); nothing was done" % vid)
                    continue
                _entry, why_entry = entry_and_why(_queue_bundle(vid), vid)
                rec["plan"] = _checker_plan(_queue_bundle(vid), vid, rows, rec["entry"])
                words = _checker_words(vid, rec["entry"], why_entry, rec["plan"])
                if rec["entry"] == ENTRY_STEPS and rec["plan"]["could_not_run"]:
                    rec.update(did="refused", said="%s was not taken back: its checker answers could not be written now (%s)"
                                                   % (vid, rec["plan"]["could_not_run"]))
                    continue
                if rec["entry"] == ENTRY_STEPS and not rec["plan"]["write"] and not added_steps:
                    rec.update(did="nothing to write", said="%s was not taken back, none of its %d row(s) of the answers file can be written: %s"
                               % (vid, rec["plan"]["n_rows"],
                                  "; ".join("frames %s-%s NOT WRITTEN: %s" % (x.get("seg_start"), x.get("seg_end"), x.get("reason"))
                                            for x in rec["plan"]["not_written"])))
                    continue
                checker = {"rows": rows, "files": checker_answers.get("files") or []}
                if not added_steps:
                    start = ("the checker answers (its cuts, reaches, outcomes and assignments kept)" if rec["entry"] == ENTRY_STEPS
                             else "segmentation; it is cut again and gets no checker answer")
                else:
                    start += "; its checker answers are written before them" if rec["entry"] == ENTRY_STEPS else "; it is cut again and gets no checker answer"
                if preview:
                    rec.update(did="would take back", said=words)
                    if added_steps:
                        rec["said"] += " It would also pass the added outcome and reach steps."
                    continue
            if preview:
                rec.update(did="would take back", said=_preview_words(vid, from_deep, added_steps))
                if added_steps and calls_from and rec.get("entry") == ENTRY_STEPS:
                    from mousereach.added_steps import precomputed
                    _stored, _why = precomputed.lookup(calls_from, _queue_bundle(vid), vid)
                    rec["said"] += (" Its stored calls in %s would be written (no chain run)." % calls_from if _stored is not None
                                    else " The chain would be run on it; its stored calls would not be used: %s." % _why)
                continue
            why = take_back(vid, db, processing_dir, from_resegmentation=from_resegmentation, added_steps=added_steps, calls_from=calls_from,
                            checker_answers=checker)
            if why:
                rec["said"] = why
                _say(vid, why)
                continue
            taken = True            # from here on the video is in Processing, set to start at segmentation: whatever goes wrong, it is there for the watcher or a later run
            sent.append(vid)
            if _watcher_is_running():
                rec.update(did="taken back and queued for the watcher",
                           said=("%s was taken back from %s; the watcher on this machine runs it from %s at its next pass (its earlier answers "
                                 "stay with the pellets their frames fall in)." % (vid, queue, start)))
                rec["said"] += _set_aside_words(rec.get("plan"))
                _say(vid, rec["said"])
                continue
            summary = run_one.run_one_video(vid, progress=progress)
            rec.update(did="taken back and run by hand", run=summary)
            if summary.get("refused"):
                rec["did"] = "taken back"
                rec["said"] = ("%s was taken back from %s and is waiting in Processing; it was not run now: %s Run it later with \"Run chosen videos...\" or "
                               "\"Run the pipeline now\"." % (vid, queue, summary["refused"]))
            else:
                rec["said"] = "taken back from %s and run from %s: %s" % (queue, start, run_one.chosen_summary_line(summary))
            rec["said"] += _set_aside_words(rec.get("plan"))
            _say(vid, rec["said"])
        except Exception as e:
            logger.exception("re-run from segmentation: %s", vid)
            if taken:
                rec["did"] = "taken back"
                rec["said"] = ("%s was taken back from %s and is waiting in Processing, set to run from segmentation; the run stopped (%s). The watcher runs it "
                               "at its next pass, or run it with \"Run chosen videos...\"." % (vid, queue, e))
            else:
                rec["said"] = "%s: not done (%s)" % (vid, e)
    return out


def summary_line(rec: Dict) -> str:
    return "[%s] %s" % ({"refused": "NOT DONE", "not sent": "NOT SENT", "would take back": "PREVIEW",
                         "nothing to write": "NOTHING TO WRITE"}.get(rec.get("did"), "OK"),
                        rec.get("said") or rec.get("did"))


def checker_lot_result(video_ids, list_file=None, checker_answers: Optional[Dict] = None) -> Dict:
    """What the checker answers did for these videos (checker_answers/lot.py: read from the videos' own files, wherever they are now), as text lines;
    with ``list_file`` the lines are also written beside it (``<list>.checker_answers_report.txt``) and the videos for which the answers could not
    be written into ``<list>.checker_answers_could_not_run.txt``, a list ready to be sent again."""
    from mousereach.checker_answers import lot
    from mousereach.watcher import run_one
    res = lot.lot_report([run_one.video_id_of(v) for v in video_ids],
                         by_video=(checker_answers.get("by_video") or {}) if checker_answers is not None else None)
    if list_file:
        try:
            Path(str(list_file) + ".checker_answers_report.txt").write_text("\n".join(res["lines"]) + "\n", encoding="utf-8")
            again = [v for vids in res["could_not_run"].values() for v in vids]
            Path(str(list_file) + ".checker_answers_could_not_run.txt").write_text("".join(v + "\n" for v in again), encoding="utf-8")
        except OSError as e:
            res["lines"].append("(the report could not be written beside %s: %s)" % (list_file, e))
    return res


def lot_result(video_ids, list_file=None) -> Dict:
    """What the added steps did for these videos (added_steps/lot.py: read from the videos' own files, wherever they are now), as text lines; with
    ``list_file`` the lines are also written beside it (``<list>.added_steps_report.txt``) and the videos that could not run into
    ``<list>.could_not_run.txt``, a list ready to be sent again."""
    from mousereach.added_steps import lot
    from mousereach.watcher import run_one
    res = lot.lot_report([run_one.video_id_of(v) for v in video_ids])
    if list_file:
        try:
            Path(str(list_file) + ".added_steps_report.txt").write_text("\n".join(res["lines"]) + "\n", encoding="utf-8")
            again = [v for vids in res["could_not_run"].values() for v in vids]
            Path(str(list_file) + ".could_not_run.txt").write_text("".join(v + "\n" for v in again), encoding="utf-8")
        except OSError as e:
            res["lines"].append("(the report could not be written beside %s: %s)" % (list_file, e))
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="mousereach-rerun-from-segmentation",
        description=("Take videos that wait in the TRIAGE queue back and run them again from the segmentation step: the segmenter (3.0.0) cuts them again, then reach "
                     "detection, outcomes, reach assignment, the quality check, the hand-score check and the review gate run, and each video ends filed or in a queue "
                     "again. Answers a person already gave stay with the pellets their frames fall in; an answer whose frames no longer fall in one stretch is kept on "
                     "record and its pellet is asked again. With a watcher running on this machine the videos are queued for it; without one they are run now, by hand. "
                     "Refused (and said, per video, before anything is moved): a video not in the triage queue (see --from-resegmentation), a crystallized one, one the watcher is working on, one open "
                     "in a review window, one whose cuts a person set or confirmed or whose reach, outcome or assignment file holds a person's mark, and any video on a "
                     "machine that would refuse the run (its role, a stop request, the one-watcher lock), and one whose review holds an open \"are you sure?\" "
                     "recheck or a copy that cannot be read. A person's answers and notes never refuse a video: they are kept and put back by frame."))
    ap.add_argument("videos", nargs="*", help="video names")
    ap.add_argument("--list", dest="list_file", help="a text file with one video name per line")
    ap.add_argument("--project", "--group", dest="group", help="every triage video of this project (or cohort)")
    ap.add_argument("--preview", action="store_true", help="only say which videos would be taken back; move nothing")
    ap.add_argument("--added-steps", action="store_true",
                    help=("send the videos through the ADDED STEPS of the pellet outcome algorithm and the causal reach assignment algorithm (videos waiting in "
                          "triage do not pass them by themselves): a video the version 3 segmenter already cut keeps its cuts, reaches, outcomes and assignments "
                          "and runs only those steps, the checks and the gate; any other video is first re-run from segmentation as without this flag, then "
                          "passes them. --preview says which of the two each video would be. The refusals are unchanged"))
    ap.add_argument("--calls-from", dest="calls_from", metavar="FOLDER",
                    help=("with --added-steps: a folder of calls the frozen chain already made in a bulk run (DECIDED_all.csv, LEFT_WITH_PERSON_all.csv). For "
                          "a video that is not cut again, the stored calls are written instead of running the chain (seconds instead of minutes) when they "
                          "belong to the video's present files: its pellets are the stored pellets, every open pellet has a stored call, each stored reach "
                          "is one of the pellet's reaches, and no input file changed after the stored run scored the video. Otherwise the chain is run. "
                          "--preview says which"))
    ap.add_argument("--checker-answers", dest="checker_answers", metavar="FILE_OR_FOLDER",
                    help=("write the answers of the CHECKERS for the named triage videos (use with --list or video names, and --preview first): the "
                          "checkers' answers table (answers_all.csv) or a folder holding it (also one answers_all.csv per folder directly inside). A segment "
                          "is written, as DECIDED BY CHECKERS (its own source: never a person's answer, never a review record, no algorithm version raised), "
                          "only when its row is a case of a batch that passed every test pellet on which the checkers agreed; its frames are exactly a "
                          "segment of the video's files; its reach is exactly one detected reach of that segment (none for untouched); the segment is still "
                          "open; and no person answered, marked or asks about it. A bench / hand-score question is written like any other (the sheet is not changed). An answer that no longer fits "
                          "(no segment has exactly its frames, or its reach is not exactly one detected reach of it) is set aside by itself: the "
                          "video's other answers are written and that segment stays open for a person. Nothing is written for a video whose own "
                          "files disagree about its segments or whose cuts are in doubt. Every row not written is recorded with its reason (NOT WRITTEN: reason). A video "
                          "the version 3 segmenter or a person cut keeps its cuts, reaches, outcomes and assignments (entry NEW STEPS ONLY); any other video "
                          "is re-run from segmentation as without this flag and gets NO checker answer, because its segments change. --preview says, per "
                          "video, the entry and what would be written. A video none of whose rows can be written is not taken back. With --lot-report: the "
                          "checker answers' report for the named videos"))
    ap.add_argument("--lot-report", action="store_true",
                    help=("send nothing: say what the added outcome and reach steps did for the named videos, read from their own files wherever they are "
                          "now (videos run, pellets decided, pellets NOT SURE by rule, videos that COULD NOT RUN by cause, videos not run yet); with --list "
                          "the report is also written beside the list file. Exit code 1 when a video could not run or has not been run yet. With "
                          "--checker-answers it is the checker answers' report instead (videos run, segments written by stage, rows NOT WRITTEN by reason, "
                          "answers set aside with their video, frames and reason, videos for which the answers could not be written, videos not run yet), with the same exit code"))
    ap.add_argument("--from-resegmentation", action="store_true",
                    help=("also take NAMED videos that wait in the re-segmentation queue, when no person set or confirmed their boundaries there and nobody is at "
                          "work on them (no cuts, confirmation, clear, claim or change in the last 30 minutes) and they were sent there by \"Escalate: bad "
                          "segmentation\", a failed segmentation or cuts too close together; a person's answers and notes do not keep a video there (they are put "
                          "back by frame); the reason they were there is kept in a file beside the video. --project still takes triage videos only"))
    args = ap.parse_args(argv)
    ids: List[str] = list(args.videos)
    if args.list_file:
        ids += [i for i in read_list_file(args.list_file) if i not in ids]
    if args.group:
        ids += [i for i in triage_videos(args.group) if i not in ids]
    if not ids:
        print("[NOT DONE] no video was named: give video names, --list FILE or --project NAME (nothing in the triage queue matched)")
        return 1
    checker = None
    if args.checker_answers:
        if args.from_resegmentation or args.group:
            print("[NOT DONE] --checker-answers takes named triage videos only (--list FILE or video names): the answers were given on the segments of "
                  "videos waiting in the triage queue, so it is not combined with --from-resegmentation or --project")
            return 1
        try:
            from mousereach.checker_answers import answers as _answers
            checker = _answers.load(args.checker_answers)
        except Exception as e:
            print(_ascii("[NOT DONE] %s. Nothing was done." % e))
            return 1
        print(_ascii("checker answers: %s" % "; ".join("%s (%d rows, sha256 %s)" % (f["path"], f["rows"], f["sha256"][:12]) for f in checker["files"])))
    if args.lot_report and checker is not None:
        res = checker_lot_result(ids, args.list_file, checker)
        print(_ascii("\n".join(res["lines"])))
        return 1 if (res["could_not_run"] or res["not_yet"]) else 0
    if args.lot_report:
        res = lot_result(ids, args.list_file)
        print(_ascii("\n".join(res["lines"])))
        return 1 if (res["could_not_run"] or res["not_yet"]) else 0
    bad = 0
    sent_now = []
    for rec in rerun_from_segmentation(ids, progress=None, preview=args.preview, from_resegmentation=args.from_resegmentation,
                                       added_steps=args.added_steps, calls_from=args.calls_from if args.added_steps else None,
                                       checker_answers=checker):
        print(_ascii(summary_line(rec)))
        if rec["did"] in ("refused", "not sent") or (rec.get("run") or {}).get("error"):
            bad += 1
        elif rec["did"] not in ("would take back", "nothing to write"):
            sent_now.append(rec["video"])
    if checker is not None and not args.preview and sent_now:
        # The lot's result so far. Videos queued for a running watcher show as "not run yet" until it has done them: ask again with
        # --lot-report --checker-answers.
        res = checker_lot_result(sent_now, args.list_file, checker)
        print(_ascii("\n".join(res["lines"])))
        if res["could_not_run"]:
            bad += 1
    if args.added_steps and not args.preview and sent_now:
        # The lot's result so far. Videos queued for a running watcher show as "not run yet" until it has done them: ask again with --lot-report.
        res = lot_result(sent_now, args.list_file)
        print(_ascii("\n".join(res["lines"])))
        if res["could_not_run"]:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

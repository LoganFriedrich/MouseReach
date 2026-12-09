"""mousereach-rerun-from-segmentation -- treat chosen TRIAGE videos as if they were coming out of segmentation.

WHAT IT DOES
------------
A person names videos that sit in the TRIAGE queue (a list file, or a project). Each one is taken back from the queue and run again from the
segmentation step: the TRIAL segmenter (tray-chain, 3.0.0) cuts it again (a precomputed result is used when it is valid, segmentation/core/records.py), and it continues through reach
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
Processing until the run has ended (filed, or back in a queue) and is removed there; a later pass of the step keeps the trial's cuts (segmentation/core/batch.py). Every reader then applies each answer to
the stretch its frames fall in (causal_review_io.index_review_by_segment: the pellet number on the answer is not evidence). An answer whose frames no longer fall in one
stretch of the new cuts stays in the review file as a record and its pellet is asked again (causal_review_io.recut_voided_segments; the gate flags it and sends the
video to triage). Only an answer follows its frames on the new cuts: a PERSON'S WORK in the other files is never replaced. A bundle whose segments file is a
person's cuts (``boundary_source: human``) or carries ``cuts_confirmed``, or whose reach, outcome or assignment file carries a person's mark (the tool's own
``review_routing.is_person_file``), or one of those files cannot be read, is refused before anything moves, with the reason named per video. For a bundle that is
taken back, a copy of every output file the run replaces is kept first in the folder the segmentation fixer keeps what a person's cuts replace (``_archived`` beside
the review queues, ``segmentation_before_rerun_<time>``); when the copy cannot be kept nothing is moved.

THE COMMAND AND THE BUTTON ARE ONE FUNCTION
-------------------------------------------
    mousereach-rerun-from-segmentation --list videos.txt
    mousereach-rerun-from-segmentation --project NAME
    mousereach-rerun-from-segmentation VIDEO [VIDEO ...]       (add --preview to only say what would be taken back)
    Add --trial-outcome-steps to any of these to run the TRIAL outcome and assignment steps on the videos too (trial_steps/apply.py; off by default).
The Run Pipeline tab's "Re-run triage videos from segmentation..." button calls rerun_from_segmentation, as this does.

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


# ------------------------------------------------------------------------------------------------------------------------------ one video
def refusal(video_id: str, db) -> Optional[str]:
    """Why this video is not taken back, or None. Nothing is moved or written here.

    EVERY refusal is asked here, before the bundle leaves its queue: the video's own (crystallized, in flight, open in a window, a person's work in it) and the ones
    the chosen run makes about the machine (its role, a stop request, the one-watcher lock, the watcher database: run_one.preflight_refusal). A video refused here is
    exactly where it was."""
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
        where = "in the re-segmentation queue (a person cuts it there)" if (deep_root and is_queue_bundle(Path(deep_root) / video_id)) else "not in the triage queue"
        return ("%s is %s. Only a video waiting in the triage queue is re-run from segmentation here; a filed video is re-run with \"Re-run video\" on the dashboard."
                % (video_id, where))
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
    work = persons_work(bundle, video_id)
    if work:
        return ("%s holds a person's work, which a re-run from segmentation would replace, so nothing was done (%s). Finish it from the Review Queues tab instead: the review "
                "tools keep a person's cuts and marks." % (video_id, "; ".join(work)))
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


def _write_marker(bundle: Path, video_id: str) -> Path:
    from mousereach.pipeline.fsutil import write_json_atomic
    path = Path(bundle) / ("%s%s" % (video_id, MARKER_SUFFIX))
    write_json_atomic(path, {"what": "re-run from the segmentation step, started by a person",
                             "answers": "kept with the pellets their frames fall in",
                             "requested_by": os.environ.get("USERNAME", os.environ.get("USER", "unknown")),
                             "requested_at": datetime.now().isoformat(timespec="seconds")}, indent=2)
    return path


def take_back(video_id: str, db, processing_dir, trial_outcome_steps: bool = False) -> Optional[str]:
    """Take one video back from the triage queue to Processing, to run from segmentation. None on success, else why not (nothing moved).

    ``trial_outcome_steps``: the person also asks for the TRIAL outcome and assignment steps on this run (trial_steps/apply.py): a second run marker
    (``<video>_trial_outcome_steps.json``) is written beside the first and moves with it. Without it the run uses today's outcome and assignment steps only."""
    from mousereach.config import Paths
    from mousereach.watcher import review_return
    why = refusal(video_id, db)
    if why:
        return why
    bundle = Path(Paths.TRIAGE_REVIEW) / video_id
    why = _keep_copy_of_outputs(bundle, video_id, processing_dir)
    if why:
        return why
    marker = _write_marker(bundle, video_id)         # inside the bundle: it moves with the files, all or nothing
    markers = [marker]
    if trial_outcome_steps:
        from mousereach.trial_steps.apply import write_order
        markers.append(write_order(bundle, video_id, requested_by=os.environ.get("USERNAME", os.environ.get("USER", "unknown"))))
    ok = False
    try:
        ok = review_return._return_to_processing(bundle, video_id, Path(processing_dir), db, "rerun_from_segmentation", resume_from=RESUME_AT)
    except Exception as e:
        logger.exception("re-run from segmentation: take-back of %s failed", video_id)
        why = "the take-back failed (%s)" % e
    if not ok:
        for m in markers:
            try:
                m.unlink()
            except OSError:
                pass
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
def rerun_from_segmentation(video_ids, progress: Optional[Callable[[str, str], None]] = None, preview: bool = False,
                            trial_outcome_steps: bool = False) -> List[Dict]:
    """Take each named triage video back and run it from segmentation. Returns one dict per video: ``video``, ``did`` ('refused', 'would take back', 'taken back and
    queued for the watcher', 'taken back and run by hand'), ``said`` (one sentence for a person) and, for a run by hand, ``run`` (run_one's summary). Never raises.
    ``trial_outcome_steps``: the run also uses the TRIAL outcome and assignment steps (take_back says how); off unless asked for."""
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

    for v in video_ids:
        vid = run_one.video_id_of(v)
        rec: Dict = {"video": vid, "did": "refused", "said": ""}
        out.append(rec)
        taken = False
        try:
            why = refusal(vid, db)
            if why:
                rec["said"] = why
                _say(vid, why)
                continue
            if preview:
                rec.update(did="would take back", said="%s is in the triage queue and can be taken back to run from segmentation." % vid)
                continue
            why = take_back(vid, db, processing_dir, trial_outcome_steps=trial_outcome_steps)
            if why:
                rec["said"] = why
                _say(vid, why)
                continue
            taken = True            # from here on the video is in Processing, set to start at segmentation: whatever goes wrong, it is there for the watcher or a later run
            if _watcher_is_running():
                rec.update(did="taken back and queued for the watcher",
                           said=("%s was taken back from the triage queue; the watcher on this machine runs it from segmentation at its next pass (its earlier answers "
                                 "stay with the pellets their frames fall in)." % vid))
                _say(vid, rec["said"])
                continue
            summary = run_one.run_one_video(vid, progress=progress)
            rec.update(did="taken back and run by hand", run=summary)
            if summary.get("refused"):
                rec["did"] = "taken back"
                rec["said"] = ("%s was taken back from the triage queue and is waiting in Processing; it was not run now: %s Run it later with \"Run chosen videos...\" or "
                               "\"Run the pipeline now\"." % (vid, summary["refused"]))
            else:
                rec["said"] = "taken back from the triage queue and run from segmentation: " + run_one.chosen_summary_line(summary)
            _say(vid, rec["said"])
        except Exception as e:
            logger.exception("re-run from segmentation: %s", vid)
            if taken:
                rec["did"] = "taken back"
                rec["said"] = ("%s was taken back from the triage queue and is waiting in Processing, set to run from segmentation; the run stopped (%s). The watcher runs it "
                               "at its next pass, or run it with \"Run chosen videos...\"." % (vid, e))
            else:
                rec["said"] = "%s: not done (%s)" % (vid, e)
    return out


def summary_line(rec: Dict) -> str:
    return "[%s] %s" % ({"refused": "NOT DONE", "would take back": "PREVIEW"}.get(rec.get("did"), "OK"), rec.get("said") or rec.get("did"))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="mousereach-rerun-from-segmentation",
        description=("Take videos that wait in the TRIAGE queue back and run them again from the segmentation step: the trial segmenter (3.0.0) cuts them again, then reach "
                     "detection, outcomes, reach assignment, the quality check, the hand-score check and the review gate run, and each video ends filed or in a queue "
                     "again. Answers a person already gave stay with the pellets their frames fall in; an answer whose frames no longer fall in one stretch is kept on "
                     "record and its pellet is asked again. With a watcher running on this machine the videos are queued for it; without one they are run now, by hand. "
                     "Refused (and said, per video, before anything is moved): a video not in the triage queue, a crystallized one, one the watcher is working on, one open "
                     "in a review window, one whose cuts a person set or confirmed or whose reach, outcome or assignment file holds a person's mark, and any video on a "
                     "machine that would refuse the run (its role, a stop request, the one-watcher lock)."))
    ap.add_argument("videos", nargs="*", help="video names")
    ap.add_argument("--list", dest="list_file", help="a text file with one video name per line")
    ap.add_argument("--project", "--group", dest="group", help="every triage video of this project (or cohort)")
    ap.add_argument("--preview", action="store_true", help="only say which videos would be taken back; move nothing")
    ap.add_argument("--trial-outcome-steps", dest="trial_outcome_steps", action="store_true",
                    help=("also run the TRIAL outcome and assignment steps on these videos (after today's steps, only on pellets they send to a person and "
                          "no person answered); without it the run uses today's steps only"))
    args = ap.parse_args(argv)
    ids: List[str] = list(args.videos)
    if args.list_file:
        ids += [i for i in read_list_file(args.list_file) if i not in ids]
    if args.group:
        ids += [i for i in triage_videos(args.group) if i not in ids]
    if not ids:
        print("[NOT DONE] no video was named: give video names, --list FILE or --project NAME (nothing in the triage queue matched)")
        return 1
    bad = 0
    for rec in rerun_from_segmentation(ids, progress=None, preview=args.preview, trial_outcome_steps=args.trial_outcome_steps):
        print(_ascii(summary_line(rec)))
        if rec["did"] == "refused" or (rec.get("run") or {}).get("error"):
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

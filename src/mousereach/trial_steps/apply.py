"""The trial outcome/assignment step: run after today's assignment step, only on a video whose run carries the order.

THE ORDER
    A run marker beside the video in Processing, ``<video>_trial_outcome_steps.json`` (pipeline/fsutil.py: TRIAL_STEPS_MARKER_SUFFIX). It is written only by a
    person's re-run of a triage video that asks for it (``mousereach-rerun-from-segmentation --trial-outcome-steps``), next to the re-run-from-segmentation
    marker. Like that marker it belongs to the run: it stays in Processing until the run ends (filed, or back in a review queue) and is removed there; it is never
    carried into a queue's bundle or the filed folder. Without it ``run_trial_steps`` returns at once and reads nothing: today's steps are the whole story.

WHAT THE STEP DOES (run_trial_steps)
    1. Reads today's outcomes and assignment files. Nothing to do on an Easy/Flat tray, or where today's assignment could not run (a person chooses every
       causal reach there anyway).
    2. The pellets the trial may decide (``open``): those today's steps send to a person (review/triage_status.triaged_segments, the gate's definition) that no
       person has answered (a triage or deep-review answer matched by frames, a ground-truth answer, an answer kept aside after a re-cut). If what a person
       answered cannot be read, the trial decides nothing.
    3. Loads the trial (setting ``trial_outcome_steps.plugin``; the stand-in without it) and calls ``decide`` with a TrialContext.
    4. Accepts a decision only for an open pellet, with an outcome the files know, a causal reach that is one of that pellet's reaches in today's assignment file
       (by frames) for a touched outcome and none for untouched, and -- where today's outcome was already committed and only the causal reach was missing -- the
       same outcome as today's (a later step never overrules an earlier step's yes). Anything else is refused, logged, and changes nothing.
    5. Writes both files (outcomes last; if the second write fails the first is put back). Each decided pellet's outcome record gets ``trial_decided``: who
       (name, version, model), when, why, and the outcome record and assignment records it replaced. Each reach of it gets ``trial_decided`` too. Both files get a
       top-level ``trial_outcome_steps`` record of the run: which pellets were open, decided, refused, left to a person. A pellet not decided is untouched.
    6. Logs one line with the seconds the trial took for this video and what it read ("Trial outcome steps: <video>: ... in 8.7 s ..."), and writes the same
       to the watcher's processing log as step ``trial_outcome_steps`` with its duration.

    A pass of the step in the same run that finds the outcomes file already carrying the record (a retry, a restart, a restored hold that reused the outcomes)
    keeps the trial's decisions and does not call the trial again; if today's assignment was recomputed since, the recorded decisions are written into it again.

THE TRIAL CAN NEVER FAIL A VIDEO
    Any error -- in the trial, in loading it, in reading the inputs, in writing -- is caught: both files stay byte for byte as today's steps wrote them, the reason
    is logged (and written to the processing log as a failed or skipped ``trial_outcome_steps``), and the run goes on with today's results.

FIND AND UNDO
    trial_decided_pellets(outcomes_doc) lists the pellets a trial decided, with its name and version; undo_trial_decisions(folder, video) puts back the records
    the trial replaced in both files and removes its records.
"""
from __future__ import annotations

import copy
import importlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .interface import OUTCOMES, TOUCHED, PelletDecision, TrialContext, TrialUnavailable

logger = logging.getLogger(__name__)

SETTINGS_KEY = "trial_outcome_steps"
RECORD_KEY = "trial_outcome_steps"          # top-level record of the run, in both files
PELLET_KEY = "trial_decided"                 # on each decided pellet's outcome record and on each of its reaches
STAGE_NAME = "trial_outcome_steps"           # the outcome record's "stage" for a pellet the trial decided; the processing-log step name
DEFAULT_PLUGIN = "mousereach.trial_steps.standin:make"
STEP = "trial_outcome_steps"


def _ascii(text) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


# ------------------------------------------------------------------------------------------------------------------------------ the order
def marker_path(processing_dir, video_id: str) -> Path:
    from mousereach.pipeline.fsutil import TRIAL_STEPS_MARKER_SUFFIX
    return Path(processing_dir) / ("%s%s" % (video_id, TRIAL_STEPS_MARKER_SUFFIX))


def ordered(processing_dir, video_id: str) -> bool:
    """True when this video's run carries a person's order for the trial steps (the marker is beside it)."""
    try:
        return marker_path(processing_dir, video_id).is_file()
    except OSError:
        return False


def write_order(folder, video_id: str, requested_by: str = "unknown") -> Path:
    """Write the order marker into ``folder`` (the take-back writes it into the bundle, so it moves with the files)."""
    from mousereach.pipeline.fsutil import write_json_atomic
    p = marker_path(folder, video_id)
    write_json_atomic(p, {"what": "the trial outcome and assignment steps, asked for by a person with a re-run of this triage video",
                          "requested_by": requested_by,
                          "requested_at": datetime.now().isoformat(timespec="seconds")}, indent=2)
    return p


# ------------------------------------------------------------------------------------------------------------------------------ settings and loading
def settings() -> dict:
    try:
        from mousereach.config import lab_setting
        s = lab_setting(SETTINGS_KEY, {})
    except Exception as e:
        logger.warning("trial outcome steps: settings could not be read (%s); the defaults apply", e)
        return {}
    return dict(s) if isinstance(s, dict) else {}


def load_trial(cfg: Optional[dict] = None):
    """The trial the settings name (``plugin``: "package.module:factory"), else the stand-in. Raises when it cannot be loaded (the caller logs it)."""
    cfg = settings() if cfg is None else cfg
    spec = str(cfg.get("plugin") or DEFAULT_PLUGIN).strip()
    mod_name, _, attr = spec.partition(":")
    if not mod_name or not attr:
        raise TrialUnavailable("the setting %s.plugin is %r; it must read 'package.module:factory'" % (SETTINGS_KEY, spec))
    factory = getattr(importlib.import_module(mod_name), attr)
    trial = factory()
    for need in ("name", "version", "decide"):
        if not hasattr(trial, need):
            raise TrialUnavailable("the trial %s has no %s" % (spec, need))
    return trial


# ------------------------------------------------------------------------------------------------------------------------------ inputs
def _read(path: Path) -> Tuple[Optional[bytes], Optional[dict]]:
    if not path.is_file():
        return None, None
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("%s does not hold a JSON object" % path.name)
    return raw, doc


def _segments_from(seg_doc: dict) -> List[Tuple[int, int]]:
    from mousereach.outcomes.core.batch import _extract_boundaries
    b = _extract_boundaries(seg_doc)
    return [(b[j], b[j + 1] - 1) for j in range(len(b) - 1)]


def human_answered_pellets(processing_dir, video_id: str, seg_doc: dict, n_pellets: int) -> Set[int]:
    """Pellets (current segment numbers) a person has answered: a review answer matched by frames (every copy of the review, merged, as the gate reads it), a
    ground-truth answer, or an answer that stands after a re-cut but is kept aside (asked again). Raises when an input that is there cannot be read: then what a
    person answered cannot be told, and the trial decides nothing."""
    from mousereach.review import triage_status as ts
    from mousereach.review.causal_review_io import cuts_taken_as_made, segments_from_segmentation
    folder = Path(processing_dir)
    problems: list = []
    review = ts._effective_review_of(folder, video_id, seg_doc, problems)
    answered = set(ts.resolved_segments(review, seg_doc))
    gt_full, gt_segs = ts.gt_resolved_segments(video_id, extra_dirs=(folder,), current_segments=segments_from_segmentation(seg_doc) or None,
                                               human_segmentation=cuts_taken_as_made(seg_doc), problems=problems)
    try:
        from mousereach.watcher.review_gate import recut_voided_open
        answered |= set(recut_voided_open(video_id, folder))
    except Exception as e:
        problems.append("answers kept aside after a re-cut could not be read (%s)" % e)
    if problems:
        raise ValueError("; ".join(str(p) for p in problems))
    if gt_full:
        return set(range(1, n_pellets + 1))
    return {int(s) for s in (answered | set(gt_segs))}


def _bench_loader(video_id: str, folder: Path):
    def load():
        from mousereach.watcher.hand_scores import check
        hand = check(video_id, folder).hand
        return {int(k): int(v) for k, v in hand.items()} if hand else None
    return load


def _pose_loader(pose_path):
    def load():
        from mousereach.reach.v8.features import load_dlc_h5
        return load_dlc_h5(Path(pose_path))
    return load


def _video_of(folder: Path, video_id: str) -> Optional[Path]:
    from mousereach.outcomes.v6_cascade.cv_artifact_gate import resolve_video
    return resolve_video(folder, video_id)


# ------------------------------------------------------------------------------------------------------------------------------ checking decisions
def _collapse(outcome: Optional[str]) -> Optional[str]:
    return "displaced_sa" if outcome == "displaced_outside" else outcome


def _committed_outcome(seg_rec: dict) -> Optional[str]:
    oc = seg_rec.get("outcome")
    if oc in OUTCOMES and not seg_rec.get("flagged_for_review"):
        return oc
    return None


def _reaches_of(assign_doc: dict, n: int) -> List[Tuple[int, dict]]:
    out = []
    for i, r in enumerate(assign_doc.get("reaches") or []):
        if r.get("segment_num") is not None and int(r["segment_num"]) == n:
            out.append((i, r))
    return out


def check_decisions(decisions, open_pellets: Set[int], outcome_segs: Dict[int, dict], assign_doc: dict,
                    answered: Set[int]) -> Tuple[Dict[int, PelletDecision], Dict[int, str], Set[int]]:
    """(accepted {pellet: decision}, refused {pellet: why}, left to a person {pellet}). See the module docstring, point 4."""
    by_pellet: Dict[int, List[PelletDecision]] = {}
    for d in decisions or []:
        if not isinstance(d, PelletDecision):
            raise TypeError("the trial returned %r, not a PelletDecision" % (d,))
        by_pellet.setdefault(int(d.segment_num), []).append(d)
    accepted: Dict[int, PelletDecision] = {}
    refused: Dict[int, str] = {}
    left: Set[int] = set()
    for n, ds in sorted(by_pellet.items()):
        decided = [d for d in ds if d.decided]
        if not decided:
            left.add(n)
            continue
        if len(ds) > 1:
            refused[n] = "the trial gave more than one answer for this pellet"
            continue
        d = decided[0]
        if n not in open_pellets:
            if n in answered:
                refused[n] = "a person answered this pellet; the answer stands"
            elif n in outcome_segs:
                refused[n] = "today's steps decided this pellet; it is not changed"
            else:
                refused[n] = "there is no such pellet"
            continue
        if d.outcome not in OUTCOMES:
            refused[n] = "the outcome %r is not one of %s" % (d.outcome, ", ".join(OUTCOMES))
            continue
        today = _committed_outcome(outcome_segs[n])
        if today is not None and today != d.outcome:
            refused[n] = ("today's steps already decided the outcome %s (only the causal reach was open); the trial's %s does not overrule it"
                          % (today, d.outcome))
            continue
        reaches = [(int(r["start_frame"]), int(r["end_frame"])) for _i, r in _reaches_of(assign_doc, n)]
        if d.outcome in TOUCHED:
            if d.causal_reach is None:
                refused[n] = "a touched outcome needs its causal reach"
                continue
            if reaches.count(tuple(d.causal_reach)) != 1:
                refused[n] = ("the causal reach %d-%d is not one of this pellet's reaches in today's assignment file"
                              % (d.causal_reach[0], d.causal_reach[1]))
                continue
        elif d.causal_reach is not None:
            refused[n] = "an untouched pellet has no causal reach"
            continue
        accepted[n] = d
    for n in open_pellets:
        if n not in accepted and n not in refused:
            left.add(n)
    return accepted, refused, left


# ------------------------------------------------------------------------------------------------------------------------------ writing decisions
def _stamp(trial) -> Dict[str, Any]:
    return {"by": str(trial.name), "version": str(trial.version), "model": (str(trial.model) if getattr(trial, "model", None) else None)}


def _apply_one(n: int, d: PelletDecision, out_doc: dict, assign_doc: dict, who: Dict[str, Any], when: str,
               before_out: Optional[dict] = None, before_asg: Optional[list] = None) -> None:
    """Write decision ``d`` for pellet ``n`` into both documents (in memory)."""
    segs = out_doc.get("segments") or []
    idx = next(i for i, s in enumerate(segs) if s.get("segment_num") is not None and int(s["segment_num"]) == n)
    old = segs[idx]
    if before_out is None:
        before_out = copy.deepcopy(old)
    reaches = _reaches_of(assign_doc, n)
    if before_asg is None:
        before_asg = [copy.deepcopy(r) for _i, r in reaches]
    new = dict(old)
    new["outcome"] = d.outcome
    new["flagged_for_review"] = False
    new.pop("flag_reason", None)
    if d.interaction_frame is not None:
        new["interaction_frame"] = int(d.interaction_frame)
    if d.outcome_known_frame is not None:
        new["outcome_known_frame"] = int(d.outcome_known_frame)
    new["stage"] = STAGE_NAME
    new[PELLET_KEY] = dict(who, decided_at=when, why=d.why, causal_reach=(list(d.causal_reach) if d.causal_reach else None),
                           before=before_out, before_assignment=before_asg)
    segs[idx] = new
    collapsed = _collapse(d.outcome)
    for i, r in reaches:
        nr = dict(r)
        causal = d.outcome in TOUCHED and (int(r["start_frame"]), int(r["end_frame"])) == tuple(d.causal_reach)
        nr["label"] = ("causal_%s" % collapsed) if causal else "miss"
        nr["is_causal"] = bool(causal)
        nr["segment_outcome"] = collapsed
        if d.interaction_frame is not None:
            nr["segment_ifr"] = int(d.interaction_frame)
        nr.pop("triage_reason", None)
        nr[PELLET_KEY] = dict(who)
        assign_doc["reaches"][i] = nr


def _decision_from_record(n: int, rec: dict) -> PelletDecision:
    """The decision a pellet's ``trial_decided`` record holds (to write it again into a recomputed assignment file)."""
    pd_ = rec.get(PELLET_KEY) or {}
    cr = pd_.get("causal_reach")
    return PelletDecision(n, True, rec.get("outcome"), (int(cr[0]), int(cr[1])) if cr else None,
                          rec.get("interaction_frame") if rec.get("interaction_frame") is not None else None, None, pd_.get("why", ""))


def _write_both(out_path: Path, out_doc: dict, out_raw: bytes, asg_path: Path, asg_doc: dict, asg_raw: Optional[bytes]) -> None:
    """Assignment first, outcomes last; when the outcomes write fails the assignment file is put back as it was. Raises when the files could not be written."""
    from mousereach.pipeline.fsutil import write_json_atomic
    if asg_doc is not None:
        write_json_atomic(asg_path, asg_doc, indent=2, trailing_newline=True)
    try:
        write_json_atomic(out_path, out_doc, indent=2)
    except Exception:
        if asg_raw is not None:
            try:
                tmp = asg_path.with_name(asg_path.name + ".restore.tmp")
                tmp.write_bytes(asg_raw)
                tmp.replace(asg_path)
            except Exception as e2:
                logger.error("trial outcome steps: %s could not be put back after a failed write (%s)", asg_path.name, e2)
        raise


def _log_step(db, video_id: str, status: str, message: str, duration: Optional[float] = None) -> None:
    if db is None:
        return
    try:
        db.log_step(video_id, STEP, status, message=_ascii(message)[:2000], duration=duration)
    except Exception as e:
        logger.debug("trial outcome steps: processing log not written (%s)", e)


# ------------------------------------------------------------------------------------------------------------------------------ the step
def run_trial_steps(processing_dir, video_id: str, pose_path=None, db=None, trial=None, video_path=None) -> Optional[Dict[str, Any]]:
    """Run the trial steps for one video when its run carries the order. Returns what happened (a dict; also logged), or None when there is no order.
    NEVER RAISES, and on any failure leaves both result files as they were."""
    folder = Path(processing_dir)
    if not ordered(folder, video_id):
        return None
    t0 = time.time()
    try:
        return _run(folder, video_id, pose_path, db, trial, video_path, t0)
    except Exception as e:                    # the last net: whatever happened, today's results stand
        secs = time.time() - t0
        logger.exception("Trial outcome steps: %s: failed (%s); the video keeps today's outcomes and assignments", video_id, e)
        _log_step(db, video_id, "failed", "the trial failed (%s); today's results stand" % e, secs)
        return {"video": video_id, "status": "failed", "why": str(e), "seconds": round(secs, 2)}


def _skip(db, video_id: str, why: str, t0: float, level=logging.INFO) -> Dict[str, Any]:
    secs = time.time() - t0
    logger.log(level, "Trial outcome steps: %s: not run (%s); the video keeps today's outcomes and assignments", video_id, _ascii(why))
    _log_step(db, video_id, "skipped", why, secs)
    return {"video": video_id, "status": "skipped", "why": why, "seconds": round(secs, 2)}


def _run(folder: Path, video_id: str, pose_path, db, trial, video_path, t0: float) -> Dict[str, Any]:
    from mousereach.config import is_outcome_free_tray
    if is_outcome_free_tray(video_id):
        return _skip(db, video_id, "an Easy/Flat tray has no pellet outcomes", t0)
    out_path = folder / ("%s_pellet_outcomes.json" % video_id)
    asg_path = folder / ("%s_reach_assignments.json" % video_id)
    try:
        out_raw, out_doc = _read(out_path)
        asg_raw, asg_doc = _read(asg_path)
    except Exception as e:
        return _skip(db, video_id, "today's outcomes or assignment file cannot be read (%s)" % e, t0, logging.WARNING)
    if out_doc is None or asg_doc is None:
        return _skip(db, video_id, "today's outcomes or assignment file is missing", t0, logging.WARNING)
    from mousereach.watcher.review_gate import ASSIGNMENT_FAILED_KEY
    if asg_doc.get(ASSIGNMENT_FAILED_KEY):
        return _skip(db, video_id, "today's reach assignment could not run; a person chooses the causal reaches", t0)

    # A later pass of the same run: the outcomes file already carries this run's trial decisions. They are kept; the trial is not asked again.
    if isinstance(out_doc.get(RECORD_KEY), dict):
        return _keep(folder, video_id, out_path, out_doc, out_raw, asg_path, asg_doc, asg_raw, db, t0)

    seg_raw, seg_doc = _read(folder / ("%s_segments.json" % video_id))
    _reach_raw, reach_doc = _read(folder / ("%s_reaches.json" % video_id))
    if seg_doc is None:
        return _skip(db, video_id, "the segments file is missing", t0, logging.WARNING)
    segments = _segments_from(seg_doc)
    try:
        answered = human_answered_pellets(folder, video_id, seg_doc, len(segments))
    except Exception as e:
        return _skip(db, video_id, "what a person answered cannot be read (%s), so the trial decides nothing" % e, t0, logging.WARNING)
    from mousereach.review.triage_status import triaged_segments
    sent = {int(s) for s in triaged_segments(out_doc, asg_doc)}
    open_pellets = sent - answered
    outcome_segs = {int(s["segment_num"]): s for s in out_doc.get("segments") or [] if s.get("segment_num") is not None}

    cfg = settings()
    try:
        trial = trial if trial is not None else load_trial(cfg)
    except Exception as e:
        return _skip(db, video_id, "the trial could not be loaded (%s)" % e, t0, logging.WARNING)
    who = _stamp(trial)

    frames = None
    decisions: List[PelletDecision] = []
    t_trial = time.time()
    if open_pellets:
        from .frames import open_reader
        from .models import model_dir_setting
        vpath = Path(video_path) if video_path else _video_of(folder, video_id)
        frames = open_reader(vpath)
        ctx = TrialContext(
            video_id=video_id, processing_dir=folder, pose_path=(Path(pose_path) if pose_path else None), video_path=vpath,
            segments=segments, segments_doc=copy.deepcopy(seg_doc), reaches_doc=copy.deepcopy(reach_doc or {}),
            outcomes_doc=copy.deepcopy(out_doc), assignments_doc=copy.deepcopy(asg_doc),
            open_pellets=set(open_pellets), sent_to_a_person_today=set(sent), answered_by_a_person=set(answered),
            frames=frames, model_dir=model_dir_setting(cfg), settings=copy.deepcopy(cfg),
            _pose_loader=(_pose_loader(pose_path) if pose_path else None), _bench_loader=_bench_loader(video_id, folder))
        try:
            decisions = list(trial.decide(ctx) or [])
        except TrialUnavailable as e:
            return _skip(db, video_id, "%s %s cannot run here: %s; it decides nothing" % (who["by"], who["version"], e), t0, logging.WARNING)
        except Exception as e:
            secs = time.time() - t0
            logger.exception("Trial outcome steps: %s: %s %s raised (%s); the video keeps today's outcomes and assignments", video_id, who["by"], who["version"], e)
            _log_step(db, video_id, "failed", "%s %s raised (%s); today's results stand" % (who["by"], who["version"], e), secs)
            return {"video": video_id, "status": "failed", "why": str(e), "seconds": round(secs, 2)}
        finally:
            if frames is not None:
                frames.close()
    trial_secs = time.time() - t_trial

    accepted, refused, left = check_decisions(decisions, open_pellets, outcome_segs, asg_doc, answered)
    when = datetime.now().isoformat(timespec="seconds")
    new_out, new_asg = copy.deepcopy(out_doc), copy.deepcopy(asg_doc)
    for n, d in sorted(accepted.items()):
        _apply_one(n, d, new_out, new_asg, who, when)
    read = frames.stats() if frames is not None else {"frames_decoded": 0, "seeks": 0, "read_seconds": 0.0}
    run_rec = dict(who, ran_at=when, seconds=round(trial_secs, 2), sent_to_a_person_today=sorted(sent), answered_by_a_person=sorted(answered & sent),
                   open=sorted(open_pellets), decided=sorted(accepted), left_to_a_person=sorted(left - set(accepted)),
                   refused={str(k): v for k, v in sorted(refused.items())}, video_read=read)
    new_out[RECORD_KEY] = run_rec
    new_asg[RECORD_KEY] = dict(who, ran_at=when, decided=sorted(accepted))
    _write_both(out_path, new_out, out_raw, asg_path, new_asg, asg_raw)

    secs = time.time() - t0
    for n, why in sorted(refused.items()):
        logger.warning("Trial outcome steps: %s: pellet %d: the trial's answer was refused (%s)", video_id, n, _ascii(why))
    line = ("%s %s decided %d of %d open pellet(s) (sent to a person today: %d, answered by a person: %d; refused %d) in %.1f s "
            "(trial %.1f s; video: %d frames decoded, %d seeks, %.1f s)"
            % (who["by"], who["version"], len(accepted), len(open_pellets), len(sent), len(answered & sent), len(refused), secs, trial_secs,
               read["frames_decoded"], read["seeks"], read["read_seconds"]))
    logger.info("Trial outcome steps: %s: %s", video_id, _ascii(line))
    _log_step(db, video_id, "completed", line, secs)
    return {"video": video_id, "status": "ran", "decided": sorted(accepted), "refused": refused, "left": sorted(left - set(accepted)),
            "open": sorted(open_pellets), "seconds": round(secs, 2), "trial_seconds": round(trial_secs, 2), "video_read": read}


def _keep(folder, video_id, out_path, out_doc, out_raw, asg_path, asg_doc, asg_raw, db, t0) -> Dict[str, Any]:
    """The outcomes file already holds this run's trial decisions: keep them; write them into the assignment file again when it was recomputed since."""
    decided = trial_decided_pellets(out_doc)
    if decided and not isinstance(asg_doc.get(RECORD_KEY), dict):
        rec = out_doc[RECORD_KEY]
        who = {"by": rec.get("by"), "version": rec.get("version"), "model": rec.get("model")}
        new_asg = copy.deepcopy(asg_doc)
        segs = {int(s["segment_num"]): s for s in out_doc.get("segments") or [] if s.get("segment_num") is not None}
        for n in sorted(decided):
            d = _decision_from_record(n, segs[n])
            for i, r in _reaches_of(new_asg, n):
                nr = dict(r)
                causal = d.outcome in TOUCHED and d.causal_reach is not None and (int(r["start_frame"]), int(r["end_frame"])) == tuple(d.causal_reach)
                nr["label"] = ("causal_%s" % _collapse(d.outcome)) if causal else "miss"
                nr["is_causal"] = bool(causal)
                nr["segment_outcome"] = _collapse(d.outcome)
                nr.pop("triage_reason", None)
                nr[PELLET_KEY] = dict(who)
                new_asg["reaches"][i] = nr
        new_asg[RECORD_KEY] = dict(who, ran_at=rec.get("ran_at"), decided=sorted(decided), written_again_at=datetime.now().isoformat(timespec="seconds"))
        from mousereach.pipeline.fsutil import write_json_atomic
        write_json_atomic(asg_path, new_asg, indent=2, trailing_newline=True)
        why = "kept the decisions of this run's trial on %d pellet(s) and wrote them into the recomputed assignment file" % len(decided)
    else:
        why = "kept the decisions of this run's trial on %d pellet(s)" % len(decided)
    secs = time.time() - t0
    logger.info("Trial outcome steps: %s: %s (%.1f s)", video_id, why, secs)
    _log_step(db, video_id, "completed", why, secs)
    return {"video": video_id, "status": "kept", "decided": sorted(decided), "seconds": round(secs, 2)}


# ------------------------------------------------------------------------------------------------------------------------------ find and undo
def trial_decided_pellets(outcomes_doc: Optional[dict]) -> Dict[int, Dict[str, Any]]:
    """{pellet: {by, version, model, decided_at, why}} for every pellet a trial decided in this outcomes document."""
    out: Dict[int, Dict[str, Any]] = {}
    for s in (outcomes_doc or {}).get("segments") or []:
        rec = s.get(PELLET_KEY)
        if isinstance(rec, dict) and s.get("segment_num") is not None:
            out[int(s["segment_num"])] = {k: rec.get(k) for k in ("by", "version", "model", "decided_at", "why")}
    return out


def undo_trial_decisions(processing_dir, video_id: str) -> List[int]:
    """Put back, in both files of ``video_id`` in ``processing_dir``, every record a trial replaced, and remove the trial's records. Returns the pellets put back.
    Raises when a file cannot be read or written (a person runs this; nothing is half done: outcomes are written last)."""
    folder = Path(processing_dir)
    out_path = folder / ("%s_pellet_outcomes.json" % video_id)
    asg_path = folder / ("%s_reach_assignments.json" % video_id)
    out_raw, out_doc = _read(out_path)
    asg_raw, asg_doc = _read(asg_path)
    if out_doc is None:
        return []
    put_back = []
    segs = out_doc.get("segments") or []
    for i, s in enumerate(segs):
        rec = s.get(PELLET_KEY)
        if not isinstance(rec, dict) or not isinstance(rec.get("before"), dict):
            continue
        n = int(s["segment_num"])
        segs[i] = rec["before"]
        if asg_doc is not None:
            before = list(rec.get("before_assignment") or [])
            for j, r in _reaches_of(asg_doc, n):
                match = next((b for b in before if (int(b["start_frame"]), int(b["end_frame"])) == (int(r["start_frame"]), int(r["end_frame"]))), None)
                if match is not None:
                    asg_doc["reaches"][j] = match
                else:
                    r.pop(PELLET_KEY, None)
        put_back.append(n)
    out_doc.pop(RECORD_KEY, None)
    if asg_doc is not None:
        asg_doc.pop(RECORD_KEY, None)
        for r in asg_doc.get("reaches") or []:
            r.pop(PELLET_KEY, None)
    _write_both(out_path, out_doc, out_raw, asg_path, asg_doc, asg_raw)
    return sorted(put_back)

"""The one place the tool asks for a segmentation: ``run_segmenter``.

Every caller that cuts a video into pellet stretches -- the segmentation step (batch.process_single, which the watcher, the by-hand run and bring-current all call), the
review stager (review/staging.py) and the old per-step review window (segmentation/review_widget.py) -- asks here, so the three cannot disagree about which segmenter
runs, which version it stamps, or what happens when it cannot decide.

THE SEGMENTER IN USE
    "tray_chain" (the default): the tray-chain segmenter of mousereach.segmentation.v3, version TRAY_CHAIN_VERSION. It is the tool's segmenter: every video the
        pipeline processes, by the watcher, by hand, in the stager or in an ordered re-run, is cut by it, and its version is the one the tool declares
        (pipeline_versions.json; pipeline.versions.code_stamped_versions). It cuts a video where the number the tray shows proves which pellet is in front, and says
        for every cut whether it decided it or left it to a person. It reads the video as well as the pose. A video it cut says so in its segments file: version
        3.0.0 and ``segmenter_algorithm`` "tray_chain_<chain version>".
    "multi": the PREVIOUS segmenter (the multi-proposer segmenter of segmentation.core.segmenter_multi, version 2.2.4, pose only). Its code is kept so the lab can go
        back; it runs only where the setting ``segmentation.algorithm`` or the environment variable MOUSEREACH_SEGMENTER says ``multi``. A video a person ordered
        re-run from the segmentation step (its run marker, batch.algorithm_for) is cut by the tray-chain segmenter whatever the setting says.
The setting is read with config.lab_setting, so it is a person's setting or the lab's, never a fact of this code.

SEGMENTS FILES OF EARLIER RUNS
    Before it became the default the tray-chain segmenter ran only on ordered re-runs, and marked its files ``segmenter_trial: true`` (TRIAL_KEY). Those are cuts of
    this same segmenter: ``is_tray_chain_cut`` reads them as such, and no file is written with that key any more. Files of version 2.2.x are the previous
    segmenter's cuts; they stay acceptable for a video that already has them (the step's floor in pipeline/versions.py does not rise with the declared version).

WHAT COMES BACK (SegmenterRun)
    boundaries, diagnostics    what save_segmentation writes (the segments file keeps its schema)
    extra_fields               what the tray-chain segmenter knows beyond that, written under keys old readers do not read: ``boundary_decisions`` (per boundary: decided or
                               left to a person, why, the rule that placed it, the pellet number read) and ``segmenter_detail``
    to_a_person                one sentence per thing the segmenter left to a person, or empty. A run that leaves ANY boundary to a person, or finds fewer presentations than
                               a full tray, is not a decision: the segmentation step sends the WHOLE video to the re-segmentation (deep review) queue with the boundaries
                               that were placed pre-filled and the doubtful ones marked (batch.process_single, review/resegmented.boundary_marks)

WHAT BREAKS IS NOT A QUESTION ABOUT THE VIDEO (SegmenterUnavailable)
    A missing video file, a fitted file that will not load, a library that will not import, a worker that was killed or ran out of time: the step did not run. It raises
    SegmenterUnavailable, which batch.process_single returns as ``error_kind: infrastructure`` and the watcher turns into a failed step that retries -- never into a review
    queue entry (brain: a broken step fails and retries; an undecidable one goes to a person).

HOW IT RUNS
    The tray-chain segmenter takes about two and a half minutes a video and keeps its state in its process, so it runs in a WORKER PROCESS (mousereach.segmentation.worker)
    started here, at idle priority, under a time limit; the watcher's loop never imports torch and a stuck video can be killed. The call itself is still inline: the step
    waits for the worker (a stop request is read between items, so a stop waits for the video being cut; the worker's stage lines go to the log meanwhile). Settings (section ``segmentation``): ``run_in_worker`` (default true), ``worker_time_limit_s`` (default DEFAULT_TIME_LIMIT_S), ``worker_priority``
    ('idle' default, or 'unchanged').

PRECOMPUTED RESULTS (records.py)
    ``precomputed_results_dir`` names a folder of ``<video id>.json`` records made by the same code version. A record is used only when its code version, its video file's
    size and modification time and its pose file's size and modification time are the ones in front of the step (records.lookup); otherwise it is ignored and the step
    computes. Unset, the feature is off.
"""
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

ALGORITHM_MULTI = "multi"
ALGORITHM_TRAY_CHAIN = "tray_chain"
ALGORITHMS = (ALGORITHM_TRAY_CHAIN, ALGORITHM_MULTI)
DEFAULT_ALGORITHM = ALGORITHM_TRAY_CHAIN

# The version the tray-chain segmenter stamps into a segments file, and the tool's declared segmenter version (pipeline.versions.code_stamped_versions reads it
# here, whatever a setting selects for one machine).
TRAY_CHAIN_VERSION = "3.0.0"
# Read only: the key the tray-chain segmenter's files carried while it ran on ordered re-runs alone. Never written any more (is_tray_chain_cut).
TRIAL_KEY = "segmenter_trial"
TRAY_CHAIN_LABEL_PREFIX = "tray_chain"

# The words a tray-chain run that placed no usable cut leaves as the video's routing reason (segmentation/core/batch.py). Such a video goes to the re-segmentation
# queue with no segments file of this segmenter, so these words are how a later reader (watcher/rerun_from_segmentation.py) tells that it already ran on the video.
TO_A_PERSON_PREFIX = "the segmenter left it to a person: "
PLACED_NO_CUT = "the segmenter placed no cut"

DEFAULT_TIME_LIMIT_S = 1800

N_PELLETS = 20          # presentations of a full tray (v3.apparatus.N_PELLETS)


class SegmenterUnavailable(RuntimeError):
    """The segmenter could not run (not: could not decide). See the module docstring."""


# ------------------------------------------------------------------------------------------------------------------------------ settings
def settings() -> dict:
    """The ``segmentation`` section of the settings (the person's, else the lab's); {} when there is none"""
    try:
        from mousereach.config import lab_setting
        s = lab_setting("segmentation", {})
    except Exception as e:
        logger.warning("segmentation settings could not be read (%s); the defaults apply", e)
        return {}
    return s if isinstance(s, dict) else {}


def selected_algorithm(cfg: Optional[dict] = None) -> str:
    """'tray_chain' (the default: the tool's segmenter) or 'multi' (the previous segmenter, only by an explicit choice), by the environment variable
    MOUSEREACH_SEGMENTER or the setting ``segmentation.algorithm``. An unknown value is a settings fault, said as one (SegmenterUnavailable), never guessed."""
    cfg = settings() if cfg is None else cfg
    name = str(os.environ.get("MOUSEREACH_SEGMENTER") or cfg.get("algorithm") or DEFAULT_ALGORITHM).strip().lower()
    if name not in ALGORITHMS:
        raise SegmenterUnavailable("the setting segmentation.algorithm is %r; it must be one of %s" % (name, ", ".join(ALGORITHMS)))
    return name


def declared_segmenter_version() -> str:
    """the tool's segmenter version: the tray-chain segmenter's, whatever a setting selects on one machine"""
    return TRAY_CHAIN_VERSION


def is_tray_chain_cut(doc) -> bool:
    """True when a segments file (its content) holds cuts the tray-chain segmenter made: its algorithm name says so, or it carries the key such files had while the
    segmenter ran on ordered re-runs only (TRIAL_KEY). A person's later boundaries are asked elsewhere (causal_review_io.cuts_taken_as_made)."""
    if not isinstance(doc, dict):
        return False
    if doc.get(TRIAL_KEY) is True:
        return True
    return str(doc.get("segmenter_algorithm") or "").startswith(TRAY_CHAIN_LABEL_PREFIX)


def segmenter_version(algorithm: Optional[str] = None) -> str:
    """the version the given (default: the selected) segmenter stamps into its segments files"""
    algorithm = algorithm or selected_algorithm()
    if algorithm == ALGORITHM_TRAY_CHAIN:
        return TRAY_CHAIN_VERSION
    from .segmenter_multi import SEGMENTER_VERSION
    return SEGMENTER_VERSION


def segmenter_algorithm_label(algorithm: Optional[str] = None) -> str:
    """the ``segmenter_algorithm`` string written into the segments file"""
    algorithm = algorithm or selected_algorithm()
    if algorithm == ALGORITHM_TRAY_CHAIN:
        from mousereach.segmentation.v3.result import ALGORITHM_VERSION
        return "%s_%s" % (TRAY_CHAIN_LABEL_PREFIX, ALGORITHM_VERSION)
    from .segmenter_multi import SEGMENTER_ALGORITHM
    return SEGMENTER_ALGORITHM


# ------------------------------------------------------------------------------------------------------------------------------ the run
@dataclass
class SegmenterRun:
    boundaries: List[int]
    diagnostics: object                 # segmenter_robust.SegmentationDiagnostics
    version: str
    algorithm: str
    extra_fields: Dict = field(default_factory=dict)
    to_a_person: List[str] = field(default_factory=list)
    short_tray: bool = False            # fewer presentations than a full tray
    source: str = "computed"            # 'computed', 'precomputed' or 'multi'

    @property
    def decided(self) -> bool:
        """True when the segmenter stands behind every cut and the tray is a full one"""
        return not self.to_a_person


def video_beside(dlc_path) -> Path:
    """the video file of a pose file: the pose's name up to 'DLC', plus .mp4, in the pose's folder"""
    p = Path(dlc_path)
    return p.with_name(p.name.split("DLC")[0] + ".mp4")


def uses_tray_chain(algorithm: Optional[str] = None) -> bool:
    """True when a cut asked for with this ``algorithm`` (None: the selected one) is made by the tray-chain segmenter, which reads the video. Never raises: a setting
    that cannot be read is answered by the step itself when it runs (SegmenterUnavailable)."""
    try:
        return (algorithm or selected_algorithm()) == ALGORITHM_TRAY_CHAIN
    except SegmenterUnavailable:
        return False


uses_trial = uses_tray_chain        # the earlier name, kept for callers outside this package


def run_segmenter(dlc_path, video_path=None, progress: Optional[Callable[[str], None]] = None, use_precomputed: bool = True,
                  algorithm: Optional[str] = None) -> SegmenterRun:
    """Cut one video. ``dlc_path`` is its pose file; ``video_path`` its mp4 (default: the one beside the pose; the tray-chain segmenter reads the video).
    ``algorithm`` names the segmenter (ALGORITHM_TRAY_CHAIN or ALGORITHM_MULTI); None is the selected one (selected_algorithm: the tray-chain segmenter unless the
    setting or the environment variable names the previous one). The one caller that names it is the segmentation step, for a video a person ordered re-run
    (batch.process_single).
    Raises SegmenterUnavailable when the segmenter could not run (module docstring)."""
    dlc_path = Path(dlc_path)
    cfg = settings()
    if algorithm is not None and algorithm not in ALGORITHMS:
        raise SegmenterUnavailable("the segmenter %r is not one of %s" % (algorithm, ", ".join(ALGORITHMS)))
    algorithm = algorithm or selected_algorithm(cfg)
    if algorithm == ALGORITHM_MULTI:
        from .segmenter_multi import segment_video_multi
        boundaries, diag = segment_video_multi(dlc_path)
        return SegmenterRun(boundaries=list(boundaries), diagnostics=diag, version=segmenter_version(algorithm), algorithm=segmenter_algorithm_label(algorithm),
                            source="multi")
    video_path = Path(video_path) if video_path else video_beside(dlc_path)
    for p, what in ((video_path, "video"), (dlc_path, "pose file")):
        if not p.is_file():
            raise SegmenterUnavailable("the %s is not there: %s" % (what, p))
    result, source = None, "computed"
    results_dir = cfg.get("precomputed_results_dir")
    if use_precomputed and results_dir:
        from . import records
        from mousereach.segmentation.v3.result import ALGORITHM_VERSION
        result, why = records.lookup(results_dir, video_path.stem, video_path, dlc_path, ALGORITHM_VERSION)
        if result is not None:
            source = "precomputed"
            logger.info("%s: using the precomputed segmentation (%s)", video_path.stem, results_dir)
        else:
            logger.info("%s: precomputed segmentation not used (%s); computing", video_path.stem, why)
    if result is None:
        result = compute(video_path, dlc_path, cfg=cfg, progress=progress)
    return build_run(result, dlc_path, source=source)


# ------------------------------------------------------------------------------------------------------------------------------ computing
def compute(video_path, pose_path, cfg: Optional[dict] = None, progress: Optional[Callable[[str], None]] = None):
    """the SegmentResult of the tray-chain segmenter for one video: from a worker process (the default), or in this process when the setting ``run_in_worker`` is false"""
    cfg = settings() if cfg is None else cfg
    if progress is None:
        # a run takes minutes: its stage lines go to the log, with the video's name, so the watcher's log and the by-hand run's window (which shows the
        # lines that name the video) are not silent while it works
        stem = Path(video_path).stem
        progress = lambda line: logger.info("%s: segmenter %s", stem, str(line).strip())  # noqa: E731
    if cfg.get("run_in_worker", True):
        return run_in_worker(video_path, pose_path, time_limit_s=float(cfg.get("worker_time_limit_s") or DEFAULT_TIME_LIMIT_S),
                             priority=str(cfg.get("worker_priority") or "idle"), progress=progress)
    return run_here(video_path, pose_path, priority=str(cfg.get("worker_priority") or "unchanged"), progress=progress)


def run_here(video_path, pose_path, priority="unchanged", progress=None):
    """segment_video in this process (the worker's own call; also the test seam)"""
    try:
        from mousereach.segmentation import v3
        return v3.segment_video(video_path, pose_path, config=v3.Config(priority=priority, log=progress))
    except SegmenterUnavailable:
        raise
    except BaseException as e:      # a stage that failed, a file that will not load, a library that will not import: the step did not run
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        raise SegmenterUnavailable("the tray-chain segmenter failed on %s: %s: %s" % (Path(video_path).name, type(e).__name__, str(e)[-1500:]))


def worker_command() -> List[str]:
    """the command that starts a worker (a test seam)"""
    return [sys.executable, "-m", "mousereach.segmentation.worker"]


def kill_tree(proc) -> None:
    """end a worker and everything it started"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception as e:
        logger.warning("could not end the segmenter worker %s with its children (%s)", getattr(proc, "pid", "?"), e)
    try:
        proc.kill()
    except Exception:
        pass


def _worker_env() -> dict:
    """the environment of a worker: this process's, with the math libraries' thread pools capped as the package caps them (mousereach/__init__.py: it sets these
    defaults on import, an explicit setting wins), so a worker started from any process is capped too"""
    env = dict(os.environ)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(var, "8")
    return env


def run_in_worker(video_path, pose_path, time_limit_s=DEFAULT_TIME_LIMIT_S, priority="idle", progress=None, poll_s=0.25):
    """Start the worker on one video, wait for it under the time limit, return its SegmentResult.

    The worker is told which process started it (``--parent-pid``) and ends itself when that process is gone. Its temporary folder is removed however the call ends.
    Raises SegmenterUnavailable when the worker could not be started, ran past the limit (it is ended, with its children), died, or left no result."""
    import shutil
    from . import records
    video_path, pose_path = Path(video_path), Path(pose_path)
    out_dir = Path(tempfile.mkdtemp(prefix="segworker_"))
    try:
        return _run_in_worker(video_path, pose_path, out_dir, time_limit_s, priority, progress, poll_s, records)
    finally:
        shutil.rmtree(str(out_dir), ignore_errors=True)


def _run_in_worker(video_path, pose_path, out_dir, time_limit_s, priority, progress, poll_s, records):
    result_path = out_dir / "result.json"
    cmd = worker_command() + [str(video_path), str(pose_path), str(result_path), "--priority", priority, "--parent-pid", str(os.getpid())]
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=_worker_env(), **kw)
    except OSError as e:
        raise SegmenterUnavailable("the segmenter worker could not be started (%s)" % e)
    tail = deque(maxlen=40)

    def _pump():
        try:
            for line in proc.stdout:
                line = line.rstrip()
                tail.append(line)
                if progress:
                    try:
                        progress(line)
                    except Exception:
                        pass
        except Exception:
            pass

    th = threading.Thread(target=_pump, daemon=True)
    th.start()
    timed_out = False
    try:
        while proc.poll() is None:
            if time.time() - t0 > time_limit_s:
                timed_out = True
                kill_tree(proc)
                break
            time.sleep(poll_s)
        try:
            proc.wait(timeout=60)
        except Exception:
            kill_tree(proc)
    except BaseException:
        kill_tree(proc)         # this call is being ended (a stop, an interrupt): the worker is not left to finish alone
        raise
    th.join(timeout=5)
    seconds = time.time() - t0
    said = "\n".join(tail)
    if timed_out:
        raise SegmenterUnavailable("the segmenter worker ran past its time limit (%d s) on %s and was ended; its last words: %s" % (time_limit_s, video_path.name, said[-600:]))
    if proc.returncode != 0 or not result_path.is_file():
        raise SegmenterUnavailable("the segmenter worker ended with code %s and no result on %s: %s" % (proc.returncode, video_path.name, said[-1200:]))
    try:
        rec = records.read_record(result_path)
        res = records.record_to_result(rec)
    except Exception as e:
        raise SegmenterUnavailable("the segmenter worker's result could not be read (%s)" % e)
    if res.video_id != video_path.stem:
        raise SegmenterUnavailable("the segmenter worker answered for %r, not %r" % (res.video_id, video_path.stem))
    res.seconds = {"total": round(seconds, 1)}
    return res


# ------------------------------------------------------------------------------------------------------------------------------ from a result to cuts
def judge(result):
    """``(cuts, placed, reasons, short)`` for a SegmentResult.

    cuts     every cut the segmenter placed, decided or not, as strictly increasing frames (one cut per frame; where a decided and an undecided one sit on one frame the
             decided one speaks for it)
    placed   the Boundary behind each cut
    reasons  one sentence per thing left to a person (empty when the segmenter stands behind a full tray)
    short    True when the tray had fewer presentations than a full tray"""
    by_frame = {}
    for b in result.boundaries:
        cur = by_frame.get(b.frame)
        if cur is None or (b.decided and not cur.decided):
            by_frame[b.frame] = b
    placed = [by_frame[f] for f in sorted(by_frame)]
    cuts = [b.frame for b in placed]
    reasons = []
    for i, b in enumerate(placed, 1):
        if not b.decided:
            reasons.append("boundary %d (frame %d) is left to a person: %s" % (i, b.frame, b.reason.replace("left to a person: ", "")))
    last_decided = max((p.number for p in result.pellets if p.decided), default=0)
    short = bool(result.fewer_presentations)
    undecided = [p for p in result.pellets if not p.decided and not (short and p.number > last_decided)]
    if undecided:
        reasons.append("pellet(s) %s not decided (%s)" % (", ".join(str(p.number) for p in undecided),
                                                         (undecided[0].reason or "").replace("left to a person: ", "") or "no reason recorded"))
    if short:
        reasons.append("the tray shows only %d pellet presentation(s), fewer than a full tray of %d" % (last_decided, N_PELLETS))
    if not reasons:
        full = (len(placed) == N_PELLETS + 1 and result.n_decided_pellets == N_PELLETS and result.closing_boundary is not None
                and [b.index for b in placed] == list(range(N_PELLETS + 1)))
        if not full:
            reasons.append("the cuts do not make a full tray of %d stretches (%d cut(s), %d pellet(s) decided)" % (N_PELLETS, len(placed), result.n_decided_pellets))
    return cuts, placed, reasons, short


def pose_quality(dlc_path) -> dict:
    """the pose-file facts the segments file records beside the cuts (the first phase of the multi-proposer segmenter: reference stability, coverage of the scoring-area corners)"""
    from .segmenter_robust import load_dlc, assess_reference_quality, assess_sa_quality
    df = load_dlc(Path(dlc_path))
    box_center, boxl_std, boxr_std, quality = assess_reference_quality(df)
    cov = assess_sa_quality(df)
    return {"total_frames": int(len(df)), "box_center": float(box_center) if box_center is not None else 0.0,
            "boxl_std": float(boxl_std) if boxl_std != float("inf") else 0.0, "boxr_std": float(boxr_std) if boxr_std != float("inf") else 0.0,
            "reference_quality": quality, "coverage": {k: float(v) for k, v in cov.items()}}


def build_run(result, dlc_path, source="computed") -> SegmenterRun:
    """The SegmenterRun for a SegmentResult of the tray-chain segmenter; its segments file names it by version and algorithm (is_tray_chain_cut)."""
    import numpy as np
    from .segmenter_robust import SegmentationDiagnostics, detect_anomalies
    cuts, placed, reasons, short = judge(result)
    try:
        q = pose_quality(dlc_path)
    except Exception as e:
        raise SegmenterUnavailable("the pose file could not be read: %s" % e)
    fps = 60.0
    n_dec = sum(1 for b in placed if b.decided)
    methods = [("tray_chain:%s" % (b.rule or "?")) if b.decided else "tray_chain:left_to_a_person" for b in placed]
    confs = [1.0 if b.decided else 0.0 for b in placed]
    iv = np.diff(cuts) if len(cuts) >= 2 else np.array([])
    mean = float(np.mean(iv)) if len(iv) else 0.0
    std = float(np.std(iv)) if len(iv) else 0.0
    cv = float(std / mean) if mean else 0.0
    anomalies = detect_anomalies(cuts, fps) if len(cuts) >= 2 else []
    diag = SegmentationDiagnostics(
        video_name=Path(dlc_path).stem, total_frames=q["total_frames"], fps=fps, box_center=q["box_center"], boxl_std=q["boxl_std"], boxr_std=q["boxr_std"],
        reference_quality=q["reference_quality"], sabl_coverage=q["coverage"].get("SABL", 0.0), sabr_coverage=q["coverage"].get("SABR", 0.0),
        satl_coverage=q["coverage"].get("SATL", 0.0), satr_coverage=q["coverage"].get("SATR", 0.0), n_primary_candidates=n_dec, n_secondary_candidates=0,
        n_fallback_candidates=len(placed) - n_dec, boundaries=list(cuts), boundary_methods=methods, boundary_confidences=confs, anomalies=anomalies,
        interval_mean=mean, interval_std=std, interval_cv=cv, candidates=[], needs_human=list(reasons))
    decisions = [{"index": i, "frame": b.frame, "decided": bool(b.decided), "pellet": b.pellet, "rule": b.rule, "reason": b.reason, "chain_index": b.index}
                 for i, b in enumerate(placed)]
    flags = {str(i): {"issues": [b.reason[:50]], "needs_check": True} for i, b in enumerate(placed) if not b.decided}
    last_decided = max((p.number for p in result.pellets if p.decided), default=0)
    detail = {"chain_version": result.version, "n_decided_pellets": int(result.n_decided_pellets), "fewer_presentations": bool(short),
              "pellets_presented": int(last_decided) if short else None, "source": source,
              "unplaced_pellets": [{"pellet": p.number, "reason": p.reason} for p in result.pellets if not p.decided and not (short and p.number > last_decided)]}
    extra = {"boundary_decisions": decisions, "segmenter_detail": detail}
    if flags:
        extra["boundary_flags"] = flags
    return SegmenterRun(boundaries=cuts, diagnostics=diag, version=TRAY_CHAIN_VERSION, algorithm=segmenter_algorithm_label(ALGORITHM_TRAY_CHAIN), extra_fields=extra,
                        to_a_person=reasons, short_tray=short, source=source)


def save_run(run: SegmenterRun, output_path, previous_from=None, answers_by_frames=False) -> None:
    """write the segments file of a run (segmenter_robust.save_segmentation: the file keeps its schema, plus the keys of run.extra_fields)"""
    from .segmenter_robust import save_segmentation
    save_segmentation(run.boundaries, run.diagnostics, Path(output_path), segmenter_version=run.version, segmenter_algorithm=run.algorithm, previous_from=previous_from,
                      extra_fields=run.extra_fields or None, answers_by_frames=answers_by_frames)


def describe_to_a_person(run: SegmenterRun) -> str:
    """the sentence that says why the whole video goes to a person (it becomes the routing reason a person reads)"""
    return TO_A_PERSON_PREFIX + "; ".join(run.to_a_person)

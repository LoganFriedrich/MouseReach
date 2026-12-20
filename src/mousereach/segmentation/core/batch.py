"""
batch.py - Batch segmentation logic with validation status

Architecture (v2.3+):
    - All files stay in single Processing/ folder
    - validation_status stored in JSON metadata
    - No folder-based triage (status determines review queue)

Validation statuses:
    - "auto_approved" - High confidence, 21 boundaries, low CV
    - "needs_review" - Needs human verification
    - "validated" - Human reviewed and approved
"""

from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import json
import shutil

from . import engine
from mousereach.config import is_outcome_free_tray

# Said by process_single in its result ('error_kind') so the step that called it can
# tell a step that broke from a video that is left to a person (see below).
ERROR_INFRASTRUCTURE = "infrastructure"
ERROR_TO_A_PERSON = "to_a_person"

# A person-started re-run from the segmentation step leaves this file beside the
# video's other files (watcher/rerun_from_segmentation.py). While it is there the
# video is cut by the tray-chain segmenter (the tool's segmenter and the default of
# every run, engine.selected_algorithm; the marker names it even where a setting
# selects the previous segmenter) and the earlier answers of a person follow their
# frames onto the new cuts.
#
# THE MARKER STAYS WITH THE VIDEO UNTIL ITS RUN HAS ENDED. The step does not take it
# away when its cuts are written: it writes into it (RERUN_CUTS_WRITTEN_KEY) that
# they are, and goes on. A later pass of the step in the same run -- the retry of a
# step after it that broke, a restart of the watcher, a restored hold -- finds the
# tray-chain segmenter's cuts (engine.is_tray_chain_cut) at or above the segmenter's
# number and keeps them like any acceptable existing segmentation (_kept_trial_cuts),
# so the run's own cuts are not made twice and the previous segmenter never cuts over
# them. The marker is removed where the run ends: filed (archive.core),
# back in a review queue, the re-segmentation queue included
# (review_routing.move_video_bundle), or when a person's cuts are found or the video
# is a tray that is not cut. It is never carried out of Processing with the video's
# files (pipeline/fsutil.py: RUN_MARKER_SUFFIXES). A marker with no cuts written is a
# person's NEW order for the video: it is cut again.
from mousereach.pipeline.fsutil import RERUN_MARKER_SUFFIX          # "_rerun_from_segmentation.json"
RERUN_CUTS_WRITTEN_KEY = "trial_cuts_written_at"


def find_dlc_files(input_dir: Path) -> List[Path]:
    """Find all DLC .h5 files in directory"""
    return list(input_dir.glob("*DLC*.h5"))


def add_validation_status(json_path: Path, status: str):
    """Add or update validation_status in a segment JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    data['validation_status'] = status
    data['validation_timestamp'] = datetime.now().isoformat()

    # This rewrites a JSON a reviewer may have open; absorb a brief hold
    # (a stage write died on exactly that). A persistent hold
    # still raises.
    from mousereach.pipeline.fsutil import dump_json_with_retry
    dump_json_with_retry(json_path, data, indent=2)


def get_associated_files(dlc_path: Path, video_id: str) -> List[Path]:
    """Get ALL files associated with a video (everything with video_id prefix)."""
    from mousereach.pipeline.fsutil import files_of_video
    return files_of_video(dlc_path.parent, video_id)


def move_to_folder(files: List[Path], dest_folder: Path, verbose: bool = True):
    """Move files to destination folder."""
    dest_folder.mkdir(parents=True, exist_ok=True)

    for f in files:
        dest = dest_folder / f.name
        if f.exists() and f != dest:
            shutil.move(str(f), str(dest))


# What a whole-video span records as its method, in place of the segmenter's.
WHOLE_VIDEO_ALGORITHM = "whole_video_outcome_free_tray"


def write_whole_video_span(dlc_path: Path, video_id: str, output_path: Path) -> Dict:
    """Write the segmentation of an Easy or Flat tray video: one span, the
    whole video (a single boundary at frame 0). See process_single for why.

    Carries the tool's segmenter version, so the version check does not
    count the video as needing segmentation again; ``segmenter_algorithm``
    and ``boundary_source`` say how the span was made.
    """
    import pandas as pd
    try:
        total_frames = int(len(pd.read_hdf(dlc_path)))
    except Exception as e:
        return {'video_name': video_id, 'status': 'failed',
                'error': f"could not read the pose file: {e}",
                'dlc_path': dlc_path, 'success': False}
    data = {
        'segmenter_version': engine.declared_segmenter_version(),
        'segmenter_algorithm': WHOLE_VIDEO_ALGORITHM,
        'boundary_source': 'outcome_free_tray',
        'segmented_at': datetime.now().isoformat(),
        'video_name': video_id,
        'total_frames': total_frames,
        'fps': 60.0,
        'boundaries': [0],
        'needs_human': [],
        'candidates': [],
        'note': ("Easy/Flat tray: not segmented. Pellets are presented, but which "
                 "pellet a reach went to does not matter for these trays, so the "
                 "whole video is one span."),
    }
    tmp = output_path.with_name(output_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(output_path)
    return {'video_name': video_id, 'status': 'good', 'n_boundaries': 1,
            'interval_cv': 0.0, 'anomalies': [], 'output_file': str(output_path),
            'dlc_path': dlc_path, 'success': True, 'whole_video_span': True}


def _ground_truth_cuts(output_path: Path, video_id: str) -> Optional[Dict]:
    """Write the cuts a person determined in the video's ground-truth file
    over ``output_path`` when they are due, and return this step's result for
    them (None when nothing was written).

    WHY: what a person said is the correct
    result for every step after it. A ground-truth file whose cuts are all
    determined is a person's segmentation, so it is applied exactly as the
    segmentation fixer's cuts are (review/hand_cuts.apply_ground_truth_cuts:
    marked ``boundary_source: "human"``, outputs of the old cuts archived and
    removed, earlier answers placed by their frames or asked again). Reach
    detection, outcomes, reach assignment and kinematics then run on them.
    A failure to apply them is logged and the step goes on with the cuts it
    has -- the same result as before this rule, never a lost video."""
    try:
        from mousereach.review.hand_cuts import apply_ground_truth_cuts
        note = apply_ground_truth_cuts(output_path, video_id)
    except Exception as e:
        print(f"[segmentation] {video_id}: ground-truth cuts could not be applied ({e}); "
              f"keeping the cuts in {output_path.name}")
        return None
    if not note:
        return None
    print(f"[segmentation] {note}")
    try:
        n = len(json.loads(output_path.read_text(encoding="utf-8")).get("boundaries") or [])
    except Exception:
        n = 0
    return {'video_name': video_id, 'status': 'good', 'n_boundaries': n,
            'interval_cv': 0.0, 'anomalies': [], 'output_file': str(output_path),
            'success': True, 'preserved_human_boundaries': True,
            'applied_ground_truth_cuts': True}


def _rerun_marker(output_dir: Path, video_id: str) -> Path:
    return Path(output_dir) / f"{video_id}{RERUN_MARKER_SUFFIX}"


def algorithm_for(output_dir: Path, video_id: str) -> Optional[str]:
    """The segmenter this video is cut with when the step asks for it: the tray-chain segmenter by name for a video a person ordered re-run from segmentation (its
    marker file is beside the video), else None, which is the selected one (the tray-chain segmenter too, unless a setting or the environment variable names the
    previous one: engine.selected_algorithm)."""
    return engine.ALGORITHM_TRAY_CHAIN if _rerun_marker(output_dir, video_id).is_file() else None


def _declared_versions() -> dict:
    """The lab's declared versions (pipeline_versions.json) as the watcher reads them, or {} when none can be read (the tool's own default floor then applies)."""
    try:
        from mousereach.config import Paths
        from mousereach.pipeline.versions import get_current_versions
        return (get_current_versions(Paths.NAS_ROOT) if Paths.NAS_ROOT else {}) or {}
    except Exception:
        return {}


def _marker_says_cuts_written(marker: Path) -> bool:
    """True when the re-run marker records that the cuts of this run are written (``RERUN_CUTS_WRITTEN_KEY``)."""
    try:
        doc = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(doc, dict) and bool(doc.get(RERUN_CUTS_WRITTEN_KEY))


def _note_cuts_written(marker: Path) -> None:
    """Write into the marker that this run's cuts are written. Never raises: when it cannot be written the next pass cuts again (the marker is still there), with
    the same segmenter."""
    try:
        try:
            doc = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
        if not isinstance(doc, dict):
            doc = {}
        doc[RERUN_CUTS_WRITTEN_KEY] = datetime.now().isoformat(timespec="seconds")
        from mousereach.pipeline.fsutil import write_json_atomic
        write_json_atomic(marker, doc, indent=2)
    except Exception as e:
        print(f"[segmentation] could not note in {marker.name} that the cuts are written ({e}); a later pass cuts the video again")


def _kept_trial_cuts(existing: Optional[dict], marker: Path, trial_run: bool = False) -> bool:
    """True when the segments file already holds the tray-chain segmenter's cuts and they are kept as they are: the file is that segmenter's
    (engine.is_tray_chain_cut), its version is at least the segmenter's number (pipeline.versions.version_acceptable, the rule every other existing output meets), and

      * the video carries the re-run marker and the marker says its cuts are written: any later pass of the run -- a retry, a restart, a restored hold -- keeps them
        (a marker that does not say so is a person's NEW order and the video is cut again), or
      * the video carries no marker and the tray-chain segmenter is not the segmenter of this run (``trial_run`` False: a setting names the previous one): the
        previous segmenter never cuts over them. On an ordinary run (the tray-chain segmenter, the default) a video with no marker is cut whenever the step is
        asked to run, as a step always was."""
    if not engine.is_tray_chain_cut(existing):
        return False
    if marker.is_file():
        if not _marker_says_cuts_written(marker):
            return False
    elif trial_run:
        return False
    from mousereach.pipeline.versions import version_acceptable
    return version_acceptable(_declared_versions(), 'segmenter', existing.get('segmenter_version'))


def _run_from_file(existing: dict):
    """What the tray-chain segmenter's run was, as the segments file it wrote records it (so a kept cut gives the verdict the first pass gave): the cuts, the interval statistics and
    the reasons it left something to a person (``needs_human``)."""
    from types import SimpleNamespace
    diag = SimpleNamespace(interval_cv=float((existing.get('intervals') or {}).get('cv') or 0.0), anomalies=list(existing.get('anomalies') or []))
    return SimpleNamespace(boundaries=[int(b) for b in existing.get('boundaries') or []], diagnostics=diag,
                           to_a_person=[str(x) for x in existing.get('needs_human') or []], source='kept')


def process_single(dlc_path: Path, output_dir: Optional[Path] = None,
                   previous_cuts: Optional[Path] = None,
                   video_path: Optional[Path] = None) -> Dict:
    """
    Process a single DLC file.

    THE SEGMENTER is the one segmentation.core.engine.run_segmenter runs: the
    tray-chain segmenter (3.0.0), the tool's segmenter, for every video; the
    previous one (multi, 2.2.4) only where a setting or the environment variable
    names it and the video carries no marker of a person-ordered re-run
    (``algorithm_for``).
    ``video_path`` is the video the segmenter reads (default: the mp4 beside the pose).
    Cuts of an ordered re-run already in the segments file are kept on a later pass of that run (``_kept_trial_cuts``); the re-run marker stays until the run has ended
    (``RERUN_MARKER_SUFFIX``).
    The segmenter has three outcomes, told apart by what happened, not by error text
    (the previous segmenter has the first and, as it always had, a failure):

      * it decided every cut of a full tray: the segments file is written and
        the result says success;
      * it left a boundary to a person, or found fewer presentations than a full
        tray: the segments file is still written -- the boundaries it placed,
        each marked decided or not (``boundary_decisions``) -- and the result
        says ``success: False, error_kind: "to_a_person"``. The caller sends the
        WHOLE video to the re-segmentation queue with that file in its bundle; the
        fix-segmentation tool shows the placed boundaries as proposals and the
        doubtful ones marked (review/resegmented.boundary_marks);
      * it could not run (video or pose unreadable, a fitted file or library
        missing, the worker killed or out of time): nothing is written and the
        result says ``success: False, error_kind: "infrastructure"``. That is a
        fact about the machine, not about the video: the caller marks the step
        failed and the watcher's retry runs it again; it never reaches a queue.

    previous_cuts: the video's earlier segments file when it is not the
    one at the output path (bring-current segments into an empty work folder
    and passes the filed copy). New cuts that differ from the earlier ones
    are recorded as a re-cut (save_segmentation), after which the answers a
    person gave follow their frames, or their pellets are asked again.

    Returns dict with video_name, status, and diagnostics.
    """
    if output_dir is None:
        output_dir = dlc_path.parent
    
    # Extract video ID
    video_id = dlc_path.stem.split("DLC")[0]
    output_path = output_dir / f"{video_id}_segments.json"
    marker = _rerun_marker(output_dir, video_id)
    # Asked once, before anything can take the marker away: is the tray-chain segmenter the segmenter of this run? (It is, unless a setting names the previous one.)
    algorithm = algorithm_for(output_dir, video_id)
    trial_run = engine.uses_tray_chain(algorithm)

    def _consume_marker():
        try:
            marker.unlink()
        except OSError:
            pass

    # Easy and Flat trays are not segmented (pellets are presented on them,
    # but which pellet a reach went to does not matter). The whole video is
    # ONE span: a single
    # boundary at frame 0, which every reach detector reads as one segment
    # running to the end of the video -- so reaches are found across the whole
    # session, and the ruler is one estimate over the whole video. Running the
    # segmenter on them cut pellet windows nobody uses and, when it failed,
    # held the session for a person. Checked before the human-boundary rule
    # below: a hand-set cut on one of these is no more used than a machine one.
    if is_outcome_free_tray(video_id):
        _consume_marker()
        return write_whole_video_span(dlc_path, video_id, output_path)

    # A human-corrected segmentation is a fact about the video, not a stale
    # algo output. The fix-segmentation tool (deep review) writes
    # boundary_source: "human" when a person set the cuts by hand, and a person
    # who confirms the cuts as they stand writes cuts_confirmed; re-running
    # the segmenter over either would throw the person's word away and regenerate
    # the very boundaries the human just fixed. Boundaries are frame indices, so
    # they stay valid across pose-model changes too -- preserve unconditionally.
    #
    # A segments file that exists but cannot be read is NOT a reason to cut again:
    # what the file holds cannot be told, and it may be a person's cuts. That is a
    # broken step (the share, a lock, a damaged file), not a fact about the video:
    # the result says infrastructure, the step fails and is retried, and the file
    # is left as it is. (Only where a setting names the previous segmenter is the
    # video cut again over it, as that segmenter always did.)
    existing = None
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                raise ValueError("the file does not hold a segmentation")
        except Exception as e:
            existing = None
            if trial_run:
                return {
                    'video_name': video_id,
                    'status': 'failed',
                    'error': ("the segments file %s exists but cannot be read (%s); it is left as it is and the "
                              "video is not cut again over it" % (output_path.name, e)),
                    'error_kind': ERROR_INFRASTRUCTURE,
                    'output_file': str(output_path),
                    'dlc_path': dlc_path,
                    'success': False,
                }
    if existing is not None:
        from mousereach.review.causal_review_io import cuts_taken_as_made
        if cuts_taken_as_made(existing):
            _consume_marker()       # a person's cuts are final: nothing is re-cut
            # A person's cuts are kept -- unless the video's ground truth
            # holds newer cuts a person determined (_ground_truth_cuts).
            applied = _ground_truth_cuts(output_path, video_id)
            if applied:
                return dict(applied, dlc_path=dlc_path)
            return {
                'video_name': video_id,
                'status': 'good',
                'n_boundaries': len(existing.get('boundaries', [])),
                'interval_cv': 0.0,
                'anomalies': [],
                'output_file': str(output_path),
                'dlc_path': dlc_path,
                'success': True,
                'preserved_human_boundaries': True,
            }

    try:
        if _kept_trial_cuts(existing, marker, trial_run):
            # This run's cuts are written already: kept as they are, whatever
            # sent the step here again (see RERUN_MARKER_SUFFIX). The result is the
            # one the first pass gave (cuts left to a person go to a person again).
            run = _run_from_file(existing)
            boundaries, diag = run.boundaries, run.diagnostics
        else:
            run = engine.run_segmenter(dlc_path, video_path, algorithm=algorithm)
            boundaries, diag = run.boundaries, run.diagnostics
            if len(boundaries) < 2 and run.source != 'multi':
                # Nothing placed that could be shown as a proposal: no segments file;
                # the video is cut by hand from the start (the fixer lists a bundle
                # with no segments file), with the reasons in the routing record.
                applied = _ground_truth_cuts(output_path, video_id)
                if applied:
                    _consume_marker()
                    return dict(applied, dlc_path=dlc_path)
                return {
                    'video_name': video_id, 'status': 'failed',
                    'error': engine.describe_to_a_person(run) if run.to_a_person else engine.PLACED_NO_CUT,
                    'error_kind': ERROR_TO_A_PERSON, 'to_a_person': list(run.to_a_person),
                    'dlc_path': dlc_path, 'success': False,
                }
            engine.save_run(run, output_path,
                            previous_from=(previous_cuts if previous_cuts and not output_path.exists() else None),
                            answers_by_frames=marker.is_file())
            if marker.is_file():
                _note_cuts_written(marker)    # kept: the run is not over (RERUN_MARKER_SUFFIX says where it is taken away)

        # A person's cuts from the ground-truth tool replace the segmenter's
        # (_ground_truth_cuts says why). Done after the segmenter has written
        # its file, so the file keeps the segmenter's diagnostics and the
        # replaced cuts are recorded as the ones the person's replaced.
        applied = _ground_truth_cuts(output_path, video_id)
        if applied:
            _consume_marker()           # a person's cuts are final: nothing is re-cut
            return dict(applied, dlc_path=dlc_path)

        if run.to_a_person:
            # The segmenter did not decide this video (engine.SegmenterRun.
            # to_a_person): a question about the video, so it goes to a person,
            # whole, with the boundaries it placed in its bundle.
            return {
                'video_name': video_id,
                'status': 'failed',
                'error': engine.describe_to_a_person(run),
                'error_kind': ERROR_TO_A_PERSON,
                'to_a_person': list(run.to_a_person),
                'n_boundaries': len(boundaries),
                'interval_cv': diag.interval_cv,
                'anomalies': diag.anomalies,
                'output_file': str(output_path),
                'dlc_path': dlc_path,
                'success': False,
            }

        # Categorize based on what actually matters:
        # - Did we find a full tray (21 boundaries)?
        # - Are the intervals reasonably consistent?
        has_21 = len(boundaries) == engine.N_PELLETS + 1
        reasonable_cv = diag.interval_cv < 0.3  # ~500 frame variance OK
        
        if has_21 and reasonable_cv:
            status = "good"
        elif has_21:
            # Got 21 but high CV means timing is off somewhere
            status = "warning"
        else:
            # Wrong number of boundaries - needs human review
            status = "failed"
        
        return {
            'video_name': video_id,
            'status': status,
            'n_boundaries': len(boundaries),
            'interval_cv': diag.interval_cv,
            'anomalies': diag.anomalies,
            'output_file': str(output_path),
            'dlc_path': dlc_path,
            'success': True
        }
        
    except Exception as e:
        # The segmenter could not cut this video; a person's cuts from the
        # ground-truth tool still can (they need no pose-derived cut search).
        applied = _ground_truth_cuts(output_path, video_id)
        if applied:
            _consume_marker()           # a person's cuts are final: nothing is re-cut
            return dict(applied, dlc_path=dlc_path)
        # An exception here is a step that broke, not a decision about the
        # video: engine.SegmenterUnavailable says so for the segmenter, and, on a
        # run of the tray-chain segmenter, an error reading or writing a file is the same kind
        # of fact. Either way the video stays where the pipeline picks it up
        # again (the caller marks the step failed; the watcher retries it). On a
        # run where a setting names the previous segmenter, an error of it or of writing its cuts
        # says nothing of the kind, as on master, and the caller decides on the
        # facts it always did (segmentation_could_not_run).
        out = {
            'video_name': video_id,
            'status': 'failed',
            'error': str(e),
            'dlc_path': dlc_path,
            'success': False
        }
        if isinstance(e, engine.SegmenterUnavailable) or (trial_run and isinstance(e, OSError)):
            out['error_kind'] = ERROR_INFRASTRUCTURE
        return out


def process_batch(
    input_dir: Path,
    output_dir: Optional[Path] = None,
    auto_triage: bool = True,
    verbose: bool = True
) -> Dict:
    """
    Process all DLC files in a directory.

    New architecture (v2.3+):
        - All files go to Processing/ folder (single folder)
        - validation_status set in JSON metadata
        - No folder-based triage

    Args:
        input_dir: Directory containing DLC files
        output_dir: Output directory (default: Processing/ under PROCESSING_ROOT)
        auto_triage: Set validation_status based on confidence (default: True)
        verbose: Print progress

    Returns:
        Summary dict with counts and per-video results.
    """
    from mousereach.config import Paths

    input_dir = Path(input_dir)

    # Default output is Processing folder
    if output_dir is None:
        output_dir = Paths.PROCESSING
    else:
        output_dir = Path(output_dir)

    # Ensure Processing folder exists
    output_dir.mkdir(parents=True, exist_ok=True)

    dlc_files = find_dlc_files(input_dir)

    if not dlc_files:
        if verbose:
            print(f"No DLC .h5 files found in {input_dir}")
        return {'total': 0, 'good': 0, 'warning': 0, 'failed': 0, 'videos': []}

    if verbose:
        print(f"Segmenter version: {engine.segmenter_version()}")
        print(f"Output: {output_dir}")
        print("-" * 60)

    results = {
        'total': len(dlc_files),
        'good': 0,
        'warning': 0,
        'failed': 0,
        'videos': [],
        'processed_at': datetime.now().isoformat()
    }

    for i, dlc_file in enumerate(sorted(dlc_files), 1):
        if verbose:
            print(f"[{i}/{len(dlc_files)}] {dlc_file.name}...", end=" ")

        video_result = process_single(dlc_file, output_dir)
        results[video_result['status']] += 1
        results['videos'].append(video_result)

        if verbose:
            status = video_result['status'].upper()
            if 'error' in video_result:
                print(f"FAILED: {video_result['error']}")
            else:
                print(f"{status} (n={video_result['n_boundaries']}, CV={video_result['interval_cv']:.4f})")

        # Set validation_status in JSON
        if auto_triage and video_result.get('success'):
            json_path = Path(video_result['output_file'])
            video_id = video_result['video_name']

            if video_result['status'] == 'good':
                add_validation_status(json_path, 'auto_approved')
            else:
                add_validation_status(json_path, 'needs_review')

            # Move all associated files to Processing folder (if not already there)
            if input_dir != output_dir:
                files = get_associated_files(dlc_file, video_id)
                move_to_folder(files, output_dir, verbose=False)

        # Update pipeline index
        try:
            from mousereach.index import PipelineIndex
            index = PipelineIndex()
            index.load()
            index.record_file_created(
                Path(video_result['output_file']),
                metadata={
                    "seg_validation": "auto_approved" if video_result['status'] == 'good' else "needs_review",
                    "seg_boundaries": video_result.get('n_boundaries', 0),
                    "seg_confidence": video_result.get('interval_cv', 1.0),
                }
            )
            index.save()
        except Exception:
            pass  # Silent fail - index will catch up on rebuild

    if verbose:
        print("-" * 60)
        print(f"Good: {results['good']}, Warning: {results['warning']}, Failed: {results['failed']}")

        if auto_triage:
            print()
            auto_approved = results['good']
            needs_review = results['warning'] + results['failed']
            print(f"All files output to: {output_dir}")
            print()
            if auto_approved > 0:
                print(f"  {auto_approved} auto-approved (validation_status: auto_approved)")
            if needs_review > 0:
                print(f"  {needs_review} need review (validation_status: needs_review)")
                print()
                print("Next step: review the flagged videos")
                print("  Review Queues tab of the launcher (mousereach), or mousereach-review-tool")
                print("  mousereach-segment-review    # per-step sign-off when running by hand")

    return results

"""
Feature extraction for reaches linked to pellet outcomes.

Extracts kinematic and behavioral features from DLC tracking data
for reaches (Step 4) that have been linked to pellet outcomes (Step 3).
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd

from mousereach.pipeline.manifest import NOT_RESOLVED
from mousereach.kinematics.core.anchored_path import (
    AnchoredPath, anchored_hand_path, fill_repeated_frames, tracked_steps)
from mousereach.kinematics.core.frame_rate import resolve_frame_rate
from mousereach.kinematics.core.legacy_swipe import legacy_swipe_measures
# The pipeline's one frame convention (first and last frame both included) and
# the two readers that apply it: a reaches-file segment and a reach's length.
from mousereach.review.causal_review_io import (frames_in, reach_duration_frames,
                                                reach_file_segment_span)


@dataclass
class ReachFeatures:
    """Features extracted for a single reach."""

    # Identifiers
    reach_id: int
    reach_num: int  # Within segment (1-indexed)
    segment_num: int

    # Outcome linkage (from Step 3)
    outcome: Optional[str] = None
    causal_reach: bool = False  # Was this the reach that caused the outcome?
    interaction_frame: Optional[int] = None
    distance_to_interaction: Optional[int] = None  # Frames between apex and interaction

    # Contextual flags
    is_first_reach: bool = False  # First reach in segment
    is_last_reach: bool = False  # Last reach in segment
    n_reaches_in_segment: int = 0  # Total reaches in this segment

    # Temporal features (from Step 4 - reach detection)
    start_frame: int = 0
    apex_frame: Optional[int] = None
    end_frame: int = 0
    duration_frames: int = 0

    # Extent features (from Step 4 - reach detection)
    # Kept for backward compatibility; superseded by per-paw extension_past_nose in `extended`.
    max_extent_pixels: Optional[float] = None
    max_extent_ruler: Optional[float] = None  # Normalized to 9mm ruler
    max_extent_mm: Optional[float] = None  # Physical units

    # Velocity features (computed from DLC)
    # Kept for backward compatibility; superseded by per-paw mean/peak/apex_speed in `extended`.
    velocity_at_apex_px_per_frame: Optional[float] = None
    velocity_at_apex_mm_per_sec: Optional[float] = None  # x the video's own frame rate (frame_rate.py)
    peak_velocity_px_per_frame: Optional[float] = None
    mean_velocity_px_per_frame: Optional[float] = None

    # Trajectory features
    # Kept for backward compatibility; superseded by per-paw path_directness / motion_smoothness.
    trajectory_straightness: Optional[float] = None
    trajectory_smoothness: Optional[float] = None

    # Hand orientation features (kept)
    hand_angle_at_apex_deg: Optional[float] = None
    hand_rotation_total_deg: Optional[float] = None

    # Grasp aperture features (deprecated; superseded by paw_width_proxy_* in `extended`)
    grasp_aperture_max_mm: Optional[float] = None
    grasp_aperture_at_contact_mm: Optional[float] = None

    # Body/posture during reach
    head_width_at_apex_mm: Optional[float] = None
    nose_to_slit_at_apex_mm: Optional[float] = None
    head_angle_at_apex_deg: Optional[float] = None
    head_angle_change_deg: Optional[float] = None

    # Spatial context (deprecated; lateral_deviation now per-paw in `extended`)
    apex_distance_to_pellet_mm: Optional[float] = None
    lateral_deviation_mm: Optional[float] = None

    # Confidence/quality metrics
    # Kept; per-paw visibility profile in `extended` carries the richer signal.
    mean_likelihood: Optional[float] = None
    frames_low_confidence: int = 0
    tracking_quality_score: Optional[float] = None

    # Flags
    flagged_for_review: bool = False
    flag_reason: Optional[str] = None

    # Review provenance -- distinguishes a human-corrected reach from raw algo.
    outcome_source: Optional[str] = None        # 'human_review'/'ground_truth' when a human resolved this segment; 'checkers' when the blind AI checkers did (mousereach/checker_answers); else 'algo'
    reach_source: Optional[str] = None          # 'ground_truth' when this reach's boundaries came from GT, else 'algo'
    reviewed_by: Optional[str] = None           # reviewer username (when human_review)
    algo_outcome: Optional[str] = None          # the algo's original outcome, preserved on override
    algo_causal_reach_id: Optional[int] = None  # the algo's original causal reach id, preserved on override
    # Who named this segment's causal reach: 'ground_truth' (the reach holding
    # the ground truth's interaction frame), 'human_review', 'reach_assignment',
    # 'checkers' (the blind AI checkers named it: mousereach/checker_answers),
    # or None (no causal reach, or one from an old outcome file).
    causal_reach_source: Optional[str] = None

    # What THIS reach did to the pellet, when it is known (reach_outcome_of):
    # the pellet's outcome on the causal reach, "missed" on every other reach
    # of a pellet whose causal reach is known or that nothing touched, None
    # while the pellet's causal reach is not known. reach_outcome_source says
    # who settled it: 'human_review' / 'ground_truth' (a person named the
    # causal reach, said untouched, or listed the reach as a miss),
    # 'reach_assignment' (the algorithm named the causal reach), 'algo' (the
    # algorithm's untouched call), 'checkers' (the blind AI checkers decided
    # the pellet: their causal reach, their untouched, and the misses that
    # follow from either).
    reach_outcome: Optional[str] = None
    reach_outcome_source: Optional[str] = None

    # Extended kinematic feature set (flat dict; keys are stable column names).
    # Populated by FeatureExtractor for v2 outputs. See REACH_KINEMATIC_DATA_DICTIONARY.md.
    extended: Optional[Dict[str, float]] = None


@dataclass
class SegmentFeatures:
    """Features for all reaches within a segment."""
    segment_num: int
    start_frame: int
    end_frame: int
    ruler_pixels: float

    outcome: str
    outcome_confidence: float
    outcome_flagged: bool

    n_reaches: int
    causal_reach_id: Optional[int] = None
    reaches: List[ReachFeatures] = None

    # Behavioral engagement
    attention_score: Optional[float] = None  # % of frames attending to tray

    # Body size/orientation (segment-level averages)
    mean_head_width_mm: Optional[float] = None  # LeftEar-RightEar (size proxy)
    mean_nose_to_slit_mm: Optional[float] = None  # Distance to tray opening
    mean_nose_height: Optional[float] = None  # Nose Y position (posture)
    mean_head_angle_deg: Optional[float] = None  # Head orientation

    # Stability/variability
    head_angle_variance: Optional[float] = None  # Head orientation stability
    nose_position_variance: Optional[float] = None  # Postural stability

    # Temporal context
    segment_duration_sec: Optional[float] = None  # Total segment time
    time_to_first_reach_sec: Optional[float] = None  # Latency to engage
    time_to_outcome_sec: Optional[float] = None  # When outcome occurred
    mean_inter_reach_interval_sec: Optional[float] = None  # Pacing of attempts

    # Pellet positioning context (before first reach or after tray movements)
    pellet_position_idealness: Optional[float] = None  # 0-1: How well-positioned pellet is relative to slit
    pellet_lateral_offset_mm: Optional[float] = None  # Lateral distance from ideal center position
    pellet_depth_offset_mm: Optional[float] = None  # Depth difference from ideal reachable position

    # Data quality context
    mean_tracking_quality: Optional[float] = None  # Overall DLC confidence
    tracking_dropout_frames: int = 0  # Frames with poor/no tracking

    # Reaches a reviewer's ignore window took out of the measurements (see
    # split_reaches_by_ignore_windows). `reaches` and `n_reaches` hold only
    # the reaches that were measured; these say what was left out and why.
    n_reaches_left_out: int = 0
    reaches_left_out: Optional[List[Dict]] = None
    ignore_windows: Optional[List[Dict]] = None

    def __post_init__(self):
        if self.reaches is None:
            self.reaches = []


@dataclass
class VideoFeatures:
    """Complete feature extraction results for a video."""
    video_name: str
    extractor_version: str
    total_frames: int
    n_segments: int

    segments: List[SegmentFeatures]

    summary: Dict = None
    extracted_at: Optional[str] = None
    # Frames per second of the video, and where that number was read
    # (frame_rate.resolve_frame_rate). Every value in seconds and every speed per
    # second was converted with it. None only in a session-only file (which has
    # nothing in seconds): extract() refuses a video with no rate.
    frame_rate: Optional[float] = None
    frame_rate_source: Optional[str] = None
    # Reaches that start before the first cut: no pellet's, so in no segment
    # and not measured (reach/core/before_first_cut.py).
    # Listed so the file still says they happened: reach_id, start_frame,
    # end_frame, reach_source. None when there are none.
    reaches_before_first_cut: Optional[List[Dict]] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        return data


def split_reaches_by_ignore_windows(reaches, ignore_windows):
    """Return ``(kept, left_out)``: the reaches to measure, and the reaches a
    reviewer's ignore windows take out of the measurements.

    An ignore window is a frame range a reviewer marked in the review tool
    ("Ignore windows" box) because something other than a reach moved the
    pellet there -- a tail, a bump, the tray being nudged. It is saved in the
    review as ``answers.abnormal_ranges`` and carried onto the segment as
    ``abnormal_ranges`` ([{"start_frame", "end_frame", "reason"}, ...]).

    WHY a reach that OVERLAPS a window is left out entirely rather than kept
    and marked: the window says the
    footage there is not the behaviour being studied, and a reach whose frames
    include any of it would have its velocity, path and extent computed over
    frames that are not the reach. The cardinal rule -- every frame boundary
    error contaminates kinematics -- applies here with the frames named by a
    person. Until this function existed the windows were saved and read by
    nothing outside the review tools, so they changed no measurement.

    Overlap is inclusive on both ends: a reach touching a window by one frame
    is out. ``left_out`` records each reach's id and frames and the window
    that removed it, so the features file still says the reach happened.
    """
    windows = []
    for w in ignore_windows or []:
        try:
            a, b = int(w.get("start_frame")), int(w.get("end_frame"))
        except (TypeError, ValueError, AttributeError):
            continue
        windows.append((min(a, b), max(a, b)))
    if not windows:
        return list(reaches), []
    kept, left_out = [], []
    for r in reaches:
        try:
            rs, re_ = int(r.get("start_frame")), int(r.get("end_frame"))
        except (TypeError, ValueError, AttributeError):
            kept.append(r)
            continue
        hit = next(((a, b) for a, b in windows if rs <= b and re_ >= a), None)
        if hit is None:
            kept.append(r)
        else:
            left_out.append({
                "reach_id": r.get("reach_id"),
                "start_frame": rs, "end_frame": re_,
                "ignore_window": {"start_frame": hit[0], "end_frame": hit[1]},
            })
    return kept, left_out


_TOUCHED = ('retrieved', 'displaced_sa', 'displaced_outside')


def causal_reach_owned_by_person(seg: dict) -> bool:
    """True when a PERSON decided this outcome segment's causal reach, so the
    reach assignment (algo-4) must not replace it. Read after the truth
    layering (review.truth_resolver), which stamps who decided each segment.

    Owned by a person:
      - a review decided the segment (outcome_source "human_review") and
        either the pellet was not touched (its None means "no reach did
        this") or the review named the reach (causal_reach_source
        "human_review"). A review that marks a pellet touched and names no
        reach did not decide the reach: the reach assignment's answer is used.
        WHY: counting that empty pick as a person's shipped touched pellets
        with no causal reach although the assignment had one;
      - ground truth decided it and either the pellet was untouched (no reach
        did it) or a causal reach was found for it from a person's statement
        (causal_reach_source "ground_truth" -- the reach holding the ground
        truth's interaction frame -- or "human_review");
      - an older file carries an in-file human resolution
        (clear_guard.is_outcome_locked: triage_cleared / human_verified).

    NOT owned: everything else, including a segment whose file merely holds a
    causal_reach_id key. WHY: the legacy outcome detector writes that key on
    every segment, and a ground-truth outcome whose causal reach could not be
    found by frames keeps whatever the algorithm file said; neither is a
    person's choice of reach."""
    from mousereach.review.clear_guard import is_outcome_locked
    if is_outcome_locked(seg):
        return True
    src = seg.get('outcome_source')
    if src == 'human_review':
        if seg.get('outcome') not in _TOUCHED:
            return True
        return seg.get('causal_reach_source') == 'human_review'
    if src == 'ground_truth':
        if seg.get('outcome') not in _TOUCHED:
            return True
        return seg.get('causal_reach_source') in ('ground_truth', 'human_review')
    return False


_PERSON = ('human_review', 'ground_truth')


def reach_outcome_of(reach: dict, outcome_data: dict) -> Tuple[Optional[str], Optional[str]]:
    """(reach_outcome, reach_outcome_source) for one reach of a pellet (the
    ReachFeatures fields say what they mean).

    WHY: a person naming the causal reach of a pellet
    also answers every other reach of it -- they all missed, whether or not
    anyone watched them -- and "untouched" means every reach missed. One
    answered reach of fifty is fifty known reach outcomes; the results must
    carry them, not leave every other reach blank. A reach a person's record
    lists as a miss (person_missed_reaches) is a person's miss even where the
    pellet's causal reach came from the algorithm."""
    outcome = outcome_data.get('outcome')
    cid = outcome_data.get('causal_reach_id')
    crs = outcome_data.get('causal_reach_source')
    osrc = outcome_data.get('outcome_source') or 'algo'
    rid = reach.get('reach_id')
    if cid is not None and rid == cid and outcome in _TOUCHED:
        return outcome, (crs or 'algo')
    # Who a miss is owed to when no person said it: the blind AI checkers on a
    # segment they decided (mousereach/checker_answers), else the algorithms.
    by_checkers = osrc == 'checkers' or crs == 'checkers'
    try:
        rs, re_ = int(reach.get('start_frame')), int(reach.get('end_frame'))
        listed = any(rs <= int(e) and int(s) <= re_
                     for s, e in (outcome_data.get('person_missed_reaches') or []))
    except (TypeError, ValueError):
        listed = False
    if outcome == 'untouched' or (outcome == 'abnormal_exception' and osrc in _PERSON):
        # No reach moved the pellet. A person's "abnormal_exception" (a
        # non-reach event marked, no reach named) says the same.
        return 'missed', (osrc if osrc in _PERSON else ('human_review' if listed else ('checkers' if by_checkers else 'algo')))
    if outcome in _TOUCHED and cid is not None:
        if listed or crs in _PERSON:
            return 'missed', (crs if crs in _PERSON else 'human_review')
        return 'missed', ('checkers' if by_checkers else 'reach_assignment')
    if listed:
        return 'missed', 'human_review'
    return None, None


def pair_segments_by_number(reach_segments, outcome_segments):
    """Pair each pellet's reach segment with its outcome segment BY
    ``segment_num``, and return ``(pairs, problems)``: ``pairs`` is a list of
    ``(reach_segment, outcome_segment)`` in the reach file's order, and
    ``problems`` lists, in words for a person, every reason the two files do
    not describe the same pellets. Any problem means no pairing is trusted:
    the caller raises KinematicsProblem and writes nothing.

    WHY by number and not by position: zipping the two lists by
    position fails if the two files disagree on how many pellets there are, or list
    them in another order: a zip pairs a pellet's reaches with ANOTHER pellet's
    outcome and causal reach, and nothing says so -- the kinematics, the
    outcome and the causal-reach flag of every reach after the first gap are
    filed against the wrong pellet. Pairing by number either pairs a pellet
    with its own outcome or stops.

    The one difference that is expected: the reaches file has one segment per
    boundary, the last one running from the last boundary to the end of the
    video (span_to_reaches.segments_from_boundaries); the outcomes file has
    one segment per pellet, i.e. per PAIR of boundaries, one fewer (the legacy
    outcome detector too). So ONE reach segment numbered after every outcome
    segment is the stretch after the last boundary, not a pellet: it is left
    out here exactly as the positional zip left it out (whether its reaches
    should be counted is a separate question, see ALGO_2_REACH_DETECTION.md).
    Anything else is a problem:
      - either file without a ``segments`` list (nothing to pair);
      - a segment without a usable ``segment_num`` (nothing to pair it by);
      - a number listed twice in either file (which one is the pellet's?);
      - an outcome for a pellet the reaches file has no segment for (its
        outcome would be dropped silently);
      - a reach segment with no outcome, numbered before the last outcome (a
        pellet in the middle with no outcome means the files were made on
        different cuts);
      - more than one reach segment after the last outcome (pellets at the end
        with no outcome: the zip dropped them silently).
    """
    problems = []
    for which, segments in (("reaches", reach_segments), ("outcomes", outcome_segments)):
        if not isinstance(segments, list):
            problems.append(f"the {which} file has no list of segments")
    if problems:
        return [], problems

    def _numbered(segments, which):
        out = []
        for i, seg in enumerate(segments or []):
            try:
                out.append((int(seg.get('segment_num')), seg))
            except (TypeError, ValueError, AttributeError):
                problems.append(f"{which} segment at position {i + 1} has no usable "
                                f"segment number")
        nums = [n for n, _ in out]
        dup = sorted({n for n in nums if nums.count(n) > 1})
        if dup:
            problems.append(f"the {which} file lists segment(s) "
                            f"{', '.join(str(n) for n in dup)} more than once")
        return out

    reach_num = _numbered(reach_segments, "reaches")
    outcome_num = _numbered(outcome_segments, "outcomes")
    outcome_by = {n: seg for n, seg in outcome_num}
    reach_set = {n for n, _ in reach_num}
    no_reach = sorted(set(outcome_by) - reach_set)
    if no_reach:
        problems.append(f"the outcomes file has pellet(s) {', '.join(str(n) for n in no_reach)} "
                        f"that the reaches file has no segment for")
    last = max(outcome_by) if outcome_by else 0
    no_outcome = sorted(n for n in reach_set if n not in outcome_by and n <= last)
    if no_outcome:
        problems.append(f"the reaches file has segment(s) {', '.join(str(n) for n in no_outcome)} "
                        f"that the outcomes file has no outcome for")
    after_last = sorted(n for n in reach_set if n > last)
    if len(after_last) > 1:
        problems.append(f"the reaches file has segment(s) "
                        f"{', '.join(str(n) for n in after_last[:-1])} after the last outcome "
                        f"(pellet {last}) that the outcomes file has no outcome for; only the "
                        f"one stretch after the last cut ({after_last[-1]}) is expected there")
    if problems:
        problems.append("the reaches and outcomes files do not describe the same pellets "
                        "(made on different cuts?); re-run the video from reach detection")
        return [], problems
    return [(seg, outcome_by[n]) for n, seg in reach_num if n in outcome_by], []


class KinematicsProblem(Exception):
    """Raised by FeatureExtractor.extract when the features it would write are
    not the video's true result: a person's answers (review or ground truth)
    could not be read or applied, the reach assignment file is unreadable, or
    a reach's extended measures could not be computed, the reaches and
    outcomes files do not describe the same pellets
    (pair_segments_by_number), or -- in a
    kinematics-only re-run of a filed video (``keep_filed``) -- the filed
    features file cannot be read. (A difference from the filed decisions is
    not a reason: a person's answer is always applied
    and the rest stays as filed, filed_decisions.settle_against_filed.)
    ``problems`` lists each one in words for a person.

    WHY an exception and not a printed line: every caller of extract() -- the
    watcher's kinematics step, the manual kinematics command, the run-all
    command and the bring-current routine -- already treats an exception as
    "no features file", and the watcher then holds the video in Processing
    instead of filing it (filing means done for good). A printed line let the
    video be filed with the algorithm's answers in place of the person's, or
    with a reach whose 165 extended values were missing, and nothing read it.
    """

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("kinematics not written: " + "; ".join(self.problems))


class RecutVoidedAnswers(KinematicsProblem):
    """Raised by FeatureExtractor.extract when a person's earlier answer on one
    or more pellets could not be placed by its frames after a re-cut (it is
    not the same presentation on the new cuts: a merge, a split, no frames
    recorded; or two earlier answers landed in one pellet) and nobody has
    answered those pellets on the new cuts
    (causal_review_io.recut_voided_segments). ``segments`` lists the pellets.
    The same rule on every video, after every re-cut.

    WHY a refusal and not the algorithm's call: the person's answer is about
    that footage; filing the algorithm's call unasked would put it in their
    place with only a log line to show for it. The watcher's review gate normally sends such a
    video to triage before kinematics; this is the second, independent check
    at the step that writes the numbers. The watcher answers it by routing
    the video to triage with those pellets flagged
    (review_gate.route_recut_voided_to_triage); every other caller treats it
    as "no features file", like any KinematicsProblem."""

    def __init__(self, segments):
        self.segments = sorted(int(s) for s in segments)
        super().__init__([
            "segment(s) %s: a person's answer given before the cuts were redone "
            "could not be placed on the new cuts by its frames; it is kept, not "
            "applied -- ask again in triage" % ", ".join(str(s) for s in self.segments)])


class FeatureExtractor:
    """Extract features from reaches linked to outcomes."""

    VERSION = "2.6.0"  # 2.6: adds the legacy_swipe_* group to the
                       # extended block (legacy_swipe.py): an earlier swipe-measure
                       # definition reproduced on each reach, for continuity with
                       # analyses built on it. Kept separate from 2.5.0 because 2.5.0
                       # output without these columns already exists.
                       # 2.6 also (folded in before 2.6.0 was declared or
                       # deployed, so no 2.6.0 output exists without it): ONE frame
                       # convention, first and last frame both included
                       # (causal_review_io.reach_file_segment_span). The reaches file
                       # stores a segment's end as the next pellet's first frame; it
                       # was read as the segment's last frame, so every segment-level
                       # value (attention, body/posture, quality, the legacy_swipe
                       # pellet window) took in the next pellet's first frame,
                       # segment_duration_sec and time_to_outcome_sec were one frame
                       # long, and the features file's segment end_frame was the next
                       # pellet's first frame (now the pellet's last frame, as in the
                       # outcomes file). The pellet-positioning window ("before the
                       # first reach") ended ON the first reach's start frame; it now
                       # ends at the frame before, and a segment with no reach uses
                       # exactly its first 30 frames (it was 31). And a reach's
                       # duration_frames is counted from
                       # its frames (end - start + 1) instead of copied: reaches a
                       # person moved or added in the reach review window, and every
                       # ground-truth reach, carried a stored value one frame short.
                       # Reach start/end frames are unchanged. So 2.6.0 changes
                       # those values as well as adding columns; no earlier version
                       # is compatible.
                       # 2.5, also: speeds read through repeated frames
                       # (anchored_path.fill_repeated_frames). A video whose recorder
                       # repeats a picture until the camera sends a new one has steps
                       # of nothing followed by steps of two frames' movement, so peak
                       # speed read double, speed at the apex read nothing or double by
                       # which frame the apex fell on, and jerk and velocity
                       # correlation measured the repetition. Peak and apex speed
                       # (wrist and per point), both smoothness values and
                       # paw_velocity_correlation change; positions, paths, lengths,
                       # straightness and mean speed do not.
                       # 2.5: seconds come from the video's own frame
                       # rate (frame_rate.py) instead of an assumed 30, so on a
                       # 60 frames-per-second video the segment length, time to first
                       # reach, time to outcome and inter-reach interval were twice
                       # their true value, and velocity_at_apex_mm_per_sec was on the
                       # wrong time base. The rate and its source are written into
                       # the features file. Changes those values, so no earlier
                       # version is compatible.
                       # 2.4: peak speed and speed at the apex, wrist
                       # and per-point, leave out the first and last anchor steps
                       # (anchored_path.tracked_steps says why). The path, its length
                       # and straightness still run nose to nose. A last-frame apex
                       # has no speed again, and because these values no longer read
                       # an anchor, a reach with no anchor now has them. Changes
                       # those values, so no earlier version is compatible.
                       # 2.3: every paw-position measurement goes
                       # through anchored_hand_path: a reach starts and ends at the
                       # nose, so the frame before detection and the frame after the
                       # paw disappears are part of its path. The flat velocity and
                       # trajectory columns ignored this; the per-paw ones placed the
                       # anchors from the wrong frames. Changes those values, so no
                       # earlier version is compatible. Adds anchor_* columns.
                       # 2.2: a reviewer's ignore windows now take
                       # the reaches they touch out of the measurements
                       # (split_reaches_by_ignore_windows); n_reaches counts the
                       # measured reaches and n_reaches_left_out / reaches_left_out
                       # / ignore_windows say what was left out. Identical output
                       # for a video with no ignore windows, so 2.1.0 is declared
                       # compatible and only reviewed videos with windows re-run.
                       # 2.1: the algorithm's causal reach finally reaches the
                       # data. Reach assignment (algo-4) writes is_causal per
                       # reach into {video}_reach_assignments.json; until now
                       # nothing loaded that file, so causal_reach was False on
                       # every algorithm-sourced row (0 of 129,997) while the
                       # answers sat on disk (12,333 of them). Human review and
                       # ground truth remain strictly authoritative -- see
                       # extract().
                       # 2.0: extended kinematic feature set (nose-relative,
                       # slit-anchored, per-paw trajectories, paw shape proxies,
                       # per-paw visibility profile, tray contact). See
                       # REACH_KINEMATIC_DATA_DICTIONARY.md.
    RULER_MM = 9.0  # Physical size of ruler (SABL-SABR distance)

    def __init__(self, frame_rate: Optional[float] = None):
        """``frame_rate``: frames per second to use for every video, for a lab that
        fixes its rate in configuration. Left out, each video's rate is read from
        the video (frame_rate.resolve_frame_rate says where and why). There is no
        built-in default: an assumed rate is wrong for every video recorded at
        another one."""
        self.stated_frame_rate = frame_rate
        # Set again per video by extract() / extract_session_only(); a stated rate
        # (refused here if it cannot be a frame rate) holds from the start.
        self.frame_rate: Optional[float] = None
        self.frame_rate_source: Optional[str] = None
        if frame_rate is not None:
            self.frame_rate, self.frame_rate_source = resolve_frame_rate("", stated=frame_rate)
        # Set by extract(): the ground-truth file the truth layering found and
        # applied (None: it found none). Left as NOT_RESOLVED when the layering
        # did not run to that point, so a caller never records a guess.
        self.applied_ground_truth = NOT_RESOLVED
        # Set by extract(): True only once the truth layering ran through and
        # read every copy of the person's answers it found. The kinematics step
        # stamps the review it handed in as applied only on this confirmation
        # (pipeline.manifest.record_kinematic_version).
        self.review_applied = False
        # What extract() could not do; any entry makes it raise
        # KinematicsProblem instead of returning features.
        self.problems = []
        # What a kinematics-only re-run of a filed video wrote differently
        # from the filed results (filed_decisions.settle_against_filed).
        self.changes_from_filed = []
        # Pellets holding an earlier answer a re-cut could not place (resolve_decisions).
        self.recut_voided = []

    def resolve_decisions(self, reaches_path, outcomes_path, review_path=None,
                          assignments_path=None, keep_filed=None, ask_voided=True):
        """Each pellet's reaches, outcome and causal reach as the features
        file will carry them -- the algorithms' filed outputs with every
        person's answer applied -- WITHOUT the pose. Returns ``(reaches_data,
        outcomes_data, pairs)``; ``pairs`` are (reach segment, outcome
        segment), matched by number (pair_segments_by_number).

        The ONE place this is worked out: extract() measures over these pairs,
        and the archive step's check that every person's answer is in the
        features file it is about to file (kinematics/core/answers_applied.py)
        compares against them, so the two cannot disagree about what a
        person's answer says.

        Appends to ``self.problems`` and raises KinematicsProblem (or
        RecutVoidedAnswers for a new run) exactly as extract() documents; the
        caller resets ``self.problems`` first. ``keep_filed``: see extract().
        ``ask_voided=False``: an earlier answer a re-cut could not place is
        not raised (a check that only reads, answers_applied.py).

        A kinematics-only re-run of a filed video (``keep_filed``) decides
        re-cuts by the rule the video was filed by
        (causal_review_io.rule_filed_videos_were_filed_by): a rule change
        never changes a filed video's results."""
        if keep_filed is not None:
            from mousereach.review.causal_review_io import rule_filed_videos_were_filed_by
            with rule_filed_videos_were_filed_by():
                return self._resolve_decisions(reaches_path, outcomes_path, review_path,
                                               assignments_path, keep_filed, ask_voided)
        return self._resolve_decisions(reaches_path, outcomes_path, review_path,
                                       assignments_path, keep_filed, ask_voided)

    def _resolve_decisions(self, reaches_path, outcomes_path, review_path,
                           assignments_path, keep_filed, ask_voided):
        """resolve_decisions' work, under whichever re-cut rule it set."""
        # Load reaches
        with open(reaches_path) as f:
            reaches_data = json.load(f)
        # A reach that starts before the first cut belongs to no pellet:
        # an older reaches file carries it inside segment 1,
        # and it is taken out here, before anything maps reaches to pellets.
        from mousereach.reach.core.before_first_cut import (BEFORE_FIRST_CUT_KEY,
                                                            split_before_first_cut)
        reaches_data = split_before_first_cut(reaches_data)

        # Load outcomes
        with open(outcomes_path) as f:
            outcomes_data = json.load(f)

        # Load reach assignment (algo-4), which names the causal reach per
        # touched segment. Auto-discovered beside the outcomes file so every
        # caller gets it without being changed; pass assignments_path to
        # override. Its absence is legal -- videos processed before algo-4
        # joined the pipeline have no such file.
        if assignments_path is None:
            _cand = Path(outcomes_path).parent / (
                Path(outcomes_path).name.replace('_pellet_outcomes.json',
                                                 '_reach_assignments.json'))
            assignments_path = _cand if _cand.is_file() else None
        assignment_by_segment: dict = {}
        if assignments_path is not None and Path(assignments_path).is_file():
            try:
                with open(assignments_path) as f:
                    _asn = json.load(f)
                for _r in _asn.get('reaches', []):
                    if _r.get('is_causal') and _r.get('segment_num') is not None:
                        assignment_by_segment[int(_r['segment_num'])] = {
                            'reach_id': _r.get('reach_id'),
                            'segment_ifr': _r.get('segment_ifr'),
                            # named by the blind AI checkers, not by the
                            # assignment algorithm (mousereach/checker_answers
                            # marks every reach of a segment it decided)
                            'checkers': bool(_r.get('checkers')),
                        }
            except Exception as _e:
                self.problems.append(
                    f"the reach assignment file {Path(assignments_path).name} could not "
                    f"be read ({_e}), so no causal reach of the algorithm can be given")

        # HUMAN-TRUTH LAYERING: resolve every element by
        #     GT > causal review > triage review > algo
        # per element (each reach, each per-segment outcome). Unconflicted algo
        # persists. GT is whole-component-authoritative only where its exhaustive
        # flag is set. Unlike review-only, this also lets GROUND TRUTH -- and GT
        # reach boundaries/existence, which review never touches -- flow into the
        # shipped kinematics. Non-destructive; provenance in outcome_source /
        # reach_source. A pure-algo video resolves unchanged. If the layering
        # fails, or a copy of the person's answers cannot be read, extract()
        # raises KinematicsProblem: there is no "algorithm answers instead"
        # fallback, because those features would be filed as the result.
        # Whether a person made this segmentation: their cuts are logged as
        # made, however short (causal_review_io.index_review_by_segment).
        # And the pellets themselves: their frames come from the segments file
        # (causal_review_io.pellet_span, the definition the review window and
        # the gate use), together with when a re-cut set those cuts and which
        # cuts it replaced -- answers given before then follow their frames
        # onto the same-presentation pellet (causal_review_io.answer_survives_recut).
        _human_seg = False
        _seg_doc = None
        _seg_file = Path(reaches_path).with_name(
            Path(reaches_path).name.replace("_reaches.json", "_segments.json"))
        if _seg_file.is_file():
            try:
                from mousereach.review.causal_review_io import cuts_taken_as_made
                _seg_doc = json.loads(_seg_file.read_text(encoding="utf-8-sig"))
                _human_seg = cuts_taken_as_made(_seg_doc)
            except Exception as _e:
                # Unreadable cuts: whether a person re-cut the video, and so
                # which of their answers stand, cannot be told.
                self.problems.append(
                    f"the segments file {_seg_file.name} could not be read ({_e}), so "
                    f"which of a person's answers still stand cannot be told")
        # Ground truth BESIDE THIS RUN is looked for first (extra_gt_dirs), then
        # the corpus index. WHY: the index (causal_review_io.gt_index) is built
        # once per process. In a long-running watcher it predates a ground-truth
        # file copied down for a re-run -- the very file the re-run exists to
        # apply -- so the re-run applied no ground truth, or an older one.
        # Then the video's FILED folder. WHY: a ground-truth file made for a
        # filed video lives beside its filed results, and the corpus index
        # covers only the processing tree. A re-run in the processing folder
        # would find no ground truth and file without it.
        _gt_dirs = [Path(reaches_path).parent]
        try:
            from mousereach.archive.core import get_archive_destination
            _filed_dir = Path(get_archive_destination(
                reaches_data.get('video_name') or Path(reaches_path).name.replace(
                    '_reaches.json', '')))
            if _filed_dir not in _gt_dirs:
                _gt_dirs.append(_filed_dir)
        except Exception:
            pass     # no filing location configured: nothing filed to look beside
        self.applied_ground_truth = NOT_RESOLVED
        _applied = {}
        try:
            from mousereach.review.truth_resolver import resolve_truth_layers
            reaches_data, outcomes_data = resolve_truth_layers(
                reaches_data, outcomes_data,
                video_stem=reaches_data.get('video_name'),
                primary_dir=review_path,
                extra_gt_dirs=tuple(_gt_dirs),
                # The copy of the review beside this run is merged in too:
                # ``review_path`` may be another copy (the durable one).
                extra_review_dirs=(Path(reaches_path).parent,),
                human_segmentation=_human_seg,
                applied=_applied,
                segments_doc=_seg_doc)
            self.applied_ground_truth = _applied.get('ground_truth', NOT_RESOLVED)
            self.problems.extend(_applied.get('problems') or [])
            self.review_applied = not _applied.get('problems')
        except Exception as _e:
            self.problems.append(
                f"the person's answers (review and ground truth) could not be applied: {_e}")
        if self.problems:
            raise KinematicsProblem(self.problems)
        # A person's earlier answer on these pellets could not be placed by
        # its frames after a re-cut, so it is not applied, and nobody has
        # answered them on the new cuts. A NEW run asks again in triage
        # (RecutVoidedAnswers). A kinematics-only re-run of a FILED video asks
        # nothing: no answer applies there now, so the
        # filed decision stands (filed_decisions.settle_against_filed).
        self.recut_voided = list(_applied.get('recut_voided') or [])
        if self.recut_voided and keep_filed is None and ask_voided:
            raise RecutVoidedAnswers(self.recut_voided)

        # Each pellet's reaches with ITS outcome, matched by segment number,
        # never by position (pair_segments_by_number says why). Both loops
        # below -- the filed-decisions comparison and the measurements --
        # use these pairs, so they can never pair differently.
        _pairs, _pair_problems = pair_segments_by_number(
            reaches_data.get('segments'), outcomes_data.get('segments'))
        if _pair_problems:
            raise KinematicsProblem(_pair_problems)


        # Merge the algorithm's causal attribution into the segments that no
        # person has decided. Strictly ordered:
        #
        #   1. A segment whose causal reach a PERSON decided keeps it
        #      (causal_reach_owned_by_person says who counts). That includes a
        #      person's None: a reviewer marking a segment untouched writes
        #      causal_reach_id = None, which MEANS "no reach did this" and must
        #      not be overridden by the algorithm's opinion.
        #   2. Everything else gets algo-4's answer, if it has one -- also a
        #      segment whose outcome file already names a causal reach, as the
        #      legacy outcome detector's files do. WHY not "the key is present,
        #      so someone owns it": the legacy detector and
        #      the legacy in-place review tools write the key on every segment,
        #      so its mere presence would block the reach assignment's answer and
        #      ship the old detector's guess as if a person had made it.
        #
        # This runs AFTER the human-truth layering above, which stamps who
        # decided each segment (outcome_source, causal_reach_source). On
        # person-owned segments the algorithm's original pick is still recorded
        # under algo_causal_reach_id, so an override remains visible as one.
        _unmerged_touched = 0
        for _seg in outcomes_data.get('segments', []):
            _asn = assignment_by_segment.get(int(_seg.get('segment_num', -1)))
            if _asn is None:
                # No assignment for this segment. Legal for pre-algo-4 files,
                # but when it happens on a TOUCHED segment the causal reach is
                # about to be absent from the output -- a silent skip would
                # let touched segments ship with an outcome and no causal
                # reach. Count it and say so below.
                if _seg.get('outcome') in ('retrieved', 'displaced_sa', 'displaced_outside'):
                    _unmerged_touched += 1
                continue
            if causal_reach_owned_by_person(_seg):
                if _seg.get('algo_causal_reach_id') is None:
                    _seg['algo_causal_reach_id'] = _asn['reach_id']
                continue
            _seg['causal_reach_id'] = _asn['reach_id']
            # Who named it: the assignment algorithm, or -- on a segment the
            # blind AI checkers decided -- the checkers (their own source, so
            # no reader takes it for the algorithm's pick or for a person's).
            _seg['causal_reach_source'] = 'checkers' if _asn.get('checkers') else 'reach_assignment'
            if _seg.get('interaction_frame') is None:
                _seg['interaction_frame'] = _asn.get('segment_ifr')
        if _unmerged_touched:
            print(f"[feature_extractor] {Path(outcomes_path).name}: {_unmerged_touched} touched "
                  f"segment(s) have no reach-assignment answer to merge -- their causal reach "
                  f"will be absent unless a human layer supplies one")

        # A kinematics-only re-run of a filed video: every person's answer
        # that applies now is applied; everything no person decides stays as
        # filed. Never held (filed_decisions.settle_against_filed says why).
        self.changes_from_filed = []
        if keep_filed is not None:
            from mousereach.kinematics.core import filed_decisions as _fd
            try:
                with open(keep_filed, encoding='utf-8') as f:
                    _filed_doc = json.load(f)
            except Exception as _e:
                raise KinematicsProblem([
                    f"the filed features file {Path(keep_filed).name} could not be read "
                    f"({_e}), so this kinematics-only re-run cannot keep the filed "
                    f"decisions no person's answer changes"])
            self.changes_from_filed = _fd.settle_against_filed(_filed_doc, _pairs)
            if self.changes_from_filed:
                print(f"[feature_extractor] {reaches_data.get('video_name')}: differs from "
                      f"the filed results: " + "; ".join(self.changes_from_filed))

        return reaches_data, outcomes_data, _pairs


    def extract(
        self,
        dlc_path: Path,
        reaches_path: Path,
        outcomes_path: Path,
        review_path: Optional[Path] = None,
        assignments_path: Optional[Path] = None,
        video_path: Optional[Path] = None,
        keep_filed: Optional[Path] = None,
        owed=(),
    ) -> VideoFeatures:
        """
        Extract features for all reaches in a video.

        Args:
            dlc_path: Path to DLC .h5 file
            reaches_path: Path to *_reaches.json from Step 4
            outcomes_path: Path to *_pellet_outcomes.json from Step 3
            video_path: the video, when it is not beside the pose file (its frame
                rate converts frames to seconds; frame_rate.py)
            keep_filed: the FILED features file, for a kinematics-only re-run
                of a filed video. Every person's answer that applies now is
                applied; every outcome and causal reach no person decides
                stays as filed (filed_decisions.settle_against_filed). Never
                refused for that; ``self.changes_from_filed`` says what
                differs. An earlier answer a re-cut could not place is not
                asked here either: the filed decision stands on that pellet.
            owed: accepted for older callers and ignored. Every
                person's answer can change a filed decision.

        Returns:
            VideoFeatures object with all extracted features

        Raises:
            KinematicsProblem: when the result would not be the video's true
            result (see that class); nothing is returned, so no caller can
            write a features file from it.
        """
        self.problems = []
        self.review_applied = False
        self._resolve_rate(dlc_path, video_path)
        if self.frame_rate is None:
            # Five values in seconds could not be computed, so this would not be
            # the video's whole result: hold it (KinematicsProblem) rather than
            # file it with them missing for good.
            self.problems.append(
                f"no frame rate for {Path(dlc_path).name}: no video beside the pose "
                f"file and no pose record of its rate, so nothing in seconds can be computed")

        # Load DLC data
        df = self._load_dlc(dlc_path)

        from mousereach.reach.core.before_first_cut import BEFORE_FIRST_CUT_KEY
        reaches_data, outcomes_data, _pairs = self.resolve_decisions(
            reaches_path, outcomes_path, review_path=review_path,
            assignments_path=assignments_path, keep_filed=keep_filed)

        video_name = reaches_data['video_name']
        total_frames = reaches_data['total_frames']
        n_segments = reaches_data['n_segments']

        # Extract features for each segment
        segment_features = []

        for seg_data, outcome_data in _pairs:
            seg_num = seg_data['segment_num']

            # The pellet's frames, first and last BOTH included (the pipeline's
            # one frame convention, causal_review_io.reach_file_segment_span).
            # The reaches file stores a segment's end as the NEXT pellet's first
            # frame; every segment-level window, length and the features file's
            # segment start/end below use these two numbers, never that stored
            # end. Before 2.6.0 the stored end was read as the last frame, so
            # every pellet's measurements took in the next pellet's first frame
            # and every pellet was one frame too long.
            seg_first, seg_last = reach_file_segment_span(seg_data)

            # Compute behavioral/postural features for this segment
            attention_score = self._compute_attention_score(
                df,
                seg_first,
                seg_last
            )

            body_features = self._compute_body_features_segment(
                df,
                seg_first,
                seg_last,
                seg_data['ruler_pixels']
            )

            # A reviewer's ignore windows take the reaches they touch out of
            # every measurement below (split_reaches_by_ignore_windows says
            # why). Done here, once, so the temporal context, the pellet
            # positioning and the per-reach features all see the same list.
            measured_reaches, left_out = split_reaches_by_ignore_windows(
                seg_data['reaches'], outcome_data.get('abnormal_ranges'))
            # Reaches a person excluded in the ground-truth tool were already
            # taken out of seg_data['reaches'] by the truth layering
            # (truth_resolver._drop_excluded_reaches); they are listed here
            # beside the ignore-window ones, so the file says they happened
            # and why they carry no kinematics.
            left_out = list(seg_data.get('excluded_reaches') or []) + left_out
            if left_out:
                print(f"[feature_extractor] segment {seg_num}: {len(left_out)} reach(es) "
                      f"left out of the measurements by a person (ignore window or exclusion)")

            # Compute temporal context
            temporal_context = self._compute_temporal_context(
                seg_first,
                seg_last,
                measured_reaches
            )

            # Compute pellet positioning (before first reach)
            first_reach_start = measured_reaches[0]['start_frame'] if measured_reaches else None
            pellet_positioning = self._compute_pellet_positioning(
                df,
                seg_first,
                first_reach_start,
                seg_data['ruler_pixels'],
                seg_last=seg_last,
            )

            # Compute quality metrics
            quality_metrics = self._compute_quality_metrics(
                df,
                seg_first,
                seg_last
            )

            # Create segment features container. end_frame is the pellet's LAST
            # frame (included), as in the outcomes file and pellet_span.
            seg_features = SegmentFeatures(
                segment_num=seg_num,
                start_frame=seg_first,
                end_frame=seg_last,
                ruler_pixels=seg_data['ruler_pixels'],
                outcome=outcome_data.get('outcome'),
                outcome_confidence=outcome_data.get('confidence'),
                outcome_flagged=outcome_data.get('flagged_for_review', False),
                n_reaches=len(measured_reaches),
                causal_reach_id=outcome_data.get('causal_reach_id'),
                reaches=[],
                n_reaches_left_out=len(left_out),
                reaches_left_out=left_out or None,
                ignore_windows=(outcome_data.get('abnormal_ranges') or None),
                attention_score=attention_score,
                **body_features,  # Unpack body feature dict
                **temporal_context,  # Unpack temporal context
                **pellet_positioning,  # Unpack pellet positioning
                **quality_metrics  # Unpack quality metrics
            )

            # Extract features for each reach in this segment
            n_reaches = len(measured_reaches)
            for i, reach in enumerate(measured_reaches):
                reach_features = self._extract_reach_features(
                    reach,
                    df,
                    seg_data['ruler_pixels'],
                    outcome_data,
                    # Every other reach of the video, those before the first
                    # cut included: they are no pellet's, but the hand was
                    # still moving then (anchored_path uses them as limits).
                    other_reaches=[
                        (r['start_frame'], r['end_frame'])
                        for r in ([x for sg in reaches_data['segments'] for x in sg['reaches']]
                                  + list(reaches_data.get(BEFORE_FIRST_CUT_KEY) or []))
                        if r is not reach
                    ],
                    window=(seg_first, seg_last),
                )

                # What this reach did (reach_outcome_of): a known miss on
                # every reach of a decided pellet but its causal reach.
                reach_features.reach_outcome, reach_features.reach_outcome_source = \
                    reach_outcome_of(reach, outcome_data)

                # Set contextual flags
                reach_features.segment_num = seg_num
                reach_features.is_first_reach = (i == 0)
                reach_features.is_last_reach = (i == n_reaches - 1)
                reach_features.n_reaches_in_segment = n_reaches

                seg_features.reaches.append(reach_features)

            # Invariant: a segment has at most ONE causal reach -- the pellet
            # moved once. Cross-generation files have violated this; enforce
            # at write time (first wins, extras
            # cleared loudly) so it can never ship again.
            _causal = [r for r in seg_features.reaches if getattr(r, 'causal_reach', False)]
            if len(_causal) > 1:
                for r in _causal[1:]:
                    r.causal_reach = False
                print(f"[feature_extractor] segment {seg_num}: {len(_causal)} reaches marked "
                      f"causal -- kept reach {getattr(_causal[0], 'reach_id', '?')}, cleared the rest")

            segment_features.append(seg_features)

        # A reach whose extended measures failed carries only an error marker
        # (_extract_reach_features); its extended values are missing. Not written.
        if self.problems:
            raise KinematicsProblem(self.problems)

        # Compute summary statistics
        summary = self._compute_summary(segment_features)

        # Get timestamp
        from datetime import datetime
        extracted_at = datetime.now().isoformat()

        return VideoFeatures(
            video_name=video_name,
            extractor_version=self.VERSION,
            total_frames=total_frames,
            n_segments=n_segments,
            segments=segment_features,
            summary=summary,
            extracted_at=extracted_at,
            frame_rate=self.frame_rate,
            frame_rate_source=self.frame_rate_source,
            reaches_before_first_cut=[
                {'reach_id': r.get('reach_id'), 'start_frame': r.get('start_frame'),
                 'end_frame': r.get('end_frame'),
                 'reach_source': r.get('reach_source', 'algo')}
                for r in (reaches_data.get(BEFORE_FIRST_CUT_KEY) or [])] or None,
        )

    def _resolve_rate(self, dlc_path: Path, video_path: Optional[Path]) -> None:
        """Read this video's frame rate (frame_rate.resolve_frame_rate). A missing
        rate is said out loud; extract() then refuses (KinematicsProblem), and the
        session-only file, which has nothing in seconds, records it as missing."""
        self.frame_rate, self.frame_rate_source = resolve_frame_rate(
            dlc_path, video_path=video_path, stated=self.stated_frame_rate)
        if self.frame_rate is None:
            print(f"[feature_extractor] no frame rate for {Path(dlc_path).name}: no video "
                  f"beside it and no pose record of one")

    def extract_session_only(self, dlc_path: Path, reaches_path: Path,
                             video_path: Optional[Path] = None) -> VideoFeatures:
        """The features file of an Easy or Flat tray video: each reach's
        identity and frames, and each span's attention -- no kinematics, no
        outcomes.

        WHY: these trays need no kinematics and their pellet outcomes do not
        matter, but their attention is wanted.
        The database takes reaches only from a features file, and the
        session's reach count and mean attention are worked out from those
        rows, so the file is still written -- with every per-reach measurement
        and every outcome field left empty, never invented. The video is one
        whole-video span (not segmented), so its one segment's attention is
        the session's.
        """
        from datetime import datetime
        self._resolve_rate(dlc_path, video_path)
        df = self._load_dlc(dlc_path)
        with open(reaches_path) as f:
            reaches_data = json.load(f)
        segments = []
        total_reaches = 0
        for seg in reaches_data.get('segments', []):
            seg_reaches = seg.get('reaches', []) or []
            n = len(seg_reaches)
            total_reaches += n
            # First and last frame, both included (reach_file_segment_span).
            seg_first, seg_last = reach_file_segment_span(seg)
            sf = SegmentFeatures(
                segment_num=seg['segment_num'],
                start_frame=seg_first,
                end_frame=seg_last,
                ruler_pixels=seg.get('ruler_pixels'),
                outcome=None,
                outcome_confidence=None,
                outcome_flagged=False,
                n_reaches=n,
                attention_score=self._compute_attention_score(
                    df, seg_first, seg_last),
            )
            for i, r in enumerate(seg_reaches):
                sf.reaches.append(ReachFeatures(
                    reach_id=r.get('reach_id'),
                    reach_num=r.get('reach_num', i + 1),
                    segment_num=seg['segment_num'],
                    is_first_reach=(i == 0),
                    is_last_reach=(i == n - 1),
                    n_reaches_in_segment=n,
                    start_frame=r.get('start_frame', 0),
                    apex_frame=r.get('apex_frame'),
                    end_frame=r.get('end_frame', 0),
                    duration_frames=reach_duration_frames(r),
                ))
            segments.append(sf)
        return VideoFeatures(
            video_name=reaches_data['video_name'],
            extractor_version=self.VERSION,
            total_frames=reaches_data.get('total_frames', len(df)),
            n_segments=len(segments),
            segments=segments,
            summary={'session_only': True, 'total_reaches': total_reaches,
                     'note': 'Easy/Flat tray: reaches and attention only -- '
                             'no kinematics or outcomes are computed for these trays'},
            extracted_at=datetime.now().isoformat(),
            frame_rate=self.frame_rate,
            frame_rate_source=self.frame_rate_source,
        )

    def _extract_reach_features(
        self,
        reach: Dict,
        df: pd.DataFrame,
        ruler_pixels: float,
        outcome_data: Dict,
        other_reaches: Optional[List[Tuple[int, int]]] = None,
        window: Optional[Tuple[int, int]] = None,
    ) -> ReachFeatures:
        """Extract all features for a single reach.

        ``window`` is the (start, end) frame of the pellet window (segment) the reach
        lies in; the legacy_swipe group needs it and is left out without it.

        duration_frames stays the count of DETECTED frames (end - start + 1): the
        anchors say where the hidden hand is, they are not extra tracked footage.
        The anchored path therefore spans duration_frames + 1 frame steps. Mean speed
        is measured over all of them; peak speed and speed at the apex only over the
        duration_frames - 1 between detected frames.
        """

        reach_id = reach['reach_id']
        start_frame = reach['start_frame']
        apex_frame = reach.get('apex_frame')
        end_frame = reach['end_frame']

        # Initialize features
        features = ReachFeatures(
            reach_id=reach_id,
            reach_num=reach['reach_num'],
            segment_num=0,  # Will be set by caller
            start_frame=start_frame,
            apex_frame=apex_frame,
            end_frame=end_frame,
            # Counted from the frames, never copied: a stored duration_frames
            # written by an older review tool is one frame short
            # (reach_duration_frames says why).
            duration_frames=reach_duration_frames(reach),
            max_extent_pixels=reach.get('max_extent_pixels'),
            max_extent_ruler=reach.get('max_extent_ruler')
        )

        # Review provenance (stamped on the segment by apply_review_overrides when
        # a reviewer resolved it) -- carried per-reach so a human-corrected reach
        # is distinguishable from a raw-algo reach in reach_data.
        features.outcome_source = outcome_data.get('outcome_source')
        features.reach_source = reach.get('reach_source', 'algo')
        features.reviewed_by = outcome_data.get('reviewed_by')
        features.algo_outcome = outcome_data.get('algo_outcome')
        features.algo_causal_reach_id = outcome_data.get('algo_causal_reach_id')
        features.causal_reach_source = outcome_data.get('causal_reach_source')

        # Check if this is the causal reach
        causal_reach_id = outcome_data.get('causal_reach_id')
        if causal_reach_id is not None and causal_reach_id == reach_id:
            features.causal_reach = True
            features.outcome = outcome_data['outcome']
            # The contact frame is attached to the causal reach only when it
            # lies inside that reach's frames (nothing may
            # depend on it for a reach a person picked). WHY: the frame comes
            # from the outcome algorithm, and when a person names a different
            # causal reach (or gives that reach's frames) the algorithm's
            # contact frame stays behind on the pellet -- attaching it to
            # the person's reach anyway would export a contact frame
            # outside the reach it is exported with and leave every at-contact
            # measure of that reach empty. So such a frame is simply not
            # this reach's: interaction_frame None, at-contact measures empty
            # by rule, the reach and its causal credit unaffected. A reach the
            # algorithm picked always holds its frame (reach assignment picks
            # the reach containing it), so nothing changes there.
            _ifr = outcome_data.get('interaction_frame')
            try:
                _inside = _ifr is not None and int(start_frame) <= int(_ifr) <= int(end_frame)
            except (TypeError, ValueError):
                _inside = False
            features.interaction_frame = _ifr if _inside else None

            # Get reach features from outcome data
            reach_features_dict = outcome_data.get('reach_features', {})
            if reach_features_dict and _inside:
                features.distance_to_interaction = reach_features_dict.get('distance_to_interaction')

        # Convert extent to mm
        if features.max_extent_ruler is not None:
            features.max_extent_mm = features.max_extent_ruler * self.RULER_MM

        # Extract reach trajectory for this reach
        reach_df = df.iloc[start_frame:end_frame+1]

        # Where the wrist was, including the two frames it is hidden beside the nose
        # (anchored_path says why). Velocity and trajectory below use this, never
        # reach_df, so they cannot miss the start and end of the movement.
        wrist_path = anchored_hand_path(df, 'RightHand', start_frame, end_frame, other_reaches)

        # Compute velocity features
        velocity_features = self._compute_velocity_features(wrist_path, apex_frame - start_frame if apex_frame else None)
        features.velocity_at_apex_px_per_frame = velocity_features['velocity_at_apex']
        features.peak_velocity_px_per_frame = velocity_features['peak_velocity']
        features.mean_velocity_px_per_frame = velocity_features['mean_velocity']

        # Convert velocity to mm/s, with this video's own frame rate (none: empty)
        if features.velocity_at_apex_px_per_frame is not None and self.frame_rate is not None:
            px_to_mm = self.RULER_MM / ruler_pixels
            features.velocity_at_apex_mm_per_sec = features.velocity_at_apex_px_per_frame * px_to_mm * self.frame_rate

        # Compute trajectory features
        traj_features = self._compute_trajectory_features(wrist_path)
        features.trajectory_straightness = traj_features['straightness']
        features.trajectory_smoothness = traj_features['smoothness']

        # Compute hand orientation features
        orient_features = self._compute_orientation_features(reach_df, apex_frame - start_frame if apex_frame else None)
        features.hand_angle_at_apex_deg = orient_features['angle_at_apex']
        features.hand_rotation_total_deg = orient_features['total_rotation']

        # Compute confidence metrics
        conf_features = self._compute_confidence_features(reach_df)
        features.mean_likelihood = conf_features['mean_likelihood']
        features.frames_low_confidence = conf_features['frames_low_confidence']

        # Compute body/posture features at apex
        if apex_frame is not None:
            body_features = self._compute_body_features_reach(df, reach_df, apex_frame, start_frame, ruler_pixels)
            features.head_width_at_apex_mm = body_features['head_width_mm']
            features.nose_to_slit_at_apex_mm = body_features['nose_to_slit_mm']
            features.head_angle_at_apex_deg = body_features['head_angle_deg']
            features.head_angle_change_deg = body_features['head_angle_change']

        # Extended (v2) kinematic feature set populated as a flat dict on
        # `features.extended`. See REACH_KINEMATIC_DATA_DICTIONARY.md.
        try:
            features.extended = self._extended_features(
                df,
                start_frame=start_frame,
                apex_frame=apex_frame,
                end_frame=end_frame,
                interaction_frame=features.interaction_frame,
                ruler_pixels=ruler_pixels,
                other_reaches=other_reaches,
                window=window,
            )
        except Exception as exc:
            features.extended = {'_extended_features_error': str(exc)}
            # Reported, so extract() writes nothing (KinematicsProblem). The
            # marker stays for direct callers of this method.
            if isinstance(getattr(self, 'problems', None), list):
                self.problems.append(
                    f"reach {reach_id} (frames {start_frame}-{end_frame}): the extended "
                    f"measures could not be computed: {exc}")

        return features

    def _compute_velocity_features(self, path: AnchoredPath, apex_idx: Optional[int]) -> Dict:
        """Compute velocity features from the anchored RightHand path.

        Peak and apex come only from steps between two detected frames. The first and
        last steps join a calculated point to a detected one and are charged to a
        single frame, so they measure geometry and not how fast the hand moved
        (anchored_path.tracked_steps). Peak and apex therefore need no anchor, and a
        reach without one still has them. An apex on the last detected frame has no
        step leaving it, so its velocity is empty rather than read from the anchor.

        Mean is the whole trip, nose to nose, over all its steps, so it does need both
        anchors.
        """
        velocity = np.sqrt(np.diff(path.x)**2 + np.diff(path.y)**2)
        # Peak and apex read through repeated frames (anchored_path: REPEATED FRAMES);
        # the mean is the whole trip's length over its steps, which repeats do not change.
        fx, fy = fill_repeated_frames(path.x, path.y)
        tracked = tracked_steps(np.sqrt(np.diff(fx)**2 + np.diff(fy)**2))
        measured = tracked[~np.isnan(tracked)]

        # apex_idx counts detected frames, and tracked[i] is the step leaving frame i.
        velocity_at_apex = None
        if apex_idx is not None and 0 <= apex_idx < len(tracked) and not np.isnan(tracked[apex_idx]):
            velocity_at_apex = float(tracked[apex_idx])

        whole_trip = velocity[~np.isnan(velocity)]
        return {
            'velocity_at_apex': velocity_at_apex,
            'peak_velocity': float(measured.max()) if len(measured) else None,
            'mean_velocity': float(whole_trip.mean()) if path.ok and len(whole_trip) else None,
        }

    def _compute_trajectory_features(self, path: AnchoredPath) -> Dict:
        """Compute trajectory straightness and smoothness on the anchored path.

        Straightness is anchor to anchor over path length: start point to end point,
        across the slit, against the whole trip out and back.
        """
        if not path.ok:
            return {'straightness': None, 'smoothness': None}

        rh_x = path.x
        rh_y = path.y

        # Remove NaNs
        valid = ~(np.isnan(rh_x) | np.isnan(rh_y))
        rh_x = rh_x[valid]
        rh_y = rh_y[valid]

        if len(rh_x) < 2:
            return {'straightness': None, 'smoothness': None}

        # Straightness: ratio of straight-line distance to path length
        straight_dist = np.sqrt((rh_x[-1] - rh_x[0])**2 + (rh_y[-1] - rh_y[0])**2)

        dx = np.diff(rh_x)
        dy = np.diff(rh_y)
        path_length = np.sum(np.sqrt(dx**2 + dy**2))

        straightness = straight_dist / path_length if path_length > 0 else None

        # Smoothness: inverse of normalized jerk, read through repeated frames
        # (anchored_path: REPEATED FRAMES), or it measures the repetition.
        sm_x, sm_y = fill_repeated_frames(path.x, path.y)
        sm_valid = ~(np.isnan(sm_x) | np.isnan(sm_y))
        sm_x, sm_y = sm_x[sm_valid], sm_y[sm_valid]
        if len(sm_x) < 3:
            smoothness = None
        else:
            # Jerk = third derivative of position
            vel_x = np.diff(sm_x)
            vel_y = np.diff(sm_y)
            acc_x = np.diff(vel_x)
            acc_y = np.diff(vel_y)
            jerk_x = np.diff(acc_x)
            jerk_y = np.diff(acc_y)
            jerk_mag = np.sqrt(jerk_x**2 + jerk_y**2)

            # Normalized jerk (lower is smoother)
            if len(jerk_mag) > 0:
                normalized_jerk = np.mean(jerk_mag)
                smoothness = 1.0 / (1.0 + normalized_jerk) if normalized_jerk > 0 else 1.0
            else:
                smoothness = None

        return {
            'straightness': float(straightness) if straightness is not None else None,
            'smoothness': float(smoothness) if smoothness is not None else None
        }

    def _compute_orientation_features(self, reach_df: pd.DataFrame, apex_idx: Optional[int]) -> Dict:
        """Compute hand orientation from RH keypoints.

        Detected frames only: this is the angle between two hand points, the shape of
        the paw and not where it is, and the anchors put all points in one place, where
        no angle exists (see anchored_path).
        """

        # Use RHLeft and RHRight to compute hand angle
        rhl_x = reach_df['RHLeft_x'].values
        rhl_y = reach_df['RHLeft_y'].values
        rhr_x = reach_df['RHRight_x'].values
        rhr_y = reach_df['RHRight_y'].values

        # Compute angle for each frame
        angles = []
        for i in range(len(rhl_x)):
            if not (np.isnan(rhl_x[i]) or np.isnan(rhr_x[i])):
                dx = rhr_x[i] - rhl_x[i]
                dy = rhr_y[i] - rhl_y[i]
                angle = np.arctan2(dy, dx) * 180 / np.pi
                angles.append(angle)

        if len(angles) == 0:
            return {'angle_at_apex': None, 'total_rotation': None}

        angles = np.array(angles)

        angle_at_apex = None
        if apex_idx is not None and 0 <= apex_idx < len(angles):
            angle_at_apex = float(angles[apex_idx])

        # Total rotation: sum of absolute angle changes
        angle_diffs = np.diff(angles)
        # Handle wraparound at ±180°
        angle_diffs = np.where(angle_diffs > 180, angle_diffs - 360, angle_diffs)
        angle_diffs = np.where(angle_diffs < -180, angle_diffs + 360, angle_diffs)
        total_rotation = float(np.sum(np.abs(angle_diffs)))

        return {
            'angle_at_apex': angle_at_apex,
            'total_rotation': total_rotation
        }

    def _compute_confidence_features(self, reach_df: pd.DataFrame) -> Dict:
        """Compute DLC confidence metrics for the reach."""

        rh_likelihood = reach_df['RightHand_likelihood'].values

        # Remove NaNs
        valid_likelihood = rh_likelihood[~np.isnan(rh_likelihood)]

        if len(valid_likelihood) == 0:
            return {'mean_likelihood': None, 'frames_low_confidence': 0}

        mean_likelihood = float(valid_likelihood.mean())
        frames_low_confidence = int(np.sum(valid_likelihood < 0.5))

        return {
            'mean_likelihood': mean_likelihood,
            'frames_low_confidence': frames_low_confidence
        }

    def _compute_body_features_reach(
        self,
        df: pd.DataFrame,
        reach_df: pd.DataFrame,
        apex_frame: int,
        start_frame: int,
        ruler_pixels: float
    ) -> Dict:
        """
        Compute body/posture features at reach apex.

        Args:
            df: Full DLC dataframe
            reach_df: Reach-only dataframe
            apex_frame: Absolute apex frame index
            start_frame: Reach start frame (absolute)
            ruler_pixels: Pixels per ruler unit

        Returns:
            Dictionary of body features at apex
        """
        mm_per_pixel = self.RULER_MM / ruler_pixels if ruler_pixels > 0 else 0
        features = {}

        apex_row = df.iloc[apex_frame]
        start_row = df.iloc[start_frame]

        # Head width at apex
        if 'LeftEar_x' in df.columns and 'RightEar_x' in df.columns:
            if apex_row['LeftEar_likelihood'] > 0.7 and apex_row['RightEar_likelihood'] > 0.7:
                head_width_px = np.sqrt(
                    (apex_row['RightEar_x'] - apex_row['LeftEar_x'])**2 +
                    (apex_row['RightEar_y'] - apex_row['LeftEar_y'])**2
                )
                features['head_width_mm'] = float(head_width_px * mm_per_pixel)
            else:
                features['head_width_mm'] = None
        else:
            features['head_width_mm'] = None

        # Nose to slit distance at apex
        if 'Nose_x' in df.columns and 'BOXR_x' in df.columns:
            if apex_row['Nose_likelihood'] > 0.7 and apex_row['BOXR_likelihood'] > 0.7:
                distance_px = np.sqrt(
                    (apex_row['Nose_x'] - apex_row['BOXR_x'])**2 +
                    (apex_row['Nose_y'] - apex_row['BOXR_y'])**2
                )
                features['nose_to_slit_mm'] = float(distance_px * mm_per_pixel)
            else:
                features['nose_to_slit_mm'] = None
        else:
            features['nose_to_slit_mm'] = None

        # Head angle at apex
        if 'LeftEar_x' in df.columns and 'RightEar_x' in df.columns:
            if apex_row['LeftEar_likelihood'] > 0.7 and apex_row['RightEar_likelihood'] > 0.7:
                dx = apex_row['RightEar_x'] - apex_row['LeftEar_x']
                dy = apex_row['RightEar_y'] - apex_row['LeftEar_y']
                angle_apex = np.arctan2(dy, dx) * 180 / np.pi
                features['head_angle_deg'] = float(angle_apex)

                # Head angle change from start to apex
                if start_row['LeftEar_likelihood'] > 0.7 and start_row['RightEar_likelihood'] > 0.7:
                    dx_start = start_row['RightEar_x'] - start_row['LeftEar_x']
                    dy_start = start_row['RightEar_y'] - start_row['LeftEar_y']
                    angle_start = np.arctan2(dy_start, dx_start) * 180 / np.pi
                    angle_change = angle_apex - angle_start
                    # Handle wraparound
                    if angle_change > 180:
                        angle_change -= 360
                    elif angle_change < -180:
                        angle_change += 360
                    features['head_angle_change'] = float(angle_change)
                else:
                    features['head_angle_change'] = None
            else:
                features['head_angle_deg'] = None
                features['head_angle_change'] = None
        else:
            features['head_angle_deg'] = None
            features['head_angle_change'] = None

        return features

    def _compute_body_features_segment(
        self,
        df: pd.DataFrame,
        start_frame: int,
        end_frame: int,
        ruler_pixels: float
    ) -> Dict:
        """
        Compute body/posture features for a segment.

        Args:
            df: Full DLC dataframe
            start_frame: Start frame of segment
            end_frame: LAST frame of the segment, included (reach_file_segment_span; never the reaches file's stored end)
            ruler_pixels: Pixels per ruler unit for this segment

        Returns:
            Dictionary of body feature values
        """
        seg_df = df.iloc[start_frame:end_frame + 1]
        mm_per_pixel = self.RULER_MM / ruler_pixels if ruler_pixels > 0 else 0

        features = {}

        # Head width (LeftEar to RightEar distance) - proxy for mouse size
        if 'LeftEar_x' in seg_df.columns and 'RightEar_x' in seg_df.columns:
            # Only use high-confidence frames
            good_frames = (seg_df['LeftEar_likelihood'] > 0.7) & (seg_df['RightEar_likelihood'] > 0.7)
            if good_frames.any():
                head_widths = np.sqrt(
                    (seg_df.loc[good_frames, 'RightEar_x'] - seg_df.loc[good_frames, 'LeftEar_x'])**2 +
                    (seg_df.loc[good_frames, 'RightEar_y'] - seg_df.loc[good_frames, 'LeftEar_y'])**2
                ) * mm_per_pixel
                features['mean_head_width_mm'] = float(head_widths.mean()) if len(head_widths) > 0 else None
            else:
                features['mean_head_width_mm'] = None
        else:
            features['mean_head_width_mm'] = None

        # Distance from nose to slit (BOXR) - how close to tray
        if 'Nose_x' in seg_df.columns and 'BOXR_x' in seg_df.columns:
            good_frames = (seg_df['Nose_likelihood'] > 0.7) & (seg_df['BOXR_likelihood'] > 0.7)
            if good_frames.any():
                distances = np.sqrt(
                    (seg_df.loc[good_frames, 'Nose_x'] - seg_df.loc[good_frames, 'BOXR_x'])**2 +
                    (seg_df.loc[good_frames, 'Nose_y'] - seg_df.loc[good_frames, 'BOXR_y'])**2
                ) * mm_per_pixel
                features['mean_nose_to_slit_mm'] = float(distances.mean()) if len(distances) > 0 else None
            else:
                features['mean_nose_to_slit_mm'] = None
        else:
            features['mean_nose_to_slit_mm'] = None

        # Nose height (Y position) - postural measure
        if 'Nose_y' in seg_df.columns:
            good_frames = seg_df['Nose_likelihood'] > 0.7
            if good_frames.any():
                features['mean_nose_height'] = float(seg_df.loc[good_frames, 'Nose_y'].mean())
            else:
                features['mean_nose_height'] = None
        else:
            features['mean_nose_height'] = None

        # Head angle (ear-ear line relative to horizontal)
        if 'LeftEar_x' in seg_df.columns and 'RightEar_x' in seg_df.columns:
            good_frames = (seg_df['LeftEar_likelihood'] > 0.7) & (seg_df['RightEar_likelihood'] > 0.7)
            if good_frames.any():
                dx = seg_df.loc[good_frames, 'RightEar_x'] - seg_df.loc[good_frames, 'LeftEar_x']
                dy = seg_df.loc[good_frames, 'RightEar_y'] - seg_df.loc[good_frames, 'LeftEar_y']
                angles = np.arctan2(dy, dx) * 180 / np.pi
                features['mean_head_angle_deg'] = float(angles.mean()) if len(angles) > 0 else None
                features['head_angle_variance'] = float(angles.var()) if len(angles) > 1 else None
            else:
                features['mean_head_angle_deg'] = None
                features['head_angle_variance'] = None
        else:
            features['mean_head_angle_deg'] = None
            features['head_angle_variance'] = None

        # Nose position variance (postural stability)
        if 'Nose_x' in seg_df.columns and 'Nose_y' in seg_df.columns:
            good_frames = seg_df['Nose_likelihood'] > 0.7
            if good_frames.any() and good_frames.sum() > 1:
                nose_x_var = seg_df.loc[good_frames, 'Nose_x'].var()
                nose_y_var = seg_df.loc[good_frames, 'Nose_y'].var()
                features['nose_position_variance'] = float(nose_x_var + nose_y_var)
            else:
                features['nose_position_variance'] = None
        else:
            features['nose_position_variance'] = None

        return features

    def _compute_attention_score(
        self,
        df: pd.DataFrame,
        start_frame: int,
        end_frame: int
    ) -> Optional[float]:
        """
        Compute attention score for a segment.

        Attention score = percentage of frames where mouse is attending to tray.
        From old ASPA: frames where Nose is visible and positioned at the tray.

        Uses BOXR (box right edge) as reference point since it's stationary.

        Args:
            df: Full DLC dataframe
            start_frame: Start frame of segment
            end_frame: LAST frame of the segment, included (reach_file_segment_span; never the reaches file's stored end)

        Returns:
            Attention score as percentage (0-100), or None if cannot compute
        """
        seg_df = df.iloc[start_frame:end_frame + 1]

        # Get reference Y position from BOXR (stationary box point)
        if 'BOXR_y' not in seg_df.columns:
            return None

        ref_y = seg_df['BOXR_y'].median()
        if pd.isna(ref_y):
            return None

        # Count frames where nose is attending (high confidence + near tray)
        # Criteria from old ASPA:
        # - Nose_likelihood > 0.9 (high confidence)
        # - Nose_y > ref_y - 80 (nose positioned below reference - at the tray)
        attending_frames = seg_df[
            (seg_df['Nose_likelihood'] > 0.9) &
            (seg_df['Nose_y'] > ref_y - 80)
        ].shape[0]

        total_frames = len(seg_df)

        if total_frames == 0:
            return None

        attention_score = (attending_frames / total_frames) * 100.0
        return float(attention_score)

    def _compute_temporal_context(
        self,
        seg_first: int,
        seg_last: int,
        reaches: List[Dict]
    ) -> Dict:
        """
        Compute temporal context features for a segment.

        Args:
            seg_first: the pellet's first frame
            seg_last: the pellet's LAST frame, included (reach_file_segment_span:
                never the reaches file's stored end, which is the next pellet's
                first frame)
            reaches: List of reach dicts

        Returns:
            Dict with temporal context features. Every value is frames divided by
            this video's frame rate; with no rate they are all None.
        """
        features = {}
        fps = self.frame_rate
        if fps is None:
            return {'segment_duration_sec': None, 'time_to_first_reach_sec': None,
                    'time_to_outcome_sec': None, 'mean_inter_reach_interval_sec': None}

        start_frame = seg_first

        # Segment duration: the frames the pellet holds, first and last included.
        segment_frames = frames_in(seg_first, seg_last)
        features['segment_duration_sec'] = float(segment_frames / fps)

        # Time to first reach
        if reaches:
            first_reach_frame = reaches[0]['start_frame']
            time_to_first = (first_reach_frame - start_frame) / fps
            features['time_to_first_reach_sec'] = float(time_to_first)
        else:
            features['time_to_first_reach_sec'] = None

        # Time to outcome (assume outcome happens at segment end)
        features['time_to_outcome_sec'] = features['segment_duration_sec']

        # Inter-reach intervals
        if len(reaches) >= 2:
            intervals = []
            for i in range(1, len(reaches)):
                prev_end = reaches[i-1]['end_frame']
                curr_start = reaches[i]['start_frame']
                interval_frames = curr_start - prev_end
                intervals.append(interval_frames / fps)

            features['mean_inter_reach_interval_sec'] = float(np.mean(intervals))
        else:
            features['mean_inter_reach_interval_sec'] = None

        return features

    def _compute_pellet_positioning(
        self,
        df: pd.DataFrame,
        start_frame: int,
        first_reach_start: Optional[int],
        ruler_pixels: float,
        seg_last: Optional[int] = None,
    ) -> Dict:
        """
        Compute pellet positioning metrics before first interaction.

        Measures how ideally positioned the pellet is relative to the slit opening
        before the mouse first reaches. Accounts for tray movements.

        Args:
            df: Full DLC dataframe
            start_frame: Segment start frame
            first_reach_start: Frame of first reach, or None if no reaches
            ruler_pixels: Ruler size in pixels
            seg_last: the segment's LAST frame, included (reach_file_segment_span);
                bounds the 30-frame window of a segment with no reaches

        Returns:
            Dict with pellet positioning features
        """
        features = {}
        mm_per_pixel = self.RULER_MM / ruler_pixels if ruler_pixels > 0 else 0

        # The assessment window, first and last frame both included (the one
        # frame convention, causal_review_io.reach_file_segment_span): the
        # frames BEFORE the first reach -- it ends at the frame before the
        # reach's start, because the start frame is already the reach -- or,
        # with no reach, the segment's first 30 frames. Before extractor 2.6.0
        # it took in the first reach's start frame, and the no-reach window was
        # 31 frames and could run past the segment into the next pellet.
        if first_reach_start is not None:
            end_assessment = first_reach_start - 1
        else:
            end_assessment = start_frame + 30 - 1
            if seg_last is not None:
                end_assessment = min(end_assessment, seg_last)
        end_assessment = min(end_assessment, len(df) - 1)

        # Empty when the first reach starts on the segment's first frame: no
        # frame comes before it, and the values below are then None.
        assessment_df = df.iloc[start_frame:end_assessment + 1]

        # Need pellet position and box opening (BOXR)
        if 'Pellet_x' not in assessment_df.columns or 'BOXR_x' not in assessment_df.columns:
            features['pellet_position_idealness'] = None
            features['pellet_lateral_offset_mm'] = None
            features['pellet_depth_offset_mm'] = None
            return features

        # Filter for good pellet tracking
        good_pellet = assessment_df['Pellet_likelihood'] > 0.7
        if not good_pellet.any():
            features['pellet_position_idealness'] = None
            features['pellet_lateral_offset_mm'] = None
            features['pellet_depth_offset_mm'] = None
            return features

        # Get pellet position (median over assessment period)
        pellet_x = assessment_df.loc[good_pellet, 'Pellet_x'].median()
        pellet_y = assessment_df.loc[good_pellet, 'Pellet_y'].median()

        # Get slit opening position (BOXR = right edge of box/slit)
        boxr_x = assessment_df['BOXR_x'].median()
        boxr_y = assessment_df['BOXR_y'].median()

        if pd.isna(pellet_x) or pd.isna(pellet_y) or pd.isna(boxr_x) or pd.isna(boxr_y):
            features['pellet_position_idealness'] = None
            features['pellet_lateral_offset_mm'] = None
            features['pellet_depth_offset_mm'] = None
            return features

        # Lateral offset (Y direction in image - perpendicular to reach direction)
        lateral_offset_px = abs(pellet_y - boxr_y)
        features['pellet_lateral_offset_mm'] = float(lateral_offset_px * mm_per_pixel)

        # Depth offset (X direction - along reach direction)
        # Ideal pellet is slightly past the slit (reachable but not too far)
        # Typical ideal range: 20-40 pixels past BOXR
        depth_offset_px = pellet_x - boxr_x
        ideal_depth_px = 30  # Middle of ideal range
        depth_deviation_px = abs(depth_offset_px - ideal_depth_px)
        features['pellet_depth_offset_mm'] = float(depth_deviation_px * mm_per_pixel)

        # Idealness score (0-1): Combined metric
        # Penalize lateral and depth deviations
        # Perfect position: lateral=0, depth=30px
        lateral_penalty = min(lateral_offset_px / 50, 1.0)  # Full penalty at 50px off
        depth_penalty = min(depth_deviation_px / 40, 1.0)   # Full penalty at 40px off ideal

        idealness = 1.0 - (0.6 * lateral_penalty + 0.4 * depth_penalty)
        features['pellet_position_idealness'] = float(max(0.0, idealness))

        return features

    def _compute_quality_metrics(
        self,
        df: pd.DataFrame,
        start_frame: int,
        end_frame: int
    ) -> Dict:
        """
        Compute data quality metrics for a segment.

        Args:
            df: Full DLC dataframe
            start_frame: Segment start frame
            end_frame: LAST frame of the segment, included (reach_file_segment_span; never the reaches file's stored end)

        Returns:
            Dict with quality metrics
        """
        features = {}
        seg_df = df.iloc[start_frame:end_frame + 1]

        # Get all likelihood columns
        likelihood_cols = [col for col in seg_df.columns if col.endswith('_likelihood')]

        if not likelihood_cols:
            features['mean_tracking_quality'] = None
            features['tracking_dropout_frames'] = 0
            return features

        # Mean tracking quality across all bodyparts
        all_likelihoods = seg_df[likelihood_cols].values.flatten()
        features['mean_tracking_quality'] = float(np.mean(all_likelihoods))

        # Count frames where ANY tracked bodypart has low confidence
        frame_min_likelihood = seg_df[likelihood_cols].min(axis=1)
        dropout_frames = (frame_min_likelihood < 0.5).sum()
        features['tracking_dropout_frames'] = int(dropout_frames)

        return features

    # ------------------------------------------------------------------
    # Extended (v2) per-reach kinematic features.
    # See docs/REACH_KINEMATIC_DATA_DICTIONARY.md for the full spec.
    # ------------------------------------------------------------------

    PAW_POINTS = ('RightHand', 'RHLeft', 'RHRight', 'RHOut')
    PAW_COL_PREFIX = {
        'RightHand': 'righthand',
        'RHLeft': 'rhleft',
        'RHRight': 'rhright',
        'RHOut': 'rhout',
    }

    def _paw_trajectory_features(
        self,
        df: pd.DataFrame,
        paw_point: str,
        start_frame: int,
        end_frame: int,
        ruler_pixels: float,
        other_reaches: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, Optional[float]]:
        """
        Compute the per-paw-point trajectory feature group on the anchored,
        nose-relative path (anchored_hand_path: a reach starts and ends at the nose,
        so the hidden frames at each end belong to its path). Image y increases
        downward, so reach extension out through the slit produces y > 0 in
        nose-relative coords. With no anchor the path measures are empty; the apex,
        extension, peak speed and apex speed need only detected frames, so they are
        still given.
        """
        prefix = self.PAW_COL_PREFIX[paw_point]
        mm_per_px = self.RULER_MM / ruler_pixels if ruler_pixels and ruler_pixels > 0 else 0.0

        path = anchored_hand_path(df, paw_point, start_frame, end_frame, other_reaches)
        x, y = path.nose_relative()
        pre_x, pre_y, post_x, post_y = x[0], y[0], x[-1], y[-1]

        out: Dict[str, Optional[float]] = {}

        # Per-point apex: real frame within reach with maximum nose-relative y.
        real_y = y[1:-1]
        if real_y.size > 0 and not np.all(np.isnan(real_y)):
            apex_idx_real = int(np.nanargmax(real_y))
            apex_frame = int(start_frame + apex_idx_real)
            ext_px = float(real_y[apex_idx_real])
        else:
            apex_idx_real = None
            apex_frame = None
            ext_px = None

        out[f'{prefix}_apex_frame'] = apex_frame
        out[f'{prefix}_extension_past_nose_px'] = ext_px
        out[f'{prefix}_extension_past_nose_mm'] = ext_px * mm_per_px if ext_px is not None else None

        # Peak and apex speed, from steps between two detected frames only: the anchor
        # steps measure geometry, not how fast the hand moved (anchored_path.tracked_steps).
        # tracked[i] is the step leaving detected frame i, so an apex on the last
        # detected frame has no speed.
        # Read through repeated frames (anchored_path: REPEATED FRAMES).
        sx, sy = fill_repeated_frames(x, y)
        tracked = tracked_steps(np.sqrt(np.diff(sx) ** 2 + np.diff(sy) ** 2))
        peak_speed = float(np.nanmax(tracked)) if tracked.size and not np.all(np.isnan(tracked)) else None
        apex_speed = None
        if apex_idx_real is not None and apex_idx_real < tracked.size and not np.isnan(tracked[apex_idx_real]):
            apex_speed = float(tracked[apex_idx_real])
        out[f'{prefix}_peak_speed_px_per_frame'] = peak_speed
        out[f'{prefix}_peak_speed_mm_per_frame'] = peak_speed * mm_per_px if peak_speed is not None else None
        out[f'{prefix}_apex_speed_px_per_frame'] = apex_speed
        out[f'{prefix}_apex_speed_mm_per_frame'] = apex_speed * mm_per_px if apex_speed is not None else None

        if not path.ok:
            for name in ('total_path_px', 'total_path_mm', 'lateral_spread_px', 'lateral_spread_mm',
                         'swept_area_px2', 'swept_area_mm2', 'path_directness', 'motion_smoothness',
                         'lateral_deviation_px', 'lateral_deviation_mm',
                         'mean_speed_px_per_frame', 'mean_speed_mm_per_frame'):
                out[f'{prefix}_{name}'] = None
            return out

        # Frame-to-frame segment lengths on the augmented trajectory.
        dx = np.diff(x)
        dy = np.diff(y)
        seg_len = np.sqrt(dx ** 2 + dy ** 2)
        path_px = float(np.nansum(seg_len)) if seg_len.size else 0.0
        out[f'{prefix}_total_path_px'] = path_px if seg_len.size else None
        out[f'{prefix}_total_path_mm'] = path_px * mm_per_px if seg_len.size else None

        # Lateral spread = max(x) - min(x) on the augmented trajectory.
        if x.size > 1 and not np.all(np.isnan(x)):
            spread_px = float(np.nanmax(x) - np.nanmin(x))
        else:
            spread_px = None
        out[f'{prefix}_lateral_spread_px'] = spread_px
        out[f'{prefix}_lateral_spread_mm'] = spread_px * mm_per_px if spread_px is not None else None

        # Swept area: shoelace polygon on valid points.
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() >= 3:
            xv = x[valid]
            yv = y[valid]
            area_px = 0.5 * abs(
                np.dot(xv, np.roll(yv, 1)) - np.dot(yv, np.roll(xv, 1))
            )
            out[f'{prefix}_swept_area_px2'] = float(area_px)
            out[f'{prefix}_swept_area_mm2'] = float(area_px * (mm_per_px ** 2))
        else:
            out[f'{prefix}_swept_area_px2'] = None
            out[f'{prefix}_swept_area_mm2'] = None

        # Path directness = straight-line(pre, post) / total path length.
        straight_px = float(np.sqrt((post_x - pre_x) ** 2 + (post_y - pre_y) ** 2))
        if path_px > 0:
            out[f'{prefix}_path_directness'] = float(straight_px / path_px)
        else:
            out[f'{prefix}_path_directness'] = None

        # Motion smoothness = 1 / (1 + mean |jerk|), where jerk is the third diff,
        # read through repeated frames like the speeds above.
        if x.size >= 4:
            jx = np.diff(np.diff(np.diff(sx)))
            jy = np.diff(np.diff(np.diff(sy)))
            jmag = np.sqrt(jx ** 2 + jy ** 2)
            mean_jerk = float(np.nanmean(jmag)) if jmag.size and not np.all(np.isnan(jmag)) else None
            if mean_jerk is not None:
                out[f'{prefix}_motion_smoothness'] = 1.0 / (1.0 + mean_jerk)
            else:
                out[f'{prefix}_motion_smoothness'] = None
        else:
            out[f'{prefix}_motion_smoothness'] = None

        # Lateral deviation: max perpendicular distance from any trajectory point
        # to the synthetic-pre to synthetic-post line.
        if straight_px > 0 and valid.any():
            ax_, ay_ = post_x - pre_x, post_y - pre_y
            cross = (x - pre_x) * ay_ - (y - pre_y) * ax_
            perp = np.abs(cross) / straight_px
            max_perp = float(np.nanmax(perp)) if not np.all(np.isnan(perp)) else None
        else:
            max_perp = None
        out[f'{prefix}_lateral_deviation_px'] = max_perp
        out[f'{prefix}_lateral_deviation_mm'] = max_perp * mm_per_px if max_perp is not None else None

        # Mean speed = path_length / number_of_inter_frame_segments: the whole trip.
        if seg_len.size > 0 and not np.all(np.isnan(seg_len)):
            mean_speed = float(np.nansum(seg_len) / seg_len.size)
        else:
            mean_speed = None
        out[f'{prefix}_mean_speed_px_per_frame'] = mean_speed
        out[f'{prefix}_mean_speed_mm_per_frame'] = mean_speed * mm_per_px if mean_speed is not None else None

        return out

    def _cross_paw_timing(
        self,
        per_point_apex_frames: Dict[str, Optional[int]],
        df: pd.DataFrame,
        start_frame: int,
        end_frame: int,
        other_reaches: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, Optional[float]]:
        """Cross-paw apex timing and velocity-profile coordination."""
        out: Dict[str, Optional[float]] = {}

        valid = {p: f for p, f in per_point_apex_frames.items() if f is not None}
        if len(valid) >= 2:
            frames = list(valid.values())
            out['paw_apex_lead_frames'] = int(max(frames) - min(frames))
            leading_pt = min(valid, key=valid.get)
            out['paw_leading_point'] = self.PAW_COL_PREFIX[leading_pt]
        else:
            out['paw_apex_lead_frames'] = None
            out['paw_leading_point'] = None

        # Velocity-correlation: mean pairwise Pearson r of frame-to-frame speed
        # series across the four paw points, on the anchored paths: speed is about
        # where the paw is, so the steps to and from the nose count. Read through
        # repeated frames: otherwise every point's speed drops to nothing on the same
        # repeated frames, and the points agree about the repetition, not the paw.
        speed_series = []
        for p in self.PAW_POINTS:
            path = anchored_hand_path(df, p, start_frame, end_frame, other_reaches)
            if not path.ok:
                continue
            px, py = fill_repeated_frames(*path.nose_relative())
            sp = np.sqrt(np.diff(px) ** 2 + np.diff(py) ** 2)
            speed_series.append(sp)

        if len(speed_series) >= 2 and all(s.size >= 2 for s in speed_series):
            import itertools
            rs = []
            for a, b in itertools.combinations(speed_series, 2):
                m = ~(np.isnan(a) | np.isnan(b))
                if m.sum() >= 2:
                    sa = a[m]
                    sb = b[m]
                    if sa.std() > 0 and sb.std() > 0:
                        rs.append(float(np.corrcoef(sa, sb)[0, 1]))
            out['paw_velocity_correlation'] = float(np.mean(rs)) if rs else None
        else:
            out['paw_velocity_correlation'] = None

        return out

    def _paw_shape_features(
        self,
        df: pd.DataFrame,
        start_frame: int,
        apex_frame: Optional[int],
        end_frame: int,
        interaction_frame: Optional[int],
        ruler_pixels: float,
    ) -> Dict[str, Optional[float]]:
        """
        Inter-paw geometry: paw_width_proxy (RHLeft<->RHRight),
        paw_outline_area (4-point polygon, ordered by angle around centroid),
        paw_spread_max (max of all 6 pairwise distances).

        Each measure summarised at start/apex/end/contact and as max/min/mean/range
        over the reach. Detected frames only: these are distances between hand points,
        the shape of the paw and not where it is, and at an anchor every point is in one
        place, which would read as a paw of zero width (see anchored_path).
        """
        prefix_map = {
            'paw_width_proxy': ('px', 'mm', 1),
            'paw_outline_area': ('px2', 'mm2', 2),
            'paw_spread_max': ('px', 'mm', 1),
        }
        out: Dict[str, Optional[float]] = {}

        seg = df.iloc[start_frame:end_frame + 1]
        n = len(seg)
        if n == 0:
            for measure, (raw_u, mm_u, _) in prefix_map.items():
                for sfx in ('at_start', 'at_apex', 'at_end', 'at_contact', 'max', 'min', 'mean', 'range'):
                    out[f'{measure}_{sfx}_{raw_u}'] = None
                    out[f'{measure}_{sfx}_{mm_u}'] = None
            return out

        mm_per_px = self.RULER_MM / ruler_pixels if ruler_pixels and ruler_pixels > 0 else 0.0

        # Per-frame width proxy: distance(RHLeft, RHRight)
        width = np.sqrt(
            (seg['RHLeft_x'].values - seg['RHRight_x'].values) ** 2
            + (seg['RHLeft_y'].values - seg['RHRight_y'].values) ** 2
        )

        # Per-frame paw spread max (max pairwise distance among the 4 points).
        import itertools
        pts = [(seg[f'{p}_x'].values, seg[f'{p}_y'].values) for p in self.PAW_POINTS]
        pair_dists = []
        for (ax, ay), (bx, by) in itertools.combinations(pts, 2):
            pair_dists.append(np.sqrt((ax - bx) ** 2 + (ay - by) ** 2))
        spread = np.nanmax(np.stack(pair_dists, axis=0), axis=0)

        # Per-frame outline area: shoelace polygon over the 4 paw points,
        # ordered by angle around their per-frame centroid.
        outline = np.full(n, np.nan)
        all_x = np.stack([p[0] for p in pts], axis=0)  # (4, n)
        all_y = np.stack([p[1] for p in pts], axis=0)
        for i in range(n):
            xi = all_x[:, i]
            yi = all_y[:, i]
            if np.any(np.isnan(xi)) or np.any(np.isnan(yi)):
                continue
            cx = xi.mean()
            cy = yi.mean()
            ang = np.arctan2(yi - cy, xi - cx)
            order = np.argsort(ang)
            xo = xi[order]
            yo = yi[order]
            outline[i] = 0.5 * abs(
                np.dot(xo, np.roll(yo, 1)) - np.dot(yo, np.roll(xo, 1))
            )

        def _frame_idx_relative(absolute_frame: Optional[int]) -> Optional[int]:
            if absolute_frame is None:
                return None
            idx = absolute_frame - start_frame
            if 0 <= idx < n:
                return idx
            return None

        anchors = {
            'at_start': 0,
            'at_apex': _frame_idx_relative(apex_frame),
            'at_end': n - 1,
            'at_contact': _frame_idx_relative(interaction_frame),
        }

        def _summarize(measure: str, arr: np.ndarray, raw_u: str, mm_u: str, exp: int):
            mm_factor = mm_per_px ** exp
            for sfx, idx in anchors.items():
                if idx is None or idx >= arr.size:
                    out[f'{measure}_{sfx}_{raw_u}'] = None
                    out[f'{measure}_{sfx}_{mm_u}'] = None
                else:
                    v = arr[idx]
                    if np.isnan(v):
                        out[f'{measure}_{sfx}_{raw_u}'] = None
                        out[f'{measure}_{sfx}_{mm_u}'] = None
                    else:
                        out[f'{measure}_{sfx}_{raw_u}'] = float(v)
                        out[f'{measure}_{sfx}_{mm_u}'] = float(v * mm_factor)
            if arr.size and not np.all(np.isnan(arr)):
                vmax = float(np.nanmax(arr))
                vmin = float(np.nanmin(arr))
                vmean = float(np.nanmean(arr))
                out[f'{measure}_max_{raw_u}'] = vmax
                out[f'{measure}_max_{mm_u}'] = vmax * mm_factor
                out[f'{measure}_min_{raw_u}'] = vmin
                out[f'{measure}_min_{mm_u}'] = vmin * mm_factor
                out[f'{measure}_mean_{raw_u}'] = vmean
                out[f'{measure}_mean_{mm_u}'] = vmean * mm_factor
                out[f'{measure}_range_{raw_u}'] = vmax - vmin
                out[f'{measure}_range_{mm_u}'] = (vmax - vmin) * mm_factor
            else:
                for stat in ('max', 'min', 'mean', 'range'):
                    out[f'{measure}_{stat}_{raw_u}'] = None
                    out[f'{measure}_{stat}_{mm_u}'] = None

        _summarize('paw_width_proxy', width, 'px', 'mm', 1)
        _summarize('paw_outline_area', outline, 'px2', 'mm2', 2)
        _summarize('paw_spread_max', spread, 'px', 'mm', 1)

        return out

    def _paw_visibility_features(
        self,
        df: pd.DataFrame,
        start_frame: int,
        apex_frame: Optional[int],
        end_frame: int,
        interaction_frame: Optional[int],
    ) -> Dict[str, Optional[float]]:
        """
        Detected frames only: this is how well each point was seen, and nobody
        saw the hand at an anchor (see anchored_path).

        Per-paw-point likelihood profile across the reach. Likelihood is
        dimensionless (0-1); reported as visibility because dropouts often
        carry behavioural signal (rotation, grasp closure, occlusion).
        """
        seg = df.iloc[start_frame:end_frame + 1]
        n = len(seg)
        out: Dict[str, Optional[float]] = {}

        def _frame_idx_relative(absolute_frame: Optional[int]) -> Optional[int]:
            if absolute_frame is None:
                return None
            idx = absolute_frame - start_frame
            if 0 <= idx < n:
                return idx
            return None

        anchors = {
            'at_start': 0 if n > 0 else None,
            'at_apex': _frame_idx_relative(apex_frame),
            'at_end': (n - 1) if n > 0 else None,
            'at_contact': _frame_idx_relative(interaction_frame),
        }

        for paw in self.PAW_POINTS:
            prefix = self.PAW_COL_PREFIX[paw]
            lk = seg[f'{paw}_likelihood'].values

            for sfx, idx in anchors.items():
                if idx is None or idx >= lk.size or np.isnan(lk[idx]):
                    out[f'{prefix}_visibility_{sfx}'] = None
                else:
                    out[f'{prefix}_visibility_{sfx}'] = float(lk[idx])

            if lk.size and not np.all(np.isnan(lk)):
                out[f'{prefix}_visibility_max'] = float(np.nanmax(lk))
                out[f'{prefix}_visibility_min'] = float(np.nanmin(lk))
                out[f'{prefix}_visibility_mean'] = float(np.nanmean(lk))
                out[f'{prefix}_visibility_range'] = float(np.nanmax(lk) - np.nanmin(lk))
            else:
                out[f'{prefix}_visibility_max'] = None
                out[f'{prefix}_visibility_min'] = None
                out[f'{prefix}_visibility_mean'] = None
                out[f'{prefix}_visibility_range'] = None

        # Aggregate: frames where the minimum likelihood across all 4 paw points < 0.5.
        if n > 0:
            paw_lk = np.stack([seg[f'{p}_likelihood'].values for p in self.PAW_POINTS], axis=0)
            min_per_frame = np.nanmin(paw_lk, axis=0)
            out['frames_any_paw_low_confidence'] = int(np.nansum(min_per_frame < 0.5))
        else:
            out['frames_any_paw_low_confidence'] = 0

        return out

    def _tray_contact_duration(
        self,
        df: pd.DataFrame,
        start_frame: int,
        end_frame: int,
    ) -> Optional[int]:
        """
        Detected frames only: this reads the pellet and how well the wrist was seen,
        never where the wrist was (see anchored_path).

        Count of frames within the reach window where pellet/tray motion is
        detected while the wrist (RightHand) is not confidently tracked.

        Mirrors ASPA's tray_motion: pellet x rolling-std > 2 px AND wrist
        likelihood < 0.5 AND pillar likelihood < 0.5.
        """
        seg = df.iloc[start_frame:end_frame + 1]
        if len(seg) < 4:
            return 0

        try:
            std_x = seg['Pellet_x'].rolling(4).std().values
            motion = (
                (std_x > 2)
                & (seg['Pillar_likelihood'].values < 0.5)
                & (seg['RightHand_likelihood'].values < 0.5)
            )
            return int(np.nansum(motion))
        except KeyError:
            return None

    def _extended_features(
        self,
        df: pd.DataFrame,
        start_frame: int,
        apex_frame: Optional[int],
        end_frame: int,
        interaction_frame: Optional[int],
        ruler_pixels: float,
        other_reaches: Optional[List[Tuple[int, int]]] = None,
        window: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Optional[float]]:
        """Run all extended-feature groups and return a flat dict."""
        ext: Dict[str, Optional[float]] = {}

        # How this reach's two anchors were placed, so an anchor that came from a
        # stand-in frame, or that does not exist, is visible on the row itself.
        _anchors = anchored_hand_path(df, 'RightHand', start_frame, end_frame, other_reaches)
        ext['anchor_start_source'] = _anchors.start_source
        ext['anchor_end_source'] = _anchors.end_source
        ext['anchor_start_in_neighbour_reach'] = _anchors.start_in_neighbour
        ext['anchor_end_in_neighbour_reach'] = _anchors.end_in_neighbour

        # Per-paw-point trajectory features (4 points x ~14 columns each)
        per_point_apex: Dict[str, Optional[int]] = {}
        for p in self.PAW_POINTS:
            point_features = self._paw_trajectory_features(
                df, p, start_frame, end_frame, ruler_pixels, other_reaches
            )
            ext.update(point_features)
            per_point_apex[p] = point_features[f'{self.PAW_COL_PREFIX[p]}_apex_frame']

        # Cross-paw timing and coordination
        ext.update(self._cross_paw_timing(per_point_apex, df, start_frame, end_frame, other_reaches))

        # Inter-paw shape proxies
        ext.update(self._paw_shape_features(
            df, start_frame, apex_frame, end_frame, interaction_frame, ruler_pixels
        ))

        # Per-paw visibility profile
        ext.update(self._paw_visibility_features(
            df, start_frame, apex_frame, end_frame, interaction_frame
        ))

        # Tray contact
        ext['tray_contact_duration_frames'] = self._tray_contact_duration(
            df, start_frame, end_frame
        )

        # An earlier swipe-measure definition, reproduced for continuity with
        # analyses built on it (legacy_swipe.py says what is the same and what is
        # not). Needs the pellet window: its slit zone and threshold line are set
        # from the window, not from the reach.
        if window is not None:
            ext.update(legacy_swipe_measures(
                df, start_frame, end_frame, window[0], window[1], self.frame_rate))

        return ext

    def _compute_summary(self, segment_features: List[SegmentFeatures]) -> Dict:
        """Compute summary statistics across all reaches."""

        all_reaches = []
        causal_reaches = []

        for seg in segment_features:
            for reach in seg.reaches:
                all_reaches.append(reach)
                if reach.causal_reach:
                    causal_reaches.append(reach)

        if len(all_reaches) == 0:
            return {}

        # Collect features
        extents = [r.max_extent_mm for r in all_reaches if r.max_extent_mm is not None]
        durations = [r.duration_frames for r in all_reaches]
        velocities = [r.peak_velocity_px_per_frame for r in all_reaches if r.peak_velocity_px_per_frame is not None]

        # Collect attention scores
        attention_scores = [seg.attention_score for seg in segment_features if seg.attention_score is not None]

        summary = {
            'total_reaches': len(all_reaches),
            'causal_reaches': len(causal_reaches),
            'mean_extent_mm': float(np.mean(extents)) if extents else None,
            'mean_duration_frames': float(np.mean(durations)) if durations else None,
            'mean_peak_velocity': float(np.mean(velocities)) if velocities else None,
            'mean_attention_score': float(np.mean(attention_scores)) if attention_scores else None,
        }

        # Outcome breakdown
        outcome_counts = {}
        for seg in segment_features:
            outcome = seg.outcome
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        summary['outcome_counts'] = outcome_counts

        return summary

    def _load_dlc(self, dlc_path: Path) -> pd.DataFrame:
        """Load DLC data and flatten column names."""
        # Try HDF5 first (superior format - faster, smaller), fall back to CSV
        try:
            df = pd.read_hdf(dlc_path)
            df.columns = ['_'.join(col[1:]) for col in df.columns]
            return df
        except Exception as hdf5_error:
            # Fall back to CSV if HDF5 fails (e.g., tables not installed)
            csv_path = dlc_path.with_suffix('.csv')
            if csv_path.exists():
                df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
                df.columns = ['_'.join(col[1:]) for col in df.columns]
                return df
            else:
                raise RuntimeError(
                    f"Could not load DLC data from HDF5 ({dlc_path.name}) or CSV ({csv_path.name}). "
                    f"HDF5 error: {hdf5_error}"
                )

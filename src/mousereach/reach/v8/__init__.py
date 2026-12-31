"""
Reach detection v8 -- pattern-discovery based reach detector.

Replaces the rules-based v7.x.x detector. GBM-on-per-frame-features
architecture with boundary sample weighting (BSW) at b1 w=0.8.

Production model trained on the full 47-video GT corpus (20 exhaustive
videos used for training, per the calibration convention). Holdout
generalization test passed (precision 84.8%, recall 91.8% on 328
exhaustive holdout reaches; boundary deltas median=0).

Operates at the WHOLE-VIDEO level (no segment knowledge). Each detected
reach is a (start_frame, end_frame) pair; reach assignment to segments
and pellets is the responsibility of the separate `assignment` algo.

The pipeline splits into four separate algorithms (segmentation, reach
detection, outcome, assignment); this is the reach detector. The holdout
test result and the calibration corpus + CV-fold definition are kept with
the calibration records, not in this repository.

Usage:
    from mousereach.reach.v8 import detect_reaches_v8
    from mousereach.reach.v8.features import load_dlc_h5
    dlc = load_dlc_h5("video_DLC.h5")
    reaches = detect_reaches_v8(dlc)
    # reaches is a list of (start_frame, end_frame) tuples
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import joblib

VERSION = "8.1.0"

# The optional rescue step (rescue.py): gives back reaches the standard
# post-processing rejects, by a rule on each rejected candidate. OFF by
# default; with it off the detector is, frame for frame, VERSION. Output made
# with it on is stamped RESCUE_VERSION instead (see active_version). The tool's
# declared reach version (pipeline.versions.code_stamped_versions) and the
# version floor stay at VERSION, so nothing already made is run again.
RESCUE_VERSION = "8.2.0"
DEFAULT_RESCUE_ENABLED = False
RESCUE_ENV = "MOUSEREACH_REACH_RESCUE"

# Default production model path. Resolved relative to this file so the
# package ships with the artifact and a custom path can be passed at
# runtime if needed.
# v8.1.0: recalibrated to the w=0.7 GBM retrained on DLC Model 4.0
# features (the locked 4.0 reach config). Reproduces its
# gen-20 scorecard exactly: classic [3693,48,63], topology 3688/37/16/17/3/8.
# 4.0-trained -> ships WITH the Model-4.0 DLC flip; the prior 3.1 model
# (v8.0.0_bsw_w0.8.joblib) stays in models/ for 3.1 inference.
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "v8.1.0_bsw_w0.7_model4.0.joblib"

# Production inference hyperparameters (BSW w=0.7 on Model 4.0; the prior 3.1
# config was w=0.8 -- see the DEFAULT_MODEL_PATH note above).
DEFAULT_THRESHOLD = 0.5
DEFAULT_MERGE_GAP = 0
DEFAULT_MIN_SPAN = 3

# v8.0.2 leading-trim postprocess defaults (calibrated for DLC Model 3.1).
# v8.1.0: recalibrated for DLC Model 4.0 (resnet101). Model 4.0's steadier
# tracking saturates the paw likelihood, so the 3.1-tuned floor (0.60/N3) under-trimmed
# reach edges on 4.0. Raised to 0.90/N2 per a gen-20 calibration sweep.
# On 4.0 this lifts causal recall 90.5% -> 97.0% and
# cuts false reaches 631 -> 183; on 3.1 it is causal-neutral but over-trims non-causal
# reaches, so this config ships WITH the Model-4.0 DLC flip, not before it.
# See postprocess.trim_leading_sustained_lk for the calibration evidence.
DEFAULT_TRIM_LK_THRESHOLD = 0.90
DEFAULT_TRIM_SUSTAIN_N = 2
DEFAULT_TRIM_ENABLED = True

# v8.0.3 apex-split postprocess defaults (calibrated).
# See postprocess.apex_split_at_trough for the calibration evidence.
DEFAULT_APEX_SPLIT_ENABLED = True
DEFAULT_APEX_SPLIT_PROMINENCE = 0.12
DEFAULT_APEX_SPLIT_DEPTH_MIN = 0.5
DEFAULT_APEX_SPLIT_PEAK2_REL_MAX = 0.85
DEFAULT_APEX_SPLIT_MIN_DISTANCE = 4

# v8.0.4 trailing-trim postprocess defaults (calibrated for DLC Model 3.1).
# v8.1.0: recalibrated to 0.90/N2 for Model 4.0, symmetric to the
# leading-trim (see above). Near-inert on 4.0 (it holds high lk through reach ends),
# but kept symmetric for consistency.
# See postprocess.trim_trailing_sustained_lk for the calibration evidence.
DEFAULT_TRAILING_TRIM_ENABLED = True
DEFAULT_TRAILING_TRIM_LK_THRESHOLD = 0.90
DEFAULT_TRAILING_TRIM_SUSTAIN_N = 2

_MODEL_CACHE = {}


def _load_model(model_path: Path):
    key = str(model_path)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    bundle = joblib.load(model_path)
    _MODEL_CACHE[key] = bundle
    return bundle


def rescue_selected(cfg: Optional[dict] = None) -> bool:
    """Whether the pipeline runs the optional rescue step: False unless the
    environment variable MOUSEREACH_REACH_RESCUE or the setting
    ``reach_detection.rescue`` says so (1 / true / yes / on). The environment
    variable wins. ``cfg`` is the ``reach_detection`` section, read from the
    settings when not given."""
    import os

    def truthy(v) -> bool:
        return str(v).strip().lower() in ("1", "true", "yes", "on")

    env = os.environ.get(RESCUE_ENV)
    if env is not None and str(env).strip() != "":
        return truthy(env)
    if cfg is None:
        try:
            from mousereach.config import lab_setting
            cfg = lab_setting("reach_detection", {})
        except Exception:
            cfg = {}
    if not isinstance(cfg, dict):
        return DEFAULT_RESCUE_ENABLED
    v = cfg.get("rescue")
    return DEFAULT_RESCUE_ENABLED if v is None else truthy(v)


def active_version(rescue_enabled: Optional[bool] = None) -> str:
    """The version stamped into output made with the rescue step on or off
    (None: off, the default)."""
    return RESCUE_VERSION if rescue_enabled else VERSION


def detect_reaches_v8(
    dlc_df,
    model_path: Optional[Path] = None,
    threshold: float = DEFAULT_THRESHOLD,
    merge_gap: int = DEFAULT_MERGE_GAP,
    min_span: int = DEFAULT_MIN_SPAN,
    leading_trim_enabled: bool = DEFAULT_TRIM_ENABLED,
    leading_trim_lk_threshold: float = DEFAULT_TRIM_LK_THRESHOLD,
    leading_trim_sustain_n: int = DEFAULT_TRIM_SUSTAIN_N,
    trailing_trim_enabled: bool = DEFAULT_TRAILING_TRIM_ENABLED,
    trailing_trim_lk_threshold: float = DEFAULT_TRAILING_TRIM_LK_THRESHOLD,
    trailing_trim_sustain_n: int = DEFAULT_TRAILING_TRIM_SUSTAIN_N,
    apex_split_enabled: bool = DEFAULT_APEX_SPLIT_ENABLED,
    apex_split_prominence: float = DEFAULT_APEX_SPLIT_PROMINENCE,
    apex_split_depth_min: float = DEFAULT_APEX_SPLIT_DEPTH_MIN,
    apex_split_peak2_rel_max: float = DEFAULT_APEX_SPLIT_PEAK2_REL_MAX,
    apex_split_min_distance: int = DEFAULT_APEX_SPLIT_MIN_DISTANCE,
    rescue_enabled: bool = DEFAULT_RESCUE_ENABLED,
    rescue_rule=None,
) -> List[Tuple[int, int]]:
    """Run the v8 production reach detector on a DLC trajectory dataframe.

    Parameters
    ----------
    dlc_df : pd.DataFrame
        DLC trajectories as loaded by `mousereach.reach.v8.features.load_dlc_h5`.
    model_path : Path, optional
        Path to the joblib-saved model bundle. Defaults to the bundled
        production model `v8.0.0_bsw_w0.8.joblib`.
    threshold : float
        Per-frame probability threshold for the binary reach call.
    merge_gap : int
        Consecutive sub-threshold frames allowed between two runs before
        they are kept separate.
    min_span : int
        Minimum length (in frames) for a run to be emitted as a reach.
    leading_trim_enabled : bool
        Whether to apply the v8.0.2 leading-trim postprocess. Default True.
        Trims leading frames of each reach where the paw is poorly tracked
        by DLC (sustained low-likelihood run).
    leading_trim_lk_threshold : float
        paw_mean_lk threshold for the leading-trim. Default 0.60.
    leading_trim_sustain_n : int
        Number of consecutive low-lk frames required to trim a leading frame.
        Default 3.
    trailing_trim_enabled : bool
        Whether to apply the v8.0.4 trailing-trim postprocess. Default True.
        Symmetric to leading-trim, applied to reach end frames. Targets the
        hold-during-extension mechanism where the mouse grasps/holds and
        the algo overshoots GT_end.
    trailing_trim_lk_threshold : float
        paw_mean_lk threshold for the trailing-trim. Default 0.60.
    trailing_trim_sustain_n : int
        Number of consecutive low-lk frames required to trim a trailing
        frame. Default 3.
    apex_split_enabled : bool
        Whether to apply the v8.0.3 apex-split postprocess. Default True.
        Splits each reach at the trough between two prominent peaks in
        the hand-to-BoxL normalized distance trajectory, catching the
        paw-visibility and apparatus-quirk merger failure modes.
    apex_split_prominence : float
        scipy.signal.find_peaks prominence threshold. Default 0.12.
    apex_split_depth_min : float
        Minimum trough depth required for a split. Default 0.5.
    apex_split_peak2_rel_max : float
        Suppress split if last peak is at >= cutoff of algo span.
        Default 0.85.
    apex_split_min_distance : int
        Minimum distance between detected peaks (frames). Default 4.
    rescue_enabled : bool
        Whether to run the optional rescue step after everything else.
        Default False: the result is then exactly the standard detection.
        When True, events of a looser cut-off and minimum run that share no
        frame with a kept reach are measured, and those a rule accepts are
        added (see ``rescue.py``). Kept reaches are never changed by it.
    rescue_rule : rescue.RescueRule, optional
        The rule the rescue step applies. Defaults to
        ``rescue.DEFAULT_RESCUE_RULE``; when that is None too, turning the
        step on raises ``rescue.NoRescueRule``.

    Returns
    -------
    list of (start_frame, end_frame) tuples, video-frame indices.
    """
    from .features import extract_features
    from .postprocess import (probabilities_to_reaches, compute_paw_mean_lk,
                              trim_leading_sustained_lk,
                              trim_trailing_sustained_lk,
                              compute_hand_to_boxl_norm_pos,
                              apex_split_at_trough)

    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    bundle = _load_model(Path(model_path))
    model = bundle["model"]
    feat_cols = bundle["feature_columns"]

    feats = extract_features(dlc_df)
    X = feats[feat_cols].to_numpy(dtype="float32")
    proba = model.predict_proba(X)[:, 1]

    spans = probabilities_to_reaches(
        proba, threshold=threshold, merge_gap=merge_gap, min_span=min_span)

    # Lazily compute paw_mean_lk only if any trim is enabled (reused
    # across leading + trailing trim).
    paw_mean_lk = None
    if leading_trim_enabled or trailing_trim_enabled:
        paw_mean_lk = compute_paw_mean_lk(dlc_df)

    if leading_trim_enabled:
        spans = trim_leading_sustained_lk(
            spans, paw_mean_lk,
            threshold=leading_trim_lk_threshold,
            sustain_n=leading_trim_sustain_n,
            min_span=min_span,
        )

    if trailing_trim_enabled:
        spans = trim_trailing_sustained_lk(
            spans, paw_mean_lk,
            threshold=trailing_trim_lk_threshold,
            sustain_n=trailing_trim_sustain_n,
            min_span=min_span,
        )

    if apex_split_enabled:
        norm_pos = compute_hand_to_boxl_norm_pos(dlc_df)
        spans = apex_split_at_trough(
            spans, norm_pos,
            prominence=apex_split_prominence,
            depth_min=apex_split_depth_min,
            peak2_rel_max=apex_split_peak2_rel_max,
            min_distance=apex_split_min_distance,
            min_span=min_span,
        )

    if rescue_enabled:
        from .rescue import rescue_rejected_candidates
        if paw_mean_lk is None:
            paw_mean_lk = compute_paw_mean_lk(dlc_df)
        spans = rescue_rejected_candidates(
            spans, dlc_df, proba, paw_mean_lk,
            compute_hand_to_boxl_norm_pos(dlc_df),
            rule=rescue_rule,
            merge_gap=merge_gap,
            leading_trim=((leading_trim_lk_threshold, leading_trim_sustain_n)
                          if leading_trim_enabled else None),
            trailing_trim=((trailing_trim_lk_threshold, trailing_trim_sustain_n)
                           if trailing_trim_enabled else None),
            apex_split=((apex_split_prominence, apex_split_depth_min,
                         apex_split_peak2_rel_max, apex_split_min_distance)
                        if apex_split_enabled else None),
        )

    return [(int(s.start_frame), int(s.end_frame)) for s in spans]

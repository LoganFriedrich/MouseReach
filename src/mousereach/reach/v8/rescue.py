"""
Optional last step of the v8 reach detector: give back reaches the standard
post-processing rejects. OFF by default.

What the standard post-processing rejects
-----------------------------------------
``detect_reaches_v8`` keeps a run of frames scored above the cut-off only when
it is at least ``min_span`` frames long, and drops a reach that either trim
shortens below ``min_span``. A short real reach (the paw barely out, a frame or
two scored high) is lost there. Loosening the cut-off or the minimum for every
video finds some of them and adds several times as many false events, so the
rescue is a rule on each rejected candidate, not a looser setting.

How the step works
------------------
1. CANDIDATES. The same stage functions (runs above a cut-off, minimum run,
   leading trim, trailing trim, apex split) are run once more at the rule's
   looser cut-off and minimum run. An event of that looser run that shares no
   frame with any reach the standard detection kept is a candidate: something
   the standard settings reject. (``rejected_candidates``)
2. FEATURES. Each candidate is measured on its own frames: the model's score,
   how well the four paw points are tracked, how far a confidently tracked paw
   point lies past the slit line, how far the paw moved, where the nose is, and
   how far the nearest kept reach is. (``candidate_features``)
3. RULE. A candidate is given back when every condition of the rule holds.
   (``RescueRule.accepts``)
4. The reaches given back are added to the kept ones, frames unchanged, and the
   list is sorted. A reach the standard detection kept is never moved, split or
   removed by this step, and a rescued reach never shares a frame with one.

Versions
--------
Output made with the step on is stamped ``mousereach.reach.v8.RESCUE_VERSION``;
with the step off the detector is, frame for frame, ``VERSION``.

Geometry
--------
The slit line is the straight line through the video's median BOXL and median
BOXR point. A point is "past the slit" by ``y_point - y_line(x_point)`` pixels:
image y grows away from the box, so positive means out over the tray.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .postprocess import (ReachSpan, _find_runs, _merge_close_runs,
                          apex_split_at_trough, trim_leading_sustained_lk,
                          trim_trailing_sustained_lk)

HAND_POINTS = ("RightHand", "RHLeft", "RHOut", "RHRight")
# A paw point counts as confidently tracked at or above this likelihood.
CONFIDENT_LK = 0.9
# "No kept reach on that side" for the gap features.
NO_NEIGHBOUR = 10 ** 6

_OPS: Dict[str, Callable[[float, float], bool]] = {
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
}


@dataclass(frozen=True)
class RescueRule:
    """Which rejected candidates are given back.

    name        short name of the rule, for reports
    threshold   the looser cut-off on the per-frame score that proposes candidates
    min_span    the looser minimum run length (frames) that proposes candidates
    conditions  (feature, operator, value) triples; a candidate is given back
                only when ALL hold. Features are the keys of
                ``candidate_features``; operators are >=, >, <=, <, ==. A
                feature that could not be measured (NaN) fails its condition.
    """
    name: str
    threshold: float
    min_span: int
    conditions: Tuple[Tuple[str, str, float], ...]

    def __post_init__(self):
        for feature, op, _ in self.conditions:
            if op not in _OPS:
                raise ValueError("rescue rule %r: unknown operator %r for %s" % (self.name, op, feature))

    def accepts(self, features: Dict[str, float]) -> bool:
        for feature, op, value in self.conditions:
            if feature not in features:
                raise KeyError("rescue rule %r names the feature %r, which candidate_features does not measure" % (self.name, feature))
            x = features[feature]
            if x is None or x != x:          # None or NaN: not measured
                return False
            if not _OPS[op](x, value):
                return False
        return True


# The rule the step uses when none is passed. None: no rule has been accepted
# yet, and turning the step on without passing one is refused.
DEFAULT_RESCUE_RULE: Optional[RescueRule] = None


class NoRescueRule(ValueError):
    """The rescue step was turned on but there is no rule to apply."""


# ---------------------------------------------------------------- candidates

def staged_spans(
    proba: np.ndarray,
    paw_mean_lk: np.ndarray,
    norm_pos: np.ndarray,
    threshold: float,
    min_span: int,
    merge_gap: int,
    leading_trim: Optional[Tuple[float, int]],
    trailing_trim: Optional[Tuple[float, int]],
    apex_split: Optional[Tuple[float, float, float, int]],
) -> List[ReachSpan]:
    """The detector's own stages at the given cut-off and minimum run, in the
    detector's order. ``leading_trim`` / ``trailing_trim`` are (likelihood
    threshold, sustain frames) or None when that trim is off; ``apex_split`` is
    (prominence, depth_min, peak2_rel_max, min_distance) or None."""
    runs = _merge_close_runs(_find_runs((proba > threshold).astype(np.int8)), merge_gap)
    spans = [r for r in runs if r.span >= min_span]
    if leading_trim is not None:
        spans = trim_leading_sustained_lk(spans, paw_mean_lk, threshold=leading_trim[0],
                                          sustain_n=leading_trim[1], min_span=min_span)
    if trailing_trim is not None:
        spans = trim_trailing_sustained_lk(spans, paw_mean_lk, threshold=trailing_trim[0],
                                           sustain_n=trailing_trim[1], min_span=min_span)
    if apex_split is not None:
        spans = apex_split_at_trough(spans, norm_pos, prominence=apex_split[0], depth_min=apex_split[1],
                                     peak2_rel_max=apex_split[2], min_distance=apex_split[3],
                                     min_span=min_span)
    return spans


def rejected_candidates(loose: Sequence[ReachSpan], kept: Sequence[ReachSpan]) -> List[ReachSpan]:
    """The spans of ``loose`` that share no frame with any span of ``kept``."""
    if not loose:
        return []
    if not kept:
        return sorted(loose, key=lambda r: (r.start_frame, r.end_frame))
    ks = np.array(sorted((k.start_frame, k.end_frame) for k in kept), dtype=np.int64)
    starts, ends = ks[:, 0], np.maximum.accumulate(ks[:, 1])
    out = []
    for r in loose:
        # kept spans starting at or before the candidate's last frame; does any of them end at or after its first?
        i = int(np.searchsorted(starts, r.end_frame, side="right"))
        if i > 0 and ends[i - 1] >= r.start_frame:
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r.start_frame, r.end_frame))


# Rules that have been tried. None of them is the default: a rule belongs in
# DEFAULT_RESCUE_RULE only once it has been shown to add real reaches and no
# false ones on videos it was not fitted on.
#
# "sure_on_every_frame_left_of_slit": candidates from a 0.3 cut-off with no
# minimum length, given back when the model was sure on every frame and the
# paw sat in the left part of the slit. Its two values were fitted on videos
# with person-marked reaches so that it added no false reach on them. On
# videos left out of the fitting, rules of this form added more false reaches
# than they recovered, so it is kept for scoring only.
CANDIDATE_RULES: Dict[str, RescueRule] = {
    "sure_on_every_frame_left_of_slit": RescueRule(
        name="sure_on_every_frame_left_of_slit",
        threshold=0.3,
        min_span=1,
        conditions=(("p_min", ">=", 0.9826), ("paw_xfrac_median", "<=", 0.5885)),
    ),
}


def rule_named(name: str) -> RescueRule:
    """The tried rule of that name (``CANDIDATE_RULES``)."""
    try:
        return CANDIDATE_RULES[name]
    except KeyError:
        raise ValueError("no rescue rule named %r; known: %s" % (name, ", ".join(sorted(CANDIDATE_RULES)))) from None


# ---------------------------------------------------------------- features

def per_frame_measures(dlc_df) -> Dict[str, np.ndarray]:
    """Per-frame arrays ``candidate_features`` reads, computed once per video."""
    f: Dict[str, np.ndarray] = {}
    blx, bly = float(np.nanmedian(dlc_df["BOXL_x"])), float(np.nanmedian(dlc_df["BOXL_y"]))
    brx, bry = float(np.nanmedian(dlc_df["BOXR_x"])), float(np.nanmedian(dlc_df["BOXR_y"]))
    slit_w = brx - blx
    f["slit_w"] = np.float64(slit_w)

    def line_y(x):
        return bly + (bry - bly) * (x - blx) / slit_w if slit_w else np.full_like(x, np.nan)

    xs, ys, past, lik = [], [], [], []
    for p in HAND_POINTS:
        x = dlc_df[p + "_x"].to_numpy(dtype=float)
        y = dlc_df[p + "_y"].to_numpy(dtype=float)
        xs.append(x)
        ys.append(y)
        past.append(y - line_y(x))
        lik.append(dlc_df[p + "_likelihood"].to_numpy(dtype=float))
    xs, ys, past, lik = np.vstack(xs), np.vstack(ys), np.vstack(past), np.vstack(lik)
    confident = lik >= CONFIDENT_LK
    f["past_confident"] = np.where(confident, past, -np.inf).max(0)      # furthest confidently tracked paw point past the line
    f["past_any"] = past.max(0)                                          # the same, likelihood ignored
    f["n_points_past_confident"] = ((past > 0) & confident).sum(0)
    f["lk_mean"] = lik.mean(0)
    f["lk_max"] = lik.max(0)
    f["cen_x"] = xs.mean(0)
    f["cen_y"] = ys.mean(0)
    f["cen_xfrac"] = (f["cen_x"] - blx) / slit_w if slit_w else np.full(len(dlc_df), np.nan)   # 0 = left slit edge, 1 = right
    step = np.zeros(len(dlc_df))
    step[1:] = np.hypot(np.diff(f["cen_x"]), np.diff(f["cen_y"]))
    f["step"] = step
    nx, ny = dlc_df["Nose_x"].to_numpy(dtype=float), dlc_df["Nose_y"].to_numpy(dtype=float)
    f["nose_dist"] = np.hypot(nx - (blx + brx) / 2.0, ny - (bly + bry) / 2.0)
    f["nose_lk"] = dlc_df["Nose_likelihood"].to_numpy(dtype=float)
    return f


def _longest_run(mask) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return int(best)


def candidate_features(span: ReachSpan, proba: np.ndarray, frames: Dict[str, np.ndarray],
                       kept: Optional[np.ndarray] = None) -> Dict[str, float]:
    """What a rule can ask about one candidate, measured on the candidate's own
    frames (first to last, both included).

    n_frames                         length in frames
    p_max, p_mean, p_sum             the model's per-frame score
    p_min                            lowest per-frame score
    frames_above_0p5                 frames scored above 0.5
    longest_run_above_0p5            longest unbroken run of such frames
    hand4_lik_max / _mean / _min     per-frame mean likelihood of the four paw points: its max, mean, min
    hand4_frames_ge_0p9              frames where that mean is at least 0.9
    hand_best_point_lik_max          highest likelihood of any single paw point
    furthest_past_lik0p9_px          furthest a paw point tracked at likelihood >= 0.9 lies past the slit line, pixels
                                     (NaN when no paw point is that confident on any frame)
    furthest_past_lik0p9_slitw       the same in slit widths (BOXL to BOXR)
    furthest_past_any_lik_px         the same with likelihood ignored
    frames_past_lik0p9               frames with a confidently tracked paw point past the line
    max_points_past_lik0p9           most paw points confidently past the line on one frame (0 to 4)
    paw_path_px                      path length of the paw centroid
    paw_x_range_px, paw_y_range_px   extent of the paw centroid
    paw_xfrac_median                 median place of the paw centroid across the slit (0 = BOXL, 1 = BOXR)
    nose_dist_min_px                 closest the nose comes to the middle of the slit
    nose_lik_mean                    mean likelihood of the nose point
    gap_to_previous_kept_reach,
    gap_to_next_kept_reach,
    gap_to_nearest_kept_reach        frames between the candidate and the kept reach before / after it / the nearer
                                     (10**6 when there is none on that side)
    """
    n = len(proba)
    f0, f1 = max(0, int(span.start_frame)), min(n - 1, int(span.end_frame))
    s = slice(f0, f1 + 1)
    p = proba[s]
    o: Dict[str, float] = dict(n_frames=f1 - f0 + 1, p_max=float(p.max()), p_mean=float(p.mean()), p_min=float(p.min()),
                               p_sum=float(p.sum()),
                               frames_above_0p5=int((p > 0.5).sum()), longest_run_above_0p5=_longest_run(p > 0.5))
    lk = frames["lk_mean"][s]
    o.update(hand4_lik_max=float(lk.max()), hand4_lik_mean=float(lk.mean()), hand4_lik_min=float(lk.min()),
             hand4_frames_ge_0p9=int((lk >= CONFIDENT_LK).sum()), hand_best_point_lik_max=float(frames["lk_max"][s].max()))
    m = float(frames["past_confident"][s].max())
    slit_w = float(frames["slit_w"])
    o["furthest_past_lik0p9_px"] = m if np.isfinite(m) else float("nan")
    o["furthest_past_lik0p9_slitw"] = o["furthest_past_lik0p9_px"] / slit_w if slit_w else float("nan")
    o["furthest_past_any_lik_px"] = float(frames["past_any"][s].max())
    o["frames_past_lik0p9"] = int((frames["past_confident"][s] > 0).sum())
    o["max_points_past_lik0p9"] = int(frames["n_points_past_confident"][s].max())
    cx, cy = frames["cen_x"][s], frames["cen_y"][s]
    o.update(paw_path_px=float(frames["step"][f0 + 1:f1 + 1].sum()) if f1 > f0 else 0.0,
             paw_x_range_px=float(cx.max() - cx.min()), paw_y_range_px=float(cy.max() - cy.min()),
             paw_xfrac_median=float(np.median(frames["cen_xfrac"][s])),
             nose_dist_min_px=float(frames["nose_dist"][s].min()), nose_lik_mean=float(frames["nose_lk"][s].mean()))
    gb = ga = NO_NEIGHBOUR
    if kept is not None and len(kept):
        before = kept[kept[:, 1] < f0]
        after = kept[kept[:, 0] > f1]
        if len(before):
            gb = int(f0 - before[:, 1].max() - 1)
        if len(after):
            ga = int(after[:, 0].min() - f1 - 1)
    o.update(gap_to_previous_kept_reach=gb, gap_to_next_kept_reach=ga, gap_to_nearest_kept_reach=min(gb, ga))
    return o


# ---------------------------------------------------------------- the step

def rescue_rejected_candidates(
    kept: Sequence[ReachSpan],
    dlc_df,
    proba: np.ndarray,
    paw_mean_lk: np.ndarray,
    norm_pos: np.ndarray,
    rule: Optional[RescueRule] = None,
    merge_gap: int = 0,
    leading_trim: Optional[Tuple[float, int]] = None,
    trailing_trim: Optional[Tuple[float, int]] = None,
    apex_split: Optional[Tuple[float, float, float, int]] = None,
) -> List[ReachSpan]:
    """``kept`` plus every rejected candidate the rule gives back, sorted by
    start frame. ``kept`` is the standard detection's final list; the trim and
    split settings are the ones that detection used (see ``staged_spans``)."""
    rule = DEFAULT_RESCUE_RULE if rule is None else rule
    if isinstance(rule, str):
        rule = rule_named(rule)
    if rule is None:
        raise NoRescueRule("the reach rescue step is on but no rescue rule is defined; pass rescue_rule or leave the step off")
    kept = list(kept)
    loose = staged_spans(proba, paw_mean_lk, norm_pos, threshold=rule.threshold, min_span=rule.min_span, merge_gap=merge_gap,
                         leading_trim=leading_trim, trailing_trim=trailing_trim, apex_split=apex_split)
    candidates = rejected_candidates(loose, kept)
    if not candidates:
        return kept
    frames = per_frame_measures(dlc_df)
    kept_arr = np.array([(k.start_frame, k.end_frame) for k in kept], dtype=np.int64).reshape(-1, 2)
    rescued = [c for c in candidates if rule.accepts(candidate_features(c, proba, frames, kept_arr))]
    return sorted(kept + rescued, key=lambda r: (r.start_frame, r.end_frame))

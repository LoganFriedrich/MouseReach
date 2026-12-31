"""The optional rescue step of the v8 reach detector: off by default, and what it does when on.

WHY: the standard post-processing drops a run of high-scored frames shorter than the minimum, so a very short real reach is lost. The rescue step can give such a
candidate back by a rule on its own frames. It must change nothing unless it is turned on: with it off the detector returns exactly the standard detection and stamps
its own version; only output made with it on carries the raised version, and the tool's declared reach version and its floor do not move (so nothing already made is run
again). A reach the standard detection kept is never moved or removed by the step.

The model is replaced by a stand-in whose per-frame score is written by the test, on a made-up pose table; nothing is run on a real pose file.
"""
import numpy as np
import pandas as pd
import pytest

import mousereach.reach.v8 as v8
from mousereach.pipeline import versions
from mousereach.reach.v8 import rescue
from mousereach.reach.v8.features import BODYPARTS
from mousereach.reach.v8.postprocess import ReachSpan

N = 500
KEPT = (100, 110)            # scored 0.9 for 11 frames: the standard detection keeps it
SHORT = (200, 201)           # scored 0.9 for 2 frames: under the 3-frame minimum, rejected
WEAK = (300, 304)            # scored 0.4 for 5 frames: never above the cut-off, rejected
BESIDE_KEPT = (95, 99)       # scored 0.4 right before the kept reach


def _proba():
    p = np.full(N, 0.01)
    p[KEPT[0]:KEPT[1] + 1] = 0.9
    p[SHORT[0]:SHORT[1] + 1] = 0.9
    p[WEAK[0]:WEAK[1] + 1] = 0.4
    p[BESIDE_KEPT[0]:BESIDE_KEPT[1] + 1] = 0.4
    return p


def _pose():
    """Every point still and well tracked. The slit line is y = 100 (BOXL at x 100, BOXR at x 140); the paw rests 5 px inside the box and is 8 px past the line
    during SHORT only."""
    cols = {}
    for bp in BODYPARTS:
        cols[bp + "_x"] = np.full(N, 120.0)
        cols[bp + "_y"] = np.full(N, 95.0)
        cols[bp + "_likelihood"] = np.full(N, 0.99)
    cols["BOXL_x"], cols["BOXR_x"] = np.full(N, 100.0), np.full(N, 140.0)
    cols["BOXL_y"], cols["BOXR_y"] = np.full(N, 100.0), np.full(N, 100.0)
    cols["SABL_x"], cols["SABR_x"] = np.full(N, 100.0), np.full(N, 140.0)
    for bp in rescue.HAND_POINTS:
        cols[bp + "_y"] = cols[bp + "_y"].copy()
        cols[bp + "_y"][SHORT[0]:SHORT[1] + 1] = 108.0
    return pd.DataFrame(cols)


class _Model:
    def predict_proba(self, X):
        p = _proba()
        return np.column_stack([1 - p, p])


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr(v8, "_load_model", lambda path: {"model": _Model(), "feature_columns": ["Nose_x"]})
    monkeypatch.delenv(v8.RESCUE_ENV, raising=False)
    return _pose()


def _rule(threshold=0.5, min_span=1, *conditions):
    return rescue.RescueRule(name="test", threshold=threshold, min_span=min_span, conditions=tuple(conditions))


# ---------------------------------------------------------------- off by default

def test_the_step_is_off_by_default_and_off_is_the_standard_detection(stand_in):
    assert v8.DEFAULT_RESCUE_ENABLED is False
    assert v8.detect_reaches_v8(stand_in) == [KEPT]
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=False) == [KEPT]
    # a rule that is passed is not used while the step is off
    assert v8.detect_reaches_v8(stand_in, rescue_rule=_rule()) == [KEPT]


def test_no_rule_ships_yet_or_the_one_that_ships_is_a_rule():
    assert rescue.DEFAULT_RESCUE_RULE is None or isinstance(rescue.DEFAULT_RESCUE_RULE, rescue.RescueRule)


def test_turning_the_step_on_without_any_rule_is_refused(stand_in, monkeypatch):
    monkeypatch.setattr(rescue, "DEFAULT_RESCUE_RULE", None)
    with pytest.raises(rescue.NoRescueRule):
        v8.detect_reaches_v8(stand_in, rescue_enabled=True)


# ---------------------------------------------------------------- versions

def test_the_version_is_raised_only_for_output_made_with_the_step_on():
    assert v8.VERSION == "8.1.0"
    assert v8.active_version() == v8.VERSION and v8.active_version(False) == v8.VERSION
    assert v8.active_version(True) == v8.RESCUE_VERSION
    assert versions.compare_versions(v8.RESCUE_VERSION, v8.VERSION) == 1


def test_the_declared_reach_version_and_its_floor_do_not_move_with_the_switch(monkeypatch):
    for value in (None, "1"):
        if value is None:
            monkeypatch.delenv(v8.RESCUE_ENV, raising=False)
        else:
            monkeypatch.setenv(v8.RESCUE_ENV, value)
        assert versions.code_stamped_versions()["reach_detector"] == v8.VERSION
    assert versions.DEFAULT_MINIMUM_VERSIONS["reach_detector"] == v8.VERSION
    declared = {"versions": {"reach_detector": v8.VERSION}}
    # output of either kind is kept: neither is older than the floor
    assert versions.version_acceptable(declared, "reach_detector", v8.VERSION)
    assert versions.version_acceptable(declared, "reach_detector", v8.RESCUE_VERSION)


def test_the_switch_is_the_environment_variable_then_the_setting_and_is_off_without_either(monkeypatch):
    monkeypatch.delenv(v8.RESCUE_ENV, raising=False)
    assert v8.rescue_selected({}) is False and v8.rescue_selected({"rescue": False}) is False
    assert v8.rescue_selected() is False                                   # no setting anywhere: off
    assert v8.rescue_selected({"rescue": True}) is True and v8.rescue_selected({"rescue": "yes"}) is True
    monkeypatch.setenv(v8.RESCUE_ENV, "0")
    assert v8.rescue_selected({"rescue": True}) is False                   # the environment variable wins
    monkeypatch.setenv(v8.RESCUE_ENV, "1")
    assert v8.rescue_selected({}) is True
    monkeypatch.setenv(v8.RESCUE_ENV, "")
    assert v8.rescue_selected({"rescue": True}) is True                    # an empty variable says nothing


def test_the_pipeline_entry_stamps_the_version_of_the_detection_it_ran(stand_in, monkeypatch, tmp_path):
    import mousereach.reach.core.span_to_reaches as s2r
    import mousereach.reach.v8.features as features
    monkeypatch.setattr(features, "load_dlc_h5", lambda path: stand_in)
    monkeypatch.setattr(s2r, "load_segments", lambda path: [50, 250])
    calls = []
    real = v8.detect_reaches_v8

    def spy(dlc_df, **kw):
        calls.append(kw)
        return real(dlc_df, **kw)

    monkeypatch.setattr(v8, "detect_reaches_v8", spy)
    off = s2r.detect_video_reaches(tmp_path / "20990101_ABC0912_P1DLC_x.h5", tmp_path / "s.json")
    assert calls == [{}] and off.detector_version == v8.VERSION
    assert [(r.start_frame, r.end_frame) for s in off.segments for r in s.reaches] == [KEPT]

    monkeypatch.setenv(v8.RESCUE_ENV, "1")
    monkeypatch.setattr(rescue, "DEFAULT_RESCUE_RULE", _rule())
    on = s2r.detect_video_reaches(tmp_path / "20990101_ABC0912_P1DLC_x.h5", tmp_path / "s.json")
    assert calls[-1] == {"rescue_enabled": True} and on.detector_version == v8.RESCUE_VERSION
    assert [(r.start_frame, r.end_frame) for s in on.segments for r in s.reaches] == [KEPT, SHORT]


# ---------------------------------------------------------------- what the step does when on

def test_a_rejected_short_run_is_given_back_with_its_own_frames_and_the_kept_reach_is_untouched(stand_in):
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.5, 1)) == [KEPT, SHORT]


def test_a_looser_cut_off_proposes_the_weak_event_too_but_never_one_that_touches_a_kept_reach(stand_in):
    # at 0.3 the frames beside the kept reach join its run: that run shares frames with the kept reach, so it is no candidate and the kept reach is not lengthened
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.3, 1)) == [KEPT, SHORT, WEAK]


def test_the_looser_minimum_run_is_the_rules(stand_in):
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.5, 3)) == [KEPT]
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.3, 3)) == [KEPT, WEAK]


def test_every_condition_of_the_rule_must_hold(stand_in):
    past = ("furthest_past_lik0p9_px", ">", 0.0)
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.3, 1, past)) == [KEPT, SHORT]
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.3, 1, past, ("n_frames", ">=", 3))) == [KEPT]
    assert v8.detect_reaches_v8(stand_in, rescue_enabled=True, rescue_rule=_rule(0.3, 1, ("p_max", "<", 0.5))) == [KEPT, WEAK]


def test_a_candidate_is_measured_on_its_own_frames(stand_in):
    frames = rescue.per_frame_measures(stand_in)
    kept = np.array([KEPT])
    f = rescue.candidate_features(ReachSpan(*SHORT), _proba(), frames, kept)
    assert f["n_frames"] == 2 and f["p_max"] == pytest.approx(0.9) and f["frames_above_0p5"] == 2 and f["longest_run_above_0p5"] == 2
    assert f["furthest_past_lik0p9_px"] == pytest.approx(8.0) and f["furthest_past_lik0p9_slitw"] == pytest.approx(0.2)
    assert f["max_points_past_lik0p9"] == 4 and f["frames_past_lik0p9"] == 2
    assert f["hand4_lik_max"] == pytest.approx(0.99) and f["hand4_frames_ge_0p9"] == 2
    assert f["gap_to_previous_kept_reach"] == SHORT[0] - KEPT[1] - 1 and f["gap_to_next_kept_reach"] == rescue.NO_NEIGHBOUR
    assert f["gap_to_nearest_kept_reach"] == 89
    g = rescue.candidate_features(ReachSpan(*WEAK), _proba(), frames, kept)
    assert g["furthest_past_lik0p9_px"] == pytest.approx(-5.0) and g["max_points_past_lik0p9"] == 0 and g["frames_above_0p5"] == 0
    assert g["paw_path_px"] == 0.0


def test_a_paw_tracked_too_poorly_to_place_fails_a_condition_on_its_place(stand_in):
    pose = stand_in.copy()
    for bp in rescue.HAND_POINTS:
        pose[bp + "_likelihood"] = 0.5
    f = rescue.candidate_features(ReachSpan(*SHORT), _proba(), rescue.per_frame_measures(pose))
    assert np.isnan(f["furthest_past_lik0p9_px"])
    assert not _rule(0.5, 1, ("furthest_past_lik0p9_px", ">", -100.0)).accepts(f)
    assert not _rule(0.5, 1, ("furthest_past_lik0p9_px", "<", 100.0)).accepts(f)


def test_a_rule_that_names_an_unknown_feature_or_operator_is_refused():
    with pytest.raises(ValueError):
        _rule(0.5, 1, ("n_frames", "~", 2))
    with pytest.raises(KeyError):
        _rule(0.5, 1, ("no_such_measure", ">", 0)).accepts({"n_frames": 2})


def test_candidates_are_the_loose_events_that_share_no_frame_with_a_kept_reach():
    kept = [ReachSpan(10, 20), ReachSpan(40, 50)]
    loose = [ReachSpan(0, 9), ReachSpan(5, 10), ReachSpan(20, 22), ReachSpan(21, 39), ReachSpan(45, 46), ReachSpan(51, 60), ReachSpan(0, 100)]
    out = rescue.rejected_candidates(loose, kept)
    assert [(r.start_frame, r.end_frame) for r in out] == [(0, 9), (21, 39), (51, 60)]
    assert rescue.rejected_candidates([], kept) == [] and len(rescue.rejected_candidates(loose, [])) == len(loose)


def test_tried_rules_are_named_and_none_of_them_is_the_default():
    from mousereach.reach.v8 import rescue
    assert rescue.DEFAULT_RESCUE_RULE is None
    for name, rule in rescue.CANDIDATE_RULES.items():
        assert rescue.rule_named(name) is rule and rule.name == name
    with pytest.raises(ValueError):
        rescue.rule_named("no_such_rule")

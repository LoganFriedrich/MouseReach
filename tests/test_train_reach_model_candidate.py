"""The candidate trainer's labels, weights, folds and its refusal to touch the shipped model.

Made-up frames only; no model is fitted here.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "train_reach_model_candidate", Path(__file__).resolve().parents[1] / "tools" / "train_reach_model_candidate.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def test_labels_mark_both_end_frames_and_skip_an_entry_that_ends_before_it_starts():
    y, rid, length = T.labels_of([(2, 4), (9, 7), (6, 6)], 10)
    assert y.tolist() == [0, 0, 1, 1, 1, 0, 1, 0, 0, 0]
    assert rid.tolist() == [-1, -1, 0, 0, 0, -1, 2, -1, -1, -1]
    assert length.tolist() == [0, 0, 3, 3, 3, 0, 1, 0, 0, 0]


def test_boundary_frames_are_the_two_either_side_of_a_change_widened_by_the_buffer():
    _, rid, _ = T.labels_of([(5, 9)], 15)
    assert np.flatnonzero(T.near_a_boundary(rid, buffer=0)).tolist() == [4, 5, 9, 10]
    assert np.flatnonzero(T.near_a_boundary(rid, buffer=1)).tolist() == [3, 4, 5, 6, 8, 9, 10, 11]


def _table():
    y, rid, length = T.labels_of([(10, 12), (30, 49)], 100)       # one reach of 3 frames, one of 20
    return y, T.near_a_boundary(rid, 1), length


def test_boundary_weighting_balances_the_classes_and_weights_boundary_frames_down():
    y, near, length = _table()
    w = T.frame_weights(y, near, length, "boundary", 0.7, 5, 5.0)
    balance = np.where(y == 1, 100 / (2.0 * 23), 100 / (2.0 * 77))
    assert np.allclose(w, balance * np.where(near, 0.7, 1.0))
    assert w[40] > w[30]                                          # middle of the long reach against its first frame


def test_small_weighting_lifts_every_frame_of_a_short_reach():
    y, near, length = _table()
    w = T.frame_weights(y, near, length, "small", 0.7, 5, 5.0)
    assert np.allclose(w[10:13], 5.0 * 100 / (2.0 * 23))
    assert np.isclose(w[40], 100 / (2.0 * 23))


def test_equal_reach_weighting_gives_every_reach_the_same_total():
    y, near, length = _table()
    w = T.frame_weights(y, near, length, "equal-reach", 0.7, 5, 5.0)
    assert np.isclose(w[10:13].sum(), w[30:50].sum())
    plain = T.frame_weights(y, np.zeros_like(near), length, "boundary", 1.0, 5, 5.0)
    assert np.isclose(w[y == 1].sum(), plain[y == 1].sum())       # reach frames keep their summed weight


def test_weights_need_both_kinds_of_frame():
    y = np.zeros(10, np.int8)
    with pytest.raises(SystemExit):
        T.frame_weights(y, np.zeros(10, bool), np.zeros(10, np.int32), "boundary", 0.7, 5, 5.0)


def test_folds_are_the_same_every_time_and_nearly_equal_in_size():
    videos = ["video_%02d" % i for i in range(11)]
    a = T.fold_of_videos(videos, 3, seed=0)
    assert a == T.fold_of_videos(list(reversed(videos)), 3, seed=0)
    sizes = sorted(list(a.values()).count(k) for k in range(3))
    assert sizes == [3, 4, 4]


def test_a_candidate_is_never_written_over_or_beside_the_shipped_model(tmp_path):
    import mousereach.reach.v8 as v8
    shipped = Path(v8.DEFAULT_MODEL_PATH)
    with pytest.raises(SystemExit):
        T.refuse_unsafe_target(shipped)
    with pytest.raises(SystemExit):
        T.refuse_unsafe_target(shipped.parent / "some_new_name.joblib")
    with pytest.raises(SystemExit):
        T.refuse_unsafe_target(tmp_path / shipped.name)
    existing = tmp_path / "there_already.joblib"
    existing.write_bytes(b"x")
    with pytest.raises(SystemExit):
        T.refuse_unsafe_target(existing)
    with pytest.raises(SystemExit):
        T.refuse_unsafe_target(tmp_path / "no_suffix")
    T.refuse_unsafe_target(tmp_path / "a_new_candidate.joblib")   # allowed

"""A pellet the algorithm gave up on says so: the reach it opens on is called a
starting point, never "DID IT", which only the reviewer can say. The starting
reach is the last one before the pellet left the pillar when the pose shows it."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qtpy")
from qtpy.QtWidgets import QApplication

from mousereach.review import triage_answers as ta
from mousereach.review.phone_triage.session import TriageSession
from mousereach.review.phone_triage.window import PhoneTriageWindow

from phone_triage_support import make_bundle, point_roots_at

REACHES = [{"reach_id": i, "start": s, "end": s + 10} for i, s in enumerate((100, 200, 300))]


def _pose(left=205, n=500, pellet=1.0, pillar=1.0):
    on = np.arange(n) <= left
    return pd.DataFrame({
        "Pellet_x": 50.0, "Pellet_y": 50.0, "Pillar_x": 51.0, "Pillar_y": 50.0,
        "Pellet_likelihood": np.where(on, pellet, 0.01),
        "Pillar_likelihood": np.where(on, 0.1, pillar)})


def _seg(**kw):
    return dict({"segment_num": 1, "start_frame": 50, "end_frame": 450, "outcome": "triaged",
                 "interaction_frame": None, "causal_reach": None,
                 "all_reaches": [dict(r) for r in REACHES]}, **kw)


def _start(seg, pose, cand=None):
    ta.note_when_the_pellet_left(seg, pose)
    return ta.relevant_reach(seg, None, cand)["start"], ta.starting_reach_basis(seg, None, cand)


def test_starts_on_the_last_reach_before_the_pellet_left():
    assert _start(_seg(), _pose()) == (200, ta.BASIS_PELLET_LEFT)
    # only among the candidates; none before the pellet left: the first one
    assert _start(_seg(), _pose(), {0, 2}) == (100, ta.BASIS_PELLET_LEFT)
    assert _start(_seg(), _pose(), {2}) == (300, ta.BASIS_START_ONLY)


@pytest.mark.parametrize("pose", [None, _pose(pellet=0.3), _pose(pillar=0.3), _pose(left=499)],
                         ids=["no pose", "pellet unclear", "pillar unclear", "never left"])
def test_an_unclear_pose_leaves_the_first_reach_as_a_starting_point(pose):
    assert _start(_seg(), pose) == (100, ta.BASIS_START_ONLY)


def test_a_call_comes_before_the_pose():
    assert _start(_seg(interaction_frame=302), _pose()) == (300, ta.BASIS_INTERACTION)
    assert _start(_seg(causal_reach={"start": 100, "end": 110}), _pose()) == (
        100, ta.BASIS_ALGORITHM)
    assert ta.starting_reach_basis(_seg(outcome="untouched"), None, None) is None


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    q = point_roots_at(tmp_path, monkeypatch)
    make_bundle(q)
    w = PhoneTriageWindow(TriageSession(q))
    yield w
    w.close()
    app.processEvents()


def _shown(t, **state):
    real = t.session.state
    t.session.state = lambda: dict(real(), **state)
    try:
        t.load()
    finally:
        t.session.state = real
    rows = [t.reach_list.item(i).text() for i in range(t.reach_list.count())]
    return t.sugg.text(), rows, t.bounds_label.text()


def test_did_it_is_only_what_the_reviewer_said(window):
    t = getattr(window, "triage", window)
    head, rows, bounds = _shown(t, algo_outcome="triaged", reach_basis=ta.BASIS_START_ONLY)
    assert head.startswith("Algorithm gave up: you decide")
    assert "a starting point only" in head
    assert any("starting point only" in r for r in rows)
    assert not any("DID IT" in r for r in rows)
    assert bounds.startswith("Not picked yet: saves ")
    t.mark_did()
    rows = [t.reach_list.item(i).text() for i in range(t.reach_list.count())]
    assert sum("DID IT" in r for r in rows) == 1
    assert not any("starting point" in r for r in rows)
    assert t.bounds_label.text().startswith("Causal reach frames: ")


def test_a_call_is_named_as_the_algorithms(window):
    t = getattr(window, "triage", window)
    head, rows, bounds = _shown(t, algo_outcome="retrieved", reach_basis=ta.BASIS_ALGORITHM)
    assert head.startswith("Algorithm's pick: Retrieved")
    assert any(r.endswith("Algorithm's pick") for r in rows)
    assert bounds.startswith("Causal reach frames: ")

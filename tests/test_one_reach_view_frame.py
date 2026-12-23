"""The likely reach is one reach, and it is shown the same way everywhere:
on load, when tapped on the phone and when selected on the desktop, 2 frames
before its start. A pellet with no such reach opens where "No reach" goes."""
import pytest

pytest.importorskip("qtpy")
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

from mousereach.review import triage_answers as ta
from mousereach.review.causal_review_widget import CausalReviewWidget as W
from mousereach.review.phone_triage.session import TriageSession
from mousereach.review.phone_triage.window import PhoneTriageWindow

from phone_triage_support import make_bundle, point_roots_at


def _seg(outcome, causal=None, reaches=((1100, 1110), (1500, 1510)), ifr=1502):
    return {"segment_num": 4, "start_frame": 1000, "end_frame": 3000,
            "outcome": outcome, "interaction_frame": ifr,
            "causal_reach": None if causal is None else {"start": causal[0], "end": causal[1]},
            "all_reaches": [{"reach_id": i, "start": s, "end": e}
                            for i, (s, e) in enumerate(reaches)]}


class _Viewer:
    class dims:
        current_step = (0,)

        @classmethod
        def set_current_step(cls, axis, value):
            cls.current_step = (value,)


class _Desktop:
    WINDOW_PAD = W.WINDOW_PAD
    _relevant_reach = W._relevant_reach
    _opens_at_end = W._opens_at_end
    _candidate_reach_ids = W._candidate_reach_ids
    _compute_segment_window = W._compute_segment_window
    _load_frame_window = W._load_frame_window
    _navigate_to_segment = W._navigate_to_segment
    _goto_frame = W._goto_frame

    def __init__(self):
        self.dlc_df = None
        self.n_frames = 20000
        self._review_records = {}
        self.viewer = _Viewer()


@pytest.mark.parametrize("seg", [
    _seg("displaced_sa", causal=(1100, 1110)),      # touched, not the nearest
    _seg("triaged"),                                # missed / triaged
], ids=["touched", "triaged"])
def test_desktop_opens_on_the_reach_it_preselects(seg):
    d = _Desktop()
    choices = ta.reach_choices(seg, None)
    start = choices.ordered[choices.default]["start"]
    d._load_frame_window(d._compute_segment_window(seg))
    d._navigate_to_segment(seg)
    loaded = d.viewer.dims.current_step[0]
    d._goto_frame(0)
    # what selecting the radio button calls
    d._goto_frame(ta.reach_view_frame(start, seg, d.n_frames))
    assert loaded == d.viewer.dims.current_step[0] == start - 2
    assert loaded == ta.opening_frame(seg, None, None, d.n_frames)


def test_the_run_up_stays_inside_the_segment():
    seg = _seg("triaged", reaches=((1001, 1010),), ifr=1002)
    assert ta.opening_frame(seg, None, None, 20000) == 1000


def test_untouched_preselects_no_reach():
    seg = _seg("untouched")
    assert ta.reach_choices(seg, None).default is None
    assert ta.opening_frame(seg, None, None, 20000) == 2970


@pytest.fixture
def phone(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    queue = point_roots_at(tmp_path, monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    make_bundle(queue)
    w = PhoneTriageWindow(TriageSession(queue), ask_group=False)
    w.show()
    app.processEvents()
    yield w.triage
    w.close()


def _tap(t, key):
    t._reach_tapped(next(t.reach_list.item(i) for i in range(t.reach_list.count())
                         if t.reach_list.item(i).data(Qt.UserRole) == key))


def test_phone_load_equals_tapping_the_selected_reach(phone):
    t = phone
    for _ in range(2):                              # both open pellets
        loaded, key = t.cur, t.selected
        r = t.S["reaches"][key]
        assert loaded == r["start"] - 2 == t.S["opening_frame"]
        assert (r["start"], r["end"]) == (t.S["suggested_reach"]["start"],
                                          t.S["suggested_reach"]["end"])
        t.step(10)
        _tap(t, key)
        assert t.cur == loaded and t.selected == key
        t.session.needs_desktop(t.S["segment_num"])
        t.load()


def test_phone_no_reach_frame_is_the_untouched_frame(phone):
    t = phone
    _tap(t, "none")
    assert t.cur == t.S["untouched_frame"] == t.S["end_frame"] - 30

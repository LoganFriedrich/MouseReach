"""The review window holds answers in memory and writes them when the reviewer
leaves the video -- never on a move between triage cases.

WHY: the watcher's return scan acts on the SAVED review file whether or not a
window has the video open (it releases a fully answered video from triage,
routes a video to re-segmentation when an answer names a reach outside its
segment; in deep review the save itself writes the clear marker), and every
save rewrites the shared review index. A save per move would let the video
leave from under the reviewer in the middle of the walk. So the forward button
is "Record answer + next ...": it says the answer is kept and when it will be
saved, and only after the last case does it save and load the next video. A video is
either finished or nothing of it is saved: "Skip this video" asks, then loads
the next video without writing anything.
"""
import inspect
import json
from types import SimpleNamespace

import pytest

import mousereach.review.causal_review_widget as crw
from mousereach.review.causal_review_widget import CausalReviewWidget as W

VID = "20990104_ABC9904_P1"


class _Label:
    text = ""

    def setText(self, t):
        self.text = t


def _record(seg, outcome="retrieved"):
    return {"segment_num": seg, "pellet_num": seg, "algo": {"outcome": "triaged"},
            "human": {"outcome": outcome}, "answers": {}}


def _window(record, last=False, triage=True, look_again=False, problem=None):
    calls = {"shown": 0, "finish": 0, "disk": 0, "blocked": []}
    w = SimpleNamespace(
        _video_stem=VID, _review_records={}, _current_seg_idx=1,
        _triage_only=triage, _deep_review=not triage, _status_label=_Label(),
        _answer_problem=None, _outcomes_data={})

    def collect():
        if problem:
            w._answer_problem = problem
            return None
        return json.loads(json.dumps(record))

    w._collect_answers = collect
    w._next_visible_idx = lambda i: None if last else i + 1
    w._prev_visible_idx = lambda i: i - 1 if i > 0 else None
    w._show_current_segment = lambda: calls.__setitem__("shown", calls["shown"] + 1)
    w._finish_video = lambda: calls.__setitem__("finish", calls["finish"] + 1)
    w._save_review = lambda: calls.__setitem__("disk", calls["disk"] + 1)
    w._passes_double_check = lambda rec: not look_again
    w._recorded_text = lambda rec: W._recorded_text(w, rec)
    w._tell_not_recorded = lambda blocking=False: calls["blocked"].append(blocking)
    return w, calls


@pytest.fixture
def toasts(monkeypatch):
    seen = []
    monkeypatch.setattr(crw, "show_info", lambda msg, *a, **k: seen.append(msg))
    monkeypatch.setattr(crw, "show_warning", lambda msg, *a, **k: seen.append(msg))
    return seen


def test_forward_keeps_the_answer_and_writes_nothing(toasts):
    w, calls = _window(_record(4))
    W._record_answer_and_advance(w)
    assert w._review_records[4]["human"]["outcome"] == "retrieved"
    assert w._current_seg_idx == 2 and calls["shown"] == 1
    assert calls["disk"] == 0 and calls["finish"] == 0


def test_forward_says_recorded_and_when_it_is_saved(toasts):
    w, _ = _window(_record(4))
    W._record_answer_and_advance(w)
    want = ("Pellet 4: answer recorded. It will be saved with the rest when "
            "you finish this video.")
    assert toasts == [want]
    assert w._status_label.text == "[RECORDED] " + want
    # an answer that is only held is never called saved
    assert not w._status_label.text.lower().startswith("saved")
    assert "[OK]" not in w._status_label.text


def test_deep_review_speaks_of_the_segment(toasts):
    w, _ = _window(_record(7), triage=False)
    W._record_answer_and_advance(w)
    assert toasts[0].startswith("Segment 7: answer recorded.")


def test_forward_on_the_last_case_saves_and_loads_the_next_video(toasts):
    w, calls = _window(_record(20), last=True)
    W._record_answer_and_advance(w)
    assert 20 in w._review_records
    assert calls["finish"] == 1 and calls["shown"] == 0


def test_an_open_pellet_is_said_to_be_left_open(toasts):
    w, calls = _window(_record(4, outcome="triaged"))
    W._record_answer_and_advance(w)
    assert "left open" in w._status_label.text
    assert "answer recorded" not in w._status_label.text
    assert w._current_seg_idx == 2            # moving on without picking is allowed


def test_take_another_look_blocks_forward_and_back(toasts):
    w, calls = _window(_record(4), look_again=True)
    W._record_answer_and_advance(w)
    W._prev_segment(w)
    assert w._review_records == {} and w._current_seg_idx == 1
    assert calls == {"shown": 0, "finish": 0, "disk": 0, "blocked": []}

    # ... and the save when leaving the video on the last case never runs
    w, calls = _window(_record(20), last=True, look_again=True)
    W._record_answer_and_advance(w)
    assert calls["finish"] == 0 and w._review_records == {}


def test_an_answer_that_cannot_count_keeps_the_reviewer_on_the_case(toasts):
    w, calls = _window(_record(4), problem="the reach is outside this segment")
    W._record_answer_and_advance(w)
    assert calls["blocked"] == [True]          # the blocking box
    assert w._review_records == {} and w._current_seg_idx == 1
    assert calls["shown"] == 0 and calls["finish"] == 0


def test_back_keeps_the_answer_and_writes_nothing(toasts):
    w, calls = _window(_record(4))
    W._prev_segment(w)
    assert 4 in w._review_records
    assert w._current_seg_idx == 0 and calls["shown"] == 1
    assert calls["disk"] == 0 and calls["finish"] == 0


def test_the_move_handlers_never_reach_the_disk():
    """A move does no more disk or network work than before: neither handler
    calls the save (only the forward button's last-case branch does, through
    _finish_video)."""
    back = inspect.getsource(W._prev_segment)
    forward = inspect.getsource(W._record_answer_and_advance)
    for src in (back, forward):
        assert "_save_review(" not in src and "save_causal_review" not in src
        assert "update_corpus_index" not in src
    assert "_finish_video" not in back
    assert forward.count("self._finish_video()") == 1


def test_the_buttons_that_are_gone_and_the_ones_that_remain():
    src = inspect.getsource(W._build_ui)
    for gone in ('"Save Review"', '"Save Segment + Next"', '"Next Segment >>"',
                 '"Save Review + Next Video"', '"<< Prev Segment"', "Save + next video"):
        assert gone not in src
    assert '"Record answer + next %s >>" % self._item_words' in src
    assert '"<< Previous " + self._item_words' in src
    assert '"triage case" if self._triage_only else "segment"' in src
    assert 'QPushButton("Skip this video (nothing saved)")' in src
    for kept in ('"Flag Session (note)"', '"Escalate: bad segmentation -> re-segmentation"',
                 '"Clear -> re-enter pipeline"'):
        assert kept in src
    for old in ("_next_segment", "_save_segment_and_advance", "_save_and_next_video"):
        assert not hasattr(W, old)


def _real_window(tmp_path, monkeypatch, records):
    """A window stand-in over a temp queue whose saves are the REAL save."""
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", tmp_path, raising=False)
    bundle = tmp_path / "Processing" / "Review" / "triage" / VID
    bundle.mkdir(parents=True)
    segs = [{"segment_num": n, "pellet_num": n, "start_frame": n * 100,
             "end_frame": n * 100 + 99, "outcome": "triaged"} for n in (1, 2, 3)]
    loaded_next = []
    w = SimpleNamespace(
        video_path=bundle / f"{VID}.mp4", _video_stem=VID, _bundle_dir=None,
        _review_records=dict(records), _segment_list=segs, _triage_only=True,
        _visible_indices=lambda: [0, 1, 2],
        _collect_answers=lambda: None, _answer_problem=None,
        _algo_dir=lambda: bundle, _review_dir=lambda: bundle,
        _unmatched_answers=None, _deep_review=False, _segments_data=None,
        _status_label=_Label(), data_saved=SimpleNamespace(emit=lambda *a: None),
        _load_next_video=lambda: loaded_next.append(True))
    w._save_review = lambda: W._save_review(w)
    w._open_cases = lambda: W._open_cases(w)
    return w, bundle, loaded_next


def _answer(seg, outcome="untouched"):
    from mousereach.review import causal_review_io as cio
    return cio.build_segment_record(
        segment_num=seg, pellet_num=seg, algo_outcome="triaged", algo_causal_reach=None,
        algo_interaction_frame=None, human_outcome=outcome, human_causal_reach=None,
        is_phantom=False, agreed=False, answers={}, notes="",
        segment_span=[seg * 100, seg * 100 + 99])


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_finishing_the_video_writes_every_answer_and_loads_the_next(
        tmp_path, monkeypatch, toasts):
    from mousereach.review import causal_review_io as cio
    w, bundle, loaded_next = _real_window(
        tmp_path, monkeypatch, {n: _answer(n) for n in (1, 2, 3)})
    assert _files(tmp_path) == []                 # the walk itself wrote nothing
    W._finish_video(w)
    assert loaded_next == [True]
    doc = json.loads((bundle / f"{VID}_causal_review.json").read_text(encoding="utf-8"))
    assert all(cio.is_answered(s) for s in doc["segments"]) and len(doc["segments"]) == 3
    assert any("saving your answers" in t for t in toasts)


def test_cases_left_open_at_the_end_as_built(tmp_path, monkeypatch, toasts):
    """The behaviour as built, pending a decision (_finish_video names the
    place): the answered cases are saved, the open ones stay open in the
    file, and the reviewer is told how many are open."""
    from mousereach.review import causal_review_io as cio
    w, bundle, loaded_next = _real_window(tmp_path, monkeypatch, {1: _answer(1)})
    assert W._open_cases(w) == [2, 3]
    W._finish_video(w)
    assert loaded_next == [True]
    assert any("2 case(s) were left open" in t and "stays in triage" in t for t in toasts)
    doc = json.loads((bundle / f"{VID}_causal_review.json").read_text(encoding="utf-8"))
    by_seg = {s["segment_num"]: s for s in doc["segments"]}
    assert cio.is_answered(by_seg[1])
    assert not cio.is_answered(by_seg[2]) and not cio.is_answered(by_seg[3])


def test_skip_asks_then_writes_nothing_and_loads_the_next(tmp_path, monkeypatch, toasts):
    w, bundle, loaded_next = _real_window(
        tmp_path, monkeypatch, {1: _answer(1), 2: _answer(2)})
    asked = []
    w._ask_skip_video = lambda: (asked.append(1), True)[1]
    W._skip_video(w)
    assert asked == [1] and loaded_next == [True]
    assert w._review_records == {}                # the held answers are dropped
    assert _files(tmp_path) == []                 # nothing anywhere: no review, no index
    assert "nothing was saved" in w._status_label.text


def test_skip_declined_stays_and_keeps_the_answers(tmp_path, monkeypatch, toasts):
    w, bundle, loaded_next = _real_window(tmp_path, monkeypatch, {1: _answer(1)})
    w._ask_skip_video = lambda: False
    W._skip_video(w)
    assert loaded_next == [] and 1 in w._review_records
    assert _files(tmp_path) == []


def test_the_skip_question_is_the_agreed_one():
    assert ('"Your answers for this video will be dropped. Skip?"'
            in inspect.getsource(W._ask_skip_video))

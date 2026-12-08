"""The "N videos left" line at the top of the two review tools.

WHY: a person working through a queue of thousands wants one quiet line saying
how many videos are left and in which projects, without the tool doing any
extra work to say it. Tested here: the words for a mixed queue, a queue
narrowed to a worklist and an empty queue; that tallying thousands of names is
instant; that the count adds no folder listing and no file open to what the
tools already do; that it goes down by one when a video is finished and is made
again from the tool's own listing; and that the project names come from the
video names, never from a list in code.

Built under tmp_path with stand-in windows (no display, no real queue).
"""
import builtins
import json
import os
import time
from pathlib import Path

import pytest

import mousereach.review.causal_review_widget as crw
import mousereach.review.fix_segmentation_widget as fsw
from mousereach.review.queue_count import (
    QueueCount, RESEG_QUEUE, TRIAGE_QUEUE, queue_name_for, show_queue_line)


def _name(i, project, cohort=1):
    # A video name: <date>_<project><cohort 2><animal 2>_<tray><position>
    return "2099%04d_%s%02d%02d_P1" % (i % 10000, project, cohort, (i % 99) + 1)


def _mixed(n_a, n_b):
    return ([_name(i, "PROJA") for i in range(n_a)]
            + [_name(i + 5000, "PROJB", 2) for i in range(n_b)])


# --- the words ---------------------------------------------------------------

def test_a_mixed_queue_says_how_many_are_left_in_each_project():
    c = QueueCount(_mixed(3, 2))
    assert c.line(TRIAGE_QUEUE) == "Triage queue: 5 videos left (PROJA 3 | PROJB 2)"


def test_the_biggest_project_comes_first_and_thousands_get_a_comma():
    c = QueueCount(_mixed(28, 4300))
    assert c.line(RESEG_QUEUE) == (
        "Re-segmentation queue: 4,328 videos left (PROJB 4,300 | PROJA 28)")


def test_one_video_left_is_singular():
    assert QueueCount(_mixed(1, 0)).line(TRIAGE_QUEUE) == (
        "Triage queue: 1 video left (PROJA 1)")


def test_a_queue_narrowed_to_a_worklist_says_so():
    c = QueueCount(_mixed(0, 2), scope="your worklist only")
    assert c.line(TRIAGE_QUEUE) == (
        "Triage queue (your worklist only): 2 videos left (PROJB 2)")


def test_an_empty_queue_says_nothing_is_left():
    assert QueueCount([]).line(TRIAGE_QUEUE) == "Triage queue: nothing left"
    assert QueueCount([], scope="your worklist only").line(TRIAGE_QUEUE) == (
        "Triage queue (your worklist only): nothing left")


def test_projects_come_from_the_names_not_from_a_list():
    c = QueueCount(["20990101_QQQ0101_P1", "20990101_QQQ0102_P1", "not-a-video-name"])
    assert dict(c.by_project()) == {"QQQ": 2, "other": 1}


def test_the_queue_is_named_for_the_tool_mode():
    assert queue_name_for(triage_only=True, deep_review=False) == "Triage queue"
    assert queue_name_for(triage_only=False, deep_review=True) == "Re-segmentation queue"
    # A deep-review window is never called a triage queue, even when both are set.
    assert queue_name_for(triage_only=True, deep_review=True) == "Re-segmentation queue"
    assert queue_name_for(triage_only=False, deep_review=False) == "Review queue"


def test_tallying_five_thousand_names_takes_under_a_tenth_of_a_second():
    names = _mixed(2500, 2500)
    assert len(names) == 5000
    QueueCount(["20990101_PROJA0101_P1"]).line(TRIAGE_QUEUE)   # the first import is not the tally
    t0 = time.perf_counter()
    c = QueueCount(names)
    c.line(TRIAGE_QUEUE)
    assert time.perf_counter() - t0 < 0.1
    assert c.total == 5000


class _Label:
    def __init__(self):
        self.text, self.visible = None, None

    def setText(self, t):
        self.text = t

    def setVisible(self, v):
        self.visible = bool(v)


def test_the_line_is_hidden_when_no_queue_is_loaded_and_never_raises():
    w = type("W", (), {})()
    assert show_queue_line(w, ["x"], TRIAGE_QUEUE) is None        # no label: nowhere to show it
    w._queue_line = _Label()
    assert show_queue_line(w, None, TRIAGE_QUEUE) is None
    assert w._queue_line.visible is False
    assert show_queue_line(w, 5, TRIAGE_QUEUE) is None             # not names: no raise
    assert show_queue_line(w, _mixed(1, 1), TRIAGE_QUEUE) is not None
    assert w._queue_line.visible is True


# --- the triage / causal tool -------------------------------------------------

class _Calls:
    """Counts every folder listing, file open and stat done while it is active.

    Both ways in are counted: the os / builtins functions and the pathlib
    methods (pathlib binds its own references to the os functions when it is
    imported, so a patch on os alone would not see ``Path.exists()``).
    """

    PATH_METHODS = ("iterdir", "exists", "is_dir", "is_file", "stat", "open", "read_text",
                    "read_bytes", "glob", "rglob")

    def __init__(self):
        self.n = 0
        self._mp = pytest.MonkeyPatch()

    def __enter__(self):
        import pathlib

        def wrap(real):
            def inner(*a, **k):
                self.n += 1
                return real(*a, **k)
            return inner
        for mod, names in ((os, ("scandir", "listdir", "stat")), (builtins, ("open",)),
                           (os.path, ("exists", "isfile", "isdir"))):
            for name in names:
                self._mp.setattr(mod, name, wrap(getattr(mod, name)))
        for name in self.PATH_METHODS:
            self._mp.setattr(pathlib.Path, name, wrap(getattr(pathlib.Path, name)))
        return self

    def __exit__(self, *exc):
        self._mp.undo()


class _TriageWindow:
    """The review window's own queue methods on plain attributes."""
    load_pending_queue = crw.CausalReviewWidget.load_pending_queue
    _load_next_video = crw.CausalReviewWidget._load_next_video
    _pick_eligible = crw.CausalReviewWidget._pick_eligible
    _review_pool_paths = crw.CausalReviewWidget._review_pool_paths
    _review_pool_paths_unfiltered = crw.CausalReviewWidget._review_pool_paths_unfiltered
    _pending_dir = crw.CausalReviewWidget._pending_dir
    _review_root = crw.CausalReviewWidget._review_root

    def __init__(self, with_line=True, triage_only=True, deep_review=False):
        from types import SimpleNamespace
        self._triage_only, self._deep_review = triage_only, deep_review
        self._worklist = None
        self._group = None
        self._pool_cache = None
        self._queue_pending_dir = None
        self._bundle_dir = None
        self._reviewed_this_session = set()
        self._status_label = SimpleNamespace(text=lambda: "", setText=lambda t: None)
        self.loaded = []
        if with_line:
            self._queue_line = _Label()

    def load_from_manifest(self, manifest, bundle):
        self._bundle_dir = Path(bundle)
        self.loaded.append(Path(bundle).name)

    def _bundle_eligible(self, bundle, root):
        return True


def _queue(tmp_path, stems):
    pending = tmp_path / "Review" / "triage" / "Pending"
    pending.mkdir(parents=True, exist_ok=True)
    for s in stems:
        b = pending / s
        b.mkdir(parents=True, exist_ok=True)
        (b / "manifest.json").write_text(json.dumps({"video_stem": s}), encoding="utf-8")
    return pending


@pytest.fixture
def quiet(monkeypatch):
    for name in ("show_error", "show_info", "show_warning"):
        monkeypatch.setattr(crw, name, lambda *a, **k: None)
    monkeypatch.setattr(crw, "_pick_by_priority", lambda pool: (sorted(pool)[0], None))
    monkeypatch.setattr(crw, "_claim_for_pick", lambda window, b: True)
    monkeypatch.setattr(crw, "bundle_manifest_path", lambda d: Path(d) / "manifest.json")


STEMS = ["20990101_PROJA0101_P1", "20990102_PROJA0102_P1", "20990103_PROJB0201_P1"]


def test_the_triage_tool_shows_the_listing_it_already_made(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w.load_pending_queue(pending)
    assert w._queue_line.text == "Triage queue: 3 videos left (PROJA 2 | PROJB 1)"
    assert w._queue_line.visible is True


def test_the_count_goes_down_by_one_when_a_video_is_finished(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w.load_pending_queue(pending)
    first = w._bundle_dir.name
    w._load_next_video()
    assert w._bundle_dir.name != first
    assert w._queue_line.text == "Triage queue: 2 videos left (PROJA 1 | PROJB 1)"
    w._load_next_video()
    assert w._queue_line.text == "Triage queue: 1 video left (PROJB 1)"


def test_the_count_is_made_again_from_the_new_listing_when_the_pool_runs_out(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w.load_pending_queue(pending)
    w._load_next_video()
    w._load_next_video()                       # every listed video visited
    _queue(tmp_path, ["20990104_PROJC0301_P1"])    # staged since the window opened
    w._load_next_video()                       # the pool is listed again
    assert w._bundle_dir.name == "20990104_PROJC0301_P1"
    assert w._queue_line.text == "Triage queue: 1 video left (PROJC 1)"


def test_a_worklist_narrowed_queue_counts_only_the_worklist(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w._worklist = {STEMS[2]: {1}}
    w.load_pending_queue(pending)
    assert w._queue_line.text == (
        "Triage queue (your worklist only): 1 video left (PROJB 1)")


def test_an_empty_queue_says_nothing_is_left_in_the_triage_tool(tmp_path, quiet):
    pending = _queue(tmp_path, [])
    w = _TriageWindow()
    w.load_pending_queue(pending)
    assert w._queue_line.text == "Triage queue: nothing left"


def test_the_deep_review_window_calls_it_the_re_segmentation_queue(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS[:1])
    w = _TriageWindow(triage_only=False, deep_review=True)
    w.load_pending_queue(pending)
    assert w._queue_line.text == "Re-segmentation queue: 1 video left (PROJA 1)"


def test_the_count_adds_no_listing_and_no_file_open(tmp_path, quiet):
    """The same walk, with the line and with the line switched off: exactly
    the same number of folder listings, file opens and stats."""
    pending = _queue(tmp_path, STEMS)

    def walk():
        w = _TriageWindow()
        with _Calls() as calls:
            w.load_pending_queue(pending)
            w._load_next_video()
            w._load_next_video()
        return calls.n, w.loaded

    off = pytest.MonkeyPatch()
    try:
        off.setattr(crw, "_refresh_queue_line", lambda window: None)
        without, loaded_without = walk()
    finally:
        off.undo()
    with_line, loaded_with = walk()
    assert without > 0                       # the walk really lists and opens
    assert with_line == without
    assert loaded_with == loaded_without


# --- the re-segmentation tool --------------------------------------------------

class _FixWindow:
    _next_video = fsw.FixSegmentationWidget._next_video

    def __init__(self, bundles, current=None):
        from types import SimpleNamespace
        self._queue = list(bundles)
        self._group = None
        self.video_stem = current
        self._queue_line = _Label()
        self.header = SimpleNamespace(setText=lambda t: None)
        self.why = SimpleNamespace(setText=lambda t: None)
        self.shown = []

    def _load_bundle(self, bundle):
        self.video_stem = Path(bundle).name
        self.shown.append(self.video_stem)


def test_the_re_segmentation_tool_counts_its_queue_and_goes_down_by_one():
    bundles = [Path("q") / s for s in STEMS]
    w = _FixWindow(bundles, current=STEMS[0])
    fsw._refresh_queue_line(w)
    assert w._queue_line.text == (
        "Re-segmentation queue: 3 videos left (PROJA 2 | PROJB 1)")
    w._next_video()                           # the first video is finished
    assert w._queue_line.text == (
        "Re-segmentation queue: 2 videos left (PROJA 1 | PROJB 1)")
    assert w.shown == [STEMS[1]]


def test_the_re_segmentation_tool_says_so_when_it_is_empty():
    w = _FixWindow([])
    fsw._refresh_queue_line(w)
    assert w._queue_line.text == "Re-segmentation queue: nothing left"


def test_the_re_segmentation_tool_counts_its_listing_without_touching_disk():
    w = _FixWindow([Path("q") / s for s in STEMS])
    with _Calls() as calls:
        fsw._refresh_queue_line(w)
    assert calls.n == 0

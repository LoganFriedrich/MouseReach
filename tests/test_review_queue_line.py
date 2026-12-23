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
    assert c.line(TRIAGE_QUEUE) == "Triage queue: 5 videos left in the queue (PROJA 3 | PROJB 2)"


def test_the_biggest_project_comes_first_and_thousands_get_a_comma():
    c = QueueCount(_mixed(34, 1200))
    assert c.line(RESEG_QUEUE) == (
        "Re-segmentation queue: 1,234 videos left in the queue (PROJB 1,200 | PROJA 34)")


def test_one_video_left_is_singular():
    assert QueueCount(_mixed(1, 0)).line(TRIAGE_QUEUE) == (
        "Triage queue: 1 video left in the queue (PROJA 1)")


def test_a_queue_narrowed_to_a_worklist_says_so():
    c = QueueCount(_mixed(0, 2), scope="your worklist only")
    assert c.line(TRIAGE_QUEUE) == (
        "Triage queue (your worklist only): 2 videos left in the queue (PROJB 2)")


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

    def setToolTip(self, t):
        self.tip = t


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

    def __init__(self, with_line=True, triage_only=True, deep_review=False, needs=None):
        from types import SimpleNamespace
        # ``needs``: the names of the bundles that need a person; every other
        # bundle in the folder is skipped by the tool as needing nothing (as the
        # real _bundle_eligible does for a finished or held video). None = all.
        self._needs = None if needs is None else set(needs)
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
        return self._needs is None or Path(bundle).name in self._needs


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
    assert w._queue_line.text == "Triage queue: 3 videos left in the queue (PROJA 2 | PROJB 1)"
    assert w._queue_line.visible is True


def test_the_count_goes_down_by_one_when_a_video_is_finished(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w.load_pending_queue(pending)
    first = w._bundle_dir.name
    w._load_next_video()
    assert w._bundle_dir.name != first
    assert w._queue_line.text == "Triage queue: 2 videos left in the queue (PROJA 1 | PROJB 1)"
    w._load_next_video()
    assert w._queue_line.text == "Triage queue: 1 video left in the queue (PROJB 1)"


def test_the_count_is_made_again_from_the_new_listing_when_the_pool_runs_out(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w.load_pending_queue(pending)
    w._load_next_video()
    w._load_next_video()                       # every listed video visited
    _queue(tmp_path, ["20990104_PROJC0301_P1"])    # staged since the window opened
    w._load_next_video()                       # the pool is listed again
    assert w._bundle_dir.name == "20990104_PROJC0301_P1"
    assert w._queue_line.text == "Triage queue: 1 video left in the queue (PROJC 1)"


def test_a_worklist_narrowed_queue_counts_only_the_worklist(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS)
    w = _TriageWindow()
    w._worklist = {STEMS[2]: {1}}
    w.load_pending_queue(pending)
    assert w._queue_line.text == (
        "Triage queue (your worklist only): 1 video left in the queue (PROJB 1)")


def test_an_empty_queue_says_nothing_is_left_in_the_triage_tool(tmp_path, quiet):
    pending = _queue(tmp_path, [])
    w = _TriageWindow()
    w.load_pending_queue(pending)
    assert w._queue_line.text == "Triage queue: nothing left"


def test_the_deep_review_window_calls_it_the_re_segmentation_queue(tmp_path, quiet):
    pending = _queue(tmp_path, STEMS[:1])
    w = _TriageWindow(triage_only=False, deep_review=True)
    w.load_pending_queue(pending)
    assert w._queue_line.text == "Re-segmentation queue: 1 video left in the queue (PROJA 1)"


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


# --- the walk: eligible and ineligible bundles ---------------------------------

SIX = ["2099010%d_PROJA010%d_P1" % (i, i) for i in range(1, 7)]


def _walk(tmp_path, needs):
    """Open the tool on the six bundles, then press 'next' until it is done.
    Returns [(the bundle on screen or None, the line's text)] for every step."""
    pending = _queue(tmp_path, SIX)
    w = _TriageWindow(needs=needs)
    seen = []
    w.load_pending_queue(pending)
    seen.append((w._bundle_dir.name if w._bundle_dir else None, w._queue_line.text))
    for _ in range(10):
        before = w._bundle_dir
        w._load_next_video()
        if w._bundle_dir == before:             # nothing more was loaded: the walk ended
            seen.append((None, w._queue_line.text))
            break
        seen.append((w._bundle_dir.name, w._queue_line.text))
    return seen


def _n(text):
    import re
    m = re.search(r": (\d+) videos? left in the queue", text)
    return int(m.group(1)) if m else 0


@pytest.mark.parametrize("needs_idx", [(0, 3), (1, 4), (2, 5), (0, 1), (4, 5), (1,), (0, 1, 2, 3, 4, 5)])
def test_the_count_is_the_videos_not_yet_gone_past_whatever_needs_review(
        tmp_path, quiet, needs_idx):
    """Six bundles, only some need a person. The tool skips the others by
    itself; each one it moves past takes one off, so the line is always six
    minus the place of the bundle on screen in the order the tool walks, and
    it ends at 'nothing left' when the walk ends, not before."""
    seen = _walk(tmp_path, [SIX[i] for i in needs_idx])
    shown = [name for name, _ in seen if name]
    assert shown == [SIX[i] for i in needs_idx]            # the walk answers exactly those
    counts = [_n(text) for _, text in seen]
    for name, text in seen:
        if name:
            assert _n(text) == 6 - SIX.index(name), (name, text)
    assert counts == sorted(counts, reverse=True)           # never goes up
    assert seen[-1][0] is None                              # the walk ended
    assert seen[-1][1] == "Triage queue: nothing left"
    assert all("nothing left" not in text for name, text in seen if name)


def test_the_reviewers_case_six_bundles_two_need_review(tmp_path, quiet):
    """The line must not say 6 and then 1: with the first and fourth bundles
    needing review it says 6, then 3 (three bundles passed), then nothing."""
    seen = _walk(tmp_path, [SIX[0], SIX[3]])
    assert [text for _, text in seen] == [
        "Triage queue: 6 videos left in the queue (PROJA 6)",
        "Triage queue: 3 videos left in the queue (PROJA 3)",
        "Triage queue: nothing left",
    ]


def test_a_skipped_bundle_is_counted_down_even_when_the_folder_is_listed_again(
        tmp_path, quiet):
    """The skipped bundles are still in the folder when the tool lists it again
    at the end; they must not come back into the count."""
    pending = _queue(tmp_path, SIX)
    w = _TriageWindow(needs=[SIX[0]])
    w.load_pending_queue(pending)
    assert _n(w._queue_line.text) == 6
    w._load_next_video()                                   # one answered, five skipped, relisted
    assert w._queue_line.text == "Triage queue: nothing left"


def test_a_bundle_skipped_earlier_does_not_come_back_into_the_count_at_a_relist(
        tmp_path, quiet):
    """The folder is listed again when the pool runs out, and a bundle staged
    since then is picked at once. Every bundle the tool skipped before is in the
    new listing too; it must stay counted as passed, or the line would jump up."""
    pending = _queue(tmp_path, SIX)
    new = "20990100_PROJA0100_P1"                       # sorts (and is picked) first
    w = _TriageWindow(needs=[SIX[0], SIX[3], new])
    w.load_pending_queue(pending)
    lines = [w._queue_line.text]
    w._load_next_video()                                # SIX[0] answered, two skipped
    lines.append(w._queue_line.text)
    _queue(tmp_path, [new])                             # staged while the person worked
    w._load_next_video()                                # SIX[3] answered, two skipped, relisted
    assert w._bundle_dir.name == new
    lines.append(w._queue_line.text)
    counts = [_n(t) for t in lines]
    assert counts == [6, 3, 1], lines
    w._load_next_video()                                # the new one answered: the walk ends
    assert w._queue_line.text == "Triage queue: nothing left"


def test_the_tooltip_says_exactly_what_is_counted():
    pytest.importorskip("qtpy")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])      # noqa: F841 (kept alive)
    from mousereach.review.queue_count import make_queue_line_label, CHECKED_TOOLTIP
    tip = make_queue_line_label().toolTip()
    # The listing's size, minus what the tool has moved past; some of the
    # listed videos may need nothing, and the tool skips those.
    assert "listed" in tip and "need no review" in tip and "skips" in tip
    assert "need a person" not in tip.replace("may need no review", "")   # it is not the "needs review" count
    checked = make_queue_line_label(CHECKED_TOOLTIP).toolTip()
    assert checked != tip and "already checked" in checked


# --- the re-segmentation tool --------------------------------------------------

class _FixWindow:
    _next_video = fsw.FixSegmentationWidget._next_video

    def _drop_videos_that_left(self):   # these paths are only names
        pass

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
    # The re-segmentation panel has room for the count only (one short line);
    # the split by project is the line's tooltip.
    assert w._queue_line.text == "3 videos left"
    assert w._queue_line.tip == (
        "Re-segmentation queue: 3 videos left in the queue (PROJA 2 | PROJB 1)")
    w._next_video()                           # the first video is finished
    assert w._queue_line.text == "2 videos left"
    assert w._queue_line.tip == (
        "Re-segmentation queue: 2 videos left in the queue (PROJA 1 | PROJB 1)")
    assert w.shown == [STEMS[1]]


def test_the_re_segmentation_tool_says_so_when_it_is_empty():
    w = _FixWindow([])
    fsw._refresh_queue_line(w)
    assert w._queue_line.text == "nothing left"
    assert w._queue_line.tip == "Re-segmentation queue: nothing left"


def test_the_re_segmentation_tool_counts_its_listing_without_touching_disk():
    w = _FixWindow([Path("q") / s for s in STEMS])
    with _Calls() as calls:
        fsw._refresh_queue_line(w)
    assert calls.n == 0

"""The review return's per-bundle status survives a restart of the watcher.

WHY: after every start the return scan read every bundle of the triage queue
over the share again (about a second each, an hour for a queue of thousands),
because the status of each bundle was remembered in memory only; the watcher
did nothing else meanwhile and did not look at its stop flag. The statuses are
now kept in a file in the processing root.

WHAT MUST HOLD (each is a test below):
  * the same queue gives the same actions with the cache, without it, and
    after a restart on a warm file -- the cache decides nothing;
  * after a restart a bundle that did not change is not read (zero reads), a
    bundle that changed, is new, or whose entry does not read back is read in
    full and acted on;
  * everything a status was worked out from is in the fingerprint: the
    bundle's files, the ground truth, the durable copy of the review, the
    filed copy, the copy in the other queue;
  * a damaged or missing file, a changed rule, a status worked out from an
    input that could not be read: a full read, one log line, never a crash,
    never a skipped bundle;
  * the file holds only bundles that are still in the queue;
  * a stop is seen between two bundles, and what was read is kept.

tmp_path only, invented ids; the real processing root is never named.
"""
import ast
import dataclasses
import json
import logging
import os
from pathlib import Path

import pytest

import mousereach.watcher.review_return as rr
import mousereach.watcher.review_gate as rg
import mousereach.review.causal_review_io as crio
import mousereach.review.triage_status as ts

STEMS = {
    "answered": "20240101_ABC0201_P1",       # a person answered its pellet: returned
    "waiting": "20240101_ABC0202_P1",        # not answered: stays
    "durable": "20240101_ABC0203_P1",        # answered, but only in the durable copy
    "filed": "20240101_ABC0204_P1",          # answered, but only in the filed copy
}


class FakeDB:
    def get_video(self, vid):
        return {"video_id": vid, "state": "triage"}

    def force_state(self, *a, **k):
        pass


class World:
    """One scratch pipeline and what the scan did in it."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.mp = monkeypatch
        self.triage = tmp_path / "Review" / "triage"
        self.deep = tmp_path / "Review" / "deep_review"
        self.triage.mkdir(parents=True)
        self.deep.mkdir(parents=True)
        self.proc = tmp_path / "proc"
        self.local = tmp_path / "local"
        self.local.mkdir()
        self.cache = self.local / "review_status_cache.json"
        self.gt = {}
        self.reads = []
        self.returned = []
        self.routed = []
        self.return_ok = True
        monkeypatch.setattr(rr.Paths, "TRIAGE_REVIEW", self.triage)
        monkeypatch.setattr(rr.Paths, "DEEP_REVIEW", self.deep)
        monkeypatch.setattr(rr.Paths, "REVIEW_ROOT", tmp_path / "Review")
        monkeypatch.setattr(rr.Paths, "ANALYZED_OUTPUT", tmp_path / "Analyzed", raising=False)
        monkeypatch.setattr(rr.Paths, "NAS_ROOT", tmp_path, raising=False)
        monkeypatch.setattr(crio, "_default_index_dir", lambda: tmp_path / "review_records")
        monkeypatch.setattr(crio, "gt_index", lambda refresh=False: self.gt)
        monkeypatch.setattr(rr.time, "sleep", lambda s: None)
        real = rr.triage_status

        def spy(bundle, stem, problems=None):
            self.reads.append(stem)
            if problems is None:
                return real(bundle, stem)
            return real(bundle, stem, problems=problems)
        monkeypatch.setattr(rr, "triage_status", spy)
        monkeypatch.setattr(rg, "route_to_queue",
                            lambda stem, *a, **k: self.routed.append(stem))
        monkeypatch.setattr(rr, "_return_to_processing",
                            lambda bundle, stem, pd, db, reason: (
                                self.returned.append((stem, reason)) or self.return_ok))
        self.restart()

    # A new process: nothing is in memory.
    def restart(self):
        mp = self.mp
        mp.setattr(rr, "_status_cache", {})
        mp.setattr(rr, "_bench_cache", {})
        mp.setattr(rr, "_leftover_cache", {})
        mp.setattr(rr, "_superseded_cache", {})
        mp.setattr(rr, "_qc_recheck_cache", {})
        mp.setattr(rr, "_return_retry_after", {})
        mp.setattr(rr, "_held_unsegmented_logged", set())
        mp.setattr(rr, "_both_queues_logged", set())
        mp.setattr(rr, "_code_stamps", {})
        mp.setattr(rr, "_disk", rr._DiskCache())
        mp.setattr(crio, "_GT_INDEX_CACHE", None)
        self.reads.clear()
        self.returned.clear()
        self.routed.clear()

    def bundle(self, stem, answered=False, queue=None):
        """A triage bundle: failed segmentation a person cleared, one pellet
        asked; answered or not (the shape test_review_return_cleared uses)."""
        b = (queue or self.triage) / stem
        b.mkdir(parents=True)
        (b / f"{stem}_segments.json").write_text(
            json.dumps({"overall_confidence": 0.0, "boundaries": []}), encoding="utf-8")
        (b / f"{stem}_pellet_outcomes.json").write_text(
            json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}),
            encoding="utf-8")
        (b / f"{stem}_deep_review_cleared.json").write_text(
            json.dumps({"cleared_by": "tester"}), encoding="utf-8")
        if answered:
            self.answer(b / f"{stem}_causal_review.json")
        return b

    @staticmethod
    def answer(path, who="tester"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"reviewer": who, "segments": [
            {"segment_num": 3, "human": {"outcome": "untouched"},
             "answers": {"reviewed": True}}]}), encoding="utf-8")

    def durable(self, stem):
        return crio.durable_review_path(stem)

    def filed(self, stem):
        return crio.review_dirs(stem)[-1] / f"{stem}_causal_review.json"

    def queue(self):
        """The usual queue of this file's tests."""
        self.bundle(STEMS["answered"], answered=True)
        self.bundle(STEMS["waiting"])
        self.bundle(STEMS["durable"])
        self.answer(self.durable(STEMS["durable"]))
        self.bundle(STEMS["filed"])
        self.answer(self.filed(STEMS["filed"]))

    def sound_bundle(self, stem):
        """A triage bundle whose segmentation did not fail, one pellet asked,
        every file old enough for the hand-score recheck to look at it."""
        b = self.triage / stem
        b.mkdir(parents=True)
        (b / f"{stem}_segments.json").write_text(
            json.dumps({"overall_confidence": 0.9, "boundaries": [0, 1000, 2000, 3000]}),
            encoding="utf-8")
        (b / f"{stem}_pellet_outcomes.json").write_text(
            json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}),
            encoding="utf-8")
        old = 1_000_000_000
        for f in b.iterdir():
            os.utime(f, (old, old))
        return b

    def scan(self, cache=True, should_stop=None, limit=rr.MAX_RETURNS_PER_SCAN):
        self.returned.clear()
        self.routed.clear()
        summary = rr.scan_review_queues(
            FakeDB(), self.proc, limit, cache_path=self.cache if cache else None,
            should_stop=should_stop)
        return summary, sorted(self.returned), sorted(self.routed)

    def doc(self):
        return json.loads(self.cache.read_text(encoding="utf-8"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# --------------------------------------------------------- the cache decides nothing

def test_the_queue_gets_the_same_actions_without_the_cache_cold_and_warm(world):
    world.queue()
    expected_returned = sorted((STEMS[k], "triage_cleared")
                               for k in ("answered", "durable", "filed"))

    plain = world.scan(cache=False)
    assert plain[1] == expected_returned and not world.cache.exists()
    assert len(world.reads) == 4, "without a cache every bundle is read"

    world.restart()
    cold = world.scan()
    assert world.cache.is_file()
    assert len(world.reads) == 4

    world.restart()
    warm = world.scan()
    assert world.reads == [], "a bundle that did not change is not read after a restart"
    assert plain == cold == warm


def test_a_diverted_bundle_is_diverted_the_same_with_and_without_the_cache(world):
    """A bundle whose segmentation failed and that nobody cleared goes to the
    re-segmentation queue: the move is the scan's, whatever its status came from."""
    stem = "20240101_ABC0210_P1"
    b = world.bundle(stem)
    (b / f"{stem}_deep_review_cleared.json").unlink()         # nobody cleared it
    world.bundle("20240101_ABC0211_P1", answered=True)

    plain = world.scan(cache=False)
    assert plain[2] == [stem]
    world.restart()
    cold = world.scan()
    world.restart()
    warm = world.scan()
    assert world.reads == []
    assert plain == cold == warm


def test_a_second_scan_in_the_same_run_reads_nothing_and_keeps_working(world):
    world.queue()
    first = world.scan()
    world.reads.clear()
    assert world.scan() == first
    assert world.reads == []


def test_without_a_cache_path_nothing_is_written_or_read(world):
    world.queue()
    world.scan(cache=False)
    world.restart()
    world.scan(cache=False)
    assert len(world.reads) == 4
    assert not list(world.local.iterdir())


# --------------------------------------------------------- what is read again

def test_a_bundle_changed_after_caching_is_read_and_acted_on(world):
    world.queue()
    world.scan()
    waiting = world.triage / STEMS["waiting"]
    world.answer(waiting / f"{STEMS['waiting']}_causal_review.json")   # a person answers it

    world.restart()
    summary, returned, _ = world.scan()

    assert world.reads == [STEMS["waiting"]], "only the changed bundle is read"
    assert (STEMS["waiting"], "triage_cleared") in returned


def test_a_reviewed_bundle_that_appears_while_the_watcher_is_stopped_is_picked_up(world):
    world.queue()
    world.scan()
    new = "20240101_ABC0209_P1"
    world.bundle(new, answered=True)                    # arrives while nothing runs

    world.restart()
    summary, returned, _ = world.scan()

    assert world.reads == [new]
    assert (new, "triage_cleared") in returned
    assert summary["triage_returned"] == 4


def test_an_answer_saved_only_in_the_durable_copy_is_noticed_after_a_restart(world):
    world.queue()
    waiting = STEMS["waiting"]
    world.scan()
    world.answer(world.durable(waiting))                # the bundle's own files are the same

    world.restart()
    _, returned, _ = world.scan()

    assert world.reads == [waiting]
    assert (waiting, "triage_cleared") in returned


def test_an_answer_saved_only_in_the_filed_copy_is_noticed_after_a_restart(world):
    world.queue()
    waiting = STEMS["waiting"]
    world.scan()
    world.answer(world.filed(waiting))                  # not in the cheap in-memory key

    world.restart()
    _, returned, _ = world.scan()

    assert world.reads == [waiting]
    assert (waiting, "triage_cleared") in returned


def test_ground_truth_appearing_for_a_video_is_noticed_after_a_restart(world, tmp_path):
    world.queue()
    waiting = STEMS["waiting"]
    world.scan()
    gt = tmp_path / "gt" / f"{waiting}_unified_ground_truth.json"
    gt.parent.mkdir()
    gt.write_text("{}", encoding="utf-8")
    world.gt[waiting] = gt

    world.restart()
    world.scan()

    assert world.reads == [waiting]


def _digest(world, stem):
    b = world.triage / stem
    key = (rr._bundle_signature(b), rr._gt_signature(stem), rr._durable_signature(stem))
    return rr._status_digest(b, stem, key)


def test_the_fingerprint_changes_with_every_input_of_a_status(world, tmp_path):
    stem = STEMS["waiting"]
    world.bundle(stem)
    seen = {_digest(world, stem)}
    assert None not in seen
    assert _digest(world, stem) in seen, "the same files give the same fingerprint"

    def changed(label):
        d = _digest(world, stem)
        assert d is not None and d not in seen, label
        seen.add(d)

    world.answer(world.triage / stem / f"{stem}_causal_review.json")
    changed("a file of the bundle")
    world.answer(world.durable(stem))
    changed("the durable copy")
    world.answer(world.filed(stem))
    changed("the filed copy")
    world.answer(world.deep / stem / f"{stem}_causal_review.json")
    changed("the copy in the other queue")
    world.answer(world.filed(stem), who="someone else")      # same size? make it differ
    (world.filed(stem)).write_text("{}", encoding="utf-8")
    changed("the filed copy rewritten")
    gt = tmp_path / "gt.json"
    gt.write_text("{}", encoding="utf-8")
    world.gt[stem] = gt
    changed("ground truth")
    os.utime(gt, (1, 1))
    changed("ground truth's modified time")
    gt.write_text('{"a": 1}', encoding="utf-8")
    os.utime(gt, (1, 1))
    changed("ground truth's size, with the same modified time")


def test_the_fingerprint_follows_the_tray_types_rule(world, monkeypatch):
    stem = STEMS["waiting"]
    world.bundle(stem)
    before = _digest(world, stem)
    monkeypatch.setattr(rr, "is_outcome_free_tray", lambda s: True)
    assert _digest(world, stem) != before


def test_a_review_place_that_cannot_be_told_from_an_absent_file_gives_no_fingerprint(
        world, monkeypatch):
    stem = STEMS["waiting"]
    world.bundle(stem)

    class Odd:
        def stat(self):
            raise PermissionError("the share did not answer")
    monkeypatch.setattr(crio, "review_copy_paths", lambda *a, **k: [Odd()])
    assert _digest(world, stem) is None


# --------------------------------------------------------- damaged, foreign, stale files

def _log_lines(caplog, text):
    return [r for r in caplog.records
            if r.name == "mousereach.watcher.review_return" and text in r.getMessage()]


@pytest.mark.parametrize("content", ["{not json", "[]", "", '{"format": 99}'])
def test_a_damaged_cache_file_means_a_full_scan_with_one_log_line(world, caplog, content):
    world.queue()
    world.cache.write_text(content, encoding="utf-8")
    caplog.set_level(logging.INFO, logger="mousereach.watcher.review_return")

    summary, returned, _ = world.scan()

    assert len(world.reads) == 4 and summary["triage_returned"] == 3
    assert len(_log_lines(caplog, "first scan reads every bundle")) == 1
    assert len(_log_lines(caplog, "status cache")) == 1
    assert world.doc()["format"] == rr.STATUS_CACHE_FORMAT, "and it is rewritten whole"


def test_a_cache_file_without_its_sections_is_a_full_scan_with_one_log_line(world, caplog):
    world.queue()
    world.cache.write_text(json.dumps({"format": rr.STATUS_CACHE_FORMAT, "statuses": 7}), encoding="utf-8")
    caplog.set_level(logging.INFO, logger="mousereach.watcher.review_return")
    world.scan()
    assert len(world.reads) == 4
    assert len(_log_lines(caplog, "kept from the last run")) == 1


def test_a_missing_cache_file_is_one_log_line_and_a_full_scan(world, caplog):
    world.queue()
    caplog.set_level(logging.INFO, logger="mousereach.watcher.review_return")
    world.scan()
    assert len(world.reads) == 4
    assert len(_log_lines(caplog, "no status cache")) == 1


def test_an_entry_that_does_not_read_back_is_read_in_full(world):
    world.queue()
    expected = world.scan()
    doc = world.doc()
    entries = doc["statuses"]["entries"]
    victim = str(world.triage / STEMS["answered"])
    del entries[victim]["s"]["triaged"]                       # damaged
    entries[str(world.triage / STEMS["waiting"])]["s"]["triaged"] = "x"  # wrong type
    world.cache.write_text(json.dumps(doc), encoding="utf-8")

    world.restart()
    assert world.scan() == expected
    assert sorted(world.reads) == sorted([STEMS["answered"], STEMS["waiting"]])


def test_another_video_status_under_a_bundles_name_is_not_trusted(world):
    world.queue()
    expected = world.scan()
    doc = world.doc()
    e = doc["statuses"]["entries"]
    a, w = str(world.triage / STEMS["answered"]), str(world.triage / STEMS["waiting"])
    e[a]["s"], e[w]["s"] = e[w]["s"], e[a]["s"]
    world.cache.write_text(json.dumps(doc), encoding="utf-8")

    world.restart()
    assert world.scan() == expected
    assert sorted(world.reads) == sorted([STEMS["answered"], STEMS["waiting"]])


def test_a_changed_rule_means_every_bundle_is_read_again(world, caplog, monkeypatch):
    world.queue()
    expected = world.scan()
    world.restart()
    monkeypatch.setattr(rr, "_status_code_stamp", lambda: "another-code")
    caplog.set_level(logging.INFO, logger="mousereach.watcher.review_return")

    assert world.scan() == expected
    assert len(world.reads) == 4
    assert len(_log_lines(caplog, "no statuses")) == 1


def _with_source_edited(monkeypatch, name, edit):
    """Every read of the source file ``name`` returns ``edit(text)``."""
    real = Path.read_text

    def read(self, *a, **k):
        text = real(self, *a, **k)
        return edit(text) if self.name == name else text
    monkeypatch.setattr(Path, "read_text", read)
    rr._code_stamps.clear()


def test_the_stamp_follows_the_code_a_status_reaches(world, monkeypatch):
    first = rr._status_code_stamp()
    assert first and first == rr._status_code_stamp()
    _with_source_edited(monkeypatch, "triage_status.py",
                        lambda t: t.replace("c <= 0.0", "c <= 0.5"))      # a rule changed
    assert rr._status_code_stamp() != first


def test_the_stamp_follows_a_function_of_the_big_module_that_a_status_reaches(
        world, monkeypatch):
    first = rr._status_code_stamp()
    src = Path(crio.__file__).read_text(encoding="utf-8")
    assert "def review_copy_paths(" in src
    _with_source_edited(monkeypatch, "causal_review_io.py", lambda t: t.replace(
        "    out, seen = [], set()\n    for p in paths:",
        "    out, seen = [], set()\n    paths = list(reversed(paths))\n    for p in paths:"))
    assert rr._status_code_stamp() != first


def test_the_stamp_ignores_a_part_of_the_big_module_that_a_status_never_reaches(
        world, monkeypatch):
    """A busy module's other functions (here the one that flags a session) can
    change without costing a restart an hour. Comments and spacing too."""
    first = rr._status_code_stamp()
    _with_source_edited(monkeypatch, "causal_review_io.py", lambda t: t.replace(
        "def flag_session(", "# a comment\n\n\ndef flag_session(").replace(
        'def flag_session(video_stem: str, review_root: Path, reason: str = "",',
        'def flag_session(video_stem: str, review_root: Path, reason: str = "",\n'
        '                 _extra_unused=None,', 1))
    assert rr._status_code_stamp() == first
    _with_source_edited(monkeypatch, "triage_status.py", lambda t: t + "\n\n# only a comment\n")
    assert rr._status_code_stamp() == first


def test_line_endings_do_not_change_the_stamp(world, monkeypatch):
    first = rr._status_code_stamp()
    _with_source_edited(monkeypatch, "triage_status.py",
                        lambda t: t.replace("\r\n", "\n").replace("\n", "\r\n"))
    assert rr._status_code_stamp() == first


def test_the_closure_takes_in_what_the_code_uses_and_only_that():
    seed = "m.seed"
    base = {
        "m.seed": "from .big import used_a\ndef top():\n    return used_a() + K\nK = 1\n",
        "m.big": ("def used_a():\n    return helper() + 1\n"
                  "def helper():\n    return 2\n"
                  "def unrelated():\n    return 3\n"),
    }
    stamp = rr._closure_stamp(base, seed)

    def changed(module, old, new):
        src = dict(base)
        src[module] = src[module].replace(old, new)
        return rr._closure_stamp(src, seed) != stamp

    assert changed("m.big", "return 2", "return 22"), "a helper the code calls"
    assert changed("m.big", "helper() + 1", "helper() + 2"), "a function it calls"
    assert changed("m.seed", "K = 1", "K = 2"), "a constant it uses"
    assert not changed("m.big", "return 3", "return 33"), "a function nothing calls"
    assert not changed("m.big", "def helper():", "# a comment\ndef helper():"), "a comment"
    assert not changed("m.big", "def unrelated():\n", "def unrelated():\n\n"), "spacing"
    assert not changed("m.seed", "return used_a() + K", "return used_a()   +   K"), "spacing"
    moved = {"m.seed": base["m.seed"],
             "m.big": ("def unrelated():\n    return 3\n"
                       "def helper():\n    return 2\n"
                       "def used_a():\n    return helper() + 1\n")}
    assert rr._closure_stamp(moved, seed) == stamp, "the order of definitions"


def test_a_status_worked_out_from_an_unreadable_file_is_never_kept(world):
    world.queue()
    bad = world.triage / STEMS["waiting"] / f"{STEMS['waiting']}_pellet_outcomes.json"
    bad.write_text("{cut off", encoding="utf-8")
    world.scan()
    kept = world.doc()["statuses"]["entries"]
    assert str(world.triage / STEMS["waiting"]) not in kept
    assert str(world.triage / STEMS["answered"]) in kept

    # The share answers again (the file is the same bytes here, so mend it
    # the way a retry would find it): the bundle is read, and then kept.
    bad.write_text(json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}),
                   encoding="utf-8")
    world.restart()
    world.scan()
    assert world.reads == [STEMS["waiting"]]
    assert str(world.triage / STEMS["waiting"]) in world.doc()["statuses"]["entries"]


def test_the_problems_list_names_what_could_not_be_read(world):
    stem = STEMS["waiting"]
    b = world.bundle(stem)
    (b / f"{stem}_pellet_outcomes.json").write_text("{cut off", encoding="utf-8")
    (b / f"{stem}_causal_review.json").write_text("{cut off", encoding="utf-8")
    problems = []
    ts.triage_status(b, stem, problems=problems)
    assert len(problems) >= 2 and all(isinstance(p, str) for p in problems)
    clean = []
    world.answer(b / f"{stem}_causal_review.json")
    (b / f"{stem}_pellet_outcomes.json").write_text(
        json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}), encoding="utf-8")
    ts.triage_status(b, stem, problems=clean)
    assert clean == []


def test_a_status_that_would_not_read_back_as_it_is_is_used_but_not_kept(world):
    """A segments file whose needs_human holds a thing of another kind than
    the code expects: the status is worked out and acted on, as before, and is
    not written to the cache file (it would come back as another status)."""
    world.queue()
    odd = STEMS["waiting"]
    seg = world.triage / odd / f"{odd}_segments.json"
    seg.write_text(json.dumps({"overall_confidence": 0.0, "boundaries": [],
                               "needs_human": [{"why": 1}, 7]}), encoding="utf-8")

    summary, returned, _ = world.scan()

    assert summary["triage_returned"] == 3 and len(world.reads) == 4
    kept = world.doc()["statuses"]["entries"]
    assert str(world.triage / odd) not in kept and len(kept) == 3
    world.restart()
    world.scan()
    assert world.reads == [odd], "read again after a restart, nothing else"


# --------------------------------------------------------- the file stays small

def test_bundles_that_left_the_queue_leave_the_file(world):
    world.queue()
    world.scan()
    assert len(world.doc()["statuses"]["entries"]) == 4
    import shutil
    shutil.rmtree(world.triage / STEMS["waiting"])

    world.restart()
    world.scan()

    entries = world.doc()["statuses"]["entries"]
    assert sorted(Path(k).name for k in entries) == sorted(
        STEMS[k] for k in ("answered", "durable", "filed"))


def test_a_queue_that_cannot_be_listed_does_not_empty_the_file(world):
    world.queue()
    world.scan()
    import shutil
    moved = world.tmp / "moved"
    shutil.move(str(world.triage), str(moved))          # the share did not answer
    world.restart()
    world.scan()
    assert len(world.doc()["statuses"]["entries"]) == 4


def test_a_filtered_scan_never_writes_the_file(world):
    world.queue()
    world.scan()
    before = world.cache.read_bytes()
    world.restart()
    shutil_target = world.triage / STEMS["waiting"]
    shutil_target.rename(world.triage / (STEMS["waiting"] + "_x"))
    rr.scan_review_queues(FakeDB(), world.proc, only=[STEMS["answered"]],
                          cache_path=world.cache)
    assert world.cache.read_bytes() == before


def test_a_scan_that_spends_its_budget_keeps_the_statuses_it_deferred(world):
    """Bundles the budget keeps the scan from looking at are in the queue: their
    statuses stay (they were dropped, and read again at the next scan)."""
    for n in range(6):
        world.bundle(f"20240101_ABC03{n:02d}_P1", answered=(n < 3))
    world.return_ok = False
    world.scan()                                    # every bundle read, none taken back
    assert len(world.doc()["statuses"]["entries"]) == 6

    world.return_ok = True
    summary, returned, _ = world.scan(limit=1)      # the budget is spent after one
    assert summary["triage_returned"] == 1 and summary["deferred"] > 0
    assert len(world.doc()["statuses"]["entries"]) == 6
    assert len(rr._status_cache) == 6

    world.restart()
    world.return_ok = False
    world.reads.clear()
    world.scan()
    assert world.reads == [], "nothing is read after a restart"


# --------------------------------------------------------- stop

def test_a_stop_is_seen_between_two_bundles_and_what_was_read_is_kept(world):
    for n in range(6):
        world.bundle(f"20240101_ABC04{n:02d}_P1", answered=False)
    asked = []

    def stop_after_two():
        asked.append(1)
        return len(asked) > 2

    summary, returned, routed = world.scan(should_stop=stop_after_two)

    assert summary["stopped"] == 1
    assert len(world.reads) == 2, "two bundles were looked at, then the scan ended"
    assert returned == [] and routed == []
    assert len(world.doc()["statuses"]["entries"]), "what was read is on disk"
    assert len(world.doc()["statuses"]["entries"]) == 2

    world.restart()
    summary, _, _ = world.scan()
    assert len(world.reads) == 4, "the restart reads only the four it had not reached"
    assert "stopped" not in summary


def test_a_stopped_scan_does_not_prune_or_repair(world, monkeypatch):
    world.queue()
    world.scan()
    repaired = []
    monkeypatch.setattr(rr, "repair_unfinished_routes",
                        lambda **k: repaired.append(1) or {})
    rr._status_cache["a bundle that left the queue"] = ("key", "status")
    world.reads.clear()

    summary, _, _ = world.scan(should_stop=lambda: True)

    assert summary["stopped"] == 1 and world.reads == []
    assert "a bundle that left the queue" in rr._status_cache
    assert repaired == []
    assert len(world.doc()["statuses"]["entries"]) == 4


def test_a_stop_leaves_no_bundle_half_returned(world, monkeypatch):
    """The stop is asked before a bundle, never in the middle of one: a bundle
    the scan began is returned whole (the return itself is all or nothing)."""
    for n in range(4):
        world.bundle(f"20240101_ABC05{n:02d}_P1", answered=True)
    calls = []

    def stop():
        calls.append("asked")
        return len([c for c in calls if c == "asked"]) > 2

    real = rr._return_to_processing

    def returning(bundle, stem, pd, db, reason):
        calls.append(stem)
        return real(bundle, stem, pd, db, reason)
    monkeypatch.setattr(rr, "_return_to_processing", returning)

    world.scan(should_stop=stop)

    # ask, return, ask, return, ask(stop): never a return between an ask that
    # said stop and the end
    assert calls == ["asked", "20240101_ABC0500_P1", "asked", "20240101_ABC0501_P1",
                     "asked"]


def test_a_stop_is_seen_in_the_resegmentation_queue_too(world):
    for n in range(3):
        b = world.deep / f"20240101_ABC06{n:02d}_P1"
        b.mkdir()
        (b / "x.json").write_text("{}", encoding="utf-8")
    summary, _, _ = world.scan(should_stop=lambda: True)
    assert summary.get("stopped") == 1


# --------------------------------------------------------- the hand-score test

def _bench_world(world, monkeypatch, held):
    """A triage bundle quiet for an hour, a lab that has a hand-scores file."""
    import mousereach.watcher.hand_scores as hs
    stem = STEMS["waiting"]
    b = world.sound_bundle(stem)
    monkeypatch.setattr(hs, "settings", lambda: {"path": "scores.csv"})
    monkeypatch.setattr(hs, "scores_pair_stamp", lambda: (1.0, 1.0))
    calls = []
    monkeypatch.setattr(rr, "_held_over_hand_scores",
                        lambda out: calls.append(1) or held)
    monkeypatch.setattr(rr, "_bench_act", lambda *a, **k: rr.BENCH_NOTHING)
    return stem, b, calls


def test_a_bundle_not_held_over_its_hand_scores_is_not_read_again_after_a_restart(
        world, monkeypatch):
    stem, b, calls = _bench_world(world, monkeypatch, held=False)
    world.scan()
    assert calls == [1]
    assert list(world.doc()["not_held"]["entries"]) == [str(b)]

    world.restart()
    world.scan()
    assert calls == [1], "its outcomes file was not read again"

    (b / f"{stem}_pellet_outcomes.json").write_text(
        json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}], "x": 1}),
        encoding="utf-8")
    old = 1_000_000_000
    os.utime(b / f"{stem}_pellet_outcomes.json", (old, old))
    world.restart()
    world.scan()
    assert calls == [1, 1], "a changed bundle is read"


def test_a_bundle_held_over_its_hand_scores_is_always_read_again(world, monkeypatch):
    stem, b, calls = _bench_world(world, monkeypatch, held=True)
    world.scan()
    world.restart()
    world.scan()
    assert calls == [1, 1]
    assert world.doc()["not_held"]["entries"] == {}


# --------------------------------------------------------- the status itself

def _full_status():
    return ts.TriageStatus(
        video_id="20240101_ABC0201_P1", seg_failed=True, seg_needs_human=["a", "b"],
        triaged={1, 2, 3}, resolved={2}, unresolved={1, 3}, seg_corrected={4},
        seg_human_fixed=True, too_short={5: (10, 12), 7: (100, 101)}, ghost={9},
        reach_outside={6: "its reach is outside"})


def test_a_status_reads_back_exactly_as_it_was_written():
    st = _full_status()
    back = ts.TriageStatus.from_dict(json.loads(json.dumps(st.to_dict())))
    assert back == st
    assert back.too_short[5] == (10, 12) and isinstance(back.too_short[5], tuple)
    assert all(isinstance(k, int) for k in back.reach_outside)
    empty = ts.TriageStatus(video_id="v", seg_failed=False)
    assert ts.TriageStatus.from_dict(json.loads(json.dumps(empty.to_dict()))) == empty


def test_every_field_of_a_status_is_written():
    """A field added to TriageStatus without being added to to_dict fails here
    (and would otherwise be read back as nothing from a cache on disk)."""
    st = _full_status()
    assert set(st.to_dict()) == {f.name for f in dataclasses.fields(ts.TriageStatus)}
    for f in dataclasses.fields(ts.TriageStatus):
        assert getattr(st, f.name) not in (None, False, set(), {}, []), (
            f"_full_status leaves {f.name} empty: the round trip would not prove it")


@pytest.mark.parametrize("damage", [
    lambda d: d.pop("ghost"),
    lambda d: d.update(extra=1),
    lambda d: d.update(seg_failed="yes"),
    lambda d: d.update(triaged=[True]),
    lambda d: d.update(triaged=["1"]),
    lambda d: d.update(too_short={"5": [1]}),
    lambda d: d.update(too_short={"x": [1, 2]}),
    lambda d: d.update(reach_outside={"6": 7}),
    lambda d: d.update(video_id=5),
])
def test_a_status_that_is_not_what_was_written_raises(damage):
    d = json.loads(json.dumps(_full_status().to_dict()))
    damage(d)
    with pytest.raises((KeyError, TypeError, ValueError)):
        ts.TriageStatus.from_dict(d)


def test_the_code_stamp_covers_every_part_of_the_package_a_status_reaches():
    """The stamp hashes three modules. When one of them starts to import
    another part of the package, someone must decide whether a status now
    depends on it (and add it to review_return._STATUS_CODE_MODULES) or
    why it does not (and add it below with the reason)."""
    covered = {m.rsplit(".", 1)[1] for m in rr._STATUS_CODE_MODULES}
    judged = {
        # module imported -> why a change of it cannot change a status
        "config": "is_outcome_free_tray's answer is in the fingerprint of each bundle",
        "archive.core": "filed_folder's answer is the filed copy's path, in the fingerprint",
        "review.staging": "used by resolve_review_path, which a status does not call",
        "pipeline.fsutil": "writing and lock helpers; a status writes nothing",
        "checker_answers": "names the source of a decided pellet; open or decided is read from the outcomes file",
        "pipeline.manifest": "select_pose_file, used by provenance, not by a status",
    }
    root = Path(rr.__file__).resolve().parents[1]
    found = set()
    for name in rr._STATUS_CODE_MODULES:
        tree = ast.parse((root.parent / (name.replace(".", "/") + ".py")).read_text("utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = name.rsplit(".", node.level)[0]
                    mods.append(base + ("." + node.module if node.module else ""))
                elif node.module:
                    mods.append(node.module)
            elif isinstance(node, ast.Import):
                mods += [a.name for a in node.names]
            for m in mods:
                if m.startswith("mousereach."):
                    found.add(m[len("mousereach."):])
    unexplained = {m for m in found
                   if m.rsplit(".", 1)[-1] not in covered and m not in judged
                   and m != "review"}
    assert not unexplained, (
        f"{sorted(unexplained)} are imported by the code that decides a status and are "
        f"neither in the stamp nor judged above: see this test's docstring")


# --------------------------------------------------------- the age limit

def _clock(monkeypatch, plus_days):
    import time
    real = time.time()
    monkeypatch.setattr(rr, "_now", lambda: real + plus_days * 86400)


def test_an_entry_older_than_the_limit_is_read_in_full_and_a_fresh_one_is_not(
        world, monkeypatch):
    world.queue()
    expected = world.scan()
    world.restart()
    _clock(monkeypatch, 1)
    assert world.scan() == expected
    assert world.reads == [], "a fresh entry is not read again"

    world.restart()
    _clock(monkeypatch, 4)
    assert world.scan() == expected
    assert len(world.reads) == 4, "older than the limit: every bundle is read in full"

    world.restart()
    _clock(monkeypatch, 4.5)
    world.scan()
    assert world.reads == [], "read in full at day 4, so fresh again at day 4.5"


def test_a_same_size_same_time_replacement_is_picked_up_once_the_entry_has_aged_out(
        world, monkeypatch):
    stem = STEMS["waiting"]
    b = world.bundle(stem)
    path = b / f"{stem}_causal_review.json"

    def review(reviewed, who):
        return json.dumps({"reviewer": who, "segments": [
            {"segment_num": 3, "human": {"outcome": "untouched"},
             "answers": {"reviewed": reviewed}}]})
    open_, done = review(False, "abc"), review(True, "abcd")
    assert len(open_) == len(done)
    path.write_text(open_, encoding="utf-8")
    os.utime(path, (1_000_000_000, 1_000_000_000))
    _, returned, _ = world.scan()
    assert returned == []

    path.write_text(done, encoding="utf-8")                     # the person's answer ...
    os.utime(path, (1_000_000_000, 1_000_000_000))              # ... with the time put back
    world.restart()
    _clock(monkeypatch, 1)
    _, returned, _ = world.scan()
    assert returned == [] and world.reads == [], "not seen: the known gap, bounded by age"

    world.restart()
    _clock(monkeypatch, 4)
    _, returned, _ = world.scan()
    assert returned == [(stem, "triage_cleared")] and world.reads == [stem]


def test_the_expiry_is_spread_over_a_day_and_never_passes_the_limit():
    import time
    now = time.time()
    names = [f"queue/20240101_ABC{n:04d}_P1" for n in range(300)]

    def fresh_at(days):
        real = rr._now
        try:
            rr._now = lambda: now + days * 86400
            return sum(rr._fresh(now, n) for n in names)
        finally:
            rr._now = real
    assert fresh_at(1.9) == len(names)
    assert 0 < fresh_at(2.5) < len(names)
    assert fresh_at(3.0) == 0 and fresh_at(5) == 0


def test_an_entry_with_no_time_or_a_time_in_the_future_is_not_trusted(world):
    world.queue()
    world.scan()
    doc = world.doc()
    entries = doc["statuses"]["entries"]
    keys = sorted(entries)
    del entries[keys[0]]["t"]
    entries[keys[1]]["t"] = 4_000_000_000_000
    entries[keys[2]]["t"] = "yesterday"
    world.cache.write_text(json.dumps(doc), encoding="utf-8")
    world.restart()
    world.scan()
    assert sorted(world.reads) == sorted(Path(k).name for k in keys[:3])


def test_the_hand_score_fact_ages_out_too(world, monkeypatch):
    stem, b, calls = _bench_world(world, monkeypatch, held=False)
    world.scan()
    world.restart()
    _clock(monkeypatch, 1)
    world.scan()
    assert calls == [1]
    world.restart()
    _clock(monkeypatch, 4)
    world.scan()
    assert calls == [1, 1]

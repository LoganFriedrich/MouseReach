"""The comparison of filed videos with their hand scores survives a restart.

WHY: once per start the watcher read every filed outcomes file (about 16
minutes on its own thread) to find the ones whose kept verdict is
"never_scored". What a file says is a fact about that file, known by its path,
size and modified time; it is now kept in a file in the processing root.

WHAT IS KEPT AND WHAT IS NOT: only what the files say. The comparison with the
hand scores (hand_scores.check, which depends on the sheet) is made afresh on
every run, from the files' verdicts and the scores as they are now, so a
changed sheet is always seen. A file that could not be read is never kept.

The cache is sound only because the key names the file's identity; the tests
below pin that a changed file is read again, a damaged or foreign cache file
is a full read with one log line, the file never grows beyond the archive, and
a stop part-way leaves the list as it was and keeps the work done.
tmp_path only, invented ids.
"""
import json
import logging
import os
from pathlib import Path

import pytest

from mousereach.watcher import filed_hand_scores as fhs
from mousereach.watcher.attention import read_items

from test_filed_never_scored_compared_later import (  # noqa: F401
    env, _outcomes, VID, AGREE, MISS, LATE, COMPARED)

N_FILES = 5          # the files of the env fixture that are not under Archive/


@pytest.fixture
def reads(monkeypatch):
    """The outcomes files the WALK read (not the comparison, which opens the
    few it lists), and a start with nothing in memory."""
    seen = []
    real = fhs._kept

    def counting(path, st):
        if (str(path), st.st_size, st.st_mtime_ns) not in fhs._VERDICT_CACHE:
            seen.append(Path(path).name)
        return real(path, st)
    monkeypatch.setattr(fhs, "_kept", counting)
    _restart(monkeypatch)
    return seen


def _restart(monkeypatch):
    """A new process: nothing is in memory."""
    monkeypatch.setattr(fhs, "_VERDICT_CACHE", {})
    monkeypatch.setattr(fhs, "_UNREAD", set())
    monkeypatch.setattr(fhs, "_READ_AT", {})
    monkeypatch.setattr(fhs, "_loaded_from", [None])
    monkeypatch.setattr(fhs, "_flushed_at", [0.0])
    monkeypatch.setattr(fhs, "_new_since_flush", [0])


def _run(env, cache, should_stop=None):
    return fhs.run(env.nas, "HOST", env.nas / "Analyzed", cache_path=cache,
                   should_stop=should_stop)


def _says(items):
    return sorted(i["says"] for i in items)


def test_a_restart_reads_no_unchanged_file_and_lists_exactly_the_same(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    plain = _run(env, None)
    assert len(reads) == N_FILES

    _restart(monkeypatch)
    reads.clear()
    cold = _run(env, cache)
    assert len(reads) == N_FILES and cache.is_file()

    _restart(monkeypatch)
    reads.clear()
    warm = _run(env, cache)
    assert reads == [], "no unchanged outcomes file is read after a restart"
    assert _says(plain) == _says(cold) == _says(warm) and warm


def test_a_file_changed_after_caching_is_read_again_and_its_new_verdict_used(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    before = _run(env, cache)
    assert any(i.get("video_id") == VID for i in before)

    # VID is compared after filing and now says "agrees": the file changed.
    _outcomes(env.files[VID].parent, VID, "agrees", read_at="2099-07-11T10:00:00")
    st = os.stat(env.files[VID])
    os.utime(env.files[VID], ns=(st.st_atime_ns, st.st_mtime_ns + 7_000_000_000))

    _restart(monkeypatch)
    reads.clear()
    after = _run(env, cache)

    assert reads == [f"{VID}_pellet_outcomes.json"]
    assert not any(i.get("video_id") == VID for i in after)


def test_the_comparison_is_never_kept_only_what_the_files_say(env, reads, monkeypatch, tmp_path):
    """The sheet changed (a new score file stamp) and nothing else: the walk
    reads nothing, and the comparison reflects the sheet as it is now."""
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    first = _run(env, cache)
    scores = Path(fhs_settings_path())
    scores.write_text("video_key,pellet,score\n"
                      f"{VID},1,2\n{VID},2,0\n"            # now agrees with the algorithm
                      f"{AGREE},1,2\n{AGREE},2,0\n"
                      f"{COMPARED},1,0\n", encoding="utf-8")
    from mousereach.watcher import hand_scores as hs
    hs._CACHE.update(key=None)

    _restart(monkeypatch)
    reads.clear()
    again = _run(env, cache)

    assert reads == []
    assert any(i.get("video_id") == VID for i in first)
    assert not any(i.get("video_id") == VID for i in again)


def fhs_settings_path():
    from mousereach.watcher import hand_scores as hs
    return hs.settings()["path"]


@pytest.mark.parametrize("content", ["{not json", "[]", "", '{"format": 99}',
                                     '{"format": 1, "code": "x", "entries": []}',
                                     '{"format": 1, "entries": 7}'])
def test_a_damaged_or_foreign_cache_file_is_a_full_read_with_one_log_line(
        env, reads, monkeypatch, tmp_path, caplog, content):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    cache.write_text(content, encoding="utf-8")
    caplog.set_level(logging.INFO, logger="mousereach.watcher.filed_hand_scores")

    items = _run(env, cache)

    assert len(reads) == N_FILES and items
    lines = [r for r in caplog.records if "verdict cache" in r.getMessage()]
    assert len(lines) == 1
    assert json.loads(cache.read_text(encoding="utf-8"))["format"] == fhs.VERDICT_CACHE_FORMAT


def test_an_entry_that_is_not_what_was_written_is_a_full_read(env, reads, monkeypatch,
                                                              tmp_path, caplog):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    _run(env, cache)
    doc = json.loads(cache.read_text(encoding="utf-8"))
    doc["entries"][0][1] = "big"                      # a size that is not a number
    cache.write_text(json.dumps(doc), encoding="utf-8")
    _restart(monkeypatch)
    reads.clear()
    _run(env, cache)
    assert len(reads) == N_FILES


def test_a_cache_written_by_another_reading_of_the_files_is_not_used(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    _run(env, cache)
    _restart(monkeypatch)
    reads.clear()
    monkeypatch.setattr(fhs, "_kept_stamp", lambda: "another")
    _run(env, cache)
    assert len(reads) == N_FILES


def test_a_file_that_could_not_be_read_is_never_written_to_the_cache_file(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    real = Path.read_text
    bad = f"{MISS}_pellet_outcomes.json"

    def flaky(self, *a, **k):
        if self.name == bad:
            raise OSError("the share did not answer")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", flaky)
    _run(env, cache)
    kept = {Path(e[0]).name for e in json.loads(cache.read_text(encoding="utf-8"))["entries"]}
    assert bad not in kept and len(kept) == N_FILES - 1

    monkeypatch.setattr(Path, "read_text", real)
    _restart(monkeypatch)
    items = _run(env, cache)
    assert any(MISS in i.get("video_ids", []) for i in items), "read again, and listed"


def test_files_that_left_the_archive_or_changed_leave_the_cache_file(env, reads,
                                                                     monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    _run(env, cache)
    assert len(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == N_FILES
    env.files[LATE].unlink()
    _outcomes(env.files[COMPARED].parent, COMPARED, "agrees", read_at="2099-08-01T10:00:00")
    st = os.stat(env.files[COMPARED])
    os.utime(env.files[COMPARED], ns=(st.st_atime_ns, st.st_mtime_ns + 9_000_000_000))

    _restart(monkeypatch)
    _run(env, cache)

    entries = json.loads(cache.read_text(encoding="utf-8"))["entries"]
    assert len(entries) == N_FILES - 1
    assert LATE not in {Path(e[0]).name[: -len(fhs.OUTCOMES_SUFFIX)] for e in entries}
    assert len({e[0] for e in entries}) == len(entries), "one entry per file: the old state of a changed file is gone"


def test_a_stop_part_way_leaves_the_list_as_it_was_and_keeps_the_work_done(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    asked = []

    def stop():
        asked.append(1)
        return len(asked) > 2

    with pytest.raises(fhs.ListNotWritten):
        _run(env, cache, should_stop=stop)
    assert not [i for i in read_items(env.nas)
                if i.get("listed_in") == "HOST_filed_hand_scores.json"], "list untouched"
    assert len(json.loads(cache.read_text(encoding="utf-8"))["entries"]) == 2

    _restart(monkeypatch)
    reads.clear()
    items = _run(env, cache)
    assert len(reads) == N_FILES - 2, "the next run reads only what was not reached"
    assert items


def test_without_a_cache_path_nothing_is_written(env, reads, monkeypatch, tmp_path):
    _run(env, None)
    assert not list(tmp_path.rglob("*cache*.json"))


def test_the_rechecker_hands_its_cache_path_and_stop_question_to_the_run(
        env, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(fhs, "run", lambda nas, host, root, **k: seen.update(k) or [])
    r = fhs.Rechecker()
    assert r.maybe_start(env.nas, "HOST", env.nas / "Analyzed",
                         cache_path=tmp_path / "c.json", should_stop=lambda: False)
    r._thread.join(30)
    assert seen["cache_path"] == tmp_path / "c.json" and callable(seen["should_stop"])


def test_a_stop_during_the_walk_is_information_not_a_warning(env, monkeypatch, tmp_path, caplog):
    """People read the log after a restart looking for what went wrong."""
    caplog.set_level(logging.INFO, logger="mousereach.watcher.filed_hand_scores")
    r = fhs.Rechecker()
    assert r.maybe_start(env.nas, "HOST", env.nas / "Analyzed",
                         cache_path=tmp_path / "c.json", should_stop=lambda: True)
    r._thread.join(30)
    mine = [x for x in caplog.records if x.name == "mousereach.watcher.filed_hand_scores"]
    assert any("stop was requested" in x.getMessage() for x in mine)
    assert not [x for x in mine if x.levelno >= logging.WARNING]


def _clock(monkeypatch, plus_days):
    import time
    real = time.time()
    monkeypatch.setattr(fhs, "_now", lambda: real + plus_days * 86400)


def test_a_verdict_older_than_the_limit_is_read_in_full_and_a_fresh_one_is_not(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    _run(env, cache)

    _restart(monkeypatch)
    reads.clear()
    _clock(monkeypatch, 1)                       # a day later: still trusted
    _run(env, cache)
    assert reads == []

    _restart(monkeypatch)
    reads.clear()
    _clock(monkeypatch, 4)                       # past the limit: read in full
    _run(env, cache)
    assert len(reads) == N_FILES

    _restart(monkeypatch)
    reads.clear()
    _clock(monkeypatch, 4.5)                     # read in full at day 4: fresh again
    _run(env, cache)
    assert reads == []


def test_a_same_size_same_time_replacement_is_picked_up_once_the_entry_has_aged_out(
        env, reads, monkeypatch, tmp_path):
    cache = tmp_path / "local" / "cache.json"
    cache.parent.mkdir()
    first = _run(env, cache)
    assert any(i.get("video_id") == VID for i in first)
    path = env.files[VID]
    st = os.stat(path)
    text = path.read_text(encoding="utf-8")
    changed = text.replace("never_scored", "agrees_0000")      # a longer word ...
    changed = changed.replace('"read_at": "2099-07-10T10:00:00"', '"read_at": "2099-07-10T10:00:01"')
    pad = len(text.encode()) - len(changed.encode())
    changed = changed.replace("agrees_0000", "agrees" + "_" * (5 + pad))   # ... of the same size
    assert len(changed.encode()) == len(text.encode())
    path.write_text(changed, encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))        # the time put back

    _restart(monkeypatch)
    reads.clear()
    still = _run(env, cache)                                   # not noticed: the known gap
    assert reads == [] and any(i.get("video_id") == VID for i in still)

    _restart(monkeypatch)
    reads.clear()
    _clock(monkeypatch, 4)
    healed = _run(env, cache)
    assert not any(i.get("video_id") == VID for i in healed)


def test_the_expiry_is_spread_over_a_day_and_never_passes_the_limit():
    import time
    now = time.time()
    names = [f"folder/{n}_pellet_outcomes.json" for n in range(300)]
    import mousereach.watcher.filed_hand_scores as m

    def fresh_at(days):
        real = m._now
        try:
            m._now = lambda: now + days * 86400
            return sum(m._fresh(now, n) for n in names)
        finally:
            m._now = real
    assert fresh_at(1.9) == len(names)
    assert 0 < fresh_at(2.5) < len(names)
    assert fresh_at(3.0) == 0
    assert fresh_at(5) == 0

"""The processing watcher's scan steps cost seconds, not minutes.

WHY: on the lab's processing server the scan steps between two drains took
from four to twenty minutes of every cycle, most of it reading the same
unchanged files over the shared drive again: every bundle of the review
queues, every posed-claim marker, and every three hours the whole pipeline
tree for the collage retirement. These tests pin the four changes and what
each must keep:

  * the review return looks at the bundles that changed, the ones it was told
    to look at again, and a share of the rest, so every bundle is still
    looked at in full at least every watcher.review_return_sweep_seconds
    (review_return_pace.ReturnPacer; the same-result proof is
    test_review_return_short_pass_matches_whole.py);
  * a listing is trusted for a folder's time only where the file server keeps
    it current (the probe), else each folder is opened;
  * the posed-claims sweep reads a claim marker only when its time or size
    changed, and never breaks a claim without reading the marker as it is;
  * the collage retirement runs on its own thread, stops between two
    collages, and an exit waits only for the collage being moved.
And: the setting, the one-line account of every paced step, and the
graphics-card PCs' watcher left as it was. Video ids are invented.
"""
import inspect
import threading
import time

import pytest

from mousereach.watcher import review_return_pace as rp


# ------------------------------------------------------------ the pacer

def _listing(prints):
    out = rp._Listing()
    out.prints = dict(prints)
    return out


@pytest.fixture
def scores(monkeypatch, tmp_path):
    """The hand scores' stamp, as a test sets it; and scratch review queues,
    so a pacer that lists the queues lists (and probes) these."""
    from mousereach.config import Paths
    from mousereach.review import causal_review_io as cio
    from mousereach.watcher import hand_scores
    for q in ("TRIAGE_REVIEW", "DEEP_REVIEW"):
        (tmp_path / q).mkdir()
        monkeypatch.setattr(Paths, q, tmp_path / q, raising=False)
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp_path / "review_records")
    monkeypatch.setattr(rp, "_fresh_listing", {})
    monkeypatch.setattr(rp, "PROBE_WAIT_S", 0.0)
    stamp = {"v": ("scores", 1)}
    monkeypatch.setattr(hand_scores, "scores_pair_stamp", lambda: stamp["v"])
    return stamp


def _queue(n):
    return {f"q/2020010{i % 9 + 1}_ABC{i:04d}_P1": (i, None, None, ("triage", "t"), ())
            for i in range(n)}


def _scan(pacer, prints, now, again=(), skip=()):
    """One scan as the watcher runs it: choose, look at what was chosen
    (bar ``skip``: a spent budget), record."""
    listing = _listing(prints)
    visit, whole, _ = pacer.choose(listing, now)
    looked = set(prints) if visit is None else set(visit) & set(prints)
    looked -= set(skip)
    pacer.record(listing, {"looked_at": looked, "again": set(again) & looked}, now)
    return visit, whole, looked


def test_the_first_scan_looks_at_the_whole_queue_and_the_next_only_at_a_share(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    visit, whole, _ = _scan(p, q, 0.0)
    assert visit is None and whole == rp.WHOLE_FIRST
    visit, whole, _ = _scan(p, q, 120.0)
    assert whole is None
    assert len(visit) == 1, "30 bundles, 120 s of a 3600 s sweep: one bundle's share"


def test_a_changed_bundle_is_looked_at_on_the_next_scan(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    _scan(p, q, 0.0)
    b = sorted(q)[7]
    q[b] = (q[b][0] + 1,) + q[b][1:]        # its folder's time changed
    visit, _, _ = _scan(p, q, 120.0)
    assert b in visit


@pytest.mark.parametrize("part", [0, 1, 2, 3, 4])
def test_each_thing_the_listing_holds_is_a_change(scores, part):
    """Folder, the other queue's folder, the copy of record, the row, the
    ground truth."""
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    _scan(p, q, 0.0)
    b = sorted(q)[3]
    fp = list(q[b])
    fp[part] = ("changed", part)
    q[b] = tuple(fp)
    visit, _, _ = _scan(p, q, 120.0)
    assert b in visit


def test_a_bundle_the_scan_asked_to_see_again_is_seen_again_until_it_moves(scores):
    """A claim another program held, a refused return, a back-off: nothing in
    the bundle changes, and it is still looked at on every scan."""
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    b = sorted(q)[11]
    _scan(p, q, 0.0, again={b})
    for n in range(1, 4):
        visit, _, _ = _scan(p, q, 120.0 * n, again={b})
        assert b in visit
    visit, _, _ = _scan(p, q, 600.0)            # it settled on the scan before
    visit, _, _ = _scan(p, q, 720.0)
    assert b not in visit or len(visit) == 1     # only as the sweep's share


def test_a_bundle_the_budget_did_not_reach_is_not_forgotten(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    b = sorted(q)[5]
    _scan(p, q, 0.0, skip={b})                  # deferred: never looked at
    visit, _, _ = _scan(p, q, 120.0)
    assert b in visit


def test_new_and_deleted_bundles(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(30)
    _scan(p, q, 0.0)
    gone = sorted(q)[0]
    del q[gone]
    q["q/20200109_NEW0001_P1"] = (1, None, None, None, ())
    visit, _, _ = _scan(p, q, 120.0)
    assert "q/20200109_NEW0001_P1" in visit and gone not in visit
    assert gone not in p._seen and gone not in p._looked


def test_every_bundle_is_looked_at_within_the_sweep_with_nothing_changing(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(200)
    _scan(p, q, 0.0)
    last = {b: 0.0 for b in q}
    now = 0.0
    while now < 3 * 3600:
        now += 137.0                              # an uneven cycle
        _, _, looked = _scan(p, q, now)
        for b in looked:
            assert now - last[b] <= 3600 + 137.0, "a bundle went unlooked past the sweep"
            last[b] = now
    assert all(now - t <= 3600 + 137.0 for t in last.values())


def test_a_long_gap_between_scans_looks_at_everything_due(scores):
    p = rp.ReturnPacer(3600)
    q = _queue(50)
    _scan(p, q, 0.0)
    visit, _, _ = _scan(p, q, 4000.0)
    assert len(visit) == 50


@pytest.mark.parametrize("how", ["setting", "scores", "listing"])
def test_when_the_whole_queue_is_looked_at(scores, how):
    p = rp.ReturnPacer(0 if how == "setting" else 3600)
    q = _queue(10)
    _scan(p, q, 0.0)
    if how == "scores":
        scores["v"] = ("scores", 2)
    listing = None if how == "listing" else _listing(q)
    visit, whole, _ = p.choose(listing, 120.0)
    assert visit is None
    assert whole == {"setting": rp.WHOLE_SETTING, "scores": rp.WHOLE_SCORES,
                     "listing": rp.WHOLE_LISTING}[how]


def test_a_listing_that_fails_makes_the_scan_whole_and_says_so(scores, caplog):
    p = rp.ReturnPacer(3600)
    seen = {}

    def scan(db, d, **k):
        seen.update(k)
        k["report"]["looked_at"], k["report"]["again"] = set(), set()
        return {}
    p.run(None, "proc", scan=scan)               # no queues configured: an empty listing
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rp, "take_listing", lambda db: (_ for _ in ()).throw(OSError("share")))
        p.run(None, "proc", scan=scan)
    assert seen["visit"] is None and p.last["whole"] == rp.WHOLE_LISTING
    assert "could not be listed" in caplog.text
    p.says().encode("ascii")


def test_the_status_line_is_ascii_and_counts(scores):
    p = rp.ReturnPacer(3600)
    assert "not run yet" in p.says()

    def scan(db, d, **k):
        k["report"]["looked_at"], k["report"]["again"] = set(), set()
        return {}
    p.run(None, "proc", scan=scan)
    p.run(None, "proc", scan=scan)
    p.says().encode("ascii")
    assert "every bundle at least every 60 min" in p.says()


# ------------------------------------------------------------ the listing probe

def test_the_probe_trusts_a_listing_that_shows_the_change(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_fresh_listing", {})
    times = iter([100, 100, 200])
    monkeypatch.setattr(rp, "_listed_time", lambda parent, name: next(times))
    assert rp._listing_is_fresh(tmp_path, wait_s=5, sleep=lambda s: None) is True
    assert [p for p in tmp_path.iterdir()] == [], "the probe folder was left behind"
    # asked once per folder
    monkeypatch.setattr(rp, "_listed_time", lambda parent, name: 1 / 0)
    assert rp._listing_is_fresh(tmp_path) is True


def test_the_probe_distrusts_a_listing_that_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_fresh_listing", {})
    monkeypatch.setattr(rp, "_listed_time", lambda parent, name: 100)
    slept = []
    assert rp._listing_is_fresh(tmp_path, wait_s=2, sleep=slept.append) is False
    assert sum(slept) <= 1.1 + 2.0 + 0.5
    assert list(tmp_path.iterdir()) == []


def test_the_probe_distrusts_a_folder_it_cannot_write(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_fresh_listing", {})
    blocker = tmp_path / "queue"
    blocker.write_text("a file where the folder goes", encoding="ascii")
    assert rp._listing_is_fresh(blocker, wait_s=0, sleep=lambda s: None) is False


def test_without_a_fresh_listing_a_file_made_in_a_bundle_is_seen(tmp_path, monkeypatch):
    """The case the probe is for: on an NTFS volume creating a file in a
    bundle need not change the time a listing of the queue shows for it."""
    import os
    monkeypatch.setattr(rp, "_fresh_listing", {os.path.normcase(str(tmp_path)): False})
    b = tmp_path / "20200101_ABC0001_P1"
    b.mkdir()
    before = rp._folders(tmp_path)[b.name]
    time.sleep(0.05)
    (b / "20200101_ABC0001_P1_causal_review.json").write_text("{}", encoding="ascii")
    assert rp._folders(tmp_path)[b.name] != before
    assert rp._folders(tmp_path)[b.name] == os.stat(b).st_mtime_ns


def test_the_real_probe_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_fresh_listing", {})
    assert rp._listing_is_fresh(tmp_path, wait_s=0.5) in (True, False)
    assert list(tmp_path.iterdir()) == []


def test_dot_folders_are_not_bundles(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(rp, "_fresh_listing", {os.path.normcase(str(tmp_path)): True})
    (tmp_path / ".return-pace-probe-1").mkdir()
    (tmp_path / "20200101_ABC0001_P1").mkdir()
    (tmp_path / "loose.txt").write_text("x", encoding="ascii")
    assert list(rp._folders(tmp_path)) == ["20200101_ABC0001_P1"]


# ------------------------------------------------------------ the setting

@pytest.mark.parametrize("value, want", [
    (None, 3600.0), (600, 600.0), ("600", 3600.0), (True, 3600.0),
    (float("nan"), 3600.0), (0, 0.0), (-5, 0.0), (10 ** 9, 86400.0),
    (float("inf"), 86400.0)])
def test_the_setting_is_read_leniently(value, want):
    from mousereach.config import review_return_sweep_seconds_from
    assert review_return_sweep_seconds_from(value) == want


def test_the_setting_defaults_and_is_written_only_when_changed():
    from mousereach.config import WatcherConfig
    cfg = WatcherConfig({"mode": "processing_server"})
    assert cfg.review_return_sweep_seconds == 3600.0
    assert "review_return_sweep_seconds" not in cfg.to_dict()
    cfg = WatcherConfig({"mode": "processing_server", "review_return_sweep_seconds": 0})
    assert cfg.to_dict()["review_return_sweep_seconds"] == 0.0


# ------------------------------------------------------------ the claim markers

from mousereach.watcher import claim_marker as cm  # noqa: E402
from test_claim_marker import ME, OTHER, _report  # noqa: E402


def _counting(monkeypatch):
    reads = []
    real = cm.holder

    def holder(claim_dir, key, suffix=".claimed"):
        reads.append(key)
        return real(claim_dir, key, suffix)
    monkeypatch.setattr(cm, "holder", holder)
    return reads


def test_an_unchanged_marker_is_not_read_again(tmp_path, monkeypatch):
    claims, status = tmp_path / "claims", tmp_path / "status"
    for i in range(5):
        cm.take(claims, f"vid{i}", OTHER)
    _report(status, OTHER)
    _report(status, ME)
    reads = _counting(monkeypatch)
    holders = {}
    assert cm.sweep_gone(claims, ME, status, holders=holders) == []
    assert len(reads) == 5
    reads.clear()
    assert cm.sweep_gone(claims, ME, status, holders=holders) == []
    assert reads == []


def test_kept_holders_break_the_same_claims_as_reading_every_marker(tmp_path):
    a, b, status = tmp_path / "a", tmp_path / "b", tmp_path / "status"
    for d in (a, b):
        cm.take(d, "alive", OTHER)
        cm.take(d, "gone", "GONE-NODE")
        cm.take(d, "mine", ME)
    _report(status, OTHER)
    _report(status, "GONE-NODE", age_s=cm.GONE_AFTER_S + 60)
    _report(status, ME)
    assert cm.sweep_gone(a, ME, status) == cm.sweep_gone(b, ME, status, holders={}) == ["gone"]


def test_a_claim_is_never_broken_on_a_kept_holder_alone(tmp_path, monkeypatch):
    """The kept holder says a gone node holds it; the marker says a live one."""
    claims, status = tmp_path / "claims", tmp_path / "status"
    cm.take(claims, "vid", OTHER)
    _report(status, OTHER)
    _report(status, "GONE-NODE", age_s=cm.GONE_AFTER_S + 60)
    _report(status, ME)
    holders = {}
    cm.sweep_gone(claims, ME, status, holders=holders)
    (key, (stamp, _)), = holders.items()
    holders[key] = (stamp, "GONE-NODE")
    assert cm.sweep_gone(claims, ME, status, holders=holders) == []
    assert cm.holder(claims, "vid") == OTHER


def test_a_marker_made_again_is_read_again(tmp_path):
    claims, status = tmp_path / "claims", tmp_path / "status"
    cm.take(claims, "vid", OTHER)
    _report(status, OTHER)
    _report(status, "GONE-NODE", age_s=cm.GONE_AFTER_S + 60)
    _report(status, ME)
    holders = {}
    assert cm.sweep_gone(claims, ME, status, holders=holders) == []
    cm.release(claims, "vid", OTHER)
    time.sleep(0.05)
    cm.take(claims, "vid", "GONE-NODE")
    assert cm.sweep_gone(claims, ME, status, holders=holders) == ["vid"]
    assert holders == {}


# ------------------------------------------------------------ the retirement thread

def test_one_retirement_at_a_time_and_the_next_is_stamped_when_it_ends():
    from mousereach.watcher.background_retire import RetireRunner
    r = RetireRunner()
    go, done, calls = threading.Event(), [], []

    def work(should_stop, move_lock):
        calls.append(1)
        go.wait(5)
    assert r.start(work, on_done=lambda: done.append(time.monotonic()))
    assert r.running()
    assert r.start(work) is False, "a second pass started while one ran"
    go.set()
    r._thread.join(5)
    assert calls == [1] and len(done) == 1 and not r.running()


def test_a_stop_is_seen_between_two_collages_and_the_exit_waits_for_the_one_moving():
    from mousereach.watcher.background_retire import RetireRunner
    r = RetireRunner()
    moving, moved, seen_stop = threading.Event(), [], []

    def work(should_stop, move_lock):
        for c in range(1000):
            if should_stop():
                seen_stop.append(c)
                return
            with move_lock:
                moving.set()
                time.sleep(0.01)
                moved.append(c)
    r.start(work)
    assert moving.wait(5)
    r.halt(wait_s=5)
    n = len(moved)
    time.sleep(0.1)
    assert len(moved) == n, "a collage was moved after the exit took the lock"
    r._thread.join(5)
    assert seen_stop and not r.running()
    assert r.start(work) is False, "a halted runner started again"


def test_the_outer_stop_flag_reaches_the_pass():
    from mousereach.watcher.background_retire import RetireRunner
    r = RetireRunner()
    flag, out = {"stop": False}, []

    def work(should_stop, move_lock):
        out.append(should_stop())
        flag["stop"] = True
        out.append(should_stop())
    r.start(work, should_stop=lambda: flag["stop"])
    r._thread.join(5)
    assert out == [False, True]


def test_the_retirement_pass_stops_before_a_collage(tmp_path, monkeypatch):
    from mousereach.video_prep.core import collage_provenance as cp
    src, dest = tmp_path / "intake", tmp_path / "dest"
    src.mkdir()
    (src / "20200101_ABC0001_ABC0002_P1.mkv").write_bytes(b"collage")
    summ = cp.retire_completed_collages(src, {}, complete_stems=set(), dest_dir=dest,
                                        dry_run=False, should_stop=lambda: True)
    assert summ.get("stopped") is True and summ["retired"] == 0
    assert (src / "20200101_ABC0001_ABC0002_P1.mkv").exists()


# ------------------------------------------------------------ the loop

def test_the_pace_line_names_every_paced_step_in_ascii():
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    o = object.__new__(ProcessingOrchestrator)
    now = time.monotonic()
    o._posed_claim_swept = now - 30
    o._last_shared_record_mono = now - 600
    o._shared_record_min_s = 1800
    o._last_retire_mono = now - 3600
    o._retire_min_s = 3 * 3600
    o._last_review_return_mono = now - 60
    o._review_return_min_s = 120
    o.config = type("C", (), {"review_return_sweep_seconds": 3600.0,
                              "reprocess_scan_interval_seconds": 1800})()
    line = o._pace_line()
    line.encode("ascii")
    for word in ("posed claims", "shared record", "parked re-pose", "collage retirement",
                 "review return"):
        assert word in line, word
    assert "could not say more" not in line


def test_the_posing_pcs_watcher_is_untouched():
    """The graphics-card PCs run DLCOrchestrator, which has its own scan
    phase: no review return, no retirement, no posed-claim cache."""
    from mousereach.watcher.orchestrator import DLCOrchestrator, ProcessingOrchestrator
    src = inspect.getsource(DLCOrchestrator._scan_phase)
    for name in ("_return_pace", "_retire_runner", "_claim_holders", "scan_review_queues",
                 "_retire_completed_collages"):
        assert name not in src, name
    assert DLCOrchestrator._scan_phase is not ProcessingOrchestrator._scan_phase
    assert not hasattr(DLCOrchestrator, "_return_pace")
    assert not hasattr(DLCOrchestrator, "_claim_holders")

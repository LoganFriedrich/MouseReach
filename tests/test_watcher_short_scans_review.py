"""Adversarial checks of the watcher's short review-return scans, the
collage retirement thread and the stop limit of the pipeline lanes, written by
an independent review of feature/watcher-short-scans.

Each test is one scenario judged dangerous: a person's finished review that
the short scan could miss or delay, a listing that is out of date, a probe
folder left in a live queue, a scan that breaks off on one bundle, the
retirement thread failing, and a stop that cuts a filing off part-way.

Everything runs under tmp_path with the scratch pipeline of
test_review_return_short_pass_matches_whole. Video ids are invented.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from test_review_return_short_pass_matches_whole import _register, _world
from test_run_chosen_takes_back_one_finished_review import triage_bundle

A1, A2, A3, A4 = (f"20200104_ABC96{n:02d}_P1" for n in range(1, 5))

UNANSWERED = {"segments": [{"segment_num": 3}]}
ANSWERED = {"segments": [{"segment_num": 3, "human": {"outcome": "untouched"},
                          "answers": {"reviewed": True}}]}


def _paced_world(base, monkeypatch, stems, with_review_file=True):
    """A scratch pipeline with an unanswered triage bundle per stem, each
    already holding a review file (as one the review window saved part-way),
    a pacer on a clock the test moves, and a spy on what each scan visits."""
    import mousereach.watcher.review_return as rr
    from mousereach.watcher import hand_scores
    from mousereach.watcher.review_return_pace import ReturnPacer
    env, db, roots, _gt = _world(base, monkeypatch)
    monkeypatch.setattr(hand_scores, "scores_pair_stamp", lambda: ("scores", 1))
    for s in stems:
        b = triage_bundle(env, s, answered=False)
        if with_review_file:
            (b / f"{s}_causal_review.json").write_text(json.dumps(UNANSWERED),
                                                       encoding="utf-8")
        _register(db, base, s, "triage")
    clock = [50_000.0]
    pacer = ReturnPacer(3600, clock=lambda: clock[0])
    visits = []

    def spy(*a, **kw):
        visits.append(None if kw.get("visit") is None else set(kw["visit"]))
        return rr.scan_review_queues(*a, **kw)

    def scan(advance=120.0):
        clock[0] += advance
        return pacer.run(db, roots["PROCESSING"], cache_path=base / "status_cache.json",
                         should_stop=lambda: False, scan=spy)
    return env, db, roots, pacer, scan, visits


def _bundle(roots, stem):
    return roots["TRIAGE_REVIEW"] / stem


def _visited(visits, roots, stem):
    last = visits[-1]
    return last is None or str(_bundle(roots, stem)) in last


# ---------------------------------------------------------------------------
# 1. A person saves an answer: the review window's own way, and in place
# ---------------------------------------------------------------------------

def test_an_answer_saved_the_review_windows_way_is_taken_back_on_the_next_scan(
        tmp_path, monkeypatch):
    """The triage window saves through a temporary file and one rename
    (causal_review_io._write_json -> fsutil.write_json_atomic): a create and
    a rename inside the bundle, which change the folder's time. The very next
    short scan must see it and take the video back."""
    from mousereach.pipeline.fsutil import write_json_atomic
    env, db, roots, pacer, scan, visits = _paced_world(tmp_path, monkeypatch, [A1, A2, A3, A4])
    scan()                                          # first scan: whole queue
    assert visits[-1] is None and _bundle(roots, A3).is_dir()
    scan()                                          # nothing changed
    write_json_atomic(_bundle(roots, A3) / f"{A3}_causal_review.json", ANSWERED, indent=2)
    scan()
    assert pacer.last.get("changed", 0) >= 1, pacer.last
    assert not _bundle(roots, A3).exists(), "the answered video was not taken back"
    assert db.states_of([A3])[A3][0] == "processing"


def test_an_answer_rewritten_in_place_waits_for_the_sweep_but_no_longer(tmp_path, monkeypatch):
    """A file rewritten IN PLACE (opened for writing, the folder's own time
    unchanged -- what the older per-step windows do) is invisible to the
    listings. The short scan then finds it only through the sweep: never on
    the next scan by a change signal, always within the sweep interval."""
    env, db, roots, pacer, scan, visits = _paced_world(tmp_path, monkeypatch, [A1, A2, A3, A4])
    scan()
    scan()
    folder = _bundle(roots, A3)
    before = folder.stat()
    with open(folder / f"{A3}_causal_review.json", "w", encoding="utf-8") as f:
        json.dump(ANSWERED, f)
    os.utime(folder, ns=(before.st_atime_ns, before.st_mtime_ns))   # as on the share
    waited = 0.0
    while folder.exists():
        scan()
        waited += 120.0
        if folder.exists():
            assert not _visited(visits, roots, A3)
        assert waited <= pacer.sweep_seconds + 120.0, (
            "an answer rewritten in place waited past the sweep interval")
    assert db.states_of([A3])[A3][0] == "processing"


# ---------------------------------------------------------------------------
# 2. A listing that is out of date (a client's directory cache)
# ---------------------------------------------------------------------------

def test_a_stale_listing_only_delays_by_one_scan_and_is_never_recorded(tmp_path, monkeypatch):
    """The Windows client can serve a folder listing from its cache for some
    seconds. A listing that still shows the folder's old time must not make
    the scan remember the bundle as seen with its NEW content unlooked-at:
    the next scan, with a fresh listing, takes the answer back."""
    import mousereach.watcher.review_return_pace as rp
    from mousereach.pipeline.fsutil import write_json_atomic
    env, db, roots, pacer, scan, visits = _paced_world(tmp_path, monkeypatch, [A1, A2, A3, A4])
    scan()
    scan()
    stale = rp._folders(roots["TRIAGE_REVIEW"])             # the listing before the save
    write_json_atomic(_bundle(roots, A3) / f"{A3}_causal_review.json", ANSWERED, indent=2)
    real = rp._folders
    monkeypatch.setattr(rp, "_folders", lambda root: (
        dict(stale) if Path(root) == roots["TRIAGE_REVIEW"] else real(root)))
    scan()
    if _bundle(roots, A3).exists():
        assert not _visited(visits, roots, A3)
    monkeypatch.setattr(rp, "_folders", real)
    scan()
    assert not _bundle(roots, A3).exists(), "the answer was lost behind a stale listing"


# ---------------------------------------------------------------------------
# 3. A probe folder left behind in a live queue
# ---------------------------------------------------------------------------

def _probe_left(root: Path, pid: int, age_s: float, extra=None) -> Path:
    from mousereach.watcher.review_return_pace import PROBE_PREFIX
    p = root / f"{PROBE_PREFIX}{pid}"
    (p / "d").mkdir(parents=True)
    (p / "d" / "f").write_bytes(b"")
    if extra:
        (p / extra).write_text("a person's file", encoding="utf-8")
    then = time.time() - age_s
    for q in (p / "d" / "f", p / "d", p):
        os.utime(q, (then, then))
    return p


def test_a_probe_left_by_a_dead_watcher_is_never_a_video_and_is_cleared(tmp_path, monkeypatch):
    import mousereach.watcher.review_return as rr
    import mousereach.watcher.review_return_pace as rp
    from mousereach.review.release_cli import _bundle_dirs
    from mousereach.watcher.review_routing import deep_review_stems
    env, db, roots, pacer, scan, visits = _paced_world(tmp_path, monkeypatch, [A1])
    tri, deep = roots["TRIAGE_REVIEW"], roots["DEEP_REVIEW"]
    old_t = _probe_left(tri, 424242, 3600)
    old_d = _probe_left(deep, 424242, 3600)
    young = _probe_left(tri, 434343, 5)                      # another process, mid-probe
    foreign = _probe_left(deep, 444444, 3600, extra="notes.txt")  # not only a probe's files
    # No queue reader takes it for a video.
    assert all(not b.name.startswith(".") for b in rr._bundles(tri) + rr._bundles(deep))
    assert all(not b.name.startswith(".") for b in _bundle_dirs(tri) + _bundle_dirs(deep))
    assert not any(s.startswith(".") for s in deep_review_stems())
    assert all(not n.startswith(".") for n in rp._folders(tri))
    scan()                                                  # the watcher's first scan
    assert not old_t.exists() and not old_d.exists(), "a probe left behind stays for good"
    assert young.exists(), "another process's probe in progress was removed"
    assert foreign.exists() and (foreign / "notes.txt").exists(), (
        "a dot-folder holding more than a probe's files was removed")
    assert not any(p.name.startswith(rp.PROBE_PREFIX + str(os.getpid()))
                   for p in tri.iterdir()), "this process's own probe was not removed"


# ---------------------------------------------------------------------------
# 4. A scan that breaks off on one bundle
# ---------------------------------------------------------------------------

def test_a_finished_review_the_scan_broke_off_on_is_looked_at_on_the_next_scan(
        tmp_path, monkeypatch):
    """An error the scan does not catch (the database or the drive failing
    on one bundle) ends the scan on that bundle. The whole pass tried it
    again two minutes later; the short pass must too, not file it as seen
    and wait for the sweep (up to an hour)."""
    import mousereach.watcher.review_return as rr
    from mousereach.pipeline.fsutil import write_json_atomic
    env, db, roots, pacer, scan, visits = _paced_world(tmp_path, monkeypatch, [A1, A2, A3, A4])
    scan()
    scan()
    write_json_atomic(_bundle(roots, A2) / f"{A2}_causal_review.json", ANSWERED, indent=2)
    real = rr._return_to_processing
    calls = {"n": 0}

    def flaky(bundle, stem, *a, **kw):
        if stem == A2 and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("database is locked")
        return real(bundle, stem, *a, **kw)
    monkeypatch.setattr(rr, "_return_to_processing", flaky)
    with pytest.raises(RuntimeError):
        scan()
    assert _bundle(roots, A2).is_dir()
    scan()
    assert _visited(visits, roots, A2), "the bundle the scan broke off on was not looked at again"
    assert not _bundle(roots, A2).exists(), "the finished review was not taken back"


# ---------------------------------------------------------------------------
# 5. The collage retirement thread
# ---------------------------------------------------------------------------

def test_a_retirement_pass_that_raises_is_logged_and_the_next_pass_runs(caplog):
    from mousereach.watcher.background_retire import RetireRunner
    runner = RetireRunner()
    done = []

    def boom(should_stop, move_lock):
        raise OSError("the share went away")
    with caplog.at_level(logging.WARNING, logger="mousereach.watcher.background_retire"):
        assert runner.start(boom, on_done=lambda: done.append(1))
        runner._thread.join(10)
    assert not runner.running() and done == [1]
    assert any("Collage retirement failed" in r.getMessage() and r.levelno >= logging.WARNING
               for r in caplog.records)
    ran = []
    assert runner.start(lambda should_stop, move_lock: ran.append(1))
    runner._thread.join(10)
    assert ran == [1], "a pass that raised stopped every later pass"


def test_the_orchestrators_retirement_never_raises_out_and_says_why(caplog, monkeypatch):
    from mousereach.video_prep.core import collage_provenance as cp
    from mousereach.watcher.orchestrator import ProcessingOrchestrator

    def boom():
        raise OSError("Analyzed could not be listed")
    monkeypatch.setattr(cp, "build_downstream_index", boom)
    orch = ProcessingOrchestrator.__new__(ProcessingOrchestrator)
    with caplog.at_level(logging.WARNING):
        orch._retire_completed_collages(should_stop=lambda: False,
                                        move_lock=threading.Lock())
    assert any("Collage retirement scan failed" in r.getMessage() for r in caplog.records)


def test_exit_waits_for_the_recording_being_moved_and_then_nothing_moves(tmp_path):
    """halt() (run at interpreter exit) must wait while a recording is
    half-moved, and nothing may move after it."""
    from mousereach.watcher.background_retire import RetireRunner
    runner = RetireRunner()
    moving = threading.Event()
    log = []

    def work(should_stop, move_lock):
        for n in range(3):
            if should_stop():
                log.append(("stopped", n))
                return
            with move_lock:
                moving.set()
                log.append(("start", n))
                time.sleep(1.0)
                log.append(("end", n))
    runner.start(work)
    assert moving.wait(10)
    t0 = time.monotonic()
    runner.halt(wait_s=10)
    at_return = list(log)
    assert time.monotonic() - t0 < 10
    assert ("end", 0) in at_return, "the exit did not wait for the recording being moved"
    runner._thread.join(10)
    assert [e for e in log if e[0] == "start"] == [("start", 0)], log
    assert not runner.start(work), "a pass started after the exit began"


def test_a_stop_between_two_collages_moves_none_after_it(tmp_path, monkeypatch):
    """retire_completed_collages with should_stop: the collage being moved
    is moved whole (the recording AND its record), the rest stay in the
    intake folder, and nothing is deleted."""
    from mousereach.video_prep.core import collage_provenance as cp
    src, dest = tmp_path / "intake", tmp_path / "Analyzed" / "Multi-Animal"
    src.mkdir()
    names = [f"2020010{n}_ABC9{n}01_ABC9{n}02_P1.mkv" for n in (1, 2, 3)]
    for n in names:
        (src / n).write_bytes(b"recording " + n.encode())
    monkeypatch.setattr(cp, "derive_offspring_status",
                        lambda name, d, c: {"n_expected": 2, "n_present": 2,
                                            "all_complete": True})
    monkeypatch.setattr(cp, "_completion_results", lambda name, d: [])
    monkeypatch.setattr(cp, "build_crop_manifest",
                        lambda c, results, output_dir=None: {"collage": c.name})
    asked = {"n": 0}

    def stop():
        asked["n"] += 1
        return asked["n"] > 2               # free for the first collage only
    summ = cp.retire_completed_collages(src, {}, complete_stems=set(), dest_dir=dest,
                                        dry_run=False, should_stop=stop,
                                        move_lock=threading.Lock())
    assert summ["retired"] == 1 and summ.get("stopped"), summ
    assert (dest / names[0]).read_bytes() == b"recording " + names[0].encode()
    assert (dest / cp.crop_manifest_path(src / names[0]).name).is_file()
    for n in names[1:]:
        assert (src / n).is_file(), "a collage after the stop left the intake folder"
    assert sorted(p.name for p in src.iterdir() if p.suffix == ".mkv") == names[1:]


# ---------------------------------------------------------------------------
# 6. A stop while a lane files a video
# ---------------------------------------------------------------------------

def test_a_stop_never_ends_a_lane_sooner_than_a_live_filing_takes():
    """Filing a video to the shared drive takes about 40 s and can take
    several minutes (the processing watcher's own log: one in a hundred over
    four minutes, the longest over six). A lane ended part-way through it
    leaves a half-done filing for the next start, and part-way through a
    route it leaves a video's files in a queue's hidden build folder for a
    person to find. The limit after a stop must not be shorter than the
    watcher's own idea of "stuck" (the stop watchdog's grace)."""
    from mousereach.shared_drive import StopWatchdog
    from mousereach.watcher import lanes
    assert lanes.STOP_WAIT_S >= StopWatchdog.GRACE_S
    assert lanes.STOP_WAIT_S >= 6 * 60


V = "20200105_ABC9501_P1"


def _filing_world(tmp_path, monkeypatch):
    import mousereach.archive.core as core
    import mousereach.archive.supersede as supersede
    import mousereach.index as index_pkg
    proc, dest = tmp_path / "Processing", tmp_path / "Analyzed" / "ABC95"
    proc.mkdir(parents=True)
    dest.mkdir(parents=True)
    new = {f"{V}.mp4": b"video", f"{V}DLC_resnet101_X.h5": b"pose",
           f"{V}_segments.json": b'{"g": 2}', f"{V}_processing_manifest.json": b'{"g": 2}',
           f"{V}_features.json": b'{"g": 2}'}
    for name, body in new.items():
        (proc / name).write_bytes(body)
    hour_ago = time.time() - 3600       # the previous generation was filed earlier
    for name in (f"{V}_segments.json", f"{V}_processing_manifest.json", f"{V}_features.json"):
        (dest / name).write_bytes(b'{"g": 1}')
        os.utime(dest / name, (hour_ago, hour_ago))
    monkeypatch.setattr(core, "get_archive_destination", lambda vid: dest)
    kept = {}

    def fake_supersede(video_id, source_dir, archive_root=None, *, only=None,
                       dry_run=False, **kw):
        if not dry_run:
            kept["only"] = set(only)
        return {"algo": sorted(only), "pose": [], "failed": [], "human_cuts_kept": []}
    monkeypatch.setattr(supersede, "supersede_video_outputs", fake_supersede)

    class _NoIndex:
        def load(self): pass
        def remove_video(self, video_id): pass
        def save(self): pass
    monkeypatch.setattr(index_pkg, "PipelineIndex", _NoIndex)
    return core, proc, dest, new


def test_filing_again_after_a_lane_was_ended_while_copying(tmp_path, monkeypatch):
    """The state a lane ended during step 1 of a filing (the copies into the
    filed folder) leaves: half-written temporary copies beside the filed
    files, every file still in Processing. Filing again must finish the
    filing and leave no temporary file behind."""
    core, proc, dest, new = _filing_world(tmp_path, monkeypatch)
    (dest / f".{V}.mp4.1a2b3c.tmp").write_bytes(b"vid")              # cut off
    (dest / f".{V}_features.json.4d5e6f.tmp").write_bytes(b'{"g"')    # cut off
    r = core.archive_video(V, dry_run=False, verbose=False, skip_ready_check=True,
                           source_dir=proc)
    assert r["success"], r
    for name, body in new.items():
        assert (dest / name).read_bytes() == body
    assert not [p.name for p in dest.iterdir() if p.name.endswith(".tmp")]
    assert not any(proc.iterdir())


def test_filing_again_after_a_lane_was_ended_during_the_renames(tmp_path, monkeypatch):
    """Ended during step 3: the old features file set aside, a new segments
    file in place, no features file in the folder, everything still in
    Processing. Filing again completes the new generation."""
    from mousereach.pipeline.fsutil import aside_path
    core, proc, dest, new = _filing_world(tmp_path, monkeypatch)
    os.replace(dest / f"{V}_features.json", aside_path(dest / f"{V}_features.json"))
    (dest / f"{V}_segments.json").write_bytes(new[f"{V}_segments.json"])
    r = core.archive_video(V, dry_run=False, verbose=False, skip_ready_check=True,
                           source_dir=proc)
    assert r["success"], r
    for name, body in new.items():
        assert (dest / name).read_bytes() == body
    assert not [p.name for p in dest.iterdir() if p.name.endswith(".tmp")]

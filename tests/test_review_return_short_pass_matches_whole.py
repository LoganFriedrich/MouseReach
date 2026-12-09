"""The watcher's short review-return pass does what the whole pass does.

WHY: the review return looked at every bundle of both review queues on every
scan, which cost minutes of every watcher cycle over the shared drive. The
watcher now looks at the bundles that changed since it last looked, the ones
the last look asked to see again, and a share of the rest
(watcher/review_return_pace.py). That is only allowed if the outcome is the
same: the same videos taken back, the same bundles routed, cleared or left,
every answer intact.

HOW IT IS PROVED: the same story is played twice, in two separate scratch
pipelines. In one every scan is the old whole pass (scan_review_queues with no
``visit``); in the other every scan goes through ReturnPacer, exactly as the
watcher calls it. After every scan the two pipelines are compared file by file
(names and contents) along with every video's state in the database. The
story has, between scans: a bundle answered, a bundle deleted, a bundle added,
a re-segmentation bundle released, a ground-truth file rewritten in place, a
restart under new code (code stamp changed, the status cache on disk no longer
trusted), and a change of the hand scores. Each step also asserts that the
change had its effect, so the comparison cannot pass because nothing moved.
Video ids are invented.
"""
import json
import re
import shutil
from pathlib import Path

import pytest

from test_run_chosen_takes_back_one_finished_review import deep_bundle, triage_bundle

T1, T2, T3, T4, T5, T6 = (f"20200102_ABC97{n:02d}_P1" for n in range(1, 7))
D1, D2 = "20200103_ABC9801_P1", "20200103_ABC9802_P1"

GT_UNDECIDED = {"reaches": {"exhaustive": True},
                "outcomes": {"exhaustive": True, "segments": [
                    {"segment_num": 3, "outcome": "uncertain", "determined": True}]}}
GT_DECIDED = {"reaches": {"exhaustive": True},
              "outcomes": {"exhaustive": True, "segments": [
                  {"segment_num": 3, "outcome": "untouched", "determined": True}]}}


def _world(base: Path, monkeypatch):
    """Point every root the review return uses at ``base`` and give it fresh
    module state, as a fresh watcher process would have."""
    import mousereach.config as mr_config
    from mousereach.config import Paths
    import mousereach.watcher.review_return as rr
    from mousereach.review import causal_review_io as cio
    import mousereach.archive.core as ac
    from mousereach.watcher.db import WatcherDB
    nas = base / "nas"
    roots = {
        "PROCESSING_ROOT": base / "local",
        "PROCESSING": base / "local" / "Processing",
        "ANALYZED_OUTPUT": nas / "Analyzed",
        "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
        "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
        "DLC_STAGING": nas / "Processing" / "Posed",
        "REVIEW_ROOT": nas / "Processing" / "Review",
    }
    for k, v in roots.items():
        v.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, k, v, raising=False)
    monkeypatch.setattr(Paths, "NAS_ROOT", None, raising=False)
    monkeypatch.setattr(mr_config, "require_processing_root", lambda: base / "local")
    monkeypatch.setattr(cio, "_default_index_dir", lambda: base / "review_records")
    monkeypatch.setattr(ac, "get_archive_destination",
                        lambda stem: nas / "Analyzed" / "PRJ" / "C01")
    gt_dir = base / "gt"
    gt_dir.mkdir()
    gt = {T4: gt_dir / f"{T4}_unified_ground_truth.json"}
    monkeypatch.setattr(cio, "gt_index", lambda refresh=False: dict(gt))
    for name in ("_return_retry_after", "_status_cache", "_leftover_cache", "_code_stamps",
                 "_qc_recheck_cache", "_bench_cache", "_superseded_cache",
                 "_record_flags_cache"):
        monkeypatch.setattr(rr, name, {})
    for name in ("_held_unsegmented_logged", "_both_queues_logged"):
        monkeypatch.setattr(rr, name, set())
    monkeypatch.setattr(rr, "_route_repair_due", [0.0])
    monkeypatch.setattr(rr, "_unfinished_listed", [None])
    monkeypatch.setattr(rr, "_disk", rr._DiskCache())
    monkeypatch.setattr(rr.time, "sleep", lambda s: None)
    # Files made a moment ago are not yet "quiet" for the hand-score recheck
    # (half an hour); in the watcher they soon are. Both worlds alike.
    monkeypatch.setattr(rr, "BENCH_RECHECK_QUIET_S", 0)
    # The listing probe runs for real (sleep is a no-op above), without its wait.
    import mousereach.watcher.review_return_pace as rp
    monkeypatch.setattr(rp, "_fresh_listing", {})
    monkeypatch.setattr(rp, "PROBE_WAIT_S", 0.0)
    db = WatcherDB(base / "local" / "watcher.db")
    env = {"roots": {"TRIAGE_REVIEW": roots["TRIAGE_REVIEW"],
                     "DEEP_REVIEW": roots["DEEP_REVIEW"]}}
    return env, db, roots, gt[T4]


def _register(db, base, stem, state):
    db.register_video(video_id=stem, source_path=str(base / "local" / "Processing" / f"{stem}.mp4"))
    db.force_state(stem, state, reason="test fixture")


_TIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:?\d{2}|Z)?")


def _snapshot(base: Path, db, stems):
    """Every file under the scratch pipeline (bar the database and the scan's
    own cache file), by path relative to ``base``, with its text -- the
    world's own folder name and clock times taken out -- and every video's
    state."""
    files = {}
    spellings = {str(base), str(base).replace("\\", "/"), str(base).replace("\\", "\\\\")}
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        if rel.startswith("local/watcher.db") or rel == "status_cache.json":
            continue
        text = p.read_bytes().decode("utf-8", errors="replace")
        for s in spellings:
            text = text.replace(s, "<base>")
        files[rel] = _TIME.sub("<time>", text)
    states = {s: (r[0] if r else None) for s, r in
              ((s, db.states_of([s]).get(s)) for s in stems)}
    return files, states


def _in_queue(roots, stem):
    return (roots["TRIAGE_REVIEW"] / stem).exists() or (roots["DEEP_REVIEW"] / stem).exists()


def _play(base: Path, monkeypatch, paced: bool):
    """The story; returns the snapshot after every scan and, for the paced
    world, what the pacer said about each scan."""
    import mousereach.watcher.review_return as rr
    from mousereach.watcher import hand_scores
    from mousereach.watcher.review_return_pace import ReturnPacer
    env, db, roots, gt_file = _world(base, monkeypatch)
    proc = roots["PROCESSING"]
    cache = base / "status_cache.json"
    scores = {"stamp": ("scores", 1)}
    monkeypatch.setattr(hand_scores, "scores_pair_stamp", lambda: scores["stamp"])
    clock = [10_000.0]
    pacer = {"p": ReturnPacer(3600, clock=lambda: clock[0])}
    snaps, said = [], []
    stems = [T1, T2, T3, T4, T5, T6, D1, D2]

    def scan():
        clock[0] += 120.0
        if paced:
            pacer["p"].run(db, proc, cache_path=cache, should_stop=lambda: False)
            said.append(dict(pacer["p"].last))
        else:
            rr.scan_review_queues(db, proc, cache_path=cache, should_stop=lambda: False)
        snaps.append(_snapshot(base, db, stems))

    # The queues as the watcher finds them.
    triage_bundle(env, T1, answered=True)
    for s in (T2, T3, T4, T6):
        triage_bundle(env, s, answered=False)
    deep_bundle(env, D1, released=True)
    deep_bundle(env, D2, released=False)
    for s in (T1, T2, T3, T4, T6):
        _register(db, base, s, "triage")
    for s in (D1, D2):
        _register(db, base, s, "deep_review")
    gt_file.write_text(json.dumps(GT_UNDECIDED), encoding="utf-8")

    scan()                                                  # 1: the first scan
    assert not _in_queue(roots, T1) and not _in_queue(roots, D1)
    assert _in_queue(roots, T2) and _in_queue(roots, D2) and _in_queue(roots, T4)

    scan()                                                  # 2: nothing changed
    # A person answers T2: a bundle changed between scans.
    (roots["TRIAGE_REVIEW"] / T2 / f"{T2}_causal_review.json").write_text(json.dumps(
        {"segments": [{"segment_num": 3, "human": {"outcome": "untouched"},
                       "answers": {"reviewed": True}}]}), encoding="utf-8")
    scan()                                                  # 3
    assert not _in_queue(roots, T2)

    # A bundle deleted, a bundle added, a re-segmentation bundle released.
    shutil.rmtree(roots["TRIAGE_REVIEW"] / T3)
    triage_bundle(env, T5, answered=True)
    _register(db, base, T5, "triage")
    (roots["DEEP_REVIEW"] / D2 / f"{D2}_deep_review_cleared.json").write_text(
        json.dumps({"cleared_by": "tester"}), encoding="utf-8")
    scan()                                                  # 4
    assert not _in_queue(roots, T5) and not _in_queue(roots, D2)

    # T4's ground truth rewritten IN PLACE (its bundle folder does not change):
    # the person decided the pellet.
    gt_file.write_text(json.dumps(GT_DECIDED, indent=1), encoding="utf-8")
    scan()                                                  # 5
    assert not _in_queue(roots, T4), "the decided ground truth did not take T4 back"

    # A restart under new code: the code stamp the status cache on disk was
    # written under no longer matches, the in-memory caches and the pacer are
    # new. T6 was answered while the watcher was down.
    monkeypatch.setattr(rr, "_status_cache", {})
    monkeypatch.setattr(rr, "_code_stamps", {"status": "new code", "bench": "new code"})
    pacer["p"] = ReturnPacer(3600, clock=lambda: clock[0])
    (roots["TRIAGE_REVIEW"] / T6 / f"{T6}_causal_review.json").write_text(json.dumps(
        {"segments": [{"segment_num": 3, "human": {"outcome": "untouched"},
                       "answers": {"reviewed": True}}]}), encoding="utf-8")
    scan()                                                  # 6
    assert not _in_queue(roots, T6)

    # The hand scores change.
    scores["stamp"] = ("scores", 2)
    scan()                                                  # 7
    return snaps, said


def test_the_short_pass_leaves_every_queue_exactly_as_the_whole_pass_does(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        whole, _ = _play(tmp_path / "whole", mp, paced=False)
    with pytest.MonkeyPatch.context() as mp:
        short, said = _play(tmp_path / "short", mp, paced=True)
    assert len(whole) == len(short) == 7
    for n, (w, s) in enumerate(zip(whole, short), 1):
        assert w[1] == s[1], f"scan {n}: the videos' states differ"
        assert sorted(w[0]) == sorted(s[0]), f"scan {n}: the files differ"
        for rel in w[0]:
            assert w[0][rel] == s[0][rel], f"scan {n}: {rel} differs"

    from mousereach.watcher.review_return_pace import (WHOLE_FIRST, WHOLE_SCORES)
    # It was really the short pass: whole only where it must be.
    assert [x["whole"] for x in said] == [WHOLE_FIRST, None, None, None, None,
                                          WHOLE_FIRST, WHOLE_SCORES]
    # Scan 2: nothing changed; only the sweep's share (and bundles waiting
    # out the half-hour quiet) was looked at, not the whole queue.
    assert said[1]["changed"] == 0
    # Scan 3: the answered bundle was found as changed.
    assert said[2]["changed"] >= 1
    # Scan 5: T4's bundle did not change, its ground truth did.
    assert said[4]["changed"] >= 1

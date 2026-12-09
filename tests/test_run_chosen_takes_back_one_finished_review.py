"""'Run chosen videos' takes back ONE video whose review is finished.

WHY: on a machine where nobody runs the automatic watcher, a reviewed video
came back only through a whole pass ("Run the pipeline now"), which first works
through everything else waiting -- on a single machine, a posing backlog of
hours. "Run chosen videos" refused every video in a review queue, finished or
not, with "It goes on by itself once its review is finished": the review WAS
finished and nothing moved it.

HOW: the watcher's own return scan (review_return.scan_review_queues) takes an
"only these videos" filter. For a chosen video with a live bundle, the run
calls that filtered scan -- the same finished-review test, the same claim, the
same all-or-nothing move -- and goes on with the video if the scan took it
back. run_one moves no file itself. An unfinished review is still refused,
with the scan's own reason and the tab to finish it on.

THE DAEMON'S SCAN IS UNCHANGED. The unfiltered call keeps its cap per scan,
prunes its status cache and repairs unfinished routes exactly as before; the
filtered call does none of that for other videos. Both are pinned below.
Video ids are invented.
"""
import json

import pytest

from test_run_all_steps_runs_the_watcher import env, _video_folder, V, POSE  # noqa: F401

ROUTED = "2020-01-10T09:00:00"
AFTER = "2020-01-11T09:00:00"
V2 = "20200101_ABC9902_P1"


@pytest.fixture
def queues(env, monkeypatch):
    """The scratch pipeline of ``env`` plus what a return needs: the durable
    review store and the filed-folder lookup, both under tmp_path, and no
    back-off left over from another test."""
    import mousereach.watcher.review_return as rr
    from mousereach.review import causal_review_io as cio
    import mousereach.archive.core as ac
    tmp = env["tmp"]
    monkeypatch.setattr(rr.Paths, "REVIEW_ROOT", tmp / "nas" / "Processing" / "Review",
                        raising=False)
    monkeypatch.setattr(cio, "_default_index_dir", lambda: tmp / "review_records")
    monkeypatch.setattr(ac, "get_archive_destination",
                        lambda stem: tmp / "nas" / "Analyzed" / "PRJ" / "C01")
    monkeypatch.setattr(rr, "_return_retry_after", {})
    monkeypatch.setattr(rr, "_status_cache", {})
    monkeypatch.setattr(rr.time, "sleep", lambda s: None)
    return env


def _inputs(bundle, stem):
    (bundle / f"{stem}.mp4").write_bytes(b"video")
    (bundle / POSE.replace(V, stem)).write_bytes(b"pose")


def deep_bundle(env, stem=V, released=True, recut=True):
    """A re-segmentation bundle: routed for its cuts; ``recut`` = a person set
    every cut in the fixer after it arrived; ``released`` = the clear marker."""
    b = env["roots"]["DEEP_REVIEW"] / stem
    b.mkdir(parents=True)
    _inputs(b, stem)
    (b / f"{stem}_routing.json").write_text(json.dumps(
        {"routed_at": ROUTED, "routed_reason": "segmentation: cuts in question"}),
        encoding="utf-8")
    (b / f"{stem}_manifest.json").write_text(json.dumps({"video_stem": stem}),
                                             encoding="utf-8")
    seg = {"boundaries": [100, 200, 300]}
    if recut:
        seg.update({"boundary_source": "human", "corrected_at": AFTER,
                    "corrected_by": "tester",
                    "boundary_calls": [{"frame": f, "action": "accepted"}
                                       for f in (100, 200, 300)]})
    (b / f"{stem}_segments.json").write_text(json.dumps(seg), encoding="utf-8")
    if released:
        (b / f"{stem}_deep_review_cleared.json").write_text(
            json.dumps({"cleared_by": "tester"}), encoding="utf-8")
    return b


def triage_bundle(env, stem=V, answered=True):
    """A triage bundle with one asked pellet, answered or not (the shape
    test_review_return_cleared uses: failed segmentation a person cleared)."""
    b = env["roots"]["TRIAGE_REVIEW"] / stem
    b.mkdir(parents=True)
    _inputs(b, stem)
    (b / f"{stem}_segments.json").write_text(
        json.dumps({"overall_confidence": 0.0, "boundaries": []}), encoding="utf-8")
    (b / f"{stem}_pellet_outcomes.json").write_text(
        json.dumps({"segments": [{"segment_num": 3, "outcome": "triaged"}]}),
        encoding="utf-8")
    (b / f"{stem}_deep_review_cleared.json").write_text(
        json.dumps({"cleared_by": "tester"}), encoding="utf-8")
    if answered:
        (b / f"{stem}_causal_review.json").write_text(json.dumps({"segments": [
            {"segment_num": 3, "human": {"outcome": "untouched"},
             "answers": {"reviewed": True}}]}), encoding="utf-8")
    return b


def _row(env, stem, state):
    db = env["db"]()
    db.register_video(video_id=stem, source_path=str(env["roots"]["PROCESSING"] / f"{stem}.mp4"))
    db.force_state(stem, state, reason="test fixture")
    return db


def _files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


# ------------------------------------------------------------ the chosen run

def test_a_released_resegmentation_video_is_taken_back_and_run(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = deep_bundle(env)
    _row(env, V, "deep_review")
    res = run_one_video(V)
    assert not res.get("refused"), res
    assert env["dispatched"] == ["pipeline", "archive"], res
    assert res.get("done") is True
    assert not b.exists(), "the bundle is still in the queue"
    proc = env["roots"]["PROCESSING"]
    assert (proc / f"{V}.mp4").is_file() and (proc / f"{V}_segments.json").is_file()
    # the person's cuts came back unchanged
    assert json.loads((proc / f"{V}_segments.json").read_text())["boundary_source"] == "human"


def test_choosing_the_file_inside_the_queue_works_the_same(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = deep_bundle(env)
    _row(env, V, "deep_review")
    res = run_one_video(b / f"{V}.mp4")
    assert res.get("done") is True, res


def test_an_answered_triage_video_is_taken_back_and_run(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = triage_bundle(env)
    _row(env, V, "triage")
    res = run_one_video(V)
    assert env["dispatched"] == ["pipeline", "archive"], res
    assert res.get("done") is True and not b.exists()


def test_an_unreleased_video_is_refused_and_its_bundle_left_alone(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = deep_bundle(env, released=False)
    before = _files(b)
    _row(env, V, "deep_review")
    res = run_one_video(V)
    why = res.get("refused") or ""
    assert why, res
    assert env["dispatched"] == [] and env["steps"] == []
    assert _files(b) == before
    assert env["db"]().get_video(V)["state"] == "deep_review"
    assert "by itself" not in why
    assert "Review Queues" in why and "not finished" in why


def test_a_released_video_nobody_recut_is_refused_with_the_scans_own_reason(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = deep_bundle(env, released=True, recut=False)
    before = _files(b)
    _row(env, V, "deep_review")
    res = run_one_video(V)
    why = res.get("refused") or ""
    assert "not re-segmented" in why and "segmentation fixer" in why
    assert _files(b) == before and env["dispatched"] == []


def test_an_unanswered_triage_video_is_refused_and_left_alone(queues):
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = triage_bundle(env, answered=False)
    before = _files(b)
    _row(env, V, "triage")
    res = run_one_video(V)
    why = res.get("refused") or ""
    assert "pellet" in why and "Review Queues" in why and "by itself" not in why
    assert _files(b) == before and env["dispatched"] == []


def test_a_queued_video_is_still_not_run_beside_a_running_watcher(queues, monkeypatch):
    from mousereach.watcher import health
    from mousereach.watcher.run_one import run_one_video
    env = queues
    b = deep_bundle(env)
    before = _files(b)
    _row(env, V, "deep_review")
    monkeypatch.setattr(health, "watcher_running", lambda: 424242)
    res = run_one_video(V)
    assert "already running" in (res.get("refused") or "")
    assert _files(b) == before and env["dispatched"] == []


def test_run_one_moves_no_file_itself():
    """Every move is the return scan's (review_return); run_one only asks."""
    from pathlib import Path
    from mousereach.watcher import run_one
    src = Path(run_one.__file__).read_text(encoding="utf-8")
    for word in ("shutil", "os.replace", ".rename(", "_safe_move", "_return_to_processing"):
        assert word not in src, word
    assert "scan_review_queues" in src


def test_a_filed_file_is_still_refused_by_its_place(queues):
    from mousereach.watcher.run_one import where_refusal
    env = queues
    filed = _video_folder(env["roots"]["ANALYZED_OUTPUT"] / "PRJ" / "C01")
    assert "filed" in (where_refusal(filed) or "")


def test_a_bundle_still_being_built_is_refused_in_its_own_words_and_not_touched(queues):
    """A route into a queue builds the bundle in <queue>/.incoming first. Such
    a video is held (nothing may race the route), but it has no review to
    finish yet, and the return scan does not look there."""
    from mousereach.watcher.run_one import run_one_video
    env = queues
    building = env["roots"]["TRIAGE_REVIEW"] / ".incoming" / V
    _video_folder(building)
    before = _files(building)
    _row(env, V, "processing")
    res = run_one_video(V)
    why = res.get("refused") or ""
    assert ".incoming" in why and "being put into the triage queue" in why
    assert "review is not finished" not in why and "by itself once" not in why
    assert _files(building) == before
    assert env["dispatched"] == [] and env["steps"] == []
    assert env["db"]().get_video(V)["state"] == "processing"


def test_a_file_chosen_in_a_leftover_folder_runs_the_watchers_copy_and_leaves_the_folder(queues):
    """A folder kept for a person under the video's name is not a bundle, so
    the video is not held by it. The run goes by the watcher's record and
    works on the watcher's own copy; the folder the file was picked from is
    not read, moved or changed."""
    from mousereach.watcher.review_routing import LEFT_NOTE
    from mousereach.watcher.run_one import run_one_video
    env = queues
    leftover = env["roots"]["TRIAGE_REVIEW"] / V
    picked = _video_folder(leftover)
    (leftover / LEFT_NOTE).write_text("{}", encoding="utf-8")
    before = _files(leftover)
    _video_folder(env["roots"]["PROCESSING"])
    _row(env, V, "processing")
    res = run_one_video(picked)
    assert env["dispatched"] == ["pipeline", "archive"], res
    assert _files(leftover) == before


def test_a_file_chosen_in_a_leftover_folder_of_a_filed_video_is_still_refused(queues):
    from mousereach.watcher.review_routing import LEFT_NOTE
    from mousereach.watcher.run_one import run_one_video
    env = queues
    leftover = env["roots"]["DEEP_REVIEW"] / V
    picked = _video_folder(leftover)
    (leftover / LEFT_NOTE).write_text("{}", encoding="utf-8")
    _row(env, V, "archived")
    res = run_one_video(picked)
    assert "filed" in (res.get("refused") or "")
    assert env["dispatched"] == []


def test_on_a_single_machine_a_queued_video_is_not_sent_to_the_posing_half(queues, monkeypatch):
    from mousereach.config import WatcherConfig
    from mousereach.watcher import run_one
    env = queues
    cfg = WatcherConfig({"mode": "standalone",
                         "db_path": str(env["tmp"] / "local" / "watcher.db")})
    monkeypatch.setattr(WatcherConfig, "load", classmethod(lambda cls: cfg))
    posed = []
    monkeypatch.setattr(run_one, "_pose_on_this_machine",
                        lambda vid, cfg_, p: posed.append(vid) and None)
    deep_bundle(env)
    _row(env, V, "deep_review")
    res = run_one.run_one_video(V)
    assert posed == [] and res.get("done") is True, res


# ------------------------------------------------- the filter on the return scan

def test_the_filtered_scan_leaves_every_other_video_and_the_cache_alone(queues, monkeypatch):
    import mousereach.watcher.review_return as rr
    env = queues
    a, b = deep_bundle(env, V), deep_bundle(env, V2)
    t2 = triage_bundle(env, V2.replace("9902", "9903"))
    db = _row(env, V, "deep_review")
    rr._status_cache["a bundle that left the queue"] = ("key", "status")
    repaired = []
    monkeypatch.setattr(rr, "repair_unfinished_routes",
                        lambda **k: repaired.append(k) or {})
    said = {}
    summary = rr.scan_review_queues(db, env["roots"]["PROCESSING"], only=[V], said=said)
    assert summary["deep_returned"] == 1 and summary["triage_returned"] == 0
    assert summary["deferred"] == 0
    assert not a.exists()
    assert b.is_dir() and t2.is_dir(), "another video's bundle was touched"
    assert "a bundle that left the queue" in rr._status_cache, "the cache was pruned"
    assert str(t2) not in rr._status_cache, "another bundle's status was read"
    assert repaired == [], "the unfinished-route repair ran on a filtered call"
    assert V in said and "taken back" in said[V]


def test_the_filtered_scan_says_why_a_video_stays(queues):
    import mousereach.watcher.review_return as rr
    env = queues
    deep_bundle(env, V, released=False)
    said = {}
    rr.scan_review_queues(env["db"](), env["roots"]["PROCESSING"], only=[V], said=said)
    assert "not finished" in said[V]


def test_a_filtered_scan_is_not_counted_against_other_videos_budget(queues, monkeypatch):
    """Other bundles are passed over BEFORE the budget count: with a budget of
    one, the chosen video is still reached behind an earlier finished one."""
    import mousereach.watcher.review_return as rr
    env = queues
    first, chosen = "20200101_ABC9801_P1", "20200102_ABC9802_P1"
    deep_bundle(env, first)
    deep_bundle(env, chosen)
    db = env["db"]()
    summary = rr.scan_review_queues(db, env["roots"]["PROCESSING"], limit=1, only=[chosen])
    assert summary["deep_returned"] == 1 and summary["deferred"] == 0
    assert (env["roots"]["DEEP_REVIEW"] / first).is_dir()
    assert not (env["roots"]["DEEP_REVIEW"] / chosen).exists()


# ------------------------------------- the daemon's own (unfiltered) call, unchanged

def test_the_unfiltered_scan_builds_no_sentence_at_all(queues, monkeypatch):
    """The per-video words exist for a caller that asked for them. The
    automatic watcher's scan never builds one, so nothing in the wording can
    slow that scan or make it fail: here building one raises."""
    import mousereach.watcher.review_return as rr
    env = queues
    deep_bundle(env, V)                                   # released: would be returned
    deep_bundle(env, V2, released=False)                  # not released
    triage_bundle(env, "20200103_ABC9903_P1", answered=False)
    rr._return_failed(V)                                  # ... but backing off

    def _boom(stem):
        raise RuntimeError("a sentence was built on the watcher's own scan")
    monkeypatch.setattr(rr, "_return_refused_says", _boom)
    summary = rr.scan_review_queues(env["db"](), env["roots"]["PROCESSING"])
    assert summary["deep_returned"] == 0 and summary["triage_returned"] == 0
    # ... and a caller that asks does reach that wording (the same site).
    with pytest.raises(RuntimeError):
        rr.scan_review_queues(env["db"](), env["roots"]["PROCESSING"], only=[V], said={})


def test_the_unfiltered_scan_keeps_its_cap_its_cache_pruning_and_its_route_repair(
        queues, monkeypatch):
    """What the running watcher calls: scan_review_queues(db, processing_dir).
    Twelve finished bundles -> ten returned, two left for the next scan; a
    status kept for a bundle that left the queue is dropped; the
    unfinished-route repair runs once, with this pass's triage listings."""
    import mousereach.watcher.review_return as rr
    env = queues
    stems = [f"202001{d:02d}_ABC97{d:02d}_P1" for d in range(1, 13)]
    for s in stems:
        triage_bundle(env, s)
    returned = []
    monkeypatch.setattr(rr, "_return_to_processing",
                        lambda bundle, stem, pd, db_, reason: returned.append(stem) or True)
    rr._status_cache["a bundle that left the queue"] = ("key", "status")
    repaired = []

    def _repair(**k):
        repaired.append(k)
        return {"manifests_written": 0, "route_files_finished": 0}
    monkeypatch.setattr(rr, "repair_unfinished_routes", _repair)

    class _DB:
        def get_video(self, vid):
            return {"video_id": vid, "state": "triage"}

        def states_of(self, ids):
            return {}

    assert rr.RETURNS_ALWAYS_PER_SCAN == 10
    # With the time budget spent at once, the scan stops at the count every
    # scan is allowed (tests/test_review_return_time_budget.py covers the rest).
    monkeypatch.setattr(rr, "RETURN_SECONDS_PER_SCAN", 0.0)
    summary = rr.scan_review_queues(_DB(), env["roots"]["PROCESSING"])
    assert summary["triage_returned"] == 10 and summary["deferred"] == 2
    assert len(returned) == 10
    assert "a bundle that left the queue" not in rr._status_cache
    assert len(repaired) == 1 and set(repaired[0]) == {"db", "signatures"}
    assert len(repaired[0]["signatures"]) == 10
    assert set(summary) >= {"triage_returned", "deep_returned", "deferred",
                            "diverted_to_deep", "qc_released"}

"""A filming problem keeps every pellet's true number and is never re-asked."""
import json

import pytest

from mousereach.review import filming_problem as fp

CUTS = [345, 2185, 4025, 5865]          # three full segments


def test_started_late_keeps_the_true_numbers():
    p = fp.plan(CUTS, fp.STARTED_LATE, "3")
    assert p.boundaries == [0, 1] + CUTS          # segment 3 starts at 345
    assert p.placeholders == [0, 1] and p.unusable == [1, 2] and p.numbers == [3, 4, 5]


def test_started_late_with_the_first_cut_on_frame_zero():
    p = fp.plan([0, 1840, 3680], fp.STARTED_LATE, "3")
    assert p.boundaries == [0, 1, 2, 1840, 3680] and p.unusable == [1, 2]


def test_a_missing_pellet_keeps_its_place():
    p = fp.plan(CUTS, fp.MISSING, "2")
    assert p.boundaries == [345, 2184, 2185, 4025, 5865]
    assert p.numbers == [1, 3, 4] and p.unusable == [2]


def test_ended_early():
    assert fp.plan(CUTS, fp.ENDED_EARLY, "3") == (CUTS, [], [], [1, 2, 3])
    assert fp.plan(CUTS, fp.ENDED_EARLY, "2").unusable == [3]
    with pytest.raises(fp.ProblemError):
        fp.plan(CUTS, fp.ENDED_EARLY, "9")


def test_only_one_segment_and_it_is_this_pellet():
    p = fp.plan([500, 2340], fp.ONLY, "5")
    assert p.boundaries == [0, 1, 2, 3, 500, 2340] and p.unusable == [1, 2, 3, 4]


def test_only_some_of_the_segments_that_are_cut():
    p = fp.plan(CUTS, fp.ONLY, "1-2")
    assert p.boundaries == CUTS and p.unusable == [3]
    with pytest.raises(fp.ProblemError):
        fp.plan(CUTS, fp.ONLY, "4-5")


def test_a_number_past_the_tray_is_refused():
    with pytest.raises(fp.ProblemError):
        fp.plan(CUTS, fp.STARTED_LATE, "19")
    for bad in ("", "x", "0", "21", "1-2-3"):
        with pytest.raises(fp.ProblemError):
            fp.parse_pellets(bad)


def test_the_tool_shows_the_persons_cuts_again():
    p = fp.plan(CUTS, fp.STARTED_LATE, "3")
    seg = {"boundaries": p.boundaries, fp.KEY: fp.record(fp.STARTED_LATE, "3", "", "me", p)}
    assert fp.persons_cuts(seg) == CUTS


@pytest.fixture
def queue(tmp_path, monkeypatch):
    from mousereach.config import Paths
    for name in ("deep_review", "triage", "_Problematic"):
        (tmp_path / "Processing" / "Review" / name).mkdir(parents=True)
    review = tmp_path / "Processing" / "Review"
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path)
    monkeypatch.setattr(Paths, "DEEP_REVIEW", review / "deep_review")
    monkeypatch.setattr(Paths, "TRIAGE_REVIEW", review / "triage")
    monkeypatch.setattr(Paths, "REVIEW_ROOT", review, raising=False)
    monkeypatch.setenv("MOUSEREACH_REVIEW_DIR", str(tmp_path / "answers"))
    return review


def _bundle(queue, stem, q="deep_review"):
    d = queue / q / stem
    d.mkdir()
    p = fp.plan(CUTS, fp.STARTED_LATE, "3")
    seg = {"boundaries": p.boundaries, "boundary_source": "human", "total_frames": 6000,
           "corrected_at": "2020-01-01T00:00:00"}
    (d / (stem + "_segments.json")).write_text(json.dumps(seg))
    (d / (stem + ".mp4")).write_bytes(b"video")
    return d, seg, p


def test_unusable_pellets_are_answered_and_not_counted(queue):
    from mousereach.review.causal_review_io import (apply_review_overrides, effective_review,
                                                    is_answered, load_causal_review)
    stem = "20250101_ABC0101_P1"
    d, seg, p = _bundle(queue, stem)
    assert fp.save_answers(d, stem, seg, fp.STARTED_LATE, p.unusable, "") == [1, 2]
    _, by = load_causal_review(stem, d)
    assert [n for n in by if is_answered(by[n])] == [1, 2]
    out = apply_review_overrides({"segments": [{"segment_num": n, "outcome": "retrieved",
                                                "causal_reach_id": 4} for n in range(1, 6)]}, by)
    got = {s["segment_num"]: (s["outcome"], s["causal_reach_id"]) for s in out["segments"]}
    assert got[1] == got[2] == ("no_pellet", None) and got[3] == ("retrieved", 4)
    from mousereach.watcher.route_cli import answered_segments_of
    assert {1, 2} <= set(answered_segments_of(stem, d)) and 3 not in answered_segments_of(stem, d)


def test_an_unusable_video_is_set_aside_held_and_can_come_back(queue):
    from mousereach.watcher.locate import held_or_filed_on_share
    stem = "20250101_ABC0101_P1"
    d, _, _ = _bundle(queue, stem)
    with pytest.raises(fp.ProblemError):
        fp.set_aside(d, stem, " ", "me")             # a note is required
    dest = fp.set_aside(d, stem, "camera fell", "me")
    assert not d.exists() and (dest / (stem + ".mp4")).read_bytes() == b"video"
    state, why = held_or_filed_on_share(stem)
    assert state == "deep_review" and "camera fell" in why
    assert fp.undo(stem) == d and (d / (stem + ".mp4")).is_file()
    assert fp.set_aside_reason(stem) is None


def test_the_other_videos_of_the_recording(queue, monkeypatch):
    a, b, c = ("20250101_ABC010%d_P1" % i for i in (1, 2, 3))
    _bundle(queue, b), _bundle(queue, c, "triage")
    doc = fp.record(fp.STARTED_LATE, "3", "late", "me")
    r = fp.apply_to_recording(a, doc, [b, c, "20250101_ABC0104_P1"])
    assert r["suggested"] == [b, c] and len(r["left"]) == 1
    assert fp.suggestion(queue / "triage" / c, c)["pellets"] == "3"
    r = fp.apply_to_recording(a, fp.record(fp.UNUSABLE, "", "camera fell", "me"), [b, c])
    assert r["done"] == [b, c] and (queue / "_Problematic" / c).is_dir()


def test_the_recordings_eight_videos_are_found(queue, monkeypatch):
    from mousereach.watcher import collage_index
    name = "20250101_ABC0101,ABC0102,ABC0103,ABC0104,ABC0105,ABC0106,ABC0107,ABC0108_P1.mkv"
    monkeypatch.setattr(collage_index, "read", lambda root: collage_index.Index(
        {name.lower(): [{"path": "Unanalyzed/Multi-Animal/" + name}]}, 1.0, "", "ok"))
    got = fp.same_recording("20250101_ABC0103_P1")
    assert len(got) == 7 and "20250101_ABC0103_P1" not in got and "20250101_ABC0108_P1" in got

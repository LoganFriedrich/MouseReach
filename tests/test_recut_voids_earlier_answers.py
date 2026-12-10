"""After a re-cut, the answers given before it follow their frames.

Rule (every re-cut, every video): an earlier answer stands on the new pellet
that is the same presentation as its frames -- a cut that moved a little
keeps it (causal_review_io.answer_survives_recut). It is never applied by
segment number or by plain overlap to a pellet whose frames do not hold it:
one that is not the same presentation (a merge, a split, no frames recorded)
is kept in the file, applied nowhere, and its pellet is asked again. Answers
given after the re-cut, and every answer on a video whose cuts are the
segmenter's own, are matched as before. (The file keeps its old name: until
the rule was made one, an answer whose pellet moved at all was voided.)

Built under tmp_path with invented ids; no real folder or configuration.
"""
import json

import pytest

import mousereach.review.causal_review_io as io
from mousereach.kinematics.core.feature_extractor import FeatureExtractor

from test_causal_ownership_by_source import VID, _outcomes, run_dir  # noqa: F401

CUT_AT = "2099-03-02T10:00:00"
BEFORE, AFTER = "2099-03-01T09:00:00", "2099-03-02T11:00:00"


# The cuts the person replaced: pellet 1 was 950-1990, pellet 2 1991-2999,
# pellet 3 3000-3999 (unmoved by the re-cut).
REPLACED = [950, 1991, 3000, 4000]


def _seg_doc(human=True, replaced=REPLACED):
    d = {"boundaries": [1000, 2000, 3000, 4000]}
    if human:
        d.update(boundary_source="human", corrected_at=CUT_AT)
        if replaced is not None:
            d["algo_boundaries"] = replaced
    return d


def _rec(span, when, outcome="displaced_sa", num=1):
    r = {"segment_num": num, "pellet_num": num, "reviewer": "reviewer_a", "reviewed_at": when,
         "human": {"outcome": outcome, "causal_reach": None}, "answers": {}}
    if span:
        r["segment_span"] = {"start": span[0], "end": span[1]}
    return r


def _answered(doc, human=True, replaced=REPLACED):
    seg_doc = _seg_doc(human, replaced)
    return io.answered_segments(doc, io.segments_from_segmentation(seg_doc),
                                human_segmentation=human)


def test_an_answer_given_before_a_recut_on_moved_cuts_follows_its_frames():
    # given on frames 950-1990; pellet 1 is now 1000-1999: the same presentation
    doc = {"segments": [_rec((950, 1990), BEFORE)]}
    assert _answered(doc) == {1}
    restored, unmatched, _ = io.restore_review_for_segments(
        doc, io.segments_from_segmentation(_seg_doc()), human_segmentation=True)
    assert set(restored) == {1} and not unmatched


def test_an_answer_across_a_merge_is_kept_and_its_pellet_asked():
    # given on frames 950-1990 when 1991-2999 was another pellet; a re-cut
    # that makes 950-2999 one pellet merges two presentations: not applied
    doc = {"segments": [_rec((950, 1990), BEFORE), _rec((1991, 2999), BEFORE, num=2)]}
    merged = {"boundaries": [950, 3000, 4000], "boundary_source": "human",
              "corrected_at": CUT_AT, "algo_boundaries": REPLACED}
    current = io.segments_from_segmentation(merged)
    assert io.answered_segments(doc, current, human_segmentation=True) == set()
    assert io.recut_voided_segments(doc, current, human_segmentation=True) == {1}
    restored, unmatched, notes = io.restore_review_for_segments(
        doc, current, human_segmentation=True)
    assert restored == {}
    assert len(unmatched) == 2 and all(u["reviewed_at"] == BEFORE for u in unmatched)
    assert any("the pellet is asked again" in n for n in notes)


def test_an_answer_on_a_pellet_whose_cuts_did_not_move_stands():
    # pellet 3 is 3000-3999 before and after the re-cut
    doc = {"segments": [_rec((3000, 3999), BEFORE, num=3)]}
    assert _answered(doc) == {3}


def test_an_answer_whose_frames_are_a_current_pellet_stands_there():
    # 2000-2999 is a current pellet (no pellet of the replaced cuts): the
    # answer's own frames are that pellet, so it stands there
    doc = {"segments": [_rec((2000, 2999), BEFORE, num=2)]}
    assert _answered(doc) == {2}


def test_without_the_replaced_cuts_on_file_an_earlier_answer_follows_its_frames():
    doc = {"segments": [_rec((3000, 3999), BEFORE, num=3)]}
    assert _answered(doc, replaced=None) == {3}


def test_an_answer_given_after_the_recut_is_matched_as_usual():
    doc = {"segments": [_rec((1000, 1999), AFTER), _rec((2010, 2990), AFTER, num=2)]}
    assert _answered(doc) == {1, 2}


def test_an_answer_with_no_frames_given_before_a_recut_is_not_applied_by_number():
    doc = {"segments": [_rec(None, BEFORE, num=2)]}
    assert _answered(doc) == set()


def test_on_the_segmenters_own_cuts_matching_is_unchanged():
    doc = {"segments": [_rec((950, 1990), BEFORE)]}
    assert _answered(doc, human=False) == {1}


def test_the_results_apply_an_answer_that_follows_its_frames(run_dir, monkeypatch):
    """Kinematics: the person re-cut the video after answering; the old answer
    (frames 0-120, pellet 1 is now 0-99, the same presentation) is applied,
    not the algorithm's call."""
    folder, pose = run_dir
    monkeypatch.setattr(io, "review_dirs", lambda *a, **k: [folder])
    _outcomes(folder, outcome="retrieved")
    (folder / f"{VID}_segments.json").write_text(json.dumps(
        {"boundaries": [0, 100], "boundary_source": "human", "corrected_at": CUT_AT,
         "algo_boundaries": [0, 121]}),                     # the cuts it was given on
        encoding="utf-8")
    (folder / f"{VID}_causal_review.json").write_text(json.dumps({
        "video_name": VID, "reviewed_at": BEFORE, "segments": [{
            "segment_num": 1, "segment_span": {"start": 0, "end": 120},
            "reviewer": "reviewer_a", "reviewed_at": BEFORE,
            "human": {"outcome": "untouched"}, "answers": {}}]}), encoding="utf-8")
    out = FeatureExtractor().extract(
        pose, folder / f"{VID}_reaches.json", folder / f"{VID}_pellet_outcomes.json",
        review_path=folder / f"{VID}_causal_review.json").to_dict()
    assert out["segments"][0]["outcome"] == "untouched"


def test_the_note_for_an_answer_not_placed_has_a_plain_wording():
    # an answer whose frames straddle two current pellets (a split)
    doc = {"segments": [_rec((1500, 2500), BEFORE)]}
    _, notes = io.index_review_by_segment(
        doc, io.segments_from_segmentation(_seg_doc()), human_segmentation=True)
    words = [io.plain_review_note(n, span=(1000, 1999)) for n in notes]
    assert "earlier answer for frames 1500-2500 was given before the re-cut -- answer again" in words


def test_a_save_after_the_recut_keeps_the_earlier_answer_on_its_frames(tmp_path, monkeypatch):
    """The window saves a placeholder for pellet 1; the save keeps the
    earlier copy's answer with its own time, and it still follows its frames."""
    monkeypatch.setattr(io, "durable_review_path", lambda stem: None)
    stem = "20990101_TEST0101_P1"
    (tmp_path / f"{stem}_causal_review.json").write_text(json.dumps(
        {"video_stem": stem, "reviewed_at": BEFORE, "segments": [_rec((950, 1990), BEFORE)]}))
    placeholder = io.build_segment_record(
        segment_num=1, pellet_num=1, algo_outcome="triaged", algo_causal_reach=None,
        algo_interaction_frame=None, human_outcome=None, human_causal_reach=None,
        is_phantom=False, agreed=True, answers={"reviewed": False}, notes="",
        segment_span={"start": 1000, "end": 1999})
    out = io.save_causal_review(stem, tmp_path, [placeholder], provenance={},
                                reviewer="reviewer_b")
    saved = json.loads(out.read_text())
    assert _answered(saved) == {1}, "the earlier answer still follows its frames after a save"
    kept = [r for r in saved["segments"] + saved.get("unmatched_answers", [])
            if (r.get("human") or {}).get("outcome") == "displaced_sa"]
    assert kept and kept[0]["reviewed_at"] == BEFORE      # kept as a record

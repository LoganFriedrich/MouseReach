"""Answers a person already gave follow their FRAMES when the segmenter cuts a video again on a person's request.

The re-cut rule (causal_review_io.recut_verdict): after an ordinary re-cut an answer stands only on a pellet whose frames did not move. After a person-started re-run
from the segmentation step (the re-cut record carries ``segmenter_recut_by_frames``) each answer stays with the pellet whose stretch its frames fall in, whatever the
pellet number on it says; an answer whose frames no longer fall in one stretch stays on record in the review file and its pellet is asked again.

Built under tmp_path with invented ids; the re-cut record is the one the segmenter writes (segmenter_recut_record).
"""
import json

import mousereach.review.causal_review_io as io

VID = "20990101_ABC9921_P1"
BEFORE = "2020-03-01T09:00:00"
NOW = "2020-04-01T09:00:00"


def _answer(num, cuts):
    a, b = io.pellet_span(cuts, num - 1)
    return {"segment_num": num, "pellet_num": num, "segment_span": {"start": a, "end": b}, "reviewer": "reviewer_a", "reviewed_at": BEFORE,
            "human": {"outcome": "untouched", "causal_reach": None}, "answers": {}}


def _recut(old_cuts, new_cuts, by_frames):
    """the segments document the segmenter writes over ``old_cuts`` (its re-cut record, with or without the flag) and the review a person saved on the old cuts"""
    doc = {"boundaries": list(new_cuts)}
    doc.update(io.segmenter_recut_record(list(new_cuts), {"boundaries": list(old_cuts)}, NOW, answers_by_frames=by_frames))
    review = {"video_stem": VID, "reviewed_at": BEFORE, "segments": [_answer(n, old_cuts) for n in range(1, len(old_cuts))]}
    return doc, review


OLD = [0, 100, 190, 300]
MOVED = [0, 100, 200, 300]             # the new segmenter put one cut ten frames later


def test_an_ordinary_recut_voids_the_answers_on_pellets_whose_cuts_moved():
    doc, review = _recut(OLD, MOVED, by_frames=False)
    mapping, _ = io.index_review_by_segment(review, io.segments_from_segmentation(doc))
    assert sorted(mapping) == [1]                          # the rule that has always held: any moved frame voids


def test_a_rerun_from_segmentation_keeps_each_answer_with_the_pellet_its_frames_fall_in():
    doc, review = _recut(OLD, MOVED, by_frames=True)
    assert doc["segmenter_recut_by_frames"] is True
    current = io.segments_from_segmentation(doc)
    mapping, notes = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [1, 2, 3] and not io.recut_voided_segments(review, current)
    assert [mapping[n]["segment_num"] for n in (1, 2, 3)] == [1, 2, 3]


def test_an_answer_that_is_renumbered_follows_its_frames_not_its_number():
    # the old cuts had a stretch the new segmenter does not cut: the answer on old pellet 3 now belongs to new pellet 2
    old, new = [0, 100, 200, 300], [0, 100, 300]
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_answer(3, old)]                 # frames 200-299
    current = io.segments_from_segmentation(doc)           # pellet 2 = frames 100-299
    mapping, _ = io.index_review_by_segment(review, current)
    assert list(mapping) == [2] and mapping[2]["segment_span"] == {"start": 200, "end": 299}


def test_an_answer_whose_frames_no_longer_fall_in_one_stretch_is_kept_on_record_and_its_pellet_asked_again():
    old, new = [0, 100, 300], [0, 100, 200, 300]           # one stretch of 200 frames is now two of 100
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_answer(1, old), _answer(2, old)]
    current = io.segments_from_segmentation(doc)
    mapping, notes = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [1]                          # pellet 1 unchanged, answer kept
    assert any("re-cut voids it" in n or "splits across" in n for n in notes)
    assert io.recut_voided_segments(review, current) == {2, 3}                       # both halves are asked
    assert any(r["segment_num"] == 2 for r in review["segments"])                    # and the answer is still on record in the file


def test_without_the_flag_such_an_answer_is_simply_dropped():
    old, new = [0, 100, 300], [0, 100, 200, 300]
    doc, review = _recut(old, new, by_frames=False)
    review["segments"] = [_answer(2, old)]
    assert io.recut_voided_segments(review, io.segments_from_segmentation(doc)) == set()    # the rule for every other re-cut: dropped, not asked



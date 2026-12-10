"""Answers a person already gave follow their FRAMES when a video is cut again.

The re-cut rule (causal_review_io.recut_verdict), for every re-cut on every video (with or without ``segmenter_recut_by_frames``, which is a record only): each
answer stays with the pellet whose stretch is the same presentation as its frames, whatever the pellet number on it says; an answer whose frames no longer fall
in one such stretch stays on record in the review file and its pellet is asked again.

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
FAR = [0, 100, 230, 300]               # ... or forty frames later: that cut now runs through another presentation


def test_an_ordinary_recut_also_keeps_each_answer_on_the_same_presentation():
    doc, review = _recut(OLD, MOVED, by_frames=False)
    assert "segmenter_recut_by_frames" not in doc
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [1, 2, 3] and io.recut_voided_segments(review, current) == set()


def test_a_rerun_from_segmentation_keeps_each_answer_with_the_pellet_that_is_the_same_presentation():
    doc, review = _recut(OLD, MOVED, by_frames=True)
    assert doc["segmenter_recut_by_frames"] is True
    current = io.segments_from_segmentation(doc)
    mapping, notes = io.index_review_by_segment(review, current)
    # pellet 3 (190-299) is new pellet 3 (200-299) with a small edge ten frames long: the same presentation, so every answer follows its frames
    assert sorted(mapping) == [1, 2, 3] and io.recut_voided_segments(review, current) == set()
    assert [mapping[n]["segment_num"] for n in (1, 2, 3)] == [1, 2, 3]


def test_a_cut_that_moved_far_enough_to_run_through_another_presentation_asks_those_pellets_again():
    doc, review = _recut(OLD, FAR, by_frames=True)
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [1] and io.recut_voided_segments(review, current) == {2, 3}


def test_an_answer_whose_stretch_took_in_another_old_presentation_is_not_applied_to_it():
    # the new cuts do not cut where old pellet 2 ended: the new pellet 2 (100-299) is two old presentations; the answer on old 3 (200-299) says nothing about 100-199
    old, new = [0, 100, 200, 300], [0, 100, 300]
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_answer(3, old)]
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert mapping == {} and io.recut_voided_segments(review, current) == {2}
    assert review["segments"][0]["segment_span"] == {"start": 200, "end": 299}         # kept on record as it was


def test_an_answer_whose_frames_no_longer_fall_in_one_stretch_is_kept_on_record_and_its_pellet_asked_again():
    old, new = [0, 100, 300], [0, 100, 200, 300]           # one stretch of 200 frames is now two of 100
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_answer(1, old), _answer(2, old)]
    current = io.segments_from_segmentation(doc)
    mapping, notes = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [1]                          # pellet 1 unchanged, answer kept
    assert any("the pellet is asked again" in n or "splits across" in n for n in notes)
    assert io.recut_voided_segments(review, current) == {2, 3}                       # both halves are asked
    assert any(r["segment_num"] == 2 for r in review["segments"])                    # and the answer is still on record in the file


def test_without_the_flag_such_an_answer_is_asked_again_too():
    old, new = [0, 100, 300], [0, 100, 200, 300]
    doc, review = _recut(old, new, by_frames=False)
    review["segments"] = [_answer(2, old)]
    assert io.recut_voided_segments(review, io.segments_from_segmentation(doc)) == {2, 3}   # one rule for every re-cut: kept and asked, never dropped


# ---------------------------------------------------------------- the re-segmentation queue's case: the old cuts were wrong, the numbers shift
# A reviewer escalated the video for bad segmentation after answering some pellets: the old cuts had an extra cut early on, so every later pellet carried a number
# one too high. The new cuts drop it: each answer goes to the pellet whose new stretch holds its frames, whatever number it was given under.

SHIFT_OLD = [0, 20, 100, 200, 300, 400]        # an extra cut at 20: old pellet 2 is 20-99, old 3 is 100-199 ...
SHIFT_NEW = [0, 104, 203, 300, 400]            # the new cuts: new pellet 2 is 104-202 (old 3, moved a few frames), new 3 is 203-299 (old 4) ...


def _touched(num, cuts, reach):
    rec = _answer(num, cuts)
    rec["human"] = {"outcome": "retrieved", "causal_reach": {"start": reach[0], "end": reach[1]}}
    return rec


def test_answers_survive_and_follow_their_frames_when_the_numbers_shift():
    doc, review = _recut(SHIFT_OLD, SHIFT_NEW, by_frames=True)
    review["segments"] = [_answer(3, SHIFT_OLD), _touched(4, SHIFT_OLD, (240, 255))]
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert sorted(mapping) == [2, 3]
    assert mapping[2]["segment_num"] == 3 and mapping[2]["human"]["outcome"] == "untouched"        # old 3 (100-199) is new 2
    assert mapping[3]["segment_num"] == 4 and mapping[3]["human"]["causal_reach"]["start"] == 240   # old 4's reach 240-255 lies in new 3 (203-299)
    assert io.recut_voided_segments(review, current) == set()
    fates = io.recut_answer_fates(review, current)
    assert len(fates["attached"]) == 2 and fates["kept"] == []                                     # nothing lost, nothing asked


def test_two_answers_that_land_on_one_new_pellet_both_stay_on_record_and_that_pellet_is_asked():
    old, new = [0, 100, 200, 300], [0, 100, 300]                 # new pellet 2 (100-299) holds old 2 and old 3
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_answer(2, old), _touched(3, old, (250, 260))]
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert 2 not in mapping                                      # neither answer is applied to the merged stretch
    assert io.recut_voided_segments(review, current) == {2}      # a person is asked
    fates = io.recut_answer_fates(review, current)
    assert len(fates["kept"]) == 2                               # and both answers are still on record


def test_an_answer_whose_reach_now_lies_in_another_stretch_is_kept_and_its_pellet_asked():
    old, new = [0, 100, 200, 300], [0, 100, 180, 300]            # new cut at 180 lands before the reach the person named (185-195)
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_touched(2, old, (185, 195))]
    current = io.segments_from_segmentation(doc)
    mapping, _ = io.index_review_by_segment(review, current)
    assert mapping == {}
    assert io.recut_voided_segments(review, current) == {2, 3}   # its pellet, and the one now holding the reach
    assert len(io.recut_answer_fates(review, current)["kept"]) == 1


def test_the_person_asked_again_sees_the_earlier_answer_in_words():
    old, new = [0, 100, 200, 300], [0, 100, 300]
    doc, review = _recut(old, new, by_frames=True)
    rec = _touched(3, old, (250, 260))
    rec["notes"] = "paw pulled it in"
    review["segments"] = [_answer(2, old), rec]
    current = io.segments_from_segmentation(doc)
    _restored, unmatched, _ = io.restore_review_for_segments(review, current)
    words = io.earlier_answers_on((100, 299), unmatched, doc)
    assert len(words) == 2
    assert any("frames 200-299" in w and "retrieved" in w and "causal reach frames 250-260" in w and 'note: "paw pulled it in"' in w for w in words)
    assert any("frames 100-199" in w and "untouched" in w for w in words)
    assert io.earlier_answers_on((0, 99), unmatched, doc) == []                       # only on the pellet its frames touch
    doc_plain, _ = _recut(old, new, by_frames=False)
    assert len(io.earlier_answers_on((100, 299), unmatched, doc_plain)) == 2          # after any re-cut the window shows them
    assert io.earlier_answers_on((100, 299), unmatched, {"boundaries": new}) == []    # no re-cut on file: nothing to show


def test_the_triage_banner_shows_the_earlier_answer_on_the_open_pellet(tmp_path):
    from types import SimpleNamespace
    from mousereach.review.causal_review_widget import CausalReviewWidget
    from test_resegmentation_banner_shows_every_reason import _Banner
    old, new = [0, 100, 200, 300], [0, 100, 300]
    doc, review = _recut(old, new, by_frames=True)
    review["segments"] = [_touched(3, old, (250, 260))]
    current = io.segments_from_segmentation(doc)
    _restored, unmatched, _ = io.restore_review_for_segments(review, current)
    segs = [{"segment_num": 1, "start_frame": 0, "end_frame": 99},
            {"segment_num": 2, "start_frame": 100, "end_frame": 299, "flag_reason": "answered_before_recut"}]
    banner = _Banner()
    me = SimpleNamespace(_video_stem=VID, _segment_list=segs, _current_seg_idx=1, _triaged_indices=[1], _outcomes_data={}, _bundle_dir=tmp_path,
                         _unmatched_answers=unmatched, _segments_data=doc, _TRIAGE_KIND_WORDS=CausalReviewWidget._TRIAGE_KIND_WORDS,
                         _segment_triage=lambda seg: ("outcome_uncertain", None))
    CausalReviewWidget._update_triage_banner(me, banner)
    assert banner.visible is True
    assert "Open:" in banner.text and "Earlier answer (frames 200-299" in banner.text and "causal reach frames 250-260" in banner.text



"""After a person-started re-cut an earlier answer is attached to a new stretch ONLY when that stretch is essentially the same presentation.

The rule (causal_review_io.recut_verdict, RECUT_FRAMES): the answer's frames -- its segment span as answered and, where it names a causal reach, those frames --
lie inside ONE new stretch, and that stretch holds no other answered presentation and no other old presentation (no merge). In every other case (merge, split,
the named reach outside the new stretch, a cut that moved across the answer's frames) the answer is NOT applied: it stays on record as a previous answer and its
pellet is asked again. Nothing is dropped without being counted: causal_review_io.recut_answer_fates puts every earlier answer in 'attached' or in 'kept'.

Built with invented cuts and the re-cut record the segmenter writes (segmenter_recut_record); no file is read or written.
"""
import mousereach.review.causal_review_io as io

BEFORE = "2020-03-01T09:00:00"
NOW = "2020-04-01T09:00:00"


def _answer(num, cuts, outcome="retrieved", reach=None):
    a, b = io.pellet_span(cuts, num - 1)
    human = {"outcome": outcome, "causal_reach": reach}
    if reach:
        human["causal_reach_bounds"] = {"start": reach["start"], "end": reach["end"]}
    return {"segment_num": num, "pellet_num": num, "segment_span": {"start": a, "end": b}, "reviewer": "reviewer_a", "reviewed_at": BEFORE,
            "human": human, "answers": {}}


def _recut(old, new, answers):
    doc = {"boundaries": list(new)}
    doc.update(io.segmenter_recut_record(list(new), {"boundaries": list(old)}, NOW, answers_by_frames=True))
    review = {"video_stem": "x", "reviewed_at": BEFORE, "segments": list(answers)}
    return review, io.segments_from_segmentation(doc)


def _applied(review, current):
    mapping, _ = io.index_review_by_segment(review, current)
    return {k: (v["segment_num"], v["human"]["outcome"]) for k, v in mapping.items()}


# ---------------------------------------------------------------- a merge: neither answer is applied

def test_two_presentations_merged_into_one_stretch_apply_neither_answer_whatever_the_file_order():
    old, new = [0, 100, 200, 300], [0, 100, 300]
    for order in ((2, 3), (3, 2)):
        review, cur = _recut(old, new, [_answer(n, old, "retrieved" if n == 2 else "displaced_sa") for n in order])
        assert _applied(review, cur) == {}                              # not the first one, not the last one, not the one with more overlap
        assert io.recut_voided_segments(review, cur) == {2}             # the merged pellet is asked again
        fates = io.recut_answer_fates(review, cur)
        assert len(fates["attached"]) == 0 and len(fates["kept"]) == 2  # both stay on record


def test_an_answer_whose_stretch_swallowed_an_unanswered_old_presentation_is_not_applied():
    old, new = [0, 100, 200, 300], [0, 100, 300]
    review, cur = _recut(old, new, [_answer(2, old)])                   # presentation 3 had no answer, but it is in the new stretch too
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}


# ---------------------------------------------------------------- a split

def test_a_stretch_split_in_two_applies_the_answer_to_neither_half_and_asks_both():
    old, new = [0, 200, 300], [0, 100, 200, 300]
    review, cur = _recut(old, new, [_answer(1, old), _answer(2, old)])
    assert _applied(review, cur) == {3: (2, "retrieved")}               # old presentation 2 is new 3 exactly: unchanged frames
    assert io.recut_voided_segments(review, cur) == {1, 2}
    fates = io.recut_answer_fates(review, cur)
    assert len(fates["attached"]) == 1 and len(fates["kept"]) == 1


# ---------------------------------------------------------------- a cut that moved

def test_a_cut_moved_later_leaves_the_answers_frames_across_two_stretches_so_that_answer_is_asked_again():
    old, new = [0, 100, 200, 300], [0, 103, 203, 300]
    review, cur = _recut(old, new, [_answer(n, old) for n in (1, 2, 3)])
    # presentation 1 (0-99) lies inside new 0-102; 2 (100-199) and 3 (200-299) each start before their new stretch does
    assert _applied(review, cur) == {1: (1, "retrieved")}
    assert io.recut_voided_segments(review, cur) == {2, 3}


def test_a_cut_moved_earlier_grows_one_stretch_over_its_old_frames_and_shrinks_the_other():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    review, cur = _recut(old, new, [_answer(2, old), _answer(3, old)])
    # old 3 (200-299) lies inside new 3 (190-299); old 2 (100-199) runs 10 frames into new 3: it is not the same presentation
    assert _applied(review, cur) == {3: (3, "retrieved")}
    assert io.recut_voided_segments(review, cur) == {2}


def test_the_probe_a_causal_reach_that_the_new_cut_moved_into_the_next_stretch_is_not_applied_to_the_old_one():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    reach = {"start": 192, "end": 198, "reach_id": 5}                   # was inside presentation 2, is now inside new stretch 3
    review, cur = _recut(old, new, [_answer(2, old, "retrieved", reach)])
    assert _applied(review, cur) == {}
    assert io.reach_outside_answers(review, cur) == {}                  # it is not "outside": it is simply another stretch now
    assert io.recut_voided_segments(review, cur) == {2}
    assert len(io.recut_answer_fates(review, cur)["kept"]) == 1


def test_a_named_reach_outside_the_new_stretch_is_not_applied_even_when_the_span_lies_inside():
    old, new = [0, 100, 200, 300], [0, 100, 250, 300]
    reach = {"start": 260, "end": 270, "reach_id": 7}                   # recorded with the answer for frames 100-199; the new stretch is 100-249
    rec = _answer(2, old, "retrieved", reach)
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}


def test_an_ignore_window_the_person_marked_that_the_new_stretch_does_not_hold_keeps_the_answer_from_being_applied():
    old, new = [0, 100, 200, 300], [0, 100, 250, 300]                   # the new stretch is 100-249 and holds the answer's span 100-199
    rec = _answer(2, old, "untouched")
    rec["answers"] = {"abnormal_ranges": [{"start_frame": 150, "end_frame": 260}]}      # the window the review tool saves; it runs past the new stretch
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}
    rec["answers"] = {"abnormal_ranges": [{"start_frame": 150, "end_frame": 180}]}      # inside: the answer follows
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {2: (2, "untouched")}


def test_a_typed_reach_in_the_shape_the_review_tool_saves_is_judged_by_its_frames():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    typed = {"start": 250, "end": 258, "reach_id": None, "typed": [250, 258]}       # a reach the detector missed, typed by the person; new stretch 3 is 190-299
    review, cur = _recut(old, new, [_answer(3, old, "retrieved", typed)])
    assert _applied(review, cur) == {3: (3, "retrieved")}
    moved = [0, 100, 255, 300]                                                      # a cut now falls through the typed reach: its frames are in two stretches
    review, cur = _recut(old, moved, [_answer(3, old, "retrieved", typed)])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}      # the pellet its frames mostly fall in now


def test_an_answer_whose_frames_lie_inside_a_grown_stretch_follows_it_with_its_reach():
    old, new = [0, 100, 200, 300], [0, 100, 210, 300]
    reach = {"start": 150, "end": 160, "reach_id": 3}
    review, cur = _recut(old, new, [_answer(2, old, "retrieved", reach)])   # new 100-209 holds old 100-199 and nothing else whole
    assert _applied(review, cur) == {2: (2, "retrieved")} and not io.recut_voided_segments(review, cur)


def test_unchanged_cuts_keep_every_answer():
    old = [0, 100, 200, 300]
    review, cur = _recut(old, [0, 100, 200, 300, 400], [_answer(n, old) for n in (1, 2, 3)])
    assert sorted(_applied(review, cur)) == [1, 2, 3] and not io.recut_voided_segments(review, cur)


# ---------------------------------------------------------------- nothing is dropped without being counted

def test_every_earlier_answer_ends_attached_or_kept_and_every_kept_pellet_is_asked_again():
    old, new = [0, 100, 200, 300, 400, 500], [0, 100, 300, 350, 400, 500]
    # old 1 stays; old 2+3 merge; old 4 (300-399) is split by the new cut at 350; old 5 (400-499) stays
    answers = [_answer(n, old, "untouched") for n in (1, 2, 3, 4, 5)]
    review, cur = _recut(old, new, answers)
    fates = io.recut_answer_fates(review, cur)
    assert len(fates["attached"]) + len(fates["kept"]) == len(answers)
    assert {r["segment_num"] for r in fates["attached"]} == {1, 5}
    assert {r["segment_num"] for r in fates["kept"]} == {2, 3, 4}
    asked = io.recut_voided_segments(review, cur)
    assert asked == {2, 3, 4}                                           # the merged pellet and both halves of the split one
    assert all(r in review["segments"] for r in fates["kept"])          # still in the file: nothing was removed from the record


def test_an_answer_given_after_the_recut_stands_and_the_earlier_one_for_the_same_stretch_is_kept_aside():
    old, new = [0, 100, 200, 300], [0, 100, 300]
    fresh = _answer(2, new)                                             # the person answered the merged stretch 100-299 on the new cuts
    fresh["reviewed_at"] = "2020-05-01T09:00:00"
    review, cur = _recut(old, new, [_answer(2, old, "displaced_sa"), fresh])
    assert _applied(review, cur) == {2: (2, "retrieved")}
    fates = io.recut_answer_fates(review, cur)
    assert len(fates["attached"]) == 1 and len(fates["kept"]) == 1
    assert io.recut_voided_segments(review, cur) == set()               # the stretch is answered: nothing to ask

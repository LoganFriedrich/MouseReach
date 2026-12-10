"""After a person-started re-cut an earlier answer is attached to a new stretch ONLY when that stretch is essentially the same presentation.

The rule (causal_review_io.recut_verdict, RECUT_FRAMES; _same_presentation_stretch): the old stretch the answer was given on and the new stretch share more than
half of each other (one to one), no other old stretch overlaps the new one by more than a small edge and no other new stretch overlaps the old one by more than it
(no merge, no split), and every frame the answer names (causal reach, interaction frame, ignore window) lies inside the new stretch; an answer naming no frames needs
the first two alone. In every other case the answer is NOT applied: it stays on record as a previous answer and its pellet is asked again. Nothing is dropped without
being counted: causal_review_io.recut_answer_fates puts every earlier answer in 'attached' or in 'kept'.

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

def test_a_cut_moved_a_few_frames_keeps_every_answer_with_its_pellet():
    old, new = [0, 100, 200, 300], [0, 103, 203, 300]
    review, cur = _recut(old, new, [_answer(n, old) for n in (1, 2, 3)])
    assert _applied(review, cur) == {1: (1, "retrieved"), 2: (2, "retrieved"), 3: (3, "retrieved")}
    assert io.recut_voided_segments(review, cur) == set()


def test_the_reviewers_case_twenty_pellets_every_cut_moved_three_frames_either_way_all_twenty_attach():
    old = [100 + 100 * k for k in range(21)]
    for shift in (3, -3):
        new = [c + shift for c in old]
        answers = []
        for n in range(1, 21):
            a, b = io.pellet_span(old, n - 1)
            answers.append(_answer(n, old, "retrieved", {"start": a + 20, "end": a + 30, "reach_id": 1}))     # a reach well inside its stretch
        review, cur = _recut(old, new, answers)
        assert sorted(_applied(review, cur)) == list(range(1, 21))
        fates = io.recut_answer_fates(review, cur)
        assert len(fates["attached"]) == 20 and len(fates["kept"]) == 0
        assert io.recut_voided_segments(review, cur) == set()


def test_the_small_edge_is_a_share_of_the_stretch_just_inside_it_the_answer_follows_just_outside_it_does_not():
    assert io.SAME_PRESENTATION_EDGE == 0.10
    old = [0, 1000, 2000, 3000]
    # cut 2 moved earlier by 100 frames: new stretch 3 is 1900-2999 and takes 100 frames of old pellet 2 (a tenth of old 2's 1000)
    review, cur = _recut(old, [0, 1000, 1900, 3000], [_answer(n, old) for n in (2, 3)])
    assert sorted(_applied(review, cur)) == [2, 3]
    review, cur = _recut(old, [0, 1000, 1899, 3000], [_answer(2, old)])                          # one frame more than a tenth of old 2 is in the next stretch
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}


def test_a_cut_moved_far_runs_through_the_next_presentation_so_both_are_asked_again():
    old, new = [0, 100, 200, 300], [0, 100, 180, 300]
    review, cur = _recut(old, new, [_answer(2, old), _answer(3, old)])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2, 3}


def test_a_split_that_leaves_the_larger_part_with_the_old_stretch_is_still_a_split():
    # a new cut 30 percent into old stretch 2: the larger part holds more than half of the old stretch, but the smaller part is a real share of it
    old, new = [0, 1000, 2000, 3000], [0, 1000, 1300, 2000, 3000]
    review, cur = _recut(old, new, [_answer(n, old) for n in (1, 2, 3)])
    assert sorted(_applied(review, cur)) == [1, 4]                                  # old 1 is new 1, old 3 is new 4; old 2 is split 30/70 and is not applied to either part
    assert io.recut_voided_segments(review, cur) == {3}                             # asked again: the pellet its frames mostly fall in (the 700-frame part)


def test_the_probe_a_causal_reach_that_the_new_cut_moved_into_the_next_stretch_is_not_applied_to_the_old_one():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    reach = {"start": 192, "end": 198, "reach_id": 5}                   # was inside presentation 2, is now inside new stretch 3
    review, cur = _recut(old, new, [_answer(2, old, "retrieved", reach)])
    assert _applied(review, cur) == {}
    assert io.reach_outside_answers(review, cur) == {}                  # it is not "outside": it is simply another stretch now
    assert io.recut_voided_segments(review, cur) == {2, 3}             # its pellet, and the one holding the reach
    assert len(io.recut_answer_fates(review, cur)["kept"]) == 1


def test_an_answer_naming_no_frames_follows_the_stretch_on_the_one_to_one_rule_alone():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    review, cur = _recut(old, new, [_answer(2, old, "untouched")])
    assert _applied(review, cur) == {2: (2, "untouched")}               # the same presentation: ten frames of 100 is the small edge
    review, cur = _recut(old, [0, 100, 150, 300], [_answer(2, old, "untouched")])
    assert _applied(review, cur) == {}                                  # half of it is another stretch now


def test_an_interaction_frame_the_new_stretch_does_not_hold_keeps_the_answer_from_being_applied():
    old, new = [0, 1000, 2000, 3000], [0, 1000, 1980, 3000]
    rec = _answer(2, old, "retrieved")
    rec["algo"] = {"interaction_frame": 1990}                           # the frame the person saw the pellet go: now in the next stretch
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2, 3}   # the one holding the frame is asked too
    rec["algo"] = {"interaction_frame": 1500}
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {2: (2, "retrieved")}


def test_a_named_reach_outside_the_new_stretch_is_not_applied_even_when_the_span_lies_inside():
    old, new = [0, 1000, 2000, 3000], [0, 1000, 1950, 3000]
    reach = {"start": 1960, "end": 1970, "reach_id": 7}                 # recorded with the answer for frames 1000-1999; the new stretch is 1000-1949
    rec = _answer(2, old, "retrieved", reach)
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2, 3}   # the reach's pellet is asked too


def test_an_ignore_window_the_person_marked_that_the_new_stretch_does_not_hold_keeps_the_answer_from_being_applied():
    old, new = [0, 1000, 2000, 3000], [0, 1000, 1950, 3000]             # the new stretch is 1000-1949: the answer's span 1000-1999 loses 50 frames of its end
    rec = _answer(2, old, "untouched")
    rec["answers"] = {"abnormal_ranges": [{"start_frame": 1500, "end_frame": 1990}]}   # the window the review tool saves; it runs past the new stretch
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2, 3}   # both pellets the window touches
    rec["answers"] = {"abnormal_ranges": [{"start_frame": 1500, "end_frame": 1800}]}   # inside: the answer follows
    review, cur = _recut(old, new, [rec])
    assert _applied(review, cur) == {2: (2, "untouched")}


def test_a_typed_reach_in_the_shape_the_review_tool_saves_is_judged_by_its_frames():
    old, new = [0, 100, 200, 300], [0, 100, 190, 300]
    typed = {"start": 250, "end": 258, "reach_id": None, "typed": [250, 258]}       # a reach the detector missed, typed by the person; new stretch 3 is 190-299
    review, cur = _recut(old, new, [_answer(3, old, "retrieved", typed)])
    assert _applied(review, cur) == {3: (3, "retrieved")}
    moved = [0, 100, 255, 300]                                                      # a cut now falls through the typed reach: its frames are in two stretches
    review, cur = _recut(old, moved, [_answer(3, old, "retrieved", typed)])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2, 3}   # the pellet its frames mostly fall in now, and the one holding the rest of the typed reach


def test_an_answer_whose_frames_lie_inside_a_grown_stretch_follows_it_with_its_reach():
    old, new = [0, 100, 200, 300], [0, 100, 210, 300]
    reach = {"start": 150, "end": 160, "reach_id": 3}
    review, cur = _recut(old, new, [_answer(2, old, "retrieved", reach)])   # new 100-209 holds old 100-199 and ten frames of the next: a small edge
    assert _applied(review, cur) == {2: (2, "retrieved")} and not io.recut_voided_segments(review, cur)
    grown_far = [0, 100, 260, 300]                                           # sixty frames of old 3 are in it now: another presentation took part of the stretch
    review, cur = _recut(old, grown_far, [_answer(2, old, "retrieved", reach)])
    assert _applied(review, cur) == {} and io.recut_voided_segments(review, cur) == {2}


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


# ---------------------------------------------------------------- A -> B -> A: an answer set aside earlier is considered again against the cuts as they are now

def _second_recut(first_doc, new, now="2020-05-01T09:00:00"):
    doc = {"boundaries": list(new)}
    doc.update(io.segmenter_recut_record(list(new), first_doc, now, answers_by_frames=True))
    return doc


def test_an_answer_set_aside_by_one_recut_attaches_again_when_the_next_one_brings_its_stretch_back():
    a, b = [0, 1000, 2000, 3000, 4000], [0, 1500, 2000, 3000, 4000]       # B moved the first cut a long way: pellets 1 and 2 cannot follow
    answers = [_answer(n, a) for n in (1, 2, 3)]
    first = {"boundaries": list(b)}
    first.update(io.segmenter_recut_record(list(b), {"boundaries": list(a)}, NOW, answers_by_frames=True))
    review = {"video_stem": "x", "reviewed_at": BEFORE, "segments": answers}
    cur_b = io.segments_from_segmentation(first)
    assert sorted(_applied(review, cur_b)) == [3]                          # 3 follows; 1 and 2 are kept
    restored, aside, _ = io.restore_review_for_segments(review, cur_b)
    assert sorted(restored) == [3] and len(aside) == 2
    saved = {"video_stem": "x", "reviewed_at": BEFORE, "segments": list(restored.values()), "unmatched_answers": aside}
    # the next re-run cuts as A again: the answers set aside stand on the stretches they were given on
    second = _second_recut(first, a)
    cur_a = io.segments_from_segmentation(second)
    assert sorted(_applied(saved, cur_a)) == [1, 2, 3]
    assert io.recut_voided_segments(saved, cur_a) == set()
    fates = io.recut_answer_fates(saved, cur_a)
    assert len(fates["attached"]) == 3 and fates["kept"] == []
    again, aside_again, _ = io.restore_review_for_segments(saved, cur_a)
    assert sorted(again) == [1, 2, 3] and aside_again == []                 # an attached answer is not kept aside a second time


def test_an_answer_set_aside_that_does_not_fit_the_new_cuts_stays_aside_and_its_pellet_is_asked():
    a, b = [0, 1000, 2000, 3000, 4000], [0, 1500, 2000, 3000, 4000]
    first = {"boundaries": list(b)}
    first.update(io.segmenter_recut_record(list(b), {"boundaries": list(a)}, NOW, answers_by_frames=True))
    review = {"video_stem": "x", "reviewed_at": BEFORE, "segments": [_answer(n, a) for n in (1, 2)]}
    cur_b = io.segments_from_segmentation(first)
    restored, aside, _ = io.restore_review_for_segments(review, cur_b)
    saved = {"video_stem": "x", "reviewed_at": BEFORE, "segments": [], "unmatched_answers": aside}
    c = [0, 1200, 2000, 3000, 4000]                                          # a third cut that fits neither
    cur_c = io.segments_from_segmentation(_second_recut(first, c))
    assert _applied(saved, cur_c) == {}
    assert io.recut_voided_segments(saved, cur_c) == {1, 2}
    fates = io.recut_answer_fates(saved, cur_c)
    assert len(fates["attached"]) == 0 and len(fates["kept"]) == 2


def test_a_newer_answer_for_the_same_pellet_wins_over_one_set_aside_earlier():
    a = [0, 1000, 2000, 3000]
    old_aside = _answer(1, a, "displaced_sa")
    newer = _answer(1, a, "retrieved")
    newer["reviewed_at"] = "2020-05-02T09:00:00"
    first = {"boundaries": list(a)}
    first.update(io.segmenter_recut_record(list(a), {"boundaries": [0, 1100, 2000, 3000]}, NOW, answers_by_frames=True))
    cur = io.segments_from_segmentation(first)
    review = {"video_stem": "x", "reviewed_at": BEFORE, "segments": [newer], "unmatched_answers": [old_aside]}
    mapping, _ = io.index_review_by_segment(review, cur)
    assert mapping[1]["human"]["outcome"] == "retrieved"
    fates = io.recut_answer_fates(review, cur)
    assert len(fates["attached"]) + len(fates["kept"]) == 2                  # both are counted

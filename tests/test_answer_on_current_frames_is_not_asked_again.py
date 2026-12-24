"""A pellet a person answered on exactly its current frames is not asked again
because an older answer saying the same is kept aside in the review file.

WHY: a re-cut that moves a cut by a few frames sets the answer given on the old
stretch aside. A person then answers the pellet on its new frames, and a later
save of the cuts (same frames) makes that answer "given before the re-cut" too.
The gate took the aside answer for "another earlier answer on this pellet"
unless its frames were identical, so the pellet was asked although a person had
answered exactly these frames, and the video waited in triage for nothing.

An aside answer that says something else, an applied answer on frames that are
not the pellet's own, and an aside answer no pellet has an answer for are still
asked: test_recut_asked_again_is_open_everywhere and the tests here.

Invented ids and frames; the shape is the one review files take after two
re-cuts.
"""
from mousereach.review import causal_review_io as io

FIRST_ANSWER, SECOND_ANSWER, CUTS_SAVED = (
    "2099-01-01T09:00:00", "2099-01-02T09:00:00", "2099-01-03T09:00:00")
# Current cuts, saved by a person at CUTS_SAVED over cuts a few frames off.
CUTS = [100, 2000, 3900, 5800, 7700]
REPLACED = [97, 1998, 3900, 5800, 7700]


def _current():
    doc = {"boundaries": CUTS, "boundary_source": "human",
           "corrected_at": CUTS_SAVED, "algo_boundaries": REPLACED}
    return io.current_pellets(doc)


def _rec(num, span, when, outcome="untouched", reach=None, reviewer="reviewer-a"):
    return {"segment_num": num, "pellet_num": num, "reviewer": reviewer,
            "reviewed_at": when, "segment_span": {"start": span[0], "end": span[1]},
            "human": {"outcome": outcome,
                      "causal_reach": None if reach is None else
                      {"start": reach[0], "end": reach[1], "reach_id": 1}},
            "answers": {}, "notes": ""}


def _review(segments, aside):
    return {"type": "causal_review", "video_stem": "20990101_ABC9901_P1",
            "reviewer": "reviewer-a", "reviewed_at": SECOND_ANSWER,
            "segments": segments, "unmatched_answers": aside}


def _asked(review):
    return io.recut_voided_segments(review, _current(), human_segmentation=True)


def _answered(review):
    return io.answered_segments(review, _current(), human_segmentation=True)


def test_own_older_copy_on_shifted_frames_does_not_ask_the_pellet_again():
    review = _review(
        [_rec(1, (100, 1999), SECOND_ANSWER, "displaced_sa", (150, 160))],
        [_rec(1, (97, 1997), FIRST_ANSWER, "displaced_sa", (150, 160))])
    assert _answered(review) == {1}
    assert _asked(review) == set()


def test_an_untouched_answer_and_its_older_copy_do_not_ask_the_pellet_again():
    review = _review([_rec(1, (100, 1999), SECOND_ANSWER)],
                     [_rec(1, (97, 1997), FIRST_ANSWER)])
    assert _answered(review) == {1}
    assert _asked(review) == set()


def test_the_same_call_from_another_reviewer_does_not_ask_the_pellet_again():
    # The applied answer is a person's, on exactly the pellet's frames, and the
    # older answer kept aside agrees with it: nothing is left to put to anyone.
    review = _review([_rec(1, (100, 1999), SECOND_ANSWER, reviewer="reviewer-b")],
                     [_rec(1, (98, 1999), FIRST_ANSWER, reviewer="reviewer-a")])
    assert _answered(review) == {1}
    assert _asked(review) == set()


def test_an_older_answer_on_a_stretch_since_split_agreeing_with_the_half_answered_since():
    # One old stretch is now pellets 3 and 4; pellet 4 was answered on its own
    # frames since, with the same call. Pellet 4 holds most of the old stretch.
    review = _review([_rec(4, (5800, 7699), SECOND_ANSWER)],
                     [_rec(3, (3902, 7699), FIRST_ANSWER)])
    assert _asked(review) == set()


def test_an_older_answer_that_says_something_else_still_asks_the_pellet():
    review = _review(
        [_rec(1, (100, 1999), SECOND_ANSWER, "displaced_sa", (150, 160))],
        [_rec(1, (97, 1997), FIRST_ANSWER, "retrieved", (150, 160))])
    assert _asked(review) == {1}
    assert _answered(review) == set()          # neither is applied


def test_an_applied_answer_on_other_frames_than_the_pellets_still_asks_it():
    # The applied answer was placed by the same-presentation rule (its frames
    # are a pellet of the replaced cuts, not the current pellet's own), and an
    # answer on still older cuts is aside: a person sees both.
    review = _review([_rec(1, (97, 1997), SECOND_ANSWER)],
                     [_rec(1, (90, 1990), FIRST_ANSWER)])
    assert _answered(review) == {1}
    assert _asked(review) == {1}


def test_an_older_answer_on_a_stretch_since_split_with_no_answer_since_is_asked():
    # Nobody answered either half on the new cuts: the answer cannot be placed
    # and its pellet is asked with it shown.
    review = _review([], [_rec(3, (3900, 7699), FIRST_ANSWER)])
    assert _answered(review) == set()
    assert _asked(review) == {3, 4}

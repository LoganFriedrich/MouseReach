"""An answer saved without a time of its own takes its review copy's time.

Records saved before records carried their own "reviewed_at" have only the
file's. newest_statements matched each copy's answers as a bare
{"segments": [...]}, so those answers had no time at all, counted as given
before the latest re-cut -- although the file says they were given AFTER it.
The rule: answers given after a re-cut stand as they are; answers given before
it follow their frames (placed on the same-presentation pellet, or that pellet
is asked again with the answer shown).
"""
import mousereach.review.causal_review_io as cio

# A person re-cut the video on day 1 (old cuts -> new cuts, every pellet moved).
OLD = [100, 1100, 2100, 3100]
NEW = [150, 1150, 2150, 3150]
SEG_DOC = {"boundaries": NEW, "boundary_source": "human",
           "corrected_at": "2099-01-01T12:00:00", "algo_boundaries": OLD}


def _answer(sn, start, end, reach):
    return {"segment_num": sn, "segment_span": {"start": start, "end": end},
            "human": {"outcome": "retrieved", "causal_reach": {"start": reach, "end": reach + 10}},
            "answers": {"triage_kind": "outcome_uncertain", "outcome_pick": "retrieved"}}


def _copy(reviewed_at):
    # No per-record time: only the file's.
    return {"type": "causal_review", "reviewer": "someone", "reviewed_at": reviewed_at,
            "segments": [_answer(1, 150, 1149, 400), _answer(2, 1150, 2149, 1500)]}


def test_answers_given_after_the_recut_stand_when_only_the_file_has_a_time():
    current = cio.segments_from_segmentation(SEG_DOC)
    chosen, unmatched, notes = cio.newest_statements([_copy("2099-02-01T09:00:00")], current, True)
    assert sorted(chosen) == [1, 2], notes
    assert unmatched == []
    # The chosen record carries the time it was given, for every later reader.
    assert chosen[1]["reviewed_at"] == "2099-02-01T09:00:00"


def test_merged_review_keeps_them_too():
    current = cio.segments_from_segmentation(SEG_DOC)
    doc, _ = cio.merge_review_copies([_copy("2099-02-01T09:00:00")], current, True)
    assert [r["segment_num"] for r in doc["segments"]] == [1, 2]


def test_an_answer_given_before_the_recut_is_placed_on_its_pellet_by_its_frames_or_asked():
    # Every re-cut carries answers by frame: an answer given before it lands on
    # the same-presentation pellet whose frames contain it; otherwise that
    # pellet is asked again with the answer shown. It is never dropped, and
    # never put on a pellet whose frames do not contain it.
    # Here each answer's frames are the same presentation on the new cuts
    # (pellets moved by 50 frames), so each is placed and none is asked.
    current = cio.segments_from_segmentation(SEG_DOC)
    copy = _copy("2098-12-01T09:00:00")
    chosen, _, notes = cio.newest_statements([copy], current, True)
    assert sorted(chosen) == [1, 2], notes
    spans = {s["segment_num"]: s for s in current}
    for sn, reach in ((1, 400), (2, 1500)):
        assert spans[sn]["start_frame"] <= reach <= spans[sn]["end_frame"]
        assert chosen[sn]["human"]["outcome"] == "retrieved"
    assert cio.recut_voided_segments(copy, current, True) == set()


def test_an_answer_given_before_the_recut_whose_frames_are_no_pellet_is_asked():
    # The same answer, but its frames straddle two new pellets: it is not
    # placed, and the pellet holding it is asked again with it shown.
    current = cio.segments_from_segmentation(SEG_DOC)
    copy = {"type": "causal_review", "reviewer": "someone",
            "reviewed_at": "2098-12-01T09:00:00",
            "segments": [_answer(1, 600, 1700, 700)]}
    chosen, _, notes = cio.newest_statements([copy], current, True)
    assert chosen == {}, chosen
    assert any("asked again" in n for n in notes), notes
    # Frames 600-1700 lie mostly in new pellet 2 (1150-2149) and its causal
    # reach (700-710) in pellet 1 (150-1149): both are asked.
    assert cio.recut_voided_segments(copy, current, True) == {1, 2}

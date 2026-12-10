"""After any re-cut an earlier answer is placed by its frames only when it is
certainly the same presentation, every pellet it names is asked when it is
not, and filed videos do not change with the rule.

  D2  an answer given on cuts the re-cut did not replace (two re-cuts ago):
      the old presentations around it are unknown, so it is never applied on
      a guess -- kept, and its pellet asked;
  D1  an answer not placed: the pellet holding its causal reach is asked too,
      not only the one holding most of its frames;
  F   filed videos: the version scan and a kinematics-only re-run decide
      re-cuts by the rule the video was filed by, so an answer that rule
      voided neither marks a filed video nor changes its results; an answer
      that rule applied and the features file lacks still marks it.

Built under tmp_path with invented ids; no real folder, database or
configuration.
"""
import json

import pytest

import mousereach.review.causal_review_io as cio
from test_human_answers_always_applied import (VID, FeatureExtractor, _DB, _features,
                                               _manifest_saying_the_review_was_applied,
                                               _video_files, lab)  # noqa: F401 (fixture)

@pytest.fixture(autouse=True)
def _no_last_good_note(monkeypatch):
    """The version scan keeps a note of the last good versions file in the
    machine's processing root; not from a test."""
    import mousereach.pipeline.versions as versions
    monkeypatch.setattr(versions, "_last_good_file", lambda: None)


BEFORE = "2099-01-01T09:00:00"            # every answer below is given before the re-cut
RECUT_AT = "2099-01-05T12:00:00"


def _cuts(now, replaced):
    """A person's re-cut to ``now`` that replaced the cuts ``replaced``."""
    return cio.segments_from_segmentation({
        "boundaries": list(now), "boundary_source": "human",
        "corrected_at": RECUT_AT, "algo_boundaries": list(replaced)})


def _review(span, outcome="retrieved", reach=None, when=BEFORE):
    rec = {"segment_num": 2, "segment_span": {"start": span[0], "end": span[1]},
           "reviewed": True, "human": {"outcome": outcome},
           "answers": {"triage_kind": "outcome_uncertain", "outcome_pick": outcome}}
    if reach is not None:
        rec["human"]["causal_reach"] = {"start": reach[0], "end": reach[1]}
    return {"type": "causal_review", "reviewer": "someone", "reviewed_at": when,
            "segments": [rec]}


def _applied(doc, current):
    chosen, _, _ = cio.newest_statements([doc], current, True)
    return chosen


# ---------------------------------------------------------------------------
# D2: never applied on a guess after successive re-cuts
# ---------------------------------------------------------------------------
# Original cuts [0, 1000, 2000, 3000]: the answer is on pellet 2, frames
# 1000-1999. A first re-cut moved cut 2 to 1020; the fixer then re-cut again.

def test_an_answer_from_two_recuts_ago_is_not_applied_onto_the_next_presentation():
    current = _cuts([0, 1020, 2600, 3000], [0, 1020, 2000, 3000])
    doc = _review((1000, 1999), reach=(1500, 1510))
    # 1020-2599 holds 600 frames of the next presentation: never applied there.
    assert _applied(doc, current) == {}
    assert cio.recut_voided_segments(doc, current, True) == {2}


def test_an_untouched_answer_from_two_recuts_ago_is_not_applied_either():
    current = _cuts([0, 1020, 2400, 3000], [0, 1020, 2000, 3000])
    doc = _review((1000, 1999), outcome="untouched")
    assert _applied(doc, current) == {}
    assert cio.recut_voided_segments(doc, current, True) == {2}


def test_an_answer_on_the_cuts_the_recut_replaced_is_still_placed_by_its_frames():
    # The answer was given on the first re-cut's pellet 1020-1999; the second
    # re-cut moved its first cut by 30 frames: certainly the same presentation.
    current = _cuts([0, 1050, 2000, 3000], [0, 1020, 2000, 3000])
    doc = _review((1020, 1999), reach=(1500, 1510))
    chosen = _applied(doc, current)
    assert sorted(chosen) == [2]
    assert chosen[2]["human"]["outcome"] == "retrieved"
    assert cio.recut_voided_segments(doc, current, True) == set()


def test_an_answer_with_no_record_of_the_replaced_cuts_is_not_applied():
    current = cio.segments_from_segmentation({
        "boundaries": [0, 1020, 2000, 3000], "boundary_source": "human",
        "corrected_at": RECUT_AT})                    # no algo_boundaries recorded
    doc = _review((1000, 1999), reach=(1500, 1510))
    assert _applied(doc, current) == {}
    assert 2 in cio.recut_voided_segments(doc, current, True)


# ---------------------------------------------------------------------------
# D1: the pellet holding the causal reach is asked too
# ---------------------------------------------------------------------------

def test_the_pellet_holding_the_causal_reach_is_asked_with_the_one_holding_most_frames():
    # Old pellet 2 (1000-1999) answered retrieved by the reach at 1800-1900;
    # the re-cut split it at 1700: 1000-1699 holds most of its frames,
    # 1700-1999 holds the reach. Both are asked; neither takes it unasked.
    current = _cuts([0, 1000, 1700, 2000, 3000], [0, 1000, 2000, 3000])
    doc = _review((1000, 1999), reach=(1800, 1900))
    assert _applied(doc, current) == {}
    assert cio.recut_voided_segments(doc, current, True) == {2, 3}
    spans = {s["segment_num"]: (s["start_frame"], s["end_frame"]) for s in current}
    rec = doc["segments"][0]
    words = cio.earlier_answers_on(spans[3], [rec], {
        "boundaries": [0, 1000, 1700, 2000, 3000], "boundary_source": "human",
        "corrected_at": RECUT_AT, "algo_boundaries": [0, 1000, 2000, 3000]},
        current_spans=list(spans.values()))
    assert words and "retrieved" in words[0]


# ---------------------------------------------------------------------------
# F: filed videos do not change with the rule
# ---------------------------------------------------------------------------
# One pellet; a person re-cut its end from 190 to 200 (no ordered re-run in
# the video's history). The answer given before the re-cut is on frames 0-189:
# today's rule places it on 0-199, the rule the video was filed by voided it.

SEG_FILE = {"boundaries": [0, 200], "boundary_source": "human",
            "corrected_at": RECUT_AT, "algo_boundaries": [0, 190]}


def _filed_review(folder, span=(0, 189), when=BEFORE):
    p = folder / f"{VID}_causal_review.json"
    p.write_text(json.dumps({
        "type": "causal_review", "schema_version": "1.1", "video_stem": VID,
        "reviewer": "someone", "reviewed_at": when,
        "segments": [{"segment_num": 1, "segment_span": {"start": span[0], "end": span[1]},
                      "reviewed": True,
                      "human": {"outcome": "retrieved",
                                "causal_reach": {"start": 120, "end": 135, "reach_id": 2}},
                      "answers": {"outcome_pick": "retrieved",
                                  "causal_pick": {"start": 120, "end": 135, "reach_id": 2}}}]}),
        encoding="utf-8")
    return p


def _filed_video(lab, when=BEFORE):
    pose = _video_files(lab.filed)
    (lab.filed / f"{VID}_segments.json").write_text(json.dumps(SEG_FILE), encoding="utf-8")
    _features(lab.filed, pose)                    # filed with the algorithm's call
    return pose, _filed_review(lab.filed, when=when)


def test_an_answer_the_filed_rule_voided_does_not_mark_a_filed_video(lab, monkeypatch):
    from mousereach.kinematics.core.answers_applied import unapplied_answers
    from mousereach.watcher.reprocessor import ReprocessingScanner
    _pose, review = _filed_video(lab)
    # Today's rule places the answer (a video in a queue would get it) ...
    assert unapplied_answers(VID, lab.filed)[0].startswith("pellet 1:")
    # ... the rule the video was filed by voided it: nothing is owed.
    assert unapplied_answers(VID, lab.filed, rule="filed") == []
    _manifest_saying_the_review_was_applied(lab, review)
    st = review.stat()
    monkeypatch.setattr(cio, "review_path_index",
                        lambda stems: {VID: (review, st.st_mtime, st.st_size)})
    db = _DB(archived=[VID])
    summary = ReprocessingScanner(db, lab.nas).scan(mark_outdated=True, adopt_orphans=False)
    assert summary["answers_checked"] == 1 and summary["answers_missing"] == 0
    assert db.rows[VID]["state"] == "archived"


def test_a_truly_unapplied_answer_still_marks_a_filed_video(lab, monkeypatch):
    """The control: an answer given AFTER the re-cut, which every rule
    applies, that the filed features file lacks -- marked, as before."""
    from mousereach.kinematics.core.answers_applied import unapplied_answers
    from mousereach.watcher.reprocessor import ReprocessingScanner
    _pose, review = _filed_video(lab, when="2099-02-01T09:00:00")
    _filed_review(lab.filed, span=(0, 199), when="2099-02-01T09:00:00")
    missing = unapplied_answers(VID, lab.filed, rule="filed")
    assert len(missing) == 1 and "the person's answer is retrieved" in missing[0]
    _manifest_saying_the_review_was_applied(lab, review)
    st = review.stat()
    monkeypatch.setattr(cio, "review_path_index",
                        lambda stems: {VID: (review, st.st_mtime, st.st_size)})
    db = _DB(archived=[VID])
    summary = ReprocessingScanner(db, lab.nas).scan(mark_outdated=True, adopt_orphans=False)
    assert summary["answers_missing"] == 1
    assert db.rows[VID]["state"] == "outdated" and db.rows[VID]["reprocess_scope"] == "kinematics"


def test_a_kinematics_only_rerun_keeps_what_the_filed_rule_decided(lab):
    """A filed video re-run for kinematics only does not take up an answer the
    rule it was filed by voided: its results stay as filed."""
    pose, _review_p = _filed_video(lab)
    filed = lab.filed / f"{VID}_features.json"
    out = FeatureExtractor().extract(pose, lab.filed / f"{VID}_reaches.json",
                                     lab.filed / f"{VID}_pellet_outcomes.json",
                                     keep_filed=filed)
    assert out.to_dict()["segments"][0]["outcome"] == "displaced_sa"
    # A new run of the same video (not filed) places it by its frames.
    new = FeatureExtractor().extract(pose, lab.filed / f"{VID}_reaches.json",
                                     lab.filed / f"{VID}_pellet_outcomes.json")
    assert new.to_dict()["segments"][0]["outcome"] == "retrieved"


def test_the_filed_rule_still_follows_frames_on_a_video_with_rerun_history():
    seg = dict(SEG_FILE, answers_follow_frames_since="2099-01-04T00:00:00")
    current = cio.segments_from_segmentation(seg)
    doc = _review((0, 189), reach=(120, 135))
    doc["segments"][0]["segment_num"] = 1
    with cio.rule_filed_videos_were_filed_by():
        assert sorted(_applied(doc, current)) == [1]
    plain = cio.segments_from_segmentation(SEG_FILE)
    with cio.rule_filed_videos_were_filed_by():
        assert _applied(doc, plain) == {}
    assert sorted(_applied(doc, plain)) == [1]

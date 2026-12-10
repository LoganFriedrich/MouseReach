"""After any re-cut -- a person-started re-run from the segmentation step, the segmenter's, a person's in the fixer, on any video -- no answer, recheck or note a
person gave is lost on any later step.

Each one ends either applied to a pellet, or kept on record with its pellet asked again and the earlier answer shown in words (also when no pellet lies over
its frames any more). Four sequences that lost one before:

  D1  the trial segmenter hands the video back to the re-segmentation queue; a person sets its cuts in the segment fixer -- the person's cuts must follow the
      answers by their frames too (every re-cut does: causal_review_io.recut_of);
  D2  the new cuts end before an answered pellet -- its answer is asked on the nearest pellet and shown there;
  D3  an open "are you sure?" recheck -- the re-run command refuses the video until a person answers it; a recheck that is split anyway is carried and asked;
  D4  a note on a pellet that moved -- the next triage save keeps it (on the pellet it belongs to, or aside and asked), never drops it.

A video never re-run this way follows the same rule: its answers are placed by their frames or their pellets asked (the guard below runs every sequence
with and without a re-run in the video's history).

Built under tmp_path with invented ids. The steps are the real functions: the segmenter's re-cut record (segmenter_recut_record), the fixer's save
(hand_cuts.mark_as_hand_cuts), the review window's save (save_causal_review with restore_review_for_segments' records) and the gate's reading (merge_review_copies,
recut_voided_segments, earlier_answers_on).
"""
import json

import pytest

import mousereach.review.causal_review_io as io
from mousereach.review.hand_cuts import mark_as_hand_cuts

STEM = "20990101_ABC9931_P1"
BEFORE = "2020-03-01T09:00:00"
TRIAL_AT = "2020-04-01T09:00:00"

ORIG = [0, 100, 200, 300, 400]            # the cuts the person answered on: pellets 0-99, 100-199, 200-299, 300-399


@pytest.fixture
def durable(tmp_path, monkeypatch):
    root = tmp_path / "review_records"
    monkeypatch.setattr(io, "_default_index_dir", lambda: root)
    (root / "reviews").mkdir(parents=True)
    return root / "reviews"


def _rec(num, cuts, outcome="untouched", reach=None, note="", reviewed=True):
    a, b = io.pellet_span(cuts, num - 1)
    rec = {"segment_num": num, "pellet_num": num, "segment_span": {"start": a, "end": b}, "reviewer": "reviewer_a", "reviewed_at": BEFORE,
           "human": {"outcome": outcome, "causal_reach": ({"start": reach[0], "end": reach[1]} if reach else None)},
           "answers": {} if reviewed else {"reviewed": False}, "notes": note}
    if not reviewed:
        rec["human"] = {"outcome": "triaged", "causal_reach": None}
        rec.pop("reviewer")
        rec.pop("reviewed_at")
    return rec


def _recheck(num, cuts, outcome="retrieved", reach=(150, 160)):
    rec = _rec(num, cuts, outcome, reach)
    prev = {"human": rec["human"], "answers": {}, "reviewer": "reviewer_a", "reviewed_at": BEFORE}
    rec.pop("reviewer")
    rec.pop("reviewed_at")
    rec["answers"] = {"reviewed": False, "recheck": {"asked_at": "2020-03-05T09:00:00", "question": "sure?", "previous": prev}}
    return rec


def _trial(cuts_now, cuts_before=ORIG):
    """the segments file the trial segmenter writes on a person-started re-run (its re-cut record, answers by frames)"""
    doc = {"boundaries": list(cuts_now)}
    doc.update(io.segmenter_recut_record(list(cuts_now), {"boundaries": list(cuts_before)}, TRIAL_AT, answers_by_frames=True))
    return doc


def _fixer(seg_doc, cuts):
    """a person's cuts saved in the segment fixer over ``seg_doc`` (the fixer's own marking: the cuts it had loaded become algo_boundaries)"""
    return mark_as_hand_cuts(seg_doc, cuts, seg_doc["boundaries"], "person_b")


def _write(folder, doc):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("%s_causal_review.json" % STEM)).write_text(json.dumps(doc), encoding="utf-8")


def _read(folder):
    return json.loads((folder / ("%s_causal_review.json" % STEM)).read_text(encoding="utf-8"))


def _gate_view(copies, seg_doc):
    """what the gate and the triage window see: the merged review, the pellets asked, and per pellet the earlier answers shown in words"""
    current = io.segments_from_segmentation(seg_doc)
    human = io.cuts_taken_as_made(seg_doc)
    merged, _ = io.merge_review_copies(copies, current, human_segmentation=human)
    mapping, _ = io.index_review_by_segment(merged, current, human_segmentation=human)
    asked = io.recut_voided_segments(merged, current, human_segmentation=human)
    _restored, unmatched, _ = io.restore_review_for_segments(merged, current, human_segmentation=human)
    spans = [(s["start_frame"], s["end_frame"]) for s in current]
    shown = {s["segment_num"]: io.earlier_answers_on((s["start_frame"], s["end_frame"]), unmatched, seg_doc, current_spans=spans) for s in current}
    return {"current": current, "human": human, "merged": merged, "mapping": mapping, "asked": asked, "unmatched": unmatched, "shown": shown}


def _triage_save(bundle, seg_doc, view, reviewer="reviewer_c"):
    """the review window opens the video and saves without answering anything new: restored answers back, a placeholder on every other pellet"""
    current = view["current"]
    restored, unmatched, _ = io.restore_review_for_segments(view["merged"], current, human_segmentation=io.cuts_taken_as_made(seg_doc))
    segments = []
    for s in current:
        sn = s["segment_num"]
        if sn in restored:
            segments.append(restored[sn])
        else:
            segments.append({"segment_num": sn, "segment_span": {"start": s["start_frame"], "end": s["end_frame"]},
                             "human": {"outcome": None}, "answers": {"reviewed": False}, "notes": ""})
    io.save_causal_review(STEM, bundle, segments, {}, reviewer=reviewer, unmatched_answers=unmatched,
                          cuts_set_at=io.cuts_set_at(seg_doc), cuts_replaced=io.replaced_cuts(seg_doc))


def _fate(item, view, copies=()):
    """'applied' | 'asked' | 'LOST' for one earlier answer, recheck or note (``item``, as first saved). A note is applied when a copy holds it where it maps to
    one current pellet by the matching an answer gets (the save writes it onto that pellet's record)."""
    span = item.get("segment_span")
    note = str(item.get("notes") or "").strip()
    words = io.earlier_answer_words(dict(item, segment_span=span))
    if io.is_answered(item):
        for rec in view["mapping"].values():
            if rec.get("segment_span") == span and rec.get("human") == item.get("human"):
                return "applied"
    elif io.note_only(item):
        for doc in copies:
            for rec in io._note_records(doc):
                if rec.get("notes") == note and io._note_pellet(rec, doc, view["current"], view["human"]) is not None:
                    return "applied"
    elif io.open_recheck(item):
        for rec in view["mapping"].values():
            if rec.get("segment_span") == span and io.open_recheck(rec):
                return "applied"            # still open on its pellet: the window asks it
    on = [sn for sn in view["asked"] if any(words[:40] in w or (note and note in w) for w in view["shown"].get(sn, []))]
    return "asked" if on else "LOST"


# ---------------------------------------------------------------- D1: the person's cuts after the trial's hand-back follow the answers too

def test_d1_a_person_who_cuts_it_back_exactly_keeps_every_answer(durable, tmp_path):
    answers = [_rec(1, ORIG), _rec(2, ORIG, "retrieved", (150, 160)), _rec(3, ORIG, "displaced_sa", (250, 255)), _rec(4, ORIG)]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    trial = _trial([0, 100, 250, 400])                      # the trial's cuts, handed back to the re-segmentation queue
    person = _fixer(trial, ORIG)                            # the person sets them back exactly to the cuts the answers were given on
    assert person["boundary_source"] == "human" and io.recut_keys(person).get(io.CUTS_BY_FRAMES_KEY) is True
    view = _gate_view(io.review_copies(STEM, [bundle]), person)
    assert sorted(view["mapping"]) == [1, 2, 3, 4] and view["asked"] == set()
    assert [_fate(a, view) for a in answers] == ["applied"] * 4


def test_d1_a_person_whose_cuts_split_an_answered_pellet_is_asked_with_the_earlier_answer_shown(durable, tmp_path):
    answers = [_rec(1, ORIG), _rec(2, ORIG, "retrieved", (150, 160), note="paw drag")]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    person = _fixer(_trial([0, 100, 250, 400]), [0, 100, 150, 200, 300, 400])        # old 100-199 is now two pellets
    view = _gate_view(io.review_copies(STEM, [bundle]), person)
    assert 1 in view["mapping"] and view["asked"] == {2, 3}
    assert any("frames 100-199" in w and "retrieved" in w and 'note: "paw drag"' in w for w in view["shown"][2])
    assert [_fate(a, view) for a in answers] == ["applied", "asked"]


def test_d1_a_person_recut_of_a_video_never_rerun_places_or_asks_every_answer(durable, tmp_path):
    answers = [_rec(1, ORIG), _rec(2, ORIG, "retrieved", (150, 160)), _rec(3, ORIG, "displaced_sa", (250, 255))]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    # pellet 3 moved ten frames (200 -> 210); old pellet 2 (100-199) split at 150
    person = _fixer({"boundaries": ORIG}, [0, 100, 150, 210, 300, 400])
    assert not io.ordered_rerun_history(person)
    assert io.recut_keys(person).get(io.CUTS_BY_FRAMES_KEY) is True                   # every re-cut follows the answers by their frames
    view = _gate_view(io.review_copies(STEM, [bundle]), person)
    assert view["mapping"][4]["segment_span"] == answers[2]["segment_span"]           # old 200-299 placed on new 210-299
    assert view["asked"] == {2, 3}                                                     # the split pellet's answer is asked on both halves
    assert any("frames 100-199" in w and "retrieved" in w for w in view["shown"][2])
    assert [_fate(a, view) for a in answers] == ["applied", "asked", "applied"]


def test_d1_the_history_survives_a_later_segmenter_recut():
    trial = _trial([0, 100, 250, 400])
    again = {"boundaries": [0, 110, 260, 400]}
    again.update(io.segmenter_recut_record(again["boundaries"], trial, "2020-05-01T09:00:00"))
    assert io.SEGMENTER_RECUT_BY_FRAMES_KEY not in again and again[io.ORDERED_RERUN_KEY]
    assert io.recut_keys(again).get(io.CUTS_BY_FRAMES_KEY) is True


# ---------------------------------------------------------------- D2: new cuts that end before an answered pellet

def test_d2_an_answer_past_the_end_of_the_new_cuts_is_asked_on_the_nearest_pellet_and_shown(durable, tmp_path):
    answers = [_rec(1, ORIG), _rec(4, ORIG, "retrieved", (350, 360))]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    trial = _trial([0, 100, 200, 300])                      # the new cuts end at 300: no pellet holds 300-399
    view = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert view["asked"] == {3}
    assert any("frames 300-399" in w and "causal reach frames 350-360" in w for w in view["shown"][3])
    assert [_fate(a, view) for a in answers] == ["applied", "asked"]


# ---------------------------------------------------------------- D3: an open recheck

def test_d3_an_open_recheck_is_counted_and_an_answer_after_it_settles_it():
    from mousereach.watcher.rerun_from_segmentation import _open_rechecks
    rc = _recheck(2, ORIG)
    assert _open_rechecks([{"segments": [rc]}]) == ["100-199"]
    later = dict(_rec(2, ORIG, "retrieved", (150, 160)), reviewed_at="2020-03-06T09:00:00")
    assert _open_rechecks([{"segments": [rc]}, {"segments": [later]}]) == []
    older = dict(later, reviewed_at="2020-03-04T09:00:00")
    assert _open_rechecks([{"segments": [rc]}, {"segments": [older]}]) == ["100-199"]


def test_d3_a_recheck_is_settled_by_answers_on_the_new_pellets_that_cover_its_frames():
    from mousereach.watcher.rerun_from_segmentation import _open_rechecks
    rc = _recheck(2, ORIG)                                   # asked about 100-199, then the video was re-cut: 100-149 and 150-199 are two pellets now
    new = [0, 100, 150, 200, 300, 400]
    a = dict(_rec(2, new), reviewed_at="2020-03-06T09:00:00")
    b = dict(_rec(3, new), reviewed_at="2020-03-06T09:01:00")
    assert _open_rechecks([{"segments": [rc]}, {"segments": [a, b]}]) == []
    assert _open_rechecks([{"segments": [rc]}, {"segments": [a]}]) == ["100-199"]     # half of its frames answered: still open


# ---------------------------------------------------------------- the re-run's history is recorded by the command itself

def _bundle_with_answers(tmp_path, seg_doc):
    bundle = tmp_path / "bundle"
    answers = [_rec(1, ORIG), _rec(2, ORIG, "retrieved", (150, 160)), _rec(3, ORIG, "displaced_sa", (250, 255)), _rec(4, ORIG)]
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    if seg_doc is not None:
        (bundle / ("%s_segments.json" % STEM)).write_text(json.dumps(seg_doc), encoding="utf-8")
    return bundle, answers


def test_history_case1_the_trial_places_no_cut_and_a_person_then_moves_one(durable, tmp_path):
    from mousereach.watcher.rerun_from_segmentation import _record_rerun_history
    bundle, answers = _bundle_with_answers(tmp_path, {"boundaries": ORIG, "segmenter_version": "2.2.4"})
    _write(durable, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    marked = _record_rerun_history(bundle, STEM)           # the take-back
    assert len(marked) == 3                                 # the segments file, the bundle's review, the durable review
    # the trial segmenter places no cut: no new segments file, the old one stays as it is
    old = json.loads((bundle / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))
    person = _fixer(old, [0, 100, 210, 300, 400])           # a person then moves one cut by ten frames
    view = _gate_view(io.review_copies(STEM, [bundle]), person)
    assert sorted(view["mapping"]) == [1, 2, 3, 4] and view["asked"] == set()


def test_history_case2_no_segments_file_and_the_fixer_writes_the_first_one(durable, tmp_path):
    from mousereach.watcher.rerun_from_segmentation import _record_rerun_history
    bundle, answers = _bundle_with_answers(tmp_path, None)
    _record_rerun_history(bundle, STEM)
    person = mark_as_hand_cuts({}, [0, 100, 210, 300, 400], [], "person_b")     # the fixer's first segments file of an uncut video
    assert not io.ordered_rerun_history(person)                                  # the segments file knows nothing of the re-run ...
    copies = io.review_copies(STEM, [bundle])
    assert io.review_rerun_history(copies)                                       # ... the review does
    view = _gate_view(copies, person)
    # The cuts the answers were given on are on no record (no earlier segments
    # file): the unmoved pellets keep theirs, the moved ones are never placed
    # on a guess and are asked.
    assert sorted(view["mapping"]) == [1, 4] and view["asked"] == {2, 3}
    # a later save keeps the record
    _triage_save(bundle, person, view)
    assert io.review_rerun_history(_read(bundle)) and io.review_rerun_history(_read(durable))


def test_history_a_failed_take_back_puts_every_file_back(durable, tmp_path):
    from mousereach.watcher.rerun_from_segmentation import _record_rerun_history, _undo_history
    bundle, _ = _bundle_with_answers(tmp_path, {"boundaries": ORIG})
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    _undo_history(_record_rerun_history(bundle, STEM))
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before


# ---------------------------------------------------------------- notes: never un-apply an answer, and a cleared note stays cleared

def test_an_orphan_note_is_kept_on_the_nearest_pellet_without_unapplying_its_answer(durable, tmp_path):
    bundle = tmp_path / "bundle"
    note = _rec(4, ORIG, reviewed=False, note="tray empty at the end")
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(3, ORIG), note]})
    trial = _trial([0, 100, 200, 300])                      # no pellet over 300-399
    view = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert 3 in view["mapping"] and 3 not in view["asked"]
    _triage_save(bundle, trial, view)
    rec3 = next(r for r in _read(durable)["segments"] if r["segment_num"] == 3)
    assert [e["notes"] for e in rec3.get("earlier_notes") or []] == ["tray empty at the end"]


def test_a_note_the_person_cleared_stays_cleared(durable, tmp_path):
    bundle = tmp_path / "bundle"
    note = dict(_rec(2, ORIG, reviewed=False, note="look again"), answers={}, reviewer="reviewer_a", reviewed_at=BEFORE)   # left open, with a note
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(1, ORIG), note]})
    cleared = dict(note, notes="")
    cleared.pop("reviewed_at")
    io.save_causal_review(STEM, bundle, [_rec(1, ORIG), cleared], {}, reviewer="reviewer_a")
    for doc in (_read(bundle), _read(durable)):
        rec2 = next(r for r in doc["segments"] if r["segment_num"] == 2)
        assert not rec2.get("notes") and not rec2.get("earlier_notes"), rec2
        assert not any(io.note_only(r) for r in doc.get("unmatched_answers") or [])
    # a placeholder (a pellet nobody touched in this save) still gets the note back
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(1, ORIG), note]})
    placeholder = {"segment_num": 2, "segment_span": note["segment_span"], "human": {"outcome": None}, "answers": {"reviewed": False}, "notes": ""}
    io.save_causal_review(STEM, bundle, [_rec(1, ORIG), placeholder], {}, reviewer="reviewer_a")
    rec2 = next(r for r in _read(bundle)["segments"] if r["segment_num"] == 2)
    assert [e["notes"] for e in rec2.get("earlier_notes") or []] == ["look again"]


def test_d3_a_recheck_split_by_the_new_cuts_is_carried_by_the_next_save_and_asked(durable, tmp_path):
    rc = _recheck(2, ORIG)
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(1, ORIG), rc]})
    trial = _trial([0, 100, 150, 200, 300, 400])            # old 100-199 split in two
    view = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert _fate(rc, view) == "asked"
    _triage_save(bundle, trial, view)
    after = [_read(bundle), _read(durable)]
    for doc in after:
        assert any(io.open_recheck(r) and r.get("segment_span") == rc["segment_span"] for r in doc.get("unmatched_answers") or []), doc
    view2 = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert _fate(rc, view2) == "asked"
    assert any("sent back to be checked again" in w and "retrieved" in w for w in view2["shown"][2])


# ---------------------------------------------------------------- D4: a note on a pellet that moved

def test_d4_a_note_on_a_split_pellet_is_kept_by_the_next_triage_save_and_shown(durable, tmp_path):
    note = _rec(2, ORIG, reviewed=False, note="mouse turned away, check again")
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(1, ORIG), note]})
    trial = _trial([0, 100, 150, 200, 300, 400])
    view = _gate_view(io.review_copies(STEM, [bundle]), trial)
    _triage_save(bundle, trial, view)
    for doc in (_read(bundle), _read(durable)):
        assert any(io.note_only(r) and r["notes"] == note["notes"] for r in doc.get("unmatched_answers") or []), doc
    view2 = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert view2["asked"] & {2, 3}
    assert any('Earlier note (frames 100-199' in w and "mouse turned away" in w for w in view2["shown"][2])


def test_d4_a_note_on_a_pellet_that_moved_a_little_stays_on_that_pellet_through_saves(durable, tmp_path):
    note = _rec(3, ORIG, reviewed=False, note="tray wobble")
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": [_rec(1, ORIG), note]})
    trial = _trial([0, 100, 204, 300, 400])                 # pellet 3 is 204-299: the same presentation
    for _ in range(2):                                      # two saves in a row: the note stays put
        view = _gate_view(io.review_copies(STEM, [bundle]), trial)
        _triage_save(bundle, trial, view)
    for doc in (_read(bundle), _read(durable)):
        rec3 = next(r for r in doc["segments"] if r["segment_num"] == 3)
        assert [e["notes"] for e in rec3.get("earlier_notes") or []] == ["tray wobble"], rec3
    copies = io.review_copies(STEM, [bundle])
    assert _fate(note, _gate_view(copies, trial), copies) == "applied"


# ---------------------------------------------------------------- two earlier answers in one new pellet
# The four shapes met on real re-run videos: a small old pellet (a sliver of 9 to 34 frames, or a short pellet merged into a long one) whose answer differs from
# the long one's. The long old pellet passes the same-presentation test (the small one is under a tenth of the new pellet), so its answer was applied and the
# small one's was set aside on that same pellet -- asked nowhere.

MERGED_SHAPES = {
    "sliver_untouched_after_a_displaced_pellet": ([33000, 35350, 37200, 37210], [(2, "displaced_outside", (35489, 35502)), (3, "untouched", None)],
                                                  [33000, 35352, 37211], 2),
    "two_pellets_merged_displaced_both_ways": ([7579, 11525, 11774], [(1, "displaced_outside", (8843, 8864)), (2, "displaced_sa", (11706, 11726))],
                                               [7579, 11774], 1),
    "sliver_untouched_after_a_displaced_sa_pellet": ([5901, 7787, 7796], [(1, "displaced_sa", (6034, 6048)), (2, "untouched", None)], [5901, 7803], 1),
    "sliver_untouched_after_a_retrieved_pellet": ([2058, 3911, 3945], [(1, "retrieved", (2326, 2339)), (2, "untouched", None)], [2058, 3955], 1),
}


@pytest.mark.parametrize("name", sorted(MERGED_SHAPES))
def test_two_earlier_answers_that_disagree_in_one_new_pellet_apply_neither_and_ask_with_both_shown(durable, tmp_path, name):
    old, given, new, pellet = MERGED_SHAPES[name]
    answers = [_rec(n, old, outcome, reach) for n, outcome, reach in given]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    trial = _trial(new, old)
    for _step in range(2):                                   # as the re-run leaves it, and after a triage save that answers nothing new
        view = _gate_view(io.review_copies(STEM, [bundle]), trial)
        assert pellet in view["asked"], (name, view["asked"])
        assert not io.is_answered(view["mapping"].get(pellet) or {}), "an earlier answer is applied while another one disagrees"
        for a in answers:
            assert any("frames %d-%d" % io._span_of(a) in w for w in view["shown"][pellet]), (name, view["shown"][pellet])
        assert [_fate(a, view) for a in answers] == ["asked"] * len(answers)
        _triage_save(bundle, trial, view)
    # a person answers the pellet on the new cuts: settled, nothing asked any more
    view = _gate_view(io.review_copies(STEM, [bundle]), trial)
    current = view["current"]
    segs = []
    for s in current:
        rec = {"segment_num": s["segment_num"], "segment_span": {"start": s["start_frame"], "end": s["end_frame"]},
               "human": {"outcome": None}, "answers": {"reviewed": False}, "notes": ""}
        if s["segment_num"] == pellet:
            rec = {"segment_num": pellet, "segment_span": rec["segment_span"], "human": {"outcome": "untouched", "causal_reach": None},
                   "answers": {}, "notes": ""}
        segs.append(rec)
    io.save_causal_review(STEM, bundle, segs, {}, reviewer="reviewer_c", unmatched_answers=view["unmatched"],
                          cuts_set_at=io.cuts_set_at(trial), cuts_replaced=io.replaced_cuts(trial))
    after = _gate_view(io.review_copies(STEM, [bundle]), trial)
    assert after["asked"] == set() and io.is_answered(after["mapping"][pellet])
    kept = [r for r in io._all_answered(after["merged"])]
    for a in answers:                                        # the earlier answers stay on record
        assert any(r.get("segment_span") == a["segment_span"] and r["human"]["outcome"] == a["human"]["outcome"] for r in kept)


def test_two_earlier_answers_that_agree_in_one_new_pellet_keep_it_applied_and_ask_it(durable, tmp_path):
    old = [0, 100, 195, 200]                                 # pellet 3 is a 5-frame sliver
    answers = [_rec(2, old), _rec(3, old)]                   # both untouched
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    view = _gate_view(io.review_copies(STEM, [bundle]), _trial([0, 100, 200], old))
    assert view["mapping"][2]["segment_span"] == answers[0]["segment_span"]
    assert view["asked"] == {2} and any("frames 195-199" in w for w in view["shown"][2])


def test_an_untouched_sliver_beside_a_reach_outside_it_is_still_asked_not_decided(durable, tmp_path):
    # the reach that touched the long pellet lies outside the sliver's frames: maybe no contradiction in fact, but a person decides that
    old, given, new, pellet = MERGED_SHAPES["sliver_untouched_after_a_retrieved_pellet"]
    answers = [_rec(n, old, outcome, reach) for n, outcome, reach in given]
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": answers})
    view = _gate_view(io.review_copies(STEM, [bundle]), _trial(new, old))
    assert pellet in view["asked"] and pellet not in view["mapping"]


# ---------------------------------------------------------------- the guard: every step of every sequence

def _items():
    return [_rec(1, ORIG), _rec(2, ORIG, "retrieved", (150, 160), note="paw drag"), _rec(3, ORIG, "displaced_sa", (250, 255)),
            _rec(4, ORIG, "retrieved", (350, 360)), _rec(3, ORIG, reviewed=False, note="tray wobble")]


SEQUENCES = {
    "rerun_then_person_back_to_original": [("trial", [0, 100, 250, 400]), ("save",), ("fixer", ORIG), ("save",)],
    "rerun_then_person_splits": [("trial", [0, 100, 250, 400]), ("save",), ("fixer", [0, 100, 150, 200, 300, 400]), ("save",), ("save",)],
    "rerun_cuts_end_early_then_person": [("trial", [0, 100, 200, 300]), ("save",), ("fixer", [0, 100, 200, 260, 300]), ("save",)],
    "rerun_shifted_then_segmenter_again": [("trial", [0, 104, 203, 300, 400]), ("save",), ("segmenter", [0, 100, 180, 300, 400]), ("save",)],
    "rerun_merge_then_person_then_trial_again": [("trial", [0, 100, 300, 400]), ("save",), ("fixer", [0, 100, 200, 300, 400]), ("save",),
                                                 ("fixer", [0, 50, 100, 300, 400]), ("save",)],
    "person_moves_then_splits": [("fixer", [0, 100, 210, 300, 400]), ("save",), ("fixer", [0, 100, 150, 200, 300, 400]), ("save",), ("save",)],
    "person_merges_then_cuts_end_early": [("fixer", [0, 100, 300, 400]), ("save",), ("fixer", [0, 100, 200, 300]), ("save",)],
}


@pytest.mark.parametrize("history", ["ordered_rerun", "never_rerun"])
@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_no_answer_or_note_is_ever_only_aside_with_nothing_asking(durable, tmp_path, name, history):
    """Every sequence twice: as written (a "trial" step is a person-started re-run, which records the re-run in the video's history), and on a video never
    re-run that way (the same cuts made by the ordinary segmenter, so no history is written). The rule is one: nothing may be lost in either."""
    items = _items()
    bundle = tmp_path / "bundle"
    _write(bundle, {"video_stem": STEM, "reviewed_at": BEFORE, "segments": items})
    seg = {"boundaries": list(ORIG)}
    for step in SEQUENCES[name]:
        if step[0] == "trial" and history == "never_rerun":
            step = ("segmenter", step[1])
        if step[0] == "trial":
            seg = _trial(step[1], seg["boundaries"])
        elif step[0] == "fixer":
            seg = _fixer(seg, step[1])
        elif step[0] == "segmenter":
            new = {"boundaries": list(step[1])}
            new.update(io.segmenter_recut_record(step[1], seg, "2020-06-01T09:00:00"))
            seg = new
        else:
            _triage_save(bundle, seg, _gate_view(io.review_copies(STEM, [bundle]), seg))
        copies = io.review_copies(STEM, [bundle])
        view = _gate_view(copies, seg)
        fates = [_fate(it, view, copies) for it in items]
        assert "LOST" not in fates, (name, history, step, fates, view["asked"], view["shown"])
        if history == "never_rerun":
            assert not io.ordered_rerun_history(seg) and not io.review_rerun_history(copies)

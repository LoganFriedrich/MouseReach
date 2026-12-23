"""A checker's suggestion changes what the triage windows start on, and
nothing else (triage_answers: load_suggestions, attach_suggestions,
outcome_default, reach_choices).

WHY: open pellets are looked at by automatic checkers before a person sees
them. Their verdict saves the person clicks when it is right, so both triage
windows start on it -- but it is not an answer. It must not clear a pellet,
must not be saved unless the person saves, must leave no trace in the saved
record that would make the answer anything but the person's, and no other
part of the pipeline may read it. Built under tmp_path with invented ids.
"""
import json
import re
from pathlib import Path

import pytest

from phone_triage_support import STEM, freeze_clock_and_name, make_bundle, point_roots_at
from mousereach.review import triage_answers as ta
from mousereach.review.phone_triage.session import TriageSession


def _seg(**over):
    seg = {"segment_num": 1, "pellet_num": 1, "start_frame": 50, "end_frame": 149,
           "is_boundary": False, "outcome": "triaged", "interaction_frame": 104,
           "flagged": False, "flag_reason": None, "outcome_uncertain": True,
           "reach_uncertain": False, "causal_reach": None,
           "all_reaches": [{"start": 80, "end": 95, "reach_id": 1},
                           {"start": 100, "end": 112, "reach_id": 2}]}
    seg.update(over)
    return seg


def _sug(outcome="displaced_sa", reach=(80, 95), span=(50, 149), agreement="3 of 3"):
    return {"segment_span": {"start": span[0], "end": span[1]}, "outcome": outcome,
            "causal_reach": ({"start": reach[0], "end": reach[1]} if reach else None),
            "source": "checker", "agreement": agreement}


def _write_file(tmp_path, suggestions, stem=STEM):
    d = tmp_path / "nas" / "review_records" / ta.SUGGESTIONS_DIRNAME
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{stem}_triage_suggestions.json"
    p.write_text(json.dumps({"type": ta.SUGGESTION_FILE_TYPE, "schema_version": 1,
                             "video_stem": stem, "source": "checker",
                             "suggestions": suggestions}), encoding="utf-8")
    return p


# ------------------------------------------------- what the pickers start on

def test_the_pickers_start_on_the_suggestion():
    seg = _seg()
    assert ta.attach_suggestions([seg], [_sug()]) == 1
    # Without it: the sentinel, and the reach nearest the interaction frame.
    assert ta.outcome_default(_seg(), True) == (True, None)
    assert ta.reach_choices(_seg(), None).default == 1
    # With it: the suggested outcome (the sentinel stays in the list) and the
    # suggested reach; the nearest-interaction mark does not move.
    assert ta.outcome_default(seg, True) == (True, "displaced_sa")
    c = ta.reach_choices(seg, None)
    assert (c.default, c.suggested, c.best) == (0, 0, 1)
    assert ta.relevant_reach(seg, None, None) == {"start": 80, "end": 95}
    assert ta.opening_frame(seg, None, None, 400) == 80 - ta.REACH_RUN_UP
    assert "Suggested by checker (3 of 3)" in ta.suggestion_label(seg)


def test_a_suggested_untouched_starts_on_no_reach_at_the_segments_end():
    seg = _seg()
    ta.attach_suggestions([seg], [_sug("untouched", None, agreement="2 of 3")])
    assert ta.outcome_default(seg, True) == (True, "untouched")
    c = ta.reach_choices(seg, None)
    assert (c.default, c.suggested) == (None, None)
    assert ta.opens_at_end(seg, None)
    assert ta.opening_frame(seg, None, None, 400) == 149 - 30


def test_the_persons_own_answer_comes_before_the_suggestion():
    seg = _seg()
    ta.attach_suggestions([seg], [_sug()])
    record = {"human": {"causal_reach": {"start": 100, "end": 112}}}
    assert ta.relevant_reach(seg, record, None) == {"start": 100, "end": 112}


def test_a_record_that_only_repeats_the_suggestion_is_told_apart():
    """The desktop's Prev/Next read the pickers and keep what they show: a
    suggestion nobody touched must not become an answer that way."""
    seg = _seg()
    ta.attach_suggestions([seg], [_sug()])
    kind, _ = ta.segment_triage(seg, None)
    shown = ta.triage_record(seg, kind, outcome_text="displaced_sa",
                             reach_pick={"start": 80, "end": 95, "reach_id": 1},
                             bounds={"start": 80, "end": 95})
    assert ta.is_suggestion_as_shown(seg, shown)
    other_reach = ta.triage_record(seg, kind, outcome_text="displaced_sa",
                                   reach_pick={"start": 100, "end": 112, "reach_id": 2},
                                   bounds={"start": 100, "end": 112})
    other_outcome = ta.triage_record(seg, kind, outcome_text="retrieved",
                                     reach_pick={"start": 80, "end": 95, "reach_id": 1},
                                     bounds={"start": 80, "end": 95})
    with_note = ta.triage_record(seg, kind, outcome_text="displaced_sa", notes="seen",
                                 reach_pick={"start": 80, "end": 95, "reach_id": 1},
                                 bounds={"start": 80, "end": 95})
    for rec in (other_reach, other_outcome, with_note):
        assert not ta.is_suggestion_as_shown(seg, rec)
    assert not ta.is_suggestion_as_shown(_seg(), shown)        # no suggestion on the pellet


@pytest.mark.parametrize("seg, sug, why", [
    (_seg(), _sug(span=(50, 150)), "made on other cuts"),
    (_seg(), _sug(reach=(81, 95)), "not exactly a detected reach"),
    (_seg(), _sug(reach=None), "a touched outcome without a reach"),
    (_seg(), _sug("untouched", (80, 95)), "untouched with a reach"),
    (_seg(), _sug("abnormal", None), "not an outcome a checker may suggest"),
    (_seg(), _sug("cannot_tell", None), "not an outcome at all"),
    (_seg(outcome="retrieved", flagged=True,
          flag_reason="bench disagreement: the sheet says displaced"),
     _sug("retrieved"), "back from the hand-score check"),
    (_seg(outcome="retrieved", outcome_uncertain=False, reach_uncertain=True),
     _sug("displaced_sa"), "the algorithm committed another outcome"),
    (_seg(is_boundary=True), _sug(), "not a pellet"),
])
def test_a_suggestion_that_could_mislead_is_not_used(seg, sug, why):
    assert ta.attach_suggestions([seg], [sug]) == 0, why
    assert ta.SUGGESTION_KEY not in seg
    assert ta.suggestion_label(seg) == ""


def test_where_only_the_reach_is_asked_the_outcome_is_left_alone():
    seg = _seg(outcome="retrieved", outcome_uncertain=False, reach_uncertain=True)
    assert ta.attach_suggestions([seg], [_sug("retrieved")]) == 1
    assert ta.outcome_default(seg, False) == (False, "retrieved")
    assert ta.reach_choices(seg, None).default == 0


def test_two_suggestions_for_one_pellet_are_no_suggestion():
    seg = _seg()
    assert ta.attach_suggestions([seg], [_sug(), _sug("retrieved", (100, 112))]) == 0


def test_only_open_pellets_get_one_and_none_on_other_cuts(tmp_path):
    decided = _seg(outcome="untouched", outcome_uncertain=False)
    d = tmp_path / "s"
    d.mkdir()
    (d / f"{STEM}_triage_suggestions.json").write_text(json.dumps(
        {"type": ta.SUGGESTION_FILE_TYPE, "video_stem": STEM,
         "suggestions": [_sug()]}), encoding="utf-8")
    assert ta.attach_video_suggestions([decided], STEM, None, d) == 0
    open_seg = _seg()
    assert ta.attach_video_suggestions([open_seg], STEM, "other cuts", d) == 0
    assert ta.attach_video_suggestions([open_seg], STEM, None, d) == 1


def test_a_broken_or_foreign_file_is_no_suggestions(tmp_path):
    p = tmp_path / f"{STEM}_triage_suggestions.json"
    assert ta.load_suggestions(STEM, tmp_path) == []            # no file
    p.write_text("{not json", encoding="utf-8")
    assert ta.load_suggestions(STEM, tmp_path) == []
    p.write_text(json.dumps({"type": ta.SUGGESTION_FILE_TYPE, "video_stem": "20990101_ABC9902_P1",
                             "suggestions": [_sug()]}), encoding="utf-8")
    assert ta.load_suggestions(STEM, tmp_path) == []            # another video's
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert ta.load_suggestions(STEM, tmp_path) == []


# ------------------------------------------------------- it is not an answer

@pytest.fixture
def queue(tmp_path, monkeypatch):
    q = point_roots_at(tmp_path, monkeypatch)
    freeze_clock_and_name(monkeypatch)
    return q


def _review(bundle):
    p = bundle / f"{bundle.name}_causal_review.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def test_the_phone_window_shows_it_and_the_pellet_stays_open(queue, tmp_path):
    b = make_bundle(queue)
    _write_file(tmp_path, [_sug()])
    assert not ta.bundle_review_complete(b, STEM, ta.review_dirs(b), True)
    s = TriageSession(queue)
    st = s.state()
    assert st["outcome_required"] and st["outcome_preselected"] == "displaced_sa"
    assert st["default_reach"] == 0 and st["reaches"][0]["suggested"]
    assert not st["reaches"][1]["suggested"] and st["reaches"][1]["likely"]
    assert st["checker_suggestion"].startswith("Suggested by checker (3 of 3)")
    assert st["opening_frame"] == 78      # 2 before the suggested reach
    s.release()
    # Shown, nothing saved: no review file, the pellet is as open as before.
    assert _review(b) is None
    assert not ta.bundle_review_complete(b, STEM, ta.review_dirs(b), True)


def test_a_save_that_names_no_outcome_does_not_save_the_suggestion(queue, tmp_path):
    b = make_bundle(queue)
    _write_file(tmp_path, [_sug()])
    s = TriageSession(queue)
    s.state()
    out = s.answer(1, None, None, None, "", advance=False)
    s.release()
    assert out["answered"] is False
    rec = [r for r in _review(b)["segments"] if r["segment_num"] == 1][0]
    assert rec["human"]["outcome"] == "triaged" and rec["answers"]["reviewed"] is False


def test_the_saved_answer_is_the_same_with_and_without_a_suggestion(queue, tmp_path):
    """The record does not say a suggestion was shown: a saved answer is the
    person's, whatever the window started on."""
    b = make_bundle(queue)
    s = TriageSession(queue)
    s.state()
    s.answer(1, "displaced_sa", {"index": 0}, None, "", advance=False)
    s.release()
    plain = (b / f"{STEM}_causal_review.json").read_bytes()
    (b / f"{STEM}_causal_review.json").unlink()
    durable = tmp_path / "nas" / "review_records"
    for p in durable.rglob("*.json"):
        p.unlink()

    _write_file(tmp_path, [_sug()])
    s = TriageSession(queue)
    st = s.state()
    s.answer(1, st["outcome_preselected"], {"index": st["default_reach"]}, None, "",
             advance=False)
    s.release()
    with_suggestion = (b / f"{STEM}_causal_review.json").read_bytes()
    assert with_suggestion == plain
    assert b"suggest" not in with_suggestion and b"checker" not in with_suggestion


def test_nothing_but_the_two_triage_windows_reads_the_suggestions():
    src = Path(ta.__file__).resolve().parents[1]
    allowed = {"review/triage_answers.py", "review/causal_review_widget.py",
               "review/phone_triage/session.py", "review/phone_triage/window.py"}
    word = re.compile(r"triage_suggestions|SUGGESTION_KEY|attach_suggestions|"
                      r"attach_video_suggestions|load_suggestions|checker_suggestion")
    readers = {p.relative_to(src).as_posix() for p in src.rglob("*.py")
               if word.search(p.read_text(encoding="utf-8", errors="replace"))}
    assert readers <= allowed, sorted(readers - allowed)
    assert "review/triage_answers.py" in readers


# ------------------------------------------------------------ the desktop window

@pytest.fixture(scope="module")
def viewer():
    # As in test_phone_answer_equals_desktop_answer: one viewer, never closed.
    napari = pytest.importorskip("napari")
    yield napari.Viewer(show=False)


def test_the_desktop_keeps_a_suggestion_only_when_the_person_saves_the_pellet(
        viewer, queue, tmp_path):
    """Prev, Next and the whole-review save read the pickers of the pellet on
    screen. A suggestion they merely showed stays a suggestion."""
    from qtpy.QtGui import QShowEvent
    from mousereach.review import review_claims
    from mousereach.review.causal_review_io import bundle_manifest_path, is_answered
    from mousereach.review.causal_review_widget import CausalReviewWidget
    b = make_bundle(queue)
    _write_file(tmp_path, [_sug()])
    w = CausalReviewWidget(viewer, triage_only=True)
    dock = viewer.window.add_dock_widget(w, area="right")
    try:
        w.showEvent(QShowEvent())
        w.load_from_manifest(json.loads(bundle_manifest_path(b).read_text(encoding="utf-8")), b)
        assert w._segment_list[w._current_seg_idx]["segment_num"] == 1
        q = w._q_widgets
        assert q["_outcome_combo"].currentText() == "displaced_sa"
        assert q["_reach_picker"]["reach_group"].checkedId() == 0
        w._next_segment()                               # looked, moved on
        assert not is_answered(w._review_records.get(1))
        w._prev_segment()
        assert w._segment_list[w._current_seg_idx]["segment_num"] == 1
        w._save_review()                                # saved the review, not the pellet
        on_file = {r["segment_num"]: r for r in _review(b)["segments"]}
        assert not is_answered(on_file[1])
        assert not ta.bundle_review_complete(b, STEM, ta.review_dirs(b), True)
        w._save_segment_and_advance()                   # "Save Segment + Next" on the pellet
        rec = w._review_records[1]
        assert is_answered(rec) and rec["human"]["outcome"] == "displaced_sa"
        assert (rec["human"]["causal_reach"]["start"], rec["human"]["causal_reach"]["end"]) == (80, 95)
        assert "suggest" not in json.dumps(rec) and "checker" not in json.dumps(rec)
    finally:
        w._release_video_file()
        review_claims.release(b)
        viewer.window.remove_dock_widget(dock)

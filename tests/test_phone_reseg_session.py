"""The phone re-segmentation session (review/phone_reseg/session.py): the walk
through the queue, the edits, the unfinished draft it shares with the
segmentation fixer, and a save that writes the files the fixer writes.
Everything is built under the test's tmp_path with invented ids."""
import json
from pathlib import Path

import pytest

from mousereach.review import causal_review_io, hand_cuts, review_claims
from mousereach.review.phone_reseg import session as S

pytest.importorskip("qtpy")
import fixseg_support as fx  # noqa: E402

pytestmark = pytest.mark.real_full_count


@pytest.fixture
def env(tmp_path, monkeypatch):
    """No lab policy, a frozen clock, a fixed login, nothing outside tmp_path."""
    import mousereach.watcher.work_priority as wp
    from mousereach.config import Paths
    for mod in (hand_cuts, causal_review_io):
        monkeypatch.setattr(mod, "datetime", fx.FrozenClock)
    monkeypatch.setenv("USERNAME", "person-a")
    monkeypatch.setenv("USER", "person-a")

    def no_policy():
        raise RuntimeError("tests never read the lab's policy")
    monkeypatch.setattr(wp, "load_lab_policy", no_policy)
    for name in ("ANALYZED_OUTPUT", "REVIEW_ROOT"):
        folder = tmp_path / ("empty_" + name.lower())
        folder.mkdir()
        monkeypatch.setattr(Paths, name, folder, raising=False)
    monkeypatch.setattr(causal_review_io, "_default_index_dir", lambda: tmp_path / "records")
    return tmp_path


def queue(root):
    return Path(root) / "Review" / "deep_review"


def opened(root, **kw):
    fx.make_bundle(root, **kw)
    s = S.ResegSession(queue(root))
    assert s.next_video()
    return s


def index_of(s, frame):
    return next(d["index"] for d in s.boundaries() if d["frame"] == frame)


def answer_all(s):
    for d in s.boundaries():
        if d["call"] is None:
            assert s.accept(d["index"])["ok"]


def draft(s):
    return json.loads((s.bundle / (s.stem + "_cuts_unfinished.json")).read_text())


def test_place_moves_inside_the_window_adds_outside_and_keeps_the_gap(env):
    s = opened(env, n_cuts=5, human=False)
    r = s.place_here(2090)                      # 89 from the cut at 2001
    assert (r["ok"], r["action"], r["from"]) == (True, "moved", 2001)
    d = s.boundaries()[r["index"]]
    assert (d["call"], d["origin"], d["shown_frame"]) == ("moved", "algorithm", 2001)
    r = s.place_here(2600)
    assert (r["action"], s.kept_frames()) == ("added", [201, 2090, 2600, 3801, 5601, 7401])
    assert s.boundaries()[r["index"]]["origin"] == "placed"
    r = s.place_here(2630)                      # a placed one moves and stays added
    assert r["action"] == "moved" and s.boundaries()[r["index"]]["call"] == "added"
    s.override_window = 3
    r = s.place_here(3796)                      # 5 from the cut at 3801
    assert not r["ok"] and "3801" in r["reason"] and 3796 not in s.kept_frames()
    assert s.place_here(3795)["action"] == "added"
    assert not s.place_here(10 ** 9)["ok"]


def test_accept_remove_clear_all_and_undo(env):
    s = opened(env, n_cuts=4, human=False)
    start = s.boundaries()
    assert s.accept(0)["ok"]
    assert s.remove(1)["ok"]
    assert [d["call"] for d in s.boundaries()] == ["accepted", "removed", None, None]
    assert s.counts() == {"kept": 3, "needed": 21, "uncalled": 2}
    assert s.accept(1)["ok"] and s.counts()["kept"] == 4    # a removed one comes back
    s.place_here(9000)
    assert s.clear_all()["ok"] and s.kept_frames() == []
    assert [d["frame"] for d in s.boundaries()] == [201, 2001, 3801, 5601]   # 9000 dropped
    assert {d["call"] for d in s.boundaries()} == {"removed"}
    assert draft(s)["boundaries"] == []
    assert s.undo()["ok"] and 9000 in s.kept_frames()
    for _ in range(4):
        assert s.undo()["ok"]
    assert s.boundaries() == start and not s.undo()["ok"]


def test_undo_goes_back_at_least_fifty_steps(env):
    s = opened(env, n_cuts=2, human=False)
    for i in range(60):
        assert s.place_here(3000 + 200 * i)["ok"]
    for _ in range(60):
        assert s.undo()["ok"]
    assert s.kept_frames() == [201, 2001]


def test_neighbours_current_and_jump(env):
    s = opened(env, n_cuts=3, human=False)
    assert (s.last_boundary(2001), s.next_boundary(2001)) == (201, 3801)
    assert s.last_boundary(201) is None and s.next_boundary(3801) is None
    s.goto(2500)
    assert s.current() == 1
    assert s.jump(2) == 3801 and s.current() == 2
    s.goto(10)
    assert s.current() is None


def test_predicted_next_uses_a_candidate_near_the_usual_stretch(env):
    s = opened(env, n_cuts=3, human=False, cand_frames=(5714, 9000))
    assert s.typical_spacing() == 1800
    assert s.predicted_next(3900) == 5714          # within 25% of 3801 + 1800
    s.candidates = []
    assert s.predicted_next(3900) == 5601
    assert s.predicted_next(300) == 2001           # the algorithm's own next cut
    assert s.predicted_next(0) == 201
    s.clear_all()
    assert s.predicted_next(5000) == 201
    s.original_boundaries = []
    assert s.predicted_next(5000) == 0
    s.undo()
    s.n_frames = 4000
    assert s.predicted_next(3900) == 3999


def test_spacing_flags(env):
    s = opened(env, n_cuts=5, human=False)
    s.place_here(12000)
    s.place_here(12600)
    rows = s.spacing_report()
    assert rows[0]["gap_frames"] is None and rows[1]["gap_s"] == 30.0
    assert [r["flag"] for r in rows] == ["ok", "ok", "ok", "ok", "ok", "long", "short"]


def test_the_draft_is_shared_with_the_segmentation_fixer_both_ways(env):
    s = opened(env, n_cuts=4, human=False)
    s.accept(0)
    s.place_here(2050)
    s.remove(index_of(s, 3801))
    seg = json.loads(s.seg_path.read_text())
    doc = hand_cuts.load_unfinished(s.bundle, s.stem, seg)
    assert doc["boundaries"] == [201, 2050, 5601]
    assert [c["action"] for c in doc["calls"]] == ["accepted", "moved"]
    assert doc["removed_calls"][0]["frame"] == 3801
    bundle = s.bundle
    s.release()
    # ... and a draft the desktop functions wrote opens here.
    hand_cuts.save_unfinished(bundle, fx.STEM, seg, [201, 2222],
                              [hand_cuts.call_record(2222, "added")],
                              [hand_cuts.removal_record(2001)], "person-b")
    s = S.ResegSession(queue(env))
    assert s.next_video() and s.draft_loaded
    assert s.kept_frames() == [201, 2222] and s.counts()["uncalled"] == 1
    assert [(d["frame"], d["call"]) for d in s.boundaries()] == [
        (201, None), (2001, "removed"), (2222, "added")]


def test_the_save_gates(env):
    s = opened(env, n_cuts=21, human=False)
    assert "have not been accepted" in s.can_save()[0]
    answer_all(s)
    assert s.can_save() == []
    s.remove(20)
    assert "20 of 21" in s.can_save()[0] and s.needs_all_there_is()
    assert s.can_save(all_there_is=True) == []
    assert s.can_save(finished=False) == []
    assert s.can_save(all_there_is=True, pellets="3") != []
    s.clear_all()
    assert s.can_save() == ["Nothing to save."]
    r = s.save()
    assert not r["saved"] and r["reasons"] == ["Nothing to save."] and s.stem == fx.STEM
    s.place_here(100)
    assert "At least two" in s.can_save()[0]
    s.problem = {"kind": "only", "pellets": "1", "from_video": "other"}
    s.place_here(1900)
    assert "not checked" not in " ".join(s.can_save())    # asked as "all there is" first
    assert "not checked" not in " ".join(s.can_save(all_there_is=True))


def test_a_video_that_left_the_queue_is_not_written_again(env):
    s = opened(env, n_cuts=4, human=False)
    bundle = s.bundle
    bundle.rename(env / "moved")
    assert not s.place_here(5000)["ok"]
    assert not s.save(finished=False)["saved"]
    assert not bundle.exists()


def _actions_in_the_panel(panel, viewer):
    press = lambda text: fx.button(panel, text).click()  # noqa: E731
    press("Yes")
    viewer.step[0] = 2080
    press("Here")
    press("None")
    while panel._uncalled():
        press("Yes")
    viewer.step[0] = 14000
    panel.add_button.click()
    press("Save these cuts")


def test_a_finished_save_writes_the_files_the_segmentation_fixer_writes(env, monkeypatch):
    pytest.importorskip("napari")
    cuts = 21        # one is removed and one added
    app, viewer, panel = fx.build_panel(env / "desk", monkeypatch, n_cuts=cuts)
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "REVIEW_ROOT", env / "none", raising=False)
    from mousereach.review import fix_segmentation_widget as fsw
    monkeypatch.setattr(fsw.filming_problem, "same_recording", lambda stem: [])
    said = []       # a dialog would block; none is expected
    for kind in ("warning", "question", "critical", "information"):
        monkeypatch.setattr(fsw.QMessageBox, kind,
                            lambda *a, _k=kind, **k: said.append((_k, a[1:3])))
    _actions_in_the_panel(panel, viewer)
    assert said == []
    review_claims.release_all()

    s = opened(env / "phone", n_cuts=cuts)
    assert s.accept(0)["ok"]
    assert s.place_here(2080)["from"] == 2001
    assert s.remove(2)["ok"]
    for d in s.boundaries():
        if d["call"] is None:
            s.accept(d["index"])
    assert s.place_here(14000)["action"] == "added"
    r = s.save()
    assert r["saved"] and r["released"], r

    def tree(root):
        return {k: v for k, v in fx.tree_text(root).items() if not k.startswith("empty_")}
    assert tree(env / "phone") == tree(env / "desk")
    assert not s.next_video()


def test_unfinished_keeps_the_video_in_the_queue_and_moves_on(env):
    fx.make_bundle(env, n_cuts=4, human=False)
    fx.make_bundle(env, n_cuts=4, human=False, stem="20990101_ABC9902_P1", cand_frames=())
    s = S.ResegSession(queue(env))
    assert s.next_video() and s.stem == fx.STEM       # most spare candidates first
    first = s.bundle
    s.accept(0)
    r = s.save(finished=False)
    assert r["saved"] and not r["released"] and r["next"]
    assert s.stem == "20990101_ABC9902_P1"
    assert (first / (fx.STEM + "_cuts_unfinished.json")).is_file()
    assert not (first / (fx.STEM + "_deep_review_cleared.json")).exists()
    assert S.reseg_state.still_waiting(first)


def test_the_claim_is_taken_and_released(env):
    fx.make_bundle(env, n_cuts=4)
    s = S.ResegSession(queue(env))
    assert s.next_video()
    bundle = s.bundle
    assert review_claims.holder(bundle)
    assert s.release_if_idle(now=s.last_used + S.IDLE_RELEASE_S + 1)
    assert not review_claims.holder(bundle) and s.bundle is None
    assert s.next_video() and review_claims.holder(bundle)
    assert not s.skip() and not review_claims.holder(bundle)


def test_a_video_another_window_holds_is_passed_over(env, monkeypatch):
    fx.make_bundle(env, n_cuts=4)
    monkeypatch.setattr(review_claims, "claim", lambda b: False)
    s = S.ResegSession(queue(env))
    assert not s.next_video() and s.bundle is None


def test_notes_and_a_filming_problem(env, monkeypatch):
    s = opened(env, n_cuts=20, human=False)
    s.set_notes("tail in the way")
    r = s.set_problem("started_late", pellets="2")
    assert r["ok"] and draft(s)["problem"]["pellets"] == "2"
    assert "Applied when you save" in s.problem_words()
    assert not s.set_problem("started_late", pellets="x")["ok"]
    answer_all(s)
    bundle = s.bundle
    assert s.save()["saved"]
    seg = json.loads((bundle / (fx.STEM + "_segments.json")).read_text())
    assert seg["filming_problem"]["pellets"] == "2" and len(seg["boundaries"]) == 21
    assert any("tail in the way" in n for n in hand_cuts.video_notes(bundle, fx.STEM))


def test_the_session_needs_no_qt_or_napari():
    import subprocess
    import sys
    code = ("import sys, mousereach.review.phone_reseg.session; "
            "print([m for m in ('qtpy', 'PyQt5', 'napari') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr

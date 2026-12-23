"""The re-segmentation panel shows only what a person needs to act.

Three framed blocks, top to bottom: the question with its three one-word
answer buttons (Yes, Here, None; and, only where it matters, one short phrase
of state under them); the play and step controls with the frame and time and
"Back a boundary"; Save and Skip. Small dim text apart from them: the video's
name, how many videos are left, one short "Here because" line, and the "?".
Every other control sits in ONE folded section, "More". Every explanation is
behind the "?" (the full reason also as the "Here because" line's tooltip). No
text on the panel is longer than the question, which is worded in one place.

Built (Qt offscreen) on a synthetic queue under tmp_path with invented ids.
"""
import re
from pathlib import Path

import pytest

import fixseg_support as fx
from qtpy.QtWidgets import QAbstractButton, QFrame, QLabel, QRadioButton, QToolButton

import mousereach.review.fix_segmentation_widget as fsw
from mousereach.review import resegmented

pytest.importorskip("qtpy")

QUESTION_1_OF_21 = "Boundary 1 of 21, frame 201. Is the wall on the slit middle here?"

ALWAYS_VISIBLE = sorted([
    QUESTION_1_OF_21, "Yes", "Here", "None",
    "18 of 21 already set by a person", "1 video left",
    "20990101_ABC9901_P1   --   37576 frames", "?",
    "Here because: not every boundary was confirmed by a person",
    "Rev", "Play", "Stop", "Speed:", "0.25x", "0.5x", "1x", "2x", "4x", "8x",
    "<seg", "<<", "<", "-1", "+1", ">", ">>", "seg>",
    "< Back a boundary", "More", "Bad video, or a segment is missing", "Save these cuts",
    "Skip this video"])

# Said on the panel before the change; none of it may be seen any more.
GONE_FROM_THE_PANEL = [
    "Fix WHERE", "Sent here", "Guided walk", "BEFORE this boundary",
    "AFTER this boundary", "Is this the boundary", "No, it is at frame",
    "Use current frame", "Already accepted", "Already moved", "A boundary is the",
    "Confirm ->", "No advance here", "need their cuts checked",
    "Segmenter's nearby candidates", "finished moving", "scoring-area jump",
    "first frame", "were already accepted or moved", "Click the ? for the full guide",
    "This boundary", "Yes, correct", "Move it to the current frame", "No boundary here",
    "left in the queue", "Re-segmentation queue",
    "Manual cut editing", "Segments these cuts produce",
    "Back to the algorithm's cuts", "Go to", "cuts  (the algorithm made",
    "Hide candidates", "f=", "bailed out", "signed", "set by hand at"]


@pytest.fixture
def panel(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, calls_for=18)
    p.viewer_stand_in = viewer
    p.status.setText("")        # "no video file" is only a stand-in's message
    return p


def _seen(p):
    return [t for t in fx.visible_texts(p)
            if not t.startswith(("Frame:", "Time:"))]


# ------------------------------------------------------------ what is on screen

def test_only_what_a_person_needs_is_on_screen(panel):
    assert sorted(_seen(panel)) == ALWAYS_VISIBLE
    assert not panel.findChildren(QRadioButton)
    assert panel.status.text() == ""


def test_the_queue_line_and_frame_readout_are_still_there(panel):
    seen = fx.visible_texts(panel)
    assert "1 video left" in seen
    assert "Re-segmentation queue: 1 video left in the queue (ABC 1)" in panel._queue_line.toolTip()
    assert "not got to yet" in panel._queue_line.toolTip()      # what it counts is still said
    assert any(t.startswith("Frame:") for t in seen)
    assert any(t.startswith("Time:") for t in seen)


def test_nothing_that_was_taken_off_the_panel_is_seen(panel):
    seen = " | ".join(fx.visible_texts(panel))
    for gone in GONE_FROM_THE_PANEL:
        assert gone not in seen, gone


def test_every_other_control_is_in_one_folded_section(panel):
    more = panel.more_section
    assert more.toggle.text() == "More" and not more.is_expanded()
    before = set(fx.visible_texts(panel))
    more.set_expanded(True)
    opened = set(fx.visible_texts(panel)) - before
    for text in ("Candidate frames", "f=34", "f=2035", "f=3874", "f=5714", "f=7553",
                 "Go to frame:", "Go", "Back to the algorithm's cuts",
                 "21 cuts  (the algorithm made 21)", "Cuts", "Use this candidate",
                 "Drop this cut", "Add a cut at the current frame",
                 "Hide candidates already used", "Segments these cuts produce"):
        assert text in opened, text
    # Only "More" is a folding section; the old two are inside it.
    assert [b.text() for b in panel.findChildren(QToolButton)
            if b.text() not in ("?",)] == ["More"]


def test_more_is_closed_again_for_every_video(panel):
    panel.more_section.set_expanded(True)
    panel._load_bundle(panel._queue[0])
    assert not panel.more_section.is_expanded()


def test_no_text_on_the_panel_is_longer_than_the_question(panel):
    for t in fx.visible_texts(panel):
        assert len(t) <= len(QUESTION_1_OF_21), t
        assert "\n" not in t, t


def test_the_answers_are_three_big_one_word_buttons_in_a_block_of_their_own(panel):
    block = panel.findChild(QFrame, "answer_block")
    buttons = [b for b in block.findChildren(QAbstractButton)
               if b not in (panel.add_button, panel.all_there_is_button)]
    assert [b.text() for b in buttons] == ["Yes", "Here", "None"]
    assert not panel.add_button.isVisibleTo(panel)           # only when nothing is left to ask
    assert [l.text() for l in block.findChildren(QLabel)][0] == QUESTION_1_OF_21
    biggest_other = max(b.sizeHint().height() for b in panel.findChildren(QAbstractButton)
                        if b not in buttons)
    assert all(b.minimumHeight() >= 56 and b.minimumHeight() > biggest_other
               for b in buttons)
    tips = {b.text(): b.toolTip() for b in buttons}
    assert tips["Yes"].startswith("Yes: the centre of the wall is on the slit middle")
    assert tips["Here"].startswith("Here: ") and "frame the video is on now" in tips["Here"]
    assert tips["None"].startswith("None: no wall crosses the slit middle")


def test_the_panel_is_three_separate_blocks(panel):
    def texts_in(name):
        f = panel.findChild(QFrame, name)
        return {b.text() for b in f.findChildren(QAbstractButton)}
    assert texts_in("nav_block") >= {"Rev", "Play", "Stop", "<seg", "seg>", "+1", "< Back a boundary"}
    assert texts_in("save_block") == {"Bad video, or a segment is missing", "Save these cuts",
                                      "Skip this video"}
    assert texts_in("answer_block") == {"Yes", "Here", "None", "Add",
                                        "No more: this is all the video has"}
    # Video name, queue count and the reason are outside all three.
    blocks = [panel.findChild(QFrame, n) for n in ("answer_block", "nav_block", "save_block")]
    for w in (panel.header, panel._queue_line, panel.why):
        assert not any(b.isAncestorOf(w) for b in blocks)


# ------------------------------------------------------------ the question

def test_the_question_is_worded_in_one_place(panel):
    assert fsw.BOUNDARY_QUESTION.format(n=1, m=21, frame=201) == QUESTION_1_OF_21
    assert panel.gw_plain.text() == QUESTION_1_OF_21
    src = Path(fsw.__file__).read_text(encoding="utf-8")
    # One constant for the asking question; the two for "nothing to ask" sit beside it.
    assert src.count('"Boundary {n} of {m}, frame {frame}. "') == 1
    assert src.count('NO_BOUNDARY_QUESTION = ') == 1 and src.count('BOUNDARIES_SET_QUESTION = ') == 1
    # The guide quotes the same constant.
    assert fsw.BOUNDARY_QUESTION.format(n="N", m="M", frame="X") in fsw.FixSegmentationWidget.QUICK_GUIDE


def test_the_old_wording_is_gone_from_the_tool_and_its_help(panel):
    src = Path(fsw.__file__).read_text(encoding="utf-8")
    help_ = fx.help_text(panel)
    for old in ("finished moving", "scoring-area jump", "first frame after",
                "FIRST frame AFTER", "scoring area jumps"):
        assert old not in src, old
        assert old not in help_, old


def test_the_help_defines_a_boundary_as_the_wall_centred_on_the_slit_middle(panel):
    help_ = fx.help_text(panel)
    assert ("A boundary is the frame where the centre of the dark wall between two "
            "scoring areas sits on the middle of the slit. The pellet to the right "
            "of that line owns the stretch up to the next boundary.") in help_


def test_the_boundary_question_tooltip_says_what_comes_before_and_after(panel):
    tip = panel.gw_plain.toolTip()
    assert "BEFORE this boundary (earlier frames): the PRE-ROLL" in tip
    assert "AFTER this boundary (later frames): pellet 1 (segment 1)" in tip
    assert "Already accepted by person-b" in tip


# ------------------------------------------------------------ why it is here

def test_the_reason_is_one_short_plain_line_and_the_whole_of_it_is_behind_the_question_mark(panel):
    line = panel.why.text()
    assert line == "Here because: not every boundary was confirmed by a person"
    assert not re.search(r"\d{4}-\d\d-\d\d|\d\d:\d\d|\d{3}", line)
    # The whole account: the tooltip and the help.
    full = panel.why.toolTip()
    assert "Sent here: " + fx.RECUT_REASON in full
    assert "its cuts were last set by hand at %s" % fx.SAVED_EARLIER in full
    help_ = fx.help_text(panel)
    assert "WHY THIS VIDEO IS HERE (%s)" % fx.STEM in help_
    assert " ".join(full.replace("   |   ", " ").split()) in help_
    assert "Sent here: " + fx.RECUT_REASON in help_


def test_the_queue_note_and_the_instruction_paragraph_are_behind_the_question_mark(panel):
    help_ = fx.help_text(panel)
    assert "1 video(s) need their cuts checked. 0 of them have no candidate timepoints" in help_
    assert "fixes ONE thing: where a video's segment boundaries are -- nothing else" in help_
    assert 'Yes at every boundary + Save is the whole job' in help_
    assert "BEFORE and which is AFTER" in help_


def test_the_reason_line_for_each_way_a_video_gets_here(tmp_path):
    def line(sub, **kw):
        b = fx.make_bundle(tmp_path / sub, **kw)
        seg = None if kw.get("uncut") else __import__("json").loads(
            (b / ("%s_segments.json" % fx.STEM)).read_text())
        return resegmented.why_here_short(b, fx.STEM, seg, uncut=bool(kw.get("uncut")))
    assert line("a", uncut=True) == "Here because: the segmenter could not cut this video"
    # It ran but found nothing: its cuts are an even grid. Not so once a person has set them.
    assert line("g", candidates=False, human=False) == "Here because: the segmenter could not find its cuts"
    assert line("h", candidates=False, human=True) == "Here because: not every boundary was confirmed by a person"
    assert line("b") == "Here because: not every boundary was confirmed by a person"
    assert line("c", reason="qc_needs_review") == "Here because: the quality check flagged it"
    assert line("d", reason="triage escalation") == "Here because: the segmenter was not sure of its cuts"
    assert line("e", reason="segmentation: cuts wrong", needs_human=()) == \
        "Here because: its cuts were sent for a person to check"
    assert line("f", reason="flagged session", needs_human=()) == \
        "Here because: its cuts need a person to set or confirm them"


def test_a_video_with_no_segments_file_says_so_in_one_line(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, uncut=True)
    assert p.why.text() == "Here because: the segmenter could not cut this video"
    assert "The segmenter could not run on this video" in p.why.toolTip()
    assert "The segmenter could not run on this video" in fx.help_text(p)


def test_a_quality_hold_says_what_the_check_found_only_behind_the_question_mark(tmp_path, monkeypatch):
    import json
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, reason="qc_needs_review",
                                    needs_human=())
    bundle = tmp_path / "Review" / "deep_review" / fx.STEM
    (bundle / ("%s_triage.json" % fx.STEM)).write_text(json.dumps({"flags": [
        {"severity": "critical", "segment_num": 3, "description": "pellet never seen"}]}),
        encoding="utf-8")
    p._load_bundle(bundle)
    assert p.why.text() == "Here because: the quality check flagged it"
    assert "pellet never seen" not in p.why.text()
    assert "pellet never seen" in fx.help_text(p)


def test_a_cut_the_segmenter_left_to_a_person_is_marked_in_a_short_phrase(tmp_path, monkeypatch):
    decisions = {1: (False, "left to a person: the tray rests off-centre"),
                 2: (True, "proven by the tray number")}
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=4, decisions=decisions)
    p.status.setText("")
    p._gw_idx = 1
    p._gw_load()
    assert p.gw_mark.text() == "The segmenter left this cut to you"
    assert "the tray rests off-centre" in p.gw_plain.toolTip()
    p._gw_idx = 2
    p._gw_load()
    assert p.gw_mark.text() == "" and "proven by the tray number" in p.gw_plain.toolTip()
    p._gw_idx = 0
    p._gw_load()
    assert p.gw_mark.text() == ""


# ------------------------------------------------------------ the three answer buttons

def _fresh(tmp_path, monkeypatch, n_cuts=4):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=n_cuts, human=False,
                                    reason="segmentation: cuts wrong")
    return viewer, p


def test_yes_accepts_the_cut_and_goes_on(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    fx.button(p, "Yes").click()
    assert p.boundaries == [201, 2001, 3801, 5601]
    assert p._calls[201]["action"] == "accepted" and p._calls[201]["shown_frame"] == 201
    assert p._gw_idx == 1 and viewer.step[0] == 2001
    assert p.gw_plain.text() == "Boundary 2 of 4, frame 2001. Is the wall on the slit middle here?"


def test_move_puts_the_cut_on_the_frame_the_video_is_on(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    fx.button(p, "Yes").click()
    viewer.step[0] = 2100
    fx.button(p, "Here").click()
    assert p.boundaries == [201, 2100, 3801, 5601]
    assert p._calls[2100]["action"] == "moved" and p._calls[2100]["shown_frame"] == 2001
    assert 2001 not in p._calls
    assert p.gw_status.text() == "boundary 2 moved to frame 2100."
    assert sorted(p.boundaries)[p._gw_idx] == 3801


def test_move_to_the_frame_it_is_already_on_still_counts_as_moved(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    fx.button(p, "Here").click()      # video is on 201
    assert p.boundaries == [201, 2001, 3801, 5601]
    assert p._calls[201]["action"] == "moved"


def test_move_onto_another_boundary_is_refused(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    viewer.step[0] = 2001
    fx.button(p, "Here").click()
    assert p.boundaries == [201, 2001, 3801, 5601] and p._calls == {}
    assert p._gw_idx == 0
    assert p.gw_status.text() == "Frame 2001 is already another boundary: pick another frame."


def test_move_with_no_readable_frame_changes_nothing(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    viewer.dims.current_step = []
    fx.button(p, "Here").click()
    assert p.boundaries == [201, 2001, 3801, 5601] and p._calls == {}
    assert p.gw_status.text() == "Could not read the current frame -- nothing was changed."


def test_no_boundary_here_removes_the_cut_and_renumbers(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    fx.button(p, "Yes").click()
    fx.button(p, "None").click()
    assert p.boundaries == [201, 3801, 5601]
    assert p._removed_calls[0]["frame"] == 2001 and p._removed_calls[0]["action"] == "removed"
    assert 2001 not in p._calls
    assert p.gw_plain.text() == "Boundary 2 of 3, frame 3801. Is the wall on the slit middle here?"


def test_the_last_answer_says_what_is_left_to_do(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=2)
    fx.button(p, "Yes").click()
    fx.button(p, "Yes").click()
    assert p._uncalled() == []
    assert p.gw_status.text() == "2 of 21 boundaries answered."
    assert p.gw_plain.text() == "2 of 21 boundaries set. Add the next one?"


def test_back_a_boundary_goes_to_the_one_before(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    fx.button(p, "Yes").click()
    fx.button(p, "< Back a boundary").click()
    assert p._gw_idx == 0 and viewer.step[0] == 201


# ----------------------------------------------- a typed frame, and the candidates

def test_a_typed_frame_is_reached_with_go_to_frame_and_move(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    p._goto_spin.setValue(2150)
    fx.button(p, "Go").click()
    assert viewer.step[0] == 2150
    fx.button(p, "Here").click()
    assert p.boundaries == [2001, 2150, 3801, 5601] and p._calls[2150]["action"] == "moved"


def test_candidates_are_labelled_by_frame_and_jump_there(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    chips = [b for b in p.findChildren(QAbstractButton) if b.text().startswith("f=")]
    assert sorted(b.text() for b in chips) == ["f=2035", "f=34", "f=3874", "f=5714", "f=7553"]
    chip = next(b for b in chips if b.text() == "f=2035")
    assert "4 of 4 corners agree, agreement 1.00" in chip.toolTip()
    assert "(" not in chip.text()
    chip.click()
    assert viewer.step[0] == 2035
    fx.button(p, "Here").click()
    assert p.boundaries == [2001, 2035, 3801, 5601] and p._calls[2035]["action"] == "moved"


def test_a_candidate_reaches_its_frame_in_a_real_napari_viewer(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    napari = pytest.importorskip("napari")
    import mousereach.review.fix_segmentation_widget as w_mod
    app, _, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=4, human=False,
                               reason="segmentation: cuts wrong")
    viewer = napari.Viewer(show=False)
    viewer.add_image(np.zeros((6000, 4, 4), dtype="uint8"))
    p.viewer = viewer
    chip = next(b for b in p.findChildren(QAbstractButton) if b.text() == "f=2035")
    chip.click()
    assert int(viewer.dims.current_step[0]) == 2035
    fx.button(p, "Here").click()
    assert p.boundaries == [2001, 2035, 3801, 5601] and p._calls[2035]["action"] == "moved"
    # The viewer is left open: closing it makes napari draw, which a machine
    # without an OpenGL screen cannot do.


# ------------------------------------------------------------ width

def test_no_text_makes_the_panel_wider_than_its_smallest_allowed_width(tmp_path, monkeypatch):
    before = fx.use_real_font()
    if before is None:
        pytest.skip("no UI font on this machine: offscreen text is about twice as wide")
    try:
        from mousereach.review.small_screen import PANEL_MIN_CAP_PX
        app, viewer, p = fx.build_panel(tmp_path, monkeypatch, calls_for=18)
        for lbl in p._scroll_body.findChildren(QLabel):
            assert lbl.wordWrap(), lbl.text()
        assert p._queue_line.wordWrap()
        assert p._scroll_body.minimumSizeHint().width() <= PANEL_MIN_CAP_PX
        p.resize(PANEL_MIN_CAP_PX, 900)
        p.show()
        app.processEvents()
        assert p._scroll_area.horizontalScrollBar().maximum() == 0
    finally:
        fx._APP.setFont(before)


# ------------------------------------------------------------ the shared help button

def test_the_help_button_reads_its_text_when_pressed_and_shows_angle_brackets(monkeypatch):
    from qtpy.QtWidgets import QApplication, QHBoxLayout, QTextBrowser
    from mousereach.review import help_button
    app = QApplication.instance() or QApplication([])
    shown = []

    class Dialog:
        def __init__(self, title, text, parent=None):
            shown.append(text)

        def exec_(self):
            pass

    monkeypatch.setattr(help_button, "HelpDialog", Dialog)
    texts = iter(["first", "second"])
    row = QHBoxLayout()
    btn = help_button.attach_help(row, "Tool", lambda: next(texts))
    btn.click(); btn.click()
    assert shown == ["first", "second"]
    monkeypatch.undo()
    dlg = help_button.HelpDialog("Tool", "the <seg and seg> buttons & more")
    assert "the <seg and seg> buttons & more" in dlg.findChild(QTextBrowser).toPlainText()
    btn2 = help_button.attach_help(QHBoxLayout(), "Tool", "plain text")   # a string still works
    assert btn2.text() == "?"


def test_a_save_leaves_one_short_line_and_the_whole_account_behind_the_question_mark(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=2)
    fx.button(p, "Yes").click()
    fx.button(p, "Yes").click()
    fx.button(p, "Save these cuts").click()
    assert p.status.text() == "Saved 2 cuts. Released."
    assert len(p.status.text()) <= len(QUESTION_1_OF_21)
    assert "Original archived." in p.status.toolTip()
    help_ = fx.help_text(p)
    assert "THE LAST SAVE: Saved 2 cuts for %s (0 added, 0 removed). Original archived." % fx.STEM in help_
    assert "Released back to the pipeline" in help_ or "Run the pipeline now" in help_


def test_a_save_that_does_not_let_the_video_leave_says_so_in_two_words(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=2, human=False,
                                    reason="flagged session")
    fx.button(p, "Yes").click()
    fx.button(p, "Yes").click()
    fx.button(p, "Save these cuts").click()
    assert p.status.text() == "Saved 2 cuts. Not released."
    assert "NOT auto-released" in p.status.toolTip()
    assert not (tmp_path / "Review" / "deep_review" / fx.STEM
                / ("%s_deep_review_cleared.json" % fx.STEM)).exists()


def test_no_text_on_the_panel_is_longer_than_the_question_in_any_state(tmp_path, monkeypatch):
    # Every message the walk and a save can leave on the panel, one after the
    # other, on a video with no cuts at all and on one with cuts.
    def check(p):
        limit = max(len(p.gw_plain.text()), len(QUESTION_1_OF_21))
        for t in fx.visible_texts(p):
            if t.startswith(("Frame:", "Time:")):
                continue
            assert len(t) <= limit and "\n" not in t, t
    app, viewer, p = fx.build_panel(tmp_path / "a", monkeypatch, n_cuts=3, human=False,
                                    reason="segmentation: cuts wrong")
    check(p)
    viewer.step[0] = 201
    fx.button(p, "Here").click()                       # moves onto the frame it is on
    check(p)
    viewer.step[0] = 2001
    fx.button(p, "Here").click()                       # onto another boundary or a free frame
    check(p)
    viewer.step[0] = 2500
    fx.button(p, "Here").click()                       # the last answer
    assert p.gw_status.text() == "3 of 21 boundaries answered."
    check(p)
    fx.button(p, "Save these cuts").click()
    check(p)
    app, viewer, p = fx.build_panel(tmp_path / "b", monkeypatch, n_cuts=1, human=False)
    p.boundaries = []
    p._gw_load()
    assert p.gw_plain.text() == "No boundary yet. Is the wall on the slit middle here?"
    check(p)
    viewer.dims.current_step = []
    p.boundaries = [100]
    p._gw_load()
    fx.button(p, "Here").click()
    check(p)
    app, viewer, p = fx.build_panel(tmp_path / "c", monkeypatch, uncut=True)
    check(p)


# --------------------------------------- nothing to ask about: the "Add" state

def _answers_shown(p):
    return [b.text() for b in p.findChildren(QAbstractButton)
            if b.text() in ("Yes", "Here", "None", "Add") and b.isVisibleTo(p)]


def _uncut(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, uncut=True,
                                    reason="segmentation_failed: synthetic")
    p._pose_frames = 40000
    return viewer, p


def test_a_video_with_no_boundaries_asks_to_add_one_and_has_one_big_button(tmp_path, monkeypatch):
    viewer, p = _uncut(tmp_path, monkeypatch)
    assert p.gw_plain.text() == "No boundary yet. Is the wall on the slit middle here?"
    assert _answers_shown(p) == ["Add"]
    assert "< Back a boundary" in fx.visible_texts(p)
    assert "frame the video is on" in p.add_button.toolTip()
    assert p.add_button.minimumHeight() >= 56
    assert len(p.gw_plain.text()) <= len(QUESTION_1_OF_21)


def test_add_puts_a_boundary_on_the_frame_the_video_is_on_and_counts_them(tmp_path, monkeypatch):
    viewer, p = _uncut(tmp_path, monkeypatch)
    viewer.step[0] = 500
    fx.button(p, "Add").click()
    assert p.boundaries == [500] and p._calls[500]["action"] == "added"
    assert p.gw_plain.text() == "1 of 21 boundaries set. Add the next one?"
    viewer.step[0] = 2300
    fx.button(p, "Add").click()
    assert p.boundaries == [500, 2300]
    assert p.gw_plain.text() == "2 of 21 boundaries set. Add the next one?"
    assert _answers_shown(p) == ["Add"]
    viewer.step[0] = 2300
    fx.button(p, "Add").click()                       # a frame that is already a cut
    assert p.boundaries == [500, 2300]
    assert p.status.text() == "There is already a cut at frame 2300."


def test_add_does_what_the_cut_tables_add_button_does(tmp_path, monkeypatch):
    viewer, p = _uncut(tmp_path / "a", monkeypatch)
    viewer.step[0] = 700
    fx.button(p, "Add").click()
    viewer2, q = _uncut(tmp_path / "b", monkeypatch)
    viewer2.step[0] = 700
    fx.button(q, "Add a cut at the current frame").click()
    assert p.boundaries == q.boundaries == [700]
    assert {k: v["action"] for k, v in p._calls.items()} == {k: v["action"] for k, v in q._calls.items()}


def test_the_panel_moves_between_asking_and_adding(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=3)
    assert _answers_shown(p) == ["Yes", "Here", "None"]
    fx.button(p, "Yes").click(); fx.button(p, "Yes").click()
    assert _answers_shown(p) == ["Yes", "Here", "None"]
    fx.button(p, "Yes").click()                       # the last one answered
    assert _answers_shown(p) == ["Add"]
    assert p.gw_plain.text() == "3 of 21 boundaries set. Add the next one?"
    viewer.step[0] = 7000
    fx.button(p, "Add").click()                       # a missing one
    assert p.boundaries == [201, 2001, 3801, 7000]
    assert p.gw_plain.text() == "4 of 21 boundaries set. Add the next one?"
    fx.button(p, "< Back a boundary").click()         # back to the last boundary: asking again
    assert _answers_shown(p) == ["Yes", "Here", "None"]
    assert p.gw_plain.text() == "Boundary 4 of 4, frame 7000. Is the wall on the slit middle here?"
    fx.button(p, "None").click()                      # removing it leaves nothing to ask
    assert p.boundaries == [201, 2001, 3801] and _answers_shown(p) == ["Add"]
    # Back to the algorithm's cuts starts the walk again.
    p._reset()
    assert _answers_shown(p) == ["Yes", "Here", "None"] and p._gw_idx == 0


def test_removing_the_only_boundary_leaves_the_add_button(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=1)
    fx.button(p, "None").click()
    assert p.boundaries == [] and _answers_shown(p) == ["Add"]
    assert p.gw_plain.text() == "No boundary yet. Is the wall on the slit middle here?"


def test_with_no_video_loaded_here_and_add_refuse_and_place_nothing(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    p._video_ok = False
    viewer.step[0] = 2
    fx.button(p, "Here").click()
    assert p.boundaries == [201, 2001, 3801, 5601] and p._calls == {}
    assert p.gw_status.text() == "No video loaded"
    viewer2, q = _uncut(tmp_path / "u", monkeypatch)
    q._video_ok = False
    viewer2.step[0] = 2
    fx.button(q, "Add").click()
    assert q.boundaries == [] and q._calls == {}
    assert q.gw_status.text() == "No video loaded" and q.status.text() == "No video loaded"
    fx.button(q, "Add a cut at the current frame").click()      # the cut table says the same
    assert q.boundaries == []
    # Yes needs no video: it places nothing by the playhead.
    fx.button(p, "Yes").click()
    assert p._calls[201]["action"] == "accepted"


def test_loading_a_video_that_has_no_file_clears_the_loaded_flag(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch)
    assert p._has_video()
    p._load_video(tmp_path / "Review" / "deep_review" / fx.STEM, fx.STEM)    # no mp4 anywhere
    assert not p._has_video()


# ---------------------------------------- adding cuts saves what it always saved

GOLDEN = Path(__file__).parent / "golden_fix_segmentation"


def _lf(path):
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


def _saved_after(tmp_path, monkeypatch, build_kw, steps):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, **build_kw)
    p._pose_frames = 40000
    for kind, arg in steps:
        if kind == "add":
            viewer.step[0] = arg
            fx.button(p, "Add").click()
        else:
            fx.button(p, "Yes").click()
    fx.button(p, "Save these cuts").click()
    saved = fx.tree_text(tmp_path)
    base = "Review/deep_review/%s/%s" % (fx.STEM, fx.STEM)
    return saved[base + "_segments.json"], saved[base + "_deep_review_cleared.json"]


def test_cuts_added_to_a_video_with_none_save_the_files_the_cut_tables_add_always_did(tmp_path, monkeypatch):
    # GOLDEN: written by the code before the change, with the same run driven
    # through the add control it had ("Add a cut at the current frame").
    seg, marker = _saved_after(tmp_path, monkeypatch,
                               dict(uncut=True, reason="segmentation_failed: synthetic"),
                               [("add", 500), ("add", 2300), ("add", 4100), ("add", 5900)])
    assert seg == _lf(GOLDEN / "from_nothing_saved.golden")
    assert marker == _lf(GOLDEN / "from_nothing_cleared.golden")


def test_cuts_added_after_a_finished_walk_save_the_files_the_cut_tables_add_always_did(tmp_path, monkeypatch):
    seg, marker = _saved_after(tmp_path, monkeypatch,
                               dict(n_cuts=3, human=False, reason="segmentation: cuts wrong"),
                               [("yes", 0), ("yes", 0), ("yes", 0), ("add", 7000), ("add", 9000)])
    assert seg == _lf(GOLDEN / "after_walk_saved.golden")
    assert marker == _lf(GOLDEN / "after_walk_cleared.golden")


# --------------------------------------- four small points of the review

def test_the_second_click_of_a_double_click_does_not_re_add_the_boundary_just_removed(tmp_path, monkeypatch):
    from qtpy.QtTest import QTest
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=1)
    monkeypatch.setattr(fsw, "ADD_DELAY_MS", 400)
    fx.button(p, "None").click()                   # removes the last boundary: the panel offers Add
    fx.button(p, "Add").click()                    # ... and the second click of the double-click
    assert p.boundaries == []
    assert [c["action"] for c in p._removed_calls] == ["removed"] and p._calls == {}
    QTest.qWait(600)                               # a moment later Add takes a click
    viewer.step[0] = 900
    fx.button(p, "Add").click()
    assert p.boundaries == [900] and p._calls[900]["action"] == "added"


def test_the_second_click_on_the_last_yes_does_not_add_a_boundary(tmp_path, monkeypatch):
    viewer, p = _fresh(tmp_path, monkeypatch, n_cuts=2)
    monkeypatch.setattr(fsw, "ADD_DELAY_MS", 400)
    fx.button(p, "Yes").click()
    fx.button(p, "Yes").click()                    # the last answer: Add appears under the pointer
    fx.button(p, "Add").click()
    assert p.boundaries == [201, 2001] and set(p._calls) == {201, 2001}
    assert not p.add_button.isEnabled()
    p._add_timer.timeout.emit()                    # the wait is over
    assert p.add_button.isEnabled()


def test_a_new_state_does_not_keep_the_last_states_line(tmp_path, monkeypatch):
    # After the last answer the line says "2 of 21 boundaries answered."; the next
    # video, which has no cuts at all, must not still say it.
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, n_cuts=2, human=False,
                                    reason="segmentation: cuts wrong")
    fx.make_bundle(tmp_path, stem="20990101_ABC9902_P1", uncut=True,
                   reason="segmentation_failed: synthetic")
    p._queue.append(tmp_path / "Review" / "deep_review" / "20990101_ABC9902_P1")
    fx.button(p, "Yes").click(); fx.button(p, "Yes").click()
    assert p.gw_status.text() == "2 of 21 boundaries answered."
    fx.button(p, "Save these cuts").click()
    assert p.video_stem == "20990101_ABC9902_P1"
    assert p.gw_plain.text() == "No boundary yet. Is the wall on the slit middle here?"
    assert p.gw_status.text() == ""
    # and when the walk switches states in the middle of a video
    viewer2, q = _fresh(tmp_path / "x", monkeypatch, n_cuts=1)
    fx.button(q, "Yes").click()
    assert q.gw_status.text() == "1 of 21 boundaries answered."
    fx.button(q, "< Back a boundary").click()
    assert q.gw_status.text() == ""


CUTS_AND_CANDIDATES = dict(n_cuts=4, human=False, reason="segmentation: cuts wrong",
                           cand_frames=(100, 190, 2010, 3800, 5600))


def _select_candidate(p, frame):
    rows = [i for i, c in enumerate(p._cand_rows) if int(c["frame"]) == frame]
    p.cand_table.selectRow(rows[0])


def _accepted(p):
    return sorted(f for f, c in p._calls.items() if c["action"] == "accepted")


def test_dropping_an_earlier_cut_under_more_leaves_yes_acting_on_the_cut_shown(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, **CUTS_AND_CANDIDATES)
    fx.button(p, "Yes").click()                       # 201 answered; the question shows 2001
    assert p.gw_plain.text() == "Boundary 2 of 4, frame 2001. Is the wall on the slit middle here?"
    p.more_section.set_expanded(True)
    _select_candidate(p, 190)
    p._drop_selected()                                # drops the cut at 201, before the one shown
    assert p.boundaries == [2001, 3801, 5601]
    assert p.gw_plain.text() == "Boundary 1 of 3, frame 2001. Is the wall on the slit middle here?"
    fx.button(p, "Yes").click()
    assert _accepted(p) == [2001]                     # the cut that was shown, not 3801


def test_adding_a_cut_under_more_leaves_yes_acting_on_the_cut_shown(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, **CUTS_AND_CANDIDATES)
    fx.button(p, "Yes").click()                       # the question shows 2001
    p.more_section.set_expanded(True)
    _select_candidate(p, 100)
    p._use_selected()                                 # a cut at 100, before the one shown
    assert p.boundaries == [100, 201, 2001, 3801, 5601]
    assert p.gw_plain.text() == "Boundary 3 of 5, frame 2001. Is the wall on the slit middle here?"
    viewer.step[0] = 2001
    fx.button(p, "Yes").click()
    assert _accepted(p) == [201, 2001]
    viewer.step[0] = 150
    p._add_here()                                     # "Add a cut at the current frame", also under More
    assert p.boundaries == [100, 150, 201, 2001, 3801, 5601]
    assert p.gw_plain.text() == "Boundary 5 of 6, frame 3801. Is the wall on the slit middle here?"
    fx.button(p, "Yes").click()
    assert 3801 in _accepted(p)


def test_dropping_the_cut_shown_shows_the_next_one_and_yes_acts_on_it(tmp_path, monkeypatch):
    app, viewer, p = fx.build_panel(tmp_path, monkeypatch, **CUTS_AND_CANDIDATES)
    fx.button(p, "Yes").click()                       # the question shows 2001
    p.more_section.set_expanded(True)
    _select_candidate(p, 2010)
    p._drop_selected()                                # drops 2001 itself
    assert p.boundaries == [201, 3801, 5601]
    assert p.gw_plain.text() == "Boundary 2 of 3, frame 3801. Is the wall on the slit middle here?"
    assert viewer.step[0] == 3801
    fx.button(p, "Yes").click()
    assert _accepted(p) == [201, 3801]


def test_save_with_no_boundaries_says_so(tmp_path, monkeypatch):
    viewer, p = _uncut(tmp_path, monkeypatch)
    fx.button(p, "Save these cuts").click()
    assert p.status.text() == "Nothing to save"
    assert not list(tmp_path.rglob("*_segments.json")) and not (tmp_path / "_archived").exists()

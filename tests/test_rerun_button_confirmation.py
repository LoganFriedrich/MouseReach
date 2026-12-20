"""The Run Pipeline tab's "Re-run triage videos from segmentation..." button asks before it takes anything back.

Choosing a PROJECT takes back every video of it that waits in the triage queue, so the question says how many and says plainly that each is taken back and re-cut with the
segmenter; the default answer is Cancel, so pressing Enter changes nothing. Built with stand-ins for the dialogs (no window is opened) and invented project names.
"""
from types import SimpleNamespace

import pytest

from mousereach.pipeline import batch_widget as bw


class _Box:
    """a stand-in for QMessageBox that records what it was asked and answers as told"""
    Yes, No, Cancel = 0x4000, 0x10000, 0x400000
    asked = []
    answer = Cancel

    @classmethod
    def question(cls, parent, title, text, buttons=None, defaultButton=None):
        cls.asked.append({"title": title, "text": text, "buttons": buttons, "default": defaultButton})
        return cls.answer


@pytest.fixture(autouse=True)
def _fresh_box():
    _Box.asked, _Box.answer = [], _Box.Cancel


# ---------------------------------------------------------------- what the question says

def test_a_project_question_gives_the_count_and_says_every_matching_video_is_taken_back_and_re_cut_by_the_segmenter():
    text = bw.rerun_confirmation(37, "project PROJECT_A", by_project=True)
    assert "37" in text
    assert "every" in text.lower() and "triage queue" in text and "PROJECT_A" in text
    assert "taken back" in text and "re-cut" in text and "by the segmenter" in text and "trial" not in text


def test_a_list_question_still_gives_the_count_and_names_the_segmenter():
    text = bw.rerun_confirmation(3, "the list C:/x/list.txt", by_project=False)
    assert "3" in text and "taken back" in text and "by the segmenter" in text and "trial" not in text
    assert "every video" not in text.lower()                      # a list names its videos; it is not "every matching video"


def test_the_count_is_in_the_words_of_one_and_many():
    assert "1 video " in bw.rerun_confirmation(1, "project PROJECT_A", by_project=True)
    assert "2 videos" in bw.rerun_confirmation(2, "project PROJECT_A", by_project=True)


# ---------------------------------------------------------------- the dialog: Cancel is the default

def test_the_confirmation_offers_yes_and_cancel_and_cancel_is_the_default():
    ok = bw.confirm_rerun(None, 5, "project PROJECT_A", True, box=_Box)
    assert ok is False                                            # the stand-in answers Cancel
    ask = _Box.asked[0]
    assert ask["buttons"] == _Box.Yes | _Box.Cancel and ask["default"] == _Box.Cancel
    assert "5" in ask["text"] and "by the segmenter" in ask["text"] and ask["title"] == bw.RERUN_BUTTON_TEXT


def test_only_yes_goes_on():
    _Box.answer = _Box.Yes
    assert bw.confirm_rerun(None, 5, "project PROJECT_A", True, box=_Box) is True


# ---------------------------------------------------------------- the button's own handler

def _press(monkeypatch, project, ids, answer):
    """run the tab's handler with the dialogs stood in: the project asked for, the triage videos found, the answer given"""
    import qtpy.QtWidgets as qw
    from mousereach.watcher import rerun_from_segmentation as rr
    monkeypatch.setattr(qw.QInputDialog, "getText", staticmethod(lambda *a, **k: (project, True)))
    monkeypatch.setattr(rr, "triage_videos", lambda group=None: list(ids))
    monkeypatch.setattr(qw.QMessageBox, "question", staticmethod(lambda parent, title, text, buttons=None, defaultButton=None: (
        _Box.asked.append({"text": text, "buttons": buttons, "default": defaultButton}), answer(qw.QMessageBox))[1]))
    taken = []
    stub = SimpleNamespace(_chosen_log=[], rerun=lambda ids: taken.append(list(ids)))
    bw.UnifiedPipelineWidget._pick_and_rerun(stub)
    return taken, stub


def test_choosing_a_project_and_cancelling_takes_nothing_back(monkeypatch):
    import qtpy.QtWidgets as qw
    taken, stub = _press(monkeypatch, "PROJECT_A", ["20990101_ABC9901_P1", "20990101_ABC9902_P1"], lambda box: box.Cancel)
    assert taken == []
    ask = _Box.asked[0]
    assert "2 videos" in ask["text"] and "by the segmenter" in ask["text"] and "every" in ask["text"].lower()
    assert ask["default"] == qw.QMessageBox.Cancel and ask["buttons"] == qw.QMessageBox.Yes | qw.QMessageBox.Cancel


def test_choosing_a_project_and_saying_yes_takes_those_videos_back(monkeypatch):
    taken, stub = _press(monkeypatch, "PROJECT_A", ["20990101_ABC9901_P1", "20990101_ABC9902_P1"], lambda box: box.Yes)
    assert taken == [["20990101_ABC9901_P1", "20990101_ABC9902_P1"]]

"""An answer given on the phone triage window is the same answer as one given
in the desktop review window: the same files, byte for byte.

WHY: the phone window exists so a reviewer can answer triage pellets away
from the desk. Its answers must be indistinguishable from the window's, or
every later step (the return scan, the results step, the corpus index)
would have to know where an answer came from. So the window never builds or
writes a review itself: both call review/triage_answers.py (the record,
the checks, the save).

The proof: one bundle, answered once by the real review window (napari,
offscreen) and once by the phone session, starting from the same copy each
time, with the clock and login fixed. Every file the save writes -- the
bundle's review file, the durable copy and the shared index -- is compared.
Built under tmp_path with invented ids.
"""
import difflib
import shutil
from pathlib import Path

import pytest
from qtpy.QtGui import QShowEvent

from phone_triage_support import (STEM, freeze_clock_and_name, make_bundle,
                                  point_roots_at)

napari = pytest.importorskip("napari")


@pytest.fixture(scope="module")
def viewer():
    # As in test_typing_never_runs_video_keys: one viewer, never closed (a
    # machine without an OpenGL screen cannot draw a layer removal).
    yield napari.Viewer(show=False)


def _written(tmp_path: Path):
    """Every file under the tree except the claim markers (who has the video
    open, not part of the answer), by relative path."""
    out = {}
    for p in sorted(tmp_path.rglob("*")):
        if p.is_file() and ".review_claims" not in p.parts:
            out[p.relative_to(tmp_path).as_posix()] = p.read_bytes()
    return out


def _desktop_answer(viewer, bundle, outcome, reach_index, notes, bounds=None):
    import json
    from mousereach.review import review_claims
    from mousereach.review.causal_review_io import bundle_manifest_path
    from mousereach.review.causal_review_widget import CausalReviewWidget
    w = CausalReviewWidget(viewer, triage_only=True)
    dock = viewer.window.add_dock_widget(w, area="right")
    w.showEvent(QShowEvent())
    manifest = json.loads(bundle_manifest_path(bundle).read_text(encoding="utf-8"))
    w.load_from_manifest(manifest, bundle)
    assert w._segment_list[w._current_seg_idx]["segment_num"] == 1
    q = w._q_widgets
    if outcome is not None:
        q["_outcome_combo"].setCurrentText(outcome)
    if reach_index is not None:
        q["_reach_picker"]["reach_group"].button(reach_index).click()   # as a person clicks
    if bounds is not None:                  # the frames corrected in the bounds row
        q["_reach_picker"]["bounds_start"].setValue(bounds[0])
        q["_reach_picker"]["bounds_end"].setValue(bounds[1])
    w._notes_edit.setPlainText(notes)
    # "Save" with the answer on screen. (Pressed after "Save Segment + Next"
    # it would also store the NEXT pellet, shown but not answered, as left
    # open; the phone stores nothing for a pellet the person has not seen.)
    w._save_review()
    w._release_video_file()
    review_claims.release(bundle)
    viewer.window.remove_dock_widget(dock)


def _phone_answer(queue, monkeypatch, outcome, reach_index, notes, bounds=None):
    """The same answer given in the phone triage window, by its buttons."""
    from qtpy.QtCore import Qt
    from mousereach.review.phone_triage.session import TriageSession
    from mousereach.review.phone_triage.window import TriagePanel
    # "No outcome picked: save as open?" is answered "Save as open".
    monkeypatch.setattr(TriagePanel, "_ask", lambda self, text, buttons: buttons[-1][1])
    s = TriageSession(queue)
    p = TriagePanel(s)
    p.resize(400, 840)
    p.load()
    assert p.S["segment_num"] == 1
    if outcome is not None:
        p.out_buttons[outcome].click()
    if reach_index is not None:
        row = next(p.reach_list.item(i) for i in range(p.reach_list.count())
                   if p.reach_list.item(i).data(Qt.UserRole) == reach_index)
        p._reach_tapped(row)                    # a tap on the reach row
        p.did_btn.click()
    if bounds is not None:                      # "start here" / "end here"
        p.show_frame(bounds[0])
        p.start_btn.click()
        p.show_frame(bounds[1])
        p.end_btn.click()
    p.notes.setPlainText(notes)
    saved_before = s.saved_here
    p.save_btn.click()
    assert s.saved_here == saved_before + 1
    s.release()


@pytest.mark.parametrize("outcome,reach_index,notes,bounds", [
    ("retrieved", 1, "paw took it on the second reach", None),
    ("displaced_sa", 0, "", None),
    ("displaced_outside", 1, "", (102, 110)),     # "start here" / "end here"
    ("untouched", None, "nothing reached it", None),
    (None, None, "could not tell", None),          # saved as left open
])
def test_phone_and_desktop_write_identical_files(tmp_path, monkeypatch, viewer,
                                                  outcome, reach_index, notes, bounds):
    queue = point_roots_at(tmp_path / "work", monkeypatch)
    freeze_clock_and_name(monkeypatch)
    bundle = make_bundle(queue)
    before = tmp_path / "before"
    shutil.copytree(tmp_path / "work", before)

    _desktop_answer(viewer, bundle, outcome, reach_index, notes, bounds)
    desktop = _written(tmp_path / "work")

    shutil.rmtree(tmp_path / "work")
    shutil.copytree(before, tmp_path / "work")
    _phone_answer(queue, monkeypatch, outcome, reach_index, notes, bounds)
    phone = _written(tmp_path / "work")

    review = f"Processing/Review/triage/{STEM}/{STEM}_causal_review.json"
    assert review in phone and review in desktop
    assert any(k.startswith("nas/") and k.endswith("_causal_review.json") for k in phone)
    assert sorted(phone) == sorted(desktop)
    for k in phone:
        assert phone[k] == desktop[k], k + "\n" + "\n".join(difflib.unified_diff(
            desktop[k].decode("utf-8", "replace").splitlines(),
            phone[k].decode("utf-8", "replace").splitlines(),
            "desktop", "phone", lineterm="", n=2))

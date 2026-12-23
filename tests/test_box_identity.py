"""Box identity check (video_prep/box_identity.py): does each box of the
recording picture show its own camera? The strip above each reference square
is compared with saved reference marks; it is never read and never guessed.
Everything here is drawn, and reference marks are only ever saved under the
test's own temporary folder.
"""
import datetime
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mousereach.video_prep import box_alignment as ba
from mousereach.video_prep import box_identity as bi
from test_box_alignment import TARGETS, collage, draw

PC = "TestPC"


@pytest.fixture(autouse=True)
def own_store(monkeypatch, tmp_path):
    """No test reads the lab's settings or touches this user's saved marks."""
    monkeypatch.setattr(ba, "_lab", lambda: {})
    monkeypatch.setattr(bi, "store_root", lambda: tmp_path / "marks")


def box(mark, shift=(0, 0), noise=0, **kw):
    """A box picture with a blurred handwritten-like mark (strokes of seed
    ``mark``) on the pale strip above the square; ``shift`` moves the whole
    picture's content as a nudged camera would, ``noise`` adds pixel noise."""
    x, y = 84 + shift[0], 452 + shift[1]
    img = draw(x=x, y=y, **kw)
    if mark is not None:
        rng = np.random.default_rng(mark)
        layer = np.zeros(img.shape[:2], np.uint8)
        for _ in range(4):
            a = (int(x - 60 + rng.integers(0, 95)), int(y - 120 + rng.integers(0, 65)))
            b = (int(x - 60 + rng.integers(0, 95)), int(y - 120 + rng.integers(0, 65)))
            cv2.line(layer, a, b, 255, 4)
        layer = cv2.GaussianBlur(layer, (0, 0), 2.0).astype(float)[..., None] / 255.0
        img = (img * (1 - 0.7 * layer) + np.array([90, 40, 60]) * 0.7 * layer).astype(np.uint8)
    if noise:
        img = np.clip(img.astype(float) + np.random.default_rng(99).normal(0, noise, img.shape),
                      0, 255).astype(np.uint8)
    return img


def boxes(marks=range(1, 9), **kw):
    return [box(m, **kw) for m in marks]


def results_of(tiles):
    return ba.describe(ba.compare(ba.measure_tiles([tiles]), TARGETS, PC))


def saved(tmp_path, tiles, **kw):
    return bi.save_references(tiles, results_of(tiles), PC, tmp_path / "refs", **kw)


def files(tmp_path, tiles, name="frame.png"):
    frame = tmp_path / name
    cv2.imwrite(str(frame), collage(tiles))
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(TARGETS), encoding="utf-8")
    return str(frame), str(targets)


# --- the strip and its likeness -------------------------------------------------

def test_the_strip_is_cut_from_the_crosshair_wherever_the_box_sits():
    here = box(3)
    there = box(3, shift=(5, -6))
    a = bi.mark_patch(here, ba.measure_tile(here))
    b = bi.mark_patch(there, ba.measure_tile(there))
    assert a.shape == b.shape
    assert bi.likeness(a, b) > 0.95
    other = box(4)
    assert bi.likeness(a, bi.mark_patch(other, ba.measure_tile(other))) < 0.7


def test_light_and_exposure_do_not_count():
    tile = box(2)
    dim = (tile * 0.75).astype(np.uint8)
    a = bi.mark_patch(tile, ba.measure_tile(tile))
    assert bi.likeness(a, bi.mark_patch(dim, ba.measure_tile(dim))) > 0.95


def test_no_square_no_strip_and_no_likeness():
    blank = draw(square=False)
    assert bi.mark_patch(blank, ba.measure_tile(blank)) is None
    tile = box(1)
    assert np.isnan(bi.likeness(bi.mark_patch(tile, ba.measure_tile(tile)), None))


# --- saving the references ------------------------------------------------------

def test_references_are_saved_with_the_date_and_the_newest_is_used(tmp_path):
    first = datetime.datetime(2030, 1, 2, 3, 4, 5)
    lines = saved(tmp_path, boxes(), now=first)
    folder = tmp_path / "refs" / PC / "2030-01-02_030405"
    assert sorted(p.name for p in folder.iterdir()) == \
        ["box%d.png" % b for b in range(1, 9)] + ["saved.json"]
    assert json.loads((folder / "saved.json").read_text())["saved"] == "2030-01-02T03:04:05"
    assert lines[0].startswith("Box 1: saved (margin ")
    assert "8 box(es) saved" in lines[-1]
    # A later save of two boxes only replaces those two; the rest stay.
    tiles = boxes()
    tiles[2:] = [draw(square=False)] * 6
    saved(tmp_path, tiles, now=first + datetime.timedelta(days=1))
    refs = bi.load_references(PC, tmp_path / "refs")
    assert sorted(refs) == list(range(1, 9))
    assert refs[1].saved == "2030-01-03_030405" and refs[5].saved == "2030-01-02_030405"


def test_a_box_off_target_is_not_saved_unless_forced(tmp_path):
    tiles = boxes()
    tiles[3] = box(4, shift=(30, 0))
    tiles[6] = draw(square=False)
    lines = saved(tmp_path, tiles)
    assert any(l.startswith("Box 4: NOT saved - the box is off target") for l in lines)
    assert any(l.startswith("Box 7: NOT saved - its square was not found") for l in lines)
    assert sorted(bi.load_references(PC, tmp_path / "refs")) == [1, 2, 3, 5, 6, 8]
    bi.forget_references(PC, tmp_path / "refs")
    saved(tmp_path, tiles, force=True)
    assert sorted(bi.load_references(PC, tmp_path / "refs")) == [1, 2, 3, 4, 5, 6, 8]


def test_saving_says_which_marks_are_too_alike(tmp_path):
    lines = saved(tmp_path, boxes([1, 2, 3, 4, 5, 6, 7, 7]))
    assert "TOO LIKE BOX 8" in lines[6] and "TOO LIKE BOX 7" in lines[7]
    assert "TOO LIKE" not in lines[0]


def test_the_store_is_beside_this_users_settings_not_in_the_package(monkeypatch, tmp_path):
    monkeypatch.undo()
    import mousereach.config as config
    monkeypatch.setattr(config, "config_file_path", lambda: tmp_path / "home" / "config.json")
    assert bi.store_root() == tmp_path / "home" / "box_identity"


# --- the check ------------------------------------------------------------------

def test_every_box_in_its_place_is_confirmed(tmp_path):
    saved(tmp_path, boxes())
    report = bi.identify([boxes(shift=(2, -3), noise=4)], PC, tmp_path / "refs")
    assert [b.verdict for b in report.boxes] == [bi.IS_BOX] * 8
    assert [b.looks_like for b in report.boxes] == list(range(1, 9))
    assert all(b.margin >= bi.MIN_MARGIN for b in report.boxes)
    assert not report.any_wrong and not report.unsure
    assert "Every box shows its own camera." in bi.table(report)


def test_two_swapped_cameras_are_named_as_a_pair(tmp_path):
    saved(tmp_path, boxes())
    tiles = boxes(noise=4)
    tiles[2], tiles[6] = tiles[6], tiles[2]
    report = bi.identify([tiles], PC, tmp_path / "refs")
    verdicts = {b.box: (b.verdict, b.looks_like) for b in report.boxes}
    assert verdicts[3] == (bi.WRONG, 7) and verdicts[7] == (bi.WRONG, 3)
    assert all(v == (bi.IS_BOX, k) for k, v in verdicts.items() if k not in (3, 7))
    assert report.any_wrong
    text = bi.table(report)
    assert "Box 3: LOOKS LIKE BOX 7 - WRONG CAMERA?" in text
    assert "Boxes 3 and 7 are SWAPPED" in text
    assert "WRONG CAMERA in box 3, 7." in text
    text.encode("ascii")


def test_three_cameras_moved_round_are_each_named(tmp_path):
    saved(tmp_path, boxes())
    tiles = boxes()
    tiles[0], tiles[1], tiles[2] = tiles[1], tiles[2], tiles[0]
    report = bi.identify([tiles], PC, tmp_path / "refs")
    assert [(b.verdict, b.looks_like) for b in report.boxes[:3]] == \
        [(bi.WRONG, 2), (bi.WRONG, 3), (bi.WRONG, 1)]
    assert "Box 1 shows the camera of box 2." in report.notes


def test_one_camera_shown_twice_is_said(tmp_path):
    saved(tmp_path, boxes())
    tiles = boxes()
    tiles[4] = tiles[1]
    report = bi.identify([tiles], PC, tmp_path / "refs")
    assert (report.boxes[4].verdict, report.boxes[4].looks_like) == (bi.WRONG, 2)
    assert report.boxes[1].verdict == bi.IS_BOX
    assert any("one camera is used twice" in n for n in report.notes)


def test_marks_too_alike_are_never_guessed(tmp_path):
    marks = [1, 2, 3, 4, 5, 6, 7, 7]
    saved(tmp_path, boxes(marks))
    for tiles in (boxes(marks), boxes(marks)[:6] + boxes(marks)[7:] + boxes(marks)[6:7]):
        report = bi.identify([tiles], PC, tmp_path / "refs")
        assert [b.verdict for b in report.boxes[6:]] == [bi.UNSURE, bi.UNSURE]
        assert "margin too small" in report.boxes[6].says
        assert not report.any_wrong and report.unsure == [7, 8]


def test_a_covered_or_changed_mark_cannot_be_confirmed_and_is_not_called_wrong(tmp_path):
    saved(tmp_path, boxes())
    tiles = boxes()
    tiles[0] = box(None)                 # the mark wiped off
    tiles[1] = box(77)                   # a mark nobody saved
    tiles[2] = draw(square=False)        # nothing to place the strip from
    report = bi.identify([tiles], PC, tmp_path / "refs")
    assert [b.verdict for b in report.boxes[:3]] == [bi.UNSURE] * 3
    assert "like no saved mark" in report.boxes[1].says
    assert "not found" in report.boxes[2].says
    assert not report.any_wrong
    assert any("Could NOT confirm box 1, 2, 3" in n for n in report.notes)


def test_without_saved_references_it_says_so_and_checks_nothing(tmp_path):
    report = bi.identify([boxes()], PC, tmp_path / "refs")
    assert {b.verdict for b in report.boxes} == {bi.NO_REFERENCE}
    assert not report.any_wrong
    assert "--save-references" in report.notes[0]


def test_several_stills_give_the_middle_likeness(tmp_path):
    saved(tmp_path, boxes())
    spoiled = boxes()
    spoiled[0] = box(None)
    report = bi.identify([boxes(), spoiled, boxes(noise=3)], PC, tmp_path / "refs")
    assert report.boxes[0].verdict == bi.IS_BOX


# --- the command and the window ---------------------------------------------------

def test_the_command_saves_then_checks_and_a_wrong_camera_exits_1(tmp_path, capsys):
    refs = str(tmp_path / "refs")
    frame, targets = files(tmp_path, boxes())
    base = ["--targets", targets, "--pc", PC, "--references", refs]

    assert ba.main([frame] + base) == 0          # nothing saved yet: said, not failed
    out = capsys.readouterr().out
    assert "Box identity" in out and "NOT checked" in out

    assert ba.main([frame, "--save-references"] + base) == 0
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Box 8: saved" in out and "Box identity" not in out

    assert ba.main([frame] + base) == 0
    out = capsys.readouterr().out
    assert "All 8 boxes on target." in out and "Every box shows its own camera." in out
    assert "Box 5: is box 5 (margin " in out

    tiles = boxes()
    tiles[0], tiles[4] = tiles[4], tiles[0]
    swapped, _ = files(tmp_path, tiles, "swapped.png")
    assert ba.main([swapped] + base) == 1        # aligned, but two cameras swapped
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "All 8 boxes on target." in out and "Boxes 1 and 5 are SWAPPED" in out

    assert ba.main([swapped, "--no-identity"] + base) == 0
    assert "Box identity" not in capsys.readouterr().out

    assert ba.main([swapped, "--json"] + base) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["identity"]["any_wrong"] is True
    assert data["identity"]["boxes"][0]["looks_like"] == 5

    tiles = boxes()
    tiles[3] = box(None)
    unsure, _ = files(tmp_path, tiles, "unsure.png")
    assert ba.main([unsure] + base) == 0         # cannot confirm is not a wrong camera
    out = capsys.readouterr().out
    assert "Box 4: cannot confirm" in out and "No wrong camera seen; 7 of 8" in out

    assert ba.main([frame, "--force"] + base) == 2


def test_the_command_does_not_save_a_box_that_is_off_target(tmp_path, capsys):
    refs = tmp_path / "refs"
    tiles = boxes()
    tiles[1] = box(2, shift=(0, -30))
    frame, targets = files(tmp_path, tiles)
    base = ["--targets", targets, "--pc", PC, "--references", str(refs)]
    assert ba.main([frame, "--save-references"] + base) == 1
    assert "Box 2: NOT saved" in capsys.readouterr().out
    assert sorted(bi.load_references(PC, refs)) == [1, 3, 4, 5, 6, 7, 8]
    assert ba.main([frame, "--save-references", "--force"] + base) == 1
    capsys.readouterr()
    assert sorted(bi.load_references(PC, refs)) == list(range(1, 9))


def test_the_help_explains_the_identity_part(capsys):
    with pytest.raises(SystemExit):
        ba.main(["--help"])
    out = capsys.readouterr().out
    out.encode("ascii")
    for word in ("box identity", "--save-references", "--no-identity", "--force",
                 "cannot confirm", "WRONG CAMERA", "never guesses"):
        assert word in out


def test_the_window_saves_the_marks_and_shows_the_identity_part(tmp_path):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.video_prep.alignment_dialog import AlignmentDialog
    frame, _ = files(tmp_path, boxes())
    dialog = AlignmentDialog()
    assert not dialog.save_btn.isEnabled()
    dialog.set_inputs([frame])
    assert dialog.save_btn.isEnabled()
    dialog.run_check()
    assert "NOT checked" in dialog.report.toPlainText()
    dialog.save_references()
    assert "Box 1: saved" in dialog.report.toPlainText()
    assert (tmp_path / "marks").is_dir()
    tiles = boxes()
    tiles[1], tiles[2] = tiles[2], tiles[1]
    swapped, _ = files(tmp_path, tiles, "swapped.png")
    dialog.set_inputs([swapped])
    dialog.run_check()
    app.processEvents()
    assert "Boxes 2 and 3 are SWAPPED" in dialog.report.toPlainText()

"""Box alignment check (video_prep/box_alignment.py): the reference square and
the tray pitch are measured from pictures, compared with the common target,
and the recording program's crop and scale that would put a box on target are
computed. Everything here is drawn: no recording is needed.
"""
import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mousereach.video_prep import box_alignment as ba
from mousereach.video_prep import box_identity

PINK = (150, 60, 235)        # BGR
RED = (70, 70, 225)
ORANGE = (40, 150, 240)
TRAY = (35, 35, 35)
WALL = (95, 95, 95)

TARGETS = {"target": {"x": 84, "y": 452, "pitch": 39.5, "pitch_mm": 10.0, "width": 49},
           "tolerance": {"x": 8, "y": 8, "width": 4, "pitch": 1.2}, "pcs": {}}


@pytest.fixture(autouse=True)
def no_lab_settings(monkeypatch, tmp_path):
    """No test reads this machine's or the lab's settings, or this user's saved
    reference marks."""
    monkeypatch.setattr(ba, "_lab", lambda: {})
    monkeypatch.setattr(box_identity, "store_root", lambda: tmp_path / "no_marks")


def draw(shape=(540, 480), x=84.0, y=452.0, width=49.0, pitch=39.5, colour=PINK,
         tray=True, phase=0.0, label=True, glare=0, square=True):
    """A box picture: bright cage above, the dark tray with its cell walls
    below, the reference square with its crosshair at (x, y). Sizes scale with
    ``width``, as a zoomed camera shows them."""
    height, wide = shape
    k = width / 49.0
    img = np.full((height, wide, 3), 235, np.uint8)
    top = int(round(y - 0.55 * width))
    img[max(top, 0):] = (120, 120, 120)
    if tray:
        img[max(top, 0):] = TRAY
        at = x + 0.8 * width + phase * pitch
        while at < wide:
            cv2.line(img, (int(round(at)), max(top, 0)), (int(round(at)), height - 1), WALL,
                     max(1, int(round(3 * k))))
            at += pitch
        row = int(round(y + 0.75 * width))
        if 0 <= row < height:
            cv2.line(img, (0, row), (wide - 1, row), WALL, max(1, int(round(3 * k))))
    if label:                           # a paper label on the cage
        cv2.rectangle(img, (int(40 * k), int(150 * k)), (int(130 * k), int(300 * k)),
                      ORANGE, -1)
    if square:
        half = width / 2.0
        cv2.rectangle(img, (int(round(x - half)), int(round(y - half))),
                      (int(round(x + half)) - 1, int(round(y + half)) - 1), colour, -1)
        cv2.circle(img, (int(round(x)), int(round(y))), max(3, int(round(7 * k))),
                   (20, 20, 20), max(2, int(round(3 * k))))
        if glare:                       # the lower edge washed out
            img[int(round(y + half)) - glare:int(round(y + half)) + 2,
                int(round(x - half)) - 3:int(round(x + half)) + 3] = 250
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def collage(tiles):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for tile, (x, y, w, h) in zip(tiles, ba.tile_boxes()):
        frame[y:y + h, x:x + w] = tile
    return frame


# --- measuring -----------------------------------------------------------------

@pytest.mark.parametrize("x,y,width,pitch", [(84, 452, 49, 39.5), (60, 430, 45, 37.0),
                                            (120, 470, 54, 43.0), (200, 300, 49, 39.5)])
def test_the_square_crosshair_and_pitch_are_measured(x, y, width, pitch):
    s = ba.measure_tile(draw(x=x, y=y, width=width, pitch=pitch))
    assert s.found and s.crosshair_seen
    assert abs(s.x - x) <= 1.5 and abs(s.y - y) <= 1.5
    assert abs(s.width - width) <= 2
    assert abs(s.pitch - pitch) <= 0.3


def test_a_red_square_is_found_and_an_orange_label_is_not_taken_for_it():
    s = ba.measure_tile(draw(colour=RED))
    assert s.found and abs(s.x - 84) <= 1.5 and abs(s.width - 49) <= 2
    assert not ba.measure_tile(draw(square=False)).found


def test_glare_on_the_lower_edge_moves_neither_width_nor_crosshair():
    s = ba.measure_tile(draw(glare=12))
    assert s.found
    assert s.height < 45                       # the height does read short
    assert abs(s.width - 49) <= 2
    assert abs(s.x - 84) <= 2 and abs(s.y - 452) <= 3


def test_the_tray_moving_behind_the_square_changes_nothing():
    a, b = (ba.measure_tile(draw(phase=p)) for p in (0.0, 0.45))
    assert abs(a.x - b.x) <= 1 and abs(a.y - b.y) <= 1 and abs(a.width - b.width) <= 1
    assert abs(a.pitch - b.pitch) <= 0.2


def test_without_a_tray_the_square_is_found_and_no_pitch_is_made_up():
    s = ba.measure_tile(draw(tray=False))
    assert s.found and s.pitch is None and abs(s.width - 49) <= 2


def test_a_covered_or_missing_square_is_not_found_never_guessed():
    covered = draw()
    covered[400:500, 40:140] = (60, 60, 60)    # a hand over it
    for picture in (covered, draw(square=False), np.zeros((540, 480, 3), np.uint8)):
        s = ba.measure_tile(picture)
        assert not s.found and s.why and s.x is None


def test_two_squares_in_one_picture_is_not_found():
    picture = draw()
    picture[428:477, 300:349] = PINK            # a second one on the tray
    s = ba.measure_tile(picture)
    assert not s.found and "more than one" in s.why


def test_a_pale_patch_of_skin_does_not_rival_the_square():
    picture = draw()
    cv2.ellipse(picture, (300, 250), (14, 11), 0, 0, 360, (150, 150, 200), -1)   # an ear
    s = ba.measure_tile(picture)
    assert s.found and abs(s.x - 84) <= 1.5


def test_a_colour_cast_over_the_whole_picture_is_allowed_for():
    picture = draw().astype(np.int16)
    picture[:, :, 2] += 18                     # pinkish light on everything
    picture[:, :, 0] += 10
    s = ba.measure_tile(np.clip(picture, 0, 255).astype(np.uint8))
    assert s.found and abs(s.x - 84) <= 2 and abs(s.width - 49) <= 3


def test_a_far_off_camera_is_still_measured():
    """Another kind of camera on a source tuned for the first kind: the square
    is small and elsewhere."""
    s = ba.measure_tile(draw(x=125, y=382, width=32, pitch=25.8))
    assert s.found and abs(s.x - 125) <= 1.5 and abs(s.width - 32) <= 2
    assert abs(s.pitch - 25.8) <= 0.3


def test_a_frame_is_split_into_eight_boxes_in_order():
    xs = [60, 70, 80, 90, 100, 110, 120, 130]
    squares = ba.measure_frame(collage([draw(x=x) for x in xs]))
    assert [round(s.x / 10) * 10 for s in squares] == xs


def test_a_window_screenshot_is_refused_by_its_size():
    with pytest.raises(ba.InputError) as e:
        ba.measure_frame(np.zeros((1020, 1120, 3), np.uint8))
    assert "1120x1020" in str(e.value) and "screenshot" in str(e.value).lower()


def test_several_frames_give_the_median_and_a_minority_does_not_count():
    good = [ba.Square(True, 48, 45, x, 450, True, pitch=39.5) for x in (80, 84, 120)]
    assert ba.combine(good).x == 84
    missing = ba.Square(False, why="covered")
    assert ba.combine(good[:2] + [missing]).found
    out = ba.combine([good[0], missing, missing])
    assert not out.found and "1 of 3" in out.why


def test_pictures_are_read_from_files_as_a_frame_or_as_eight_boxes(tmp_path):
    frame = tmp_path / "frame.png"
    cv2.imwrite(str(frame), collage([draw()] * 8))
    assert all(s.found for s in ba.measure_paths([frame]))
    tiles = []
    for i in range(8):
        tiles.append(tmp_path / ("box%d.png" % i))
        cv2.imwrite(str(tiles[-1]), draw(x=80 + i))
    assert [round(s.x) for s in ba.measure_paths(tiles)] == list(range(80, 88))
    with pytest.raises(ba.InputError):
        ba.measure_paths(tiles[:3])
    with pytest.raises(ba.InputError):
        ba.measure_paths([tmp_path / "none.png"])


# --- comparing -----------------------------------------------------------------

def _result(**kw):
    square = ba.Square(True, kw.pop("width", 49), 45, kw.pop("x", 84), kw.pop("y", 452),
                       True, pitch=kw.pop("pitch", 39.5))
    return ba.describe(ba.compare([square], TARGETS, "any"))[0]


def test_inside_the_tolerance_is_on_target():
    r = _result(x=90, y=446, pitch=40.5)
    assert r.status == ba.ON_TARGET and r.says == "Box 1: on target"


def test_off_target_says_which_way_and_how_far():
    r = _result(x=114, y=460)
    assert r.status == ba.OFF_TARGET and r.zoom_ok and not r.position_ok
    assert "move view 30 px left, 8 px up" in r.says
    r = _result(x=60, y=420)
    assert "24 px right, 32 px down" in r.says
    r = _result(pitch=35.27)
    assert not r.zoom_ok and "zoom in 12%" in r.says
    assert "zoom out 8.4%" in _result(pitch=43.13).says


def test_zoom_is_judged_by_the_tray_pitch_when_there_is_one():
    """Squares are not all the same apparent size; the tray is."""
    r = _result(width=44, pitch=39.5)
    assert r.zoom_by == "pitch" and r.zoom_ok and r.status == ba.ON_TARGET
    r = _result(width=44, pitch=None)
    assert r.zoom_by == "width" and not r.zoom_ok and "no tray pitch seen" in r.says


def test_a_square_not_found_is_reported_as_such():
    r = ba.describe(ba.compare([ba.Square(False, why="covered")], TARGETS, "any"))[0]
    assert r.status == ba.NOT_FOUND and "not found" in r.says and "covered" in r.says


def test_one_common_target_with_overrides_per_pc_and_box():
    shipped = ba.load_targets(ba.TARGETS_FILE)
    assert shipped["pcs"] == {}
    every = {(t.x, t.y, t.pitch, t.width) for t in
             (ba.target_for(shipped, pc, box) for pc in ("A", "B") for box in range(1, 9))}
    assert len(every) == 1
    own = dict(TARGETS, pcs={"PC1": {"3": {"y": 440, "tol_y": 12}}})
    assert ba.target_for(own, "PC1", 3).y == 440 and ba.target_for(own, "PC1", 3).tol_y == 12
    assert ba.target_for(own, "PC1", 3).x == 84
    assert ba.target_for(own, "PC2", 3).y == 452
    assert ba.target_for({"pcs": {}}, "PC1", 1) is None


def test_the_pc_is_named_or_found_from_the_lab_setting(monkeypatch):
    own = dict(TARGETS, pcs={"PC1": {"3": {"y": 440}}})
    assert ba.resolve_pc("pc1", own) == "PC1"
    assert ba.resolve_pc("auto", TARGETS, hostname="HOST-A") == "HOST-A"   # common target only
    with pytest.raises(ba.InputError) as e:
        ba.resolve_pc("auto", own, hostname="HOST-A")
    assert "--pc" in str(e.value)
    monkeypatch.setattr(ba, "_lab", lambda: {"hosts": {"host-a": "PC1"}})
    assert ba.resolve_pc("auto", own, hostname="HOST-A") == "PC1"
    with pytest.raises(ba.InputError):
        ba.resolve_pc("PC9", {"pcs": {"PC1": {}}})


# --- the scene file and the correction -------------------------------------------

def scene_file(path, items):
    """An OBS scene collection with one camera source per item:
    (name, pos, scale, crop, extra item settings)."""
    sources, scene_items = [], []
    for name, pos, scale, crop, extra in items:
        sources.append({"name": name, "uuid": "u-" + name, "id": "dshow_input",
                        "settings": {},
                        "filters": [{"name": "Crop/Pad", "id": "crop_filter", "enabled": True,
                                     "settings": dict(zip(("left", "top", "right", "bottom"),
                                                          crop))}]})
        scene_items.append(dict({"name": name, "source_uuid": "u-" + name, "visible": True,
                                 "rot": 0.0, "align": 5, "bounds_type": 0,
                                 "pos": {"x": pos[0], "y": pos[1]},
                                 "scale": {"x": scale, "y": scale}}, **extra))
    sources.append({"name": "Grid", "uuid": "u-grid", "id": "image_source", "settings": {}})
    scene_items.append({"name": "Grid", "source_uuid": "u-grid", "visible": True,
                        "pos": {"x": 0, "y": 0}, "scale": {"x": 1, "y": 1}})
    sources.append({"name": "Multi", "id": "scene", "settings": {"items": scene_items}})
    path.write_text(json.dumps({"current_scene": "Multi", "sources": sources}),
                    encoding="utf-8")
    return path


def test_the_scene_file_gives_each_box_its_source(tmp_path):
    path = scene_file(tmp_path / "scene.json", [
        ("cam a", (0, 0), 0.8, (700, 200, 620, 205), {}),
        ("cam b", (1440.5, 541), 0.57, (600, 0, 478, 133), {}),
        ("cam c", (480, 0), 0.8, (700, 200, 620, 205), {"rot": 90.0}),
        ("cam d", (0, 0), 0.8, (700, 200, 620, 205), {"visible": False}),
    ])
    before = path.read_bytes()
    scene = ba.read_scene(path)
    assert sorted(scene) == [1, 2, 8]
    assert (scene[1].name, scene[1].scale_x, scene[1].left, scene[1].bottom) == \
        ("cam a", 0.8, 700, 205)
    assert scene[8].pos_x == 1440.5 and scene[8].top == 0 and not scene[8].cannot
    assert "rotated" in scene[2].cannot
    assert path.read_bytes() == before                    # read only
    with pytest.raises(ba.InputError):
        ba.read_scene(tmp_path / "missing.json")


def shown(camera, source, box):
    """What the recording program draws in a box's tile from the camera's
    picture with this crop, scale and position."""
    bx, by, bw, bh = box
    part = camera[source["top"]:camera.shape[0] - source["bottom"],
                  source["left"]:camera.shape[1] - source["right"]]
    size = (int(round(part.shape[1] * source["scale_x"])),
            int(round(part.shape[0] * source["scale_y"])))
    part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
    tile = np.zeros((bh, bw, 3), np.uint8)
    ox, oy = int(round(source["pos_x"] - bx)), int(round(source["pos_y"] - by))
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + part.shape[1], bw), min(oy + part.shape[0], bh)
    tile[y0:y1, x0:x1] = part[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return tile


@pytest.mark.parametrize("scale,crop,cam_width", [
    (0.80, (700, 200, 620, 205), 61.0),        # one kind of camera, a little off
    (0.57, (584, 48, 498, 85), 56.0),          # the other kind's crop: far off
    (0.90, (700, 300, 686, 180), 64.0),        # zoomed in too far
])
def test_the_new_values_put_the_box_on_target(scale, crop, cam_width):
    """End to end on a drawn camera: measure, compute the new crop and scale,
    draw the box again with them, measure again."""
    camera = draw(shape=(1080, 1920), x=820, y=760, width=cam_width,
                  pitch=cam_width * 39.5 / 49, label=False)
    box = ba.tile_boxes()[5]
    now = dict(zip(("left", "top", "right", "bottom"), crop), scale_x=scale, scale_y=scale,
               pos_x=float(box[0]), pos_y=float(box[1]))
    source = ba.Source("cam", scale, scale, now["pos_x"], now["pos_y"], *crop)

    first = ba.compare([ba.measure_tile(shown(camera, now, box))], TARGETS, "any")[0]
    assert first.status == ba.OFF_TARGET
    first.box = 6
    proposal = ba.propose(first, source, box)
    new = proposal["new"]
    assert not proposal["camera_must_move"]
    # The tile is filled exactly.
    assert round(new["scale_x"] * (1920 - new["left"] - new["right"]), 1) == 480
    assert round(new["scale_y"] * (1080 - new["top"] - new["bottom"]), 1) == 540
    assert (new["pos_x"], new["pos_y"]) == (box[0], box[1])

    after = ba.compare([ba.measure_tile(shown(camera, new, box))], TARGETS, "any")[0]
    assert after.status == ba.ON_TARGET, (after.dx, after.dy, after.d_pitch)
    assert abs(after.dx) <= 3 and abs(after.dy) <= 3 and abs(after.d_pitch) <= 0.6


def test_a_view_the_camera_does_not_have_leaves_an_empty_strip():
    """The top crop is already 0 and the apparatus sits too high: no crop can
    bring it down. The picture is drawn lower in its tile instead, cropped so
    that it still ends at the tile's lower edge; the scale is not touched."""
    square = ba.Square(True, 49, 45, 84.0, 430.0, True, pitch=39.5)
    result = ba.compare([square], TARGETS, "any")[0]
    source = ba.Source("cam", 0.5628, 0.5630, 0.0, 0.0, 650, 0, 418, 120)
    proposal = ba.propose(result, source, ba.tile_boxes()[0])
    new = proposal["new"]
    assert proposal["empty"] == {"top": 22} and not proposal["camera_must_move"]
    assert "22 px lower" in proposal["camera_move"]
    assert (new["top"], new["left"], new["right"]) == (0, 650, 417)
    assert (new["scale_x"], new["scale_y"]) == (0.5628, 0.5630)
    assert new["bottom"] in (159, 160)           # 120 + 22 / 0.5630, a whole pixel
    # Drawn from pos_y down to the tile's lower edge; positions go by half pixels.
    assert abs(new["pos_y"] + (1080 - new["bottom"]) * new["scale_y"] - 540) <= 0.25
    assert new["pos_y"] * 2 == int(new["pos_y"] * 2)
    assert abs(new["pos_y"] - 22) <= 0.5 and new["pos_x"] == 0

    said = ba.describe([result], {1: source})[0].says
    assert said.startswith("Box 1: fix in the recording program, leaving 22 px at the top "
                           "EMPTY")
    assert "22 px lower" in said and "6 mm" in said and "CAMERA MUST" not in said
    assert "(empty: 22 px at the top)" in ba.table("any", [result])
    # Reachable by crop: said as a plain fix in the recording program.
    square = ba.Square(True, 49, 45, 84.0, 470.0, True, pitch=39.5)
    result = ba.compare([square], TARGETS, "any")[0]
    said = ba.describe([result], {1: source})[0].says
    assert said.startswith("Box 1: fix in the recording program (new") and "18 px up" in said
    # Too far for a strip to be an answer.
    square = ba.Square(True, 49, 45, 84.0, 350.0, True, pitch=39.5)
    result = ba.compare([square], TARGETS, "any")[0]
    said = ba.describe([result], {1: source})[0].says
    assert "CAMERA MUST BE MOVED" in said and "102 px lower" in said


@pytest.mark.parametrize("cam_y,side", [(700, "top"), (1010, "bottom")])
def test_the_values_with_an_empty_strip_put_the_box_on_target(cam_y, side):
    """End to end on a drawn camera whose picture ends before the wanted view."""
    scale, cam_width = 0.57, 49 / 0.57
    camera = draw(shape=(1080, 1920), x=820, y=cam_y, width=cam_width,
                  pitch=39.5 / 0.57, label=False)
    box = ba.tile_boxes()[5]
    crop = (673, 0, 405, 133) if side == "top" else (673, 133, 405, 0)
    now = dict(zip(("left", "top", "right", "bottom"), crop), scale_x=scale, scale_y=scale,
               pos_x=float(box[0]), pos_y=float(box[1]))
    source = ba.Source("cam", scale, scale, now["pos_x"], now["pos_y"], *crop)
    first = ba.compare([ba.measure_tile(shown(camera, now, box))], TARGETS, "any")[0]
    assert first.status == ba.OFF_TARGET and first.zoom_ok
    proposal = ba.propose(first, source, box)
    new = proposal["new"]
    assert list(proposal["empty"]) == [side] and 20 < proposal["empty"][side] <= ba.MAX_EMPTY
    assert (new["scale_x"], new["scale_y"]) == (scale, scale)
    tile = shown(camera, new, box)
    strip = tile[:proposal["empty"][side] - 1] if side == "top" else \
        tile[-(proposal["empty"][side] - 1):]
    assert not strip.any()                       # the strip is empty (black)
    after = ba.compare([ba.measure_tile(tile)], TARGETS, "any")[0]
    assert after.status == ba.ON_TARGET, (after.dx, after.dy, after.d_pitch)
    assert abs(after.dx) <= 3 and abs(after.dy) <= 3


def test_a_source_the_tool_cannot_reason_about_gets_no_numbers():
    square = ba.Square(True, 49, 45, 120.0, 452.0, True, pitch=39.5)
    source = ba.Source("cam", 0.8, 0.8, 0.0, 0.0, 700, 200, 620, 205, cannot="it is rotated")
    result = ba.describe(ba.compare([square], TARGETS, "any"), {1: source})[0]
    assert result.proposal is None and "new values not computed" in result.says
    result = ba.describe(ba.compare([square], TARGETS, "any"), {})[0]
    assert "no camera source found" in result.says


# --- the command and the window ---------------------------------------------------

def _files(tmp_path, tiles):
    frame = tmp_path / "frame.png"
    cv2.imwrite(str(frame), collage(tiles))
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(TARGETS), encoding="utf-8")
    return str(frame), str(targets)


def test_the_command_exits_0_on_target_1_off_2_unusable(tmp_path, capsys):
    frame, targets = _files(tmp_path, [draw()] * 8)
    assert ba.main([frame, "--targets", targets]) == 0
    out = capsys.readouterr().out
    assert "All 8 boxes on target." in out and "ON TARGET" in out
    out.encode("ascii")

    tiles = [draw()] * 8
    tiles[5] = draw(x=125, y=382, width=32, pitch=25.8)
    tiles[2] = draw(square=False)
    frame, targets = _files(tmp_path, tiles)
    scene = scene_file(tmp_path / "scene.json", [
        ("6", (480, 540), 0.5741, (584, 48, 498, 85), {})])
    assert ba.main([frame, "--targets", targets, "--scene", str(scene)]) == 1
    out = capsys.readouterr().out
    out.encode("ascii")
    assert "Box 3: square not found" in out
    assert "Box 6: fix in the recording program" in out and "zoom in 5" in out
    assert "2 of 8 boxes need attention: 3, 6." in out
    assert "nothing was changed" in out

    assert ba.main([frame, "--targets", targets, "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["all_on_target"] is False and len(data["boxes"]) == 8
    assert data["boxes"][2]["status"] == "not found"
    assert data["boxes"][5]["zoom_ok"] is False

    small = tmp_path / "window.png"
    cv2.imwrite(str(small), np.zeros((700, 1300, 3), np.uint8))
    assert ba.main([str(small), "--targets", targets]) == 2
    assert "screenshot" in capsys.readouterr().err.lower()


def test_the_help_says_what_it_needs_and_changes(capsys):
    with pytest.raises(SystemExit):
        ba.main(["--help"])
    out = capsys.readouterr().out
    out.encode("ascii")
    for word in ("1920x1080", "what it changes", "Nothing", "--scene", "--json", "examples",
                 "exit code", "CAMERA MUST BE MOVED", "trays"):
        assert word in out


def test_the_window_shows_the_same_report(tmp_path):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.video_prep.alignment_dialog import AlignmentDialog
    frame, _ = _files(tmp_path, [draw()] * 7 + [draw(x=120)])
    dialog = AlignmentDialog()
    assert not dialog.check_btn.isEnabled()
    dialog.set_inputs([frame])
    assert dialog.check_btn.isEnabled()
    dialog.run_check()
    app.processEvents()
    text = dialog.report.toPlainText()
    assert text == ba.full_report(*ba.check_all([frame]))
    assert text.startswith(ba.table(*ba.check([frame])))
    assert "Box 8: move view 36 px left" in text
    dialog.set_inputs([str(tmp_path / "none.png")])
    dialog.run_check()
    assert dialog.report.toPlainText().startswith("Cannot check")

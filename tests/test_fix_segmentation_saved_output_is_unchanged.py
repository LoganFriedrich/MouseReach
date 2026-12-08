"""What the re-segmentation tool saves for a fixed run of answers is fixed.

WHY: the panel's text and layout were cut down to what a person needs to act
on (the three answer buttons, the video, the cuts); nothing about saving,
routing or what counts as a person's answer was to change. This test drives
the real panel through a fixed run of answers with the three buttons pinned
at the top (the only answer controls the panel has) and compares what Save
writes with the files the tool wrote for the same run BEFORE the change
(tests/golden_fix_segmentation, made from the unchanged code).

The run, on 8 cuts nobody has answered: accept cut 1; move cut 2 to the
playhead; remove cut 3; accept the next; move the next to the playhead; step
back one boundary and accept it again; accept the rest; Save. Built under
tmp_path with invented ids and a frozen clock; the review-claim file (it names
a process) is left out of the comparison.
"""
from pathlib import Path

import pytest

import fixseg_support as fx

pytest.importorskip("qtpy")

GOLDEN = Path(__file__).parent / "golden_fix_segmentation"

# one answer per boundary visited, in the order the walk visits them
ANSWERS = ["yes", "move:2100", "remove", "yes", "move:5650", "yes", "back", "yes", "yes"]


def _run(tmp_path, monkeypatch):
    app, viewer, panel = fx.build_panel(tmp_path, monkeypatch, n_cuts=8)
    press = lambda text: fx.button(panel, text).click()  # noqa: E731
    for a in ANSWERS:
        if a == "back":
            press("< Back a boundary")
        elif not panel._uncalled():
            break
        elif a == "yes":
            press("Yes, correct")
        elif a == "remove":
            press("No boundary here")
        else:
            viewer.step[0] = int(a.split(":")[1])
            press("Move it to the current frame")
    while panel._uncalled():
        press("Yes, correct")
    press("Save these cuts")
    return panel


def test_the_files_a_fixed_run_of_answers_saves_are_the_files_it_always_saved(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch)
    stem = fx.STEM
    bundle = "Review/deep_review/%s/" % stem
    saved = fx.tree_text(tmp_path)
    assert saved[bundle + stem + "_segments.json"] == \
        (GOLDEN / "saved_segments.json").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert saved[bundle + stem + "_deep_review_cleared.json"] == \
        (GOLDEN / "cleared_marker.json").read_text(encoding="utf-8").replace("\r\n", "\n")
    # The original is archived untouched, and nothing else is written.
    assert sorted(saved) == sorted([
        bundle + stem + "_segments.json",
        bundle + stem + "_deep_review_cleared.json",
        bundle + stem + "_routing.json",
        "_archived/segmentation_before_human_fix_20990103_100000/%s_segments.json" % stem])


def test_the_run_ends_with_cut_calls_the_pipeline_reads(tmp_path, monkeypatch):
    import json
    _run(tmp_path, monkeypatch)
    seg = json.loads((tmp_path / "Review" / "deep_review" / fx.STEM
                      / ("%s_segments.json" % fx.STEM)).read_text(encoding="utf-8"))
    assert seg["boundary_source"] == "human"
    assert seg["boundaries"] == [201, 2100, 5601, 5650, 9201, 11001, 12801]
    actions = {c["frame"]: c["action"] for c in seg["boundary_calls"]}
    assert actions[2100] == "moved" and actions[5650] == "moved"
    assert actions[3801] == "removed" and 3801 not in seg["boundaries"]
    assert all(actions[f] == "accepted" for f in (201, 5601, 9201, 11001, 12801))

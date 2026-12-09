"""The main window has no "3 - Review Tool" tab and nothing in it saves into the
algorithm's files in place.

WHY: that tab was the Ground Truth widget in review mode, whose save rewrote the
algorithm's segments, reaches and outcomes files in place, where the next run
erased the corrections and the watcher never read them. --reviews and
--step 2b/3b/4b used to open it; they now print a note and open only the tabs
that are always present (Review Queues among them), and a video given on the
command line goes to the shared video loader.

The launcher is run for real, offscreen, in a throw-away process
(tests/launcher_probe_script.py); the old version of this file stood the
launcher's parts in with mocks, which no longer match how the tabs are built.
"""
import pytest

pytest.importorskip("napari")

from launcher_probe_runner import run_probe  # noqa: E402

GT_MODULE = "mousereach.review.ground_truth_widget"


@pytest.mark.parametrize("steps", [["2b"], ["2b", "3b", "4b"]])
def test_review_steps_open_no_in_place_review_tab(steps, tmp_path):
    report = run_probe(tmp_path, steps=steps)
    assert "retired" in report["after_launch"]["stdout"]
    assert GT_MODULE not in report["after_launch"]["loaded"]
    assert not [n for n in report["tabs_at_launch"] if "Review Tool" in n or "GT" in n]
    assert "3 - Review Queues" in report["tabs_at_launch"]       # review is done from here


def test_a_video_given_with_review_steps_goes_to_the_shared_loader(tmp_path):
    report = run_probe(tmp_path, mode="video", steps=["2b"])
    assert "20990101_ABC0101_P1" in report["layers"]
    assert report["active_video"] == report["video"]


def test_a_plain_start_prints_no_retirement_note(tmp_path):
    """The step list still names the retired review steps; a plain start must not
    print the note meant for someone who asked for them."""
    report = run_probe(tmp_path)
    assert "retired" not in report["after_launch"]["stdout"]
    assert GT_MODULE not in report["after_launch"]["loaded"]

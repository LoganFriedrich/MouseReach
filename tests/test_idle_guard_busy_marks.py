"""The windows mark their own work as busy for the idle guard.

WHY: the guard closes a tool that has been idle for 30 minutes, and counts
only the time when the tool is not busy. A worker thread started without the
mark would let the tool close under a person who is waiting for it. These
checks read the code, so a new worker that forgets the mark fails here.
"""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "mousereach"


def test_the_widgets_that_start_workers_use_busy_threads():
    """Every place a tool starts its own worker thread marks it busy."""
    expected = {
        "dashboard/widget.py": 7,
        "dlc/widget.py": 1,
        "video_prep/widget.py": 1,
        "pipeline/batch_widget.py": 1,
        "watcher/control_widget.py": 3,
        "review/ground_truth_widget.py": 1,
    }
    for rel, count in expected.items():
        text = (SRC / rel).read_text(encoding="utf-8")
        assert len(re.findall(r"BusyThread\(", text)) >= count, rel
        assert not re.findall(r"threading\.Thread\(", text), rel


def test_video_loads_and_saves_run_under_busy_during():
    """The loads and saves of the review tools are marked busy."""
    expected = {
        "state.py": ["load_video"],
        "review/causal_review_widget.py": ["_load_video", "load_pending_queue", "_save_review"],
        "review/fix_segmentation_widget.py": ["_load_video", "_save"],
        "review/ground_truth_widget.py": ["_load_video", "_save_ground_truth"],
        "segmentation/review_widget.py": ["_load_video_from_path", "_save_validated"],
    }
    for rel, names in expected.items():
        text = (SRC / rel).read_text(encoding="utf-8")
        for name in names:
            assert re.search(r'@busy_during\("[^"]+"\)\s+def %s\(' % re.escape(name), text), (rel, name)

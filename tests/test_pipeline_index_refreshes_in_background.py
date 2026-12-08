"""The saved pipeline index is brought up to date in the background, by the
screens that list videos from it, and not when the launcher opens.

WHY: the launcher refreshed the index before its window opened, for every
session, although only the ground-truth tool's video list (and the legacy unified
review widget's) read it; a stale folder is scanned over the network. The screen
that needs the index now asks for the refresh when it opens; it lists what the
saved index holds at once and lists again if folders had changed.
"""
import os
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mousereach.index import PipelineIndex, refresh  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_state():
    refresh._reset_for_tests()
    yield
    refresh._reset_for_tests()


def _index_with_a_changed_folder(root):
    (root / "Processing").mkdir(parents=True)
    index = PipelineIndex(root)
    index.load()
    index.save()                        # the index file now exists, folders not yet recorded
    return index


def test_with_no_index_file_nothing_is_built_and_nothing_is_written(tmp_path):
    (tmp_path / "Processing").mkdir()
    index = PipelineIndex(tmp_path)
    assert refresh.refresh_if_stale(index, log=lambda m: None) == 0
    assert not index.index_path.exists()            # building is mousereach-index-rebuild's job


def test_a_folder_that_changed_since_the_index_was_saved_is_scanned_again(tmp_path):
    index = _index_with_a_changed_folder(tmp_path)
    (tmp_path / "Processing" / "20990101_ABC0101_P1.mp4").write_bytes(b"")
    log = []
    n = refresh.refresh_if_stale(PipelineIndex(tmp_path), log=log.append)
    assert n >= 1
    again = PipelineIndex(tmp_path)
    again.load()
    assert again.check_stale_folders() == []        # saved: nothing is stale now
    assert refresh.refresh_if_stale(PipelineIndex(tmp_path), log=log.append) == 0


def test_a_failing_refresh_is_said_and_never_raises():
    class Broken:
        index_path = Path(__file__)       # exists: the refresh goes on to read it

        def __getattr__(self, name):
            raise OSError("share away")

    log = []
    assert refresh.refresh_if_stale(Broken(), log=log.append) == 0
    assert any("could not refresh" in m for m in log)


def test_the_refresh_runs_once_on_a_thread_and_every_asker_hears_the_result(tmp_path):
    ran = []
    done = threading.Event()
    heard = []

    class FakeIndex:
        index_path = tmp_path / "x"

    def fake_refresh(index=None, log=print):
        ran.append(threading.current_thread())
        time.sleep(0.1)
        return 2

    real = refresh.refresh_if_stale
    refresh.refresh_if_stale = fake_refresh
    try:
        refresh.refresh_once(lambda n: heard.append(n))
        refresh.refresh_once(lambda n: (heard.append(n), done.set()))
        assert done.wait(5)
        time.sleep(0.05)
        refresh.refresh_once(lambda n: heard.append(("late", n)))     # already finished
    finally:
        refresh.refresh_if_stale = real
    assert len(ran) == 1 and ran[0] is not threading.main_thread()
    assert heard[:2] == [2, 2] and heard[2] == ("late", 0)


def test_the_launcher_does_not_refresh_the_index_at_launch():
    import inspect
    from mousereach import launcher
    source = inspect.getsource(launcher)
    assert "refresh_if_stale" not in source and "check_stale_folders" not in source
    assert "_refresh_pipeline_index" not in source.replace(
        "(index/refresh.py", "")  # the old function is gone, and so is its name


@pytest.mark.parametrize("module,cls", [
    ("mousereach.review.ground_truth_widget", "GroundTruthWidget"),
    ("mousereach.review.unified_widget", "UnifiedReviewWidget"),
])
def test_a_screen_that_lists_from_the_index_refreshes_it_in_the_background_and_lists_again(
        module, cls, tmp_path, monkeypatch):
    napari = pytest.importorskip("napari")
    from importlib import import_module
    from qtpy.QtWidgets import QApplication
    from mousereach import config
    monkeypatch.setattr(config, "PROCESSING_ROOT", tmp_path, raising=False)
    app = QApplication.instance() or QApplication([])

    calls = []
    monkeypatch.setattr(refresh, "refresh_if_stale",
                        lambda index=None, log=print: (calls.append(threading.current_thread()), 3)[1])
    widget_cls = getattr(import_module(module), cls)
    listed = []
    real = widget_cls._populate_video_dropdown
    monkeypatch.setattr(widget_cls, "_populate_video_dropdown",
                        lambda self: (listed.append(1), real(self))[1])

    viewer = napari.Viewer(show=False)
    kwargs = {"review_mode": False} if cls == "GroundTruthWidget" else {}
    w = widget_cls(viewer, **kwargs)
    assert len(listed) >= 1                              # listed at once, before the refresh
    end = time.time() + 10
    while time.time() < end and len(listed) < 2:
        app.processEvents()
        time.sleep(0.01)
    assert len(calls) == 1 and calls[0] is not threading.main_thread()
    assert len(listed) == 2                              # and again: folders had changed
    w.close()

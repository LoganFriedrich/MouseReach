"""The Review Queues tab counts the queues on a thread, and says so when a count fails.

WHY: counting reads every bundle folder of the queues over the network, which on
a large queue froze the window while the tab opened; and a count that failed
left "(counting...)" on the screen for good.
"""
import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("napari")

from qtpy.QtWidgets import QApplication  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _until(app, predicate, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def queues(app, monkeypatch, tmp_path):
    from mousereach.config import Paths
    monkeypatch.setattr(Paths, "TRIAGE_REVIEW", tmp_path / "triage", raising=False)
    monkeypatch.setattr(Paths, "DEEP_REVIEW", tmp_path / "deep", raising=False)
    monkeypatch.setattr(Paths, "NAS_ROOT", tmp_path, raising=False)
    from mousereach.review import queue_launcher_widget as q
    return q


def test_the_counts_are_read_off_the_screens_thread_and_shown_when_done(app, queues, monkeypatch):
    threads = []
    real = queues.ReviewQueuesWidget._read_counts

    def spy(self):
        threads.append(threading.current_thread())
        return real(self)

    monkeypatch.setattr(queues.ReviewQueuesWidget, "_read_counts", spy)
    w = queues.ReviewQueuesWidget(None)
    assert "(counting...)" in w._triage_count.text()          # drawn before it is counted
    assert _until(app, lambda: "(counting...)" not in w._triage_count.text())
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert w._triage_count.text() == "Triage: 0 video(s) waiting"


def test_a_count_that_fails_says_so_instead_of_counting_for_ever(app, queues, monkeypatch):
    real = queues.ReviewQueuesWidget._read_counts

    def boom(self):
        raise OSError("the share is away")

    monkeypatch.setattr(queues.ReviewQueuesWidget, "_read_counts", boom)
    w = queues.ReviewQueuesWidget(None)
    assert _until(app, lambda: "(counting...)" not in w._triage_count.text())
    for label in (w._triage_count, w._deep_count, w._left_count):
        assert "count failed" in label.text()
        assert "the share is away" in label.toolTip()
    # and the next request counts again
    monkeypatch.setattr(queues.ReviewQueuesWidget, "_read_counts", real)
    w._refresh_counts()
    assert _until(app, lambda: "failed" not in w._triage_count.text())


def test_one_queue_that_cannot_be_read_says_count_failed_on_its_line(app, queues, monkeypatch, tmp_path):
    (tmp_path / "triage").mkdir()
    real_iterdir = queues.Path.iterdir

    def iterdir(self):
        if self.name == "triage":
            raise PermissionError("denied")
        return real_iterdir(self)

    monkeypatch.setattr(queues.Path, "iterdir", iterdir)
    w = queues.ReviewQueuesWidget(None)
    assert _until(app, lambda: "(counting...)" not in w._triage_count.text())
    assert w._triage_count.text() == "Triage: count failed"
    assert "denied" in w._triage_count.toolTip()
    assert "count failed" not in w._deep_count.text()

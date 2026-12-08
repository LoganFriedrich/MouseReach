"""The segmenter's worker process cleans up after itself, cannot outlive the process that started it, and is capped like the rest of the tool.

  * its temporary folder is removed whether the run succeeds, fails, runs out of time or cannot start;
  * the worker is told which process started it and ends itself (with what it started) when that process is gone, so a watcher that dies leaves no worker running;
  * its math libraries' thread pools are capped as the rest of the package caps them (mousereach/__init__.py), torch's included.

Built under tmp_path; the worker is a stand-in script, or the real worker module with its segmenting call replaced, in a process of its own.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from segswitch_support import make_result, write_pose, write_video
from mousereach.segmentation.core import engine, records
from mousereach.segmentation import worker


def _script(tmp_path, text, name="fake_worker.py"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def made_dirs(monkeypatch):
    """every temporary folder the worker call makes"""
    made = []
    real = tempfile.mkdtemp

    def mk(*a, **k):
        d = real(*a, **k)
        made.append(Path(d))
        return d
    monkeypatch.setattr(tempfile, "mkdtemp", mk)
    return made


# ---------------------------------------------------------------- the temporary folder

def test_the_temporary_folder_is_removed_after_a_success(tmp_path, monkeypatch, made_dirs):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    canned = tmp_path / "canned.json"
    canned.write_text(json.dumps(records.result_to_record(make_result(), mp4, pose)), encoding="utf-8")
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(_script(tmp_path, "import shutil, sys\nshutil.copyfile(%r, sys.argv[3])\n" % str(canned)))])
    engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")
    assert len(made_dirs) == 1 and not made_dirs[0].exists()


def test_the_temporary_folder_is_removed_after_a_failure_and_after_nothing_was_left(tmp_path, monkeypatch, made_dirs):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    for text in ("import sys\nprint('FAILED weights missing')\nsys.exit(2)\n", "pass\n",
                 "import sys\nopen(sys.argv[3], 'w').write('{ not a record')\n"):
        monkeypatch.setattr(engine, "worker_command", lambda text=text: [sys.executable, str(_script(tmp_path, text))])
        with pytest.raises(engine.SegmenterUnavailable):
            engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")
    assert len(made_dirs) == 3 and not any(d.exists() for d in made_dirs)


def test_the_temporary_folder_is_removed_after_a_timeout_even_with_a_half_written_file_in_it(tmp_path, monkeypatch, made_dirs):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    script = _script(tmp_path, "import sys, time\nopen(sys.argv[3] + '.part', 'w').write('half')\nprint('working', flush=True)\ntime.sleep(300)\n")
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(script)])
    with pytest.raises(engine.SegmenterUnavailable) as e:
        engine.run_in_worker(mp4, pose, time_limit_s=3, priority="unchanged", poll_s=0.1)
    assert "time limit" in str(e.value)
    assert len(made_dirs) == 1 and not made_dirs[0].exists()


def test_the_temporary_folder_is_removed_when_the_worker_cannot_be_started(tmp_path, monkeypatch, made_dirs):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    monkeypatch.setattr(engine, "worker_command", lambda: [str(tmp_path / "no_such_program.exe")])
    with pytest.raises(engine.SegmenterUnavailable):
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")
    assert len(made_dirs) == 1 and not made_dirs[0].exists()


# ---------------------------------------------------------------- the worker cannot outlive the process that started it

def test_the_worker_is_told_which_process_started_it(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    seen = tmp_path / "argv.json"
    script = _script(tmp_path, "import json, sys\njson.dump(sys.argv[1:], open(%r, 'w'))\n" % str(seen))
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(script)])
    with pytest.raises(engine.SegmenterUnavailable):
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")      # no result was left: only the arguments matter here
    argv = json.loads(seen.read_text(encoding="utf-8"))
    assert argv[argv.index("--parent-pid") + 1] == str(os.getpid())


def _start_parent(tmp_path):
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])


def test_the_parent_watch_fires_when_the_parent_ends_and_not_before(tmp_path):
    parent = _start_parent(tmp_path)
    try:
        gone = []
        worker.watch_parent(parent.pid, lambda: gone.append(1), poll_s=0.1)
        time.sleep(1.0)
        assert gone == []                                            # the parent is alive: nothing happens
        parent.kill()
        parent.wait(timeout=30)
        deadline = time.time() + 30
        while not gone and time.time() < deadline:
            time.sleep(0.1)
        assert gone == [1]
    finally:
        parent.kill()


def test_a_worker_whose_parent_is_already_gone_does_not_segment(tmp_path, monkeypatch):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=60)
    import mousereach.segmentation.v3 as v3
    monkeypatch.setattr(v3, "segment_video", lambda *a, **k: pytest.fail("a worker nobody waits for must not start the minutes of work"))
    assert worker.main([str(tmp_path / "v.mp4"), str(tmp_path / "p.h5"), str(tmp_path / "r.json"), "--parent-pid", str(dead.pid)]) == worker.EXIT_PARENT_GONE


def test_a_running_worker_ends_when_its_parent_is_killed(tmp_path):
    parent = _start_parent(tmp_path)
    code = ("import time, mousereach.segmentation.worker as w\n"
            "w._segment = lambda *a, **k: time.sleep(600)\n"            # the minutes of work, stood in
            "raise SystemExit(w.main([%r, %r, %r, '--priority', 'unchanged', '--parent-pid', %r]))\n"
            % (str(tmp_path / "v.mp4"), str(tmp_path / "p.h5"), str(tmp_path / "r.json"), str(parent.pid)))
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(5)
        assert child.poll() is None                                   # working
        parent.kill()
        parent.wait(timeout=30)
        assert child.wait(timeout=60) is not None                     # and gone soon after its parent was
    finally:
        parent.kill()
        child.kill()


# ---------------------------------------------------------------- the thread pools are capped like the rest of the tool

def test_the_worker_is_started_with_the_capped_pools(tmp_path, monkeypatch):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    seen = tmp_path / "env.json"
    script = _script(tmp_path, "import json, os\njson.dump({k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}, open(%r, 'w'))\n" % str(seen))
    monkeypatch.setattr(engine, "worker_command", lambda: [sys.executable, str(script)])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(engine.SegmenterUnavailable):
        engine.run_in_worker(mp4, pose, time_limit_s=60, priority="unchanged")
    got = json.loads(seen.read_text(encoding="utf-8"))
    assert all(v and 1 <= int(v) <= 8 for v in got.values()), got


def test_torch_is_capped_to_the_same_number(monkeypatch):
    class FakeTorch:
        calls = []

        @classmethod
        def set_num_threads(cls, n):
            cls.calls.append(n)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setenv("OMP_NUM_THREADS", "5")
    worker.cap_threads()
    assert FakeTorch.calls == [5]
    monkeypatch.delenv("OMP_NUM_THREADS")                               # no setting: the package's own cap (an explicit setting wins, as everywhere in the tool)
    worker.cap_threads()
    assert FakeTorch.calls[-1] == worker.THREAD_CAP == 8

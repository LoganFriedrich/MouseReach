"""The worker process of the tray-chain segmenter: cuts ONE video and leaves its result as a record (segmentation/core/records.py).

    python -m mousereach.segmentation.worker VIDEO POSE RESULT [--priority idle|unchanged] [--parent-pid PID]

Started by segmentation.core.engine.run_in_worker, which waits for it under a time limit and ends it (with its children) when the limit passes. One line per sub-step goes to
standard output (the step relays them to its log). Exit code 0 and a record at RESULT: the segmenter ran. Any other exit: it did not (the last lines say why); the caller
treats that as a broken step, never as a question about the video.

The worker holds the segmenter's state (one call at a time per process), torch and the video reader, so none of them is ever loaded into the watcher.

IT CANNOT OUTLIVE THE PROCESS THAT STARTED IT. ``--parent-pid`` names that process; the worker watches it and, when it is gone (the watcher was killed, the machine's
user logged off), ends itself with everything it started (EXIT_PARENT_GONE): minutes of work nobody is waiting for must not keep a machine busy. A worker started
with a parent that is already gone does not start the work.

ITS THREAD POOLS ARE CAPPED like the rest of the tool's (mousereach/__init__.py caps the math libraries' pools to THREAD_CAP unless a setting says otherwise): torch's are
set to the same number here, because torch reads no environment variable after it has been imported by anything else.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
import traceback

EXIT_PARENT_GONE = 3
THREAD_CAP = 8          # the package's own default for OMP_NUM_THREADS (mousereach/__init__.py)


def thread_limit() -> int:
    """the number of threads a pool of this worker may use: the setting OMP_NUM_THREADS (the package sets it to THREAD_CAP unless a setting says otherwise)"""
    try:
        n = int(os.environ.get("OMP_NUM_THREADS", THREAD_CAP))
    except (TypeError, ValueError):
        n = THREAD_CAP
    return max(1, n)


def cap_threads() -> int:
    """cap torch's intra-op threads to ``thread_limit()``; returns the number (torch not being installed is not an error: nothing then needs capping)"""
    n = thread_limit()
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass
    return n


# ------------------------------------------------------------------------------------------------------------------------------ the parent
def _open_parent(pid):
    """a handle on the process ``pid`` that stays valid after it ends (so a reused number is never mistaken for it), or None when there is no such process"""
    pid = int(pid)
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)        # SYNCHRONIZE
        return handle or None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def _is_gone(handle) -> bool:
    if handle is None:
        return True
    if os.name == "nt":
        import ctypes
        return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == 0           # WAIT_OBJECT_0: the process has ended
    try:
        os.kill(handle, 0)
    except OSError:
        return True
    return False


def watch_parent(pid, on_gone, poll_s: float = 2.0):
    """Call ``on_gone()`` once, from a thread of its own, when the process ``pid`` has ended (at once when it is not there). Returns the thread."""
    handle = _open_parent(pid)

    def _watch():
        while not _is_gone(handle):
            time.sleep(poll_s)
        try:
            on_gone()
        except Exception:
            pass

    th = threading.Thread(target=_watch, name="segmenter-worker-parent-watch", daemon=True)
    th.start()
    return th


def end_with_children():
    """end this process and everything it started"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(os.getpid()), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        else:
            import signal
            os.killpg(os.getpgid(os.getpid()), signal.SIGKILL)
    except Exception:
        pass
    os._exit(EXIT_PARENT_GONE)


# ------------------------------------------------------------------------------------------------------------------------------ the work
def _segment(video, pose, priority, say):
    """segment_video, the one call that takes the minutes (a test seam)"""
    from mousereach.segmentation import v3
    return v3.segment_video(video, pose, config=v3.Config(priority=priority, log=say))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mousereach.segmentation.worker")
    ap.add_argument("video")
    ap.add_argument("pose")
    ap.add_argument("result")
    ap.add_argument("--priority", default="idle", choices=("idle", "unchanged"))
    ap.add_argument("--parent-pid", type=int, default=None, help="the process that started this worker; the worker ends when it does")
    a = ap.parse_args(argv)
    if a.parent_pid is not None:
        if _is_gone(_open_parent(a.parent_pid)):
            print("the process that started this worker is gone; nothing was segmented", flush=True)
            return EXIT_PARENT_GONE
        watch_parent(a.parent_pid, end_with_children)
    try:
        from mousereach.segmentation.core import records
        cap_threads()

        def say(line):
            print(line, flush=True)

        before = (records.file_stat(a.video), records.file_stat(a.pose))
        t0 = time.time()
        say("segmenting %s" % a.video)
        res = _segment(a.video, a.pose, a.priority, say)
        after = (records.file_stat(a.video), records.file_stat(a.pose))
        if [(f["size"], f["mtime"]) for f in before] != [(f["size"], f["mtime"]) for f in after]:
            raise RuntimeError("the video or the pose file changed while it was being segmented")
        rec = records.result_to_record(res, a.video, a.pose, seconds=time.time() - t0)
        records.write_record(rec, a.result)
        say("done in %.0f s: %d boundaries, %d pellets decided" % (time.time() - t0, len(res.boundaries), res.n_decided_pellets))
        return 0
    except BaseException:
        print("FAILED " + traceback.format_exc()[-1800:], flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())

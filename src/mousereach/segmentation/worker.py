"""The worker process of the tray-chain segmenter: cuts ONE video and leaves its result as a record (segmentation/core/records.py).

    python -m mousereach.segmentation.worker VIDEO POSE RESULT [--priority idle|unchanged]

Started by segmentation.core.engine.run_in_worker, which waits for it under a time limit and ends it (with its children) when the limit passes. One line per sub-step goes to
standard output (the step relays them to its log). Exit code 0 and a record at RESULT: the segmenter ran. Any other exit: it did not (the last lines say why); the caller
treats that as a broken step, never as a question about the video.

The worker holds the segmenter's state (one call at a time per process), torch and the video reader, so none of them is ever loaded into the watcher.
"""
import argparse
import sys
import time
import traceback


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mousereach.segmentation.worker")
    ap.add_argument("video")
    ap.add_argument("pose")
    ap.add_argument("result")
    ap.add_argument("--priority", default="idle", choices=("idle", "unchanged"))
    a = ap.parse_args(argv)
    try:
        from mousereach.segmentation import v3
        from mousereach.segmentation.core import records

        def say(line):
            print(line, flush=True)

        before = (records.file_stat(a.video), records.file_stat(a.pose))
        t0 = time.time()
        say("segmenting %s" % a.video)
        res = v3.segment_video(a.video, a.pose, config=v3.Config(priority=a.priority, log=say))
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

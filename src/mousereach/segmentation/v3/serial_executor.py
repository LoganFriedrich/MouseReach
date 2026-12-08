"""An executor with the interface the stage modules use (a process pool's), that runs every job in the calling process, one after the other.

The stages were written to fan their per-video work out over a process pool. The segmenter cuts ONE video per call and the tool runs the call itself in a worker process of its own,
so the stages run their jobs here, in order: the result of a job does not depend on which process computes it.
"""
import concurrent.futures


class SerialExecutor:
    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=(), **kw):
        if initializer is not None:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, *iterables, timeout=None, chunksize=1):
        return [fn(*a) for a in zip(*iterables)]

    def submit(self, fn, *a, **kw):
        fut = concurrent.futures.Future()
        try:
            fut.set_result(fn(*a, **kw))
        except Exception as e:
            fut.set_exception(e)
        return fut

    def shutdown(self, *a, **kw):
        return None

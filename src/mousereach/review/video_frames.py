"""Reading a video's frames by number, for the review tools.

LazyVideo is the array-like view the review window shows (napari reads it as
an image stack) and the phone triage window reads its pictures from, so a frame
number names the same picture in both. No Qt here.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


class LazyVideo:
    """Array-like view of a video that decodes frames on demand.

    Presents ``shape (n_frames, H, W, 3)`` uint8 to napari. ``__getitem__`` over
    the time axis reads (and caches) individual frames directly -- NO dask graph,
    so slicing is O(1) instead of O(n_frames) (a 37k-frame dask stack makes
    per-frame slicing pathologically slow). Sequential reads skip the per-frame
    seek so Play runs at decode speed; a bounded cache serves re-visits instantly.
    """

    def __init__(self, path, n_frames, h, w, max_cache=1500):
        import threading
        self._path = str(path)
        self.shape = (int(n_frames), int(h), int(w), 3)
        self.dtype = np.dtype(np.uint8)
        self.ndim = 4
        self._h, self._w = int(h), int(w)
        self._cache: Dict[int, Any] = {}
        self._order: List[int] = []
        self._max = int(max_cache)
        self._lock = threading.Lock()
        self._tl = threading.local()
        # Every reader opened on the file, whichever thread opened it, and a
        # generation that close() bumps so each thread opens a new one. WHY:
        # an open reader keeps the mp4 open, and on Windows a file held open
        # cannot be moved -- Escalate left the video behind in the triage
        # folder (WinError 32) while the rest of the bundle went to deep
        # review (close()).
        self._caps: List[Any] = []
        self._gen = 0
        self._done = False      # closed for good: never opens the file again

    def close(self, for_good: bool = False) -> None:
        """Release every reader this view opened, so the file is no longer
        held open (a move of the video needs that on Windows). A later read
        opens a new reader; cached frames stay. ``for_good``: the window has
        left this video, so a late read gets a black frame instead of taking
        the file again. Never raises."""
        with self._lock:
            self._done = self._done or for_good
            caps, self._caps = self._caps, []
            self._gen += 1
        for cap in caps:
            try:
                cap.release()
            except Exception:
                pass

    def __len__(self):
        return self.shape[0]

    def _frame(self, i: int):
        import cv2
        i = int(i)
        if i < 0:
            i += self.shape[0]
        with self._lock:
            a = self._cache.get(i)
        if a is not None:
            return a
        if self._done:
            return np.zeros((self._h, self._w, 3), np.uint8)
        cap = getattr(self._tl, "cap", None)
        pos = getattr(self._tl, "pos", -10)
        if cap is None or getattr(self._tl, "gen", None) != self._gen:
            cap = self._tl.cap = cv2.VideoCapture(self._path)
            self._tl.gen = self._gen
            with self._lock:
                self._caps.append(cap)
            pos = -10
        if i != pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # seek only when NOT sequential
        ok, frame = cap.read()
        self._tl.pos = i
        rgb = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok
               else np.zeros((self._h, self._w, 3), np.uint8))
        with self._lock:
            self._cache[i] = rgb
            self._order.append(i)
            if len(self._order) > self._max:
                self._cache.pop(self._order.pop(0), None)
        return rgb

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        t = key[0]
        rest = key[1:]
        if isinstance(t, (int, np.integer)):
            frame = self._frame(int(t))          # (H, W, 3)
            return frame[rest] if rest else frame
        if isinstance(t, slice):
            idxs = range(*t.indices(self.shape[0]))
        else:
            idxs = [int(x) for x in np.atleast_1d(t)]
        stacked = np.stack([self._frame(int(i)) for i in idxs], axis=0)
        return stacked[(slice(None),) + rest] if rest else stacked

    def __array__(self, dtype=None):
        # Last-resort full materialization; napari shouldn't call this for
        # display, but keep it correct just in case.
        arr = np.stack([self._frame(i) for i in range(self.shape[0])], axis=0)
        return arr.astype(dtype) if dtype is not None else arr

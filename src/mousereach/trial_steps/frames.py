"""A seek-based frame reader for a trial step.

WHY: today's outcome step already reads frames of the video for its picture checks (the landing-spot gate and the lost-in-shadow stage), by seeking to the
frames it needs; that is most of its time. A trial that decoded the whole video again would roughly double the step's cost. This reader decodes only the frames
asked for: it seeks across a long stretch with no frame needed and decodes straight through a short one (seeking is slower than decoding a few frames). It opens
the video once, on the first read, and counts what it did, so the step's log line can say how much was read.

    reader = SeekFrameReader(path)
    for frame_no, image in reader.read([100, 101, 102, 5000]):   # frames in any order; each is given once, in increasing order
        ...
    reader.frame(7000)          # one frame, or None
    reader.close()              # the step closes it after the trial (the video must not stay open: a later move of the mp4 would fail)

Images are as OpenCV gives them (BGR, uint8). A frame that cannot be read is skipped (``read``) or None (``frame``).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

# A stretch of more frames than this with none needed is crossed by seeking; a shorter one is decoded through.
SEEK_GAP = 150


class SeekFrameReader:
    def __init__(self, video_path, seek_gap: int = SEEK_GAP):
        self.video_path = Path(video_path)
        self.seek_gap = int(seek_gap)
        self._cap = None
        self._pos = -1                  # the frame the last decode returned
        self.frames_decoded = 0
        self.seeks = 0
        self.seconds = 0.0

    def _open(self):
        if self._cap is None:
            import cv2
            self._cap = cv2.VideoCapture(str(self.video_path))
            self._pos = -1
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = None
                raise OSError("the video %s could not be opened" % self.video_path.name)
        return self._cap

    def read(self, frames: Iterable[int]) -> Iterator[Tuple[int, object]]:
        import cv2
        wanted = sorted({int(f) for f in frames if int(f) >= 0})
        if not wanted:
            return
        cap = self._open()
        for f in wanted:
            t0 = time.time()
            if f <= self._pos or f - self._pos > self.seek_gap:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                self._pos = f - 1
                self.seeks += 1
            ok = True
            while self._pos < f - 1:
                if not cap.grab():
                    ok = False
                    break
                self._pos += 1
                self.frames_decoded += 1
            image = None
            if ok:
                ok, image = cap.read()
                if ok:
                    self._pos = f
                    self.frames_decoded += 1
            self.seconds += time.time() - t0
            if ok and image is not None:
                yield f, image
            else:
                self._pos = 10 ** 12      # position unknown after a failed read: the next frame is reached by seeking

    def frame(self, frame_no: int):
        for _f, image in self.read([frame_no]):
            return image
        return None

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def stats(self) -> dict:
        return {"frames_decoded": self.frames_decoded, "seeks": self.seeks, "read_seconds": round(self.seconds, 2)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def open_reader(video_path) -> Optional[SeekFrameReader]:
    """A reader for ``video_path``, or None when there is no video (the video is opened only on the first read)."""
    if video_path is None or not Path(video_path).is_file():
        return None
    return SeekFrameReader(video_path)

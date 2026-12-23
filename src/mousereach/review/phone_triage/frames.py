"""A pellet's frames as JPEG pictures, one per frame number.

WHY PICTURES, NOT A VIDEO CLIP
------------------------------
A triage answer is a statement about frames: "this reach, from this frame to
that one, did it". The frame number on screen must therefore name exactly
the picture shown. Frame N is the picture decoded as frame N by the reader
the desktop review window uses (video_frames.LazyVideo), so stepping,
jumping to a reach and "start here" all land on exactly the frame named.
Pictures are kept as JPEGs so a whole pellet fits in memory.

A 480 x 540 frame is about 30 kB as a JPEG, so a pellet's stretch of about
2,000 frames is about 60 MB. The stretch is decoded once, in order (fast),
and the pictures are kept only while that video is open.

The phone re-segmentation window walks a whole video (about 37,000 frames),
which is never held: it uses the windowed mode (``prefetch``), which keeps
only the pictures inside the few stretches asked for.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

JPEG_QUALITY = 90
# Pictures kept in memory for the open video (about 25 kB each: ~150 MB).
MAX_PICTURES = 6000


class FrameSource:
    """JPEG pictures of one video's frames, by frame number."""

    def __init__(self, video_path: Path, max_pictures: int = MAX_PICTURES):
        import cv2
        from mousereach.review.video_frames import LazyVideo
        self.path = Path(video_path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError("Could not open video: %s" % self.path)
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        # The desktop window's reader; it keeps no pictures of its own here.
        self._video = LazyVideo(self.path, self.n_frames, self.height, self.width,
                                max_cache=0)
        self._pictures: "OrderedDict[int, bytes]" = OrderedDict()
        self._max = int(max_pictures)
        self._lock = threading.Lock()
        self._fill_stop = threading.Event()
        self._fill_thread: Optional[threading.Thread] = None
        # windowed mode: the stretches wanted and the one thread decoding them
        self._want: list = []
        self._want_gen = 0
        self._wake = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._closed = False

    def picture(self, n: int) -> bytes:
        """Frame ``n`` as a JPEG. Raises IndexError outside the video."""
        n = int(n)
        if not 0 <= n < self.n_frames:
            raise IndexError("frame %d is outside the video (0-%d)" % (n, self.n_frames - 1))
        with self._lock:
            pic = self._pictures.get(n)
            if pic is not None:
                self._pictures.move_to_end(n)
                return pic
        pic = self._encode(self._video[n])
        self._keep(n, pic)
        return pic

    def _encode(self, rgb) -> bytes:
        import cv2
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError("Could not encode frame as JPEG")
        return buf.tobytes()

    def _keep(self, n: int, pic: bytes) -> None:
        with self._lock:
            self._pictures[n] = pic
            self._pictures.move_to_end(n)
            while len(self._pictures) > self._max:
                self._pictures.popitem(last=False)

    def fill(self, first: int, last: int) -> None:
        """Decode frames ``first``..``last`` in order on a background thread
        (sequential reading is many times faster than one seek per frame), so
        stepping through the pellet is instant. A fill already running is
        stopped first."""
        self.stop_fill()
        first = max(0, int(first))
        last = min(self.n_frames - 1, int(last))
        stop = self._fill_stop = threading.Event()

        def _run():
            for n in range(first, last + 1):
                if stop.is_set():
                    return
                with self._lock:
                    have = n in self._pictures
                if have:
                    continue
                try:
                    self._keep(n, self._encode(self._video[n]))
                except Exception as err:
                    logger.warning("Phone triage: could not decode frame %d of %s: %s",
                                   n, self.path.name, err)
                    return

        t = self._fill_thread = threading.Thread(target=_run, daemon=True,
                                                 name="phone-triage-frames")
        t.start()

    def stop_fill(self) -> None:
        self._fill_stop.set()
        t = self._fill_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5)

    # --- windowed mode -----------------------------------------------------
    def prefetch(self, windows) -> None:
        """Keep the pictures around each ``(centre, radius)`` of ``windows``,
        the most wanted first, decoded on a background thread. Pictures outside
        every window are dropped, and the windows are cut off at the cap, so
        memory never grows with the video's length."""
        ranges, held = [], 0
        for centre, radius in windows:
            centre = max(0, min(self.n_frames - 1, int(centre)))
            first = max(0, centre - int(radius))
            last = min(self.n_frames - 1, centre + int(radius))
            room = self._max - held
            if room <= 0:
                break
            if last - first + 1 > room:
                first = max(first, centre - room // 2)
                last = min(last, first + room - 1)
            held += last - first + 1
            ranges.append((first, centre, last))
        with self._lock:
            self._want = ranges
            self._want_gen += 1
            for n in [n for n in self._pictures
                      if not any(a <= n <= b for a, _, b in ranges)]:
                del self._pictures[n]
            if self._worker is None:
                self._worker = threading.Thread(target=self._serve, daemon=True,
                                                name="phone-frames-window")
                self._worker.start()
            self._wake.notify_all()

    def held(self) -> int:
        """How many pictures are in memory."""
        with self._lock:
            return len(self._pictures)

    def _serve(self) -> None:
        """One thread, so one reader of the file, for as long as it is open."""
        done = 0
        while True:
            with self._lock:
                while not self._closed and self._want_gen == done:
                    self._wake.wait()
                if self._closed:
                    return
                done, ranges = self._want_gen, list(self._want)
            for first, centre, last in ranges:
                # from the centre forward, then what lies before it
                for n in list(range(centre, last + 1)) + list(range(first, centre)):
                    with self._lock:
                        if self._closed or self._want_gen != done:
                            break
                        if n in self._pictures:
                            continue
                    try:
                        pic = self._encode(self._video[n])
                    except Exception as err:
                        logger.warning("Could not decode frame %d of %s: %s",
                                       n, self.path.name, err)
                        break
                    with self._lock:
                        if self._want_gen == done:
                            self._pictures[n] = pic

    def close(self) -> None:
        """Stop decoding and let go of the file and the pictures."""
        self.stop_fill()
        with self._lock:
            self._closed = True
            self._wake.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5)
        self._video.close()
        with self._lock:
            self._pictures.clear()

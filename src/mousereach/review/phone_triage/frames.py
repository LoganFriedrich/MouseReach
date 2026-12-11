"""A pellet's frames as JPEG pictures, one per frame number.

WHY PICTURES, NOT A VIDEO CLIP
------------------------------
A triage answer is a statement about frames: "this reach, from this frame to
that one, did it". The frame number on the page must therefore name exactly
the picture on screen. A browser's video element is driven by time, not by
frame: it seeks to a time, decodes from the nearest key frame and shows
whatever frame its decoder lands on, and browsers differ in how they round
(a 59.94 fps file makes every frame time a repeating decimal). Even an
all-intra clip, which removes the key-frame problem, leaves the rounding:
stepping one frame can show the same picture twice or skip one, and the page
cannot tell. A picture per frame number has no such gap: frame N is the
picture decoded as frame N, by the same reader the desktop review window
uses (video_frames.LazyVideo), so stepping, jumping to a reach and "start
here" all land on exactly the frame named.

The cost is size: a 480 x 540 frame is about 25 kB as a JPEG, so a pellet's
stretch of about 2,000 frames is about 50 MB if every frame is viewed. The
page fetches only the frames around the one shown (and ahead while playing),
and the server decodes the stretch once, in order (fast), keeping the
pictures in memory only while that video is open.

ASCII-only log text (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

JPEG_QUALITY = 80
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

    def close(self) -> None:
        """Stop decoding and let go of the file and the pictures."""
        self.stop_fill()
        self._video.close()
        with self._lock:
            self._pictures.clear()

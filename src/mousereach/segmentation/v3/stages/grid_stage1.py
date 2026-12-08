"""grid backbone, STAGE 1 validation (no cut is placed here): the grid's wrapped phase against the old wall traces, the numbered position against the stored v41a number reads,
the measured fair tolerance, the clean numbered series through segments 15-20, and the position series figures.

Reads: grid_backbone\\_fit, _numbers (grid_run, grid_numbers), the old wall traces (late_tray_sheets_v41a\\_wall), per_segment_v41a.csv (seg_report_steps.classify with the tray-end count),
the trusted manifest (person's cuts). Writes only into grid_backbone (stage1_*.txt / .csv, figures). No video is opened.

Definitions (fixed here, before the numbers were looked at):
  segment index of a frame   k = the person's segment (frames from cut k-1 up to cut k, k = 1..20); 0 before the first cut, 21 after the last.
  vote decided               a track's number vote is DECIDED when the best offset beats the second by at least VOTE_MARGIN (log units) over at least VOTE_FRAMES frames and at least 3 of its
                             frames (and 30 percent) read decisively (frame margin 8) .
  area at a rest             m + round(0.5 - X) with X the rest's median unwrapped wall position, m the track's voted offset.
  settled rest of a segment  the longest rest (grid_track.rests: at least 60 frames within 0.04 cell) inside the chain's cuts of the segment (the person's where the chain has none).
  clean series 15-20         the video has a settled rest in each of the person's segments 15..20, all in ONE track whose vote is decided, the areas at those rests are 15, 16, ..., 20 in
                             order, and no number read inside the segments 15..20 disagrees with the voted offset. A video is also reported with the weaker conditions one by one.
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import edgesteps_common as S
from . import grid_run as GR
from . import grid_track as GT
from . import seg_report_steps as SR

SR.COUNT_OVERRIDES_VERSIONS.update(["v33a", "v33b", "v33c", "v34a", "v36b", "v36c", "v36f", "v39b", "v40b", "v41a"])
SR.TAIL_COUNT_VERSIONS.add("v41a")

OUT = GR.OUT
OLD = S.OUT / "late_tray_sheets_v41a" / "_wall"
VOTE_MARGIN = 20.0
VOTE_FRAMES = 6


class Video:
    """fit + tracks + number vote of one video"""

    def __init__(self, rec, out_dir=OUT, rest_step=None, numbers_dir="_numbers"):
        """rest_step: grid_track.unwrap_tracks' limit on the step of an unclear frame (None = the round 1-6 tracker); numbers_dir: the folder of the number votes (_numbers_v50 holds the
        re-votes of the tracks the changed tracker produced)"""
        self.rec = rec
        self.rest_step = rest_step
        self.numbers_dir = numbers_dir
        self.video = rec["video"]
        z = np.load(Path(out_dir) / "_fit" / (self.video + ".npz"))
        self.ok = len(z["f"]) > 0
        self.cuts = np.array(rec["truth_cuts"])
        if not self.ok:
            return
        self.z = {k: z[k] for k in z.files if not k.startswith("stamp") and k != "setup_json"}
        self.f = z["f"]
        self.pitch = float(z["pitch"])
        self.X, self.tr, self.tracks, self.stats = GT.unwrap_tracks(self.f, z["u"].astype(float), z["seen"], self.pitch, z["valid1"], z["u2"].astype(float), z["valid2"], z["amb"], rest_step=rest_step)
        self.rests = GT.rests(self.f, self.X, self.tr)
        nf = Path(out_dir) / numbers_dir / (self.video + ".json")
        self.num = json.loads(nf.read_text(encoding="utf-8")) if nf.exists() else None
        self.m = {}
        if self.num and self.num.get("ok"):
            for t in self.num["tracks"]:
                if (t.get("m") is not None and t.get("margin", 0) >= VOTE_MARGIN and t.get("n_frames_read", 0) >= VOTE_FRAMES and t.get("frames_decisive", 0) >= 3
                        and t.get("frames_decisive", 0) >= 0.3 * t.get("n_frames_read", 1)):
                    self.m[t["id"]] = t["m"]
        self.old = np.load(OLD / (self.video + ".npz"))

    def seg_of(self, frames):
        """person's segment index of each frame: 0 before cut 0, 1..20, 21 after cut 20"""
        return np.searchsorted(self.cuts, frames, side="right")

    def P(self):
        """position in area units (NaN where unknown or the track has no decided offset)"""
        P = np.full(len(self.f), np.nan)
        ok = np.isfinite(self.X)
        mm = np.array([self.m.get(t, np.nan) if t >= 0 else np.nan for t in self.tr], float)
        P[ok] = mm[ok] + 0.5 - self.X[ok]
        return P

    def rest_area(self, r):
        m = self.m.get(r["track"])
        if m is None:
            return None, None
        P = m + 0.5 - r["x"]
        return int(np.round(P)), float(P - np.round(P))



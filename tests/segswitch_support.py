"""Small synthetic stand-ins for the tests of the tray-chain segmenter's switch: a pose file, a video file, and a stub segmenter result.

A real video is never needed: the segmenter is replaced by a SegmentResult built here (the type segment_video returns), and the pose file is a table of the
columns the pose-quality check reads. Nothing here names a real video, a folder of a lab or a person.
"""
import numpy as np
import pandas as pd

from mousereach.segmentation.v3.result import Boundary, Pellet, SegmentResult

STEM = "20990101_ABC9901_P1"        # an invented id
POSE_SUFFIX = "DLC_resnet50_testShuffle1_1000.h5"
STEP = 1800                         # frames between two cuts of the stub tray


def write_pose(folder, stem=STEM, n_frames=40000):
    """a pose file with the six tracked points the pose-quality check reads (random numbers: only the shape and the length matter)"""
    cols = [("scorer", bp, c) for bp in ("BOXL", "BOXR", "SABL", "SABR", "SATL", "SATR") for c in ("x", "y", "likelihood")]
    df = pd.DataFrame(np.random.RandomState(0).rand(n_frames, len(cols)), columns=pd.MultiIndex.from_tuples(cols))
    p = folder / ("%s%s" % (stem, POSE_SUFFIX))
    df.to_hdf(p, key="df_with_missing", mode="w")
    return p


def write_video(folder, stem=STEM):
    p = folder / ("%s.mp4" % stem)
    p.write_bytes(b"not a real video")
    return p


def make_result(stem=STEM, n_presented=20, undecided=(), fewer=False, n_frames=40000, version="v57a"):
    """A SegmentResult for a tray of ``n_presented`` presentations: one boundary per presentation start and the closing cut, every one decided except the boundary
    indices in ``undecided`` (cuts that are placed but left to a person)."""
    bounds, pellets = [], []
    for j in range(n_presented + 1):
        frame = 100 + STEP * j
        dec = j not in undecided
        bounds.append(Boundary(index=j, frame=frame, pellet=(j + 1) if (dec and j < n_presented) else None, decided=dec,
                               reason=("pellet %d proven by the tray number read in its stretch (step 36)" % (j + 1)) if dec else "left to a person: the number could not be read",
                               rule="1_clean_pass" if dec else ""))
    for k in range(1, 21):
        if k <= n_presented:
            pellets.append(Pellet(number=k, decided=(k - 1) not in undecided and k not in undecided, start=100 + STEP * (k - 1), end=100 + STEP * k,
                                  reason="pellet %d proven" % k, rule_start="1_clean_pass", rule_end="1_clean_pass", proof="read", step=36))
        else:
            pellets.append(Pellet(number=k, decided=False, start=None, end=None, reason="left to a person: no chain stretch carries the number", rule_start="", rule_end=""))
    for p in pellets:
        if p.number in undecided and p.number <= n_presented:
            p.decided = False
            p.reason = "left to a person: the number could not be read"
    decided = [p for p in pellets if p.decided]
    closing = next((b for b in bounds if b.index == n_presented and b.decided), None)
    return SegmentResult(boundaries=bounds, closing_boundary=closing, fewer_presentations=fewer, n_decided_pellets=len(decided), pellets=pellets, version=version,
                         n_frames=n_frames, video_id=stem)

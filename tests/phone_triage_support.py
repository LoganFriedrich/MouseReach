"""A small triage bundle for the phone triage tests, built under tmp_path
with invented ids: a short video whose frames carry their own number (so a
test can tell which frame it was given), the segments, reaches, outcomes and
assignments files, and the manifest."""
import json
from pathlib import Path

import numpy as np

STEM = "20990101_ABC9901_P1"
N_FRAMES = 400
FPS = 60.0
# Three pellets: 50-149, 150-249, 250-349. Pellets 1 and 2 are triaged
# (the outcome step could not call them), pellet 3 is not.
BOUNDARIES = [50, 150, 250, 350]
REACHES = [
    {"reach_id": 1, "start_frame": 80, "end_frame": 95},
    {"reach_id": 2, "start_frame": 100, "end_frame": 112},
    {"reach_id": 3, "start_frame": 180, "end_frame": 190},
    {"reach_id": 4, "start_frame": 270, "end_frame": 280},
]


def frame_value(n: int) -> int:
    """The grey level frame ``n`` is painted with (survives compression)."""
    return (n * 5) % 250


def write_video(path: Path, n_frames: int = N_FRAMES, w: int = 64, h: int = 48) -> Path:
    import cv2
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    assert out.isOpened()
    for n in range(n_frames):
        out.write(np.full((h, w, 3), frame_value(n), np.uint8))
    out.release()
    return path


def make_bundle(queue: Path, stem: str = STEM, video: bool = True) -> Path:
    b = Path(queue) / stem
    b.mkdir(parents=True)
    if video:
        write_video(b / f"{stem}.mp4")
    (b / f"{stem}_segments.json").write_text(json.dumps(
        {"video_name": stem, "boundaries": BOUNDARIES}), encoding="utf-8")
    (b / f"{stem}_reaches.json").write_text(json.dumps(
        {"video_name": stem, "reaches": REACHES}), encoding="utf-8")
    (b / f"{stem}_pellet_outcomes.json").write_text(json.dumps({
        "video_name": stem, "segments": [
            {"segment_num": 1, "outcome": "triaged", "interaction_frame": 104},
            {"segment_num": 2, "outcome": "triaged", "interaction_frame": 185},
            {"segment_num": 3, "outcome": "untouched"},
        ]}), encoding="utf-8")
    (b / f"{stem}_reach_assignments.json").write_text(json.dumps(
        {"video_name": stem, "reaches": []}), encoding="utf-8")
    (b / f"{stem}_manifest.json").write_text(json.dumps({
        "video_stem": stem,
        "canonical_video_path": str(b / f"{stem}.mp4"),
    }), encoding="utf-8")
    return b


def point_roots_at(tmp_path: Path, monkeypatch) -> Path:
    """Paths' review and storage roots under tmp_path; returns the triage
    queue folder."""
    from mousereach.config import Paths
    review = tmp_path / "Processing" / "Review"
    queue = review / "triage"
    queue.mkdir(parents=True)
    nas = tmp_path / "nas"
    nas.mkdir()
    monkeypatch.setattr(Paths, "NAS_ROOT", nas, raising=False)
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", tmp_path / "Processing", raising=False)
    monkeypatch.setattr(Paths, "REVIEW_ROOT", review, raising=False)
    monkeypatch.setattr(Paths, "TRIAGE_REVIEW", queue, raising=False)
    monkeypatch.setattr(Paths, "ANALYZED_OUTPUT", tmp_path / "Analyzed", raising=False)
    return queue


def freeze_clock_and_name(monkeypatch, when="2099-01-02T03:04:05.000006",
                          who="reviewer-a"):
    """The save stamps the time and the login: fixed, so two saves of the
    same answer can be compared byte for byte."""
    from mousereach.review import causal_review_io as io
    monkeypatch.setattr(io, "_get_timestamp", lambda: when)
    monkeypatch.setattr(io, "_get_username", lambda: who)

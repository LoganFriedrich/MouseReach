"""A video the segmenter leaves to a person reaches the re-segmentation queue whole, and the fix-segmentation tool shows what the segmenter decided.

Item 2 of the switch. The cuts it placed are proposals the person accepts or moves (the tool's guided walk, as for any machine's cuts); the doubtful ones are marked.
Built under tmp_path with invented ids; no window is opened.
"""
import json
from types import SimpleNamespace

import pytest

import mousereach.review.fix_segmentation_widget as fsw
from mousereach.review.fix_segmentation_widget import FixSegmentationWidget
from mousereach.review.resegmented import (boundary_marks, boundary_note, doubtful_frames, needs_recut, resegmented_since_entry, segmenter_summary)
from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")      # the hand-over is the tray-chain segmenter's: it is named here
    monkeypatch.setattr(engine, "settings", lambda: {})
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _segmented(tmp_path, result, monkeypatch):
    write_pose(tmp_path)
    write_video(tmp_path)
    monkeypatch.setattr(engine, "compute", lambda *a, **k: result)
    out = batch.process_single(next(tmp_path.glob("*.h5")))
    return out, json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))


def _routed(tmp_path, seg):
    """the bundle the deep-review route makes: the segments file with the reason it was sent"""
    b = tmp_path / "Processing" / "Review" / "deep_review" / STEM
    b.mkdir(parents=True)
    (b / ("%s_segments.json" % STEM)).write_text(json.dumps(seg), encoding="utf-8")
    (b / ("%s_routing.json" % STEM)).write_text(json.dumps({"routed_at": "2000-01-01T09:00:00", "routed_reason": "segmentation_failed: the segmenter left it to a person"}))
    (b / ("%s_manifest.json" % STEM)).write_text(json.dumps({"video_stem": STEM}))
    return b


def test_the_queue_lists_the_whole_video_and_nobody_has_cut_it_yet(tmp_path, monkeypatch):
    _, seg = _segmented(tmp_path, make_result(undecided=(7,)), monkeypatch)
    b = _routed(tmp_path, seg)
    assert needs_recut(b, STEM)[0] is True                              # machine cuts: a person must set or confirm every one before it leaves
    assert resegmented_since_entry(b, STEM)[0] is False
    monkeypatch.setattr("mousereach.watcher.work_priority.load_lab_policy", lambda: (_ for _ in ()).throw(RuntimeError("no policy")))

    class _L:
        def __init__(self): self.t = ""
        def setText(self, t): self.t = t
    stub = SimpleNamespace(queue_dir=b.parent, header=_L(), status=_L(), _queue=[], _load_bundle=lambda x: None,
                           _needs_reseg=lambda bb, s: FixSegmentationWidget._needs_reseg(None, bb, s), _uncut_bundle=lambda bb: False)
    FixSegmentationWidget._load_queue(stub)
    assert [x.name for x in stub._queue] == [STEM]


def test_the_cuts_it_placed_are_the_proposals_and_the_doubtful_one_is_marked(tmp_path, monkeypatch):
    _, seg = _segmented(tmp_path, make_result(undecided=(7,)), monkeypatch)
    assert len(seg["boundaries"]) == 21                                   # pre-filled: the person accepts or moves each, as for any machine's cuts
    bad = 100 + 1800 * 7
    assert doubtful_frames(seg) == [bad] and doubtful_frames(seg, boundaries=[100]) == []
    assert "LEFT THIS CUT TO YOU" in boundary_note(seg, bad) and "number could not be read" in boundary_note(seg, bad)
    ok = boundary_note(seg, 100)
    assert ok.startswith("The segmenter decided this cut") and "LEFT" not in ok
    assert boundary_note(seg, 99999) == ""                                 # a cut it recorded nothing about says nothing
    assert "1 of 21 cuts are marked" in segmenter_summary(seg)
    assert len(boundary_marks(seg)) == 21


def test_the_summary_says_when_the_tray_stopped_early(tmp_path, monkeypatch):
    _, seg = _segmented(tmp_path, make_result(n_presented=16, fewer=True), monkeypatch)
    s = segmenter_summary(seg)
    assert "decided all 17 cuts" in s and "only 16 presentations" in s


def test_an_older_file_has_no_marks_and_says_nothing():
    old = {"boundaries": [1, 2, 3], "needs_human": []}
    assert boundary_marks(old) == {} and doubtful_frames(old) == [] and boundary_note(old, 1) == "" and segmenter_summary(old) == ""


def test_the_walk_asks_about_every_cut_and_saving_moves_the_machines_record_aside(tmp_path, monkeypatch):
    _, seg = _segmented(tmp_path, make_result(undecided=(7,)), monkeypatch)
    b = _routed(tmp_path, seg)
    cuts = list(seg["boundaries"])
    calls = {c: {"frame": c, "action": "accepted"} for c in cuts}

    class _Box:
        @classmethod
        def warning(cls, *a, **k):
            raise AssertionError("refused: %r" % (a,))
        critical = warning
    monkeypatch.setattr(fsw, "QMessageBox", _Box)

    class _L:
        t = ""
        def setText(self, t): self.t = t
        def text(self): return self.t
    stub = SimpleNamespace(seg_path=b / ("%s_segments.json" % STEM), seg=dict(seg), video_stem=STEM, boundaries=list(cuts), original_boundaries=list(cuts), n_frames=40000,
                           _pose_frames=40000, status=_L(), _next_video=lambda: None, _calls=calls, _removed_calls=[])
    stub._uncalled = lambda: FixSegmentationWidget._uncalled(stub)
    FixSegmentationWidget._save(stub)
    saved = json.loads((b / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))
    assert saved["boundary_source"] == "human" and saved["boundaries"] == cuts
    assert "boundary_decisions" not in saved and len(saved["boundary_decisions_resolved"]) == 21     # they described the machine's cuts
    assert saved["needs_human"] == [] and saved["needs_human_resolved"]
    # and from here on the segmenter keeps these cuts
    pose = next(tmp_path.glob("*.h5"))
    (b / pose.name).write_bytes(pose.read_bytes())            # the returned bundle's pose beside the person's cuts
    assert batch.process_single(b / pose.name)["preserved_human_boundaries"] is True


def test_a_cut_left_unwalked_cannot_be_saved(tmp_path, monkeypatch):
    _, seg = _segmented(tmp_path, make_result(undecided=(7,)), monkeypatch)
    b = _routed(tmp_path, seg)
    cuts = list(seg["boundaries"])
    said = []

    class _Box:
        @classmethod
        def warning(cls, *a, **k):
            said.append(a[1])
        critical = warning
    monkeypatch.setattr(fsw, "QMessageBox", _Box)
    stub = SimpleNamespace(seg_path=b / ("%s_segments.json" % STEM), seg=dict(seg), video_stem=STEM, boundaries=list(cuts), original_boundaries=list(cuts), n_frames=40000,
                           _pose_frames=40000, status=SimpleNamespace(setText=lambda t: None), _next_video=lambda: None,
                           _calls={c: {"frame": c, "action": "accepted"} for c in cuts if c != 100 + 1800 * 7}, _removed_calls=[], _gw_idx=0, _gw_load=lambda: None,
                           _first_uncalled_idx=lambda: 7)
    stub._uncalled = lambda: FixSegmentationWidget._uncalled(stub)
    FixSegmentationWidget._save(stub)
    assert said and "Not every boundary checked" in said[0]
    assert json.loads((b / ("%s_segments.json" % STEM)).read_text(encoding="utf-8")).get("boundary_source") != "human"

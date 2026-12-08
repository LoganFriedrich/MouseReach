"""A normal run of the segmentation step (the current segmenter, no re-run marker) behaves exactly as it did before the trial segmenter came in.

Two edge cases were stricter on this branch than on master, for every video: a segments file that exists but cannot be read stopped the step as an infrastructure fault,
and an OSError while writing the cuts said so (error_kind). On master the first is cut again over the file and the second is a plain failed result with no kind. The
stricter handling is for the videos a person ordered re-run (the trial segmenter, which a person's cuts must never be lost to), and only for them.

Built under tmp_path with invented ids; both segmenters are stood in (a real video is never read), and nothing here touches a live folder or database.
"""
import json

import pytest

from segswitch_support import STEM

from mousereach.segmentation.core import batch, engine

from test_trial_segmenter_scope import both, _no_settings_no_index, _marker, _segments  # noqa: F401  (fixtures and helpers)


def _seg_path(folder):
    return folder / ("%s_segments.json" % STEM)


# ---------------------------------------------------------------- an unreadable segments file

@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_a_normal_run_cuts_the_video_again_over_a_segments_file_it_cannot_read(both, content):
    _seg_path(both.dir).write_text(content, encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is True and "error_kind" not in out          # as on master: the file is cut again, not a fault
    assert both.ran == ["multi"]
    assert _segments(both.dir)["segmenter_version"] == "2.2.4"          # the unreadable file was replaced by the current segmenter's cuts


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_a_rerun_video_with_a_segments_file_it_cannot_read_is_an_infrastructure_fault(both, content):
    marker = _marker(both.dir)
    _seg_path(both.dir).write_text(content, encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert both.ran == [] and marker.exists()                          # nothing cut, the marker stays for the retry
    assert _seg_path(both.dir).read_text(encoding="utf-8") == content   # the file is left as it is: it may be a person's cuts


def test_a_run_where_the_trial_is_selected_by_the_setting_is_as_strict_as_a_rerun(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")
    _seg_path(both.dir).write_text("{not json", encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE and both.ran == []


# ---------------------------------------------------------------- an OSError while writing the cuts

def _fail_on_write(monkeypatch):
    def boom(*a, **k):
        raise OSError("the share went away")
    monkeypatch.setattr(engine, "save_run", boom)


def test_a_normal_run_that_cannot_write_its_cuts_gives_a_plain_failed_result(both, monkeypatch):
    _fail_on_write(monkeypatch)
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["status"] == "failed" and out["error"] == "the share went away"
    assert "error_kind" not in out                                     # as on master: the caller judges it by the facts it always did


def test_a_rerun_video_that_cannot_write_its_cuts_is_an_infrastructure_fault_and_keeps_its_marker(both, monkeypatch):
    marker = _marker(both.dir)
    _fail_on_write(monkeypatch)
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert marker.exists()


def test_a_broken_segmenter_is_an_infrastructure_fault_on_every_path(both, monkeypatch):
    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the worker ran out of time")
    monkeypatch.setattr(engine, "compute", broken)
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")
    out = batch.process_single(both.pose)
    assert out["error_kind"] == batch.ERROR_INFRASTRUCTURE

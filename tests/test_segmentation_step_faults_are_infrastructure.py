"""A segmentation step that broke is an infrastructure fault on every run of the tool's segmenter, never a reason to cut over a file or a question for a person.

Two cases: a segments file that exists but cannot be read (what it holds cannot be told, and it may be a person's cuts: the step fails, is retried, and the file is
left as it is), and an OSError while writing the cuts. Both are said as ``error_kind: infrastructure``, for an ordinary run and for a video a person ordered re-run
alike. Only where a setting names the previous segmenter does the step behave as that segmenter always did: the unreadable file is cut again over, and a write error
is a plain failed result the caller judges on the facts it always did.

Built under tmp_path with invented ids; both segmenters are stood in (a real video is never read), and nothing here touches a live folder or database.
"""
import json

import pytest

from segswitch_support import STEM

from mousereach.segmentation.core import batch, engine

from test_tray_chain_segmenter_is_the_default import both, _no_settings_no_index, _marker, _segments  # noqa: F401  (fixtures and helpers)


def _seg_path(folder):
    return folder / ("%s_segments.json" % STEM)


# ---------------------------------------------------------------- an unreadable segments file

@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_a_normal_run_never_cuts_over_a_segments_file_it_cannot_read(both, content):
    _seg_path(both.dir).write_text(content, encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert both.ran == []
    assert _seg_path(both.dir).read_text(encoding="utf-8") == content   # the file is left as it is: it may be a person's cuts


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"])
def test_a_rerun_video_with_a_segments_file_it_cannot_read_is_an_infrastructure_fault(both, content):
    marker = _marker(both.dir)
    _seg_path(both.dir).write_text(content, encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert both.ran == [] and marker.exists()                          # nothing cut, the marker stays for the retry
    assert _seg_path(both.dir).read_text(encoding="utf-8") == content


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_where_a_setting_names_the_previous_segmenter_the_file_is_cut_again_as_that_segmenter_always_did(both, monkeypatch, content):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    _seg_path(both.dir).write_text(content, encoding="utf-8")
    out = batch.process_single(both.pose)
    assert out["success"] is True and "error_kind" not in out
    assert both.ran == ["multi"] and _segments(both.dir)["segmenter_version"] == "2.2.4"


# ---------------------------------------------------------------- an OSError while writing the cuts

def _fail_on_write(monkeypatch):
    def boom(*a, **k):
        raise OSError("the share went away")
    monkeypatch.setattr(engine, "save_run", boom)


def test_a_normal_run_that_cannot_write_its_cuts_is_an_infrastructure_fault(both, monkeypatch):
    _fail_on_write(monkeypatch)
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["status"] == "failed" and out["error"] == "the share went away"
    assert out["error_kind"] == batch.ERROR_INFRASTRUCTURE


def test_a_rerun_video_that_cannot_write_its_cuts_is_an_infrastructure_fault_and_keeps_its_marker(both, monkeypatch):
    marker = _marker(both.dir)
    _fail_on_write(monkeypatch)
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["error_kind"] == batch.ERROR_INFRASTRUCTURE
    assert marker.exists()


def test_where_a_setting_names_the_previous_segmenter_a_write_error_is_a_plain_failed_result(both, monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "multi")
    _fail_on_write(monkeypatch)
    out = batch.process_single(both.pose)
    assert out["success"] is False and out["status"] == "failed" and out["error"] == "the share went away"
    assert "error_kind" not in out                                     # the caller judges it by the facts it always did


def test_a_broken_segmenter_is_an_infrastructure_fault(both, monkeypatch):
    def broken(*a, **k):
        raise engine.SegmenterUnavailable("the worker ran out of time")
    monkeypatch.setattr(engine, "compute", broken)
    out = batch.process_single(both.pose)
    assert out["error_kind"] == batch.ERROR_INFRASTRUCTURE

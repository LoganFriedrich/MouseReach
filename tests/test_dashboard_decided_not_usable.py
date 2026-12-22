"""A video a person set aside for good is shown as decided, not as work.

WHY: a video set aside as not usable (review/filming_problem.set_aside: its
bundle moves to Review/_Problematic/<video>/ with <video>_unusable_video.json)
keeps its posed copy in the posed folder. The dashboard's folder scan never
looked in _Problematic, so every decided video was counted as "Posed, waiting
for analysis" for ever, a recording whose videos were all set aside stayed
"waiting to be cut", and a quarantined second copy of a filed video hid that
the video is filed. Decided videos now have their own row, shown only when
there is one, and are never counted in what is left to do.

Everything here is built from invented names under tmp_path; no real folder,
database or sheet is read.
"""
import json

import pytest

from mousereach.dashboard import folder_scan
from mousereach.dashboard import summary as sm


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """An empty pipeline tree under tmp_path that the scan reads instead of the
    real one; returns its folders by name."""
    import mousereach.config as cfg
    from mousereach.config import Paths
    nas = tmp_path / "nas"
    quarantine = nas / "Processing" / "Quarantine"
    dirs = {"NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed",
            "MULTI_ANIMAL_SOURCE": nas / "Unanalyzed" / "Multi-Animal",
            "SINGLE_ANIMAL_OUTPUT": nas / "Unanalyzed" / "Single_Animal",
            "DLC_STAGING": nas / "Processing" / "Posed",
            "FAILED": nas / "Processing" / "Failed",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
            "PROCESSING": tmp_path / "work" / "Processing",
            "REPOSE_QUEUE": nas / "Processing" / "Repose_Queue"}
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, d, raising=False)
    quarantine.mkdir(parents=True)

    class _Config:
        @staticmethod
        def load():
            return _Config()

        @staticmethod
        def get_quarantine_dir():
            return quarantine
    monkeypatch.setattr(cfg, "WatcherConfig", _Config)
    dirs["QUARANTINE"] = quarantine
    dirs["PROBLEMATIC"] = nas / "Processing" / "Review" / "_Problematic"
    return dirs


def _set_aside(lab, stem, with_reason=True):
    """What filming_problem.set_aside leaves: the folder and its reason file."""
    d = lab["PROBLEMATIC"] / stem
    d.mkdir(parents=True)
    (d / f"{stem}.mp4").write_text("v")
    if with_reason:
        (d / f"{stem}_unusable_video.json").write_text(json.dumps(
            {"video_id": stem, "kind": "unusable_video", "reason": "wrong tray filmed"}))
    return d


def _counts(summary):
    return {r.key: r.count for r in summary.rows}


def test_a_set_aside_video_is_decided_and_not_waiting_for_analysis(lab):
    decided, waiting = "20990101_PROJA0101_P1", "20990101_PROJA0102_P1"
    for stem in (decided, waiting):
        (lab["DLC_STAGING"] / f"{stem}.mp4").write_text("v")     # both have a posed copy
    _set_aside(lab, decided)

    files = folder_scan.scan_pipeline_folders()
    assert files[decided]["current_stage"] == "set_aside_unusable"
    assert files[decided]["status"] == "set_aside"               # not failed, not in progress
    s = sm.summarise(files)
    counts = _counts(s)
    assert counts["decided"] == 1 and counts["posed"] == 1 and s.total == 2
    row = next(r for r in s.rows if r.key == "decided")
    assert "not usable" in row.label and "nothing to do" in row.label


def test_the_decided_row_is_shown_only_when_there_is_one(lab):
    (lab["DLC_STAGING"] / "20990101_PROJA0102_P1.mp4").write_text("v")
    s = sm.summarise(folder_scan.scan_pipeline_folders())
    assert "decided" not in _counts(s)


def test_only_a_folder_with_its_reason_file_is_a_decided_video(lab):
    """Leftovers kept in _Problematic for a person, and a recording set aside
    as a recording issue, are not single videos decided as not usable."""
    _set_aside(lab, "20990101_PROJA0103_P1", with_reason=False)
    (lab["PROBLEMATIC"] / "_stale_bundles_20990101").mkdir()
    (lab["PROBLEMATIC"] / "20990101_PROJA0101,PROJA0102_P1.mkv").write_text("v")
    assert folder_scan.scan_pipeline_folders() == {}


def test_a_recording_whose_videos_are_all_decided_or_filed_is_not_waiting_to_be_cut(lab):
    animals = ["PROJA01%02d" % n for n in range(1, 9)]
    rec = "20990102_%s_P1" % ",".join(animals)
    (lab["MULTI_ANIMAL_SOURCE"] / f"{rec}.mkv").write_text("v")
    for animal in animals[:7]:
        _set_aside(lab, "20990102_%s_P1" % animal)
    filed = lab["ANALYZED_OUTPUT"] / "PROJA"
    filed.mkdir()
    (filed / ("20990102_%s_P1_reaches.json" % animals[7])).write_text("{}")

    counts = _counts(sm.summarise(folder_scan.scan_pipeline_folders()))
    assert counts["to_cut"] == 0
    assert counts["decided"] == 7 and counts["filed"] == 1


def test_a_recording_with_a_video_still_missing_stays_waiting_to_be_cut(lab):
    animals = ["PROJA01%02d" % n for n in range(1, 9)]
    (lab["MULTI_ANIMAL_SOURCE"] / ("20990105_%s_P1.mkv" % ",".join(animals))).write_text("v")
    for animal in animals[:7]:
        _set_aside(lab, "20990105_%s_P1" % animal)
    assert _counts(sm.summarise(folder_scan.scan_pipeline_folders()))["to_cut"] == 1


def test_a_quarantined_second_copy_of_a_filed_video_counts_as_filed(lab):
    filed_too, only_copy = "20990103_PROJA0101_P1", "20990103_PROJA0102_P1"
    for stem in (filed_too, only_copy):
        (lab["QUARANTINE"] / f"{stem}.mp4.quarantine.json").write_text("{}")
    filed = lab["ANALYZED_OUTPUT"] / "PROJA"
    filed.mkdir()
    (filed / f"{filed_too}_reaches.json").write_text("{}")

    counts = _counts(sm.summarise(folder_scan.scan_pipeline_folders()))
    assert counts["filed"] == 1          # the filed video is filed, whatever sits in quarantine
    assert counts["set_aside"] == 1      # a quarantined file that is the only copy still shows


def test_a_decided_video_is_not_left_to_do_in_the_focus_box():
    focus = sm.Focus(status="ok", label="the paper set", subjects=frozenset({"PROJA0101", "PROJA0102"}))
    files = {"20990104_PROJA0101_P1": {"current_stage": "set_aside_unusable"},
             "20990104_PROJA0102_P1": {"current_stage": "triage"}}
    s = sm.summarise_focus(files, focus)
    assert s.videos_left == 1                                   # the triage video only
    assert s.pellets_left == sm.FULL_TRAY_PELLETS               # the decided one adds none
    assert {r.key: r.count for r in s.rows}["decided"] == 1

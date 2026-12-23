"""The dashboard's count reads folder listings, and can be made with no window.

WHY: the count behind tab 1 (and the phone Progress tab) asked every video
file for its own modified time -- one network round trip per file, about six
of the count's seven minutes on the shared drive -- and nothing made the count
unless a person pressed "Refresh counts", so the saved numbers could be days
old. The scan now takes each file's time from the folder listing it already
reads, looks into the review bundles several at a time, and
``mousereach-dashboard-recount`` (summary.main_recount) makes and saves the
same count from a scheduled task.

These tests hold the scan to what it found before (every place, the copy that
wins, leftovers and dot-folders left out, the times) and the command to its
exit codes. Everything is built from invented names under tmp_path; no real
folder, sheet or setting is read.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from mousereach.config import Paths
from mousereach.dashboard import folder_scan
from mousereach.dashboard import summary as sm

A, B, C, D, E, F, G, H = ("20990101_PROJA01%02d_P1" % n for n in range(1, 9))
RECORDING = "20990102_" + ",".join("PROJA01%02d" % n for n in range(1, 9)) + "_P1"
WHEN = 1_700_000_000.0            # a fixed modified time, given to every item built


def _touch(path, when=WHEN):
    path = Path(path)
    if not path.exists():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        else:
            path.mkdir(parents=True)
    os.utime(str(path), (when, when))
    return path


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A small pipeline: one video in each place the scan knows."""
    import mousereach.config as cfg
    nas = tmp_path / "nas"
    dirs = {"NAS_ROOT": nas, "ANALYZED_OUTPUT": nas / "Analyzed",
            "MULTI_ANIMAL_SOURCE": nas / "Unanalyzed" / "Multi-Animal",
            "SINGLE_ANIMAL_OUTPUT": nas / "Unanalyzed" / "Single_Animal",
            "DLC_STAGING": nas / "Processing" / "Posed",
            "FAILED": nas / "Processing" / "Failed",
            "TRIAGE_REVIEW": nas / "Processing" / "Review" / "triage",
            "DEEP_REVIEW": nas / "Processing" / "Review" / "deep_review",
            "PROCESSING": tmp_path / "work" / "Processing",
            "PROCESSING_ROOT": tmp_path / "work",
            # Named so the scan never looks at this machine's real folder.
            "REPOSE_QUEUE": nas / "Processing" / "Repose_Queue"}
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, d, raising=False)

    class _NoQuarantine:
        @staticmethod
        def load():
            raise RuntimeError("no watcher config in tests")
    monkeypatch.setattr(cfg, "WatcherConfig", _NoQuarantine)
    # The count's other readers: no sheets, no focus list (never the lab's own).
    monkeypatch.setattr(sm, "read_sheet_info", lambda: sm.SheetInfo())
    monkeypatch.setattr(sm, "read_focus", lambda: sm.Focus())
    monkeypatch.setattr(sm, "settings_projects", lambda: [])

    _touch(dirs["MULTI_ANIMAL_SOURCE"] / (RECORDING + ".mkv"))
    _touch(dirs["SINGLE_ANIMAL_OUTPUT"] / (A + ".mp4"))
    _touch(dirs["DLC_STAGING"] / (B + ".mp4"))
    _touch(dirs["PROCESSING"] / (C + "_reaches.json"))
    _touch(dirs["PROCESSING"] / (C + ".mp4"))
    _touch(dirs["FAILED"] / (D + ".mp4"))
    _touch(dirs["TRIAGE_REVIEW"] / E)
    _touch(dirs["DEEP_REVIEW"] / F)
    _touch(dirs["ANALYZED_OUTPUT"] / "PROJA" / "PROJA_01" / (G + "_reaches.json"))
    return dirs


def _stages(found):
    return {stem: info["current_stage"] for stem, info in found.items()}


def test_the_scan_finds_every_place_as_before(tree):
    found = folder_scan.scan_pipeline_folders()
    assert _stages(found) == {
        RECORDING: "raw_collage", A: "cropped", B: "dlc_complete", C: "processing",
        D: "failed", E: "triage", F: "deep_review", G: "analyzed"}
    # Each video's path is the item itself, and its time that item's own time.
    assert found[B]["metadata"]["path"] == str(tree["DLC_STAGING"] / (B + ".mp4"))
    assert found[C]["metadata"]["path"] == str(tree["PROCESSING"] / (C + "_reaches.json"))
    assert found[E]["metadata"]["path"] == str(tree["TRIAGE_REVIEW"] / E)
    assert found[G]["metadata"]["path"] == str(
        tree["ANALYZED_OUTPUT"] / "PROJA" / "PROJA_01" / (G + "_reaches.json"))
    when = datetime.fromtimestamp(WHEN).isoformat()
    assert {info["timestamps"].get("updated") for info in found.values()} == {when}


def test_the_copy_in_a_review_queue_still_wins(tree):
    """A filed video with a bundle in a queue is waiting for a person; one in
    both queues is in re-segmentation."""
    _touch(tree["TRIAGE_REVIEW"] / G)
    _touch(tree["TRIAGE_REVIEW"] / F)
    found = folder_scan.scan_pipeline_folders()
    assert found[G]["current_stage"] == "triage"
    assert found[F]["current_stage"] == "deep_review"
    assert len(found) == 8


def test_leftovers_dot_folders_and_loose_files_are_not_bundles(tree):
    from mousereach.watcher.review_routing import LEFT_NOTE
    _touch(tree["TRIAGE_REVIEW"] / H)
    _touch(tree["TRIAGE_REVIEW"] / H / LEFT_NOTE)
    _touch(tree["TRIAGE_REVIEW"] / ".scratch")
    _touch(tree["DEEP_REVIEW"] / "notes.txt")
    found = folder_scan.scan_pipeline_folders()
    assert H not in found and ".scratch" not in found and "notes.txt" not in found
    assert found[E]["current_stage"] == "triage"


def test_a_bundles_time_is_the_folders_own_time(tree):
    """A listing can show a subfolder's time from before its last save, so the
    bundle folder itself is asked (folder_scan._look_at_bundles)."""
    _touch(tree["TRIAGE_REVIEW"] / E, when=WHEN + 3600)
    looked = folder_scan._look_at_bundles(tree["TRIAGE_REVIEW"])
    assert looked == [(E, str(tree["TRIAGE_REVIEW"] / E), WHEN + 3600)]
    assert folder_scan._look_at_bundles(tree["NAS_ROOT"] / "no_such_queue") == []


def test_many_bundles_come_back_once_each_in_listing_order(tree):
    names = ["20990201_PROJA01%02d_P1" % n for n in range(1, 61)]
    for name in names:
        _touch(tree["DEEP_REVIEW"] / name)
    looked = [name for name, _path, _mt in folder_scan._look_at_bundles(tree["DEEP_REVIEW"])]
    assert sorted(looked) == sorted(names + [F])
    assert looked == [e.name for e in os.scandir(str(tree["DEEP_REVIEW"]))]


def test_no_video_file_is_asked_for_its_own_time(tree, monkeypatch):
    """The point of the change: the times come with the listings. One question
    per file was a network round trip per video (minutes on the share)."""
    asked = []
    real_stat = Path.stat
    inside = tree["NAS_ROOT"].parent          # this test's own folders only

    def counting_stat(self, *a, **kw):
        if self.suffix in (".mp4", ".mkv", ".json") and inside in self.parents:
            asked.append(str(self))
        return real_stat(self, *a, **kw)
    monkeypatch.setattr(Path, "stat", counting_stat)
    found = folder_scan.scan_pipeline_folders()
    assert len(found) == 8
    assert asked == []


def test_a_missing_or_unset_folder_holds_nothing(tree, monkeypatch):
    monkeypatch.setattr(Paths, "FAILED", None, raising=False)
    monkeypatch.setattr(Paths, "DLC_STAGING", tree["NAS_ROOT"] / "gone", raising=False)
    found = folder_scan.scan_pipeline_folders()
    assert D not in found and B not in found
    assert len(found) == 6


# --- the count with no window (mousereach-dashboard-recount) ------------------

def test_the_command_saves_the_count_the_dashboard_opens_with(tree, monkeypatch, capsys):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    assert sm.main_recount([]) == 0
    saved = sm.load_counts(sm.counts_path(tree["PROCESSING_ROOT"]))
    assert saved is not None
    everything = saved.summary_for(None, None)
    assert everything.total == 8
    assert everything.count(sm.TRIAGE) == 1 and everything.count(sm.RESEG) == 1
    assert everything.count(sm.FILED) == 1
    # The same numbers as the count made the dashboard's way, from one scan.
    direct = sm.summarise(folder_scan.scan_pipeline_folders())
    assert [(r.key, r.count) for r in everything.rows] == [(r.key, r.count) for r in direct.rows]
    out = capsys.readouterr().out
    assert "[OK] saved" in out and out.isascii()


def test_quiet_prints_one_line(tree, monkeypatch, capsys):
    """A scheduled run every half hour must not fill its log with the table."""
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    assert sm.main_recount(["--quiet"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and "[OK] saved" in lines[0] and "8 videos" in lines[0]


def test_out_writes_elsewhere_and_leaves_the_saved_count_alone(tree, monkeypatch, tmp_path):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    other = tmp_path / "look.json"
    assert sm.main_recount(["--out", str(other)]) == 0
    assert sm.load_counts(other).summary_for(None, None).total == 8
    assert not sm.counts_path(tree["PROCESSING_ROOT"]).exists()


def test_a_machine_that_does_not_count_by_itself_is_not_counted(tree, monkeypatch, capsys):
    """A graphics-card PC: the walk of the shared drive starves its watcher."""
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: False)
    monkeypatch.setattr(folder_scan, "scan_pipeline_folders",
                        lambda progress=None: pytest.fail("counted on a non-counting role"))
    assert sm.main_recount([]) == 2
    assert not sm.counts_path(tree["PROCESSING_ROOT"]).exists()
    assert "not counted" in capsys.readouterr().out


def test_force_counts_on_any_role(tree, monkeypatch, tmp_path):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: False)
    assert sm.main_recount(["--force", "--out", str(tmp_path / "f.json")]) == 0
    assert (tmp_path / "f.json").is_file()


def test_a_failed_count_exits_1_and_keeps_the_saved_count(tree, monkeypatch, capsys):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    assert sm.main_recount([]) == 0
    path = sm.counts_path(tree["PROCESSING_ROOT"])
    before = path.read_bytes()

    def broken(progress=None):
        raise OSError("the share is not there")
    monkeypatch.setattr(folder_scan, "scan_pipeline_folders", broken)
    capsys.readouterr()
    assert sm.main_recount([]) == 1
    out = capsys.readouterr().out
    assert "count failed" in out and "the share is not there" in out and out.isascii()
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.glob("*.tmp")] == []


def test_no_processing_root_exits_2(tree, monkeypatch):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    monkeypatch.setattr(Paths, "PROCESSING_ROOT", None, raising=False)
    assert sm.main_recount([]) == 2


def test_the_role_question_is_one_definition_shared_with_the_window():
    """The window and the scheduled count must agree on which machines count."""
    src = (Path(sm.__file__).parent / "widget.py").read_text(encoding="utf-8")
    assert "from mousereach.dashboard.summary import AUTO_COUNT_ROLES, auto_count_allowed" in src
    assert sm.AUTO_COUNT_ROLES == ("processing_server", "standalone")


def test_the_saved_file_is_plain_json_of_the_documented_shape(tree, monkeypatch):
    monkeypatch.setattr(sm, "auto_count_allowed", lambda: True)
    assert sm.main_recount([]) == 0
    data = json.loads(sm.counts_path(tree["PROCESSING_ROOT"]).read_text(encoding="utf-8"))
    assert data["format"] == sm.COUNTS_FORMAT
    assert set(data) == {"format", "counted_at", "catalog", "summaries"}
    assert "PROJA" in data["catalog"]

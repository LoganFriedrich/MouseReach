"""A precomputed segmentation is used only when the code that made it is the code that is running.

A version string does not say that the segmenter's code is unchanged. The package (segmentation/v3) has a content hash; a record of the bulk job names the commit it ran
from (``code_commit``) and no hash, so it counts only when it is the commit the tool declares AND the package still hashes to what it did at that commit (checked here
with git: the package is byte for byte the one of that commit). A record this tool's worker wrote carries the hash of the code that made it. The size and modification
time of the video and the pose file are checked as before.

Built under tmp_path with invented ids.
"""
import json
import subprocess
from pathlib import Path

import pytest

from segswitch_support import STEM, make_result, write_pose, write_video

from mousereach.segmentation.core import batch, engine, records

VERSION = "v57a"
REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv("MOUSEREACH_SEGMENTER", "tray_chain")      # the tray-chain segmenter is the one under test
    import mousereach.index as index
    monkeypatch.setattr(index.PipelineIndex, "load", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "save", lambda self: None, raising=False)
    monkeypatch.setattr(index.PipelineIndex, "record_file_created", lambda self, *a, **k: None, raising=False)


def _bulk_record(tmp_path, **change):
    """a record in the shape the bulk job writes: the commit and the version string, no package hash"""
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    rec = records.result_to_record(make_result(), mp4, pose, code_commit=records.CODE_COMMIT)
    rec.pop("code_sha256")
    rec.update(change)
    (tmp_path / "results").mkdir(exist_ok=True)
    (tmp_path / "results" / ("%s.json" % STEM)).write_text(json.dumps(rec), encoding="utf-8")
    return pose, mp4, tmp_path / "results"


# ---------------------------------------------------------------- the constants are what the repository says

def test_the_constants_name_the_commit_and_the_version_the_bulk_job_recorded():
    from mousereach.segmentation.v3.result import ALGORITHM_VERSION
    assert ALGORITHM_VERSION == VERSION and records.CODE_COMMIT.startswith("4e7a94a")


def test_the_package_is_the_one_of_that_commit():
    assert records.package_hash() == records.PACKAGE_SHA256


def _git(*args):
    return subprocess.run(["git", "-C", str(REPO)] + list(args), capture_output=True, check=True).stdout


def test_the_package_at_the_commit_hashes_to_the_pinned_value_so_it_is_unchanged_since():
    try:
        names = _git("ls-tree", "-r", "--name-only", records.CODE_COMMIT, "--", "src/mousereach/segmentation/v3").decode().split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the commit the records name is not in this clone")
    prefix = "src/mousereach/segmentation/v3/"
    items = [(n[len(prefix):], _git("show", "%s:%s" % (records.CODE_COMMIT, n))) for n in names if "__pycache__" not in n and not n.endswith(".pyc")]
    assert items and records.hash_files(items) == records.PACKAGE_SHA256
    assert records.hash_files(items) == records.package_hash()            # and the package in front of us is that same content


def test_line_endings_of_text_files_do_not_change_the_hash_but_a_changed_byte_does():
    a = [("x.py", b"a = 1\nb = 2\n"), ("m.pt", b"\x00\r\n\x01")]
    assert records.hash_files(a) == records.hash_files([("x.py", b"a = 1\r\nb = 2\r\n"), ("m.pt", b"\x00\r\n\x01")])
    assert records.hash_files(a) != records.hash_files([("x.py", b"a = 1\nb = 3\n"), ("m.pt", b"\x00\r\n\x01")])
    assert records.hash_files(a) != records.hash_files([("x.py", b"a = 1\nb = 2\n"), ("m.pt", b"\x00\n\x01")])      # binary files are taken as they are
    assert records.hash_files(a) != records.hash_files([("y.py", b"a = 1\nb = 2\n"), ("m.pt", b"\x00\r\n\x01")])    # and a file's name counts


# ---------------------------------------------------------------- which records count

def test_the_bulk_jobs_record_counts_while_the_package_is_unchanged(tmp_path):
    pose, mp4, results = _bulk_record(tmp_path)
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert why == "" and got is not None and len(got.boundaries) == 21


def test_the_same_record_is_ignored_once_the_segmenters_code_has_changed(tmp_path, monkeypatch):
    pose, mp4, results = _bulk_record(tmp_path)
    monkeypatch.setattr(records, "package_hash", lambda *a, **k: "0" * 64)       # someone edited a rule of the segmenter; the version string did not move
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert got is None and "changed since" in why


@pytest.mark.parametrize("change,words", [
    ({"code_commit": "5d548e8"}, "not by the code this tool declares"),            # another commit
    ({"code_commit": ""}, "does not say which code"),
    ({"code_commit": None}, "does not say which code"),
    ({"code_commit": "4e7a"}, "not by the code this tool declares"),               # too short to name a commit
    ({"code_sha256": "f" * 64}, "other code"),                                      # a hash that is not the package's
])
def test_a_record_of_other_or_unnamed_code_is_ignored(tmp_path, change, words):
    pose, mp4, results = _bulk_record(tmp_path, **change)
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert got is None and words in why


def test_a_record_the_worker_wrote_carries_the_hash_and_counts(tmp_path):
    pose, mp4 = write_pose(tmp_path), write_video(tmp_path)
    rec = records.result_to_record(make_result(), mp4, pose)
    assert rec["code_sha256"] == records.package_hash()
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / ("%s.json" % STEM)).write_text(json.dumps(rec), encoding="utf-8")
    assert records.lookup(tmp_path / "r", STEM, mp4, pose, VERSION)[1] == ""
    rec["version"] = "v58a"                                                         # the version string is checked as well
    (tmp_path / "r" / ("%s.json" % STEM)).write_text(json.dumps(rec), encoding="utf-8")
    assert records.lookup(tmp_path / "r", STEM, mp4, pose, VERSION)[0] is None


def test_size_and_time_of_the_files_are_still_checked(tmp_path):
    pose, mp4, results = _bulk_record(tmp_path)
    pose.write_bytes(pose.read_bytes() + b"x")
    got, why = records.lookup(results, STEM, mp4, pose, VERSION)
    assert got is None and "pose" in why


def test_the_step_computes_when_the_record_is_of_other_code(tmp_path, monkeypatch):
    pose, mp4, results = _bulk_record(tmp_path, code_commit="5d548e8")
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(results)})
    calls = []
    monkeypatch.setattr(engine, "compute", lambda *a, **k: calls.append(1) or make_result())
    out = batch.process_single(pose)
    assert out["success"] is True and calls == [1]
    assert json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))["segmenter_detail"]["source"] == "computed"


def test_the_step_uses_the_bulk_record_while_the_code_is_the_commits(tmp_path, monkeypatch):
    pose, mp4, results = _bulk_record(tmp_path)
    monkeypatch.setattr(engine, "settings", lambda: {"precomputed_results_dir": str(results)})
    monkeypatch.setattr(engine, "compute", lambda *a, **k: pytest.fail("a proven record was not used"))
    assert batch.process_single(pose)["success"] is True
    assert json.loads((tmp_path / ("%s_segments.json" % STEM)).read_text(encoding="utf-8"))["segmenter_detail"]["source"] == "precomputed"

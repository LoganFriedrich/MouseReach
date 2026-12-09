"""Finding one video's files asks the folder for that video's names only.

WHY: a cohort's filed videos sit in ONE flat folder, tens of thousands of
entries on a network share. Python reads a whole folder for every directory
listing and filters afterwards, so filing one video (one listing to find its
files and one more per file to find leftover temporary files) cost 13 whole-
folder reads, 48 to 90 seconds, to copy 95 MB that takes 1.5 seconds. The
listing is now a name-prefix request the file server filters itself
(pipeline/fsutil.py, entries_starting_with), and the exact name rule is applied
to what comes back. These tests hold that to three things:

  1. the same files come out as from the whole-folder listing, for every kind
     of name (side by side with the old implementations, copied below);
  2. filing ends in exactly the same state as before;
  3. filing never reads the whole destination folder (a counter on every way
     of listing a folder fails the test the moment it does).

Everything is built under tmp_path with invented ids; no real folder, no
database.
"""
import glob
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

import mousereach.archive.core as core
import mousereach.pipeline.fsutil as fsutil
from mousereach.config import Paths

WINDOWS_ONLY = pytest.mark.skipif(
    os.name != "nt", reason="the file server's name filter is a Windows call; "
                            "elsewhere the folder is listed whole, as before")


# ---------------------------------------------------------------------------
# The implementations this replaced, copied as they were (master d4d847a): the
# yardstick the new ones are compared with.
# ---------------------------------------------------------------------------

def old_files_of_video(directory, video_id, include_temp=False):
    out = []
    try:
        with os.scandir(directory) as entries:
            for e in entries:
                if (fsutil.is_file_of_video(e.name, video_id, include_temp)
                        and e.is_file()):
                    out.append(Path(e.path))
    except (FileNotFoundError, NotADirectoryError):
        return []
    return out


def old_remove_leftover_temps(path):
    path = Path(path)
    n = 0
    try:
        for p in path.parent.glob(glob.escape("." + path.name + ".") + "*.tmp"):
            if fsutil._unlink_temp(p):
                n += 1
    except OSError:
        pass
    return n


def old_get_associated_files(directory, video_id):
    files = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if (fsutil.is_file_of_video(entry.name, video_id)
                        and entry.is_file()):
                    files.append(Path(entry.path))
    except FileNotFoundError:
        return []
    return files


def _old_primitives(monkeypatch):
    """Put the old listing code back under the names filing calls."""
    monkeypatch.setattr(fsutil, "files_of_video", old_files_of_video)
    monkeypatch.setattr(
        fsutil, "remove_leftover_temps_for",
        lambda paths: sum(old_remove_leftover_temps(p) for p in paths))


# ---------------------------------------------------------------------------
# A generated folder: thousands of names, ordinary and awkward.
# ---------------------------------------------------------------------------

STEM = "20220101_AAA0101_P1"
SUFFIXES = (".mp4", "DLC_net_shuffle1.h5", "DLC_net_shuffle1.csv",
            "_features.json", "_segments.json", "_reaches.json")

# Ids that are special somewhere: brackets and other characters a glob pattern
# or a wildcard filter reads as syntax, spaces, non-ASCII, a short-name look-alike.
ODD_IDS = [
    "20220201_[A]_P1", "20220201_A[1]_P1", "20220201_A]_P1", "20220201_A[]_P1",
    "20220201_[!A]_P1", "20220201_A[a-z]_P1", "20220201_(A)_P1",
    "20220201_A#1_P1", "20220201_A%20_P1", "20220201_A'1_P1", "20220201_A&1_P1",
    "20220201_A 1_P1", "20220201_A$1_P1", "20220201_A!1_P1", "20220201_A+1_P1",
    "20220201_A=1_P1", "20220201_A,1_P1", "20220201_A;1_P1", "20220201_A@1_P1",
    "20220201_A^1_P1", "20220201_A`1_P1", "20220201_A{1}_P1", "20220201_A~1_P1",
    "20220201_A~2", "20220201_éA_P1", "20220201_A.B_P1", "A", "AA", "AAA",
    "2022", "20220201",
]
# Only where the file system allows them in a name (not on Windows).
WILDCARD_IDS = ["20220301_A*1_P1", "20220301_A?1_P1", "20220301_*_P1"]


def _touch(folder, name, data=b""):
    p = folder / name
    p.write_bytes(data)
    return p


def _build(folder):
    """Fill ``folder``; return every id worth asking about."""
    folder.mkdir(parents=True, exist_ok=True)
    ids = []
    # About 5,800 ordinary names: 8 days x 10 animals x 12 trays x 6 files.
    for day in range(1, 9):
        for animal in range(101, 111):
            for tray in range(1, 13):
                vid = f"2022010{day}_AAA{animal:04d}_P{tray}"
                ids.append(vid)
                for suf in SUFFIXES:
                    _touch(folder, vid + suf)
    # The same stem with more digits, an unfinished copy, a temporary file left
    # by a crashed write, files of an earlier generation, a folder of the name.
    for suffix in (".mp4.part", ".mp4.tmp", ".mp4.partial", ".mp4.PART",
                   "_features.json.bak", "DLC_net_shuffle1_old.h5",
                   "_segments.json.20211231", "0.mp4", "-1.mp4", "X.mp4"):
        _touch(folder, STEM + suffix)
    _touch(folder, STEM)                      # exactly the id, no extension
    (folder / (STEM + "_folder")).mkdir()
    (folder / (STEM + ".dir.mp4")).mkdir()
    for name in (f".{STEM}.mp4.k3j2h1.tmp", f".{STEM}_features.json.q9w8e7.old.tmp",
                 f".{STEM}_features.json.bak.zz.tmp", f".{STEM}_FEATURES.JSON.up.tmp",
                 f".{STEM}.mp4.keep", f".{STEM}.mp4..tmp", f".{STEM}.mp4.tmp"):
        _touch(folder, name)
    (folder / f".{STEM}.mp4.adir.tmp").mkdir()   # a folder named like a temp file
    # Odd ids: each with its own files and a neighbour that must not match.
    for vid in ODD_IDS + [w for w in WILDCARD_IDS if _can_name(folder, w)]:
        ids.append(vid)
        for suf in (".mp4", "_features.json", "DLC_x.h5", ".mp4.part", "0.mp4"):
            _touch(folder, vid + suf)
        _touch(folder, f".{vid}.mp4.ab12.tmp")
        _touch(folder, f".{vid}_features.json.cd34.tmp")
    # Case: a name in lower case is another name to the exact rule, the same
    # name to the file system.
    for n in ("20220102_bbb0202_p2.mp4", "20220102_bbb0202_p2_features.json"):
        _touch(folder, n)
    # A long name whose 8.3 short name ("ALONGF~1.MP4") is something else.
    _touch(folder, "ALongFileNameForShortNameTest.mp4")
    _touch(folder, "ALongFileNameForShortNameTest_features.json")
    return ids


def _can_name(folder, name):
    try:
        (folder / name).write_bytes(b"")
        (folder / name).unlink()
        return True
    except (OSError, ValueError):
        return False


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    folder = tmp_path_factory.mktemp("big") / "ASP01"
    ids = _build(folder)
    return folder, ids


def _questions(ids):
    """Ids to ask about: ordinary, awkward, absent, shared-prefix, case, short."""
    asked = list(ids[::37])                       # a spread of ordinary ones
    asked += [STEM, "20220101_AAA0101_P", "20220101_AAA0101_P12", "20220101_AAA01",
              "20220108_AAA0110_P12", "20220102_BBB0202_P2", "20220102_bbb0202_p2",
              "20220102_bbb0202_P2", "AVERYL~1", "ALONGF~1", "ALongFileName",
              "ALongFileNameForShortNameTest", "alongfilenameforshortnametest",
              "20990101_NOONE9999_P1", "zzzz", "20220101_AAA0101_P1.mp4",
              "20220101_AAA0101_P1.", "20220101_AAA0101_P1_", ".", "..", "x" * 300]
    asked += [v for v in ids if v in ODD_IDS or v in WILDCARD_IDS]
    # pieces of ids that are glob or wildcard syntax
    asked += ["[", "]", "[A]", "20220201_[", "20220201_A[", "20220201_A[1]",
              "20220201_[!A]", "20220201_A", "20220201_(", "20220201_A#",
              "20220301_A", "20220301_A*", "20220301_*", "20220301_A?",
              "20220101_AAA0101_P1*", "20220101_AAA0101_P1?", "<", ">", '"', "|",
              "20220101_AAA0101_P1\\", "20220101_AAA0101_P1/", "C:", "20220101:x"]
    return list(dict.fromkeys(asked))


def _names(paths):
    return sorted(str(p) for p in paths)


# ---------------------------------------------------------------------------
# 1. The same files come out as before.
# ---------------------------------------------------------------------------

def test_the_generated_folder_is_big_enough(big):
    folder, ids = big
    assert sum(1 for _ in os.scandir(folder)) > 5000


@pytest.mark.parametrize("include_temp", [False, True])
def test_files_of_video_returns_what_the_whole_listing_returned(big, include_temp):
    folder, ids = big
    asked = _questions(ids)
    assert len(asked) > 100
    nonempty = 0
    for vid in asked:
        old = old_files_of_video(folder, vid, include_temp)
        new = fsutil.files_of_video(folder, vid, include_temp)
        assert _names(new) == _names(old), (vid, include_temp)
        nonempty += bool(old)
    assert nonempty > 40          # the comparison is not between empty lists


def test_a_video_never_takes_the_files_of_one_whose_id_it_begins(big):
    folder, _ = big
    got = {p.name for p in fsutil.files_of_video(folder, "20220101_AAA0101_P1")}
    assert got == {STEM + s for s in SUFFIXES} | {
        STEM, STEM + "_features.json.bak", STEM + "DLC_net_shuffle1_old.h5",
        STEM + "_segments.json.20211231"}
    assert not any("_P10" in n or "_P11" in n or "_P12" in n for n in got)
    assert fsutil.files_of_video(folder, "20220101_AAA0101_P") == []


def test_the_name_rule_is_applied_to_what_the_server_returns(big):
    """The exact rule stays the one rule: a name the server lets through that
    the rule refuses (another case, a short-name look-alike) is not returned."""
    folder, _ = big
    assert fsutil.files_of_video(folder, "20220102_BBB0202_P2") == []
    assert fsutil.files_of_video(folder, "ALONGF~1") == []
    assert [p.name for p in fsutil.files_of_video(folder, "20220102_bbb0202_p2")] == [
        "20220102_bbb0202_p2.mp4", "20220102_bbb0202_p2_features.json"]


@WINDOWS_ONLY
def test_the_server_filter_never_drops_a_name_that_starts_with_the_prefix(big):
    """What entries_starting_with returns holds every name that starts with the
    prefix (more is allowed): the pre-filter may let extra names through, never
    hold one back."""
    folder, ids = big
    everything = [e.name for e in os.scandir(folder)]
    prefixes = _questions(ids) + ["", "2", "20220101", ".", ".2022", "A", "a", "al"]
    for prefix in prefixes:
        got = {e.name for e in fsutil.entries_starting_with(folder, prefix)}
        want = {n for n in everything if n.startswith(prefix)}
        assert want <= got, (prefix, sorted(want - got)[:5])


@WINDOWS_ONLY
def test_the_pattern_listing_is_not_a_whole_listing(big):
    folder, _ = big
    got = list(fsutil.entries_starting_with(folder, STEM))
    assert 0 < len(got) < 100, len(got)


def test_leftover_temps_selected_are_the_ones_the_glob_selected(big):
    folder, ids = big
    names = [f"{v}{s}" for v in (STEM, "20220101_AAA0101_P10", "20220201_[A]_P1",
                                 "20220201_A[1]_P1", "20220201_A#1_P1",
                                 "20220301_A*1_P1", "20990101_NOONE9999_P1",
                                 "20220102_bbb0202_p2", "20220102_BBB0202_P2")
             for s in (".mp4", "_features.json", "_segments.json", "")]
    names += ["20220101_AAA0101_P1_features.json.bak", "x"]
    nonempty = 0
    for name in names:
        prefix = fsutil._temp_prefix(Path(name))
        old = sorted(p.name for p in folder.glob(glob.escape(prefix) + "*.tmp"))
        new = sorted(fsutil.leftover_temp_names(folder, [prefix]))
        assert new == old, name
        nonempty += bool(old)
    assert nonempty >= 6
    # several names asked at once = the union of asking one at a time
    prefixes = [fsutil._temp_prefix(Path(n)) for n in names]
    union = set()
    for pre in prefixes:
        union |= {p.name for p in folder.glob(glob.escape(pre) + "*.tmp")}
    assert set(fsutil.leftover_temp_names(folder, prefixes)) == union


def _temp_files(folder):
    folder.mkdir(parents=True)
    for name in ("V.mp4", "V_features.json", "V_features.json.bak",
                 ".V.mp4.aaaa.tmp", ".V_features.json.bbbb.tmp",
                 ".V_features.json.cccc.old.tmp", ".V_features.json.bak.dddd.tmp",
                 ".V_FEATURES.JSON.eeee.tmp", ".V_reaches.json.ffff.tmp",
                 ".V.mp4.gggg.keep", ".V.mp4.tmp", ".W.mp4.hhhh.tmp",
                 ".a[1].json.iiii.tmp", ".a[1].json.jjjj.tmp", ".a1.json.kkkk.tmp",
                 ".a[].json.llll.tmp", ".a#.json.mmmm.tmp"):
        (folder / name).write_bytes(b"x")
    (folder / ".V.mp4.nnnn.tmp").mkdir()
    (folder / ".V.mp4.nnnn.tmp" / "inner").write_bytes(b"x")


@pytest.mark.parametrize("target", ["V.mp4", "V_features.json", "V_reaches.json",
                                    "a[1].json", "a[].json", "a#.json", "none.json"])
def test_remove_leftover_temps_leaves_the_same_folder_behind(tmp_path, target):
    a, b = tmp_path / "old", tmp_path / "new"
    _temp_files(a)
    _temp_files(b)
    n_old = old_remove_leftover_temps(a / target)
    n_new = fsutil.remove_leftover_temps(b / target)
    assert n_new == n_old
    assert sorted(os.listdir(b)) == sorted(os.listdir(a))


def test_remove_leftover_temps_for_several_files_is_one_call_per_file(tmp_path):
    a, b = tmp_path / "old", tmp_path / "new"
    _temp_files(a)
    _temp_files(b)
    targets = ["V.mp4", "V_features.json", "a[1].json"]
    n_old = sum(old_remove_leftover_temps(a / t) for t in targets)
    n_new = fsutil.remove_leftover_temps_for([b / t for t in targets])
    assert n_new == n_old
    assert sorted(os.listdir(b)) == sorted(os.listdir(a))
    # a file that is not being replaced keeps the temporary file of its writer
    assert ".V_reaches.json.ffff.tmp" in os.listdir(b)


def test_a_missing_folder_and_a_folder_that_is_a_file(tmp_path):
    gone = tmp_path / "gone"
    afile = tmp_path / "afile"
    afile.write_bytes(b"x")
    empty = tmp_path / "empty"
    empty.mkdir()
    for d in (gone, afile, empty, str(gone), str(empty)):
        assert fsutil.files_of_video(d, STEM) == old_files_of_video(d, STEM) == []
        assert fsutil.remove_leftover_temps(Path(d) / "x.json") == 0
    from mousereach.watcher import orchestrator as o
    for d in (gone, empty):
        assert o.BaseOrchestrator._get_associated_files(None, d, STEM) == []
    # A folder that is a file: what the old code raised, the new code raises.
    with pytest.raises(NotADirectoryError):
        old_get_associated_files(afile, STEM)
    with pytest.raises(NotADirectoryError):
        o.BaseOrchestrator._get_associated_files(None, afile, STEM)
    # ... and a missing folder raises FileNotFoundError where nothing caught it.
    with pytest.raises(FileNotFoundError):
        list(fsutil.entries_starting_with(gone, STEM))
    with pytest.raises(FileNotFoundError):
        o._reprocess_copy_set([gone], gone, STEM)


def test_the_empty_and_the_relative_folder(tmp_path, monkeypatch):
    (tmp_path / f"{STEM}.mp4").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    for d in (".", Path("."), ""):
        assert _names(fsutil.files_of_video(d, STEM)) == _names(old_files_of_video(d, STEM))
    assert [p.name for p in fsutil.files_of_video(".", STEM)] == [f"{STEM}.mp4"]


def test_a_path_of_over_260_characters(tmp_path):
    base = os.path.abspath(str(tmp_path))
    deep = base
    while len(deep) < 330:
        deep = os.path.join(deep, "a_folder_name_of_some_length")
    ext = "\\\\?\\" + deep if os.name == "nt" else deep
    try:
        os.makedirs(ext)
        for n in (f"{STEM}.mp4", f"{STEM}_features.json", f"{STEM}0.mp4",
                  f".{STEM}.mp4.zz.tmp"):
            with open(os.path.join(ext, n), "wb") as f:
                f.write(b"x")
    except OSError as e:
        pytest.skip(f"cannot make a long path here: {e}")
    assert len(deep) > 300
    old = old_files_of_video(deep, STEM)
    new = fsutil.files_of_video(deep, STEM)
    assert _names(new) == _names(old)
    # whichever way this machine handles long paths, both ways handle them alike
    old_t = sorted(p.name for p in Path(deep).glob(glob.escape("." + STEM + ".mp4.") + "*.tmp"))
    try:
        new_t = sorted(fsutil.leftover_temp_names(deep, ["." + STEM + ".mp4."]))
    except OSError:       # the folder cannot be opened by plain path here; the glob found nothing
        new_t = []
    assert new_t == old_t


@pytest.mark.parametrize("length", [225, 240, 250, 255, 258, 259, 262])
def test_a_folder_path_near_the_260_character_limit(tmp_path, length):
    """The folder's own path fits the limit but the path of the name request
    (folder + id + "*") may not: the files must still be found, not lost."""
    base = os.path.abspath(str(tmp_path))
    deep = base
    while len(deep) < length:
        room = length - len(deep) - 1                  # one separator
        deep = os.path.join(deep, "d" * min(room, 200))
    assert len(deep) == length
    ext = "\\\\?\\" + deep if os.name == "nt" else deep
    try:
        os.makedirs(ext)
        for n in (f"{STEM}.mp4", f"{STEM}_features.json", f"{STEM}0.mp4",
                  f".{STEM}.mp4.zz.tmp", "other.mp4"):
            with open(os.path.join(ext, n), "wb") as f:
                f.write(b"x")
    except OSError as e:
        pytest.skip(f"cannot make a path of {length} characters here: {e}")
    old = old_files_of_video(deep, STEM)
    new = fsutil.files_of_video(deep, STEM)
    assert _names(new) == _names(old)
    if length < 260:
        assert len(new) == 2, "a folder the old listing could read lost its files"
    old_t = sorted(p.name for p in Path(deep).glob(glob.escape("." + STEM + ".mp4.") + "*.tmp"))
    try:
        new_t = sorted(fsutil.leftover_temp_names(deep, ["." + STEM + ".mp4."]))
    except OSError:
        new_t = []
    assert new_t == old_t
    assert _names(fsutil.glob_in_folder(deep, f"{STEM}*.mp4")) == _names(Path(deep).glob(f"{STEM}*.mp4"))


def test_the_watcher_helpers_find_what_they_found(big):
    from mousereach.watcher import orchestrator as o
    folder, ids = big
    for vid in _questions(ids)[::2]:
        old = old_get_associated_files(folder, vid)
        new = o.BaseOrchestrator._get_associated_files(None, folder, vid)
        assert _names(new) == _names(old), vid
        expected = {str(f) for f in old if f.stem.startswith(vid)}
        # (the set also takes the video's own mp4 by name when none was listed)
        if not any(Path(f).name == f"{vid}.mp4" for f in expected) and (folder / f"{vid}.mp4").is_file():
            expected.add(str(folder / f"{vid}.mp4"))
        got = {str(f) for f in o._reprocess_copy_set([folder], folder, vid)}
        assert got == expected, vid


def test_glob_in_folder_returns_what_path_glob_returned(big):
    """The pattern searches the watcher makes in the posed and filed folders
    (<id>DLC*.h5 and the like) give the same paths as Path.glob."""
    folder, ids = big
    asked = _questions(ids)[::3]
    patterns = []
    for vid in asked:
        patterns += [f"{vid}DLC*.h5", f"{vid}*DLC*.h5", f"{vid}*", f"{vid}_*.json",
                     f"{vid}.mp4"]
    patterns += ["*DLC*.h5", "*", "*.tmp", "20220101_AAA0101_P1*", "20220101_*_P1.mp4",
                 "2022010[12]_AAA0101_P1.mp4", "20220101_AAA010?_P1.mp4",
                 "[[]A]*", "ALongFile*", "alongfile*", ".*", ".2022*"]
    def result(fn):
        try:
            return _names(fn())
        except (NotImplementedError, ValueError) as e:     # a pattern pathlib refuses
            return type(e).__name__

    nonempty = 0
    for pat in patterns:
        old = result(lambda: folder.glob(pat))
        new = result(lambda: fsutil.glob_in_folder(folder, pat))
        assert new == old, pat
        nonempty += bool(old)
    assert nonempty > 20


def test_glob_in_folder_on_a_missing_folder_or_a_file(tmp_path):
    afile = tmp_path / "afile"
    afile.write_bytes(b"x")
    for d in (tmp_path / "gone", afile):
        assert fsutil.glob_in_folder(d, f"{STEM}DLC*.h5") == list(d.glob(f"{STEM}DLC*.h5")) == []


# ---------------------------------------------------------------------------
# 2. Filing ends in the same state as before.
# ---------------------------------------------------------------------------

V = "20990101_ZZZ0101_P1"
NEIGHBOUR = "20990101_ZZZ0101_P10"
# The new generation is a different size from the old one: filing takes a file
# of the same size and time for the one already filed (archive.core._same_file).
NEW = "the newer generation"
FILES = (f"{V}.mp4", f"{V}DLC_resnet50_Testshuffle1_1.csv", f"{V}DLC_resnet50_Testshuffle1_1.h5",
         f"{V}_segments.json", f"{V}_reaches.json", f"{V}_pellet_outcomes.json",
         f"{V}_reach_assignment.json", f"{V}_kinematics.json", f"{V}_summary.json",
         f"{V}_processing_manifest.json", f"{V}_features.json", f"{V}_extra.json")


def _manifest(gen):
    return json.dumps({"gen": gen, "dlc_model": {"dlc_scorer": "DLC_x_Testshuffle1_1"},
                       "pipeline_versions": {"segmenter": gen}})


def _body(gen, name):
    return json.dumps({"gen": gen, "file": name})


def _scene(root, previous_generation, others=1500):
    """Processing with one video (and a neighbour whose id it begins), a filed
    folder with ``others`` unrelated files, optionally the video's earlier
    generation and a crash's temporary files."""
    proc, dest = root / "Processing", root / "Analyzed" / "ZZZ01"
    proc.mkdir(parents=True)
    dest.mkdir(parents=True)
    stamp = 1_700_000_000
    for n in FILES:
        text = _manifest(NEW) if n.endswith("_processing_manifest.json") else _body(NEW, n)
        (proc / n).write_text(text)
        os.utime(proc / n, (stamp, stamp))
    (proc / f"{NEIGHBOUR}.mp4").write_bytes(b"neighbour in processing")
    (proc / f"{NEIGHBOUR}_features.json").write_text("{}")
    (dest / f"{NEIGHBOUR}.mp4").write_bytes(b"neighbour filed")
    (dest / f"{NEIGHBOUR}_features.json").write_text("{}")
    for i in range(others):
        (dest / f"20980101_OTH{i:04d}_P1_features.json").write_text("{}")
    # leftovers of a crashed earlier filing, of changing and of other files
    for n in (f".{V}.mp4.crash1.tmp", f".{V}_features.json.crash2.old.tmp",
              f".{V}_reaches.json.crash3.tmp", f".{NEIGHBOUR}.mp4.crash4.tmp",
              f".{V}_unrelated.json.review.tmp"):
        (dest / n).write_bytes(b"left")
    if previous_generation:
        shutil.copy2(proc / f"{V}.mp4", dest / f"{V}.mp4")     # same video
        for n in FILES[1:]:
            text = _manifest("old") if n.endswith("_processing_manifest.json") else _body("old", n)
            (dest / n).write_text(text)
        (dest / f"{V}_causal_review.json").write_text("a person's review")
    for p in root.rglob("*"):         # one modified time for everything made here
        if p.is_file():
            os.utime(p, (stamp, stamp))
    return proc, dest


def _snapshot(root):
    snap = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            snap[rel] = "dir"
        else:
            mtime = None if "Archive" in rel else p.stat().st_mtime_ns
            snap[rel] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest(), mtime)
    return snap


def _run_filing(root, monkeypatch, previous_generation, old):
    class _NoIndex:
        def load(self): pass
        def remove_video(self, video_id): pass
        def save(self): pass

    with monkeypatch.context() as m:
        proc, dest = _scene(root, previous_generation)
        m.setattr(Paths, "ANALYZED_OUTPUT", root / "Analyzed")
        m.setattr(core, "get_archive_destination", lambda vid: dest)
        m.setattr(core.time, "sleep", lambda s: None)
        m.setattr(fsutil.time, "sleep", lambda s: None)
        import mousereach.index as index_pkg
        m.setattr(index_pkg, "PipelineIndex", _NoIndex)
        if old:
            _old_primitives(m)
        result = core.archive_video(V, dry_run=False, verbose=False,
                                    skip_ready_check=True, source_dir=proc)
    return result, _snapshot(root)


@pytest.mark.parametrize("previous_generation", [False, True],
                         ids=["first filing", "refiling"])
def test_filing_ends_in_the_same_state_as_before(tmp_path, monkeypatch, previous_generation):
    r_old, s_old = _run_filing(tmp_path / "old", monkeypatch, previous_generation, old=True)
    r_new, s_new = _run_filing(tmp_path / "new", monkeypatch, previous_generation, old=False)
    assert r_old["success"], r_old
    assert r_new["success"], r_new
    assert s_new == s_old
    assert sorted(r_new["files_moved"]) == sorted(r_old["files_moved"])
    assert {k: v for k, v in (r_new["superseded"] or {}).items() if k != "archive_root"} == {
        k: v for k, v in (r_old["superseded"] or {}).items() if k != "archive_root"}
    # what it did: the video is filed, the neighbour is untouched, the crash's
    # temporary files of the replaced names are gone, other writers' kept
    dest = tmp_path / "new" / "Analyzed" / "ZZZ01"
    proc = tmp_path / "new" / "Processing"
    assert not any(fsutil.is_file_of_video(p.name, V) for p in proc.iterdir())
    assert (proc / f"{NEIGHBOUR}.mp4").read_bytes() == b"neighbour in processing"
    assert (dest / f"{NEIGHBOUR}.mp4").read_bytes() == b"neighbour filed"
    assert (dest / f"{V}_features.json").read_text() == _body(NEW, f"{V}_features.json")
    left = sorted(p.name for p in dest.iterdir() if p.name.startswith("."))
    kept = [f".{NEIGHBOUR}.mp4.crash4.tmp", f".{V}_unrelated.json.review.tmp"]
    if previous_generation:
        # the video is the same file in both places, so it is not replaced and
        # its temporary file is not this filing's to remove
        kept.append(f".{V}.mp4.crash1.tmp")
    assert left == sorted(kept), left


# ---------------------------------------------------------------------------
# 3. Filing never reads the whole destination folder.
# ---------------------------------------------------------------------------

class _Counter:
    """Counts every way Python lists a folder, for one folder."""

    def __init__(self, folder):
        self.folder = self._key(folder)
        self.whole = []          # whole-folder listings of that folder
        self.by_prefix = []      # name-prefix listings of that folder

    @staticmethod
    def _key(p):
        return os.path.normcase(os.path.abspath(os.fspath(p)))

    def _note(self, how, p):
        try:
            hit = self._key(p) == self.folder
        except (TypeError, ValueError):
            return
        if hit:
            self.whole.append(how)

    def install(self, m):
        counter = self
        real_scandir, real_listdir, real_walk = os.scandir, os.listdir, os.walk
        real_glob, real_iterdir = glob.glob, Path.iterdir
        real_pglob, real_rglob = Path.glob, Path.rglob
        real_find = fsutil._find_by_prefix

        def scandir(path=".", *a, **k):
            counter._note("os.scandir", path)
            return real_scandir(path, *a, **k)

        def listdir(path=".", *a, **k):
            counter._note("os.listdir", path)
            return real_listdir(path, *a, **k)

        def walk(top, *a, **k):
            counter._note("os.walk", top)
            return real_walk(top, *a, **k)

        def gglob(pattern, *a, **k):
            counter._note("glob.glob", os.path.dirname(os.fspath(pattern)))
            return real_glob(pattern, *a, **k)

        def iterdir(self_):
            counter._note("Path.iterdir", self_)
            return real_iterdir(self_)

        def pglob(self_, pattern):
            counter._note("Path.glob", self_)
            return real_pglob(self_, pattern)

        def rglob(self_, pattern):
            counter._note("Path.rglob", self_)
            return real_rglob(self_, pattern)

        def find(directory, prefix):
            if counter._key(directory) == counter.folder:
                counter.by_prefix.append(prefix)
            return real_find(directory, prefix)

        m.setattr(os, "scandir", scandir)
        m.setattr(os, "listdir", listdir)
        m.setattr(os, "walk", walk)
        m.setattr(glob, "glob", gglob)
        m.setattr(Path, "iterdir", iterdir)
        m.setattr(Path, "glob", pglob)
        m.setattr(Path, "rglob", rglob)
        m.setattr(fsutil, "_find_by_prefix", find)


def _filing_counted(root, monkeypatch, previous_generation, old):
    class _NoIndex:
        def load(self): pass
        def remove_video(self, video_id): pass
        def save(self): pass

    with monkeypatch.context() as m:
        proc, dest = _scene(root, previous_generation, others=300)
        m.setattr(Paths, "ANALYZED_OUTPUT", root / "Analyzed")
        m.setattr(core, "get_archive_destination", lambda vid: dest)
        m.setattr(core.time, "sleep", lambda s: None)
        m.setattr(fsutil.time, "sleep", lambda s: None)
        import mousereach.index as index_pkg
        m.setattr(index_pkg, "PipelineIndex", _NoIndex)
        if old:
            _old_primitives(m)
        counter = _Counter(dest)
        counter.install(m)
        result = core.archive_video(V, dry_run=False, verbose=False,
                                    skip_ready_check=True, source_dir=proc)
    assert result["success"], result
    return counter


@WINDOWS_ONLY
@pytest.mark.parametrize("previous_generation", [False, True],
                         ids=["first filing", "refiling"])
def test_filing_does_not_list_the_whole_destination_folder(
        tmp_path, monkeypatch, previous_generation):
    c = _filing_counted(tmp_path, monkeypatch, previous_generation, old=False)
    assert c.whole == [], f"the filed folder was listed whole: {c.whole}"
    # Asked for this video's names only, once to find them and once for every
    # changing file's temporary files together; a re-filing asks once more, on
    # purpose, after the copies are made (the check that nothing changed).
    assert 1 <= len(c.by_prefix) <= (3 if previous_generation else 2), c.by_prefix
    assert all(p.startswith((V, "." + V)) for p in c.by_prefix), c.by_prefix


@WINDOWS_ONLY
def test_the_counter_does_catch_a_whole_folder_listing(tmp_path, monkeypatch):
    """The counter above is only worth something if it fails on the code this
    replaced: with the old listing in place, a first filing of this video's
    twelve files lists the folder once to find the video and once per file."""
    c = _filing_counted(tmp_path, monkeypatch, False, old=True)
    assert len(c.whole) >= 1 + len(FILES), c.whole


def test_a_listing_that_cannot_be_filtered_falls_back_to_the_whole_folder(
        tmp_path, monkeypatch):
    """Where the file server cannot filter (not Windows, a call that fails),
    the whole folder is listed and the exact rule applied: same files."""
    folder = tmp_path / "d"
    folder.mkdir()
    for n in (f"{STEM}.mp4", f"{STEM}_features.json", "20220101_AAA0101_P10.mp4"):
        (folder / n).write_bytes(b"x")
    monkeypatch.setattr(fsutil, "_find_by_prefix", lambda d, p: None)
    assert _names(fsutil.files_of_video(folder, STEM)) == _names(
        old_files_of_video(folder, STEM))
    assert len(fsutil.files_of_video(folder, STEM)) == 2

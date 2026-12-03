"""A review tool can be opened on one group of videos (--group NAME or a
shortcut --NAME), and an account with no MouseReach settings gets a message
instead of a TypeError.

The group filter only narrows which bundles are listed: it is decided from
the folder name, matched against whole labels (project code, folder levels,
cohort folder, code+cohort), so one project's code never matches inside a
longer one's and a bare cohort number matches nothing. Nothing in the queue
is moved or written.
"""
import argparse
from types import SimpleNamespace

import pytest

import mousereach.config as config
from mousereach.review import queue_groups as qg

# Invented layout: a grant folder holding two projects whose codes share a
# prefix, a project of its own, and legacy letter codes filed into it.
RULES = {
    "PRJA": {"folder": "Grant_A/PRJA", "cohort_folder": "{CODE}_{NN}"},
    "PRJAS": {"folder": "Grant_A/PRJAS", "cohort_folder": "{CODE}_{NN}"},
    "OLDP": {"folder": "OLDP", "cohort_folder": "{CODE}"},
    "Q": {"folder": "OLDP", "cohort_folder": "{CODE}"},
}

A1 = "20990101_PRJA0101_P1"
A4 = "20990102_PRJA0402_P2"
S1 = "20990101_PRJAS0101_F1"
O1 = "20990103_OLDP0407_E1"
BAD = "not_a_session_name"


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(config, "filing_rules", lambda: dict(RULES))


def test_groups_match_whole_labels_only():
    assert qg.in_group(A1, "PRJA") and qg.in_group(A1, "prja")
    assert not qg.in_group(S1, "PRJA")          # a longer code is another project
    assert qg.in_group(S1, "PRJAS") and not qg.in_group(A1, "PRJAS")
    assert qg.in_group(A1, "Grant_A") and qg.in_group(S1, "Grant_A")
    assert qg.in_group(A4, "PRJA_04") and not qg.in_group(A1, "PRJA_04")
    assert qg.in_group(A4, "PRJA04")
    assert qg.in_group(O1, "OLDP") and not qg.in_group(A1, "OLDP")
    assert not qg.in_group(A4, "04") and not qg.in_group(O1, "04")   # bare numbers name no group
    assert not qg.in_group(BAD, "PRJA")
    assert not qg.in_group(A1, "PRJ")           # never a part of a label
    assert qg.in_group(BAD, None)               # no group = no filter


def test_shortcuts_are_the_folder_levels_not_the_codes():
    assert qg.shortcut_groups() == ["Grant_A", "PRJA", "PRJAS", "OLDP"]


def test_no_readable_rules_means_no_shortcuts(monkeypatch):
    def broken():
        raise ValueError("settings unreadable")
    monkeypatch.setattr(config, "filing_rules", broken)
    assert qg.shortcut_groups() == []


def test_flags_set_the_group():
    p = argparse.ArgumentParser()
    p.add_argument("--cv", action="store_true")
    assert qg.add_group_arguments(p) == ["Grant_A", "PRJA", "PRJAS", "OLDP"]
    assert p.parse_args(["--PRJA"]).group == "PRJA"
    assert p.parse_args(["--group", "PRJA_04", "--cv"]).group == "PRJA_04"
    assert p.parse_args(["--project", "OLDP"]).group == "OLDP"
    assert p.parse_args([]).group is None
    with pytest.raises(SystemExit):
        p.parse_args(["--PRJA", "--OLDP"])


def _queue(tmp_path):
    q = tmp_path / "Review" / "q"
    for stem in (A1, A4, S1, O1, BAD):
        (q / stem).mkdir(parents=True)
    (q / "_hidden").mkdir()
    return q


def test_filter_lists_only_the_group_and_changes_nothing(tmp_path):
    q = _queue(tmp_path)
    before = sorted(p.name for p in q.iterdir())
    names = {b.name for b in qg.filter_bundles(list(q.iterdir()), "PRJA")}
    assert names == {A1, A4}
    assert qg.count_in_group(q, "Grant_A") == 3
    assert qg.count_in_group(q, "NOPE") == 0
    assert sorted(p.name for p in q.iterdir()) == before


def test_review_window_pool_stays_in_the_group(tmp_path):
    from mousereach.review.causal_review_widget import CausalReviewWidget
    q = _queue(tmp_path)
    w = SimpleNamespace(_worklist=None, _group="PRJA",
                        _review_pool_paths_unfiltered=lambda pd, root:
                        CausalReviewWidget._review_pool_paths_unfiltered(None, pd, root))
    pool = CausalReviewWidget._review_pool_paths(w, q, q.parent)
    assert {b.name for b in pool} == {A1, A4}
    # With a worklist the group narrows the worklist too.
    w._worklist = {A1: {1}, S1: {2}}
    pool = CausalReviewWidget._review_pool_paths(w, q, q.parent)
    assert [b.name for b in pool] == [A1]


def test_fixer_lists_only_the_group(tmp_path, monkeypatch):
    from mousereach.review.fix_segmentation_widget import FixSegmentationWidget
    monkeypatch.setattr("mousereach.watcher.work_priority.load_lab_policy",
                        lambda: (_ for _ in ()).throw(RuntimeError("no policy")))
    q = _queue(tmp_path)

    class _Label:
        t = ""

        def setText(self, t):
            self.t = t

    stub = SimpleNamespace(queue_dir=q, header=_Label(), status=_Label(), _queue=[],
                           _group="PRJAS", _load_bundle=lambda b: None,
                           _needs_reseg=lambda b, s: True,
                           _uncut_bundle=lambda b: True)
    FixSegmentationWidget._load_queue(stub)
    assert [b.name for b in stub._queue] == [S1]
    stub._group = "NOPE"
    FixSegmentationWidget._load_queue(stub)
    assert stub._queue == [] and "among NOPE videos" in stub.header.t


@pytest.fixture
def no_window(monkeypatch):
    """A guard that fails must stop before any window opens."""
    import napari

    def viewer(*a, **k):
        raise AssertionError("a window was opened")
    monkeypatch.setattr(napari, "Viewer", viewer)


def test_review_tool_without_settings_says_so(monkeypatch, capsys, no_window):
    import mousereach.review.staging as staging
    from mousereach.review import causal_review_widget as crw
    monkeypatch.setattr(staging, "DEFAULT_PENDING_DIR", None)
    assert crw.main([]) == 1
    out = capsys.readouterr().out
    assert "mousereach-setup" in out and "--pending-dir" in out


def test_fixer_without_settings_says_so(monkeypatch, capsys, no_window):
    from mousereach.review import fix_segmentation_widget as fsw
    monkeypatch.setattr(config.Paths, "DEEP_REVIEW", None, raising=False)
    assert fsw.main([]) == 1
    out = capsys.readouterr().out
    assert "mousereach-setup" in out and "--queue-dir" in out


def test_empty_group_says_so_in_both_tools(tmp_path, capsys, no_window):
    from mousereach.review import causal_review_widget as crw
    from mousereach.review import fix_segmentation_widget as fsw
    q = _queue(tmp_path)
    assert crw.main(["--pending-dir", str(q), "--group", "NOPE"]) == 1
    assert "no NOPE videos in this queue" in capsys.readouterr().out
    assert fsw.main(["--queue-dir", str(q), "--group", "NOPE"]) == 1
    assert "no NOPE videos in this queue" in capsys.readouterr().out

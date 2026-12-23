"""A held-back video (cuts set by hand, sent to re-segmentation for something
else, pellets open) is released only when a person chooses it, on the condition
of the review window's Clear button: every cut set or confirmed since it
arrived. Invented ids, scratch folders only."""
import json

import pytest

from mousereach.review import release_cli
from mousereach.review.release_cli import classify_queue, release_finished

pytestmark = pytest.mark.real_full_count     # only 21 cuts are a finished set

A, B, C = "20990101_ABC9901_P1", "20990101_ABC9902_P1", "20990101_ABC9903_P1"
FULL = list(range(100, 2200, 100))          # 21 cuts: a finished set


def _segments(cuts):
    return json.dumps(
        {"boundaries": cuts, "boundary_source": "human",
         "corrected_at": "2099-01-11T09:00:00",
         "boundary_calls": [{"frame": f, "action": "accepted"} for f in cuts]})


def _bundle(root, stem, reason="qc_needs_review", arrived="2099-01-10T09:00:00"):
    b = root / stem
    b.mkdir(parents=True)
    (b / f"{stem}_routing.json").write_text(json.dumps(
        {"routed_at": arrived, "routed_reason": reason}), encoding="utf-8")
    (b / f"{stem}_segments.json").write_text(_segments(FULL), encoding="utf-8")
    return b


def _marker(root, stem):
    return root / stem / f"{stem}_deep_review_cleared.json"


@pytest.fixture
def queue(tmp_path, monkeypatch):
    from mousereach.config import Paths
    q = tmp_path / "deep"
    monkeypatch.setattr(Paths, "DEEP_REVIEW", q, raising=False)
    _bundle(q, A)
    _bundle(q, B, reason="triage_failed")
    _bundle(q, C, arrived="2099-02-01T09:00:00")          # cuts older than its arrival
    return q


def test_the_plain_clear_never_releases_a_held_video_and_the_list_shows_why(queue, capsys):
    assert release_cli.main(["--clear"]) == 0
    out = capsys.readouterr().out
    assert "[qc_needs_review]" in out and "[triage_failed]" in out
    assert not _marker(queue, A).exists() and not _marker(queue, B).exists()


def test_a_named_held_video_is_released_and_only_it(queue, capsys):
    assert release_cli.main([A, "--clear"]) == 0
    out = capsys.readouterr().out
    assert "[qc_needs_review]" in out and "Released 1 of 1" in out
    doc = json.loads(_marker(queue, A).read_text(encoding="utf-8"))
    assert doc["type"] == "deep_review_cleared" and doc["routing_reason"] == "qc_needs_review"
    assert not _marker(queue, B).exists()


def test_held_option_releases_all_held_but_never_one_without_new_cuts(queue, capsys):
    assert release_cli.main(["--clear", "--held"]) == 0
    assert _marker(queue, A).exists() and _marker(queue, B).exists()
    assert not _marker(queue, C).exists()


def test_naming_a_video_not_cut_since_it_arrived_is_refused_with_the_reason(queue, capsys):
    assert release_cli.main([C, "20990101_ABC9999_P1", "--clear"]) == 1
    out = capsys.readouterr().out
    assert "[NOT RELEASED] %s: not re-segmented" % C in out
    assert "20990101_ABC9999_P1: it is not in the re-segmentation queue" in out
    assert not _marker(queue, C).exists()


def test_without_clear_naming_releases_nothing(queue):
    assert release_cli.main([A]) == 0
    assert not _marker(queue, A).exists()


def test_a_held_video_sent_back_for_another_reason_since_the_list_is_left(queue):
    cls = classify_queue(queue)
    (queue / A / f"{A}_routing.json").write_text(json.dumps(
        {"routed_at": "2099-01-10T09:00:00", "routed_reason": "another concern"}),
        encoding="utf-8")
    assert release_finished(queue, cls, held=[A]) == (0, [])
    assert not _marker(queue, A).exists()


def test_a_held_video_open_in_a_review_window_is_left(queue, monkeypatch):
    from mousereach.review import review_claims
    monkeypatch.setattr(review_claims, "holder", lambda bundle: "HOST/person-a")
    n, failures = release_finished(queue, held=[A])
    assert n == 0 and "open in a review window" in failures[0]
    assert not _marker(queue, A).exists()


def test_the_window_shows_reasons_ticks_nothing_and_releases_only_the_ticked(queue, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])          # noqa: F841
    from mousereach.review import queue_launcher_widget as q
    cls = classify_queue(queue)
    dlg = q.HeldReleaseDialog(cls["fixed_held"])
    assert dlg.chosen() == [] and "triage_failed" in dlg.list.item(1).text()
    dlg.tick_all()
    assert dlg.chosen() == [A, B]

    class PicksTheSecond(q.HeldReleaseDialog):
        def __init__(self, items, parent=None):
            super().__init__(items)          # the stand-in panel below is no QWidget

        def exec_(self):
            self.list.item(1).setCheckState(q.Qt.Checked)
            return q.QDialog.Accepted

    class Panel:
        _release_cls = cls

        def _refresh_counts(self):
            pass
    monkeypatch.setattr(q, "HeldReleaseDialog", PicksTheSecond)
    monkeypatch.setattr(q, "show_info", lambda *a: None)
    monkeypatch.setattr(q, "show_error", lambda *a: pytest.fail(str(a)))
    q.ReviewQueuesWidget._release_held_clicked(Panel())
    assert _marker(queue, B).exists() and not _marker(queue, A).exists()


def test_a_held_video_with_unfinished_cuts_is_released_by_no_route(queue, monkeypatch, capsys):
    """By name, by --held, and by the window button, also from a list made while
    its cuts still looked finished."""
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])          # noqa: F841
    from mousereach.review import queue_launcher_widget as q
    stale = classify_queue(queue)
    assert A in [s for s, _ in stale["fixed_held"]]
    (queue / A / f"{A}_segments.json").write_text(_segments(FULL[:5]), encoding="utf-8")
    assert A not in [s for s, _ in classify_queue(queue)["fixed_held"]]

    assert release_cli.main([A, "--clear"]) == 1
    assert "not a finished set" in capsys.readouterr().out
    assert not _marker(queue, A).exists()
    assert release_cli.main(["--clear", "--held"]) == 0
    assert not _marker(queue, A).exists() and _marker(queue, B).exists()

    class TicksAll(q.HeldReleaseDialog):
        def __init__(self, items, parent=None):
            super().__init__(items)

        def exec_(self):
            self.tick_all()
            return q.QDialog.Accepted

    class Panel:
        _release_cls = stale

        def _refresh_counts(self):
            pass
    monkeypatch.setattr(q, "HeldReleaseDialog", TicksAll)
    monkeypatch.setattr(q, "show_info", lambda *a: None)
    monkeypatch.setattr(q, "show_error", lambda *a: pytest.fail(str(a)))
    q.ReviewQueuesWidget._release_held_clicked(Panel())
    assert not _marker(queue, A).exists()

"""mousereach-save-from-table: the cuts of many videos from a table, saved
through the segmentation fixer's own save. Everything is under tmp_path, with
invented ids.
"""
import hashlib
from pathlib import Path

import pytest

import fixseg_support as fx
from mousereach.review import hand_cuts, review_claims
from mousereach.review import save_from_table as sft

A, B, C = "20990101_ABC9901_P1", "20990101_ABC9902_P1", "20990101_ABC9903_P1"
CUTS = [201 + i * 1800 for i in range(21)]
# The rule under test: only 21 boundaries are a full video (conftest.py).
pytestmark = pytest.mark.real_full_count


@pytest.fixture
def quiet(monkeypatch, tmp_path):
    from mousereach.config import Paths
    for name in ("ANALYZED_OUTPUT", "REVIEW_ROOT"):
        folder = tmp_path / ("empty_" + name.lower())
        folder.mkdir()
        monkeypatch.setattr(Paths, name, folder, raising=False)
    monkeypatch.setattr(hand_cuts, "datetime", fx.FrozenClock)
    monkeypatch.setenv("USERNAME", "person-a")
    monkeypatch.setenv("USER", "person-a")


def bundle(root, stem, **kw):
    kw.setdefault("human", False)
    return fx.make_bundle(root, stem=stem, **kw)


def queue(root):
    return Path(root) / "Review" / "deep_review"


def table(path, videos):
    rows = ["video,boundary,frame"]
    for stem, cuts in videos.items():
        rows += ["%s,%d,%d" % (stem, i, f) for i, f in enumerate(cuts, start=1)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    return path


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else "dir" for p in Path(root).rglob("*")}


def save(root, t, **kw):
    kw.setdefault("answered_by", "person-a")
    return sft.save_cuts_from_table(t, queue_dir=queue(root), **kw)


def test_a_table_save_is_the_windows_save(tmp_path, monkeypatch):
    moved = list(CUTS)
    moved[2] += 40
    window_root, table_root = tmp_path / "window", tmp_path / "table"

    _app, _viewer, panel = fx.build_panel(window_root, monkeypatch, human=False)
    for i in range(21):
        assert panel.boundaries[panel._gw_idx] == CUTS[i]
        panel._gw_confirm(moved[i] if moved[i] != CUTS[i] else None)
    panel._save()
    assert (queue(window_root) / A / ("%s_deep_review_cleared.json" % A)).exists()

    bundle(table_root, A)
    # The window's stand-in roots are the same kind of empty folders.
    from mousereach.config import Paths
    (table_root / "empty_review_root").mkdir(parents=True)
    (table_root / "empty_analyzed_output").mkdir(parents=True)
    monkeypatch.setattr(Paths, "REVIEW_ROOT", table_root / "empty_review_root")
    monkeypatch.setattr(Paths, "ANALYZED_OUTPUT", table_root / "empty_analyzed_output")
    [result] = save(table_root, table(tmp_path / "cuts.csv", {A: moved}))

    assert result.status == sft.SAVED, result.message
    assert "released" in result.message
    assert fx.tree_text(table_root) == fx.tree_text(window_root)


def test_dry_run_writes_nothing(tmp_path, quiet):
    bundle(tmp_path, A)
    t = table(tmp_path / "cuts.csv", {A: CUTS})
    before = hashes(tmp_path)
    [result] = save(tmp_path, t, dry_run=True)
    assert result.status == sft.WOULD_SAVE, result.message
    assert len(result.lines) == 20 and "releases it" in result.message
    assert hashes(tmp_path) == before
    assert "nothing was written" in sft.report([result], True)


@pytest.mark.parametrize("cuts, words", [
    (CUTS[:20], "This one has 20"),
    (CUTS + [37000], "This one has 22"),
    (CUTS[:5] + [CUTS[6], CUTS[5]] + CUTS[7:], "not in order"),
    (CUTS[:5] + [CUTS[4] + 2] + CUTS[6:], "almost on the same frame"),
    (CUTS[:20] + [37576], "outside the video"),
])
def test_one_bad_video_is_refused_and_the_others_go_in(tmp_path, quiet, cuts, words):
    bundle(tmp_path, A)
    bad = bundle(tmp_path, B)
    before = hashes(bad)
    got = save(tmp_path, table(tmp_path / "cuts.csv", {B: cuts, A: CUTS}))
    assert [(r.video, r.status) for r in got] == [(B, sft.REFUSED), (A, sft.SAVED)]
    assert words in got[0].message
    assert hashes(bad) == before


def test_a_persons_cuts_since_arrival_are_not_replaced(tmp_path, quiet):
    bundle(tmp_path, A, reason="qc_needs_review")    # saved, not released
    t = table(tmp_path / "cuts.csv", {A: CUTS})
    [first] = save(tmp_path, t)
    assert first.status == sft.SAVED and "not released" in first.message

    moved = [CUTS[0] + 20] + CUTS[1:]
    t2 = table(tmp_path / "again.csv", {A: moved})
    before = hashes(tmp_path)
    [other] = save(tmp_path, t2, answered_by="person-z", replace_own=True)
    assert other.refused and "not replaced" in other.message
    [plain] = save(tmp_path, t2)
    assert plain.refused and "--replace-own" in plain.message
    assert hashes(tmp_path) == before
    [mine] = save(tmp_path, t2, replace_own=True)
    assert mine.status == sft.SAVED, mine.message


def test_boundaries_another_person_answered_are_kept(tmp_path, quiet):
    bundle(tmp_path, A, human=True, calls_for=3)   # RECUT reason: calls are kept
    [r] = save(tmp_path, table(tmp_path / "cuts.csv", {A: [CUTS[0] + 20] + CUTS[1:]}))
    assert r.refused and "person-b" in r.message
    [ok] = save(tmp_path, table(tmp_path / "same.csv", {A: CUTS}))
    assert ok.status == sft.SAVED, ok.message


def test_refusals_for_queue_claim_and_filming_problem(tmp_path, quiet, monkeypatch):
    from mousereach.review import filming_problem
    b = bundle(tmp_path, A)
    c = bundle(tmp_path, C)
    (c / (C + filming_problem.PROPOSED_SUFFIX)).write_text(
        '{"kind": "started_late", "pellets": "2", "from_video": "x"}', encoding="utf-8")
    monkeypatch.setattr(review_claims, "claim", lambda bundle: Path(bundle) != b)
    got = save(tmp_path, table(tmp_path / "cuts.csv", {A: CUTS, B: CUTS, C: CUTS}))
    said = {r.video: r.message for r in got}
    assert all(r.refused for r in got)
    assert "review window" in said[A]
    assert "not in the re-segmentation queue" in said[B]
    assert "filming problem" in said[C]


def test_one_some_or_all_and_the_wide_table(tmp_path, quiet):
    for stem in (A, B, C):
        bundle(tmp_path, stem)
    wide = tmp_path / "wide.csv"
    head = "video;" + ";".join("frame%d" % i for i in range(1, 22))
    wide.write_text("\n".join([head] + [";".join([s + ".mp4"] + [str(f) for f in CUTS])
                                        for s in (A, B, C)]), encoding="utf-8")
    assert [r.video for r in save(tmp_path, wide, videos=[B])] == [B]
    assert [r.video for r in save(tmp_path, wide, videos=[A, C])] == [A, C]
    assert [r.video for r in save(tmp_path, wide, dry_run=True)] == [A, B, C]
    [unknown] = save(tmp_path, wide, videos=["20990101_ABC9909_P1"])
    assert unknown.refused and "not in the table" in unknown.message


def test_a_video_with_no_segments_file(tmp_path, quiet):
    import pandas as pd
    pytest.importorskip("tables")
    b = bundle(tmp_path, A, uncut=True)
    pd.DataFrame({("s", "p", "x"): [0.0] * 37576}).to_hdf(b / (A + "DLC_x.h5"), key="d")
    [r] = save(tmp_path, table(tmp_path / "cuts.csv", {A: CUTS}))
    assert r.status == sft.SAVED, r.message
    assert (b / (A + "_segments.json")).is_file()


def test_the_command(tmp_path, quiet, capsys):
    bundle(tmp_path, A)
    t = table(tmp_path / "cuts.csv", {A: CUTS})
    args = ["cuts", str(t), "--queue-dir", str(queue(tmp_path)), "--answered-by", "x"]
    assert sft.main(args + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "segment 20:" in out and out.isascii()
    with pytest.raises(SystemExit):
        sft.main(["cuts", str(t)])            # the label is never assumed
    for argv in (["--help"], ["cuts", "--help"]):
        with pytest.raises(SystemExit) as stop:
            sft.main(argv)
        assert stop.value.code == 0
    assert "video,boundary,frame" in capsys.readouterr().out


def test_the_window_action(tmp_path, quiet):
    from qtpy.QtWidgets import QApplication
    from mousereach.review.save_from_table_dialog import SaveFromTableDialog
    app = QApplication.instance() or QApplication([])
    bundle(tmp_path, A)
    bundle(tmp_path, B)
    t = table(tmp_path / "cuts.csv", {A: CUTS, B: CUTS[:20]})

    def cuts(path, by, **kw):
        return sft.save_cuts_from_table(path, by, queue_dir=queue(tmp_path), **kw)

    d = SaveFromTableDialog("t", cuts, "help", "replace")
    d.path.setText(str(t))
    d.by.setText("person-a")
    d.check()
    d._thread.join(30)
    app.processEvents()
    assert d.ticked() == [A] and d.save_button.isEnabled()
    d.save()
    d._thread.join(30)
    app.processEvents()
    assert "1 video(s) saved" in d.out.toPlainText()
    assert (queue(tmp_path) / A / (A + "_deep_review_cleared.json")).exists()


# ------------------------------------------------------------ triage answers

HEAD = "video,segment,outcome,reach_start,reach_end,notes\n"


@pytest.fixture
def triage(tmp_path, monkeypatch, quiet):
    """An invented video in a triage queue; lasting copies and index in temp."""
    from checker_answers_support import S, make_video
    from mousereach.review import causal_review_io as io
    records = tmp_path / "records"
    monkeypatch.setattr(io, "_default_index_dir", lambda: records)
    monkeypatch.setattr(io, "durable_review_dir", lambda: records / "reviews")
    monkeypatch.setattr(io, "datetime", fx.FrozenClock)
    return S, make_video(tmp_path / "triage" / S)


def answers(path, rows):
    path.write_text(HEAD + "".join(",".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
    return path


def save_t(root, t, **kw):
    kw.setdefault("answered_by", "person-a")
    return sft.save_triage_from_table(t, queue_dir=root / "triage", **kw)


def test_a_triage_table_save_is_the_windows_save(tmp_path, triage, monkeypatch):
    from checker_answers_support import make_video
    from mousereach.review import causal_review_io as io
    from mousereach.review import triage_answers as ta
    stem, bundle_dir = triage
    [r] = save_t(tmp_path, answers(tmp_path / "a.csv", [(stem, 2, "retrieved", 2000, 2015, "")]))
    assert r.status == sft.SAVED and not r.refused_segments, r.message

    other = tmp_path / "other"
    monkeypatch.setattr(io, "_default_index_dir", lambda: other)
    monkeypatch.setattr(io, "durable_review_dir", lambda: other / "reviews")
    person = make_video(tmp_path / "window" / stem)
    algo = ta.load_algo_files(person, stem)
    segs, _ = ta.build_segment_list(algo["segments"], algo["reaches"], algo["outcomes"],
                                    algo["assignments"])
    pick = dict(ta.reach_choices(segs[1], None).ordered[0])
    kind, _cands = ta.segment_triage(segs[1], None)
    record = ta.triage_record(segs[1], kind, outcome_text="retrieved", reach_pick=pick,
                              abnormal_ranges=[], notes="",
                              bounds={"start": pick["start"], "end": pick["end"]})
    records = ta.restore_saved_review(stem, [person], segs, algo["segments"]).records
    records[2] = record
    ta.write_review(stem, person, person, segs, records, segments_data=algo["segments"],
                    in_queue_bundle=True, reviewer="person-a")

    def review(folder):
        import json
        return json.loads((folder / (stem + "_causal_review.json")).read_text(encoding="utf-8"))
    assert review(bundle_dir) == review(person)


def test_triage_dry_run_refusals_and_replace_own(tmp_path, triage):
    stem, bundle_dir = triage
    t = answers(tmp_path / "a.csv", [(stem, 2, "retrieved", 2000, 2015, ""),
                                     (stem, 3, "untouched", "", "", ""),
                                     (stem, 4, "displaced_sa", 1, 2, ""),
                                     (B, 1, "untouched", "", "", ""),
                                     (C, "x", "untouched", "", "", "")])
    before = hashes(tmp_path)
    got = save_t(tmp_path, t, dry_run=True)
    assert [r.status for r in got] == [sft.WOULD_SAVE, sft.REFUSED, sft.REFUSED]
    assert got[0].refused_segments == 1 and len(got[0].lines) == 3
    assert "not in the triage queue" in got[1].message and "row 6" in got[2].message
    assert hashes(tmp_path) == before

    save_t(tmp_path, t, videos=[stem])
    again = answers(tmp_path / "b.csv", [(stem, 2, "displaced_sa", 2300, 2310, "")])
    before = hashes(tmp_path)
    for kw in ({}, {"answered_by": "person-z", "replace_own": True}):
        [r] = save_t(tmp_path, again, **kw)
        assert r.refused and "person" in r.lines[0]
    assert hashes(tmp_path) == before
    [r] = save_t(tmp_path, again, replace_own=True)
    assert r.status == sft.SAVED and not r.refused_segments, r.message


def test_the_triage_command(tmp_path, triage, capsys):
    stem, _ = triage
    t = answers(tmp_path / "a.csv", [(stem, 3, "untouched", "", "", "")])
    assert sft.main(["triage", str(t), "--queue-dir", str(tmp_path / "triage"),
                     "--answered-by", "x"]) == 0
    assert "1 video(s) saved" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        sft.main(["triage", "--help"])
    assert stop.value.code == 0
    assert "video,segment,outcome" in capsys.readouterr().out

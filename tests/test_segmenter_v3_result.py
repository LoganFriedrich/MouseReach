"""The result of the tray-chain segmenter (mousereach.segmentation.v3): its fields, the order of its boundaries, the flag for a tray that stopped early.

WHY: nothing calls the segmenter yet, and the day something does it reads these fields to cut a video. They are pinned here, from a table made up in the test (the
last table the chain writes, one row per pellet) -- no video, no pose file, no lab data. The table goes through the same classification the chain's own tables do.
"""
import csv
import dataclasses
from pathlib import Path

import pytest

from mousereach.segmentation.v3 import Boundary, Pellet, SegmentResult, config, result, run_env, runner

COLUMNS = ["video", "segment", "placed", "number_check", "read", "chain_cut_k", "chain_cut_k1", "chain_cut_k_check", "chain_cut_k1_check", "step_completed",
           "status_ii", "reason_ii", "number_from_step9"]
PITCH = 1850          # frames between two cuts of a full tray
FIRST = 140
NO_STRETCH = "no chain stretch carries the number %d"


@pytest.fixture(autouse=True)
def _forget_the_call():
    yield
    run_env.reset()
    runner.purge()


def _row(k, **kw):
    r = dict(video="v", segment=str(k), placed="True", number_check="agree", read=str(k), chain_cut_k=str(FIRST + PITCH * (k - 1)), chain_cut_k1=str(FIRST + PITCH * k),
             chain_cut_k_check="1_clean_pass", chain_cut_k1_check="1_clean_pass", step_completed="1", status_ii="", reason_ii="", number_from_step9="False")
    r.update({a: str(b) for a, b in kw.items()})
    return r


def _result(tmp_path, rows):
    """the SegmentResult of a made-up last table"""
    table = Path(tmp_path) / "per_segment.csv"
    with open(table, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    run_env.configure(tmp_path, Path(tmp_path) / "v.mp4", config.MODELS_DIR)
    return result.build(result.classified_rows(table), video_id="v", n_frames=40000)


def _full_tray():
    return [_row(k) for k in range(1, 21)]


def _short_tray(presented=16):
    rows = [_row(k) for k in range(1, presented + 1)]
    rows[-1]["chain_cut_k1_check"] = result.SHORT_TRAY_RULE
    for k in range(presented + 1, 21):
        rows.append(_row(k, placed="False", number_check="not run", read="", chain_cut_k="", chain_cut_k1="", chain_cut_k_check="", chain_cut_k1_check="",
                         step_completed="", reason_ii=NO_STRETCH % k))
    return rows


def test_the_fields_of_the_result_are_pinned():
    assert [f.name for f in dataclasses.fields(SegmentResult)] == [
        "boundaries", "closing_boundary", "fewer_presentations", "n_decided_pellets", "pellets", "version", "n_frames", "video_id", "seconds", "work_dir", "modules_loaded"]
    assert [f.name for f in dataclasses.fields(Boundary)] == ["index", "frame", "pellet", "decided", "reason", "rule"]
    assert [f.name for f in dataclasses.fields(Pellet)] == ["number", "decided", "start", "end", "reason", "rule_start", "rule_end", "proof", "step"]


def test_a_full_tray_gives_21_ordered_boundaries_and_the_closing_cut(tmp_path):
    res = _result(tmp_path, _full_tray())
    assert res.n_decided_pellets == 20 and not res.fewer_presentations
    assert [(b.index, b.frame) for b in res.boundaries] == [(j, FIRST + PITCH * j) for j in range(21)]
    assert [(b.index, b.frame) for b in res.boundaries] == sorted((b.index, b.frame) for b in res.boundaries)
    assert all(b.decided for b in res.boundaries)
    # boundary j starts the stretch of pellet j + 1; the last boundary only closes pellet 20
    assert [b.pellet for b in res.boundaries] == list(range(1, 21)) + [None]
    assert res.closing_boundary is res.boundaries[-1] and res.closing_boundary.index == 20
    assert [p.number for p in res.pellets] == list(range(1, 21)) and all(p.decided and p.proof == "read" for p in res.pellets)
    assert (res.video_id, res.n_frames, res.version) == ("v", 40000, result.ALGORITHM_VERSION)


def test_boundaries_are_ordered_by_index_then_frame_whatever_the_order_of_the_rows(tmp_path):
    rows = _full_tray()
    res = _result(tmp_path, list(reversed(rows)))
    assert [(b.index, b.frame) for b in res.boundaries] == [(j, FIRST + PITCH * j) for j in range(21)]
    assert [p.number for p in res.pellets] == list(range(1, 21))


def test_a_tray_that_stopped_after_16_presentations_is_flagged_and_closed_there(tmp_path):
    res = _result(tmp_path, _short_tray(16))
    assert res.fewer_presentations
    assert res.n_decided_pellets == 16
    assert [(b.index, b.frame) for b in res.boundaries] == [(j, FIRST + PITCH * j) for j in range(17)]
    assert res.closing_boundary is not None and res.closing_boundary.index == 16
    assert res.closing_boundary.rule == result.SHORT_TRAY_RULE
    assert [p.decided for p in res.pellets] == [True] * 16 + [False] * 4
    assert all(p.reason.startswith("left to a person:") and p.start is None for p in res.pellets[16:])


def test_the_flag_needs_the_closing_rule_and_every_later_pellet_without_a_stretch(tmp_path):
    # the same short table, but the last cut was placed by an ordinary rule: the tray is not said to have stopped early
    rows = _short_tray(16)
    rows[15]["chain_cut_k1_check"] = "1_clean_pass"
    res = _result(tmp_path, rows)
    assert not res.fewer_presentations and res.closing_boundary is None
    # a later pellet that has a stretch the chain could not decide (a hard last pellet) is not a tray that stopped
    rows = _short_tray(16)
    rows[17]["reason_ii"] = "area unfair"
    res = _result(tmp_path, rows)
    assert not res.fewer_presentations


def test_a_pellet_left_to_a_person_keeps_its_placed_cuts_marked_undecided(tmp_path):
    rows = _full_tray()
    # pellet 7: the number cannot be read, and its neighbours cannot name it because pellet 8 reads a different number
    rows[6].update(number_check="cannot read", read="")
    rows[7].update(number_check="disagree", read="9")
    res = _result(tmp_path, rows)
    assert res.n_decided_pellets < 20 and not res.fewer_presentations
    p7 = res.pellets[6]
    assert not p7.decided and p7.reason.startswith("left to a person:")
    assert [(b.index, b.frame) for b in res.boundaries] == sorted((b.index, b.frame) for b in res.boundaries)
    undecided = [b for b in res.boundaries if not b.decided]
    assert undecided and all(b.pellet is None and b.reason.startswith("left to a person:") for b in undecided)
    # pellet 20 is decided, so the tray is complete and its closing cut stands whatever happens to a pellet in the middle
    assert res.closing_boundary is not None and res.closing_boundary.index == 20

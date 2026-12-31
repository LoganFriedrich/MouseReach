"""tools/score_reach_detection.py: the pairing rule and the counts the reach detection is judged by.

WHY: a change to reach detection is accepted or refused on these counts (exact start, exact stop, missed, merged, events with no marked reach), so the rule that pairs a
detected event with a marked reach is checked here on made-up frames. Nothing is run on a pose file.
"""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "score_reach_detection.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("score_reach_detection", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_an_event_on_the_same_frames_is_paired_and_exact(tool):
    per, ev = tool.pair_one_video([[10, 20]], [[10, 20]])
    assert list(per["status"]) == ["paired"] and per["start_offset"][0] == 0 and per["stop_offset"][0] == 0
    assert list(ev["status"]) == ["paired"]


def test_offsets_are_the_event_minus_the_marked_reach(tool):
    per, _ = tool.pair_one_video([[10, 20]], [[8, 23]])
    assert per["start_offset"][0] == -2 and per["stop_offset"][0] == 3


def test_a_reach_no_event_shares_a_frame_with_is_missed_and_such_an_event_has_no_marked_reach(tool):
    per, ev = tool.pair_one_video([[10, 20], [100, 104]], [[10, 20], [50, 60]])
    assert list(per["status"]) == ["paired", "missed"]
    assert list(ev["status"]) == ["paired", "no marked reach"]


def test_two_reaches_inside_one_event_the_one_sharing_more_frames_is_paired_and_the_other_is_merged(tool):
    per, ev = tool.pair_one_video([[10, 14], [16, 30]], [[10, 30]])
    assert list(per["status"]) == ["merged", "paired"]
    assert list(ev["status"]) == ["paired"] and ev["marked_reaches_sharing_frames"][0] == 2


def test_two_events_on_one_reach_the_one_sharing_more_frames_is_paired_and_the_other_is_a_split_piece(tool):
    per, ev = tool.pair_one_video([[10, 30]], [[10, 14], [15, 30]])
    assert list(per["status"]) == ["paired"] and per["partner"][0] == 1 and per["events_sharing_frames"][0] == 2
    assert list(ev["status"]) == ["split piece", "paired"]


def test_equal_shared_frames_go_to_the_couple_with_the_smaller_offsets(tool):
    # both events share 5 frames with the reach; the second starts and stops on it
    per, _ = tool.pair_one_video([[10, 14]], [[6, 14], [10, 14]])
    assert per["partner"][0] == 1


def test_a_truth_row_whose_end_is_before_its_start_has_no_frames_and_counts_as_missed(tool):
    per, ev = tool.pair_one_video([[20, 10]], [[5, 25]])
    assert list(per["status"]) == ["missed"] and list(ev["status"]) == ["no marked reach"]


def test_no_events_and_no_reaches(tool):
    per, ev = tool.pair_one_video([], [[1, 5]])
    assert len(per["status"]) == 0 and list(ev["status"]) == ["no marked reach"]
    per, ev = tool.pair_one_video([[1, 5]], [])
    assert list(per["status"]) == ["missed"] and len(ev["status"]) == 0


def test_counts_of_the_marked_reaches_and_of_the_events(tool):
    person = [dict(status="paired", start_offset=0, stop_offset=0, small=1), dict(status="paired", start_offset=0, stop_offset=2, small=0),
              dict(status="paired", start_offset=-3, stop_offset=0, small=0), dict(status="missed", start_offset="", stop_offset="", small=1),
              dict(status="merged", start_offset="", stop_offset="", small=0)]
    events = [dict(status="paired", exhaustive=1)] * 3 + [dict(status="no marked reach", exhaustive=1), dict(status="no marked reach", exhaustive=0),
                                                         dict(status="split piece", exhaustive=1)]
    s = tool.summarise(person, events)
    assert s["all"] == dict(marked_reaches=5, paired=3, start_exact=2, stop_exact=2, both_exact=1, both_within_2=2, missed=1, merged=1)
    assert s["small"] == dict(marked_reaches=2, paired=1, start_exact=1, stop_exact=1, both_exact=1, both_within_2=1, missed=1, merged=0)
    assert s["events"] == dict(events=6, events_paired=3, events_split_piece=1, events_no_marked_reach=2, events_no_marked_reach_exhaustive_videos=1)


def test_options_given_on_the_command_line_become_keywords_of_the_detection(tool):
    assert tool.parse_options(["min_span=2", "threshold=0.4", "rescue_enabled=true", "model_path=None"]) == dict(min_span=2, threshold=0.4, rescue_enabled=True,
                                                                                                             model_path=None)
    with pytest.raises(SystemExit):
        tool.parse_options(["min_span"])


def test_two_finished_runs_are_laid_side_by_side_and_the_reaches_that_differ_are_listed(tool, tmp_path, capsys):
    cols_p = ["video", "start_frame", "end_frame", "small", "status", "event_first_frame", "event_last_frame", "start_offset", "stop_offset", "events_sharing_frames"]
    cols_e = ["video", "first_frame", "last_frame", "status", "exhaustive", "reach_start_frame", "reach_end_frame", "marked_reaches_sharing_frames"]
    truth = [("v", 10, 20, 0), ("v", 40, 42, 1)]

    def run(name, events):
        d = tmp_path / name
        d.mkdir()
        per, ev = tool.pair_one_video([[a, b] for _, a, b, _ in truth], events)
        P = [dict(video="v", start_frame=a, end_frame=b, small=sm, status=str(per["status"][i]),
                  start_offset=int(per["start_offset"][i]) if per["partner"][i] >= 0 else "", stop_offset=int(per["stop_offset"][i]) if per["partner"][i] >= 0 else "")
             for i, (_, a, b, sm) in enumerate(truth)]
        E = [dict(video="v", first_frame=a, last_frame=b, status=str(ev["status"][j]), exhaustive=1) for j, (a, b) in enumerate(events)]
        tool.write_csv(d / "person.csv", P, cols_p)
        tool.write_csv(d / "events.csv", E, cols_e)
        s = dict(label=name, code=dict(version="0.0.0"), options={}, videos=1)
        s.update(tool.summarise(P, E))
        (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
        return d

    a = run("before", [[10, 20]])
    b = run("after", [[10, 20], [40, 42]])
    out = tmp_path / "cmp"
    assert tool.main(["--compare", str(a), str(b), "--out", str(out)]) == 0
    text = (out / "side_by_side.txt").read_text()
    assert "MARKED REACHES WHOSE RESULT DIFFERS: 1" in text and "only in B 1" in text and "different" in text
    rows = tool.read_csv(out / "marked_reaches_that_differ.csv")
    assert len(rows) == 1 and rows[0]["A_status"] == "missed" and rows[0]["B_status"] == "paired" and rows[0]["small"] == "1"
    assert tool.main(["--compare", str(a), str(a)]) == 0
    assert "IDENTICAL" in capsys.readouterr().out

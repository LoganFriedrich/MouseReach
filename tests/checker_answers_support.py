"""Shared by the checker-answers tests: one invented video's files and an answers table in the checkers' own format.

The video has four pellets on cuts of the tray-chain segmenter:
    segment 1 (frames 100-1899)   sent to a person by the outcome step; reaches 200-210 and 400-412
    segment 2 (1900-3699)         sent to a person; reaches 2000-2015 and 2300-2310; the outcome step's interaction frame is 2010
    segment 3 (3700-5499)         sent to a person; one reach 3800-3811
    segment 4 (5500-7299)         outcome decided (displaced_sa) but no causal reach named: open for its reach; reaches 5600-5610 and 5700-5712
The answers table is written as the checkers' scoring script writes it (first stage: ``unanimous``; second stage: ``agreed``).
"""
import csv
import json
from pathlib import Path

S = "20200101_ABC9901_P1"
BOUNDS = [100, 1900, 3700, 5500, 7300]
REACHES = {1: [(1, 200, 210), (2, 400, 412)], 2: [(3, 2000, 2015), (4, 2300, 2310)], 3: [(5, 3800, 3811)], 4: [(6, 5600, 5610), (7, 5700, 5712)]}
STAGE1_COLUMNS = ["batch", "item", "pellet_id", "video", "kind", "seg_start", "seg_end", "group", "bench_held", "second_try", "queue_reason",
                  "truth_outcome", "truth_reach", "unanimous", "outcome", "reach", "reach_start", "reach_end", "W1", "W1_why", "W2", "W2_why",
                  "W3", "W3_why", "batch_passed", "answered"]
STAGE2_COLUMNS = ["batch", "item", "pellet_id", "video", "kind", "seg_start", "seg_end", "group", "bench_held", "stage1_batch", "stage1_item",
                  "truth_outcome", "truth_reach", "agreed", "outcome", "reach", "reach_start", "reach_end", "S1", "S1_why", "S2", "S2_why",
                  "right", "batch_passed", "answered"]


def make_video(folder, stem=S, segmenter=None):
    """write the video's four machine files into ``folder`` (made when missing); returns the folder"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seg = {"overall_confidence": 1.0, "boundaries": BOUNDS, "segmenter_version": "3.0.0", "segmenter_algorithm": "tray_chain_v57a"}
    if segmenter is not None:
        seg = dict({"overall_confidence": 1.0, "boundaries": BOUNDS}, **segmenter)
    (folder / ("%s_segments.json" % stem)).write_text(json.dumps(seg), encoding="utf-8")
    (folder / ("%s_reaches.json" % stem)).write_text(json.dumps({"video_name": stem, "total_frames": 7400, "n_segments": 4, "segments": [
        {"segment_num": n, "start_frame": BOUNDS[n - 1], "end_frame": BOUNDS[n], "ruler_pixels": 34.0, "n_reaches": len(REACHES[n]),
         "reaches": [{"reach_id": rid, "reach_num": k + 1, "start_frame": a, "end_frame": b, "apex_frame": (a + b) // 2, "duration_frames": b - a + 1}
                     for k, (rid, a, b) in enumerate(REACHES[n])]} for n in (1, 2, 3, 4)]}), encoding="utf-8")
    flagged = {"outcome": "triaged", "outcome_known_frame": None, "interaction_frame": None, "stage": "stage_99_residual_triage",
               "flagged_for_review": True, "flag_reason": "fell_through_all_committing_stages"}
    (folder / ("%s_pellet_outcomes.json" % stem)).write_text(json.dumps({"video_id": stem, "detector": "v6_cascade", "detector_version": "6.1.0", "segments": [
        dict(flagged, segment_num=1), dict(flagged, segment_num=2, interaction_frame=2010), dict(flagged, segment_num=3),
        {"segment_num": 4, "outcome": "displaced_sa", "outcome_known_frame": 5800, "interaction_frame": 5605, "stage": "stage_7", "flagged_for_review": False}]},
        indent=2), encoding="utf-8")
    reaches = []
    for n in (1, 2, 3, 4):
        for rid, a, b in REACHES[n]:
            reaches.append({"reach_id": rid, "segment_num": n, "start_frame": a, "end_frame": b, "label": "triaged", "is_causal": False,
                            "segment_outcome": "triaged" if n < 4 else "displaced_sa", "segment_ifr": 2010 if n == 2 else None,
                            "triage_reason": "both_uncertain"})
    (folder / ("%s_reach_assignments.json" % stem)).write_text(json.dumps({"video_id": stem, "detector": "assignment_v2", "version": "2.1.0",
                                                                           "n_reaches": len(reaches), "reaches": reaches}, indent=2), encoding="utf-8")
    return folder


def answer(segment, outcome, reach=None, video=S, batch="b00006", item=None, kind="case", passed=True, agreed=True, answered=None, bench=False,
           seg_start=None, seg_end=None, label=None):
    """one row of the table for ``segment`` (1-4): ``reach`` = (first, last frame) of the named reach, None for untouched or no answer"""
    sf = BOUNDS[segment - 1] if seg_start is None else seg_start
    ef = BOUNDS[segment] if seg_end is None else seg_end
    answered = (kind == "case" and passed and agreed) if answered is None else answered
    return {"batch": batch, "item": item or "C%02d" % segment, "pellet_id": "%s|%d" % (video, sf), "video": video, "kind": kind, "seg_start": sf,
            "seg_end": ef, "group": "sets_used", "bench_held": bench, "outcome": outcome if agreed else "",
            "reach": (label or ("R1" if reach else "none")) if agreed else "", "reach_start": reach[0] if (reach and agreed) else "",
            "reach_end": reach[1] if (reach and agreed) else "", "batch_passed": passed, "answered": answered, "_agreed": agreed}


def write_table(path, rows, stage=1):
    """the rows as an answers table of the first (three checkers) or second (two stronger checkers) stage; returns the path"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = STAGE1_COLUMNS if stage == 1 else STAGE2_COLUMNS
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, **{"unanimous" if stage == 1 else "agreed": r["_agreed"]}))
    return path


def marker_for(table, stem=S, starts_at="added steps", requested_at="2026-12-21T10:00:00.000001"):
    """the run marker a take-back would write for ``stem`` from this answers table (as a record)"""
    from mousereach.checker_answers import answers
    loaded = answers.load(table)
    return {"starts_at": starts_at, "answers_files": [{"path": f["path"], "sha256": f["sha256"]} for f in loaded["files"]],
            "answers": answers.marker_rows(loaded["by_video"].get(stem, [])), "requested_by": "tester", "requested_at": requested_at}


def docs(folder, stem=S):
    folder = Path(folder)
    return (json.loads((folder / ("%s_pellet_outcomes.json" % stem)).read_text(encoding="utf-8")),
            json.loads((folder / ("%s_reach_assignments.json" % stem)).read_text(encoding="utf-8")))


def segment(folder, n, stem=S):
    return [s for s in docs(folder, stem)[0]["segments"] if s["segment_num"] == n][0]


def labels(folder, n, stem=S):
    return [(r["start_frame"], r["label"], r["is_causal"]) for r in docs(folder, stem)[1]["reaches"] if r["segment_num"] == n]

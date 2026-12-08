"""seg_report (two outcomes per step): flow figure with exactly two bands at every step of the chain, per SEGMENT, and the
distance figure for the segments it segmented. A separate file from seg_report_segments.py (other builders extend that one).

Input (read only): <folder>\\per_segment_<v>.csv, one row per person's segment k = 1..20 of each trusted video.

Mapping of the table's fields (the old status_i / status_ii are NOT used):
- step that placed the segment = step_completed (v5a and later) or completed_by_step (v3b); the chain order is 1 (border seen crossing),
  3 (landing), 5 (right-corner flicker), 6 (shorter landing jump), 7 (single passage); only steps present in the table are drawn.
- PROVEN BY THE NUMBER READ: number_check 'agree' (number read = count from the start) or 'read (count unknown)' (the number read names it).
- PROVEN BY THE NEIGHBOURING NUMBERS: placed, number_check 'cannot read', and the nearest number-proven segments before (p) and after (q)
  read N_p and N_q with every segment between them placed, none of them reading a different number ('disagree'), and N_q - N_p = q - p;
  its number is N_p + (s - p). Only when its length (chain cut k+1 - chain cut k) lies within the 1st-99th percentile of the lengths of
  that version's 'agree' segments. Segment 1 or 20 has no anchor on one side and is held back. Length never places or moves a cut.
- Everything else (not placed, number reads differently, unreadable and not proven by neighbours) is not segmented and flows on;
  after the last step it goes to a person.
- Last column, segmented segments only: on the person's pellet = the number equals the person's segment number (for read segments this is
  the table's on_person_pellet_ii; checked); for inferred ones also more than half of the chain stretch inside the person's segment.
  Segments in the two videos whose stored cuts are a pellet off (picture agrees with the chain) are their own band.

Arguments (read from sys.argv by the runner): --out <folder> --versions v3b v5a v6a v7b v8a [--draw v8a] [--tag v3b_to_v8a]
(--draw limits which versions' own figures are written; --tag names the combined outputs, so no earlier version's file is overwritten.
A step N >= 7 needs no code change: its check is named '<N>_...' and STEP_NAME falls back to 'step N'.)
"""
from .. import run_env
import argparse
import collections
import csv
import datetime
import re
import sys
from pathlib import Path

import numpy as np
from ..apparatus import N_PELLETS

STEPS_DIR = run_env.steps_dir()
STEP_NAME = {1: "border seen crossing", 3: "landing past the middle", 5: "right-corner flicker", 6: "shorter landing jump",
             7: "single passage", 8: "slide from parked", 10: "one jump in bracket", 11: "last edge from picture", 14: "first edge from picture", 15: "learned rule", 17: "wall in the picture", 18: "numbers placed by the walls", 20: "border reaches the middle", 21: "same, wall tested itself", 22: "first/last wall passage", 23: "first passage, test from lattice", 24: "last cut by counting", 25: "learned wall rule", 26: "last cut where the lattice stops", 27: "last wall on its own", 29: "several areas by count", 31: "steps 17-21 on step-13 windows", 32: "first wall from its entry", 33: "resting tray cut at the pass", 34: "last frame, area 20 in front", 35: "several areas by count", 36: "fast areas by the tray's shift", 37: "half-offset reading on the middle", 40: "last cut, tray end by count"}
CHECK_STEP = {"5_landed_nearest_middle": 3, "6_landed_by_number": 6}      # step 5 places no cut: it makes a stretch clean
PROVEN = ("agree", "read (count unknown)")
SAME = "on the person's pellet"
PERSON = "to a person"


def step_of_check(c):
    """step a cut's check belongs to: checks of steps 1-6 by CHECK_STEP (the older checks are numbered by their own order, not by step); a check named
    '<N>_...' or '<N>b_...' with N >= 7 belongs to step N (7_passage_in_bracket, 8_slide_from_parked, ...)"""
    if c in CHECK_STEP:
        return CHECK_STEP[c]
    if c.startswith("F14_"):
        return 14
    m = re.match(r"(\d+)", c)
    return int(m.group(1)) if m and int(m.group(1)) >= 7 else 1


# Project's answer (short areas): an area proven by counting real crossings counts even when its length is below the usual range. For the versions listed here the length test
# of the neighbour proof is skipped when BOTH cuts bounding the segment are seen single passages of the border (the checks below); every other version is classified as before.
COUNT_OVERRIDES_VERSIONS = set()
TAIL_COUNT_VERSIONS = set()          # versions classified with the tray-end count for segment 20 (see classify)
HEAD_COUNT_VERSIONS = set()          # versions classified with the tray-start count for segment 1 (see classify)
PASSAGE_CHECKS = ("1_clean_pass", "3_hesitating_pass", "7_passage_in_bracket", "7b_passage_in_bracket", "16_passage_after_parked_right", "17_pixel_wall_passage",
                  "18_lattice_number_passage", "20_border_reaches_middle", "21_border_reaches_middle_wall_test", "29_several_areas_by_count", "31_step18_on_step13_window",
                  "31_step20_on_step13_window", "33_")


def is_passage_check(c):
    return any(c == x or (x.endswith("_") and c.startswith(x)) for x in PASSAGE_CHECKS)


def load(version):
    rows = list(csv.DictReader(open(STEPS_DIR / ("per_segment_%s.csv" % version), encoding="utf-8")))
    col = "step_completed" if "step_completed" in rows[0] else "completed_by_step"
    for r in rows:
        r["_step"] = int(r[col]) if r[col] else None
        r["_seg"] = int(r["segment"])
        r["_version"] = version
    return rows, col


def usual_length_range(rows, lens):
    """the 1st and 99th percentile of the lengths of the stretches the stored reading read; for a chain version with a frozen range (run_env.frozen_ranges, a statistic of the
    corpus the chain was built on) that range instead, so that a result does not depend on which videos are run together"""
    frozen = run_env.frozen_ranges().get(rows[0].get("_version") if rows else None)
    if frozen is None:
        return np.percentile(lens, [1, 99])
    return np.array(frozen, float)


def classify(rows):
    """sets r['_N'] (number proven), r['_how'] ('read' | 'neighbours' | None), r['_why_not']; returns stats and the length range"""
    # the usual length range comes from the segments the stored reading read; a table with the column number_from_step9 (v9a) leaves the step-9 reads out of it,
    # so that a new reading cannot widen the range by which the neighbouring numbers prove an unreadable segment
    lens = [int(r["chain_cut_k1"]) - int(r["chain_cut_k"]) for r in rows if r["number_check"] == "agree" and r["chain_cut_k"] and r["chain_cut_k1"]
            and r.get("number_from_step9") != "True"]
    lo, hi = usual_length_range(rows, lens)
    stats = collections.Counter()
    byv = collections.defaultdict(dict)
    for r in rows:
        byv[r["video"]][r["_seg"]] = r
        r["_N"], r["_how"], r["_why_not"] = None, None, ""
        if r["placed"] == "True" and r["number_check"] in PROVEN:
            if r.get("status_ii") == "to a person" and "not consecutive" in (r.get("reason_ii") or ""):
                # v54a: assess found the number this stretch reads and the one of the stretch next to it (sharing a cut) not consecutive: the read disagrees with its place in the count,
                # so the stretch is not named by it and goes to a person (classify used to decide on 'placed' and 'number_check' alone)
                r["_why_not"] = "named numbers are not consecutive"
                continue
            r["_N"], r["_how"] = int(r["read"]), "read"
    for v, segs in byv.items():
        for s, r in segs.items():
            if not (r["placed"] == "True" and r["number_check"] == "cannot read"):
                if r["placed"] != "True":
                    r["_why_not"] = "not placed"
                elif r["number_check"] == "disagree":
                    r["_why_not"] = "number reads differently"
                continue
            stats["unreadable candidates"] += 1
            p = next((k for k in range(s - 1, 0, -1) if segs[k]["_how"] == "read"), None)
            q = next((k for k in range(s + 1, N_PELLETS + 1) if segs[k]["_how"] == "read"), None)
            if p is None or q is None:
                r["_why_not"] = "unreadable, no number-proven neighbour on one side"
                stats["held back: no anchor on one side"] += 1
                stats["  of which segment 1 or 20" if s in (1, N_PELLETS) else "  of which segments 2-19 (no readable segment on that side)"] += 1
                continue
            between = [segs[k] for k in range(p + 1, q)]
            if any(b["placed"] != "True" for b in between):
                r["_why_not"] = "unreadable, a segment between the anchors is not placed"
                stats["held back: a gap between the anchors"] += 1
                continue
            if any(b["number_check"] == "disagree" or b["_why_not"] == "named numbers are not consecutive" for b in between):
                r["_why_not"] = "unreadable, a segment between the anchors reads differently"
                stats["held back: a different number between the anchors"] += 1
                continue
            if segs[q]["_N"] - segs[p]["_N"] != q - p:
                r["_why_not"] = "unreadable, the anchors' numbers do not leave one number for it"
                stats["held back: anchors inconsistent"] += 1
                continue
            L = int(r["chain_cut_k1"]) - int(r["chain_cut_k"])
            counted = (r.get("_version") in COUNT_OVERRIDES_VERSIONS and is_passage_check(r.get("chain_cut_k_check", ""))
                       and is_passage_check(r.get("chain_cut_k1_check", "")))
            if not (lo <= L <= hi) and not counted:
                r["_why_not"] = "unreadable, proven by neighbours but length %d outside %.0f-%.0f" % (L, lo, hi)
                stats["held back: length outside the range"] += 1
                continue
            r["_infer"] = segs[p]["_N"] + (s - p)
            stats["proven by the neighbouring numbers"] += 1
        for s, r in segs.items():
            if r.get("_infer") is not None:
                r["_N"], r["_how"] = r["_infer"], "neighbours"
        # tray-end count (versions in TAIL_COUNT_VERSIONS): a tray has exactly 20 areas, so when segment 19 is proven 19 and segment 20 is placed (its last cut exists) and
        # cannot be read, segment 20 is area 20 by count - there is no 21st area for it to be
        r20, r19 = segs.get(N_PELLETS), segs.get(N_PELLETS - 1)
        if (r20 is not None and r19 is not None and r20.get("_version") in TAIL_COUNT_VERSIONS and r20["_how"] is None and r20["placed"] == "True"
                and r20["number_check"] == "cannot read" and r19["_how"] and r19["_N"] == N_PELLETS - 1):
            r20["_N"], r20["_how"], r20["_why_not"] = N_PELLETS, "neighbours", ""
            stats["proven by the tray-end count"] += 1
        # the mirror at the tray start: segment 1 is 1 when segment 2 is proven 2 and segment 1 is placed (its first cut exists) and cannot be read
        r1, r2 = segs.get(1), segs.get(2)
        if (r1 is not None and r2 is not None and r1.get("_version") in HEAD_COUNT_VERSIONS and r1["_how"] is None and r1["placed"] == "True"
                and r1["number_check"] == "cannot read" and r2["_how"] and r2["_N"] == 2):
            r1["_N"], r1["_how"], r1["_why_not"] = 1, "neighbours", ""
            stats["proven by the tray-start count"] += 1
    # last column
    mism = 0
    for r in rows:
        if r["_how"] is None:
            r["_end"] = PERSON
            if not r["_why_not"]:
                r["_why_not"] = "unreadable"
            continue
        r["_end"] = "unscored"      # v55a: the pellet verdict against a person is made afterwards by the scorer; nothing here reads a person's frame
    stats["read-proven segments whose pellet verdict differs from on_person_pellet_ii"] = mism
    return stats, (float(lo), float(hi)), len(lens)


# ---------------------------------------------------------------- drawing


# ---------------------------------------------------------------- distances


# ---------------------------------------------------------------- main



"""From the last table of the chain (steps/grid_backbone/per_segment_v55a.csv of the work folder) to the result of segment_video.

The table is classified by seg_report_steps.classify (with the frozen usual-length range of the chain version): which stretches are decided (the pellet number, the first and last cut,
how the number was proven) and which rows are left to a person. Nothing here reads a list of cuts.
"""
import csv
from dataclasses import dataclass, field
from typing import List, Optional

from . import runner
from .apparatus import N_PELLETS

ALGORITHM_VERSION = "v57a"      # the label of the frozen chain this package carries (the tool's own version number for it is set where it is switched on)
TABLE = "v55a"          # the table label of the last grid step (grid_v46.main('v55a', 'v51a')); the classification version of the frozen range is the one of v51a
FULL_TRAY = N_PELLETS   # pellet presentations of a full tray
SHORT_TRAY_RULE = "34b_last_frame_area_in_front"          # the step that closes a stretch at the end of the video because its area stays in front


@dataclass
class Boundary:
    index: int                  # j: boundary j starts the stretch of pellet j + 1 and closes the stretch of pellet j
    frame: int
    pellet: Optional[int]       # number of the pellet whose stretch this boundary starts; None when that stretch is not decided (or this boundary only closes one)
    decided: bool               # True: the boundary is the cut of a stretch the segmenter decided; False: a placed cut that is left to a person
    reason: str                 # why decided (how the pellet was proven) or why left to a person
    rule: str                   # the step (check) that placed the cut, e.g. '1_clean_pass'; '' when none


@dataclass
class Pellet:
    number: int                 # row k of the table = pellet number 1..20
    decided: bool
    start: Optional[int]
    end: Optional[int]
    reason: str
    rule_start: str
    rule_end: str
    proof: str = ""             # 'read' (the number read in its own stretch) or 'neighbours' (named by the proven numbers on both sides); '' when left to a person
    step: Optional[int] = None  # the step of the chain that completed the stretch


@dataclass
class SegmentResult:
    boundaries: List[Boundary]                      # ordered by (index, frame)
    closing_boundary: Optional[Boundary]            # the cut that closes the last decided pellet, when the tray is complete (pellet 20 decided) or stopped early (fewer_presentations); else None
    fewer_presentations: bool                       # fewer presentations than a full tray (the tray stopped early): the last decided pellet is below 20, its closing cut was placed by SHORT_TRAY_RULE, and every later pellet has no stretch at all
    n_decided_pellets: int
    pellets: List[Pellet]                           # one per table row, decided or left to a person
    version: str = ALGORITHM_VERSION
    n_frames: int = 0
    video_id: str = ""
    seconds: dict = field(default_factory=dict)     # seconds per sub-step (name -> s) and per group
    work_dir: Optional[str] = None                  # kept work folder, or None when it was removed
    modules_loaded: List[str] = field(default_factory=list)          # stage modules that ran in this call


def classified_rows(table_csv):
    """the table rows with the classification of seg_report_steps (decided pellet number _N, how it was proven _how, why not _why_not)"""
    runner.purge()
    try:
        from .stages import seg_report_steps as SR
        for s in (SR.TAIL_COUNT_VERSIONS, SR.HEAD_COUNT_VERSIONS, SR.COUNT_OVERRIDES_VERSIONS):
            s.update(("v51a", "v55a"))
        with open(table_csv, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["_step"] = int(r["step_completed"]) if r.get("step_completed") else None
            r["_seg"] = int(r["segment"])
            r["_version"] = "v55a"
        SR.classify(rows)
        return rows
    finally:
        runner.purge()


def stretches_of(rows):
    out = []
    for r in rows:
        if r["_how"]:
            out.append(dict(N=int(r["_N"]), a=int(r["chain_cut_k"]), b=int(r["chain_cut_k1"]), how=r["_how"], step=r["_step"], row=r["_seg"],
                            ca=r["chain_cut_k_check"][:24], cb=r["chain_cut_k1_check"][:24], ca_full=r["chain_cut_k_check"], cb_full=r["chain_cut_k1_check"]))
    return out


def _how_text(s):
    if s["how"] == "read":
        return "pellet %d proven by the tray number read in its stretch (step %s)" % (s["N"], s["step"])
    return "pellet %d named by the proven numbers of the stretches on both sides (step %s)" % (s["N"], s["step"])


def build(rows, video_id="", n_frames=0, seconds=None, work_dir=None):
    st = stretches_of(rows)
    by_start = {(s["N"] - 1, s["a"]): s for s in st}          # (boundary index, frame) -> stretch it starts
    by_end = {(s["N"], s["b"]): s for s in st}                # (boundary index, frame) -> stretch it closes
    decided_keys = sorted(set(by_start) | set(by_end))
    bl = []
    for (j, f) in decided_keys:
        s_in, s_out = by_start.get((j, f)), by_end.get((j, f))
        if s_in is not None:
            reason, rule, pel = _how_text(s_in), s_in["ca_full"], s_in["N"]
        else:
            reason, rule, pel = "closing cut of decided pellet %d; %s" % (s_out["N"], _how_text(s_out)), s_out["cb_full"], None
        bl.append(Boundary(index=j, frame=f, pellet=pel, decided=True, reason=reason, rule=rule))
    # placed cuts of the table that no decided stretch carries: left to a person, with the reason of the row
    rowof = {r["_seg"]: r for r in rows}
    seen = set(decided_keys)
    extra = {}
    for r in rows:
        k = r["_seg"]
        for j, key, chk in ((k - 1, "chain_cut_k", "chain_cut_k_check"), (k, "chain_cut_k1", "chain_cut_k1_check")):
            if r[key] != "" and (j, int(r[key])) not in seen:
                extra.setdefault((j, int(r[key])), []).append((k, r[chk]))
    for (j, f), srcs in sorted(extra.items()):
        why = ""
        for k in [j + 1, j]:
            r = rowof.get(k)
            if r is not None and not r["_how"]:
                why = (r.get("reason_ii") or r.get("_why_not") or "").strip()
                if why:
                    break
        rule = next((c for _k, c in sorted(srcs, key=lambda x: -x[0]) if c), "")
        bl.append(Boundary(index=j, frame=f, pellet=None, decided=False, reason="left to a person: " + (why or "the stretch is not decided"), rule=rule))
    bl.sort(key=lambda b: (b.index, b.frame))
    pel = []
    for r in sorted(rows, key=lambda r: r["_seg"]):
        k = r["_seg"]
        s = next((x for x in st if x["row"] == k), None)
        if s is not None:
            pel.append(Pellet(number=s["N"], decided=True, start=s["a"], end=s["b"], reason=_how_text(s), rule_start=s["ca_full"], rule_end=s["cb_full"], proof=s["how"], step=s["step"]))
        else:
            why = (r.get("reason_ii") or r.get("_why_not") or "").strip()
            pel.append(Pellet(number=k, decided=False, start=int(r["chain_cut_k"]) if r["chain_cut_k"] != "" else None, end=int(r["chain_cut_k1"]) if r["chain_cut_k1"] != "" else None,
                              reason="left to a person: " + (why or "not decided"), rule_start=r["chain_cut_k_check"], rule_end=r["chain_cut_k1_check"]))
    fewer = False
    if st:
        last = max(st, key=lambda s: s["N"])
        after = [r for r in rows if r["_seg"] > last["N"]]
        fewer = (last["N"] < FULL_TRAY and last["cb_full"].startswith(SHORT_TRAY_RULE)
                 and all(("no chain stretch carries the number" in (r.get("reason_ii") or "")) for r in after))
    closing = None
    if st and (fewer or max(s["N"] for s in st) == FULL_TRAY):
        n_last = max(s["N"] for s in st)
        closing = next((b for b in bl if b.decided and b.index == n_last), None)
    return SegmentResult(boundaries=bl, closing_boundary=closing, fewer_presentations=fewer, n_decided_pellets=len(st), pellets=pel,
                         n_frames=int(n_frames), video_id=video_id, seconds=seconds or {}, work_dir=work_dir)

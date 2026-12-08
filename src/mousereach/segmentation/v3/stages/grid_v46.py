"""grid backbone, round 3: additions on top of v45a, each its own version, acting only on segments the base version sent to a person (the base's decided rows are copied unchanged).
Same acceptance as grid_v45a (v41a did not read a different number; both bounding cuts exist - the base's own placed cut or the variant's first crossing that is SEEN -, monotone labels, grid position
inside the segment stays within 0.65 cell of area k, a fair presentation of area k inside, the number check agrees). Only the evidence that makes a crossing 'seen' differs:
  v46b  v46a with the second row's teeth counted
  v46c  v46b with the nearest detected wall up to 2.6 cells from the middle, walls on both sides
  v46a  walls detected elsewhere in the frame, through the per-video map: the nearest detected tooth may be up to 1.6 cells from the slit middle (instead of 0.35) when both bracketing samples are clear fits
        (seen) with at least 4 teeth in the run; the crossing frame is still interpolated from the tracked position
Writes per_segment_<label>.csv and gate_<label>.txt in grid_backbone. Arguments (read from sys.argv by the runner): v46a [base label, default v45a]
"""
import collections
import csv
import json
import sys

import numpy as np

from . import grid_g1 as G
from . import grid_run as GR
from . import grid_stage1 as G1
from . import seg_report_steps as SR
KNOWN_BAD = frozenset()

OUT = G.OUT
VARIANTS = {"v46a": dict(support_p=1.6, need_strict=True, min_teeth=4),
            "v46b": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True),                    # v46a, the second row's teeth in the run count towards the 4
            "v46d": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True),                   # v46b, and a crossing the walls near the middle cannot support is corroborated by Pellet / Pillar x
            "v48a": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, learned=True),   # v46d, and a unit the grid has no seen crossing for takes the learned crossing (grid_v48a)
            "v48b": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, learned=True),   # v46d, and a unit without a seen crossing takes the crossing of the pose + image-profile estimator
            "v49": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, learned_m=True),   # v46d, with the learned local reader's numbering: tracks without a decided vote named, non-monotone videos re-checked for a misread
            "v46c": dict(support_p=2.6, need_strict=True, min_teeth=4, count_low=True, both_sides=True),   # v46b, and the nearest wall may be up to 2.6 cells away when walls are detected on both sides
            # round 7 (grid_v50): the same acceptance as v45a (v50a, from v41a) and v46d (v50, from v50a), with the tracker's rest_step, the re-voted offsets (_numbers_v50), the edge / jitter /
            # armed-per-track / first-passage-against-fair-presentation rules (checks) and the pose and rest vetoes (pose_veto)
            "v50a": dict(rest_step=0.15, checks=True, pose_veto=True),
            "v50": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, rest_step=0.15, checks=True, pose_veto=True),
            "v51a": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, rest_step=0.15, checks=True, pose_veto=True, learned=True),   # v50 + the learned end cuts (grid_end_cuts)
            "v50b": dict(support_p=1.6, need_strict=True, min_teeth=4, count_low=True, pellet=True, rest_step=0.15, checks=True, pose_veto=True, learned_m=True)}
SR.STEP_NAME[51] = "learned end cut (image)"
VARIANTS["v55a"] = dict(VARIANTS["v51a"])      # v57a: the v55a withdrawal rule (a decided stretch holding a fair presentation of ANOTHER area was sent back to a person) is removed: this pass only offers the rows v51a left undecided
INNER = 10
WITHDRAWN = []
CHECKED = []
LEARNED = {}
LEARNED_M = {}
CHANGES = []
REFUSED_SEGS = []
MAXDEV = 0.65


class PelletSupport:
    """Pellet / Pillar x as independent evidence at a crossing the walls near the middle cannot support. Both points ride the tray and do not depend on the corners or the walls.
    Per video and point type, the offset d0 between the point's image x and the lattice's prediction mid + (n - P) pitch (n = the area nearest the position) is the median over still frames
    of the video's rests (likelihood >= 0.9); a type is usable when its spread (MAD) is at most 3 px over at least 30 frames. At a crossing the point must follow the lattice's moving
    prediction for area j or j + 1 within TOL cell in at least 70 percent of at least 8 confident frames of the window (the crossing +-12 frames); both bracketing samples must be clear fits
    with 3 teeth. The point agreeing with the lattice is corroboration, never a cut by itself: the frame is still interpolated from the lattice position."""
    TOL = 0.12
    WINDOW = 12

    def __init__(self, vv, rec):
        import pandas as pd
        self.vv = vv
        df = pd.read_hdf(rec["pose_path"])
        self.pts = {}
        for bp in ("Pellet", "Pillar"):
            col = [c for c in df.columns if c[1] == bp]
            x = df[[c for c in col if c[2] == "x"][0]].to_numpy(float)
            lk = df[[c for c in col if c[2] == "likelihood"][0]].to_numpy(float)
            self.pts[bp] = (x, lk)
        self.mid = float(vv.z["mid_x"])
        self.p = float(vv.pitch)
        self.d0 = {}

    def calibrate(self, gs):
        f, P = gs.f, gs.P
        for bp, (x, lk) in self.pts.items():
            res = []
            for r in self.vv.rests:
                if self.vv.m.get(r["track"]) is None:
                    continue
                for fr in range(r["s"] + 10, r["e"] - 10, 12):
                    i = int(np.searchsorted(f, fr))
                    if i >= len(f) or not np.isfinite(P[i]) or fr >= len(x) or not lk[fr] >= 0.9:
                        continue
                    n = np.round(P[i])
                    res.append(x[fr] - (self.mid + (n - P[i]) * self.p))
            if len(res) >= 30:
                med = float(np.median(res))
                mad = float(1.4826 * np.median(np.abs(np.array(res) - med)))
                if mad <= 3.0:
                    self.d0[bp] = med

    def check(self, gs, a, b, j):
        if not (gs.seen[a] and gs.seen[b] and gs.nteeth[a] >= 3 and gs.nteeth[b] >= 3):
            return False
        if not self.d0 and not hasattr(self, "_cal"):
            self.calibrate(gs)
            self._cal = True
        lo, hi = int(gs.f[a]) - self.WINDOW, int(gs.f[b]) + self.WINDOW
        ii = np.flatnonzero((gs.f >= lo) & (gs.f <= hi) & np.isfinite(gs.P))
        if len(ii) < 4:
            return False
        for bp, d0 in self.d0.items():
            x, lk = self.pts[bp]
            ok = n = 0
            for fr in range(lo, hi + 1):
                if fr >= len(x) or not lk[fr] >= 0.9:
                    continue
                Pf = float(np.interp(fr, gs.f[ii], gs.P[ii]))
                e = min(abs(x[fr] - (self.mid + (nn - Pf) * self.p + d0)) for nn in (j, j + 1)) / self.p
                n += 1
                ok += e <= self.TOL
            if n >= 8 and ok / n >= 0.7:
                return True
        return False


def load_base(label):
    from . import edgesteps_common as ES
    src = ES.OUT / "per_segment_v41a.csv" if label == "v41a" else OUT / ("per_segment_%s.csv" % label)
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    for r in rows:
        r["_step"] = int(r["step_completed"]) if r["step_completed"] else None
        r["_seg"] = int(r["segment"])
        r["_version"] = label
    SR.TAIL_COUNT_VERSIONS.add(label)
    SR.COUNT_OVERRIDES_VERSIONS.add(label)
    SR.classify(rows)
    return rows


def main(label=None, base_label=None):
    GR.idle_priority()
    label = label or sys.argv[1]
    base_label = base_label or (sys.argv[2] if len(sys.argv) > 2 else "v45a")
    kw = VARIANTS[label]
    if kw.get("learned_m"):
        LEARNED_M.update(json.loads((OUT / "learned_m_v49.json").read_text(encoding="utf-8")))
    lf = OUT / ("learned_cuts_%s.json" % label)
    if kw.get("learned") and lf.exists():
        LEARNED.update(json.loads(lf.read_text(encoding="utf-8")).get("cuts", {}))
    SR.TAIL_COUNT_VERSIONS.add(label)
    SR.COUNT_OVERRIDES_VERSIONS.add(label)
    recs = {r["video"]: r for r in GR.trusted_checked()}
    base = load_base(base_label)
    cols = [c for c in base[0] if not c.startswith("_")]
    byv = collections.defaultdict(dict)
    for r in base:
        byv[r["video"]][r["_seg"]] = r
    out_rows, refused, taken = [], collections.Counter(), []
    series = {}
    for v in sorted(byv):
        segs = byv[v]
        vv = gs = cuts = why_nm = None
        for k in sorted(segs):
            r = segs[k]
            out = {c: r[c] for c in cols}
            out_rows.append(out)
            if r["_how"]:      # v57a: a decided row is never withdrawn
                continue
            elif r["number_check"] == "disagree":
                continue
            if vv is None:
                if v not in recs or not (OUT / "_fit" / (v + ".npz")).exists():
                    vv = False
                else:
                    vv = G1.Video(recs[v], OUT, rest_step=kw.get("rest_step"), numbers_dir="_numbers_v50" if kw.get("rest_step") is not None else "_numbers")
                    if vv.ok:
                        G.attach_numbers(vv)
                        kk = {k_: v_ for k_, v_ in kw.items() if k_ not in ("pellet", "learned", "learned_m", "rest_step", "pose_veto", "split_check")}
                        if kw.get("pose_veto"):
                            from . import grid_checks as GC
                            kk["veto"] = GC.PoseVeto(vv, recs[v])
                        if kw.get("learned_m"):
                            ent = LEARNED_M.get(v, {})
                            for t_, e_ in ent.items():
                                if e_["kind"].startswith("named") and int(t_) not in vv.m:
                                    vv.m[int(t_)] = e_["m"]
                                    CHANGES.append((v, int(t_), None, e_["m"], "named: track without a decided vote"))
                            diff = {int(t_): e_ for t_, e_ in ent.items() if e_["kind"].startswith("differs")}
                            if diff:
                                gs0 = G.GridSeries(vv, **{k_: v_ for k_, v_ in kk.items()})
                                nm0 = gs0.non_monotone(gs0.first_cuts())
                                if nm0:
                                    old_m = dict(vv.m)
                                    for t_, e_ in diff.items():
                                        vv.m[t_] = e_["m"]
                                    gs1 = G.GridSeries(vv, **kk)
                                    nm1 = gs1.non_monotone(gs1.first_cuts())
                                    for t_, e_ in diff.items():
                                        CHANGES.append((v, t_, e_["old"], e_["m"], "corrected in a non-monotone video; labels %s afterwards" % ("monotone" if not nm1 else "still not monotone: " + nm1[0][:60])))
                                    if nm1:
                                        vv.m.clear()
                                        vv.m.update(old_m)
                                else:
                                    for t_, e_ in diff.items():
                                        CHANGES.append((v, t_, e_["old"], e_["m"], "learned offset differs from the vote in a monotone video: not applied"))
                        if kw.get("pellet"):
                            kk["extra"] = PelletSupport(vv, recs[v])
                        gs = G.GridSeries(vv, **kk)
                        series[v] = gs
                        cuts = gs.first_cuts()
                        why_nm = gs.non_monotone(cuts)
                        if kw.get("learned"):
                            for j_, e_ in LEARNED.get(v, {}).items():
                                j_, fr_ = int(j_), int(e_[0])
                                tag_ = e_[2] if len(e_) > 2 else "48_learned_p"
                                if cuts.get(j_) is None or not cuts[j_]["seen"]:
                                    # the learned frame must satisfy the crossing rules too: a grid crossing of this boundary near it that fails a rule (track start, parked on the boundary, catch-up) vetoes it
                                    near_ = [c_ for c_ in gs.crossings if c_["j"] == j_ and abs(c_["frame"] - fr_) <= 60 and c_.get("rules")]
                                    if near_:
                                        REFUSED_SEGS.append((v, j_, fr_, fr_, "learned cut vetoed: " + next(iter(near_[0]["rules"].values()))[:60]))
                                        continue
                                    cuts[j_] = dict(j=j_, frame=fr_, seen=True, why="", tag=tag_)
                    else:
                        vv = False
            if vv is False or why_nm:
                continue
            cs = {}
            for nm, j in (("k", k - 1), ("k1", k)):
                if r["chain_cut_" + nm] != "":
                    cs[nm] = (int(r["chain_cut_" + nm]), r["chain_cut_" + nm + "_check"])
                elif cuts.get(j) is not None and cuts[j]["seen"]:
                    cs[nm] = (cuts[j]["frame"], G.CHECK.replace("45_", label[1:3] + "_") if False else (cuts[j].get("tag") or "46_grid_first_crossing_" + label))
            if len(cs) < 2 or not cs["k"][0] < cs["k1"][0]:
                continue
            a, b = cs["k"][0], cs["k1"][0]
            i0, i1 = np.searchsorted(gs.f, a + INNER), np.searchsorted(gs.f, b - INNER)
            Pw = gs.P[i0:i1]
            Pw = Pw[np.isfinite(Pw)]
            if len(Pw) < 5 or np.max(np.abs(Pw - k)) > MAXDEV or int(np.round(np.median(Pw))) != k:
                refused["position inside the segment"] += 1
                REFUSED_SEGS.append((v, k, a, b, "position inside the segment"))
                continue
            if gs.fair_area(a, b, k) < G.MIN_FAIR:
                refused["no fair presentation of area k"] += 1
                REFUSED_SEGS.append((v, k, a, b, "no fair presentation of area k"))
                continue
            nc, rd = G.number_check(vv, a, b, k)
            if nc != "agree":
                refused["number check: " + nc] += 1
                continue
            for nm in ("k", "k1"):
                out["chain_cut_" + nm] = str(cs[nm][0])
                out["chain_cut_" + nm + "_check"] = cs[nm][1]
                out["chain_cut_" + nm + "_reason"] = ""
            out["placed"] = "True"
            stp = next((str(out[k_])[:2] for k_ in ("chain_cut_k_check", "chain_cut_k1_check") if str(out[k_])[:3] in ("48_", "51_")), "46")
            out["completed_by_step"] = out["step_completed"] = out["number_stage"] = stp
            out["number_check"], out["read"] = "agree", str(k)
            out["count_known"], out["count_k"] = "True", str(k)
            out["dist_k"], out["dist_k1"] = "", ""      # v55a: no person's frame is read
            out["status_i"] = out["status_ii"] = "decided"
            out["N_i"] = out["N_ii"] = str(k)
            out["on_person_pellet_i"] = out["on_person_pellet_ii"] = ""      # v55a: scored afterwards against the person, by the scorer only
            out["reason_i"] = out["reason_ii"] = ""
            taken.append((v, k))
    (OUT / ("withdrawn_%s.txt" % label)).write_text(chr(10).join(str(x) for x in WITHDRAWN + ["checked:"] + CHECKED) + chr(10), encoding="utf-8")
    with open(OUT / ("per_segment_%s.csv" % label), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(out_rows)
    gate(label, base_label, base, out_rows, taken, refused, series, recs)
    if kw.get("learned_m"):
        report_c(label, series)
    return out_rows, series, taken


def report_c(label, series):
    L = ["learned-reader changes to numbering (%d):" % len(CHANGES)] + ["   %s track %d: %s -> %s (%s)" % c for c in CHANGES]
    rd = np.load(OUT / "learned_reads_v49.npz")
    L.append("")
    L.append("(c) stuck-short or further-move segments refused after the cuts were available (%d): the area the learned reader names inside the segment, against the person's/proven number k" % len(REFUSED_SEGS))
    cnt = collections.Counter()
    for v, k, a, b, why in REFUSED_SEGS:
        m = (rd["vid"] == v) & (rd["fr"] > a + 30) & (rd["fr"] < b - 30)
        reads = collections.Counter(int(x) for x in rd["nhat"][m])
        if not reads:
            cnt["no confident read"] += 1
            L.append("   %s k=%d %s: no confident learned read inside" % (v, k, why))
            continue
        top, n = reads.most_common(1)[0]
        kind = "area k in front" if top == k else ("area k+1 in front" if top == k + 1 else "area k-1 in front" if top == k - 1 else "another area (%d)" % top)
        cnt[kind + " [" + why + "]"] += 1
        L.append("   %s k=%d %s: reads %s -> %s" % (v, k, why, dict(reads), kind))
    L.insert(len(CHANGES) + 2, "   summary: " + "; ".join("%s %d" % kv for kv in sorted(cnt.items())))
    (OUT / ("report_%s.txt" % label)).write_text(chr(10).join(L) + chr(10), encoding="utf-8")


def gate(label, base_label, base, out_rows, taken, refused, series, recs):
    new = []
    for r in out_rows:
        q = dict(r)
        q["_step"] = int(q["step_completed"]) if q["step_completed"] else None
        q["_seg"] = int(q["segment"])
        q["_version"] = label
        new.append(q)
    stats, rng, nlen = SR.classify(new)
    L = ["GATE %s = %s + the addition above (classify with the tray-end count)" % (label, base_label),
         "taken %d segments; refused after the cuts were available: %s" % (len(taken), dict(refused))]
    for scope, sel in (("all videos", lambda r: True), ("calib+test", lambda r: r["set"] in G.UNSEEN), ("ground-truthed", lambda r: r["source"] == "ground_truth"),
                       ("resegmented", lambda r: r["source"] == "resegmented")):
        o = {(r["video"], r["_seg"]): r for r in base if sel(r)}
        n = {(r["video"], r["_seg"]): r for r in new if sel(r)}
        for lab, d in ((base_label, o), (label, n)):
            dec = [r for r in d.values() if r["_how"]]
            diff = [r for r in dec if r["_end"] != SR.SAME]
            diffk = [r for r in diff if r["video"] in KNOWN_BAD]
            L.append("== %s %s: segments %d, decided %d, to a person %d; on a different pellet %d (%d known-bad listed apart; %d counted)" % (
                scope, lab, len(d), len(dec), len(d) - len(dec), len(diff), len(diffk), len(diff) - len(diffk)))
        lost = [k for k in n if o[k]["_how"] and not n[k]["_how"]]
        renamed = [k for k in n if o[k]["_how"] and n[k]["_how"] and n[k]["_N"] != o[k]["_N"]]
        moved = [k for k in n if o[k]["_how"] and n[k]["_how"] and (n[k]["chain_cut_k"], n[k]["chain_cut_k1"]) != (o[k]["chain_cut_k"], o[k]["chain_cut_k1"])]
        newly = [k for k in n if n[k]["_how"] and not o[k]["_how"]]
        L.append("   newly decided %d ; lost %d ; renumbered %d ; cuts changed %d" % (len(newly), len(lost), len(renamed), len(moved)))
        if scope == "all videos":
            far = []
            seen_c = set()
            for k in newly:
                r = n[k]
                for ck, pk, j in (("chain_cut_k", "person_cut_k", k[1] - 1), ("chain_cut_k1", "person_cut_k1", k[1])):
                    if r[ck] != o[k][ck] and (k[0], j) not in seen_c and False:      # v55a: no person's frame is read
                        seen_c.add((k[0], j))
                        far.append((k[0], j, int(r[ck]), int(r[pk]), r["source"]))
            cat = collections.Counter()
            lines = []
            for v, j, cg, cp, src in sorted(far):
                gs = series[v]
                where = G.person_vs_crossings(j, cp, gs.crossings)
                nfair, nunk = gs.fair_between(cg, cp)
                kind = ("person at a later crossing" if where == "later" else "unknown (position missing between)" if nunk else
                        "same unfair stretch (right under the fair standard)" if nfair == 0 else "a fair presentation lies between (far-off under both)")
                cat[kind] += 1
                lines.append("      %s cut %d: grid %d, person %d (%+d) person at: %s ; %s [%s]%s" % (v, j, cg, cp, cg - cp, where, kind, src, " [known-bad]" if v in KNOWN_BAD else ""))
            tot_new_cuts = len({(k[0], j) for k in newly for j in (k[1] - 1, k[1]) if n[k][("chain_cut_k" if j == k[1] - 1 else "chain_cut_k1")] != o[k][("chain_cut_k" if j == k[1] - 1 else "chain_cut_k1")]})
            L.append("   cuts new in %s: %d ; more than %d frames from the person's: %d (%s)" % (label, tot_new_cuts, G.FAR, len(far), "; ".join("%s %d" % kv for kv in cat.items())))
            L += lines
            L.append("   newly decided by source: %s" % dict(collections.Counter(n[k]["source"] for k in newly)))
    txt = "\n".join(L)
    (OUT / ("gate_%s.txt" % label)).write_text(txt + "\n", encoding="utf-8")
    print(txt.encode("ascii", "replace").decode("ascii")[:3500])

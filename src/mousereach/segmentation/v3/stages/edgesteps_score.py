"""edgesteps 4: the per-SEGMENT table of a version and its summary (the figures are drawn from the table by someone else).

Per trusted video the person's 20 segments (numbered by the person's cuts; the chain's cuts are tied to the person's cuts by tray change: the
chain's cut belongs to the person's cut j when it is the nearest one and closer than half the shorter neighbouring person's segment).
For each person's segment k: the chain's cut k and cut k+1 (frame and check, or why not placed), whether the segment is PLACED (both bounding
cuts placed, consecutive, and no unplaced tray change or unseen tray motion between them), the number check (count from the start, number read,
agree / disagree / cannot read / not run) and the final status under the two possible uses of the number, which are NOT chosen between:
  (i)  the number only confirms or sends to a person: a segment whose count from the start is unknown (after the first gap) goes to a person;
  (ii) the number also NAMES a stretch whose count is unknown: a clean stretch that reads n is segment n (neighbouring named stretches must
       be consecutive numbers, else both go to a person).
A number that is read and disagrees with the count is reported and the segment goes to a person; nothing is renumbered silently.
Scoring (against the trusted cuts, which are wrong in places): a decided chain stretch is on the person's pellet when its frames lie
more than half in the trusted segment of the number it was given (tray_number_reality_check.true_pellet), else on a different pellet.
Distances: chain cut minus the person's cut of the same tray change, for the cuts of decided stretches.

Arguments (read from sys.argv by the runner): --label v3a
Writes per_segment_<label>.csv, chain_stretches_<label>.csv, summary_<label>.txt in the steps folder.
"""
import collections
import csv
import json
import sys

import numpy as np

from . import edgesteps_common as S
from . import tray_number_reality_check as RC


def resolve_numbers(chain, nums):
    """The project's use of the number on candidate cuts. A stretch that is not clean holds candidate cuts (tray changes the chain saw but could not place,
    long losses of the left edge, right-corner jumps with no left-edge jump). The stretch is cut at them and the number of every sub-stretch that can be
    read is compared: the same number on both sides of a candidate cut = not a real tray change (dropped); n then n+1 = a real change (kept); anything
    else (n then n+2, n then lower) = not resolved. Unreadable sub-stretches give no information; when the first and the last sub-stretch of the stretch
    are read and carry the same number, every candidate in between is dropped whatever the middle reads (numbers only go up). When several candidates sit
    between a sub-stretch reading n and one reading n+1 with unreadable stretches between, which of them is the cut is not decided: reported.
    Returns the stretches (merged stretches turned clean, the count from the start recomputed) and a list of info records."""
    out = [dict(st) for st in chain["stretches"]]
    info = []
    sub = (nums or {}).get("sub", {})
    for i, st in enumerate(out):
        st["merged"] = False
        st["r_override"] = None
        if st["clean"] or str(i) not in sub:
            continue
        cand, subs = sub[str(i)]["candidates"], sub[str(i)]["subs"]
        m = len(cand)
        rd = [x["read"] if x["decided"] else None for x in subs]
        rec = dict(stretch=i, a=st["a"], b=st["b"], m=m, kinds=[c[1] for c in cand], reads=rd, lens=[x["b"] - x["a"] for x in subs], outcome="", dropped=0, kept=0)
        x0, xm = rd[0], rd[-1]
        if m == 0:
            rec["outcome"] = "no candidate"
        elif x0 is not None and xm is not None and x0 == xm:
            if all(r is None or r == x0 for r in rd):
                rec["outcome"] = "merged"
                rec["dropped"] = m
                st["merged"], st["clean"] = True, True
                good = [subs[0], subs[-1]]
                st["r_override"] = dict(n_frames=sum(x["n_frames"] for x in good), read=x0, margin=min(x["margin"] for x in good),
                                        agree=min(x["agree"] for x in good), decided=True, frames=[])
            else:
                rec["outcome"] = "inconsistent reads"
        elif all(r is not None for r in rd):
            steps = [rd[t + 1] - rd[t] for t in range(m)]
            if all(d in (0, 1) for d in steps):
                rec["dropped"] = sum(1 for d in steps if d == 0)
                rec["kept"] = sum(1 for d in steps if d == 1)
                rec["outcome"] = "all kept (real changes, positions not established)" if rec["dropped"] == 0 else "some dropped, some kept"
            else:
                rec["outcome"] = "not resolved (numbers jump or fall)"
        elif x0 is not None and xm is not None and xm - x0 == m:
            rec["outcome"] = "all kept (real changes, positions not established)"
            rec["kept"] = m
        elif x0 is not None and xm is not None and 0 < xm - x0 < m:
            rec["outcome"] = "ambiguous group (which of the candidates is the cut is not decided)"
        elif x0 is not None and xm is not None and xm < x0:
            rec["outcome"] = "not resolved (numbers fall)"
        else:
            rec["outcome"] = "no information (an end of the stretch cannot be read)"
        info.append(rec)
    known = bool(out) and out[0]["check_a"].startswith("F1")
    k = 0
    for st in out:
        if st["clean"]:
            if known:
                k += 1
            st["count_known"], st["k"] = bool(known), (k if known else None)
        else:
            st["count_known"], st["k"] = False, None
            known = False
    return out, info


def assess(label, video, rec, chain, nums, trusted_cuts, base_noclean=None):
    """v53a, PERSON-FREE (trusted_cuts is accepted and never read). -> (stretch_rows, segment_rows, merge_info)
    Stretch rows as before (clean, count from the start, number check, use (i) / (ii)), without any scoring against a person.
    Segment rows = the pellets 1..20. A chain stretch gets the pellet number
      (1) its decided number (use ii: count from the first area confirmed by the number, or the number read when the count is unknown),
      (2) else the count from the first area (count_known), kept even when the number disagrees (then the row goes to a person),
      (3) else, when it is clean and starts where the stretch before it ends, the number after that stretch's number (position; the neighbour proof of seg_report_steps.classify checks it).
    A number given to two stretches is given to neither (to a person). A row without a stretch takes the end of the stretch named k-1 as its first cut and the start of the stretch named
    k+1 as its last cut (the same wall passage is then ONE cut for both rows)."""
    stretches, mergeinfo = resolve_numbers(chain, nums)
    srows = []
    for i, st in enumerate(stretches):
        r = st.get("r_override") or (nums["stretches"].get(str(i)) if nums else None)
        step = 3 if (st["check_a"].startswith("5_landed") or st["check_b"].startswith("5_landed")) else 1
        stage = 2 if step == 1 else 4
        if st["merged"] and base_noclean is not None and (video, st["a"], st["b"]) not in base_noclean:
            stage = 4
        row = dict(video=video, i=i, a=st["a"], b=st["b"], check_a=st["check_a"], check_b=st["check_b"], clean=st["clean"], count_known=st["count_known"], k=st["k"],
                   completed_by_step=step, number_stage=stage, merged=st["merged"],
                   n_frames=0, read=0, margin=0.0, agree=0.0, read_decided=False)
        if r is not None:
            row.update(n_frames=r["n_frames"], read=r["read"], margin=r["margin"], agree=r["agree"], read_decided=r["decided"])
        if not st["clean"]:
            row["number_check"] = "not_run"
        elif nums is None:
            row["number_check"] = "not_run"
        elif st["count_known"]:
            row["number_check"] = ("cannot read" if not row["read_decided"] else ("agree" if row["read"] == st["k"] else "disagree"))
        else:
            row["number_check"] = ("cannot read" if not row["read_decided"] else "read (count unknown)")
        if not st["clean"]:
            row["status_i"], row["reason_i"] = "to a person", "an unplaced tray change or unseen tray motion lies inside the stretch"
            row["N_i"] = None
        elif st["count_known"]:
            if row["number_check"] == "disagree":
                row["status_i"], row["reason_i"], row["N_i"] = "to a person", "number reads %d, the count says %d" % (row["read"], st["k"]), None
            else:
                row["status_i"], row["reason_i"], row["N_i"] = "decided", "", st["k"]
        else:
            row["status_i"], row["reason_i"], row["N_i"] = "to a person", "count from the start unknown (after a gap); under use (i) the number cannot name it", None
        if row["status_i"] == "decided" or not st["clean"] or st["count_known"]:
            row["status_ii"], row["reason_ii"], row["N_ii"] = row["status_i"], row["reason_i"], row["N_i"]
        elif row["read_decided"]:
            row["status_ii"], row["reason_ii"], row["N_ii"] = "decided", "", row["read"]
        else:
            row["status_ii"], row["reason_ii"], row["N_ii"] = "to a person", "count unknown and the number cannot be read", None
        srows.append(row)
    for i in range(len(srows) - 1):
        a, b = srows[i], srows[i + 1]
        if a["status_ii"] == "decided" and b["status_ii"] == "decided" and a["b"] == b["a"] and b["N_ii"] != a["N_ii"] + 1:
            na, nb = a["N_ii"], b["N_ii"]
            for x in (a, b):
                if not x["count_known"]:
                    x["status_ii"], x["reason_ii"], x["N_ii"] = "to a person", "named numbers are not consecutive (%d then %d)" % (na, nb), None
    # v55a: a decided stretch k that is followed by a stretch with an unplaced tray change, after which the stretch named k+1 begins: no pellet lies in the unplaced stretch, so the tray change that closes
    # stretch k is not the boundary k|k+1 (that boundary lies somewhere in the unplaced stretch, which the list used to settle by not tying the cut). Stretch k goes to a person.
    for i in range(len(srows) - 2):
        a, g, c = srows[i], srows[i + 1], srows[i + 2]
        if (a["status_ii"] == "decided" and not g["clean"] and g["a"] == a["b"] and c["status_ii"] == "decided" and g["b"] == c["a"] and c["N_ii"] == a["N_ii"] + 1):
            a["status_i"] = a["status_ii"] = "to a person"
            a["reason_i"] = a["reason_ii"] = "an unplaced tray change lies between this stretch and the next named one: the closing cut is not the boundary"
            a["N_i"] = a["N_ii"] = None
    for row in srows:
        for u in ("i", "ii"):
            row["tp_" + u], row["share_" + u], row["on_person_pellet_" + u] = None, None, None
        row["da"] = row["db"] = row["ja"] = row["jb"] = None
    # the pellet number of each stretch
    names = []
    cur = None
    for i, r in enumerate(srows):
        nm, how = None, ""
        if r["status_ii"] == "decided" and r["N_ii"] is not None:
            nm, how = int(r["N_ii"]), "decided"
        elif r["count_known"] and r["k"] and r["number_check"] != "disagree":
            nm, how = int(r["k"]), "count"
        elif r["clean"] and cur is not None and i > 0 and srows[i - 1]["b"] == r["a"] and not r["read_decided"]:      # v55a: a stretch that reads a number is named by it or by nothing; position only for one that cannot be read
            nm, how = cur + 1, "position"
        cur = nm if (nm is not None and r["clean"]) else None
        names.append((nm, how))
    claim = {}
    for i, (nm, how) in enumerate(names):
        if nm is not None and 1 <= nm <= 20:
            claim.setdefault(nm, []).append(i)
    by_k = {k: v[0] for k, v in claim.items() if len(v) == 1}
    clash = {k for k, v in claim.items() if len(v) > 1}
    for k, i in by_k.items():
        srows[i]["ja"], srows[i]["jb"] = k - 1, k
    seg_rows = []
    for k in range(1, 21):
        i = by_k.get(k)
        st = srows[i] if i is not None else None
        pk = srows[by_k[k - 1]] if (k - 1) in by_k else None
        nk = srows[by_k[k + 1]] if (k + 1) in by_k else None
        row = dict(video=video, set=rec["_set"], segment=k, person_cut_k="", person_cut_k1="", source=rec.get("truth_source", ""),
                   chain_cut_k="", chain_cut_k_check="", chain_cut_k_reason="", chain_cut_k1="", chain_cut_k1_check="", chain_cut_k1_reason="",
                   video_verdict_old=chain["video_status"], video_reason_old=(chain["video_reasons"][0][:100] if chain["video_reasons"] else ""))
        if st is not None:
            row.update(chain_cut_k=st["a"], chain_cut_k_check=st["check_a"], chain_cut_k1=st["b"], chain_cut_k1_check=st["check_b"])
        else:
            if pk is not None:
                row.update(chain_cut_k=pk["b"], chain_cut_k_check=pk["check_b"])
            else:
                row["chain_cut_k_reason"] = "no chain stretch is named %d (count from the first area, or number)" % (k - 1) if k > 1 else "first cut: not placed"
            if nk is not None:
                row.update(chain_cut_k1=nk["a"], chain_cut_k1_check=nk["check_a"])
            else:
                row["chain_cut_k1_reason"] = "no chain stretch is named %d (count from the first area, or number)" % (k + 1) if k < 20 else "last cut: not placed"
        row["placed"] = bool(st is not None and st["clean"])
        if st is None:
            row.update(completed_by_step="", number_stage="", count_known="", count_k="", number_check="not_run", read="", margin="", status_i="to a person", status_ii="to a person")
            row["reason_i"] = row["reason_ii"] = ("two chain stretches are given the number %d" % k) if k in clash else ("cut not placed: no chain stretch carries the number %d" % k)
            row["N_i"] = row["N_ii"] = ""
        else:
            row.update(completed_by_step=(st["completed_by_step"] if row["placed"] else ""), number_stage=(st["number_stage"] if row["placed"] else ""),
                       count_known=st["count_known"], count_k=(st["k"] if st["k"] else ""), number_check=st["number_check"], read=(st["read"] if st["read_decided"] else ""),
                       margin=round(st["margin"], 1), status_i=st["status_i"], reason_i=st["reason_i"], status_ii=st["status_ii"], reason_ii=st["reason_ii"],
                       N_i=(st["N_i"] or ""), N_ii=(st["N_ii"] or ""))
            if st["status_ii"] != "decided" and names[i][1] == "position":
                row["reason_ii"] = row["reason_ii"] or "named by position only"
        row["on_person_pellet_i"] = row["on_person_pellet_ii"] = ""
        row["dist_k"] = row["dist_k1"] = ""
        seg_rows.append(row)
    for row in seg_rows:
        sr = [x for x in srows if x["ja"] == row["segment"] - 1 and x["jb"] == row["segment"]]
        row["merged_by_number"] = bool(sr and sr[0]["merged"])
    return srows, seg_rows, mergeinfo


def main():
    label = sys.argv[sys.argv.index("--label") + 1]
    sp = S.reader_split()
    chains = S.load_chain(label)
    recs = {r["video"]: r for r in S.trusted()}
    all_s, all_seg, all_info = [], [], []
    base_noclean = None
    if "--base" in sys.argv:
        bl = sys.argv[sys.argv.index("--base") + 1]
        bc = S.load_chain(bl)
        base_noclean = {(v, st["a"], st["b"]) for v, c in bc.items() for st in c["stretches"] if not st["clean"]}
    for v, rec in recs.items():
        if v not in chains:
            continue
        rec["_set"] = S.group_of(v, rec, sp)
        if rec["_set"] == "not_read":
            rec["_set"] = "not_read"
        p = S.OUT / "_numbers" / label / (v + ".json")
        nums = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        srows, seg_rows, minfo = assess(label, v, rec, chains[v], nums, rec["truth_cuts"], base_noclean)
        for x in minfo:
            x.update(video=v, set=rec["_set"])
        all_info += minfo
        for r in srows:
            r["set"] = rec["_set"]
        all_s += srows
        all_seg += seg_rows
    keys = list(all_seg[0])
    if "merged_by_number" not in keys:
        keys.append("merged_by_number")
    with open(S.OUT / ("per_segment_%s.csv" % label), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_seg)
    keys2 = ["video", "set", "i", "a", "b", "completed_by_step", "number_stage", "merged", "check_a", "check_b", "clean", "count_known", "k", "n_frames", "read", "margin", "agree", "read_decided", "number_check",
             "status_i", "reason_i", "N_i", "tp_i", "share_i", "on_person_pellet_i", "status_ii", "reason_ii", "N_ii", "tp_ii", "share_ii", "on_person_pellet_ii", "ja", "jb", "da", "db"]
    with open(S.OUT / ("chain_stretches_%s.csv" % label), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys2, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_s)
    L = ["PER-SEGMENT TABLE, version %s (person-free rows: the pellets 1..20 named by count, number and position); no scoring here (see the v53a scorer)" % label]
    txt = "\n".join(L)
    (S.OUT / ("summary_%s.txt" % label)).write_text(txt + "\n", encoding="utf-8")
    print(txt.encode("ascii", "replace").decode("ascii"))

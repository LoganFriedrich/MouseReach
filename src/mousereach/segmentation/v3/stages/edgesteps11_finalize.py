"""edgesteps 11b: keep a candidate last cut only when the tray number proves 20 in the stretch before it; build the chain and the numbers of v11a.

Candidates: the videos whose stored v9a chain has no last cut and for which the picture measure found one (step11_picture_v11a.csv, candidate True; chain _chain\v11a0, numbers
_numbers\v11a1 = the original reading and, where it cannot read, step 9). The stretch before the candidate cut (from the last placed cut to it) is judged by the chain's own number
check (edgesteps_score.assess; no cut of a person decides anything here). The cut is KEPT when the stretch is clean and
  (a) the number read is 20 (number check 'agree' with the count from the start, or 'read (count unknown)'), or
  (b) the count from the start says 20 (first cut placed, every stretch up to it clean and placed) and the number does not read anything else ('cannot read').
Otherwise it is DROPPED: the video keeps its v9a chain and numbers. Every other video keeps v9a chain and numbers. Written: _chain\v11a and _numbers\v11a for all videos,
step11_decisions_v11a.csv (one row per candidate with the decision and the reason).
"""
import csv
import json
import shutil
import sys

from . import edgesteps_common as S
from . import edgesteps_score as SC

LABEL, BASE = "v11a", "v9a"


def main():
    sp = S.reader_split()
    recs = {r["video"]: r for r in S.trusted()}
    pic = list(csv.DictReader(open(S.OUT / ("step11_picture_%s.csv" % LABEL), encoding="utf-8")))
    cands = [r["video"] for r in pic if r["candidate"] == "True"]
    dst_c, dst_n = S.OUT / "_chain" / LABEL, S.OUT / "_numbers" / LABEL
    dst_c.mkdir(parents=True, exist_ok=True)
    dst_n.mkdir(parents=True, exist_ok=True)
    out = []
    for v in recs:
        keep = False
        info = dict(video=v)
        if v in cands:
            rec = recs[v]
            rec["_set"] = S.group_of(v, rec, sp)
            chain = json.loads((S.OUT / "_chain" / (LABEL + "0") / (v + ".json")).read_text(encoding="utf-8"))
            nums = json.loads((S.OUT / "_numbers" / (LABEL + "1") / (v + ".json")).read_text(encoding="utf-8"))
            srows, _, _ = SC.assess(LABEL, v, rec, chain, nums, rec["truth_cuts"], None)
            last = [q for q in chain["placed"] if q["role"] == "last"][0]["frame"]
            st = [s for s in srows if s["b"] == last]
            if not st:
                info.update(decision="dropped", reason="no stretch ends at the new cut")
            else:
                s = st[0]
                info.update(cut=last, clean=s["clean"], count_known=s["count_known"], k=s["k"], number_check=s["number_check"], read=s["read"] if s["read_decided"] else "", merged=s["merged"])
                if not s["clean"]:
                    info.update(decision="dropped", reason="the stretch before the cut is not clean (an unplaced tray change or unseen tray motion lies inside it)")
                elif s["number_check"] in ("agree", "read (count unknown)") and s["read_decided"] and s["read"] == 20:
                    keep = True
                    info.update(decision="kept", reason="the number reads 20 (%s)" % s["number_check"])
                elif s["count_known"] and s["k"] == 20 and s["number_check"] == "cannot read":
                    keep = True
                    info.update(decision="kept", reason="the count from the start says 20, the number cannot be read (count only)")
                elif s["number_check"] == "disagree":
                    info.update(decision="dropped", reason="the number reads %s, the count says %s" % (s["read"], s["k"]))
                elif s["read_decided"]:
                    info.update(decision="dropped", reason="the number reads %s, not 20" % s["read"])
                else:
                    info.update(decision="dropped", reason="count unknown and the number cannot be read")
            out.append(info)
        src_c = (S.OUT / "_chain" / (LABEL + "0")) if keep else (S.OUT / "_chain" / BASE)
        src_n = (S.OUT / "_numbers" / (LABEL + "1")) if keep else (S.OUT / "_numbers" / BASE)
        shutil.copyfile(src_c / (v + ".json"), dst_c / (v + ".json"))
        shutil.copyfile(src_n / (v + ".json"), dst_n / (v + ".json"))
    keys = ["video", "decision", "reason", "cut", "clean", "count_known", "k", "number_check", "read", "merged"]
    with open(S.OUT / ("step11_decisions_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    import collections
    print("candidates %d: %s" % (len(out), dict(collections.Counter(r["decision"] for r in out))))
    for r in out:
        print(" ", r["video"], r["decision"], r["reason"])


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

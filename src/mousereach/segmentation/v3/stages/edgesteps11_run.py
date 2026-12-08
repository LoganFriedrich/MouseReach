"""edgesteps 11a: step 11 on the chain of v9a (stored, unchanged). The person's cuts are NOT read here. Pose chain files and the stored band profiles only.

For every video: the picture measure of edgesteps11_picture.py gives t*, the frame at which the bright tray end is at or past the slit middle.
  - a video whose stored v9a chain has NO last cut (the corner-based last-cut check refused): the picture cut is added as the last cut (check 11_last_edge_from_picture, role
    last) in a CANDIDATE chain _chain\v11a0 (all candidates); the number check is then run on it and edgesteps11_finalize.py keeps a candidate only when the tray number proves
    20 in the stretch before the cut (reads 20, or the count from the start says 20 with no unplaced change between);
  - a video whose stored chain already has a last cut: nothing changes; the picture cut is only measured and reported next to the chain's cut (consistency check).
Writes step11_picture_<label>.csv (one row per video) and _chain\<label>0\<video>.json for the candidates.

Arguments (read from sys.argv by the runner): [--label v11a]
"""
import csv
import json
import sys

import numpy as np

from . import edgesteps_common as S
from . import edgesteps11_extract as X
from . import edgesteps11_picture as PIC

LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "v11a"
BASE = "v9a"
KEYS = ["video", "set", "chain_last", "chain_last_check", "last_reason", "c_m", "picture_frame", "picture_reason", "diff_picture_minus_chain", "Dk", "gap", "thr", "short_tail", "candidate"]


def main():
    from ..edge_crossing import driver6 as D6
    trusted = S.trusted()
    sp = S.reader_split()
    dst = S.OUT / "_chain" / (LABEL + "0")
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in trusted:
        v = rec["video"]
        chain = json.loads((S.OUT / "_chain" / BASE / (v + ".json")).read_text(encoding="utf-8"))
        z = np.load(X.OUTP / (v + ".npz"))
        t0 = int(z["t0"])
        mid = float(z["mid"]) - int(z["x0"])
        res = PIC.picture_cut(z["P"], mid, float(z["R"]))
        pl = sorted(chain["placed"], key=lambda q: q["frame"])
        last = [q for q in pl if q["role"] == "last"]
        nl = [q for q in pl if q["role"] != "last"]
        fr = (t0 + res["idx"]) if res["idx"] is not None else None
        row = dict(video=v, set=S.group_of(v, rec, sp), chain_last=(last[0]["frame"] if last else ""), chain_last_check=(last[0]["check"] if last else ""),
                   last_reason=("" if last else chain["last_reason"][:120]), c_m=(nl[-1]["frame"] if nl else ""), picture_frame=(fr if fr is not None else ""),
                   picture_reason=res["reason"], diff_picture_minus_chain=((fr - last[0]["frame"]) if (last and fr is not None) else ""),
                   Dk=(round(res["Dk"], 1) if fr is not None else ""), gap=(round(res["gap"], 1) if fr is not None else ""), thr=(round(res["thr"], 1) if fr is not None else ""),
                   short_tail=(res.get("short_tail", "") if fr is not None else ""), candidate=False)
        if not last and fr is not None and nl:
            new = json.loads(json.dumps(chain))
            new["placed"].append(dict(frame=int(fr), check=PIC.NAME, role="last", note="picture: the bright tray end is at or past the slit middle from this frame (Dk %.0f, gap %.0f, thr %.0f)" % (
                res["Dk"], res["gap"], res["thr"])))
            new["placed"].sort(key=lambda q: q["frame"])
            new["stretches"] = D6.stretches(new)
            new["video"] = v
            (dst / (v + ".json")).write_text(json.dumps(new), encoding="utf-8")
            row["candidate"] = True
        rows.append(row)
    with open(S.OUT / ("step11_picture_%s.csv" % LABEL), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, KEYS)
        w.writeheader()
        w.writerows(rows)
    nl_ = [r for r in rows if r["chain_last"] == ""]
    wl = [r for r in rows if r["chain_last"] != ""]
    print("videos %d: no chain last cut %d (picture cut found %d = candidates %d); chain last cut %d (picture cut found %d)" % (
        len(rows), len(nl_), sum(r["picture_frame"] != "" for r in nl_), sum(bool(r["candidate"]) for r in rows), len(wl), sum(r["picture_frame"] != "" for r in wl)))
    d = np.array([r["diff_picture_minus_chain"] for r in wl if r["diff_picture_minus_chain"] != ""], float)
    if len(d):
        print("picture minus chain last cut (frames): n=%d median %+.1f 5/25/75/95 %s" % (len(d), np.median(d), np.round(np.percentile(d, [5, 25, 75, 95]), 1).tolist()))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

"""edgesteps 30: the step-13 reader (cells left of the slit and the second row; tray_number_step13, passed its gate A) wired into the number check as the LAST reading
tried = version v30a (chain = v23b, unchanged; numbers = v23b's, with step-13 reads added where the stored reads could not read). No cut is placed or moved.

Stretch-level reading (read_stretch13): the frames of three sources, each read by the step-13 reader ('both' variant: the reader's own 7 cells, the left cells j = -3, -1 and the
second-row cells j = 0..4, exactly as tray_number_step13 / tray_number_step13_check; model per video and thresholds unchanged: RC.read_segment, margin 8, 60 percent, 3 frames):
  (1) the original reader's frames of the stretch (TC.sample_frames with the same seeds as edgesteps_numbers; per-frame corner geometry);
  (2) the step-9 still runs (tray_number_still.Ctx.plan; the run's median geometry), each run read on its own;
  (3) the wall-placed still runs (edgesteps18_lattice with v19's stillness; geometry from the walls), each run read on its own.
The stretch reads n when every decided source agrees on n (as tray_number_still.read_stretch combines its runs); disagreeing sources = not read.
Applied only where the v23b number of a stretch (or a sub-stretch) is "cannot read" and the stretch lies in a segment of v23b with both cuts placed and the number unproven.

Usage:
  python edgesteps30_numbers.py gateA     the new reading on every target stretch and on the trusted segments k-1, k, k+1 around each (person's cuts +- 150 frames), compared
                                          with the person's segment number; a tile per disagreement (_step30\\gateA_tiles)
  python edgesteps30_numbers.py apply     writes _chain\\v30a (copies of v23b) and _numbers\\v30a
"""
import csv
import json
import os
import shutil
import sys
import traceback
import zlib
from ..serial_executor import SerialExecutor

import cv2
import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps_numbers as EN
from . import seg_report_steps as SR
from . import tray_number_common as TC
from . import tray_number_reality_check as RC
from . import tray_number_step13 as S13
from . import tray_number_still as ST
from . import tray_number_train as T

RIGHT_J = tuple(range(0, 7))
SPECS = [("U", j, 0, 0) for j in RIGHT_J] + [("U", j, S13.LEFT_DX, 0) for j in S13.LEFT_J] + [("L", j, S13.LOWER_DX, S13.LOWER_DY_PX) for j in S13.LOWER_J]
LAB = S13.label_tables([(r, j) for r, j, _, _ in SPECS])
OUTD = S.OUT / "_step30"


def lp_frames(mp4, jobs, net):
    """jobs: list of (frame, geometry dict with SABL, SABR). -> lp (n, S, 21), ok (n, S)"""
    lp = np.zeros((len(jobs), len(SPECS), 21), np.float32)
    ok = np.zeros((len(jobs), len(SPECS)), bool)
    cap = cv2.VideoCapture(mp4)
    for i in sorted(range(len(jobs)), key=lambda i: jobs[i][0]):
        f, g = jobs[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        okr, im = cap.read()
        if not okr:
            continue
        w, valid = S13.wide_warp(im, g)
        cells, okc = S13.cut_cells(w, valid, SPECS)
        cells[:len(RIGHT_J)] = T.cells_of(TC.crop(im, g)[None])[0]
        okc[:len(RIGHT_J)] = True
        ok[i] = okc
        lp[i] = S13.log_probs_cells(net, cells)
    cap.release()
    return lp, ok


class Reader:
    def __init__(self, rec, model):
        from . import edgesteps19_run  # noqa: F401  (v19's stillness of the wall-placed reading)
        from . import edgesteps17_wall2 as W
        from . import edgesteps18_lattice as LT
        from . import nextsteps_lib as NL
        self.rec, self.model, self.video = rec, model, rec["video"]
        self.st = ST.Ctx(dict(rec))
        self.df, self.mid, self.mp4 = self.st.df, self.st.mid, self.st.mp4
        self.net = RC.net_of(model)
        self.ctx = NL.VideoCtx(rec, model)
        self.vw = W.VideoWall(rec, self.ctx.g)
        self.lr = LT.LatticeReader(self.ctx, self.vw)
        self.NL = NL

    def close(self):
        self.vw.close()

    def sources(self, a, b, seed):
        """list of (source name, [(frame, geometry)])"""
        out = []
        rng = np.random.default_rng(seed)
        fr = TC.sample_frames(self.df, [a, b], 1, EN.N_PER, self.mid, rng)
        if fr:
            out.append(("original", [(int(f), g) for f, g in fr]))
        used, _ = self.st.plan(a, b)
        for r in used:
            out.append(("step9 %d-%d" % (r["start"], r["end"]), [(int(f), r["G"]) for f in r["frames"]]))
        if self.lr.const is not None:
            runs, l0, u = self.lr.still_runs(a, b)
            for s, e in runs:
                fl = self.NL.sample_run((s, e))
                out.append(("wall %d-%d" % (s, e), [(int(f), self.lr.geometry(u[f - l0])) for f in fl if np.isfinite(u[f - l0])]))
        return out

    def read_stretch13(self, a, b, seed):
        res = dict(read=0, margin=0.0, agree=0.0, decided=False, n_frames=0, frames=[], sources=[], note="")
        srcs = [(n, j) for n, j in self.sources(a, b, seed) if j]
        if not srcs:
            res["note"] = "no frames"
            return res
        jobs = [x for _, j in srcs for x in j]
        lp, ok = lp_frames(self.mp4, jobs, self.net)
        ev = S13.evidence_ext(lp, ok, LAB)
        i = 0
        for name, j in srcs:
            rd = RC.read_segment(ev[i:i + len(j)])
            res["sources"].append(dict(source=name, read=int(rd["read"]), decided=bool(rd["decided"]), margin=float(rd["margin"]), agree=float(rd["agree"]),
                                       n_frames=int(rd["n_frames"]), frames=[int(f) for f, _ in j]))
            i += len(j)
        dec = [s for s in res["sources"] if s["decided"]]
        if not dec:
            res["note"] = "no source readable"
            return res
        nums = {s["read"] for s in dec}
        if len(nums) > 1:
            res["note"] = "sources disagree %s" % sorted(nums)
            return res
        res.update(read=dec[0]["read"], margin=min(s["margin"] for s in dec), agree=min(s["agree"] for s in dec), decided=True,
                   n_frames=sum(s["n_frames"] for s in dec), frames=[f for s in dec for f in s["frames"]], note="%d of %d sources read" % (len(dec), len(res["sources"])))
        return res


def targets():
    """video -> list of (kind, stretch index, sub index or None, a, b, seed, segment number given by the chain's count or None)"""
    rows, _ = SR.load("v23b")
    SR.classify(rows)
    unp = {}
    for r in rows:
        if r["placed"] == "True" and not r["_how"] and r["chain_cut_k"] and r["chain_cut_k1"]:
            unp.setdefault(r["video"], []).append((int(r["chain_cut_k"]), int(r["chain_cut_k1"]), int(r["segment"])))
    out = {}
    for v, segs in unp.items():
        chain = json.loads((S.OUT / "_chain" / "v23b" / (v + ".json")).read_text(encoding="utf-8"))
        nums = json.loads((S.OUT / "_numbers" / "v23b" / (v + ".json")).read_text(encoding="utf-8"))
        for i, st in enumerate(chain["stretches"]):
            a, b = int(st["a"]), int(st["b"])
            hit = [s for s in segs if s[0] <= a and b <= s[1] + 1 or (a <= s[0] and s[1] <= b)]
            if not hit:
                continue
            if st["clean"]:
                r = nums["stretches"].get(str(i))
                if r is not None and not r["decided"]:
                    out.setdefault(v, []).append(("stretch", str(i), None, a, b, zlib.crc32(v.encode()) * 7 + a))
            else:
                sub = nums["sub"].get(str(i))
                if sub:
                    for t, x in enumerate(sub["subs"]):
                        if not x["decided"]:
                            out.setdefault(v, []).append(("sub", str(i), t, int(x["a"]), int(x["b"]), zlib.crc32(v.encode()) * 11 + int(x["a"])))
    return out


def person_k(cuts, a, b):
    """the person's segment number when [a, b] lies inside one person's segment, else None"""
    ka = int(np.sum(np.array(cuts) <= a))
    kb = int(np.sum(np.array(cuts) <= b))
    return ka if ka == kb and 1 <= ka <= 20 else None


def gate_one(args):
    video, rec, model, tg = args
    try:
        EC.below_normal()
        rd = Reader(rec, model)
        cuts = rec["truth_cuts"]
        rows = []
        done = set()
        try:
            for kind, i, t, a, b, seed in tg:
                r = rd.read_stretch13(a, b, seed)
                rows.append(dict(video=video, what="target %s %s%s" % (kind, i, "" if t is None else "/%d" % t), a=a, b=b, person=person_k(cuts, a, b), **{k: r[k] for k in ("read", "decided", "margin", "note")}, sources=r["sources"]))
                k = int(np.sum(np.array(cuts) <= (a + b) // 2))
                for kk in (k - 1, k, k + 1):
                    if 1 <= kk <= 20 and kk not in done:
                        done.add(kk)
                        pa, pb = cuts[kk - 1] + 150, cuts[kk] - 150
                        if pb - pa < 60:
                            continue
                        r = rd.read_stretch13(pa, pb, zlib.crc32(video.encode()) * 13 + pa)
                        rows.append(dict(video=video, what="person segment %d" % kk, a=pa, b=pb, person=kk, **{k_: r[k_] for k_ in ("read", "decided", "margin", "note")}, sources=r["sources"]))
        finally:
            rd.close()
        return rows
    except Exception:
        return [dict(video=video, what="ERROR", note=traceback.format_exc()[-400:])]


def tile(rec, model, row, out):
    rd = Reader(rec, model)
    try:
        imgs = []
        for s in row["sources"]:
            if not s["decided"]:
                continue
            f = s["frames"][len(s["frames"]) // 2]
            src = [x for x in rd.sources(row["a"], row["b"], 0) if x[0] == s["source"]]
            g = dict(src[0][1])[f] if src and f in dict(src[0][1]) else TC.frame_geometry(rd.df, f)
            rd.vw.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = rd.vw.cap.read()
            w, valid = S13.wide_warp(im, g)
            w = cv2.cvtColor(w, cv2.COLOR_GRAY2BGR)
            cv2.putText(w, "%s f%d reads %d (person %s)" % (s["source"], f, s["read"], row["person"]), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            imgs.append(w)
        if imgs:
            cv2.imwrite(str(out), np.vstack(imgs))
    finally:
        rd.close()


def cmd_gate():
    from . import edgesteps16_run as R16
    KNOWN_BAD = frozenset()
    recs = {r["video"]: r for r in S.trusted()}
    sp = S.reader_split()
    tg = targets()
    jobs = [(v, recs[v], EN.model_name(v, sp), t) for v, t in tg.items()]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(gate_one, jobs):
            rows += rr
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "gateA_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    comp = [r for r in rows if r.get("decided") and r.get("person") is not None]
    dis = [r for r in comp if r["read"] != r["person"]]
    L = ["GATE A v30a (step-13 stretch reader): target stretches %d in %d videos; person's segments read %d; decided and comparable %d; agree %d; disagree %d (known-bad %d); errors %d" % (
        sum(1 for r in rows if str(r.get("what", "")).startswith("target")), len(tg), sum(1 for r in rows if str(r.get("what", "")).startswith("person")), len(comp),
        len(comp) - len(dis), len(dis), sum(r["video"] in KNOWN_BAD for r in dis), sum(r.get("what") == "ERROR" for r in rows))]
    td = OUTD / "gateA_tiles"
    td.mkdir(parents=True, exist_ok=True)
    for r in dis:
        fn = td / ("%s_%d_read%d_person%d.png" % (r["video"], r["a"], r["read"], r["person"]))
        L.append("  %s%s %s %d-%d reads %d, person %d (%s) tile %s" % (r["video"], " [known-bad]" if r["video"] in KNOWN_BAD else "", r["what"], r["a"], r["b"], r["read"], r["person"],
                                                                     "; ".join("%s:%s%s" % (s["source"], s["read"], "" if s["decided"] else "?") for s in r["sources"]), fn.name))
        try:
            tile(recs[r["video"]], EN.model_name(r["video"], sp), r, fn)
        except Exception as e:
            L.append("    tile failed %s" % e)
    for r in rows:
        if r.get("what") == "ERROR":
            L.append("  ERROR %s %s" % (r["video"], r["note"][-200:]))
    txt = "\n".join(L)
    (S.OUT / "gateA_v30a.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def apply_one(args):
    video, rec, model, tg = args
    try:
        EC.below_normal()
        nums = json.loads((S.OUT / "_numbers" / "v23b" / (video + ".json")).read_text(encoding="utf-8"))
        rows = []
        if tg:
            rd = Reader(rec, model)
            try:
                for kind, i, t, a, b, seed in tg:
                    r = rd.read_stretch13(a, b, seed)
                    rows.append(dict(video=video, kind=kind, i=i, t=t, a=a, b=b, read=r["read"], decided=r["decided"], note=r["note"]))
                    if not r["decided"]:
                        continue
                    new = dict(n_frames=r["n_frames"], read=r["read"], margin=r["margin"], agree=r["agree"], decided=True, frames=r["frames"], step13=True, step13_note=r["note"])
                    if kind == "stretch":
                        nums["stretches"][i] = new
                    else:
                        sub = nums["sub"][i]["subs"][t]
                        new.update(a=sub["a"], b=sub["b"])
                        nums["sub"][i]["subs"][t] = new
            finally:
                rd.close()
        nums["base"] = "v23b"
        out = S.OUT / "_numbers" / "v30a" / (video + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nums), encoding="utf-8")
        return rows
    except Exception:
        return [dict(video=video, kind="ERROR", note=traceback.format_exc()[-400:])]


def cmd_apply():
    from . import edgesteps16_run as R16
    recs = {r["video"]: r for r in S.trusted()}
    sp = S.reader_split()
    tg = targets()
    dst = S.OUT / "_chain" / "v30a"
    dst.mkdir(parents=True, exist_ok=True)
    vids = [p.stem for p in (S.OUT / "_chain" / "v23b").glob("*.json")]
    for v in vids:
        shutil.copyfile(S.OUT / "_chain" / "v23b" / (v + ".json"), dst / (v + ".json"))
    jobs = [(v, recs[v], EN.model_name(v, sp), tg.get(v, [])) for v in vids]
    rows = []
    with SerialExecutor(max_workers=2, initializer=EC.below_normal) as ex:
        for rr in ex.map(apply_one, jobs):
            rows += rr
    with open(S.OUT / "step30_reads_v30a.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["video", "kind", "i", "t", "a", "b", "read", "decided", "note"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("targets read: %d, decided %d, errors %d" % (len(rows), sum(bool(r.get("decided")) for r in rows), sum(r.get("kind") == "ERROR" for r in rows)))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    EC.below_normal()
    if sys.argv[1] == "gateA":
        cmd_gate()
    else:
        cmd_apply()


if __name__ == "__main__":
    stage_main()

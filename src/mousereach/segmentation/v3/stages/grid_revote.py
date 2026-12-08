"""grid backbone, round 7: re-vote the track offsets for the tracker of grid_track with rest_step (an unclear frame may step only by REST_STEP cells at a rest).

A changed tracker renumbers and splits tracks. The per-frame evidences of the number reader (_numbers\\<video>.npz: ev per read frame) do not depend on the tracks, only the cell index J = round(0.5 - X)
and the track a frame belongs to do. So each new track is voted again from the SAME cached frames (grid_numbers.vote, same decided-vote rule in grid_stage1.Video); no reader is run, no video opened.
Writes _numbers_v50\\<video>.json (same layout as _numbers\\<video>.json: tracks with id, s, e, n, m, margin, n_frames_read, frames_decisive, top). Stamped with the commits of this script, grid_track,
grid_numbers and the date+size of the fit and the number cache.
Also reports per video whether the tracks changed at all (identical X and track ids: the old vote is reused unchanged) and how many tracks the vote reads at two different implied offsets.
Arguments (read from sys.argv by the runner): [--dev] ; prints a one-line summary and writes revote_summary.txt in grid_backbone.
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import grid_numbers as GN
from . import grid_run as GR
from . import grid_track as GT
from . import late_tray_lib as L

OUT = GR.OUT
REST_STEP = 0.15       # cells: the step an unclear frame may take at a rest (the measured spread of a rest is 0.04; 0.15 stays under the bounce after an advance)
FRAME_MARGIN = GN.FRAME_MARGIN
SCRIPTS = ("grid_revote.py", "grid_track.py", "grid_numbers.py")


def revote_video(video):
    ff = OUT / "_fit" / (video + ".npz")
    nj = OUT / "_numbers" / (video + ".json")
    npz = OUT / "_numbers" / (video + ".npz")
    dst = OUT / "_numbers_v50" / (video + ".json")
    commits = GR.commits_of(SCRIPTS)
    inputs = L.input_stamp([str(ff), str(nj)] + ([str(npz)] if npz.exists() else []))
    stamp = json.dumps(dict(commits=commits, inputs=inputs, rest_step=REST_STEP))
    if dst.exists() and not GR.DEV:
        try:
            if json.loads(dst.read_text(encoding="utf-8")).get("stamp") == stamp:
                return json.loads(dst.read_text(encoding="utf-8")).get("summary", {})
        except Exception:
            pass
    old = json.loads(nj.read_text(encoding="utf-8"))
    z = np.load(ff)
    out = dict(old)
    out["stamp"] = stamp
    out["rest_step"] = REST_STEP
    summ = dict(changed=False, tracks_old=len(old.get("tracks", [])), tracks_new=0, slip_tracks=0)
    if not old.get("ok") or len(z["f"]) == 0 or not npz.exists():
        out["summary"] = summ
        _write(dst, out)
        return summ
    f = z["f"]
    pitch = float(z["pitch"])
    args = (f, z["u"].astype(float), z["seen"], pitch, z["valid1"], z["u2"].astype(float), z["valid2"], z["amb"])
    X0, tr0, _, _ = GT.unwrap_tracks(*args)
    X, tr, tracks, st = GT.unwrap_tracks(*args, rest_step=REST_STEP)
    same = bool(np.array_equal(tr0, tr) and np.allclose(np.nan_to_num(X0, nan=-99), np.nan_to_num(X, nan=-99)))
    summ["changed"] = not same
    summ["tracks_new"] = len(tracks)
    if same:
        summ["slip_tracks"] = _slips(f, X, tr, np.load(npz))
        out["summary"] = summ
        _write(dst, out)
        return summ
    n = np.load(npz)
    ev = n["ev"]
    ii = np.clip(np.searchsorted(f, n["f"]), 0, len(f) - 1)
    okf = (f[ii] == n["f"]) & np.isfinite(X[ii]) & (tr[ii] >= 0)
    J = np.where(okf, np.round(0.5 - np.where(np.isfinite(X[ii]), X[ii], 0.0)), 0).astype(int)
    trk = np.where(okf, tr[ii], -1)
    recs = []
    flags = []
    for t in tracks:
        sel = np.flatnonzero(trk == t["id"])
        r = dict(t)
        r["n_frames_read"] = int(len(sel))
        r["m"] = None
        if len(sel) >= 3:
            m, margin, scores = GN.vote(J[sel], ev[sel], np.ones(len(sel), bool))
            if m is not None:
                r["m"], r["margin"] = int(m), margin
                nfr = 0
                for k, s_ in enumerate(sel):
                    nb = int(J[s_] + m)
                    o = np.argsort(-ev[s_])
                    fm = float(ev[s_][o[0]] - ev[s_][o[1]])
                    if not (1 <= nb <= 20):
                        flags.append(dict(track=t["id"], frame=int(n["f"][s_]), implied=nb, read=None, why="implied area outside 1..20"))
                    elif fm >= FRAME_MARGIN:
                        nfr += 1
                        if o[0] + 1 != nb:
                            flags.append(dict(track=t["id"], frame=int(n["f"][s_]), implied=nb, read=int(o[0] + 1), frame_margin=round(fm, 1)))
                r["frames_decisive"] = nfr
                top = sorted(scores, key=lambda m_: -scores[m_])[:3]
                r["top"] = [[int(m_), round(scores[m_], 1)] for m_ in top]
        recs.append(r)
    out["tracks"] = recs
    out["flags"] = flags
    summ["slip_tracks"] = _slips(f, X, tr, n)
    out["summary"] = summ
    _write(dst, out)
    return summ


def _slips(f, X, tr, n):
    """tracks whose decisive reads (frame margin >= 8) fall into two or more implied offsets (read - J) with at least two reads each; the offsets 19/20 against -1/0 (the cell before area 1,
    read as the previous tray's 20) are the start of the tray, not a slip"""
    ev = n["ev"]
    ii = np.clip(np.searchsorted(f, n["f"]), 0, len(f) - 1)
    o = np.argsort(-ev, axis=1)
    fm = ev[np.arange(len(ev)), o[:, 0]] - ev[np.arange(len(ev)), o[:, 1]]
    cnt = 0
    for t in set(tr[ii]):
        if t < 0:
            continue
        sel = np.flatnonzero((f[ii] == n["f"]) & (tr[ii] == t) & np.isfinite(X[ii]) & (fm >= FRAME_MARGIN))
        if len(sel) < 4:
            continue
        im = {}
        for k in sel:
            v = int(o[k, 0] + 1 - np.round(0.5 - X[ii[k]]))
            im[v] = im.get(v, 0) + 1
        good = [v for v, c in im.items() if c >= 2]
        if len(good) >= 2 and max(good) - min(good) < 19:
            cnt += 1
    return cnt


def _write(dst, out):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out), encoding="utf-8")


def main():
    GR.idle_priority()
    recs = GR.trusted_checked()
    lines, tot = [], dict(videos=0, changed=0, tracks_old=0, tracks_new=0, slip_tracks=0)
    for r in recs:
        v = r["video"]
        if not (OUT / "_numbers" / (v + ".json")).exists() or not (OUT / "_fit" / (v + ".npz")).exists():
            continue
        s = revote_video(v)
        tot["videos"] += 1
        tot["changed"] += int(s.get("changed", False))
        for k in ("tracks_old", "tracks_new", "slip_tracks"):
            tot[k] += s.get(k, 0)
        lines.append("%s changed=%s tracks %d -> %d slip tracks %d" % (v, s.get("changed"), s.get("tracks_old", 0), s.get("tracks_new", 0), s.get("slip_tracks", 0)))
    txt = "REVOTE with rest_step=%.2f: %s\n" % (REST_STEP, tot) + "\n".join(lines) + "\n"
    (OUT / "revote_summary.txt").write_text(txt, encoding="utf-8")
    print(txt.split("\n")[0])


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

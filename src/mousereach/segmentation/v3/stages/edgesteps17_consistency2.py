"""edgesteps 17a2: consistency of the pixel wall (edgesteps17_wall2, the vertical wall ridge over the whole cell height) with every cut the v16a chain ALREADY places.

Per placed cut c (every video; no person's cut is read): the wall tracked in [c - 120, c + 120]; leftward crossings of the middle (hysteresis 0.10 pitch); the one
nearest c gives d = pixel crossing minus chain cut. Rows per cut to _step17\\consistency_<label>\\<video>.json, summary printed and written to step17_consistency_<label>.txt.

Arguments (read from sys.argv by the runner): [--label v16a] [--workers 8]
"""
import json
import sys
import time
import traceback
from ..serial_executor import SerialExecutor

import numpy as np

from . import edgeseg_common as EC
from . import edgesteps_common as S
from . import edgesteps17_wall2 as W

W_HALF = 120
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""


def one(args):
    video, rec, label = args
    out = S.OUT / "_step17" / ("consistency2_" + label + TAG) / (video + ".json")
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    try:
        from ..edge_crossing.signals import Geometry
        g = Geometry(EC.get_pose(video, rec["pose_path"]))
        chain = json.loads((S.OUT / "_chain" / label / (video + ".json")).read_text(encoding="utf-8"))
        vw = W.VideoWall(rec, g)
        rows = []
        try:
            for q in chain["placed"]:
                c = int(q["frame"])
                lo, u, pitch = vw.window(c - W_HALF, c + W_HALF)
                cr = W.crossings(u, pitch, lo, vw.H)
                L = [x["frame"] for x in cr if x["dir"] == "left"]
                Rn = [x["frame"] for x in cr if x["dir"] == "right"]
                near = min(L, key=lambda f: abs(f - c)) if L else None
                rows.append(dict(video=video, cut=c, check=q["check"], role=q.get("role"), pixel=near, d=(near - c) if near is not None else None,
                                 n_left=len(L), n_right=len(Rn), valid=round(float(np.mean(np.isfinite(u))), 3)))
        finally:
            vw.close()
        res = dict(video=video, ruler=g.ruler, pitch=vw.pitch, rows=rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(out)
        return res
    except Exception:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return dict(video=video, rows=[], error=True)



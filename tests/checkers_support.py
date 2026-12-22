"""Shared pieces for the checkers' tests: settings in a temporary work folder, batches made from the recorded pilot gate
(tests/checkers_fixture/pilot_gate.json), a fake provider factory that replays what the pilot's checkers did, and a stand-in for the look."""
import json
import shutil
from pathlib import Path

from mousereach.checkers import pictures, qualification, state
from mousereach.checkers.providers.fake import FakeProvider
from mousereach.checkers.settings import from_section

FIX = json.loads((Path(__file__).parent / "checkers_fixture" / "pilot_gate.json").read_text(encoding="ascii"))
KEY_ENV = "TEST_CHECKERS_KEY"
SECRET = "sk-test-SECRET-0123456789"
PRICES = {"input": 2.0, "output": 10.0, "cache_read": 0.2, "cache_write": 2.5}


def make_settings(tmp_path, **over):
    (tmp_path / "queue").mkdir(exist_ok=True)
    sec = dict(enabled=True, provider="anthropic", allowed_providers=["anthropic"], model="model-a", escalation_model="model-b", api_key_env=KEY_ENV,
               work_dir=str(tmp_path / "work"), control_sources=[str(tmp_path / "controls")], alarm_file=str(tmp_path / "alarms.txt"),
               queue_dir=str(tmp_path / "queue"), cap_run_money=1000.0, cap_day_money=1000.0, prices={"model-a": PRICES, "model-b": PRICES})
    sec.update(over)
    return from_section(sec)


def qualify_ok(s, reported=None):
    for m in s.models():
        qualification.save(s, m, {"passed": True, "batches": 5, "controls": 80, "unanimous": 80, "agree": 80, "rate": 1.0, "why": ""},
                           (reported or {}).get(m, m), {}, [])


def tiny_png(label: str) -> bytes:
    import cv2
    import numpy as np
    im = np.full((120, 240, 3), 255, np.uint8)
    cv2.putText(im, label, (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return cv2.imencode(".png", im)[1].tobytes()


def make_batch(work, bid: str, fix_name: str = None, purpose: str = "production", real_pictures_from=None) -> Path:
    """A built batch folder from the recorded pilot batch ``fix_name`` (default: ``bid``). Pictures are tiny stand-ins unless
    ``real_pictures_from`` names a copy of the pilot's output folder (batches/ and pose/)."""
    fb = FIX["batches"][fix_name or bid]
    b = Path(work) / "batches" / bid
    (b / "pictures").mkdir(parents=True)
    key = []
    for k in fb["key"]:
        k = dict(k, mp4="", departure=None)
        if real_pictures_from:
            src = Path(real_pictures_from)
            for kind in ("closeup", "wide"):
                shutil.copyfile(src / "batches" / (fix_name or bid) / ("%s_%s.png" % (k["item"], kind)), b / "pictures" / ("%s_%s.png" % (k["item"], kind)))
            shutil.copyfile(src / "pose" / ("%s_%s.npz" % (fix_name or bid, k["item"])), b / "pictures" / ("%s_pose.npz" % k["item"]))
        else:
            for kind in ("closeup", "wide"):
                (b / "pictures" / ("%s_%s.png" % (k["item"], kind))).write_bytes(tiny_png("%s %s %s" % (bid, k["item"], kind)))
            (b / "pictures" / ("%s_pose.npz" % k["item"])).write_bytes(b"stand-in")
        key.append(k)
    state.write_json(b / "key.json", {"id": bid, "purpose": purpose, "items": key, "not_pictured": []})
    state.write_json(b / "batch.json", {"id": bid, "layout": pictures.LAYOUT_VERSION,
                                        "items": [dict(item=k["item"], segment_start=k["sf"], segment_end=k["ef"], reaches=k["reaches"]) for k in key]})
    return b


def fake_looker_factory(batch_dir, key_items):
    by = {k["item"]: k for k in key_items}

    def look(item, args):
        k = by[item]
        fr, fa, fb, step = pictures.look_frames(k["sf"], k["ef"], str(args.get("frames") or ""), int(args.get("step") or 0), str(args.get("view") or "sa"),
                                                int(args.get("zoom") or 1), 40)
        return tiny_png("look %s %d-%d" % (item, fa, fb)), {"first": fa, "last": fb, "step": step, "tiles": len(fr)}

    return look


class Fakes:
    """Makes the fake provider for each (model, role, batch) from the recorded pilot behaviour. ``edit(batch, role)`` may return changes to a
    script (dict.update). Every provider made, and every request, is kept for the test to look at."""

    def __init__(self, work, fix_of=None, edit=None, reported=None):
        self.work, self.fix_of, self.edit, self.reported = Path(work), fix_of or {}, edit, reported or {}
        self.cache, self.log, self.made = set(), [], []

    def script(self, role: str, batch_id: str) -> dict:
        if batch_id.endswith("e"):                       # second stage: answers recorded by first-stage item where the pilot had them
            first = batch_id[:-1]
            name = self.fix_of.get(first, first)
            ekey = state.read_json(self.work / "batches" / first / "escalation" / "key.json")
            s2 = FIX["stage2"]["b09001"]
            rec = {k["first_stage"]: s2["answers"]["S" + role[1]][k["item"]] for k in s2["key"]}
            ans = {k["item"]: rec.get("%s/%s" % (name, k["first_stage_item"]), FIX["batches"][name]["answers"]["W1"][k["first_stage_item"]]) for k in ekey["items"]}
            return {"looks": [], "answers": ans}
        fb = FIX["batches"][self.fix_of.get(batch_id, batch_id)]
        return {"looks": [dict(x) for x in fb["looks"][role]], "answers": {i: dict(a) for i, a in fb["answers"][role].items()}}

    def __call__(self, settings, model, role, batch_id):
        s = self.script(role, batch_id)
        if self.edit:
            s.update(self.edit(batch_id, role, s) or {})
        self.made.append((batch_id, role, model))
        return FakeProvider(model, s, cache=self.cache, reported=self.reported.get(model), log=self.log)

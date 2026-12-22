"""A model may answer only after it passed the gate on controls, for exactly this provider, model and prompt hash.

THE GATE (the measure the pilot's gate used): at least ``qualify_batches`` (5 or more) batches of 16 controls, each through the same three-
checker loop a production batch runs; it passes when NO answer is missing and at least ``qualify_threshold`` (95 percent) of the controls the
three were unanimous on agree with the person. Nothing is written to the queue by it.

THE RECORD (work_dir/qualifications.json, keyed "provider|model|prompt hash"): date, batches, the counts, the model string the provider
reported, tokens, code version. A changed provider, model, prompt text, tool, picture layout or limit gives another key, which has no record.

LAPSE: no passed record for the key; the record is older than ``max_age_days``; the provider reports another model string than the one that
was gated; the controls of the last ``drift_window`` production batches fall below the gate's threshold. A lapsed model does not run: the run
ends with an alarm and exit code 2 until ``mousereach-checkers qualify`` passes again. Every production batch still carries controls.

ASCII-only text.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

from . import VERSION, prompts, state


class QualificationLapsed(Exception):
    pass


def key_of(settings, model: str) -> str:
    return "%s|%s|%s" % (settings.provider, model, prompts.prompt_hash(settings))


def path(settings) -> Path:
    return settings.work / "qualifications.json"


def records(settings) -> dict:
    return state.read_json(path(settings), {}) or {}


def record_of(settings, model: str) -> Optional[dict]:
    return records(settings).get(key_of(settings, model))


def judge(per_batch: List[dict], threshold: float, min_batches: int) -> dict:
    """The gate's verdict over qualification batches, each ``{"batch", "complete": bool, "controls", "unanimous", "agree"}``."""
    n = len(per_batch)
    controls = sum(b["controls"] for b in per_batch)
    un = sum(b["unanimous"] for b in per_batch)
    agree = sum(b["agree"] for b in per_batch)
    complete = all(b["complete"] for b in per_batch)
    rate = (agree / un) if un else 0.0
    why = []
    if n < min_batches:
        why.append("only %d of %d batches ran" % (n, min_batches))
    if not complete:
        why.append("an answer was missing")
    if un == 0:
        why.append("the checkers were unanimous on no control")
    elif rate < threshold:
        why.append("%d of %d unanimous control answers agree with the person (%.1f%%), below %.0f%%" % (agree, un, 100 * rate, 100 * threshold))
    return {"passed": not why, "batches": n, "controls": controls, "unanimous": un, "agree": agree, "rate": round(rate, 4), "why": "; ".join(why)}


def save(settings, model: str, verdict: dict, model_reported: str, usage: dict, batch_ids: List[str]) -> dict:
    rec = dict(verdict, provider=settings.provider, model=model, prompt_hash=prompts.prompt_hash(settings), model_reported=model_reported,
               date=time.strftime("%Y-%m-%d"), at=time.time(), usage=usage, batch_ids=batch_ids, code_version=VERSION, lapsed="")
    all_ = records(settings)
    all_[key_of(settings, model)] = rec
    state.write_json(path(settings), all_)
    return rec


def mark_lapsed(settings, model: str, why: str) -> None:
    all_ = records(settings)
    k = key_of(settings, model)
    if k in all_ and not all_[k].get("lapsed"):
        all_[k]["lapsed"] = why
        all_[k]["lapsed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state.write_json(path(settings), all_)


def drift(settings, model: str) -> Optional[str]:
    """Why the last ``drift_window`` production batches say the model drifted, None when they do not (or there are fewer)."""
    k = key_of(settings, model)
    rec = record_of(settings, model) or {}
    since = float(rec.get("at") or 0)
    seen = []
    for b in reversed(state.batch_dirs(settings.work)):
        sc = state.read_json(b / "scored.json")
        if sc and sc.get("qualification_key") == k and float(sc.get("scored_at") or 0) >= since:
            seen.append(sc)
            if len(seen) == settings.drift_window:
                break
    if len(seen) < settings.drift_window:
        return None
    un, agree = sum(s["controls_unanimous"] for s in seen), sum(s["controls_agree"] for s in seen)
    rate = agree / un if un else 0.0             # the gate's own measure: unanimous control answers that agree with the person
    if rate < settings.qualify_threshold:
        return ("in the last %d batches %d of %d unanimous control answers agree with the person (%.1f%%), below %.0f%%"
                % (len(seen), agree, un, 100 * rate, 100 * settings.qualify_threshold))
    return None


def lapse(settings, model: str) -> Optional[str]:
    """Why ``model`` may not answer now, as one sentence; None when its qualification holds."""
    rec = record_of(settings, model)
    if rec is None or not rec.get("passed"):
        return "model %s has no passed qualification for this provider, model and prompt (run: mousereach-checkers qualify)" % model
    if rec.get("lapsed"):
        return "the qualification of model %s lapsed: %s" % (model, rec["lapsed"])
    age = (time.time() - float(rec.get("at") or 0)) / 86400.0
    if age > settings.max_age_days:
        return "the qualification of model %s is %d days old (limit %d)" % (model, int(age), settings.max_age_days)
    d = drift(settings, model)
    if d:
        return "the qualification of model %s lapsed: %s" % (model, d)
    return None


def check_reported(settings, model: str, model_reported: str) -> None:
    """Raises QualificationLapsed (after recording the lapse) when the provider reports another model than the one that was gated."""
    rec = record_of(settings, model)
    if rec and rec.get("model_reported") and model_reported and rec["model_reported"] != model_reported:
        why = "the provider now reports model \"%s\", the gate was passed by \"%s\"" % (model_reported, rec["model_reported"])
        mark_lapsed(settings, model, why)
        raise QualificationLapsed("the qualification of model %s lapsed: %s" % (model, why))

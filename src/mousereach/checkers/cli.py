"""``mousereach-checkers``: the blind AI checkers of the triage queue, run by MouseReach under the lab's own API key.

    mousereach-checkers plan                      which open segments would be taken, in order (reads only)
    mousereach-checkers estimate [--batches N]    what N batches are expected to cost, and the caps
    mousereach-checkers run [--max-batches N] [--dry-run]
    mousereach-checkers qualify [--model ID] [--dry-run]
    mousereach-checkers report                    batches, answers, controls, cost, qualifications

``--dry-run`` sends no request and writes no file. Exit codes: 0 done, 1 error, 2 refused (switched off, provider not allowed, no key, no
price, no valid qualification), 3 a cap stopped the run, 4 answers ready but not handed to the writer. docs/CHECKERS.md has the rest.

ASCII-only output.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from . import EXIT_ERROR, EXIT_OK, EXIT_REFUSED, cost, prompts, qualification, queue, settings as settings_mod, state


def _say(line: str) -> None:
    sys.stdout.write(str(line).encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


def report_lines(s) -> List[str]:
    dirs = state.batch_dirs(s.work)
    by, answered, cases, controls, ctl_right = {}, 0, 0, 0, 0
    for b in dirs:
        st = state.state_of(b)
        by[st] = by.get(st, 0) + 1
        sc = state.read_json(b / "scored.json")
        if sc:
            cases += sum(1 for r in sc["rows"] if r["kind"] == "case")
            controls += sc["controls"]
            ctl_right += sum(1 for r in sc["rows"] if r["kind"] == "control" and all(r["right"]))
        intent = state.read_json(b / "write_intent.json")
        if intent:
            answered += int(intent.get("answered", 0))
    lines = ["CHECKERS REPORT  (%s, work folder %s)" % (time.strftime("%Y-%m-%d %H:%M"), s.work),
             "provider %s, model %s, escalation model %s, prompt %s, %s" % (s.provider, s.model, s.escalation_model, prompts.prompt_hash(s)[:16],
                                                                             "switched ON" if s.enabled else "switched OFF"),
             "batches: %d  (%s)" % (len(dirs), ", ".join("%s %d" % kv for kv in sorted(by.items())) or "none yet"),
             "cases shown: %d, answered by the checkers: %d" % (cases, answered),
             "controls shown: %d, right by every checker: %d" % (controls, ctl_right)]
    lock = state.read_json(s.work / "run.lock")
    lines.append("run lock: %s" % ("held by pid %s on %s since %s" % (lock.get("pid"), lock.get("host"), lock.get("start")) if lock else "free"))
    day = cost.day_totals(s.work)
    led = state.read_lines(cost.ledger_path(s.work))
    total = sum(float(r.get("money", 0)) for r in led if r.get("kind") == "request")
    lines.append("cost today: %d new tokens, %d read from cache, %.2f (caps %d / %.2f); all time: %.2f in %d request(s)"
                 % (day["tokens"], day["cache_read"], day["money"], s.cap_day_tokens, s.cap_day_money, total, sum(1 for r in led if r.get("kind") == "request")))
    for r in [r for r in led if r.get("kind") == "run"][-5:]:
        lines.append("    run %s: %s, %d request(s), %d new tokens, %.2f" % (r.get("run"), r.get("ended"), r.get("requests", 0), r.get("new_tokens", 0), r.get("money", 0)))
    lines.append("qualifications:")
    for m in s.models():
        rec = qualification.record_of(s, m)
        why = qualification.lapse(s, m)
        if rec:
            lines.append("    %s: gate of %s, %d of %d unanimous controls agree (%.1f%%), reported as \"%s\" -- %s"
                         % (m, rec.get("date"), rec.get("agree", 0), rec.get("unanimous", 0), 100 * rec.get("rate", 0), rec.get("model_reported", ""),
                            "VALID" if why is None else "NOT VALID: " + why))
        else:
            lines.append("    %s: NOT VALID: %s" % (m, why))
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="mousereach-checkers", description="Blind AI checkers for the triage queue (docs/CHECKERS.md).")
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("plan", help="which open segments would be taken, in the queue's order (reads only)")
    e = sub.add_parser("estimate", help="expected cost of N batches, and the caps")
    e.add_argument("--batches", type=int, help="number of batches (default: checkers.max_batches_per_run)")
    r = sub.add_parser("run", help="build batches, run the checkers, score, escalate, hand the answers over")
    r.add_argument("--max-batches", type=int, help="at most this many batches this run (default: checkers.max_batches_per_run)")
    r.add_argument("--dry-run", action="store_true", help="say what a run would do; no request, no file")
    q = sub.add_parser("qualify", help="run the gate on controls for a model; it may answer only after passing")
    q.add_argument("--model", help="the model to gate (default: checkers.model; gate checkers.escalation_model too)")
    q.add_argument("--dry-run", action="store_true", help="say what the gate would do; no request, no file")
    sub.add_parser("report", help="batches, answers, controls, cost, qualifications")
    a = ap.parse_args(argv)
    try:
        s = settings_mod.load_settings()
    except settings_mod.SettingsError as err:
        _say("NOT RUN: %s" % err)
        return EXIT_REFUSED
    try:
        if a.what == "plan":
            rows = queue.open_segments(settings_mod.queue_dir(s), s.work, s.max_failed_tries)
            for line in queue.plan_lines(rows, s.batch_cases, s.max_batches_per_run):
                _say(line)
            return EXIT_OK
        if a.what == "estimate":
            for line in cost.estimate_words(s, a.batches or s.max_batches_per_run):
                _say(line)
            return EXIT_OK
        if a.what == "report":
            for line in report_lines(s):
                _say(line)
            return EXIT_OK
        from .runner import Runner
        runner = Runner(s, out=_say)
        if a.what == "run":
            return runner.run(max_batches=a.max_batches, dry_run=a.dry_run)
        return runner.qualify(model=a.model, dry_run=a.dry_run)
    except (settings_mod.SettingsError, FileNotFoundError) as err:
        _say("NOT RUN: %s" % err)
        return EXIT_REFUSED
    except Exception as err:                                  # the last line a scheduled task's log shows must say what happened
        _say("STOPPED BY AN ERROR: %s: %s" % (type(err).__name__, err))
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())

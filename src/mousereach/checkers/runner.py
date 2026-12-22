"""The only loop: build batches, run the checkers, score, escalate, hand the answers over. ``run`` and ``qualify`` are its two entries.

RUN, step by step
    1. Take the run lock. Held by a live run: one line, exit 0 (a scheduled start that overlaps is not an error).
    2. Refusals, each a plain sentence and exit 2: switched off, provider not allowed, no key, a model without a price, a qualification that
       does not hold (alarm).
    3. Finish the unfinished batches first, then plan new ones from the queue, as many as the estimate lets start under the caps.
    4. Per batch: build (cases + controls, unmarked, one renderer) -> three checkers (each finished checker is one file; an unfinished one is
       redone from its start) -> score -> a failed batch gives NOTHING -> disputed cases of a passed batch go to two escalation checkers with
       the batch's own controls among them -> write intent -> the checker-answers writer -> written.
    5. The caps are checked before every request. Reached: nothing new starts, the batch in flight stays unfinished for the next run, a
       ledger line, an alarm, exit 3.
    6. A ledger line for the run, the lock released.

Exit codes: 0 done (or lock held), 1 a provider or program error, 2 refused, 3 a cap stopped the run, 4 answers are ready but could not be
handed to the writer.

ASCII-only text.
"""
from __future__ import annotations

import random
import shutil
import time
from pathlib import Path
from typing import Callable, List, Optional

from . import (EXIT_CAP, EXIT_ERROR, EXIT_OK, EXIT_REFUSED, EXIT_WRITER, VERSION, alarm, audit, controls as controls_mod, conversation, cost,
               pictures, prompts, qualification, queue, scoring, settings as settings_mod, state, writer)
from .providers import ProviderError

FIRST_ROLES = ("W1", "W2", "W3")
ESC_ROLES = ("E1", "E2")


class BatchFailed(Exception):
    pass


class Runner:
    def __init__(self, settings, provider_factory: Optional[Callable] = None, looker_factory: Optional[Callable] = None,
                 write_answers: Optional[Callable] = None, out: Callable[[str], None] = print):
        self.s = settings
        self.out = out
        self._provider_factory = provider_factory
        self._looker_factory = looker_factory or (lambda batch_dir, key_items: conversation.looker_for(key_items, Path(batch_dir) / "pictures", settings))
        self._write_answers = write_answers or writer.write_answers
        self.budget = None
        self.writer_blocked = []

    # ------------------------------------------------------------------ providers
    def provider(self, model: str, role: str, batch_id: str):
        if self._provider_factory is not None:
            return self._provider_factory(self.s, model, role, batch_id)
        from . import providers
        return providers.make(self.s.provider, model, settings_mod.read_key(self.s), base_url=self.s.base_url, settings=self.s)

    # ------------------------------------------------------------------ building
    def _clean_half_built(self, root: Path) -> None:
        d = state.batches_dir(root)
        if d.is_dir():
            for p in d.iterdir():
                if p.is_dir() and not (p / "batch.json").is_file():
                    shutil.rmtree(p, ignore_errors=True)

    def build_batch(self, root: Path, cases: List[dict], ctl, n_controls: int, purpose: str) -> Optional[Path]:
        """Picture ``cases`` (queue rows) and ``n_controls`` controls into a new batch folder under ``root``. The batch exists once batch.json
        is written (last). Returns None when no case could be pictured (production) or the controls ran short."""
        bid = state.next_batch_id(root)
        bdir = state.batches_dir(root) / bid
        pdir = bdir / "pictures"
        pdir.mkdir(parents=True, exist_ok=True)
        entries, not_pictured = [], []
        for i, c in enumerate(cases):
            try:
                meta = pictures.render_item(c, pdir, "case%02d" % i, self.s.pose_file_contains)
            except pictures.PictureError as e:
                not_pictured.append({"pellet_id": c["pellet_id"], "why": str(e)})
                continue
            entries.append(dict(prefix="case%02d" % i, kind="case", pellet_id=c["pellet_id"], video=c["video"], meta=meta, truth_outcome="", truth_reach="",
                                bench_held=bool(c.get("bench")), reason=c.get("reason", "")))
        if cases and not entries:
            shutil.rmtree(bdir, ignore_errors=True)
            self.out("batch %s not built: none of its %d segment(s) could be pictured (%s)" % (bid, len(cases), not_pictured[0]["why"]))
            return None
        got = ctl.take(n_controls, {e["pellet_id"] for e in entries}, pdir, lambda i: "ctl%02d" % i)
        if len(got) < n_controls:
            shutil.rmtree(bdir, ignore_errors=True)
            raise BatchFailed("only %d of %d controls could be made from checkers.control_sources: a batch without its controls is not run"
                              % (len(got), n_controls))
        for g in got:
            c = g["control"]
            entries.append(dict(prefix=g["prefix"], kind="control", pellet_id=c["pellet_id"], video=c["video"], meta=g["meta"], truth_outcome=c["outcome"],
                                truth_reach=g["truth_reach"], bench_held=False, reason="", control_source=c.get("source", "")))
        rng = random.Random("%s|%s" % (bid, "|".join(sorted(e["pellet_id"] for e in entries))))
        rng.shuffle(entries)
        items, key = [], []
        for j, e in enumerate(entries, 1):
            cid = "C%02d" % j
            for kind in ("_closeup.png", "_wide.png", "_pose.npz"):
                (pdir / (e["prefix"] + kind)).replace(pdir / (cid + kind))
            m = e["meta"]
            items.append(dict(item=cid, segment_start=m["sf"], segment_end=m["ef"], reaches=m["reaches"]))
            key.append(dict(item=cid, pellet_id=e["pellet_id"], video=e["video"], kind=e["kind"], sf=m["sf"], ef=m["ef"], truth_outcome=e["truth_outcome"],
                            truth_reach=e["truth_reach"], reaches=m["reaches"], departure=m["departure"], reason=e["reason"], bench_held=e["bench_held"],
                            mp4=m["mp4"], cx=m["cx"], cy=m["cy"], u=m["u"], control_source=e.get("control_source", "")))
        ctl.count_used([e["pellet_id"] for e in entries if e["kind"] == "control"])
        state.write_json(bdir / "key.json", {"id": bid, "purpose": purpose, "items": key, "not_pictured": not_pictured})
        state.write_json(bdir / "batch.json", {"id": bid, "items": items, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "layout": pictures.LAYOUT_VERSION})
        return bdir

    def build_escalation(self, bdir: Path, disputed_rows: List[dict], scored_rows: List[dict]) -> Path:
        """The second-stage batch of ``bdir``: its disputed cases and, unmarked among them, controls of the same batch (at least a third)."""
        key = state.read_json(bdir / "key.json")
        by = {k["item"]: k for k in key["items"]}
        says = {r["item"]: r["says"] for r in scored_rows}
        rng = random.Random("escalation|%s" % key["id"])
        cases = [r["item"] for r in disputed_rows]
        ctl = [k["item"] for k in key["items"] if k["kind"] == "control"]
        rng.shuffle(ctl)
        chosen = cases + ctl[:max(2, (len(cases) + 1) // 2)]
        rng.shuffle(chosen)
        edir = bdir / "escalation"
        (edir / "pictures").mkdir(parents=True, exist_ok=True)
        items, ekey = [], []
        for j, src in enumerate(chosen, 1):
            cid, k = "C%02d" % j, by[src]
            for kind in ("_closeup.png", "_wide.png", "_pose.npz"):
                shutil.copyfile(bdir / "pictures" / (src + kind), edir / "pictures" / (cid + kind))
            items.append(dict(item=cid, segment_start=k["sf"], segment_end=k["ef"], reaches=k["reaches"], in_dispute=scoring.dispute_text(k, says[src], rng)))
            ekey.append(dict(k, item=cid, first_stage_item=src))
        eid = key["id"] + "e"
        state.write_json(edir / "key.json", {"id": eid, "purpose": key["purpose"], "items": ekey})
        state.write_json(edir / "batch.json", {"id": eid, "items": items, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "layout": pictures.LAYOUT_VERSION})
        return edir

    # ------------------------------------------------------------------ checking
    def run_checkers(self, bdir: Path, roles, model: str, escalation: bool, gate: bool = False) -> List[dict]:
        """The finished checkers' records, running the ones that have no file yet. Raises BatchFailed when a checker fails; CapReached,
        ProviderError and QualificationLapsed go up with the checker unfinished."""
        batch, key = state.read_json(bdir / "batch.json"), state.read_json(bdir / "key.json")
        looker = self._looker_factory(bdir, key["items"])
        done = []
        for role in roles:
            f = bdir / ("checker_%s.json" % role)
            rec = state.read_json(f)
            if rec is None:
                provider = self.provider(model, role, batch["id"])
                self.out("  %s checker %s (%s) ..." % (batch["id"], role, model))
                res = conversation.run_checker(provider, batch, bdir / "pictures", self.s, looker, self.budget, role, escalation=escalation,
                                               on_reply=None if gate else (lambda r: qualification.check_reported(self.s, model, r.model_reported)))
                audit.write_transcript(bdir, role, res.messages, res.requests)
                self.budget.checker_line(batch["id"], role, model, res.usage, res.ok)
                rec = dict(role=role, ok=res.ok, failed=res.failed, provider=self.s.provider, model=model, model_reported=res.model_reported,
                           answers=res.answers, looks=res.looks, turns=res.turns, usage=res.usage.as_dict(),
                           request_ids=[r["request_id"] for r in res.requests], finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                state.write_json(f, rec)
            if not rec["ok"]:
                raise BatchFailed("checker %s gave no full answer (%s)" % (role, rec["failed"]))
            done.append(rec)
        return done

    def score_dir(self, bdir: Path, recs: List[dict], model: str, stage: str) -> dict:
        key = state.read_json(bdir / "key.json")
        sc = scoring.score(key["items"], [r["answers"] for r in recs])
        un, agree = scoring.control_agreement(sc["rows"], key["items"])
        doc = dict(sc, id=key["id"], stage=stage, purpose=key["purpose"], provider=self.s.provider, model=model, prompt_hash=prompts.prompt_hash(self.s),
                   qualification_key=qualification.key_of(self.s, model), models_reported=sorted({r["model_reported"] for r in recs}),
                   controls=sum(1 for r in sc["rows"] if r["kind"] == "control"), controls_unanimous=un, controls_agree=agree,
                   scored_at=time.time(), code_version=VERSION)
        state.write_json(bdir / "scored.json", doc)
        return doc

    def process(self, bdir: Path) -> str:
        """Take one production batch as far as it goes; returns its state. Idempotent: every finished step is read back, not redone."""
        bid = bdir.name
        st = state.state_of(bdir)
        if st in state.FINAL:
            return st
        try:
            if st == state.BUILT:
                recs = self.run_checkers(bdir, FIRST_ROLES, self.s.model, escalation=False)
                sc = self.score_dir(bdir, recs, self.s.model, scoring.STAGE_THREE)
                self.out("  %s %s: controls right by all three %d of %d, cases unanimous %d of %d"
                         % (bid, "PASSED" if sc["passed"] else "FAILED", sum(1 for r in sc["rows"] if r["kind"] == "control" and all(r["right"])), sc["controls"],
                            sum(1 for r in sc["rows"] if r["kind"] == "case" and r["unanimous"]), sum(1 for r in sc["rows"] if r["kind"] == "case")))
                st = state.SCORED
            if st == state.SCORED:
                sc = state.read_json(bdir / "scored.json")
                if not sc["passed"]:
                    raise BatchFailed("a control was answered wrong: the batch gives no answers")
                key = state.read_json(bdir / "key.json")
                rows = scoring.answer_rows(bid, key["items"], sc["rows"], scoring.STAGE_THREE)
                dis = scoring.disputed(sc["rows"])
                if dis:
                    rows += self._escalate(bdir, dis, sc["rows"])
                audit.write_record(bdir, dict(batch=bid, provider=self.s.provider, model=self.s.model, escalation_model=self.s.escalation_model if dis else "",
                                              models_reported=sc["models_reported"], prompt_hash=sc["prompt_hash"]))
                state.write_json(bdir / "write_intent.json", {"batch": bid, "rows": rows, "answered": sum(1 for r in rows if r["answered"] and r["kind"] == "case"),
                                                              "at": time.strftime("%Y-%m-%d %H:%M:%S")})
                st = state.INTENT
            if st == state.INTENT:
                intent = state.read_json(bdir / "write_intent.json")
                try:
                    said = self._write_answers(self.s, bid, intent["rows"])
                except writer.WriterUnavailable as e:
                    self.writer_blocked.append(str(e))
                    return state.INTENT
                state.write_json(bdir / "written.json", {"batch": bid, "answered": intent["answered"], "writer": said, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
                self.out("  %s written: %d segment(s) answered by the checkers" % (bid, intent["answered"]))
                return state.WRITTEN
        except BatchFailed as e:
            state.fail_batch(bdir, str(e))
            self.out("  %s FAILED, it gives nothing: %s" % (bid, e))
            return state.FAILED
        return st

    def _escalate(self, bdir: Path, dis: List[dict], scored_rows: List[dict]) -> List[dict]:
        """The answer rows of the second stage (empty when it failed: the disputed cases then stay with a person)."""
        edir = bdir / "escalation"
        if (edir / "failed.json").is_file():
            return []
        if not (edir / "batch.json").is_file():
            shutil.rmtree(edir, ignore_errors=True)
            self.build_escalation(bdir, dis, scored_rows)
        try:
            if not (edir / "scored.json").is_file():
                recs = self.run_checkers(edir, ESC_ROLES, self.s.escalation_model, escalation=True)
                self.score_dir(edir, recs, self.s.escalation_model, scoring.STAGE_TWO)
            sc = state.read_json(edir / "scored.json")
        except BatchFailed as e:
            state.fail_batch(edir, str(e))
            self.out("  %s escalation FAILED, its %d disputed segment(s) stay for a person: %s" % (bdir.name, len(dis), e))
            return []
        ekey = state.read_json(edir / "key.json")
        self.out("  %s escalation %s: %d disputed, %d answered by the two" % (bdir.name, "PASSED" if sc["passed"] else "FAILED (gives nothing)", len(dis),
                                                                             sum(1 for r in sc["rows"] if r["answered"])))
        rows = scoring.answer_rows(bdir.name, ekey["items"], sc["rows"], scoring.STAGE_TWO, {k["item"]: k["first_stage_item"] for k in ekey["items"]})
        return [r for r in rows if r["kind"] == "case"]

    # ------------------------------------------------------------------ run
    def qualification_refusal(self) -> Optional[str]:
        for m in self.s.models():
            why = qualification.lapse(self.s, m)
            if why:
                return why
        return None

    def run(self, max_batches: Optional[int] = None, dry_run: bool = False) -> int:
        s = self.s
        limit = max_batches if max_batches is not None else s.max_batches_per_run
        if dry_run:
            return self._dry_run(limit)
        lock = state.RunLock(s.work)
        held = lock.take()
        if held:
            self.out("nothing done: %s" % held)
            return EXIT_OK
        run_id = time.strftime("%Y%m%d-%H%M%S")
        self.budget = cost.Budget(s, run_id)
        ended, code = "done", EXIT_OK
        try:
            why = settings_mod.refusal(s)
            if why:
                self.out("NOT RUN: %s" % why)
                return EXIT_REFUSED
            why = self.qualification_refusal()
            if why:
                self.out("NOT RUN: %s" % why)
                self.out(alarm.raise_alarm(s, alarm.QUALIFICATION, why))
                return EXIT_REFUSED
            self._clean_half_built(s.work)
            todo = [b for b in state.batch_dirs(s.work) if state.state_of(b) not in state.FINAL]
            if todo:
                self.out("unfinished batch(es) taken up first: %s" % ", ".join(b.name for b in todo))
            new = max(0, limit - len(todo))
            rows = queue.takeable(queue.open_segments(settings_mod.queue_dir(s), s.work, s.max_failed_tries)) if new else []
            wanted = min(new, -(-len(rows) // s.batch_cases)) if rows else 0
            fit = cost.batches_that_fit(s, wanted + len(todo))
            for line in cost.estimate_words(s, wanted + len(todo)):
                self.out(line)
            if fit < wanted + len(todo):
                self.out("the caps leave room for %d of %d batch(es)" % (fit, wanted + len(todo)))
                wanted = max(0, fit - len(todo))
                if fit == 0:
                    raise cost.CapReached("estimate", "the caps leave no room for a batch (the estimate for one is above what is left)")
            for b in todo:
                self.process(b)
            if wanted:
                ctl = controls_mod.Controls(controls_mod.pool(s.control_sources), s.work, seed=int(time.time()), pose_contains=s.pose_file_contains)
                for n in range(wanted):
                    self.budget.check()
                    cases = rows[n * s.batch_cases:(n + 1) * s.batch_cases]
                    bdir = self.build_batch(s.work, cases, ctl, s.batch_controls, "production")
                    if bdir is not None:
                        self.out("batch %s built: %d case(s), %d control(s)" % (bdir.name, len(cases), s.batch_controls))
                        self.process(bdir)
            if self.writer_blocked:
                ended, code = "answers not handed over", EXIT_WRITER
                self.out("ANSWERS READY BUT NOT HANDED OVER: %s" % self.writer_blocked[0])
        except cost.CapReached as e:
            ended, code = "cap reached: %s" % e.which, EXIT_CAP
            self.out("STOPPED BY A CAP: %s. Nothing new is started; the batch in flight is finished by the next run." % e)
            self.out(alarm.raise_alarm(s, alarm.CAP, str(e)))
        except qualification.QualificationLapsed as e:
            ended, code = "qualification lapsed", EXIT_REFUSED
            self.out("STOPPED: %s" % e)
            self.out(alarm.raise_alarm(s, alarm.QUALIFICATION, str(e)))
        except BatchFailed as e:
            ended, code = "not built", EXIT_REFUSED
            self.out("NOT RUN: %s" % e)
        except ProviderError as e:
            ended, code = "provider error: %s" % e.kind, EXIT_ERROR
            self.out("STOPPED, the provider gave no reply: %s. The batch in flight is finished by the next run." % e)
        finally:
            if self.budget.requests or ended != "done":
                self.budget.run_line(ended)
            self.out(self.budget.cost_words())
            lock.release()
        return code

    def _dry_run(self, limit: int) -> int:
        """Say what a run would do. No provider call, no file written, no lock taken."""
        s = self.s
        self.out("DRY RUN: no request is sent and nothing is written.")
        code = EXIT_OK
        why = settings_mod.refusal(s) or self.qualification_refusal()
        if why:
            self.out("a real run would be refused: %s" % why)
            code = EXIT_REFUSED
        todo = [b for b in state.batch_dirs(s.work) if state.state_of(b) not in state.FINAL]
        self.out("unfinished batches a run takes up first: %s" % (", ".join("%s (%s)" % (b.name, state.state_of(b)) for b in todo) or "none"))
        try:
            rows = queue.open_segments(settings_mod.queue_dir(s), s.work, s.max_failed_tries)
        except (FileNotFoundError, settings_mod.SettingsError) as e:
            self.out("the queue cannot be read: %s" % e)
            return EXIT_REFUSED
        for line in queue.plan_lines(rows, s.batch_cases, limit):
            self.out(line)
        take = queue.takeable(rows)
        wanted = min(max(0, limit - len(todo)), -(-len(take) // s.batch_cases)) if take else 0
        for line in cost.estimate_words(s, wanted + len(todo)):
            self.out(line)
        fit = cost.batches_that_fit(s, wanted + len(todo))
        if fit < wanted + len(todo):
            self.out("the caps leave room for %d of %d batch(es)" % (fit, wanted + len(todo)))
        return code

    # ------------------------------------------------------------------ qualify
    def qualify(self, model: Optional[str] = None, dry_run: bool = False) -> int:
        """Run the gate for ``model`` (default: the first-stage model): ``qualify_batches`` batches of 16 controls through the same loop,
        nothing written to the queue. The verdict is recorded for provider | model | prompt hash."""
        s = self.s
        model = model or s.model
        n_items = s.batch_cases + s.batch_controls
        if dry_run:
            self.out("DRY RUN: no request is sent and nothing is written.")
            why = settings_mod.refusal(s, need_enabled=False)
            if why:
                self.out("a real qualification would be refused: %s" % why)
            self.out("it would run %d batches of %d controls through three checkers of model %s (provider %s, prompt %s)"
                     % (s.qualify_batches, n_items, model, s.provider, prompts.prompt_hash(s)[:16]))
            self.out("controls in the pool: %d" % len(controls_mod.pool(s.control_sources)))
            for line in cost.estimate_words(s, s.qualify_batches):
                self.out(line)
            return EXIT_REFUSED if why else EXIT_OK
        lock = state.RunLock(s.work)
        held = lock.take()
        if held:
            self.out("nothing done: %s" % held)
            return EXIT_OK
        run_id = "qualify-" + time.strftime("%Y%m%d-%H%M%S")
        self.budget = cost.Budget(s, run_id)
        ended, code = "done", EXIT_OK
        try:
            why = settings_mod.refusal(s, need_enabled=False)
            if why is None and model not in s.prices:
                why = "checkers.prices has no price for model \"%s\"" % model
            if why:
                self.out("NOT RUN: %s" % why)
                return EXIT_REFUSED
            root = s.work / "qualify" / ("%s_%s" % (model.replace("/", "_").replace(":", "_"), prompts.prompt_hash(s)[:16]))
            self._clean_half_built(root)
            for line in cost.estimate_words(s, s.qualify_batches):
                self.out(line)
            ctl = controls_mod.Controls(controls_mod.pool(s.control_sources), root, seed=0, pose_contains=s.pose_file_contains)
            per_batch, reported, usage, ids = [], set(), cost.Usage(), []
            while True:
                dirs = state.batch_dirs(root)
                todo = [b for b in dirs if not (b / "scored.json").is_file() and not (b / "failed.json").is_file()]
                if not todo:
                    if len(dirs) >= s.qualify_batches:
                        break
                    self.budget.check()
                    b = self.build_batch(root, [], ctl, n_items, "qualification")
                    self.out("qualification batch %s built: %d controls" % (b.name, n_items))
                    todo = [b]
                for b in todo:
                    try:
                        recs = self.run_checkers(b, FIRST_ROLES, model, escalation=False, gate=True)
                        self.score_dir(b, recs, model, scoring.STAGE_THREE)
                    except BatchFailed as e:
                        state.fail_batch(b, str(e))
                        self.out("  %s: %s" % (b.name, e))
            for b in state.batch_dirs(root):
                sc = state.read_json(b / "scored.json")
                ids.append(b.name)
                for r in FIRST_ROLES:
                    rec = state.read_json(b / ("checker_%s.json" % r))
                    if rec:
                        reported.add(rec.get("model_reported") or "")
                        usage.add(cost.Usage(**rec["usage"]))
                if sc is None:
                    per_batch.append({"batch": b.name, "complete": False, "controls": n_items, "unanimous": 0, "agree": 0})
                else:
                    per_batch.append({"batch": b.name, "complete": True, "controls": sc["controls"], "unanimous": sc["controls_unanimous"], "agree": sc["controls_agree"]})
            verdict = qualification.judge(per_batch, s.qualify_threshold, s.qualify_batches)
            reported.discard("")
            if len(reported) > 1:
                verdict["passed"], verdict["why"] = False, "the provider reported more than one model during the gate: %s" % ", ".join(sorted(reported))
            qualification.save(s, model, verdict, sorted(reported)[0] if reported else "", usage.as_dict(), ids)
            self.out("QUALIFICATION %s for %s | %s | prompt %s: %d batches, %d controls, unanimous on %d, of which %d agree with the person (%.1f%%)%s"
                     % ("PASSED" if verdict["passed"] else "NOT PASSED", s.provider, model, prompts.prompt_hash(s)[:16], verdict["batches"], verdict["controls"],
                        verdict["unanimous"], verdict["agree"], 100 * verdict["rate"], "" if verdict["passed"] else " -- " + verdict["why"]))
            if verdict["passed"]:
                # the gate is closed: its batches are kept as the record and a later gate starts from new ones
                root.rename(root.with_name(root.name + "_" + time.strftime("%Y%m%d-%H%M%S")))
            else:
                root.rename(root.with_name(root.name + "_notpassed_" + time.strftime("%Y%m%d-%H%M%S")))
                code = EXIT_REFUSED
        except cost.CapReached as e:
            ended, code = "cap reached: %s" % e.which, EXIT_CAP
            self.out("STOPPED BY A CAP: %s. The gate goes on from where it stands at the next start." % e)
            self.out(alarm.raise_alarm(s, alarm.CAP, str(e)))
        except BatchFailed as e:
            ended, code = "not built", EXIT_REFUSED
            self.out("NOT RUN: %s" % e)
        except ProviderError as e:
            ended, code = "provider error: %s" % e.kind, EXIT_ERROR
            self.out("STOPPED, the provider gave no reply: %s. The gate goes on from where it stands at the next start." % e)
        finally:
            self.budget.run_line(ended)
            self.out(self.budget.cost_words())
            lock.release()
        return code

"""What a run costs: prices from the settings, a ledger on disk, caps per run and per day, an estimate before a run.

LEDGER (work_dir/ledger.jsonl, one JSON record per line, appended and flushed at once so a killed run loses nothing it spent):
    kind "request"   every provider request: date, run, batch, role, model, the four token counts, the money by the price table, request id
    kind "checker"   one finished checker: its totals (the estimate's measure)
    kind "run"       one run: how it ended, its totals

CAPS. Checked BEFORE every request; a request is never cut. Tokens count input + output + cache writes ("new tokens"); tokens read back from
the provider's prompt cache are counted in money at their own price, not against the token cap (a tool loop reads its own history from the
cache at every turn, which would make a token cap mean nothing). Day totals are the sum of today's request lines, whoever's run wrote them.

ASCII-only text.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from . import state
from .providers.base import Usage

# Before the ledger holds a finished checker: the gate measured about 215,000 tokens per checker (in an agent session, which does not report
# cache reads apart). The split and the cache-read figure are placeholders until the first real run is in the ledger.
SEED = {"input": 30_000, "output": 15_000, "cache_write": 170_000, "cache_read": 2_000_000}
SEED_ESCALATION_SHARE = 0.25          # escalation batches per first-stage batch
SEED_ESCALATION_SIZE = 0.25           # an escalation batch's size relative to a first-stage one


class CapReached(Exception):
    def __init__(self, which: str, words: str):
        super().__init__(words)
        self.which = which


def money(usage: Usage, price: Dict[str, float]) -> float:
    """Money for ``usage`` at ``price`` (per million tokens: input, output, cache_read, cache_write)."""
    return (usage.input * price["input"] + usage.output * price["output"] + usage.cache_read * price["cache_read"]
            + usage.cache_write * price["cache_write"]) / 1_000_000.0


def ledger_path(work_dir) -> Path:
    return Path(work_dir) / "ledger.jsonl"


def day_totals(work_dir, day: Optional[str] = None) -> Dict[str, float]:
    day = day or time.strftime("%Y-%m-%d")
    tokens, cash, reads = 0, 0.0, 0
    for r in state.read_lines(ledger_path(work_dir)):
        if r.get("kind") == "request" and r.get("date") == day:
            tokens += int(r.get("input", 0)) + int(r.get("output", 0)) + int(r.get("cache_write", 0))
            reads += int(r.get("cache_read", 0))
            cash += float(r.get("money", 0.0))
    return {"tokens": tokens, "money": cash, "cache_read": reads}


class Budget:
    """The run's spending. ``check`` before every request, ``spend`` after every reply."""

    def __init__(self, settings, run_id: str, write: bool = True):
        self.s, self.run_id, self.write = settings, run_id, write
        self.usage = Usage()
        self.money = 0.0
        day = day_totals(settings.work)
        self.day_tokens, self.day_money = day["tokens"], day["money"]
        self.requests = 0

    def check(self) -> None:
        s = self.s
        if self.usage.new_tokens >= s.cap_run_tokens:
            raise CapReached("run tokens", "the run's token cap is reached (%d of %d)" % (self.usage.new_tokens, s.cap_run_tokens))
        if self.money >= s.cap_run_money:
            raise CapReached("run money", "the run's money cap is reached (%.2f of %.2f)" % (self.money, s.cap_run_money))
        if self.day_tokens >= s.cap_day_tokens:
            raise CapReached("day tokens", "the day's token cap is reached (%d of %d)" % (self.day_tokens, s.cap_day_tokens))
        if self.day_money >= s.cap_day_money:
            raise CapReached("day money", "the day's money cap is reached (%.2f of %.2f)" % (self.day_money, s.cap_day_money))

    def spend(self, usage: Usage, model: str, batch: str, role: str, request_id: str = "") -> float:
        cash = money(usage, self.s.prices[model])
        self.usage.add(usage)
        self.money += cash
        self.day_tokens += usage.new_tokens
        self.day_money += cash
        self.requests += 1
        if self.write:
            state.append_line(ledger_path(self.s.work), dict(kind="request", date=time.strftime("%Y-%m-%d"), time=time.strftime("%H:%M:%S"),
                                                             run=self.run_id, batch=batch, role=role, model=model, money=round(cash, 6),
                                                             request_id=request_id, **usage.as_dict()))
        return cash

    def checker_line(self, batch: str, role: str, model: str, usage: Usage, ok: bool) -> None:
        if self.write:
            state.append_line(ledger_path(self.s.work), dict(kind="checker", date=time.strftime("%Y-%m-%d"), run=self.run_id, batch=batch, role=role,
                                                             model=model, ok=ok, money=round(money(usage, self.s.prices[model]), 6), **usage.as_dict()))

    def run_line(self, ended: str, extra: Optional[dict] = None) -> dict:
        line = dict(kind="run", date=time.strftime("%Y-%m-%d"), time=time.strftime("%H:%M:%S"), run=self.run_id, ended=ended,
                    requests=self.requests, money=round(self.money, 6), new_tokens=self.usage.new_tokens, **self.usage.as_dict())
        line.update(extra or {})
        if self.write:
            state.append_line(ledger_path(self.s.work), line)
        return line

    def cost_words(self) -> str:
        u = self.usage
        return ("cost of this run: %d request(s), %d new tokens (input %d, output %d, cache written %d), %d read from cache, estimated %.2f"
                % (self.requests, u.new_tokens, u.input, u.output, u.cache_write, u.cache_read, self.money))


def per_checker(work_dir, escalation: bool = False) -> Dict[str, float]:
    """Mean usage of one finished checker from the ledger (first-stage or escalation roles), the seed when there is none yet."""
    rows = [r for r in state.read_lines(ledger_path(work_dir)) if r.get("kind") == "checker" and r.get("ok")
            and str(r.get("role", "")).startswith("E") == escalation]
    if not rows:
        k = SEED_ESCALATION_SIZE if escalation else 1.0
        return dict({f: v * k for f, v in SEED.items()}, measured=0)
    return dict({f: sum(int(r.get(f, 0)) for r in rows) / len(rows) for f in SEED}, measured=len(rows))


def estimate(settings, n_batches: int) -> dict:
    """Tokens and money ``n_batches`` batches are expected to cost: three checkers each, plus the escalation share."""
    first, esc = per_checker(settings.work), per_checker(settings.work, escalation=True)
    as_usage = lambda d, k: Usage(input=int(d["input"] * k), output=int(d["output"] * k), cache_read=int(d["cache_read"] * k), cache_write=int(d["cache_write"] * k))
    u1 = as_usage(first, 3 * n_batches)
    u2 = as_usage(esc, 2 * n_batches * SEED_ESCALATION_SHARE)
    cash = (money(u1, settings.prices[settings.model]) if settings.model in settings.prices else float("nan")) \
        + (money(u2, settings.prices[settings.escalation_model]) if settings.escalation_model in settings.prices else float("nan"))
    return {"batches": n_batches, "new_tokens": u1.new_tokens + u2.new_tokens, "cache_read": u1.cache_read + u2.cache_read, "money": cash,
            "measured_checkers": int(first["measured"])}


def estimate_words(settings, n_batches: int) -> List[str]:
    e = estimate(settings, n_batches)
    day = day_totals(settings.work)
    basis = ("the mean of %d finished checker(s) in the ledger" % e["measured_checkers"]) if e["measured_checkers"] else \
        "the gate's 215,000 tokens per checker (no run in the ledger yet; cache reads are a placeholder)"
    return ["estimate for %d batch(es): about %d new tokens, %d read from cache, about %.2f in money (from %s)"
            % (n_batches, e["new_tokens"], e["cache_read"], e["money"], basis),
            "caps: run %d tokens / %.2f; day %d tokens / %.2f; spent today so far: %d tokens / %.2f"
            % (settings.cap_run_tokens, settings.cap_run_money, settings.cap_day_tokens, settings.cap_day_money, day["tokens"], day["money"])]


def batches_that_fit(settings, wanted: int) -> int:
    """How many of ``wanted`` batches the estimate lets start under the run and day caps (at least 0)."""
    day = day_totals(settings.work)
    n = wanted
    while n > 0:
        e = estimate(settings, n)
        if (e["new_tokens"] <= settings.cap_run_tokens and e["money"] <= settings.cap_run_money
                and day["tokens"] + e["new_tokens"] <= settings.cap_day_tokens and day["money"] + e["money"] <= settings.cap_day_money):
            break
        n -= 1
    return n

"""The checkers' run loop end to end with a provider that replays what the pilot's checkers did: pass, a failed control, short answers
completed when asked again, a dispute and its escalation, a killed run taken up again at every state without a second write, the caps, the
lock, every refusal, every cause of a lapsed qualification, the dry run, and that no review record is ever written."""
import json
import os
from pathlib import Path

import pytest

from mousereach.checkers import (EXIT_CAP, EXIT_OK, EXIT_REFUSED, EXIT_WRITER, cost, qualification, queue, state, writer)
from mousereach.checkers import settings as settings_mod
from mousereach.checkers.runner import Runner
from checkers_support import FIX, KEY_ENV, SECRET, Fakes, fake_looker_factory, make_batch, make_settings, qualify_ok


class Written:
    """Stands in for the checker-answers writer: writes the table as the real hand-over does, counts the calls."""

    def __init__(self, fail_first=0):
        self.calls, self.fail_first = [], fail_first

    def __call__(self, s, batch_id, rows):
        writer.write_table(s, batch_id, rows)
        if len(self.calls) < self.fail_first:
            self.calls.append((batch_id, "raised"))
            raise RuntimeError("killed in the writer")
        self.calls.append((batch_id, len(rows)))
        return {"taken": True}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path)
    qualify_ok(s)
    return s


def runner_for(s, fakes=None, written=None, lines=None):
    lines = lines if lines is not None else []
    return Runner(s, provider_factory=fakes or Fakes(s.work), looker_factory=fake_looker_factory, write_answers=written or Written(), out=lines.append), lines


def test_a_passed_batch_is_scored_and_its_answers_handed_over(env):
    b = make_batch(env.work, "b00006")
    w = Written()
    r, lines = runner_for(env, written=w)
    assert r.run() == EXIT_OK
    assert state.state_of(b) == state.WRITTEN
    assert w.calls == [("b00006", 16)]
    table = writer.table_path(env, "b00006").read_text(encoding="utf-8").splitlines()
    assert table[0].startswith("video,pellet_id,seg_start,seg_end,kind,batch,item")
    intent = state.read_json(b / "write_intent.json")
    assert intent["answered"] == 8 and sum(1 for x in intent["rows"] if x["kind"] == "control") == 8
    for role in ("W1", "W2", "W3"):
        rec = state.read_json(b / ("checker_%s.json" % role))
        assert rec["ok"] and len(rec["answers"]) == 16 and len(rec["looks"]) == len(FIX["batches"]["b00006"]["looks"][role])
        assert (b / "audit" / ("checker_%s_transcript.json" % role)).is_file()
    assert any("b00006 PASSED" in x for x in lines) and any(x.startswith("cost of this run") for x in lines)
    assert not env.work.joinpath("run.lock").exists()


def test_the_three_checkers_of_a_batch_send_the_same_first_request(env):
    make_batch(env.work, "b00007")
    fakes = Fakes(env.work)
    runner_for(env, fakes)[0].run()
    firsts = {x["first_hash"] for x in fakes.log}
    assert len(firsts) == 1
    first_turns = [x for x in fakes.log if x["turn"] == 0]
    assert [x["cached"] for x in first_turns] == [False, True, True]          # checkers 2 and 3 read the pictures from the cache


def test_a_wrong_control_fails_the_batch_and_it_gives_nothing(env):
    b = make_batch(env.work, "b00006")
    ctl = next(k["item"] for k in FIX["batches"]["b00006"]["key"] if k["kind"] == "control" and k["truth_outcome"] == "retrieved")

    def edit(batch, role, s):
        if role == "W2":
            s["answers"][ctl] = {"outcome": "displaced", "causal_reach": s["answers"][ctl]["causal_reach"], "reason": "wrong on purpose"}

    w = Written()
    r, lines = runner_for(env, Fakes(env.work, edit=edit), w)
    assert r.run() == EXIT_OK
    assert state.state_of(b) == state.FAILED and w.calls == []
    assert not (b / "write_intent.json").exists() and not writer.table_path(env, "b00006").exists()
    assert "control" in state.read_json(b / "failed.json")["why"]
    assert queue.history(env.work)[FIX["batches"]["b00006"]["key"][0]["pellet_id"] if FIX["batches"]["b00006"]["key"][0]["kind"] == "case" else
                                   next(k["pellet_id"] for k in FIX["batches"]["b00006"]["key"] if k["kind"] == "case")]["failed"] == 1


def test_short_answers_are_asked_for_once_and_only_the_missing_ones(env):
    b = make_batch(env.work, "b00009")
    fakes = Fakes(env.work, edit=lambda batch, role, s: {"hold_back": ["C03", "C11"]} if role == "W1" else None)
    assert runner_for(env, fakes)[0].run() == EXIT_OK
    assert state.state_of(b) == state.WRITTEN
    tr = json.loads((b / "audit" / "checker_W1_transcript.json").read_text(encoding="utf-8"))
    asks = [x["text"] for m in tr["messages"] if m["role"] == "user" for x in m["content"] if x.get("type") == "text" and x["text"].startswith("Rows are missing")]
    assert asks == ["Rows are missing for: C03, C11. Give them now with submit_answers (only these items)."]
    assert len(state.read_json(b / "checker_W1.json")["answers"]) == 16


def test_answers_still_missing_after_asking_fail_the_batch(env):
    b = make_batch(env.work, "b00009")
    w = Written()
    fakes = Fakes(env.work, edit=lambda batch, role, s: {"never": ["C05"]} if role == "W3" else None)
    assert runner_for(env, fakes, w)[0].run() == EXIT_OK
    assert state.state_of(b) == state.FAILED and w.calls == []
    assert "C05" in state.read_json(b / "failed.json")["why"]


def test_a_dispute_goes_to_two_stronger_checkers_with_controls_of_their_own(env):
    b = make_batch(env.work, "b00008")                       # the pilot's batch with one case the three did not agree on
    w = Written()
    fakes = Fakes(env.work)
    r, lines = runner_for(env, fakes, w)
    assert r.run() == EXIT_OK
    e = b / "escalation"
    ekey = state.read_json(e / "key.json")["items"]
    assert sum(1 for k in ekey if k["kind"] == "case") == 1 and sum(1 for k in ekey if k["kind"] == "control") >= 2
    ebatch = state.read_json(e / "batch.json")
    assert all("in_dispute" in i for i in ebatch["items"]) and "truth" not in json.dumps(ebatch) and "control" not in json.dumps(ebatch)
    assert [m for m in fakes.made if m[0] == "b00008e"] == [("b00008e", "E1", "model-b"), ("b00008e", "E2", "model-b")]
    intent = state.read_json(b / "write_intent.json")
    two = [x for x in intent["rows"] if x["stage"] == "two stronger agreed"]
    assert len(two) == 1 and two[0]["kind"] == "case" and two[0]["first_stage_item"] == "C12"
    assert two[0]["answered"] is False                         # as in the pilot: the two stronger checkers could not tell either
    assert intent["answered"] == 7 and state.state_of(b) == state.WRITTEN
    assert any("escalation PASSED: 1 disputed, 0 answered" in x for x in lines)


def test_an_escalation_that_agrees_answers_the_disputed_segment(env):
    b = make_batch(env.work, "b00008")
    key = {k["item"]: k for k in FIX["batches"]["b00008"]["key"]}

    def edit(batch, role, s):
        if batch.endswith("e"):
            ek = state.read_json(env.work / "batches" / "b00008" / "escalation" / "key.json")["items"]
            item = next(k["item"] for k in ek if k["kind"] == "case")
            s["answers"][item] = {"outcome": "displaced", "causal_reach": "R1", "reason": "both saw it"}

    assert runner_for(env, Fakes(env.work, edit=edit))[0].run() == EXIT_OK
    intent = state.read_json(b / "write_intent.json")
    two = [x for x in intent["rows"] if x["stage"] == "two stronger agreed"]
    assert two[0]["answered"] is True and two[0]["agreed"] is True and two[0]["outcome"] == "displaced"
    assert two[0]["reach_start"] == key["C12"]["reaches"][0][0] and intent["answered"] == 8


class Kill(Exception):
    pass


def _kill_after(n_requests):
    """A provider factory wrapper whose providers die at the n-th request of the run."""
    count = {"n": 0}

    def wrap(fakes):
        def factory(s, model, role, batch):
            p = fakes(s, model, role, batch)
            send = p.send

            def dying(*a, **k):
                count["n"] += 1
                if count["n"] == n_requests:
                    raise Kill()
                return send(*a, **k)

            p.send = dying
            return p
        return factory
    return wrap


@pytest.mark.parametrize("die_at", [1, 3, 6, 9, 12])
def test_a_run_killed_during_the_checkers_is_taken_up_and_written_once(env, die_at):
    b = make_batch(env.work, "b00010")
    w = Written()
    fakes = Fakes(env.work)
    r, _ = runner_for(env, _kill_after(die_at)(fakes), w)
    with pytest.raises(Kill):
        r.run()
    finished_before = sorted(p.name for p in b.glob("checker_*.json"))
    assert state.state_of(b) == state.BUILT and w.calls == []
    assert not env.work.joinpath("run.lock").exists()            # the lock is released on the way out
    fakes2 = Fakes(env.work)
    r2, lines = runner_for(env, fakes2, w)
    assert r2.run() == EXIT_OK
    assert any("unfinished batch(es) taken up first: b00010" in x for x in lines)
    assert state.state_of(b) == state.WRITTEN and w.calls == [("b00010", 16)]
    redone = sorted({"checker_%s.json" % role for _, role, _ in fakes2.made})
    assert not set(redone) & set(finished_before)                 # a finished checker is reused, never asked again
    assert len(redone) == 3 - len(finished_before)


def test_a_run_killed_between_scoring_and_writing_does_not_ask_or_write_twice(env):
    b = make_batch(env.work, "b00007")
    w = Written(fail_first=1)
    with pytest.raises(RuntimeError):
        runner_for(env, written=w)[0].run()
    assert state.state_of(b) == state.INTENT and not (b / "written.json").exists()
    fakes = Fakes(env.work)
    assert runner_for(env, fakes, w)[0].run() == EXIT_OK
    assert fakes.made == []                                       # no checker is asked again
    assert state.state_of(b) == state.WRITTEN and w.calls == [("b00007", "raised"), ("b00007", 16)]
    fakes3 = Fakes(env.work)
    assert runner_for(env, fakes3, w)[0].run() == EXIT_OK        # written is final: a third run touches nothing
    assert fakes3.made == [] and len(w.calls) == 2


def test_a_run_killed_after_scoring_goes_on_from_the_scored_file(env):
    b = make_batch(env.work, "b00008")
    fakes = Fakes(env.work)
    r, _ = runner_for(env, fakes)
    r.budget = cost.Budget(env, "t")
    recs = r.run_checkers(b, ("W1", "W2", "W3"), env.model, escalation=False)
    r.score_dir(b, recs, env.model, "three agreed")
    assert state.state_of(b) == state.SCORED
    fakes2 = Fakes(env.work)
    w = Written()
    assert runner_for(env, fakes2, w)[0].run() == EXIT_OK
    assert [m[1] for m in fakes2.made] == ["E1", "E2"] and state.state_of(b) == state.WRITTEN and len(w.calls) == 1


def test_when_this_mousereach_has_no_writer_the_table_is_ready_and_the_batch_waits(env):
    b = make_batch(env.work, "b00006")
    lines = []
    r = Runner(env, provider_factory=Fakes(env.work), looker_factory=fake_looker_factory, out=lines.append)      # the real writer module
    assert r.run() == EXIT_WRITER
    assert state.state_of(b) == state.INTENT and writer.table_path(env, "b00006").is_file()
    assert any(x.startswith("ANSWERS READY BUT NOT HANDED OVER") for x in lines)


def test_the_run_cap_stops_cleanly_with_a_ledger_line_and_an_alarm(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path, cap_run_tokens=8000)
    qualify_ok(s)
    monkeypatch.setattr(cost, "SEED", {"input": 100, "output": 100, "cache_write": 100, "cache_read": 100})
    b1, b2 = make_batch(s.work, "b00006"), make_batch(s.work, "b00007")
    w = Written()
    r, lines = runner_for(s, written=w)
    assert r.run() == EXIT_CAP
    assert any(x.startswith("STOPPED BY A CAP: the run's token cap is reached") for x in lines)
    alarm_text = Path(s.alarm_file).read_text(encoding="ascii")
    assert "| mousereach-checkers | ALARM | cap-reached |" in alarm_text
    runs = [x for x in state.read_lines(cost.ledger_path(s.work)) if x["kind"] == "run"]
    assert len(runs) == 1 and runs[0]["ended"] == "cap reached: run tokens" and runs[0]["new_tokens"] >= 8000
    assert state.state_of(b2) == state.BUILT and not s.work.joinpath("run.lock").exists()
    s2 = make_settings(tmp_path)                                  # the cap lifted: the next run finishes what was in flight
    assert runner_for(s2, written=w)[0].run() == EXIT_OK
    assert state.state_of(b1) == state.WRITTEN and state.state_of(b2) == state.WRITTEN
    assert sorted(c[0] for c in w.calls) == ["b00006", "b00007"]


def test_the_day_cap_counts_what_earlier_runs_spent_today(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path, cap_day_money=0.5)
    qualify_ok(s)
    monkeypatch.setattr(cost, "SEED", {"input": 1, "output": 1, "cache_write": 1, "cache_read": 1})
    import time
    state.append_line(cost.ledger_path(s.work), dict(kind="request", date=time.strftime("%Y-%m-%d"), input=10, output=10, cache_write=0, cache_read=0, money=0.6))
    b = make_batch(s.work, "b00006")
    fakes = Fakes(s.work)
    r, lines = runner_for(s, fakes)
    assert r.run() == EXIT_CAP and fakes.log == []                # not one request is sent
    assert any("the day's money cap is reached" in x or "the caps leave no room" in x for x in lines)
    assert state.state_of(b) == state.BUILT


def test_two_runs_never_overlap(env):
    import socket
    make_batch(env.work, "b00006")
    env.work.mkdir(parents=True, exist_ok=True)
    (env.work / "run.lock").write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "start": "now"}), encoding="utf-8")
    fakes = Fakes(env.work)
    r, lines = runner_for(env, fakes)
    assert r.run() == EXIT_OK and fakes.log == []
    assert lines and lines[0].startswith("nothing done: another run holds the lock")
    assert (env.work / "run.lock").exists()                       # the other run's lock is left alone
    (env.work / "run.lock").write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": socket.gethostname(), "start": "long ago"}), encoding="utf-8")
    assert runner_for(env)[0].run() == EXIT_OK                    # a lock whose run is dead is stale
    assert state.state_of(env.work / "batches" / "b00006") == state.WRITTEN


@pytest.mark.parametrize("change, words", [
    (dict(enabled=False), "switched off"),
    (dict(provider="openai_compat"), "not in checkers.allowed_providers"),
    (dict(prices={"model-a": {"input": 1, "output": 1, "cache_read": 1, "cache_write": 1}}), "no price for model \"model-b\""),
])
def test_refusals_are_plain_and_send_nothing(tmp_path, monkeypatch, change, words):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path, **change)
    make_batch(s.work, "b00006")
    fakes = Fakes(s.work)
    r, lines = runner_for(s, fakes)
    assert r.run() == EXIT_REFUSED and fakes.log == []
    assert lines[0].startswith("NOT RUN: ") and words in lines[0]


def test_a_missing_key_is_a_plain_error(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    s = make_settings(tmp_path)
    qualify_ok(s)
    make_batch(s.work, "b00006")
    fakes = Fakes(s.work)
    r, lines = runner_for(s, fakes)
    assert r.run() == EXIT_REFUSED and fakes.log == []
    assert "the environment variable %s" % KEY_ENV in lines[0] and "is not set" in lines[0]


def _files_text(root: Path) -> str:
    out = []
    for p in root.rglob("*"):
        if p.is_file():
            out.append(p.read_bytes().decode("latin-1"))
    return "\n".join(out)


def test_the_key_is_in_no_file_and_no_line(env, tmp_path):
    make_batch(env.work, "b00008")
    r, lines = runner_for(env)
    assert r.run() == EXIT_OK
    assert SECRET not in "\n".join(lines) and SECRET not in _files_text(tmp_path)


def test_a_checker_sees_item_ids_only(env):
    b = make_batch(env.work, "b00006")
    runner_for(env)[0].run()
    text = (b / "audit" / "checker_W1_transcript.json").read_text(encoding="utf-8")
    for k in FIX["batches"]["b00006"]["key"]:
        assert k["video"] not in text and k["pellet_id"] not in text
    assert "truth" not in text and "control" not in text.lower()


# ------------------------------------------------------------------ qualification
def test_no_qualification_no_run_and_an_alarm(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path)
    make_batch(s.work, "b00006")
    fakes = Fakes(s.work)
    r, lines = runner_for(s, fakes)
    assert r.run() == EXIT_REFUSED and fakes.log == []
    assert "no passed qualification" in lines[0]
    assert "ALARM | qualification-lapsed" in Path(s.alarm_file).read_text(encoding="ascii")


def test_a_changed_prompt_or_model_has_no_qualification(env, tmp_path):
    assert qualification.lapse(env, "model-a") is None
    other = make_settings(tmp_path, max_looks_per_item=7)         # a look limit is part of the prompt hash
    assert "no passed qualification" in qualification.lapse(other, "model-a")
    assert "no passed qualification" in qualification.lapse(env, "model-c")
    moved = make_settings(tmp_path, provider="openai_compat", allowed_providers=["anthropic", "openai_compat"])
    assert "no passed qualification" in qualification.lapse(moved, "model-a")


def test_an_old_qualification_has_lapsed(env):
    recs = qualification.records(env)
    for k in recs:
        recs[k]["at"] -= 91 * 86400
    state.write_json(qualification.path(env), recs)
    assert "91 days old (limit 90)" in qualification.lapse(env, "model-a")


def test_a_provider_reporting_another_model_lapses_the_qualification_mid_run(env):
    b = make_batch(env.work, "b00006")
    fakes = Fakes(env.work, reported={"model-a": "model-a-20270101"})
    w = Written()
    r, lines = runner_for(env, fakes, w)
    assert r.run() == EXIT_REFUSED
    assert len(fakes.log) == 1 and w.calls == [] and state.state_of(b) == state.BUILT
    assert any("the provider now reports model \"model-a-20270101\"" in x for x in lines)
    assert "qualification-lapsed" in Path(env.alarm_file).read_text(encoding="ascii")
    fakes2 = Fakes(env.work)
    assert runner_for(env, fakes2)[0].run() == EXIT_REFUSED and fakes2.log == []       # it stays lapsed until the gate is passed again


def test_controls_drifting_below_the_gate_lapse_the_qualification(env):
    import time
    for n in range(env.drift_window):
        d = env.work / "batches" / ("b%05d" % (n + 1))
        d.mkdir(parents=True)
        state.write_json(d / "batch.json", {"id": d.name, "items": []})
        state.write_json(d / "scored.json", {"qualification_key": qualification.key_of(env, "model-a"), "scored_at": time.time() + 1,
                                             "controls": 8, "controls_unanimous": 8, "controls_agree": 7 if n < 3 else 8})
    assert "37 of 40 unanimous control answers agree" in qualification.lapse(env, "model-a")
    state.write_json(env.work / "batches" / "b00001" / "scored.json", {"qualification_key": qualification.key_of(env, "model-a"), "scored_at": time.time() + 1,
                                                                       "controls": 8, "controls_unanimous": 8, "controls_agree": 8})
    assert qualification.lapse(env, "model-a") is None           # 38 of 40 is 95 percent: the gate holds


def test_the_gate_verdict():
    ok = [{"batch": "b%d" % i, "complete": True, "controls": 16, "unanimous": 16, "agree": 16} for i in range(5)]
    assert qualification.judge(ok, 0.95, 5)["passed"]
    assert "only 4 of 5 batches" in qualification.judge(ok[:4], 0.95, 5)["why"]
    miss = [dict(ok[0], complete=False)] + ok[1:]
    assert "an answer was missing" in qualification.judge(miss, 0.95, 5)["why"]
    low = [dict(b, agree=15) for b in ok]
    v = qualification.judge(low, 0.95, 5)
    assert not v["passed"] and "75 of 80" in v["why"]
    assert qualification.judge([dict(b, unanimous=0, agree=0) for b in ok], 0.95, 5)["passed"] is False


# ------------------------------------------------------------------ dry run, review records, queue order
def _snapshot(root: Path):
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_a_dry_run_sends_nothing_and_writes_nothing(env, tmp_path):
    make_batch(env.work, "b00006")
    before = _snapshot(tmp_path)
    fakes = Fakes(env.work)
    r, lines = runner_for(env, fakes)
    assert r.run(dry_run=True) == EXIT_OK
    assert fakes.log == [] and fakes.made == [] and _snapshot(tmp_path) == before
    assert lines[0].startswith("DRY RUN") and any("unfinished batches a run takes up first: b00006 (built)" in x for x in lines)
    assert any(x.startswith("estimate for 1 batch(es)") for x in lines)
    assert r.qualify(dry_run=True) == EXIT_OK and _snapshot(tmp_path) == before and fakes.log == []


def test_no_review_record_is_ever_written(env, tmp_path):
    for name in ("b00006", "b00008"):
        make_batch(env.work, name)
    runner_for(env)[0].run()
    names = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    assert names and not [n for n in names if "causal_review" in n or "ground_truth" in n or n.endswith("_pellet_outcomes.json")]
    import mousereach.checkers as pkg
    src = "\n".join(p.read_text(encoding="utf-8") for p in Path(pkg.__file__).parent.rglob("*.py"))
    for writer_call in ("write_review(", "save_unified_gt(", "triage_record("):
        assert writer_call not in src


def test_queue_order_keeps_the_priority_order_and_takes_bench_held_last(tmp_path, monkeypatch):
    rows = {"v1": [dict(pellet_id="v1|10", bench=True, skip=""), dict(pellet_id="v1|500", bench=False, skip="")],
            "v2": [dict(pellet_id="v2|10", bench=False, skip="")],
            "v3": [dict(pellet_id="v3|10", bench=False, skip="a review window holds this video")]}
    monkeypatch.setattr(queue, "open_of_video", lambda b: [dict(r, video=b.name, sf=1, ef=2, reason="x") for r in rows[b.name]])
    got = queue.open_segments(tmp_path, bundles=[tmp_path / "v2", tmp_path / "v1", tmp_path / "v3"])
    assert [r["pellet_id"] for r in got] == ["v2|10", "v1|500", "v3|10", "v1|10"]
    assert [r["pellet_id"] for r in queue.takeable(got)] == ["v2|10", "v1|500", "v1|10"]


def test_a_segment_in_an_unfinished_batch_or_failed_too_often_is_not_taken_again(env, monkeypatch):
    fb = FIX["batches"]["b00006"]
    case = next(k for k in fb["key"] if k["kind"] == "case")
    b = make_batch(env.work, "b00006")
    monkeypatch.setattr(queue, "open_of_video", lambda bundle: [dict(pellet_id=case["pellet_id"], video=bundle.name, sf=1, ef=2, reason="x", bench=False, skip="")])
    look = lambda: queue.open_segments(env.work, env.work, 2, bundles=[env.work / "v"])[0]["skip"]
    assert look() == "an unfinished batch carries this segment"
    state.fail_batch(b, "test")
    assert look() == ""                                            # one failed batch: it may be tried once more
    state.fail_batch(make_batch(env.work, "b00007", "b00006"), "test")
    assert look() == "it sat in 2 failed batch(es): left for a person"


def test_qualify_runs_the_gate_through_the_same_loop_and_records_it(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)
    s = make_settings(tmp_path, enabled=False)                    # the gate runs before the checkers are switched on
    names = sorted(FIX["batches"])
    made = []

    def build(self, root, cases, ctl, n_controls, purpose):
        assert cases == [] and n_controls == 16 and purpose == "qualification"
        bid = state.next_batch_id(root)
        made.append(bid)
        b = make_batch(root, bid, names[len(made) - 1], purpose)
        key = state.read_json(b / "key.json")
        for k in key["items"]:                                     # a gate batch holds controls only
            if k["kind"] == "case":
                a = FIX["batches"][names[len(made) - 1]]["answers"]["W1"][k["item"]]
                k.update(kind="control", truth_outcome=a["outcome"], truth_reach=a["causal_reach"] if a["outcome"] != "untouched" else "none")
        state.write_json(b / "key.json", key)
        return b

    monkeypatch.setattr(Runner, "build_batch", build)
    fix_of = {"b%05d" % (i + 1): n for i, n in enumerate(names)}
    lines = []
    w = Written()
    r = Runner(s, provider_factory=Fakes(s.work / "nowhere", fix_of=fix_of), looker_factory=fake_looker_factory, write_answers=w, out=lines.append)
    assert r.qualify() == EXIT_OK
    assert len(made) == 5 and w.calls == []                      # nothing is handed to the writer by a gate
    rec = qualification.record_of(s, "model-a")
    assert rec["passed"] and rec["batches"] == 5 and rec["controls"] == 80 and rec["model_reported"] == "model-a"
    assert rec["agree"] == rec["unanimous"] >= 79 and rec["prompt_hash"] == qualification.key_of(s, "model-a").split("|")[2]
    assert any(x.startswith("QUALIFICATION PASSED for anthropic | model-a") for x in lines)
    assert qualification.lapse(s, "model-a") is None and "no passed qualification" in qualification.lapse(s, "model-b")

"""The processing watcher works through ready items between two scans.

WHY: the loop ran its whole scan phase (re-pose adoption, posed discovery, the
review return, claims) before EVERY work item. Measured on a processing node
with a backlog, 62% of the time went to scans, 5% to the items' own steps, and
a video that ends filed took two cycles (its steps, then its filing), so two
scans. Now, after one scan, the processing role keeps working through the items
that are ready (same pick, same handler, same guards) until nothing is ready,
watcher.drain_seconds have passed since the scan, a stop or a pause is seen, or
an item accomplishes nothing; then it scans again.

WHAT MUST HOLD:
  * N ready items are done in the same order and to the same end state as N
    single cycles would do them, with one scan instead of N;
  * the budget ends a drain, and the scan comes round again after it;
  * a stop flag or a pause flag seen between two items ends the drain between
    them (the item in hand is finished, the next is not started);
  * an item that accomplishes nothing, or raises, ends the drain through the
    loop's own back-off, as for the first item of a cycle;
  * drain_seconds 0 is the loop as it was: one scan per item;
  * the graphics-card role (DLCOrchestrator, mode dlc_pc) does not drain, at
    all: the same one scan per item whatever watcher.drain_seconds says.

Time is a fake clock (a 1 s step costs 1 fake second); tmp_path only; items are
invented ids; no database is opened.
"""
import threading
import time as real_time
from types import SimpleNamespace

import pytest

import mousereach.watcher.orchestrator as orch
from mousereach.config import DEFAULT_DRAIN_SECONDS, WatcherConfig
from mousereach.watcher import standalone
from mousereach.watcher.orchestrator import (
    BaseOrchestrator, DLCOrchestrator, ProcessingOrchestrator)

STEP_S = 1.0       # what one item costs on the fake clock
SCAN_S = 10.0      # what one scan phase costs


class FakeClock:
    """monotonic() and sleep() on a clock only the test moves. Everything else
    of the time module is the real one."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def advance(self, seconds):
        self.now += seconds

    def __getattr__(self, name):
        return getattr(real_time, name)


class Harness:
    """One orchestrator whose scan, pick and dispatch are scripted.

    ``queue`` is the list of ready items (dicts with 'type' and 'id'); the pick
    takes the first, so the order they are done in is the order they were
    picked in. ``state`` is the end state a handler leaves: the ids done, in
    order. The loop is ended by the pick that finds the queue empty."""

    def __init__(self, cls, tmp_path, monkeypatch, drain_seconds, n_items=0,
                 mode="processing_server"):
        self.clock = FakeClock()
        monkeypatch.setattr(orch, "time", self.clock)
        monkeypatch.setattr(orch, "require_processing_root", lambda: tmp_path)
        self.root = tmp_path
        self.event = threading.Event()
        self.log = []                     # ('scan',) / ('pick', id) / ('item', id)
        self.done = []                    # the end state: ids, in order done
        self.queue = [{"type": "pipeline", "id": "V%02d" % i} for i in range(n_items)]
        self.fail = {}                    # id -> False (accomplishes nothing) or an exception
        self.waits = []                   # poll-interval waits the loop asked for
        self.on_item = {}                 # id -> callable run inside that item
        self.dispatched = []              # (id, type) as the handler received them
        self.stay_once = set()            # ids whose handler returns True but leaves the row pickable once

        o = object.__new__(cls)
        o.db = SimpleNamespace(clear_errors_on_archived=lambda: 0)
        o.config = SimpleNamespace(poll_interval_seconds=0.001,
                                   drain_seconds=drain_seconds, mode=mode)
        o.shutdown = lambda: None
        o._reclaim_orphaned_work = lambda: {}
        o._maybe_review_reprocess_scan = lambda *a, **k: None
        o._start_stop_watchdog = lambda: None
        o._report_node_status = lambda *a, **k: None
        o._share_available = lambda max_age=0.0: True
        o._is_paused = lambda: (tmp_path / "watcher_paused.flag").exists()
        o._scan_phase = self._scan
        o._get_next_work_item = self._pick
        o._dispatch_guarded = self._dispatch
        self.o = o

        real_wait = self.event.wait

        def wait(timeout=None):
            self.waits.append(timeout)
            return real_wait(timeout=0)
        self.event.wait = wait

    # -- the scripted parts --------------------------------------------------
    def _scan(self):
        self.log.append(("scan",))
        self.clock.advance(SCAN_S)

    def _pick(self):
        if not self.queue:
            self.log.append(("pick", None))
            self.event.set()
            return None
        item = self.queue[0]
        self.log.append(("pick", item["id"]))
        return item

    def _dispatch(self, work):
        if work["id"] in self.stay_once:
            self.stay_once.discard(work["id"])    # handled, but the row did not move on
        else:
            self.queue.pop(0)
        self.log.append(("item", work["id"]))
        self.dispatched.append((work["id"], work["type"]))
        self.clock.advance(STEP_S)
        hook = self.on_item.get(work["id"])
        if hook:
            hook()
        outcome = self.fail.get(work["id"], True)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is False:
            return False
        self.done.append(work["id"])
        return True

    # -- running and reading --------------------------------------------------
    def run(self):
        finished = []
        t = threading.Thread(
            target=lambda: (self.o.run(self.event), finished.append(1)), daemon=True)
        t.start()
        t.join(20)
        assert finished == [1], "the loop did not exit"
        return self

    def scans(self):
        return sum(1 for e in self.log if e == ("scan",))

    def items(self):
        return [e[1] for e in self.log if e[0] == "item"]


def processing(tmp_path, monkeypatch, drain_seconds=DEFAULT_DRAIN_SECONDS, n_items=0):
    return Harness(ProcessingOrchestrator, tmp_path, monkeypatch, drain_seconds, n_items)


# ------------------------------------------------------------ same as N cycles

def test_n_ready_items_in_one_drain_do_what_n_single_cycles_do(tmp_path, monkeypatch):
    before = processing(tmp_path, monkeypatch, drain_seconds=0, n_items=7)
    # Mixed work types, picked in the order the real pick would give them.
    kinds = ["archive", "pipeline", "intake", "pipeline", "archive", "reprocess", "pipeline"]
    for item, kind in zip(before.queue, kinds):
        item["type"] = kind
    before.run()

    after = processing(tmp_path, monkeypatch, drain_seconds=300, n_items=7)
    for item, kind in zip(after.queue, kinds):
        item["type"] = kind
    after.run()

    assert before.items() == after.items() == ["V%02d" % i for i in range(7)]
    assert before.done == after.done, "the end state differs"
    assert before.queue == after.queue == []
    # Every item reached the one dispatch as the work it was picked as.
    assert before.dispatched == after.dispatched == list(zip(after.items(), kinds))
    assert before.scans() == 8, "one scan before each item and one that found nothing"
    assert after.scans() == 1, "one scan, then the items back to back"


def test_a_filed_video_has_both_its_halves_in_one_drain(tmp_path, monkeypatch):
    """The two cycles a filed video took (its steps; then its filing, the next
    pick) are two picks of one drain, in the same order, with one scan."""
    h = processing(tmp_path, monkeypatch)
    h.queue = [{"type": "pipeline", "id": "V00"}]
    steps = []
    real_dispatch = h.o._dispatch_guarded

    def dispatch(work):
        ok = real_dispatch(work)
        if work["type"] == "pipeline":
            h.queue.insert(0, {"type": "archive", "id": work["id"]})  # now 'processed'
        steps.append(work["type"])
        return ok
    h.o._dispatch_guarded = dispatch
    h.run()
    assert steps == ["pipeline", "archive"]
    assert h.scans() == 1


# ------------------------------------------------------------------- the budget

def test_the_budget_ends_a_drain_and_the_scan_comes_round_again(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, drain_seconds=30, n_items=100).run()
    # The budget runs from the END of the scan: 30 items of 1 s fit, the 31st
    # pick sees 30 s used. So 30 items a scan: 4 scans for 100 items.
    per_scan = []
    for e in h.log:
        if e == ("scan",):
            per_scan.append(0)
        elif e[0] == "item":
            per_scan[-1] += 1
    assert per_scan == [30, 30, 30, 10], per_scan   # the last drain ran out of items
    assert h.items() == ["V%02d" % i for i in range(100)]


def test_an_item_running_when_the_budget_ends_is_finished(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, drain_seconds=5, n_items=20)
    h.on_item["V02"] = lambda: h.clock.advance(100)       # one long item, e.g. a filing
    h.run()
    assert h.items() == ["V%02d" % i for i in range(20)], "no item was cut off or lost"
    assert h.done == h.items()
    # V02 ran inside the first drain and ate the rest of its budget.
    first_scan_items = []
    for e in h.log[1:]:
        if e == ("scan",):
            break
        if e[0] == "item":
            first_scan_items.append(e[1])
    assert first_scan_items == ["V00", "V01", "V02"]


def test_a_scan_that_takes_long_does_not_use_up_the_budget(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, drain_seconds=20, n_items=40)
    monkeypatch.setattr(h, "_scan", lambda: (h.log.append(("scan",)), h.clock.advance(500)))
    h.o._scan_phase = h._scan
    h.run()
    per_scan = []
    for e in h.log:
        if e == ("scan",):
            per_scan.append(0)
        elif e[0] == "item":
            per_scan[-1] += 1
    assert per_scan == [20, 20, 0], per_scan      # the last scan found nothing


def test_synthetic_run_before_and_after(tmp_path, monkeypatch, capsys):
    """The measurement asked for: 400 ready items, a 1 s step, a 10 s scan, on
    the fake clock. Printed so a run with -s shows it; asserted so it holds."""
    n = 400
    before = processing(tmp_path, monkeypatch, drain_seconds=0, n_items=n)
    t0 = before.clock.now
    before.run()
    took_before = before.clock.now - t0

    after = processing(tmp_path, monkeypatch, drain_seconds=300, n_items=n)
    t0 = after.clock.now
    after.run()
    took_after = after.clock.now - t0

    print("synthetic %d items, step %.0f s, scan %.0f s: before %.0f s (%d scans, %.1f items/h "
          "per 3600 s), after %.0f s (%d scans)"
          % (n, STEP_S, SCAN_S, took_before, before.scans(),
             n * 3600.0 / took_before, took_after, after.scans()))
    assert before.scans() == n + 1 and took_before == n * (STEP_S + SCAN_S) + SCAN_S
    assert after.scans() == 2            # 300 items, a scan, the last 100
    assert took_after == n * STEP_S + 2 * SCAN_S
    assert after.items() == before.items()


# ---------------------------------------------------------- stop flag and pause

def test_a_stop_flag_seen_mid_drain_ends_it_between_two_items(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=10)
    h.on_item["V02"] = lambda: (tmp_path / "watcher_stop.flag").write_text("stop", encoding="ascii")
    h.run()
    assert h.items() == ["V00", "V01", "V02"], "the item in hand finished, none after it"
    assert h.done == ["V00", "V01", "V02"]
    assert h.scans() == 1
    assert len(h.queue) == 7, "the rest stays ready for the next start"
    assert ("pick", "V03") not in h.log, "not even picked after the stop"


def test_a_stop_flag_that_was_there_before_the_drain_starts_no_second_item(
        tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=10)
    h.on_item["V00"] = lambda: (tmp_path / "watcher_stop.flag").write_text("stop", encoding="ascii")
    h.run()
    assert h.items() == ["V00"]


def test_a_pause_seen_mid_drain_ends_it_and_the_loop_waits(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=10)
    h.on_item["V01"] = lambda: (tmp_path / "watcher_paused.flag").write_text("p", encoding="ascii")
    paused_turns = []
    h.o._while_paused = lambda: paused_turns.append(1)
    # While paused the loop does no scan and no pick: let it see the pause once,
    # then end the test by shutting the loop down.
    h.o._while_paused = lambda: (paused_turns.append(1), h.event.set())
    h.run()
    assert h.items() == ["V00", "V01"], "the item in hand finished, none after it"
    assert paused_turns == [1], "the top of the loop handled the pause as it always did"
    assert h.scans() == 1, "no scan while paused"


def test_a_shared_drive_that_goes_away_mid_drain_ends_it(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=10)
    gone = []
    h.o._share_available = lambda max_age=0.0: not gone
    h.on_item["V03"] = lambda: (gone.append(1), h.event.set())
    h.run()
    assert h.items() == ["V00", "V01", "V02", "V03"]


# ------------------------------------------------------ failing and raising items

def test_an_item_that_accomplishes_nothing_ends_the_drain_with_the_back_off(
        tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.fail["V02"] = False
    h.run()
    assert h.items() == ["V00", "V01", "V02", "V03", "V04", "V05"]
    first = []
    for e in h.log:
        if e == ("scan",) and first:
            break
        if e == ("scan",):
            first.append(1)
        elif e[0] == "item":
            first.append(e[1])
    assert first[1:] == ["V00", "V01", "V02"], "the failed item was the last of its drain"
    assert h.scans() >= 2, "a scan comes round after the failure, as it did after any failure"
    assert 0.001 in h.waits, "the loop waited its poll interval after the failure"


def test_an_item_that_raises_leaves_through_the_loops_own_handler(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.fail["V02"] = RuntimeError("invented failure")
    h.run()
    assert h.items() == ["V00", "V01", "V02", "V03", "V04", "V05"]
    scans_before_v03 = [e for e in h.log[:h.log.index(("item", "V03"))] if e == ("scan",)]
    assert len(scans_before_v03) == 2, "the loop scanned again before the next item"
    assert h.done == ["V00", "V01", "V03", "V04", "V05"]


# ------------------------------------------------------------ drain_seconds = 0

def test_drain_seconds_zero_is_the_loop_as_it_was(tmp_path, monkeypatch, caplog):
    h = processing(tmp_path, monkeypatch, drain_seconds=0, n_items=5)
    with caplog.at_level("INFO"):
        h.run()
    assert h.log == [("scan",), ("pick", "V00"), ("item", "V00"),
                     ("scan",), ("pick", "V01"), ("item", "V01"),
                     ("scan",), ("pick", "V02"), ("item", "V02"),
                     ("scan",), ("pick", "V03"), ("item", "V03"),
                     ("scan",), ("pick", "V04"), ("item", "V04"),
                     ("scan",), ("pick", None)]
    assert [r.getMessage() for r in caplog.records if "Drain:" in r.getMessage()] == ["Drain: off"]


def test_a_missing_or_odd_setting_reads_as_the_default_or_off():
    def budget(**cfg):
        o = object.__new__(ProcessingOrchestrator)
        o.config = SimpleNamespace(**cfg)
        return o._drain_budget_seconds()
    assert budget() == DEFAULT_DRAIN_SECONDS == 300.0
    assert budget(drain_seconds=0) == 0.0
    assert budget(drain_seconds=-5) == 0.0
    assert budget(drain_seconds=45) == 45.0
    assert budget(drain_seconds=None) == DEFAULT_DRAIN_SECONDS
    assert budget(drain_seconds="soon") == 0.0


def test_the_setting_is_read_from_the_watcher_section():
    assert WatcherConfig({}).drain_seconds == 300.0
    assert WatcherConfig({"drain_seconds": 0}).drain_seconds == 0.0
    assert WatcherConfig({"drain_seconds": 120}).drain_seconds == 120.0
    assert WatcherConfig({"drain_seconds": "abc"}).drain_seconds == 0.0
    assert WatcherConfig({"drain_seconds": -1}).drain_seconds == 0.0
    assert WatcherConfig({"drain_seconds": 90}).to_dict()["drain_seconds"] == 90.0
    assert WatcherConfig(WatcherConfig({"drain_seconds": 90}).to_dict()).drain_seconds == 90.0


# ------------------------------------------------------------- the GPU role

def test_a_dlc_pc_node_runs_one_item_per_scan_whatever_the_setting_says(
        tmp_path, monkeypatch):
    """What a dlc_pc node executes: the loop of BaseOrchestrator.run with a
    budget of 0, so the drain is never entered and the pick is made once per
    cycle, after one scan."""
    h = Harness(DLCOrchestrator, tmp_path, monkeypatch, drain_seconds=300,
                n_items=6, mode="dlc_pc")
    drains = []
    real = h.o._drain_ready_work
    h.o._drain_ready_work = lambda *a, **k: (drains.append(1), real(*a, **k))[1]
    h.run()
    assert h.log == [e for i in range(6)
                     for e in (("scan",), ("pick", "V%02d" % i), ("item", "V%02d" % i))
                     ] + [("scan",), ("pick", None)]
    assert h.o._drain_budget_seconds() == 0.0
    assert len(drains) == 6, "the loop asks the drain after each item; it answers at once"


def test_only_the_processing_role_has_a_budget(tmp_path, monkeypatch):
    assert DLCOrchestrator._drain_budget_seconds is BaseOrchestrator._drain_budget_seconds
    assert ProcessingOrchestrator._drain_budget_seconds is not BaseOrchestrator._drain_budget_seconds
    cfg = WatcherConfig({"mode": "dlc_pc", "drain_seconds": 300, "also_process": True})
    node = object.__new__(DLCOrchestrator)
    node.config = cfg
    assert node._drain_budget_seconds() == 0.0, "also_process does not make a pose node drain"
    # A single machine: its posing half is a DLCOrchestrator, its processing
    # half the processing role -- only the second drains.
    pose_cfg, proc_cfg = standalone.split_config(WatcherConfig({"mode": "standalone"}))
    posing = object.__new__(DLCOrchestrator)
    posing.config = pose_cfg
    analysing = object.__new__(ProcessingOrchestrator)
    analysing.config = proc_cfg
    assert posing._drain_budget_seconds() == 0.0
    assert analysing._drain_budget_seconds() == 300.0


# ------------------------------------------------------- what the scan guarantees

def test_the_loop_turn_stamp_moves_with_every_item_of_a_drain(tmp_path, monkeypatch):
    """The stop watchdog treats a loop that has not come round for 10 minutes
    as stuck; a long drain must keep the stamp fresh."""
    h = processing(tmp_path, monkeypatch, drain_seconds=300, n_items=5)
    stamps = []
    for i in range(5):
        h.on_item["V%02d" % i] = lambda: stamps.append(h.o._loop_turn_at)
    h.run()
    assert len(stamps) == 5
    assert stamps == sorted(stamps) and len(set(stamps)) == 5


def test_a_changed_priority_is_read_again_within_the_budget(tmp_path, monkeypatch):
    """The order work is picked in is re-resolved once a minute at most
    (PRIORITY_REREAD_S), and the priority animal at every pick, so a drain of
    300 s picks by a changed order well before it ends."""
    assert BaseOrchestrator.PRIORITY_REREAD_S <= DEFAULT_DRAIN_SECONDS
    clock = FakeClock()
    monkeypatch.setattr(orch, "time", clock)
    reads = []

    class Policy:
        complaints = []

        def __init__(self, tag):
            self.tag = tag

        def describe(self):
            return [self.tag]

    def load(_cfg):
        reads.append(1)
        return Policy("order %d" % len(reads))
    monkeypatch.setattr(orch, "load_lab_policy", load)
    o = object.__new__(ProcessingOrchestrator)
    o.config = SimpleNamespace()
    first = o.work_priority
    clock.advance(30)
    assert o.work_priority is first and len(reads) == 1
    clock.advance(31)
    assert o.work_priority is not first and len(reads) == 2


# --------------------------------------------- a row that is picked twice in a drain

def test_a_row_picked_again_before_a_scan_ends_the_drain(tmp_path, monkeypatch):
    """Before, a handler that returned without moving its row on met that row
    again only after a scan, once per cycle. In a drain the same pick would
    come straight back, so the drain ends there and the scan comes round."""
    h = processing(tmp_path, monkeypatch, n_items=3)
    h.stay_once.add("V01")
    h.run()
    assert h.items() == ["V00", "V01", "V01", "V02"]
    # scan, V00, V01 | the pick returns V01 again: the drain ends, scan | V01, V02
    marks = [e if e == ("scan",) else e[1] for e in h.log if e == ("scan",) or e[0] == "item"]
    assert marks == [("scan",), "V00", "V01", ("scan",), "V01", "V02"]


def test_the_first_item_of_a_cycle_counts_as_done_for_that_guard(tmp_path, monkeypatch):
    h = processing(tmp_path, monkeypatch, n_items=2)
    h.stay_once.add("V00")
    h.run()
    marks = [e if e == ("scan",) else e[1] for e in h.log if e == ("scan",) or e[0] == "item"]
    assert marks == [("scan",), "V00", ("scan",), "V00", "V01"]


# ------------------------------------- the real pick, with a database of states

class StateDB:
    """What the processing role's pick reads: rows in states. Handlers move
    them (see test below); nothing else of the database is used."""

    def __init__(self, rows):
        self.rows = {v: {"video_id": v, "state": st, "animal_id": a}
                     for v, st, a in rows}
        self.moves = []

    def get_videos_in_state(self, state):
        return [dict(r) for r in self.rows.values() if r["state"] == state]

    def update_state(self, video_id, state, **kw):
        self.rows[video_id]["state"] = state
        self.moves.append((video_id, state))

    def log_step(self, *a, **k):
        pass

    def end_state(self):
        return {v: r["state"] for v, r in sorted(self.rows.items())}


def _real_pick_node(tmp_path, monkeypatch, drain_seconds, rows):
    """A ProcessingOrchestrator with its REAL pick (_get_next_work_item ->
    _select_work_item -> _pick_from_pool), over invented rows, and stub
    handlers that only move a row on: pipeline -> processed (or, for an odd
    video number, a review queue), archive -> archived."""
    import random
    clock = FakeClock()
    monkeypatch.setattr(orch, "time", clock)
    monkeypatch.setattr(orch, "require_processing_root", lambda: tmp_path)
    monkeypatch.setattr(orch.Paths, "LAB_PRIORITY", None, raising=False)
    monkeypatch.setattr(orch, "load_lab_policy",
                        lambda cfg: __import__("mousereach.watcher.work_priority",
                                               fromlist=["x"]).load_lab_policy(None))
    random.seed(7)
    o = object.__new__(ProcessingOrchestrator)
    o.db = StateDB(rows)
    o.config = SimpleNamespace(poll_interval_seconds=0.001, drain_seconds=drain_seconds,
                               max_local_pending=2, max_retries=3, work_priority=None,
                               mode="processing_server")
    o.processing_dir = tmp_path
    o.shutdown = lambda: None
    o._reclaim_orphaned_work = lambda: {}
    o._maybe_review_reprocess_scan = lambda *a, **k: None
    o._start_stop_watchdog = lambda: None
    o._report_node_status = lambda *a, **k: None
    o._share_available = lambda max_age=0.0: True
    o._is_paused = lambda: False
    o._get_priority_animal = lambda: None
    o._archive_backoff_active = lambda v: False
    o._waiting_for_hand_scores = lambda v: False
    o._route_refused_waiting = lambda v: False
    o._held_elsewhere_active = lambda v: False
    o._held_for_hand_scores = lambda v: False
    o._held_for_refused_route = lambda v: False
    o._failed_retry_due = lambda v, now=None: False
    o._filed_rerun_gave_up = lambda v: False
    o._archive_reachable = lambda: True
    o._rerun_start_wait_over = lambda v: True
    o.scans = 0
    order = []

    def scan():
        o.scans += 1
        clock.advance(SCAN_S)
    o._scan_phase = scan

    def dispatch(work):
        order.append((work["type"], work["id"]))
        clock.advance(STEP_S)
        vid = work["id"]
        if work["type"] == "pipeline":
            o.db.update_state(vid, "processed" if int(vid[-2:]) % 2 == 0 else "triage")
        elif work["type"] == "archive":
            o.db.update_state(vid, "archived")
        elif work["type"] == "intake":
            o.db.update_state(vid, "processing")
        return True
    o._dispatch_work = dispatch
    return o, order


def _run_real_pick(o):
    ev = threading.Event()
    real_wait = ev.wait
    ev.wait = lambda timeout=None: real_wait(timeout=0)
    pick = o._get_next_work_item

    def stop_when_idle():
        work = pick()
        if work is None:
            ev.set()
        return work
    o._get_next_work_item = stop_when_idle
    finished = []
    t = threading.Thread(target=lambda: (o.run(ev), finished.append(1)), daemon=True)
    t.start()
    t.join(20)
    assert finished == [1], "the loop did not exit"


def test_the_real_pick_gives_the_same_order_and_end_state_drained_or_not(
        tmp_path, monkeypatch):
    """Two cycles of a filed video (its steps, then its filing) and the pick
    order across the buckets: archive first, then intake (two slots), then the
    pipeline pool at random inside a tier (seeded), are the same in a drain."""
    rows = [("V%02d" % n, st, "CNT0101") for n, st in enumerate(
        ["processing", "processing", "processing", "processing", "processed",
         "processing", "dlc_complete", "dlc_complete", "dlc_complete"])]
    results = {}
    for budget in (0, 300):
        o, order = _real_pick_node(tmp_path, monkeypatch, budget, rows)
        _run_real_pick(o)
        results[budget] = (order, o.db.end_state(), o.scans)
    (order0, end0, scans0), (order3, end3, scans3) = results[0], results[300]
    assert order0 == order3, "the pick order changed"
    assert end0 == end3, "the end state changed"
    assert order3[0] == ("archive", "V04"), "a finished video is filed first"
    kinds = [k for k, _ in order3]
    assert "intake" in kinds and "pipeline" in kinds and "archive" in kinds
    # A video that ended filed went through its steps and then its filing,
    # one after the other.
    assert end3["V00"] == "archived" and order3.index(("pipeline", "V00")) < order3.index(("archive", "V00"))
    assert scans0 == len(order0) + 1 and scans3 == 1


# ------------------------------------------------ the setting is capped and checked

def test_a_value_above_the_cap_counts_as_the_cap_with_one_warning(caplog):
    for value in (901, 5000, float("inf"), 1e30):
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert WatcherConfig({"drain_seconds": value}).drain_seconds == 900.0
        warned = [r for r in caplog.records if "drain_seconds" in r.getMessage()]
        assert len(warned) == 1, value
        assert "900" in warned[0].getMessage()
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert WatcherConfig({"drain_seconds": 900}).drain_seconds == 900.0
        assert WatcherConfig({"drain_seconds": 899.5}).drain_seconds == 899.5
    assert not caplog.records, "a value within the cap says nothing"


def test_negative_nan_and_text_stay_off(caplog):
    with caplog.at_level("WARNING"):
        for value in (-1, -0.5, float("nan"), "soon", "", [], {}):
            assert WatcherConfig({"drain_seconds": value}).drain_seconds == 0.0, value
    assert not [r for r in caplog.records if "drain_seconds" in r.getMessage()]


def test_a_true_or_false_value_is_refused_with_a_warning_and_never_reads_as_a_second(
        caplog):
    for value in (True, False):
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert WatcherConfig({"drain_seconds": value}).drain_seconds == DEFAULT_DRAIN_SECONDS
        warned = [r for r in caplog.records if "drain_seconds" in r.getMessage()]
        assert len(warned) == 1 and "default" in warned[0].getMessage()


def test_the_running_loop_applies_the_same_cap_without_warning_every_cycle(caplog):
    o = object.__new__(ProcessingOrchestrator)
    for raw, want in ((5000, 900.0), (float("inf"), 900.0), (True, 300.0), (float("nan"), 0.0)):
        o.config = SimpleNamespace(drain_seconds=raw)
        with caplog.at_level("WARNING"):
            assert o._drain_budget_seconds() == want, raw
    assert not caplog.records


# ------------------------------------------- the log says what the drain did and why

def _drain_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Drain:")]


def test_the_setting_in_force_is_logged_once_at_start(tmp_path, monkeypatch, caplog):
    with caplog.at_level("INFO"):
        processing(tmp_path, monkeypatch, drain_seconds=300, n_items=2).run()
    started = [m for m in _drain_lines(caplog) if "between scans" in m and "up to" in m]
    assert started == ["Drain: up to 300 s of ready work between scans"]
    caplog.clear()
    with caplog.at_level("INFO"):
        processing(tmp_path, monkeypatch, drain_seconds=0, n_items=2).run()
    assert _drain_lines(caplog) == ["Drain: off"]
    caplog.clear()
    with caplog.at_level("INFO"):
        Harness(DLCOrchestrator, tmp_path, monkeypatch, 300, 2, mode="dlc_pc").run()
    assert _drain_lines(caplog) == ["Drain: off"], "a graphics-card node says it does not drain"


def _ended_because(caplog):
    lines = [m for m in _drain_lines(caplog) if "ended because" in m]
    assert lines, "no line about how the drain ended"
    return lines


def test_each_way_a_drain_ends_is_named_in_its_log_line(tmp_path, monkeypatch, caplog):
    # nothing left
    with caplog.at_level("INFO"):
        processing(tmp_path, monkeypatch, n_items=3).run()
    (line,) = _ended_because(caplog)
    assert line.startswith("Drain: 2 more item(s) in ") and "no item was ready" in line
    assert "items " in line and "picking " in line, "its own timing"

    # the budget
    caplog.clear()
    with caplog.at_level("INFO"):
        processing(tmp_path, monkeypatch, drain_seconds=5, n_items=30).run()
    assert any("the time budget (5 s) was used up" in m for m in _ended_because(caplog))

    # a stop
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.on_item["V02"] = lambda: (tmp_path / "watcher_stop.flag").write_text("s", encoding="ascii")
    with caplog.at_level("INFO"):
        h.run()
    (line,) = _ended_because(caplog)
    assert "a stop was requested" in line and line.startswith("Drain: 2 more item(s)")
    (tmp_path / "watcher_stop.flag").unlink()

    # a pause
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.on_item["V01"] = lambda: (tmp_path / "watcher_paused.flag").write_text("p", encoding="ascii")
    h.o._while_paused = lambda: h.event.set()
    with caplog.at_level("INFO"):
        h.run()
    assert "the watcher is paused" in _ended_because(caplog)[0]
    (tmp_path / "watcher_paused.flag").unlink()

    # the shared drive
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=6)
    gone = []
    h.o._share_available = lambda max_age=0.0: not gone
    h.on_item["V01"] = lambda: (gone.append(1), h.event.set())
    with caplog.at_level("INFO"):
        h.run()
    # the loop's own exit follows; the drain's line comes first and says why
    assert any("the shared drive is unavailable" in m for m in _ended_because(caplog)) \
        or any("shutting down" in m for m in _ended_because(caplog))

    # an item that returns False
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.fail["V02"] = False
    with caplog.at_level("INFO"):
        h.run()
    assert "an item returned False" in _ended_because(caplog)[0]

    # an item that raises
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=6)
    h.fail["V02"] = RuntimeError("invented")
    with caplog.at_level("INFO"):
        h.run()
    assert "an item raised an exception" in _ended_because(caplog)[0]

    # a row already run
    caplog.clear()
    h = processing(tmp_path, monkeypatch, n_items=3)
    h.stay_once.add("V01")
    with caplog.at_level("INFO"):
        h.run()
    assert "a row already run was picked again (pipeline V01)" in _ended_because(caplog)[0]


def test_the_drain_line_times_the_items_and_the_picks(tmp_path, monkeypatch, caplog):
    h = processing(tmp_path, monkeypatch, n_items=4)
    inner = h.o._get_next_work_item

    def slow_pick():
        h.clock.advance(0.5)
        return inner()
    h.o._get_next_work_item = slow_pick
    with caplog.at_level("INFO"):
        h.run()
    (line,) = _ended_because(caplog)
    # 3 drained items of 1 s, 4 picks of 0.5 s inside the drain (3 + the empty one)
    assert "3 more item(s) in 5.0 s" in line, line
    assert "items 3.0 s" in line and "picking 2.0 s" in line, line

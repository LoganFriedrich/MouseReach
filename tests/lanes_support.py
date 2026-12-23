"""Support for the pipeline-lane tests (test_watcher_pipeline_lanes.py).

A pipeline lane is a separate PROCESS started with "spawn" (watcher/lanes.py).
Nothing the test process set up reaches it: not the test guard's audit hook
(tests/conftest.py), not one monkeypatch. So every lane runs ``worker_setup``
from here before it starts (LanePool's ``worker_setup``), which installs in
the lane:

  * the same test guard, with the roots the test process collected (passed
    in, never collected again: in a lane the tool's config already names the
    test's own folders, which the guard would then refuse);
  * the stand-ins conftest installs for every test (no hand-score settings, a
    passing recording check, the test filing rules, the version index under
    the test's folder);
  * optionally (``handlers``), stand-ins for the watcher's two lane handlers,
    ProcessingOrchestrator._run_pipeline and _archive_to_nas -- the same
    functions the test process installs for its own serial runs. They write
    outputs computed only from the video's pose file, so a serial run and a
    laned run can be compared byte for byte, and they leave marks the tests
    read:
      <processing root>/marks/<video>.start.<pid>.<ns>   when an analysis starts
      <processing root>/marks/<video>.end.<pid>.<ns>     when it ends
    A video is told what to do by files in the same folder:
      <video>.crash    the lane's process ends in the middle of the analysis,
                       the way a crash of the interpreter would
      <video>.slow     the analysis takes 1.5 s
      <video>.hold     the analysis waits, having written nothing, until the
                       test removes the file (at most 60 s)
      <video>.triage   the analysis routes the video to the triage queue
    Each analysis also claims ``<video>.inflight`` beside the video with an
    exclusive create, so two holders of one video at once fail loudly.

``after_item`` hands the guard's records of the item back to the test process
in the item's result ("guard_hits"), where the test fails on any.

Module-level functions only: they are pickled by reference into the lane.
"""
import functools
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GUARD = None

# The same filing layout conftest gives every test.
TEST_FILING_RULES = {
    "CNT": {"folder": "Project_A", "cohort_folder": "{CODE}{NN}"},
    "ENCR": {"folder": "Enhancer", "cohort_folder": "{CODE}{NN}"},
}


def guard_spec(guard):
    """What a lane needs to build the same guard: the root and exempt labels."""
    return {"roots": [label for label, _ in guard.roots],
            "exempt": [label for label, _ in guard.exempt]}


def install_guard(spec):
    """The test guard in this process, from the parent's roots (module docstring)."""
    global GUARD
    import real_root_guard
    if GUARD is None:
        g = real_root_guard.Guard()
        for root in spec.get("roots") or ():
            g.add_root(root)
        for path in spec.get("exempt") or ():
            g.add_exempt(path)
        GUARD = g
        sys.addaudithook(lambda event, args: GUARD.audit(event, args))
    return GUARD


# ---------------------------------------------------------------------------
# The two lane handlers, stood in
# ---------------------------------------------------------------------------

def marks_dir():
    from mousereach import config
    return Path(config.PROCESSING_ROOT) / "marks"


def _stamp(vid, event):
    (marks_dir() / ("%s.%s.%d.%d" % (vid, event, os.getpid(), time.time_ns()))).touch()


def _seed(pose):
    """A number from the pose file's bytes: the stand-ins' only input."""
    return sum(Path(pose).read_bytes()) % 997


def _write(path, doc):
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True))


def stand_in_pipeline(self, work):
    """ProcessingOrchestrator._run_pipeline, stood in (module docstring)."""
    from mousereach.config import Paths
    vid = work["id"]
    proc = Path(self.processing_dir)
    marks = marks_dir()
    if (marks / f"{vid}.crash").exists():
        os._exit(9)
    claim = proc / f"{vid}.inflight"
    fd = os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # held twice: raises
    os.close(fd)
    _stamp(vid, "start")
    try:
        if (marks / f"{vid}.slow").exists():
            time.sleep(1.5)
        give_up = time.monotonic() + 60
        while (marks / f"{vid}.hold").exists() and time.monotonic() < give_up:
            time.sleep(0.05)
        s = _seed(work["data"]["dlc_output_path"])
        _write(proc / f"{vid}_segments.json",
               {"boundaries": [100 + 30 * i + (s % 7) for i in range(21)]})
        _write(proc / f"{vid}_reaches.json",
               {"reaches": [{"start_frame": 110 + 30 * i, "end_frame": 118 + 30 * i + (s % 3)}
                            for i in range(5)]})
        _write(proc / f"{vid}_pellet_outcomes.json",
               {"segments": [("untouched", "displaced_sa", "retrieved")[(s + i) % 3]
                             for i in range(20)]})
        self.db.log_step(vid, "segmentation", "completed")
        if (marks / f"{vid}.triage").exists():
            dest = Path(Paths.TRIAGE_REVIEW) / vid
            dest.mkdir(parents=True, exist_ok=True)
            for f in sorted(proc.glob(vid + "*")):
                if f.name != claim.name:
                    shutil.move(str(f), str(dest / f.name))
            self.db.update_state(vid, "triage")
        else:
            self.db.update_state(vid, "processed")
        return True
    finally:
        claim.unlink()
        _stamp(vid, "end")


def stand_in_archive(self, work):
    """ProcessingOrchestrator._archive_to_nas, stood in: the video's files
    move to Analyzed/Project_A/<video>/."""
    from mousereach.config import Paths
    vid = work["id"]
    proc = Path(self.processing_dir)
    self.db.update_state(vid, "archiving")
    dest = Path(Paths.ANALYZED_OUTPUT) / "Project_A" / vid
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(proc.glob(vid + "*")):
        shutil.move(str(f), str(dest / f.name))
    self.db.update_state(vid, "archived")
    return True


def install_everyday_standins(index_dir):
    """conftest's every-test stand-ins, in this process (module docstring)."""
    import mousereach.config as config
    from mousereach.watcher import hand_scores, recording_issue
    import mousereach.pipeline.version_index as version_index
    hand_scores.settings = lambda: {}
    recording_issue.assess = lambda path, settings=None, **kw: recording_issue.Verdict("ok")
    config.filing_rules = lambda: dict(TEST_FILING_RULES)
    version_index.default_index_path = lambda: Path(index_dir) / "version_index.db"


def install_handler_standins():
    from mousereach.watcher.orchestrator import ProcessingOrchestrator as PO
    PO._run_pipeline = stand_in_pipeline
    PO._archive_to_nas = stand_in_archive


def worker_setup(guard, index_dir=None, handlers=False, everyday=True):
    """Run in each lane before it starts (module docstring)."""
    install_guard(guard)
    if everyday:
        install_everyday_standins(index_dir)
    if handlers:
        install_handler_standins()


def setup_for(guard, index_dir=None, handlers=False, everyday=True):
    """A picklable worker_setup for LanePool."""
    return functools.partial(worker_setup, guard, index_dir, handlers, everyday)


def failing_setup():
    """A worker_setup that fails: a lane that cannot set itself up."""
    raise RuntimeError("this lane cannot start (test)")


def after_item(work, out):
    """Hand the guard's records of this item to the test process."""
    if GUARD is not None:
        out["guard_hits"] = list(GUARD.hits)
        del GUARD.hits[:]

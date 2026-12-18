"""The TRIAL outcome / causal-reach layer: a frozen chain of checks that decides pellets today's outcome and reach-assignment steps send to a person.

IT IS A TRIAL, WIRED LIKE THE TRIAL SEGMENTER (segmentation/core/engine.py, batch.py)
    * Off for every normal run. It runs only for a video a person ordered through it: the take-back (watcher/rerun_from_segmentation.py, ``--trial-layer``) leaves a
      RUN MARKER beside the video's files (``<video>_run_trial_layer.json``, pipeline/fsutil.py: RUN_MARKER_SUFFIXES). No marker, no run. The marker belongs to the
      run: it never leaves Processing with the video's files and is removed where the run ends (filed, or back in a review queue).
    * Its place: after reach assignment, before the processing manifest, the quality check, the hand-score check and the review gate (watcher/orchestrator.py).
    * What it writes is ALGORITHM OUTPUT: the pellet's outcome in ``_pellet_outcomes.json`` (no longer "triaged" / flagged) and its causal reach in
      ``_reach_assignments.json``. Never a review record, never a person's answer (an answered record reads downstream as human_review whoever wrote it). A pellet a
      person answered is not open and is never written; a pellet the chain is unsure of stays exactly as today's steps left it, for a person.
    * Its label: the outcomes and assignments files carry ``trial_layer: true`` with the layer's name and version, each decided pellet carries a ``trial_layer`` block
      (deciding step, the call it replaced), and the processing manifest repeats the label -- as ``segmenter_trial`` does for a trial cut. The declared versions of the
      outcome and assignment steps are NOT raised: nothing about filed videos or other waiting videos changes.
    * The files it replaces are kept first, beside the review queues (review/hand_cuts.archive_dir_for, ``outcomes_before_trial_layer_<time>``).

THE CHAIN ITSELF IS NOT IN THIS PACKAGE (runner.py)
    The frozen chain (about 120 scripts, its models and thresholds) lies where the lab keeps it and is called by path. The lab's settings name it (section
    ``trial_layer``); every file of its hash list is verified before each run, and a run that cannot be verified or cannot finish changes nothing.

A LATER PASS OF THE ASSIGNMENT STEP KEEPS THE LAYER'S REACHES
    When the video comes back from triage it resumes at reach assignment, which writes the assignments file again from the outcomes file. The layer's decisions are
    recorded in the outcomes file (the pellet's ``trial_layer`` block names the reach), so the orchestrator puts them back after every pass of the assignment step
    (apply.reapply_reaches). A re-run of the OUTCOME step writes a new outcomes file without them: the layer's calls end with the output they were made on.

ASCII-only text (it is printed on Windows consoles).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from mousereach.pipeline.fsutil import TRIAL_LAYER_MARKER_SUFFIX as MARKER_SUFFIX      # "_run_trial_layer.json": one definition

logger = logging.getLogger(__name__)

# The label a file the layer wrote carries. The name says which frozen chain decided; the version is the layer's own and is never declared in
# pipeline_versions.json (the outcome and assignment steps keep their versions).
TRIAL_KEY = "trial_layer"
LAYER_NAME = "best_v6_p15_prod3"
LAYER_VERSION = "1.0.0-trial"
# Written into the marker when the layer's turn in this run is over (its calls written, or it could not run): a later pass of the same run -- a retry, a restart
# of the watcher, a restored hold -- does not call the chain a second time.
MARKER_DONE_KEY = "trial_layer_done_at"


def settings() -> dict:
    """The ``trial_layer`` section of the settings (the person's, else the lab's); {} when there is none."""
    try:
        from mousereach.config import lab_setting
        s = lab_setting("trial_layer", {})
    except Exception as e:
        logger.warning("trial layer settings could not be read (%s); the layer is not set up", e)
        return {}
    return s if isinstance(s, dict) else {}


def marker_path(folder, video_id: str) -> Path:
    return Path(folder) / ("%s%s" % (video_id, MARKER_SUFFIX))


def ordered_for(folder, video_id: str) -> bool:
    """True when a person ordered this video through the trial layer (its marker lies beside the video's files)."""
    return marker_path(folder, video_id).is_file()


def _marker_doc(marker: Path) -> dict:
    try:
        doc = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return doc if isinstance(doc, dict) else {}


def marker_says_done(folder, video_id: str) -> bool:
    return bool(_marker_doc(marker_path(folder, video_id)).get(MARKER_DONE_KEY))


def note_done(folder, video_id: str, said: str) -> None:
    """Write into the marker that the layer's turn in this run is over, and what it did. Never raises: when it cannot be written a later pass calls the chain again,
    which gives the same calls on the same files."""
    marker = marker_path(folder, video_id)
    try:
        from mousereach.pipeline.fsutil import write_json_atomic
        doc = _marker_doc(marker)
        doc[MARKER_DONE_KEY] = datetime.now().isoformat(timespec="seconds")
        doc["trial_layer_said"] = said
        write_json_atomic(marker, doc, indent=2)
    except Exception as e:
        logger.warning("%s: could not note in %s that the trial layer is done (%s)", video_id, marker.name, e)


def run_step(folder, video_id: str, cfg: Optional[dict] = None, run_chain=None) -> Optional[str]:
    """The pipeline step, called by the orchestrator after reach assignment. Returns one sentence for the log, or None when the layer had nothing to do with this
    video. Never raises, and never fails the video: a layer that cannot run leaves the files as today's steps wrote them and the video goes on to the checks.

      * no marker: only the reaches of an EARLIER layer run are put back on the assignments file the step just wrote (apply.reapply_reaches);
      * a marker that says done: the same;
      * a marker not yet done: the chain is called (runner.run_chain), its sure calls are written (apply.write_decisions), the marker is noted done.

    ``run_chain`` is the test seam for the chain call."""
    from . import apply
    folder = Path(folder)
    try:
        if not ordered_for(folder, video_id) or marker_says_done(folder, video_id):
            n = apply.reapply_reaches(folder, video_id)
            return ("trial layer: the causal reach of %d pellet(s) it decided earlier put back on the assignments file" % n) if n else None
        from . import runner
        cfg = settings() if cfg is None else cfg
        try:
            result = (run_chain or runner.run_chain)(folder, video_id, cfg)
        except runner.LayerUnavailable as e:
            said = "trial layer could not run, nothing changed (%s)" % e
            note_done(folder, video_id, said)
            return said
        summary = apply.write_decisions(folder, video_id, result)
        said = ("trial layer %s: %d open pellet(s), %d decided, %d left with a person"
                % (LAYER_NAME, summary["n_open"], len(summary["decided"]), len(summary["left"])))
        note_done(folder, video_id, said)
        return said
    except Exception as e:
        logger.exception("%s: trial layer", video_id)
        said = "trial layer failed, the files are as the steps before it left them or as its kept copies say (%s)" % e
        note_done(folder, video_id, said)
        return said

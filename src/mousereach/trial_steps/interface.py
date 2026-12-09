"""What a trial outcome/assignment step is given and what it gives back.

A TRIAL is any object with

    name     a short name, written into every pellet it decides ("example_trial")
    version  its version, written beside the name ("0.1.0")
    model    optional: the version of the model files it loaded, written beside it (None when it uses none)
    decide(context) -> iterable of PelletDecision

It is named by the setting ``trial_outcome_steps.plugin`` ("package.module:factory"; the factory is called with no arguments and returns the trial) and loaded
only for a video whose run carries the order (apply.ordered). Without the setting the stand-in (standin.NothingDecided) is loaded.

``decide`` is given a TrialContext and returns one PelletDecision per pellet it has an opinion about. It may return nothing for a pellet: that pellet stays as
today's steps left it, exactly as with an explicit ``send_to_a_person``. A decision on a pellet that is not in ``context.open_pellets`` (today's steps decided it,
or a person answered it) is refused by the frame and logged; it never changes anything.

``decide`` raises TrialUnavailable when it cannot run on this machine or this video for a reason that is not a fault of the video (its model files are missing or
of the wrong version, a library will not import). Any other exception is a fault of the trial. Either way the video stays exactly as today's steps made it, and
the reason is logged: the trial can never fail a video.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# The outcomes a trial may decide. displaced_outside is accepted (a person's word for a pellet that left the scoring area); the review tool and kinematics read it.
TOUCHED = ("retrieved", "displaced_sa", "displaced_outside")
OUTCOMES = TOUCHED + ("untouched",)


class TrialUnavailable(RuntimeError):
    """The trial cannot run here (model files missing or of the wrong version, a library missing). Not a fact about the video: it decides nothing and says why."""


@dataclass(frozen=True)
class PelletDecision:
    """A trial's answer for one pellet (segment_num, 1-based, as in the outcomes file).

    decided     True: ``outcome`` (and, for a touched outcome, ``causal_reach``) is the trial's answer. False: send to a person (= leave it as it is).
    outcome     one of OUTCOMES when decided
    causal_reach  (start_frame, end_frame) of the causal reach when the outcome is touched; it must be a reach of that pellet in today's assignment file, matched
                by its frames (a reach id is valid only inside the file that made it). None for untouched.
    interaction_frame, outcome_known_frame  optional frames the trial found; written into the outcome record when given
    why         a few words: why it decided, or why it left the pellet to a person (logged and kept in the record)
    """
    segment_num: int
    decided: bool
    outcome: Optional[str] = None
    causal_reach: Optional[Tuple[int, int]] = None
    interaction_frame: Optional[int] = None
    outcome_known_frame: Optional[int] = None
    why: str = ""

    @classmethod
    def decide(cls, segment_num: int, outcome: str, causal_reach: Optional[Tuple[int, int]] = None, interaction_frame: Optional[int] = None,
               outcome_known_frame: Optional[int] = None, why: str = "") -> "PelletDecision":
        return cls(int(segment_num), True, outcome, (int(causal_reach[0]), int(causal_reach[1])) if causal_reach is not None else None,
                   interaction_frame, outcome_known_frame, why)

    @classmethod
    def send_to_a_person(cls, segment_num: int, why: str = "") -> "PelletDecision":
        return cls(int(segment_num), False, why=why)


@dataclass
class TrialContext:
    """Everything a trial is given for one video. The documents are COPIES: changing them changes nothing on disk.

    video_id, processing_dir
    pose_path       the pose file (h5) of this run
    video_path      the video beside the pose, or None when the run has none here
    segments        [(first_frame, last_frame)] per pellet, 1-based by position (pellet N is segments[N-1]), from today's segments file
    segments_doc, reaches_doc, outcomes_doc, assignments_doc   today's four result files as read before the trial ran
    open_pellets    the pellets the trial may decide: today's steps send them to a person and no person has answered them
    sent_to_a_person_today   every pellet today's steps send to a person (open_pellets plus the ones a person answered)
    answered_by_a_person     pellets a person answered (triage, deep review, ground truth), matched by frames
    frames          a seek-based frame reader of the video (frames.SeekFrameReader), or None without a video. Read only the frames you need; the reader counts
                    what it decoded and how often it sought, and the step logs it
    model_dir       the folder the setting ``trial_outcome_steps.model_dir`` names, or None (models.check_model_dir checks it)
    settings        the ``trial_outcome_steps`` settings section (a copy)
    pose()          the pose as a DataFrame (loaded on first call, then kept)
    bench_scores()  the session's hand scores {pellet: 0 untouched / 1 displaced / 2 retrieved}, or None when there are none or they cannot be read
    """
    video_id: str
    processing_dir: Path
    pose_path: Optional[Path]
    video_path: Optional[Path]
    segments: List[Tuple[int, int]]
    segments_doc: Dict[str, Any]
    reaches_doc: Dict[str, Any]
    outcomes_doc: Dict[str, Any]
    assignments_doc: Dict[str, Any]
    open_pellets: Set[int]
    sent_to_a_person_today: Set[int]
    answered_by_a_person: Set[int]
    frames: Any = None
    model_dir: Optional[Path] = None
    settings: Dict[str, Any] = field(default_factory=dict)
    _pose_loader: Optional[Callable[[], Any]] = None
    _bench_loader: Optional[Callable[[], Optional[Dict[int, int]]]] = None
    _pose: Any = None

    def pose(self):
        if self._pose is None and self._pose_loader is not None:
            self._pose = self._pose_loader()
        return self._pose

    def bench_scores(self) -> Optional[Dict[int, int]]:
        if self._bench_loader is None:
            return None
        try:
            return self._bench_loader()
        except Exception:
            return None

    def reaches_of(self, segment_num: int) -> List[Tuple[int, int]]:
        """(start_frame, end_frame) of every reach today's assignment file gives pellet ``segment_num``."""
        out = []
        for r in (self.assignments_doc or {}).get("reaches") or []:
            if r.get("segment_num") is not None and int(r["segment_num"]) == int(segment_num):
                out.append((int(r["start_frame"]), int(r["end_frame"])))
        return out

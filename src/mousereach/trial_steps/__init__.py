"""Trial outcome and assignment steps: a new last step for the outcome step (algorithm 3) and the reach-assignment step (algorithm 4), run as a TRIAL.

WHAT IT IS
    A plug-in that looks only at the pellets today's outcome and assignment steps send to a person, and may decide some of them (an outcome and, for a touched
    pellet, the causal reach). It is used the way the trial segmenter is used: ONLY on a video a person ordered re-run from the triage queue with the trial outcome
    steps asked for (``mousereach-rerun-from-segmentation --trial-outcome-steps``), never as the tool's default. Every other video -- new recordings, ordinary
    runs, re-runs without the order -- gets today's steps, and the trial code is not even loaded for it.

THE RULES IT KEEPS
    * It runs after today's assignment step, at the very end of the chain: only where every existing check declined (the pellet is "sent to a person" by the same
      definition the review gate uses, review/triage_status.triaged_segments). A pellet today's steps decided is never changed.
    * A pellet a person has answered (triage, deep review, ground truth; matched by frames) is never decided by the trial: the person's answer stands.
    * A pellet the trial does not decide stays exactly as today's steps left it.
    * The trial can never fail a video: an error in the trial, a missing or wrong model, an unreadable input leaves both result files byte for byte as today's
      steps wrote them, and the reason is logged.
    * Every pellet it decided is marked in the result files with the trial's name and version (and the model's), with the record it replaced, so it can be found
      and undone (apply.trial_decided_pellets, apply.undo_trial_decisions).

MODULES
    interface   what a trial gets (TrialContext) and returns (PelletDecision), and the error that means "cannot run here" (TrialUnavailable)
    standin     the stand-in trial: it decides nothing
    frames      a seek-based frame reader, so a trial reads only the frames it needs and the video is never decoded whole a second time
    models      where a trial's model files live and how they are checked (a configured folder outside the code; missing or wrong = decide nothing, said)
    apply       the step itself: the order marker, loading the trial, validating and writing its decisions, the timing log line, undo

ASCII-only text (it is printed on Windows consoles).
"""

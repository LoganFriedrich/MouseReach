"""What a person is told about how a video gets back into the pipeline.

WHY THE SENTENCES LIVE IN ONE PLACE: releasing a video (Clear in the review
tool, "Release finished" on the Review Queues tab, mousereach-review-release
--clear), or answering its last triage pellet, only marks it finished. It
goes back into the pipeline at the next pass of the watcher's review return
-- by itself within about two minutes when the automatic watcher runs, but
NOT AT ALL on a machine where nobody runs the watcher (a lab that runs
everything by hand). Messages must not say only "the watcher picks it up",
"it goes on by itself" or "no further action", which on such a machine is
never true: the person has to know which button to press. Every message that
says a video moves on uses one of these sentences, so the button is named the
same way everywhere and a change to it is made once. ASCII only (they are
also printed).

  NEXT_STEP       after a release: the video is finished and waits for a pass.
  AFTER_REVIEW    for a video still held: what happens once its review is
                  finished, including taking back just that one video.
  RUN_AGAIN       the press itself, for a sentence that needs only that.
  TAKEN_BACK_HOW  the same fact for guides and tooltips, which describe the
                  queue rather than one video.
"""

RUN_AGAIN = ("press 'Run the pipeline now' on the Run Pipeline tab (or run "
             "mousereach-watch --once)")

NEXT_STEP = ("It goes back into the pipeline at the next pass: by itself within "
             "about 2 minutes when the automatic watcher runs; otherwise press "
             "'Run the pipeline now' on the Run Pipeline tab (or run "
             "mousereach-watch --once).")

AFTER_REVIEW = ("Once its review is finished it goes back into the pipeline at the "
                "next pass: by itself within about 2 minutes when the automatic "
                "watcher runs; otherwise press 'Run the pipeline now' on the Run "
                "Pipeline tab (or run mousereach-watch --once), or take back just this "
                "video with 'Run chosen videos...' (mousereach-run-videos).")

TAKEN_BACK_HOW = ("A finished video goes back into the pipeline at the next pass: by "
                  "itself within about 2 minutes when the automatic watcher runs; "
                  "otherwise press 'Run the pipeline now' on the Run Pipeline tab (or "
                  "run mousereach-watch --once).")

__all__ = ["NEXT_STEP", "AFTER_REVIEW", "RUN_AGAIN", "TAKEN_BACK_HOW"]

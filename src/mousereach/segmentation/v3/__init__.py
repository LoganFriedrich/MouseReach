"""The tray-chain segmenter: cuts a tray video into one stretch per pellet presentation, with the number the tray shows above each presented area as the proof.

    from mousereach.segmentation.v3 import segment_video
    result = segment_video(video_path, pose_path)

This package is the segmenter the tool uses (version 3.0.0). The tool does not call segment_video directly: every caller asks mousereach.segmentation.core.engine.run_segmenter,
which runs it in a worker process under a time limit (mousereach.segmentation.worker), uses a precomputed result when one is proven to be the same code on the same files
(mousereach.segmentation.core.records), turns the result into cuts for the segments file and says whether the video is the segmenter's to decide or a person's.

What is here
    api.py          segment_video(video_path, pose_path, work_dir=None, config=None) -> SegmentResult
    result.py       SegmentResult, Boundary, Pellet and the step from the chain's last table to them
    config.py       Config and the names of the fitted files; apparatus.py: the constants that describe the apparatus
    runner.py       the small internal runner: imports each stage fresh and calls its entry function, in the order of the chain (about 130 sub-steps)
    stages/         one module per step of the chain; edge_crossing/ the checks of the first steps
    models/         the fitted files (a number-reader network, learned end cuts, frozen length ranges); fitted_files.json says what each needs
    run_env.py      what the stages find out about the call that is running (its work folder, video, fitted files)

Remaining work (stages are modules called by the runner, not yet functions of their own)
    - every stage entry still reads its arguments from sys.argv, which the runner sets, and passes its results to the next stage as csv / json tables in the call's work folder
      (about 300 files, 14 MB); each needs explicit arguments and a returned table before the tables can go.
    - the step modules named edgesteps*_score hold one near-identical copy of the table functions per chain version; they are to be one module.
    - the stages are started one after the other with their module state dropped in between (runner.purge): some of them patch other stage modules when imported, and each
      reads its label from sys.argv at import; both go with the arguments above.
    - the number literals of the tray (20 pellets, 21 number classes of the reader) outside apparatus.py, result.py and the classification in stages/seg_report_steps.py.
    - one call at a time per process; the tool runs it in a worker process of its own with a time limit (mousereach.segmentation.core.engine).
"""
from .api import segment_video
from .config import Config
from .result import ALGORITHM_VERSION, Boundary, Pellet, SegmentResult
from .runner import SegmenterError

__all__ = ["segment_video", "Config", "SegmentResult", "Boundary", "Pellet", "SegmenterError", "ALGORITHM_VERSION"]

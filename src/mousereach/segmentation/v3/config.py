"""Settings of segment_video. Nothing names a folder of a lab: the fitted files default to the ones shipped in this package."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
MODELS_DIR = PACKAGE_DIR / "models"

# the fitted files in a model folder (see models/fitted_files.json for what each needs)
END_MODELS_FILE = "end_models_v51a.pkl"
LENGTH_RANGES_FILE = "frozen_length_ranges.json"
READER_NET_FILE = "model_clean.pt"
META_FILE = "fitted_files.json"


@dataclass
class Config:
    model_dir: Optional[str] = None
    """folder with the fitted files (END_MODELS_FILE, LENGTH_RANGES_FILE, READER_NET_FILE). Default: the models folder of this package. One number-reader net reads every video."""
    priority: str = "unchanged"
    """'idle' puts the calling process in the Windows idle priority class for the run; 'unchanged' leaves it alone"""
    keep_work: bool = False
    """keep the work folder (about 14 MB, 300 files) after a successful run; a failed run always keeps it"""
    log: Optional[Callable[[str], None]] = None
    """called with one line per sub-step ('cache_000_py_pose_copy ok 12 s')"""

    def resolved_model_dir(self):
        return Path(self.model_dir) if self.model_dir else MODELS_DIR

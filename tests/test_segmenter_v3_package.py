"""The tray-chain segmenter package (mousereach.segmentation.v3): what it is allowed to contain, what importing it loads, its fitted files, its runner.

WHY: the package was moved in from a research tree. These checks keep three things true without any lab data:
  * the repository stays lab-agnostic: no module, table or fitted file names a lab's folder, machine, person or video (the lab's own commit guard lists are applied when
    MOUSEREACH_COMMIT_GUARDS names their folder; the generic patterns below are applied always);
  * importing the package loads no GUI toolkit and no matplotlib, and keeps the thread caps `import mousereach` sets;
  * nothing in the tool calls the package yet, and the fitted files it ships load.
"""
import importlib
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest

import mousereach
from mousereach.segmentation import v3
from mousereach.segmentation.v3 import config, run_env, runner

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
PACKAGE = Path(v3.__file__).resolve().parent
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".toml"}
BINARY_SUFFIXES = {".pt", ".pkl"}

# patterns that name a place or a recording of some lab whoever the lab is
DRIVE_PATH = re.compile(r"(?<![\w%])[A-Za-z]:[\\/]")
VIDEO_ID = re.compile(r"\b\d{8}_[A-Za-z]+\d+_[A-Za-z]\d\b")
ANIMAL_ID = re.compile(r"\b(?:CNT|ASPA)_?\d{3,}")
HOME_PATH = re.compile(r"[\\/](?:Users|home)[\\/][A-Za-z0-9_.-]+[\\/]")


@pytest.fixture(autouse=True)
def _forget_the_call():
    yield
    run_env.reset()
    runner.purge()


def _package_files(suffixes):
    return sorted(p for p in PACKAGE.rglob("*") if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts)


def test_the_package_has_its_modules_and_fitted_files():
    names = {p.relative_to(PACKAGE).as_posix() for p in _package_files(TEXT_SUFFIXES | BINARY_SUFFIXES)}
    for must in ("api.py", "runner.py", "result.py", "config.py", "apparatus.py", "run_env.py", "stages/edgesteps_run.py", "edge_crossing/driver3.py",
                 "models/model_clean.pt", "models/end_models_v51a.pkl", "models/frozen_length_ranges.json", "models/fitted_files.json"):
        assert must in names, must


@pytest.mark.parametrize("pattern", [DRIVE_PATH, VIDEO_ID, ANIMAL_ID, HOME_PATH], ids=["drive path", "video id", "animal id", "home folder"])
def test_no_module_of_the_package_names_a_place_or_a_recording(pattern):
    hits = []
    for p in _package_files(TEXT_SUFFIXES):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                hits.append("%s:%d: %s" % (p.relative_to(PACKAGE).as_posix(), i, line.strip()[:100]))
    assert not hits, "\n".join(hits[:20])


def _guard_lists():
    folder = os.environ.get("MOUSEREACH_COMMIT_GUARDS")
    if not folder:
        pytest.skip("MOUSEREACH_COMMIT_GUARDS does not name the folder of the commit guard lists (lab_markers.txt, lab_path_denylist.txt)")
    folder = Path(folder)

    def read(name):
        return [l.strip() for l in (folder / name).read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return read("lab_markers.txt"), read("lab_path_denylist.txt")


def test_no_file_of_the_package_matches_the_commit_guard_lists():
    markers, deny = _guard_lists()
    hits = []
    for p in _package_files(TEXT_SUFFIXES | BINARY_SUFFIXES):
        rel = p.relative_to(REPO).as_posix()
        for pat in deny:
            if re.search(pat, rel, re.I):
                hits.append("%s: path rule %s" % (rel, pat))
        data = p.read_bytes()
        low = data.lower()
        for m in markers:
            if m.lower().encode("utf-8") in low:
                hits.append("%s: marker %s" % (rel, m))
    assert not hits, "\n".join(hits[:20])


def _run_python(code, **env):
    full = dict(os.environ)
    full.pop("OPENBLAS_NUM_THREADS", None)
    full.update(PYTHONPATH=str(SRC), **env)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full, cwd=str(REPO))
    assert out.returncode == 0, out.stderr[-1500:]
    return out.stdout


def test_importing_the_package_loads_no_gui_and_no_matplotlib():
    out = _run_python("import sys\nimport mousereach.segmentation.v3\n"
                      "bad = sorted({m.split('.')[0] for m in sys.modules} & {'matplotlib', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'qtpy', 'napari', 'vispy', 'tkinter'})\n"
                      "print('LOADED', bad)")
    assert "LOADED []" in out


def test_importing_every_module_of_the_package_loads_no_gui_and_no_matplotlib():
    out = _run_python("import importlib, pkgutil, sys\nimport mousereach.segmentation.v3 as v3\n"
                      "for m in pkgutil.walk_packages(v3.__path__, 'mousereach.segmentation.v3.'):\n    importlib.import_module(m.name)\n"
                      "bad = sorted({m.split('.')[0] for m in sys.modules} & {'matplotlib', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'qtpy', 'napari', 'vispy', 'tkinter'})\n"
                      "print('LOADED', bad)")
    assert "LOADED []" in out


def test_the_thread_caps_of_the_tool_are_set_before_the_package_loads_numpy():
    out = _run_python("import os, sys\nimport mousereach.segmentation.v3\nprint('CAP', os.environ['OPENBLAS_NUM_THREADS'], 'numpy' in sys.modules)")
    assert "CAP 8" in out
    # an explicit setting still wins
    out = _run_python("import os\nimport mousereach.segmentation.v3\nprint('CAP', os.environ['OPENBLAS_NUM_THREADS'])", OPENBLAS_NUM_THREADS="2")
    assert "CAP 2" in out


# The tool reaches the package through its seam only (segmentation/core/engine.py runs it in the worker, segmentation/worker.py is that worker, core/records.py reads the
# types of its results); no other module imports it.
THE_SEAM = {"mousereach/segmentation/core/engine.py", "mousereach/segmentation/core/records.py", "mousereach/segmentation/worker.py"}


def test_only_the_seam_of_the_tool_calls_the_package():
    hits = []
    for p in SRC.rglob("*.py"):
        if PACKAGE in p.parents or "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"segmentation\.v3\b|segmentation import v3\b", text):
            hits.append(p.relative_to(SRC).as_posix())
    assert set(hits) == THE_SEAM, "the package is reached through its seam only: " + ", ".join(sorted(hits))


def test_the_fitted_files_load():
    from mousereach.segmentation.v3 import api
    api.check_fitted_files(config.MODELS_DIR)
    import json
    ranges = json.loads((config.MODELS_DIR / config.LENGTH_RANGES_FILE).read_text(encoding="utf-8"))
    assert {"v51a", "v50"} <= set(ranges) and all(len(v) == 2 and v[0] < v[1] for v in ranges.values())
    d = pickle.loads((config.MODELS_DIR / config.END_MODELS_FILE).read_bytes())
    assert set(d) >= {"models", "theta"} and set(d["models"]) == {0, 20} and set(d["theta"]) == {0, 20}
    import torch
    net = torch.load(config.MODELS_DIR / config.READER_NET_FILE, map_location="cpu")
    assert net and all(hasattr(v, "shape") for v in net.values())
    from mousereach.segmentation.v3.stages import tray_number_train
    tray_number_train.Net().load_state_dict(net)          # the weights fit the network the stages build


def test_the_meta_file_names_every_fitted_file_and_what_it_needs():
    import json
    meta = json.loads((config.MODELS_DIR / config.META_FILE).read_text(encoding="utf-8"))
    assert set(meta["files"]) == {config.READER_NET_FILE, config.END_MODELS_FILE, config.LENGTH_RANGES_FILE}
    assert meta["files"][config.END_MODELS_FILE]["needs"]["scikit-learn"][0].isdigit()          # an exact version: it is a pickle


def test_a_missing_fitted_file_or_input_is_refused_before_anything_runs(tmp_path):
    from mousereach.segmentation.v3 import api
    with pytest.raises(FileNotFoundError):
        v3.segment_video(tmp_path / "none.mp4", tmp_path / "none.h5")
    (tmp_path / "m.pt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        api.check_fitted_files(tmp_path)


def test_pyproject_declares_what_the_package_needs():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'"torch>=', text)
    assert re.search(r'"scikit-learn>=1\.7\.2,<1\.8"', text)
    assert '"mousereach.segmentation.v3" = ["models/*.pt", "models/*.pkl", "models/*.json"]' in text


def test_every_substep_of_the_runner_names_a_stage_that_exists():
    subs = runner.chain_substeps() + runner.CACHE_PASS + runner.GRID_STEPS
    assert len(subs) > 100
    names = {p.stem for p in (PACKAGE / "stages").glob("*.py")}
    for sub in subs:
        if sub[0] == "run":
            assert sub[1] in names, sub
            assert callable(getattr(importlib.import_module("%s.stages.%s" % (v3.__name__, sub[1])), "stage_main", None)), sub
        elif sub[0] == "call":
            assert sub[1] in names, sub
            assert callable(getattr(importlib.import_module("%s.stages.%s" % (v3.__name__, sub[1])), sub[3], None)), sub
        elif sub[0] == "py":
            assert callable(sub[2])
    runner.purge()


def test_a_stage_is_imported_fresh_every_time():
    run_env.configure(PACKAGE, PACKAGE / "v.mp4", config.MODELS_DIR)
    runner.purge()
    first = runner.stage("edgesteps_common")
    first.MARK = 1
    runner.purge()
    second = runner.stage("edgesteps_common")
    assert second is not first and not hasattr(second, "MARK")
    runner.purge()
    assert not [n for n in sys.modules if n.startswith(runner.STAGES_PKG + ".")]

"""Where a trial's model files live, and how they are checked.

MODEL FILES ARE NOT PART OF THE CODE. A trial that needs fitted files (small image nets, fitted decision models) finds them in ONE folder named by the setting
``trial_outcome_steps.model_dir`` (the person's settings, else the lab's shared settings file: config.lab_setting). The folder is on the machine that runs the
pipeline, outside the git repository; each installation puts it where it keeps such files.

The folder holds a description file, ``trial_model.json``:

    {
      "name": "example_trial_models",          the model set's name; the trial asks for this name
      "version": "2.0.0",                       the model set's version; the trial asks for exactly this version
      "files": {"occ_seed0.pt": "<sha256>",     every file the trial loads, by its path inside the folder, with its SHA-256
                "decide.pkl": "<sha256>"},
      "requires": {"torch": "2.10", "scikit-learn": "1.7.2"}   optional, for a person: the library versions the files were written with
    }

A trial calls ``check_model_dir(context.model_dir, NAME, VERSION)`` before it loads anything. It gets back the files' full paths, or a reason. A missing folder, a
missing or unreadable description, another name or version, a missing file or a file whose SHA-256 differs is NOT a fault of the video: the trial raises
TrialUnavailable with that reason (``require_models`` does both), decides nothing, and the step logs the reason. The checksums are kept per file (size and time)
for the life of the process, so a file is hashed again only when it changes.

The version must match exactly: model files are written for one version of the trial's code, and a newer model is not "good enough" for older code.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from .interface import TrialUnavailable

DESCRIPTION_FILE = "trial_model.json"

_hash_cache: Dict[tuple, str] = {}


@dataclass
class ModelCheck:
    ok: bool
    why: str = ""
    description: Dict = field(default_factory=dict)
    files: Dict[str, Path] = field(default_factory=dict)


def sha256_of(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    hit = _hash_cache.get(key)
    if hit:
        return hit
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _hash_cache[key] = digest
    return digest


def check_model_dir(model_dir, name: str, version: str) -> ModelCheck:
    """Are the model files ``name`` ``version`` in ``model_dir``, whole? See the module docstring. Never raises."""
    if not model_dir:
        return ModelCheck(False, "no model folder is set (setting trial_outcome_steps.model_dir)")
    folder = Path(model_dir)
    if not folder.is_dir():
        return ModelCheck(False, "the model folder %s does not exist or cannot be reached" % folder)
    desc_path = folder / DESCRIPTION_FILE
    try:
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        if not isinstance(desc, dict):
            raise ValueError("it does not hold a description")
    except FileNotFoundError:
        return ModelCheck(False, "the model folder %s has no %s" % (folder, DESCRIPTION_FILE))
    except Exception as e:
        return ModelCheck(False, "%s in %s cannot be read (%s)" % (DESCRIPTION_FILE, folder, e))
    if str(desc.get("name")) != str(name) or str(desc.get("version")) != str(version):
        return ModelCheck(False, "the model folder holds %s %s; this trial needs %s %s"
                          % (desc.get("name"), desc.get("version"), name, version), desc)
    listed = desc.get("files")
    if not isinstance(listed, dict) or not listed:
        return ModelCheck(False, "%s in %s lists no files" % (DESCRIPTION_FILE, folder), desc)
    found: Dict[str, Path] = {}
    for rel, want in listed.items():
        p = (folder / rel)
        try:
            p.resolve().relative_to(folder.resolve())
        except (ValueError, OSError):
            return ModelCheck(False, "the model file %s lies outside the model folder" % rel, desc)
        if not p.is_file():
            return ModelCheck(False, "the model file %s is missing from %s" % (rel, folder), desc)
        try:
            got = sha256_of(p)
        except OSError as e:
            return ModelCheck(False, "the model file %s cannot be read (%s)" % (rel, e), desc)
        if str(want).lower() != got:
            return ModelCheck(False, "the model file %s is not the one %s describes (checksum differs)" % (rel, DESCRIPTION_FILE), desc)
        found[rel] = p
    return ModelCheck(True, "", desc, found)


def require_models(model_dir, name: str, version: str) -> Dict[str, Path]:
    """The model files' paths, or TrialUnavailable with the reason (the trial then decides nothing)."""
    check = check_model_dir(model_dir, name, version)
    if not check.ok:
        raise TrialUnavailable(check.why)
    return check.files


def describe_folder(model_dir, name: str, version: str, files: Dict[str, Path]) -> Path:
    """Write ``trial_model.json`` for ``files`` (paths inside ``model_dir``) -- for the person who installs a model set, and for tests."""
    folder = Path(model_dir)
    doc = {"name": name, "version": version,
           "files": {str(Path(p).resolve().relative_to(folder.resolve())).replace("\\", "/"): sha256_of(Path(p)) for p in files.values()}}
    out = folder / DESCRIPTION_FILE
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out


def model_dir_setting(settings: Optional[dict]) -> Optional[Path]:
    value = (settings or {}).get("model_dir")
    return Path(value) if value else None

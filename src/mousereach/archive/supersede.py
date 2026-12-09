"""
mousereach.archive.supersede -- non-destructive, versioned archiving of superseded
outputs.

When a video is reprocessed to a newer version its OLD outputs are NOT overwritten
-- they are moved aside, checksum-verified, into a version-stamped Archive tree so
the history is preserved and the CURRENT outputs (next to the video) stay clean.

Where: ``<pipeline root>/Analyzed/Archive/``. It sits under the finished tree,
not beside ``Unanalyzed/`` and ``Processing/``, because a top-level folder there
reads as a pipeline stage and nothing in the archive is waiting for anything.
Archived files keep their ORIGINAL names, so every walk of Analyzed skips any
folder named ``Archive`` (``pipeline/analyzed_tree.SUPERSEDED_DIR_NAMES``);
otherwise a superseded copy would be read as a live result. The top-level
``Archive/`` keeps only read-only historical source material, which this module
never writes into.

Layout (the DLC pose is stored ONCE per DLC generation; algo outputs live under
their algo-version subfolder, so N algo variants that share one pose never
duplicate the multi-MB h5/csv)::

    Analyzed/Archive/
      DLC Model 3.1/
        <pose: {stem}DLC_resnet50_..._100000.h5/.csv/_meta.pickle>   one copy/gen
        seg2.1.0_reach5.3.0_out2.4.4_asnNA/
          {stem}_reaches.json  {stem}_features.json  ...             algo outputs
          figures/   summary/                                        stats + figures
      README.txt                                                     the scheme

Rules honored (one live copy of the data, plus an archive of superseded results):
 - GT (``{stem}_unified_ground_truth.json``) and human reviews
   (``{stem}_causal_review.json``) are NEVER archived -- human truth stays with
   the video.
 - The video itself (``{stem}.mp4`` / ``.mkv``) is NEVER archived -- one live copy
   stays with the video; the collage can regenerate it if ever needed.
 - A person's cuts (``{stem}_segments.json`` with ``boundary_source: "human"``,
   written by the segmentation fixer) are archived ONLY when the file replacing
   them is a person's cuts too (a newer re-cut). Otherwise they stay in place
   and are reported under ``human_cuts_kept``. WHY: boundaries are frame
   numbers, valid whatever pose or algorithm version comes next, and the
   segmenter keeps a human file it finds (segmentation/core/batch.py) -- so a
   sweep that archives one is the only way a re-run or re-pose can replace a
   person's cuts with the algorithm's. A caller about to move an algorithm
   segments file on top of a kept one must refuse (archive/core.py does).
 - Moves are CHECKSUM-verified (sha256); the source is deleted ONLY after the copy
   is confirmed byte-identical at the destination.
 - The archive is never clobbered: an identical file already there -> the source is
   simply dropped; a same-named but DIFFERENT file -> the incoming one is versioned
   (``.1``, ``.2`` ...), never overwritten.

ASCII-only console output (Windows cp1252 consoles cannot print Unicode).
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from ..watcher.transfer import verify_file_hash

logger = logging.getLogger(__name__)

# --- file classification ----------------------------------------------------
_POSE_EXTS = (".h5", ".csv", ".pickle")
_ALGO_SUFFIXES = (
    "_reaches.json", "_features.json", "_pellet_outcomes.json",
    "_segments.json", "_processing_manifest.json", "_triage.json",
    "_reach_assignments.json",
    # The finalized per-video results table. Every entry above is .json, so this
    # one fell through: it is not a pose file either (no "DLC" in the name), so
    # _classify returned None and it was silently overwritten on every reprocess.
    # 1,250 of these exist on disk.
    "_results.csv",
)
# Human truth + the video: never archived by a reprocess.
_NEVER_SUFFIXES = (
    "_unified_ground_truth.json", "_causal_review.json", ".mp4", ".mkv",
)

# Known DLC generations -> friendly folder name (fallback derives from the scorer).
_DLC_GENERATION = {
    "DLC_resnet50_MPSAOct27shuffle1_100000": "DLC Model 3.1",
    "DLC_resnet101_MPSAOct27shuffle3_100000": "DLC Model 4.0",
}


def default_archive_root() -> Optional[Path]:
    """``<pipeline root>/Analyzed/Archive`` -- inside the finished tree, so the
    backup of the pipeline root covers it too. None if Analyzed is not
    configured (no NAS root).

    WHY under Analyzed and not a top-level ``Archive/``: a top-level folder
    beside ``Unanalyzed/`` and ``Processing/`` reads as a stage, and superseded
    outputs are not waiting for anything. The folder name stays ``Archive``
    because every walker of Analyzed skips that name
    (``pipeline/analyzed_tree.SUPERSEDED_DIR_NAMES``); renaming it here without
    updating that set would let superseded copies be read as live results.

    WHY the top-level ``Archive/`` is not used at all any more: it now holds
    only read-only historical source material (``Archive/historical``), which
    must never be written into."""
    from ..config import Paths
    analyzed = getattr(Paths, "ANALYZED_OUTPUT", None)
    return (Path(analyzed) / "Archive") if analyzed else None


def dlc_generation_label(scorer: Optional[str]) -> str:
    """Friendly ``DLC Model X.Y`` folder name for a DLC scorer string."""
    if scorer and scorer in _DLC_GENERATION:
        return _DLC_GENERATION[scorer]
    m = re.match(r"DLC_(\w+?)_.+?shuffle(\d+)_(\d+)", scorer or "")
    if m:
        return f"DLC {m.group(1)} sh{m.group(2)} snap{m.group(3)}"
    return "DLC unknown"


def algo_stack_label(versions: Optional[Dict]) -> str:
    """Compact algo-version subfolder name from a manifest's pipeline_versions."""
    v = versions or {}

    def s(key: str) -> str:
        val = v.get(key)
        return str(val) if val else "NA"

    return (f"seg{s('segmenter')}_reach{s('reach_detector')}"
            f"_out{s('outcome_detector')}_asn{s('assignment')}")


def _versioned_or_existing(src: Path, dst: Path) -> Path:
    """A non-clobbering variant of ``dst`` (append .1/.2/... before the suffix)
    -- unless one of the existing .N copies is already byte-identical to
    ``src``, in which case that copy is returned. WHY: a reprocess loop
    re-sweeps the same bytes every cycle; comparing only against the base name
    archived another identical multi-MB duplicate per lap."""
    i = 1
    while True:
        cand = dst.with_name(f"{dst.stem}.{i}{dst.suffix}")
        if not cand.exists():
            return cand
        if verify_file_hash(src, cand, "sha256"):
            return cand                # already archived under this version
        i += 1


def _checksummed_move(src: Path, dst: Path, keep_source: bool = False) -> Optional[Path]:
    """Copy ``src`` to ``dst``, verify sha256, then delete ``src``. Never clobbers:
    an identical file already at ``dst`` (base or any .N version) -> drop src and
    return the existing copy; a genuinely new same-named file -> version the
    incoming one. Returns the final dest, or None on failure (source left intact).

    ``keep_source``: copy and verify only; ``src`` stays where it is (see
    supersede_video_outputs)."""
    def _drop():
        if not keep_source:
            src.unlink()
    if dst.exists():
        if verify_file_hash(src, dst, "sha256"):
            _drop()                    # already archived, byte-identical
            return dst
        dst = _versioned_or_existing(src, dst)   # identical .N, or first free slot
        if dst.exists():
            _drop()                    # already archived under a .N version
            return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(str(src), str(dst))
    except OSError as e:
        logger.error(f"supersede copy failed {src} -> {dst}: {e}")
        if dst.exists():
            dst.unlink(missing_ok=True)
        return None
    if not verify_file_hash(src, dst, "sha256"):
        logger.error(f"supersede checksum mismatch, source kept: {src.name}")
        dst.unlink(missing_ok=True)
        return None
    _drop()
    return dst


def _classify(path: Path, video_id: str, old_scorer: Optional[str]) -> Optional[str]:
    """'pose' | 'algo' | 'never' | None (not this video's superseded output)."""
    name = path.name
    low = name.lower()
    for suf in _NEVER_SUFFIXES:
        if low.endswith(suf):
            return "never"
    if path.suffix.lower() in _POSE_EXTS and "DLC" in name:
        # Only the OLD generation's pose is superseded; a current-gen pose that
        # happens to sit here is left alone.
        if old_scorer and old_scorer in name:
            return "pose"
        return None
    for suf in _ALGO_SUFFIXES:
        if name.endswith(suf):
            return "algo"
    return None


def is_outcome_free_tray(video_id: str) -> bool:
    """Easy/Flat tray (config.is_outcome_free_tray); False if it cannot tell."""
    try:
        from ..config import is_outcome_free_tray as _free
        return bool(_free(video_id))
    except Exception:
        return False


def is_human_cuts(path) -> bool:
    """True when ``path`` is a segments file whose cuts a person set
    (``boundary_source: "human"``, the fixer's mark) or confirmed as they stand
    (``cuts_confirmed``): the same test as
    review.causal_review_io.cuts_taken_as_made. An unreadable file is not
    taken for a person's: it is reported by whoever reads it."""
    import json
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    from mousereach.review.causal_review_io import cuts_taken_as_made
    return cuts_taken_as_made(doc)


def segments_unreadable(path) -> Optional[str]:
    """Why the segments file ``path`` cannot be read as a segmentation, or None when it can or is not there. What an unreadable file holds cannot be told (it may be a
    person's cuts), so a step that would cut the video again over it refuses instead: a broken read is the machine's fault, never a reason to cut again."""
    import json
    p = Path(path)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return "%s cannot be read (%s)" % (p.name, e)
    return None if isinstance(doc, dict) else "%s does not hold a segmentation" % p.name


def _load_manifest(source_dir: Path, video_id: str) -> Optional[dict]:
    import json
    p = source_dir / f"{video_id}_processing_manifest.json"
    try:
        if p.is_file() and p.stat().st_size > 0:
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def supersede_video_outputs(
    video_id: str,
    source_dir,
    archive_root=None,
    *,
    manifest: Optional[dict] = None,
    extra_files: Optional[List[Path]] = None,
    dry_run: bool = False,
    only: Optional[set] = None,
    incoming: Optional[Dict[str, Path]] = None,
    keep_source: bool = False,
    listing: Optional[List[Path]] = None,
) -> Dict:
    """Move ``video_id``'s current (about-to-be-superseded) outputs from
    ``source_dir`` into the versioned Archive, checksum-verified, leaving the
    video + any GT/review in place.

    The old version is read from the video's processing manifest in ``source_dir``
    (or the ``manifest`` override): its DLC scorer picks the generation folder and
    its pipeline_versions picks the algo-stack subfolder. ``extra_files`` archives
    additional artifacts (e.g. figures/summary) into the algo-stack subfolder.

    ``incoming``: name -> path of the files the caller is about to put in
    ``source_dir``. Read only to decide a person's cuts: a human segments file
    is archived only when ``incoming`` holds a human segments file of the same
    name; otherwise it stays and is listed in ``human_cuts_kept`` (see the
    module docstring).

    ``keep_source``: put a checksum-verified COPY of each file in the Archive
    and leave the file itself in ``source_dir``. Filing uses it
    (archive/core.py): the previous generation must stay complete in the
    filed folder until the new one is swapped in, so a filing that stops
    part-way leaves the old results standing, and a copy of them is already
    kept in the Archive by the time anything in the folder changes.

    ``listing``: ``files_of_video(source_dir, video_id)`` as the caller took it
    a moment ago, for a caller that has just listed the folder itself and has
    changed nothing in it since (filing's dry run, archive/core.py): the folder
    is then not listed a second time, which on a big folder on a share costs
    seconds. Left out, the folder is listed here, as always.

    Returns a summary dict; never raises on an individual file (logs + continues)."""
    source_dir = Path(source_dir)
    archive_root = Path(archive_root) if archive_root else default_archive_root()
    if archive_root is None:
        return {"error": "no archive root (NAS not configured)", "pose": [], "algo": []}
    if manifest is None:
        manifest = _load_manifest(source_dir, video_id)
    scorer = ((manifest or {}).get("dlc_model") or {}).get("dlc_scorer")
    versions = (manifest or {}).get("pipeline_versions") or {}
    gen = dlc_generation_label(scorer)
    stack = algo_stack_label(versions)
    pose_dir = archive_root / gen
    algo_dir = archive_root / gen / stack

    summary = {"video_id": video_id, "generation": gen, "stack": stack,
               "archive_root": str(archive_root), "pose": [], "algo": [],
               "kept": [], "failed": [], "human_cuts_kept": [], "dry_run": dry_run}

    # The shared rule (pipeline.fsutil.files_of_video): never another video
    # whose stem merely begins with this one, never an unfinished copy.
    from mousereach.pipeline.fsutil import files_of_video
    candidates = sorted(listing if listing is not None
                        else files_of_video(source_dir, video_id))
    for f in candidates:
        if not f.is_file():
            continue
        # ``only``: sweep nothing the caller is not about to replace. WHY: a
        # RETRY of a partially-failed archive arrives with few local files, and
        # an unscoped sweep then treats the just-archived outputs as a previous
        # generation and guts the bundle -- a video can be archived with its
        # fresh outputs swept away (recoverable from here only because this move
        # never clobbers). The manual bring-current tool
        # passes no ``only`` and keeps the sweep-everything behaviour.
        if only is not None and f.name not in only:
            continue
        cat = _classify(f, video_id, scorer)
        if cat is None:
            continue
        if cat == "never":
            summary["kept"].append(f.name)
            continue
        # POLICY -- Easy and Flat trays are exempt from the person's-cuts rule.
        # On those trays filing replaces ANY segments file, a person's
        # included, with the algorithm's whole-video span. WHY: they are never
        # cut. The segmenter gives every Easy/Flat video one whole-video span
        # before it even looks for a person's cuts (segmentation/core/batch.py,
        # is_outcome_free_tray), so a run never produces a person's file for
        # one, and protecting a person's file here would refuse every filing of
        # such a video for good. The review tools treat those trays as uncut
        # (the segmentation fixer's queue releases them rather than asking for
        # cuts), so a person's cuts on one are not expected (see
        # docs/PIPELINE_AS_BUILT.md). Without this rule every filing
        # would replace such a file too.
        if (f.name.endswith("_segments.json") and is_human_cuts(f)
                and not is_outcome_free_tray(video_id)):
            repl = (incoming or {}).get(f.name)
            if repl is not None and Path(repl).is_file() and verify_file_hash(
                    f, Path(repl), "sha256"):
                # The same person's cuts coming back (a re-run kept them):
                # not a new generation, nothing to archive.
                summary["kept"].append(f.name)
                continue
            if repl is None or not is_human_cuts(repl):
                summary["kept"].append(f.name)
                summary["human_cuts_kept"].append(f.name)
                logger.info(f"{video_id}: a person's cuts ({f.name}) kept in "
                            f"place -- not replaced by algorithm cuts")
                continue
        dst = (pose_dir if cat == "pose" else algo_dir) / f.name
        if dry_run:
            summary[cat].append(f.name)
            continue
        res = _checksummed_move(f, dst, keep_source=keep_source)
        if res is None:
            summary["failed"].append(f.name)
        else:
            summary[cat].append(f.name)

    for f in (extra_files or []):
        f = Path(f)
        if not f.is_file():
            continue
        dst = algo_dir / f.name
        if dry_run:
            summary["algo"].append(f.name)
            continue
        res = _checksummed_move(f, dst)
        (summary["algo"] if res else summary["failed"]).append(f.name)

    if not dry_run and (summary["pose"] or summary["algo"]):
        write_archive_readme(archive_root)
    return summary


def write_archive_readme(archive_root: Path) -> None:
    """Write/refresh the Archive README documenting the layout. Best-effort."""
    archive_root = Path(archive_root)
    readme = archive_root / "README.txt"
    if readme.exists():
        return
    try:
        archive_root.mkdir(parents=True, exist_ok=True)
        readme.write_text(
            "MouseReach Archive -- superseded (old-version) outputs\n"
            "=====================================================\n\n"
            "This holds outputs from OLD processing generations, moved aside when a\n"
            "video was reprocessed to a newer version so the current outputs (next\n"
            "to the video in Analyzed/<project>/<cohort>/) stay clean. Nothing here\n"
            "was deleted from a video -- it was moved here, checksum-verified.\n\n"
            "This folder sits under Analyzed/, but it is NOT live data. The files\n"
            "keep their original names, so every tool that walks Analyzed/ skips\n"
            "any folder named Archive; that is the only thing keeping these copies\n"
            "from being read as current results. Do not rename this folder, and\n"
            "do not copy files out of it into a cohort folder.\n\n"
            "Layout:\n"
            "  DLC Model <gen>/                      one DLC generation\n"
            "    <stem>DLC_<net>_...h5/.csv/.pickle  the pose, stored ONCE per gen\n"
            "    seg<v>_reach<v>_out<v>_asn<v>/      one algo stack that ran on it\n"
            "        <stem>_reaches.json ...         that stack's algo outputs\n"
            "        figures/  summary/              its figures + summary stats\n\n"
            "The pose is shared across every algo stack in the same DLC generation,\n"
            "so many algo variants never duplicate the multi-MB pose files.\n\n"
            "NEVER archived (these stay with the video): the video (.mp4/.mkv),\n"
            "ground truth (_unified_ground_truth.json), human review\n"
            "(_causal_review.json). Those are human truth or the irreplaceable-ish\n"
            "source and belong with the current data.\n",
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning(f"could not write Archive README: {e}")

"""The result of the tray-chain segmenter as a plain JSON record, and the precomputed results built from it.

One video, one record (``<video id>.json``): what segment_video returned (every boundary with its frame, the pellet it starts, whether the segmenter decided it, why and by
which rule; every pellet with its stretch) and what it was computed from (the video file and the pose file, by size and modification time) and by which code (the version of
the chain). The same record is how the worker process hands its result to the process that started it, and how a bulk job leaves results for later.

A PRECOMPUTED RESULT IS USED ONLY WHEN IT IS PROVEN TO BE THE ONE THE STEP WOULD COMPUTE. ``lookup`` answers (result, "") for a record whose code version is the version of
the code that is running, whose code is the code that is running (below), and whose video file and pose file have the size and modification time recorded in it; every other
record -- a different code version, other code, a changed file, an unreadable record, a record of another video -- is ignored with the reason, and the caller computes.

WHICH CODE: the segmenter's code is the package segmentation/v3, and a version string alone does not say that it is unchanged. The package has a content hash
(``package_hash``: its files' paths and bytes, line endings of text files made alike). A record made by this tool's worker carries that hash (``code_sha256``) and counts
only when it is the hash of the running package. A record of the bulk job carries the commit it ran from (``code_commit``) and no hash; it counts only when that commit is
``CODE_COMMIT`` AND the running package's hash is ``PACKAGE_SHA256``, the hash of the package at that commit (the package has not changed since: checked with git by the
tests). A record that names neither is not used. The folder that holds the records is a setting of the lab
(``segmentation.precomputed_results_dir``); unset, nothing is looked up.
"""
import hashlib
import json
import os
from pathlib import Path

# A modification time is compared with this much give: a copy to another disk (FAT, a share) rounds times to two seconds.
MTIME_SLACK_S = 2.0

RECORD_FORMAT = 1

# The code the bulk job's records were made by: the commit of feature/segmenter-v3-package it ran from, the chain's version string, and the content hash of the package
# at that commit (package_hash of segmentation/v3 as committed there). The package must hash to PACKAGE_SHA256 for a record that names only the commit to count; a change to
# the segmenter's code changes the hash and so stops every such record, whatever its version string says.
CODE_COMMIT = "4e7a94ad70d0a92873d6b61c8ea40c2c385976d4"
PACKAGE_SHA256 = "5fc222d0eca905e2c6b7c19e458d1478a231f46a0748a98497644c59c37a26eb"
_TEXT_SUFFIXES = (".py", ".json", ".txt", ".md")
_package_hash_cache = {}


def hash_files(items) -> str:
    """SHA-256 over ``(relative path with / separators, bytes)`` pairs, in path order; the line endings of text files are made alike first, so a checkout with CRLF and the
    repository's own text hash the same"""
    h = hashlib.sha256()
    for rel, data in sorted(items, key=lambda it: it[0]):
        if rel.endswith(_TEXT_SUFFIXES):
            data = data.replace(b"\r\n", b"\n")
        h.update(rel.encode("utf-8") + b"\0" + str(len(data)).encode("ascii") + b"\0" + data)
    return h.hexdigest()


def package_hash(package_dir=None) -> str:
    """The content hash of the segmenter's package (segmentation/v3; byte caches excluded), once per process"""
    root = Path(package_dir) if package_dir else Path(__file__).resolve().parent.parent / "v3"
    key = str(root)
    if key not in _package_hash_cache:
        items = [(p.relative_to(root).as_posix(), p.read_bytes()) for p in sorted(root.rglob("*"))
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
        _package_hash_cache[key] = hash_files(items)
    return _package_hash_cache[key]


def file_stat(path):
    """{path, size, mtime} of a file"""
    st = os.stat(str(path))
    return {"path": str(path), "size": int(st.st_size), "mtime": float(st.st_mtime)}


def result_to_record(res, video_path, pose_path, seconds=None, code_commit=""):
    """The record of one SegmentResult (a SegmentResult of mousereach.segmentation.v3), stamped with the content hash of the code that is running"""
    closing = res.closing_boundary
    return {
        "format": RECORD_FORMAT,
        "video": res.video_id,
        "version": res.version,
        "code_commit": code_commit,
        "code_sha256": package_hash(),
        "n_frames": int(res.n_frames),
        "seconds": None if seconds is None else round(float(seconds), 1),
        "n_boundaries": len(res.boundaries),
        "n_decided": int(res.n_decided_pellets),
        "fewer_presentations": bool(res.fewer_presentations),
        "closing": None if closing is None else {"index": closing.index, "frame": closing.frame, "rule": closing.rule, "reason": closing.reason},
        "boundaries": [{"index": b.index, "frame": b.frame, "pellet": b.pellet, "decided": b.decided, "reason": b.reason, "rule": b.rule} for b in res.boundaries],
        "pellets": [{"number": p.number, "decided": p.decided, "start": p.start, "end": p.end, "reason": p.reason, "proof": p.proof, "step": p.step,
                     "rule_start": getattr(p, "rule_start", ""), "rule_end": getattr(p, "rule_end", "")} for p in res.pellets],
        "video_file": file_stat(video_path),
        "pose_file": file_stat(pose_path),
    }


def record_to_result(rec):
    """The SegmentResult a record holds (the types of mousereach.segmentation.v3.result)"""
    from mousereach.segmentation.v3.result import Boundary, Pellet, SegmentResult

    def bnd(d):
        return Boundary(index=int(d["index"]), frame=int(d["frame"]), pellet=None if d.get("pellet") is None else int(d["pellet"]), decided=bool(d["decided"]),
                        reason=str(d.get("reason") or ""), rule=str(d.get("rule") or ""))

    bounds = [bnd(d) for d in rec.get("boundaries") or []]
    closing = rec.get("closing")
    closing_b = None
    if closing:
        closing_b = next((b for b in bounds if b.index == int(closing["index"]) and b.frame == int(closing["frame"])), None)
        if closing_b is None:
            closing_b = bnd(dict(closing, decided=True, pellet=None))
    pels = [Pellet(number=int(p["number"]), decided=bool(p["decided"]), start=p.get("start"), end=p.get("end"), reason=str(p.get("reason") or ""),
                   rule_start=str(p.get("rule_start") or ""), rule_end=str(p.get("rule_end") or ""), proof=str(p.get("proof") or ""), step=p.get("step"))
            for p in rec.get("pellets") or []]
    secs = rec.get("seconds")
    return SegmentResult(boundaries=bounds, closing_boundary=closing_b, fewer_presentations=bool(rec.get("fewer_presentations")),
                         n_decided_pellets=int(rec.get("n_decided") or 0), pellets=pels, version=str(rec.get("version") or ""), n_frames=int(rec.get("n_frames") or 0),
                         video_id=str(rec.get("video") or ""), seconds={"total": secs} if secs is not None else {}, work_dir=None, modules_loaded=[])


def write_record(rec, path):
    """one-step write (a record is never seen half written)"""
    from mousereach.pipeline.fsutil import write_json_atomic
    write_json_atomic(Path(path), rec, indent=1)


def read_record(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _same_file(recorded, path):
    """None when ``path`` is the file the record was computed from; else why not"""
    if not isinstance(recorded, dict) or recorded.get("size") is None or recorded.get("mtime") is None:
        return "the record does not say which file it was computed from"
    try:
        have = file_stat(path)
    except OSError as e:
        return "the file cannot be read (%s)" % e
    if int(recorded["size"]) != have["size"]:
        return "its size is %d, the record has %d" % (have["size"], int(recorded["size"]))
    if abs(float(recorded["mtime"]) - have["mtime"]) > MTIME_SLACK_S:
        return "its modification time differs from the record"
    return None


def _code_problem(rec):
    """None when the record was made by the code that is running (module docstring, "WHICH CODE"); else why not"""
    try:
        running = package_hash()
    except OSError as e:
        return "the segmenter's code cannot be read to check it against the record (%s)" % e
    sha = rec.get("code_sha256")
    if sha:
        return None if str(sha) == running else "it was computed by other code (package hash %s, the running package is %s)" % (str(sha)[:12], running[:12])
    commit = str(rec.get("code_commit") or "").strip().lower()
    if not commit:
        return "it does not say which code computed it"
    if len(commit) < 7 or not CODE_COMMIT.startswith(commit):
        return "it was computed by commit %s, not by the code this tool declares (%s)" % (commit[:12], CODE_COMMIT[:8])
    if running != PACKAGE_SHA256:
        return "it was computed by commit %s, and the segmenter's code has changed since" % CODE_COMMIT[:8]
    return None


def lookup(results_dir, video_id, video_path, pose_path, code_version):
    """``(result, why)``: the precomputed result for this video, or ``(None, why it is not used)``.

    Used only when the record is ``<results_dir>/<video_id>.json``, names this video, was computed by ``code_version`` (the version of the chain that is running) with the
    code that is running (``_code_problem``), and its video file and pose file have the size and modification time that were recorded. ``results_dir`` unset (None or
    empty) means the feature is off."""
    if not results_dir:
        return None, "no folder of precomputed results is set"
    path = Path(results_dir) / ("%s.json" % video_id)
    if not path.is_file():
        return None, "no precomputed result for this video"
    try:
        rec = read_record(path)
    except Exception as e:
        return None, "the precomputed result cannot be read (%s)" % e
    if not isinstance(rec, dict) or "error" in rec and "boundaries" not in rec:
        return None, "the precomputed record holds an error, not a result"
    if str(rec.get("video")) != str(video_id):
        return None, "the precomputed record is of another video (%s)" % rec.get("video")
    if str(rec.get("version")) != str(code_version):
        return None, "computed by code version %s, this is %s" % (rec.get("version"), code_version)
    why = _code_problem(rec)
    if why:
        return None, why
    for key, p, what in (("video_file", video_path, "video"), ("pose_file", pose_path, "pose file")):
        why = _same_file(rec.get(key), p)
        if why:
            return None, "the %s is not the one it was computed from: %s" % (what, why)
    try:
        return record_to_result(rec), ""
    except Exception as e:
        return None, "the precomputed record is not a result (%s)" % e

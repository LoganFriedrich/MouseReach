"""Forget named multi-animal recordings, so the pipeline takes them up as new.

For each named recording this deletes its row, the rows of the single-animal
videos cut from it, everything keyed to them, and their claims (shared claim
rows and claim marker files). No video or result file is touched.

``local_only`` leaves the shared records and markers alone. WHY: once one
machine has cleared them and the recording is in the queue again, another
machine may already have claimed and cut it; clearing the shared records a
second time would delete that live work.

``forget_by_name`` is the whole action, checks included: the command
(``mousereach-watch-unresolvable --forget-recordings``) and the dashboard's
"Redo a recording" window both call it, so they cannot differ.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

EMPTY_SLOT = "CNT0000"


def single_stems(recording: str) -> List[str]:
    """DATE_IDS_SESSION.mkv -> DATE_ID_SESSION for every filled slot."""
    parts = Path(recording).stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"not a recording file name: {recording!r}")
    date, ids, session = parts
    return [f"{date}_{i}_{session}" for i in ids.split(",") if i and i != EMPTY_SLOT]


def _in(column: str, values: list):
    return f"{column} IN ({','.join('?' * len(values))})", values


def _apply(conn, counts: dict, label: str, table: str, where: str,
           params: list, dry_run: bool) -> None:
    n = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", tuple(params)).fetchone()[0]
    counts[label] = n
    if n and not dry_run:
        conn.execute(f"DELETE FROM {table} WHERE {where}", tuple(params))


def forget_recordings(db, recordings: Iterable[str], coordinator=None,
                      marker_dirs: Optional[list] = None, dry_run: bool = False,
                      local_only: bool = False) -> dict:
    """Returns {label: how many rows or files were (or would be) deleted}.

    ``marker_dirs`` is a list of (folder, suffix). Raises on a database error
    and ValueError on a name that is not a recording's, before anything is
    deleted.
    """
    names = [Path(r).name for r in recordings]
    stems = sorted({s for n in names for s in single_stems(n)})
    counts: dict = {}
    if not names:
        return counts
    collages = names + [Path(n).stem for n in names]

    # Shared records first: if they cannot be reached, nothing local is gone yet.
    if not local_only:
        if coordinator is not None and Path(coordinator.db_path).exists():
            coordinator.ensure_tables()
            raw = coordinator.engine.raw_connection()
            try:
                conn = raw.cursor()
                tables = {r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
                by_collage, c_params = _in("collage_id", collages)
                ids = set(stems)
                for table in ("pipeline_videos", "videos"):
                    if table in tables:
                        ids.update(r[0] for r in conn.execute(
                            f"SELECT video_id FROM {table} WHERE {by_collage}",
                            tuple(c_params)).fetchall())
                ids = sorted(ids)
                if "processing_log" in tables:
                    _apply(conn, counts, "shared processing_log", "processing_log",
                           *_in("video_id", ids + names), dry_run)
                for table, column, values in (("pipeline_videos", "video_id", ids),
                                              ("videos", "video_id", ids),
                                              ("pipeline_collages", "filename", names)):
                    if table in tables:
                        _apply(conn, counts, f"shared {table}", table,
                               *_in(column, values), dry_run)
                raw.commit()
            finally:
                raw.close()

    with db._state_write() as conn:
        by_collage, c_params = _in("collage_id", collages)
        ids = set(stems)
        ids.update(r[0] for r in conn.execute(
            f"SELECT video_id FROM videos WHERE {by_collage}", c_params).fetchall())
        ids = sorted(ids)
        for table, column, values in (("processing_log", "video_id", ids + names),
                                      ("videos", "video_id", ids),
                                      ("collages", "filename", names)):
            where, params = _in(column, values)
            if dry_run:
                counts[table] = conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]
            else:
                _apply(conn, counts, table, table, where, params, dry_run)

    if not local_only:
        for folder, suffix in marker_dirs or []:
            found = [p for p in (Path(folder) / f"{s}{suffix}" for s in ids) if p.is_file()]
            counts[f"claim markers *{suffix}"] = len(found)
            if not dry_run:
                for p in found:
                    p.unlink()
    return counts


def default_marker_dirs() -> list:
    from mousereach.config import Paths
    dirs = []
    if getattr(Paths, "DLC_STAGING", None):
        dirs.append((Path(Paths.DLC_STAGING) / ".claims", ".claimed"))
    if getattr(Paths, "REVIEW_ROOT", None):
        dirs.append((Path(Paths.REVIEW_ROOT) / ".return_claims", ".claim"))
    return dirs


class ForgetRefused(RuntimeError):
    """Not done, and why, in words for a person. Nothing was changed."""


def _open_shared(local_only: bool):
    """The shared records, or None when they are not to be touched."""
    if local_only:
        return None
    from mousereach.watcher.coordination import PipelineCoordinator
    coordinator = PipelineCoordinator()
    if coordinator.db_path is None or not Path(coordinator.db_path).exists():
        raise ForgetRefused("the shared database cannot be reached; nothing changed.")
    return coordinator


def _open_local(db_path):
    from mousereach.watcher.db import WatcherDB
    # WatcherDB creates a missing file: an empty one would "forget" nothing
    # and look like success.
    if not Path(db_path).exists():
        raise ForgetRefused(f"Watcher database not found at {db_path}.")
    return WatcherDB(Path(db_path))


def forget_by_name(db_path, recordings: Iterable[str], dry_run: bool = False,
                   local_only: bool = False, expect: Optional[dict] = None,
                   require_stopped: bool = False) -> dict:
    """``forget_recordings`` on this machine's records. Returns its counts.

    ``expect``: the counts a preview showed; when they differ now, nothing is
    deleted, so a person never deletes something other than what they read.
    ``require_stopped``: hold the one-watcher-per-machine lock while working,
    and refuse when a watcher has it (it works from the same rows).
    """
    from mousereach.watcher import singleton

    names = list(recordings)
    lock = None
    if require_stopped:
        try:
            lock = singleton.acquire_watcher_lock()
        except singleton.LockUnavailable:
            pass  # not checkable here (not Windows), as for every other start
        else:
            if lock is None:
                raise ForgetRefused(
                    "A watcher (or a run of the pipeline) is working on this computer. "
                    "Stop it, then try again. Nothing was changed.")
    try:
        coordinator = _open_shared(local_only)
        db = _open_local(db_path)
        kwargs = dict(coordinator=coordinator,
                      marker_dirs=None if local_only else default_marker_dirs(),
                      local_only=local_only)
        if expect is not None and forget_recordings(db, names, dry_run=True, **kwargs) != expect:
            raise ForgetRefused(
                "The records changed since the preview, so nothing was deleted. "
                "Press Preview again and read the new counts.")
        return forget_recordings(db, names, dry_run=dry_run, **kwargs)
    finally:
        singleton.release_watcher_lock(lock)


def report_lines(n_named: int, counts: dict, dry_run: bool) -> List[str]:
    """What the command prints, and the window shows, for one run."""
    return ([f"Recordings named: {n_named}"]
            + [f"  {label}: {n}" for label, n in counts.items()]
            + ["DRY RUN -- nothing was written." if dry_run else "Deleted."])


def known_recordings(db_path, local_only: bool = False) -> List[str]:
    """Recording file names this machine (and, unless ``local_only``, the
    shared records) has on record, sorted. Names the tool cannot read as a
    recording's are left out: it could not forget them."""
    coordinator = _open_shared(local_only)
    db = _open_local(db_path)
    conn = db._get_connection()
    try:
        found = {r[0] for r in conn.execute("SELECT filename FROM collages").fetchall()}
        # A machine that did not cut a recording knows it only from its videos.
        children = {r[0] for r in conn.execute(
            "SELECT DISTINCT collage_id FROM videos WHERE collage_id IS NOT NULL").fetchall()}
    finally:
        conn.close()
    if coordinator is not None:
        found.update(coordinator.get_all_collage_states())
    stems = {Path(n).stem for n in found}
    found.update(c for c in children if c and Path(c).stem not in stems)

    def readable(name):
        try:
            single_stems(name)
        except ValueError:
            return False
        return True
    return sorted(n for n in found if readable(n))

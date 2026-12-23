"""
State management for the MouseReach watcher.

Provides high-level operations on top of WatcherDB:
- Discovery of new files
- Filename validation + quarantine
- File stability checking
- Priority-based work queue
- Stall detection
"""

import logging
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

from mousereach.watcher.db import WatcherDB
from mousereach.watcher.validator import (
    validate_collage_filename, validate_single_filename, quarantine_file
)
from mousereach.watcher.transfer import check_file_stable_quick
from mousereach.config import WatcherConfig

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {'.mkv', '.avi', '.mp4', '.mov', '.wmv'}

# Names copy programs give a file while it is still being written, renaming it
# once complete. A single with one of these endings is never taken in: it is
# by definition unfinished, and the finished name will appear. Defence in
# depth, stated so nobody relies on it alone: today the .mp4-only rule already
# rejects these names, so this matters only if that rule is ever widened.
# (This pipeline's own '.part' files are written into Processing/Posed by
# DLCOrchestrator._stage_files, not into the singles folder.)
from mousereach.pipeline.fsutil import TEMP_SUFFIXES, glob_in_folder  # noqa: E402  (one list)


def _scandir_files(folder: Path) -> List[Path]:
    """The regular files at the top of ``folder``, from ONE listing.

    os.scandir hands back each entry's type with the listing (on Windows it
    comes in the same directory read), so DirEntry.is_file() asks the share
    nothing more. Path.iterdir() followed by Path.is_file() asks once per
    name -- on a network share that is one round trip per file, every scan.
    An entry whose type cannot be read is left out, as is_file() would.
    """
    files = []
    with os.scandir(folder) as it:
        for entry in it:
            try:
                if entry.is_file():
                    files.append(Path(entry.path))
            except OSError:
                continue
    return files


def _same_path(recorded: str, listed: Path) -> bool:
    """True when a recorded path names the file just listed. String
    comparison only (case and separators normalised): no request to disk."""
    def norm(p) -> str:
        return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))
    try:
        return norm(recorded) == norm(listed)
    except (TypeError, ValueError):
        return False


@dataclass
class WorkItem:
    """A unit of work for the orchestrator."""
    type: str          # "collage_crop", "single_dlc", "single_process", "single_archive"
    id: str            # video_id or collage filename
    source_path: Path
    tray_type: str     # P, E, F
    priority: int      # Lower = higher priority (0 = highest)


class WatcherStateManager:
    """High-level state management for the watcher pipeline."""

    def __init__(self, db: WatcherDB, config: WatcherConfig):
        """
        Initialize state manager.

        Args:
            db: WatcherDB instance
            config: WatcherConfig instance
        """
        self.db = db
        self.config = config
        # Set by the processing role: function(row) -> True when a 'failed'
        # row whose posed files are in the posed folder goes back to intake
        # (orchestrator.ProcessingOrchestrator._failed_intake_due). None: the
        # posed-folder scan leaves failed rows alone.
        self.failed_intake_due = None
        # Singles seen in the shared singles folder but not yet stable:
        # {normalised path: (size, modified time ns, when either last changed)}.
        # In memory on purpose: the videos table has no size columns, and a
        # watcher restart simply waits the stability time again.
        self._single_sightings: Dict[str, Tuple[int, int, float]] = {}
        # Collages that failed and used up their retries while their file is
        # still in the intake folder: {filename: last validation_error}.
        # Rebuilt by every discover_new_collages, so a collage whose file was
        # taken away, or that was fixed, drops off. The DLC watcher lists them
        # for a person (DLCOrchestrator._list_parked_collages). WHY: a parked
        # collage with only a DEBUG line would have no screen name it, and the
        # sessions on it would never be cut.
        self.parked_collages: Dict[str, str] = {}
        self._parked_warned: set = set()

    @staticmethod
    def _nas_root():
        try:
            from mousereach.config import Paths
            return Paths.NAS_ROOT
        except Exception:
            return None

    def apply_recording_issue_marks(self, intake: Optional[Path] = None) -> List[str]:
        """Read the recording-issue reason files on the shared drive and take
        this machine's rows for those recordings to 'recording_issue'
        (watcher/recording_issue.py says why the reason file is the signal
        every machine shares). Called once per scan, before the intake is
        read. Never raises.

        Also here, for the same reason: a repair of a recording's size that was
        stopped half way is finished, so the scan finds the recording again."""
        from mousereach.watcher import recording_issue, recording_repair
        if intake is not None:
            recording_repair.recover(intake)
        nas = self._nas_root()
        if not nas:
            return []
        return recording_issue.apply_marks(self.db, nas, intake)

    def discover_new_collages(self, scan_dir: Path) -> List[str]:
        """
        Scan directory for new collage videos and register them.

        Args:
            scan_dir: Directory to scan for videos

        Returns:
            List of newly registered filenames
        """
        if not scan_dir or not scan_dir.exists():
            logger.debug(f"Scan directory does not exist: {scan_dir}")
            return []

        newly_registered = []
        parked: Dict[str, str] = {}

        # ONE directory listing, and no per-file request to the share for a
        # collage already on record. WHY: this runs every poll on every GPU
        # node over the intake folder, which keeps every collage ever filmed
        # (well over a thousand). The old loop asked the share twice per file
        # -- Path.is_file() on each listed name, then is_file() again on the
        # row's recorded path -- so a scan cost two network round trips per
        # collage. On a healthy link that was the whole ~10 s scan; when one
        # node's link to the share slowed to seconds per request, the same
        # scan took over two hours and the node stopped posing. os.scandir
        # returns each entry's file/folder type with the listing itself, so
        # entry.is_file() costs nothing more, and a recorded path that IS the
        # listed path needs no check: the listing just showed the file there.
        # (tests/test_discover_collages_no_per_file_requests.py)
        listed = _scandir_files(scan_dir)

        for file_path in listed:
            # Check extension
            if file_path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            filename = file_path.name

            # Skip if already in database -- but first make sure the row points
            # at this file. A row whose source_path is not a real path (older
            # cross-node recovery wrote the owning hostname there) blocks the
            # collage permanently: it is skipped here because the row exists, and
            # it fails in _process_collage because the path does not.
            if self.db.collage_exists(filename):
                try:
                    known = self.db.get_collage(filename) or {}
                    recorded = (known.get('source_path') or '').strip()
                    if not recorded or (not _same_path(recorded, file_path)
                                        and not Path(recorded).is_file()):
                        self.db.set_collage_source_path(filename, str(file_path))
                        logger.info(
                            f"Collage {filename}: recorded path was not a file "
                            f"({recorded!r}); corrected to {file_path}")
                    # A 'quarantined' collage whose file is back in the
                    # intake folder was released by a person under its old
                    # name (_recheck_released_collage).
                    # A 'recording_issue' collage whose file is back in the
                    # intake: with its reason file gone, a person released
                    # it -- check it again from the start (the recording
                    # check runs again before any cut). With the reason file
                    # still there, the move was interrupted and the scan's
                    # recording_issue.apply_marks finishes it.
                    if known.get('state') == 'recording_issue':
                        from mousereach.watcher import recording_issue as _ri
                        folder = _ri.problematic_dir(self._nas_root())
                        if folder is not None and not _ri.reason_path(folder, filename).exists():
                            self.db.update_collage_state(filename, 'validated',
                                                         validation_error=None)
                            logger.info(f"Collage {filename}: back in the intake without "
                                        f"its recording-issue reason file; checked again "
                                        f"(recording_issue -> validated)")
                            newly_registered.append(filename)
                        continue
                    if known.get('state') == 'quarantined':
                        try:
                            if self._recheck_released_collage(file_path, filename):
                                newly_registered.append(filename)
                        except Exception as e:
                            # A WARNING, not the debug line below: the
                            # file then sits in the intake folder unhandled.
                            logger.warning(f"Collage {filename}: released from "
                                           f"quarantine but could not be checked "
                                           f"again: {e}")
                        continue
                    # A 'failed' collage whose file is still present gets
                    # re-validated. 'failed' -> 'validated' is the state
                    # machine's own retry edge, but nothing ever took it: this
                    # skip block dropped the file because the row existed, so
                    # one transient failure (an old state-machine bug, a blip
                    # mid-crop) parked the collage permanently. The retry
                    # counter keeps a deterministically broken file from
                    # retrying forever.
                    if known.get('state') == 'failed':
                        retries = int(known.get('retry_count') or 0)
                        max_r = int(getattr(self.config, 'max_retries', 3) or 3)
                        if retries < max_r:
                            self.db.update_collage_state(
                                filename, 'validated',
                                retry_count=retries + 1)
                            logger.info(
                                f"Collage {filename}: failed -> validated "
                                f"(retry {retries + 1}/{max_r}; file present)")
                        else:
                            error = known.get('validation_error') or 'no error recorded'
                            parked[filename] = error
                            # WARNING once per collage per watcher run: it
                            # needs a person, but the scan runs every poll.
                            if filename not in self._parked_warned:
                                self._parked_warned.add(filename)
                                logger.warning(
                                    f"Collage {filename}: failed and out of "
                                    f"retries ({retries}/{max_r}); left in the "
                                    f"intake folder for a person. Last error: "
                                    f"{error}")
                except Exception as e:
                    logger.debug(f"Could not check collage path for {filename}: {e}")
                continue

            # Validate filename
            result = validate_collage_filename(filename)

            if result.valid:
                # Register in database
                collage_id = self.db.register_collage(
                    filename=filename,
                    source_path=str(file_path)
                )

                # Update with parsed metadata
                if result.parsed:
                    self.db.update_collage_state(
                        filename=filename,
                        new_state='validated',
                        date=result.parsed['date'],
                        animal_ids=','.join(result.parsed['animal_ids']),
                        tray_suffix=f"{result.parsed['tray_type']}{result.parsed['tray_run']}"
                    )
                else:
                    # No parsed metadata - stay in discovered state
                    pass

                newly_registered.append(filename)
                logger.info(f"Registered new collage: {filename}")

            else:
                # Invalid filename - quarantine
                quarantine_dir = self.config.get_quarantine_dir()
                quarantine_file(
                    file_path,
                    quarantine_dir,
                    reason=result.error
                )

                # Register as quarantined in DB
                collage_id = self.db.register_collage(
                    filename=filename,
                    source_path=str(file_path)
                )
                self.db.mark_quarantined(filename, reason=result.error, is_collage=True)

                logger.warning(f"Quarantined collage: {filename} - {result.error}")

        self.parked_collages = parked
        return newly_registered

    @staticmethod
    def _is_single_intake_name(file_path: Path, scan_dir: Path) -> bool:
        """Could this path be a single waiting to be taken in? Name rules only.

          * .mp4 only (cut singles are always mp4);
          * never a temporary name (TEMP_SUFFIXES): the file is still being
            written and will be renamed when it is complete;
          * never a name, or a folder on the way to it, starting with "." --
            hidden helper files (a Mac's "._<name>.mp4" beside every copy ends
            in .mp4) and the claim area ``.inflight`` (watcher/single_claim.py),
            where a video another node has already taken sits.

        The folder part is defence in depth: discover_new_singles reads only
        the top of the folder, so it never meets a path inside ``.inflight``
        today. It is kept so that a future recursive scan cannot adopt another
        node's claimed video.
        """
        name = file_path.name
        if name.lower().endswith(TEMP_SUFFIXES):
            return False
        try:
            parts = file_path.relative_to(scan_dir).parts
        except ValueError:
            parts = (name,)
        if any(part.startswith('.') for part in parts):
            return False
        return file_path.suffix.lower() == '.mp4'

    def _single_is_stable(self, file_path: Path) -> bool:
        """True once this single's size and modified time have not changed for
        ``config.stability_wait_seconds`` across polls.

        WHY: a video still being copied onto the share exists under its final
        name from the first byte. Registering it at once made it work for a
        GPU node straight away, and the node copied (and posed) whatever part
        had arrived. Collages have always waited like this
        (check_collage_stability); the size rule is the same one
        (transfer.check_file_stable_quick). The modified time is compared too
        because some copy programs set the final size first and fill it in.
        The first sighting never counts as stable, so every single waits at
        least one poll.
        """
        sightings = self.__dict__.setdefault('_single_sightings', {})
        key = os.path.normcase(os.path.abspath(str(file_path)))
        try:
            mtime_ns = file_path.stat().st_mtime_ns
        except OSError:
            sightings.pop(key, None)
            return False
        recorded_size, recorded_mtime, changed_at = sightings.get(key, (None, None, None))
        if recorded_mtime is not None and recorded_mtime != mtime_ns:
            recorded_size = None            # written to since last poll: wait again
        wait = getattr(self.config, 'stability_wait_seconds', 60)
        if wait is None:
            wait = 60
        is_stable, size, change_time = check_file_stable_quick(
            file_path, recorded_size,
            min_stable_seconds=wait,
            last_change_time=changed_at)
        if is_stable:
            sightings.pop(key, None)
            return True
        sightings[key] = (size, mtime_ns, change_time)
        return False

    # ------------------------------------------------------------------
    # Files released from quarantine under their old name
    #
    # WHY: a quarantined file keeps its row (state 'quarantined'). Both
    # intake scans skipped every file that already had a row, so a file a
    # person released from quarantine WITHOUT renaming it -- the Quarantine
    # tab pre-fills the old name, and a name can become valid when a
    # validator rule is corrected -- sat in the intake folder for ever while
    # the panel had said the watcher would pick it up. Only a new name made a
    # new row. Now such a file is checked again: a valid name takes the
    # state machine's own 'quarantined' -> 'validated' edge with its parsed
    # details and the old error cleared; a name still invalid is quarantined
    # again, with a fresh note saying why, exactly as a new file would be.
    # ------------------------------------------------------------------

    def _requarantine(self, file_path: Path, identifier: str, error: str,
                      is_collage: bool) -> None:
        quarantine_file(file_path, self.config.get_quarantine_dir(), reason=error)
        self.db.mark_quarantined(identifier, reason=error, is_collage=is_collage)
        logger.warning(f"Released file {file_path.name} still has an invalid "
                       f"name; quarantined again - {error}")

    def _recheck_released_collage(self, file_path: Path, filename: str) -> bool:
        """Check again a quarantined collage whose file is back in the intake
        folder. True when it now goes on as 'validated'."""
        result = validate_collage_filename(filename)
        if not result.valid:
            self._requarantine(file_path, filename, result.error, is_collage=True)
            return False
        fields = {'source_path': str(file_path), 'validation_error': None}
        if result.parsed:
            fields.update(
                date=result.parsed['date'],
                animal_ids=','.join(result.parsed['animal_ids']),
                tray_suffix=f"{result.parsed['tray_type']}{result.parsed['tray_run']}")
        self.db.update_collage_state(filename, 'validated', **fields)
        logger.info(f"Collage {filename}: released from quarantine; "
                    f"quarantined -> validated")
        return True

    def _recheck_released_single(self, file_path: Path, video_id: str) -> bool:
        """Check again a quarantined single whose file is back in the intake
        folder (and stable). True when it now goes on as 'validated'."""
        result = validate_single_filename(file_path.name)
        if not result.valid:
            self._requarantine(file_path, video_id, result.error, is_collage=False)
            return False
        fields = {'current_path': str(file_path), 'source_path': str(file_path),
                  'error_message': None}
        if result.parsed:
            for key in ('date', 'animal_id', 'experiment', 'cohort', 'subject',
                        'tray_type'):
                fields[key] = result.parsed[key]
        self.db.update_state(video_id, 'validated', **fields)
        logger.info(f"Single video {video_id}: released from quarantine; "
                    f"quarantined -> validated")
        return True

    @staticmethod
    def _queue_now_configured(row: dict) -> bool:
        """True for a row parked because this node had no DLC queue
        (single_claim.NO_DLC_QUEUE_REASON) once a queue IS configured here.
        WHY only then: re-driven while there is still no queue, the row would
        go validated -> unresolvable on every poll; never re-driven, a video
        this node cut waited for ever once nobody else took it, even after a
        person had configured the queue. Never raises."""
        try:
            from mousereach.config import Paths
            from mousereach.watcher.single_claim import NO_DLC_QUEUE_REASON
            return (row.get('state') == 'unresolvable'
                    and (row.get('error_message') or '').startswith(NO_DLC_QUEUE_REASON)
                    and bool(Paths.DLC_QUEUE))
        except Exception:
            return False

    def discover_new_singles(self, scan_dir: Path) -> List[str]:
        """
        Scan directory for new single-animal videos and register them.

        A single is registered (as 'validated', i.e. ready to be taken by a
        GPU node) only once it is stable (_single_is_stable) -- and a misnamed
        one is quarantined only then too, because moving a file mid-copy
        breaks the copy and files a truncated video. Temporary names and
        dot-names are never taken in (_is_single_intake_name). Only the top of
        the folder is read, so a video claimed into ``.inflight`` is not seen.

        A row this node parked 'unresolvable' because the video waits in the
        shared folder (single_claim.REDRIVE_REASONS: it left the folder before
        this node could take it, or this node put it there for any node --
        cut but not kept, or given back on pausing) is validated again when
        the video is at the top of the folder and stable. So is a row parked
        because this node had no DLC queue (single_claim.NO_DLC_QUEUE_REASON),
        once it has one (_queue_now_configured).

        Args:
            scan_dir: Directory to scan for videos

        Returns:
            List of newly registered (or re-validated) video_ids
        """
        if not scan_dir or not scan_dir.exists():
            logger.debug(f"Scan directory does not exist: {scan_dir}")
            return []

        from mousereach.config import get_video_id
        from mousereach.watcher.single_claim import REDRIVE_REASONS

        newly_registered = []
        seen = set()

        # One listing, file types included (_scandir_files): no request to
        # the share per name just to learn it is a file.
        for file_path in _scandir_files(scan_dir):
            if not self._is_single_intake_name(file_path, scan_dir):
                continue

            filename = file_path.name
            seen.add(os.path.normcase(os.path.abspath(str(file_path))))

            # Generate video_id
            video_id = get_video_id(filename)

            # Already in the database: skip -- unless it is a row parked because
            # this very file had left the folder, and the file is back; or a
            # row whose copy into this node's DLC queue failed and that may
            # be tried again (_copy_failed_retry_due).
            row = self.db.get_video(video_id)
            if row is not None and row.get('state') == 'quarantined':
                # Released from quarantine under its old name: checked again
                # once the copy back has finished (_recheck_released_single).
                try:
                    if (self._single_is_stable(file_path)
                            and self._recheck_released_single(file_path, video_id)):
                        newly_registered.append(video_id)
                except Exception as e:
                    # One file that cannot be checked must not stop the scan
                    # for every other single; it is tried again next poll.
                    logger.warning(f"Single video {video_id}: released from "
                                   f"quarantine but could not be checked again: {e}")
                continue
            if row is not None:
                came_back = ((row.get('state') == 'unresolvable'
                              and (row.get('error_message') or '').startswith(REDRIVE_REASONS))
                             or self._copy_failed_retry_due(row)
                             or self._queue_now_configured(row))
                if came_back and self._single_is_stable(file_path):
                    # Not while a node still holds a claim of that name: then
                    # the file is a second copy dropped in while the first is
                    # out being posed, not the video coming back. Re-driving it
                    # would pose the video twice.
                    try:
                        from mousereach.watcher.single_claim import inflight_ids
                        holder = inflight_ids().get(video_id)
                    except Exception:
                        holder = None
                    if holder:
                        logger.debug(f"Single video {video_id}: a same-named file is "
                                     f"back, but {holder} still holds a claim on it; "
                                     f"not taken again")
                        continue
                    self.db.update_state(video_id, 'validated',
                                         current_path=str(file_path),
                                         source_path=str(file_path),
                                         error_message=None)
                    newly_registered.append(video_id)
                    logger.info(f"Single video {video_id} is back in the shared singles "
                                f"folder; ready to be taken again")
                continue

            if not self._single_is_stable(file_path):
                logger.debug(f"Single video {filename}: not stable yet; waiting")
                continue

            # Validate filename
            result = validate_single_filename(filename)

            if result.valid:
                # Register in database with parsed metadata
                metadata = {}
                if result.parsed:
                    metadata = {
                        'date': result.parsed['date'],
                        'animal_id': result.parsed['animal_id'],
                        'experiment': result.parsed['experiment'],
                        'cohort': result.parsed['cohort'],
                        'subject': result.parsed['subject'],
                        'tray_type': result.parsed['tray_type'],
                    }

                self.db.register_video(
                    video_id=video_id,
                    source_path=str(file_path),
                    **metadata
                )

                # Update to validated state
                self.db.update_state(video_id, 'validated', current_path=str(file_path))

                newly_registered.append(video_id)
                logger.info(f"Registered new single video: {video_id}")

            else:
                # Invalid filename - quarantine
                quarantine_dir = self.config.get_quarantine_dir()
                quarantine_file(
                    file_path,
                    quarantine_dir,
                    reason=result.error
                )

                # Register as quarantined in DB
                self.db.register_video(
                    video_id=video_id,
                    source_path=str(file_path)
                )
                self.db.mark_quarantined(video_id, reason=result.error, is_collage=False)

                logger.warning(f"Quarantined single video: {video_id} - {result.error}")

        # Forget files that are no longer there (taken, removed, renamed), so
        # the sightings cannot grow without bound and a same-named file dropped
        # later starts its wait afresh.
        sightings = self.__dict__.setdefault('_single_sightings', {})
        for key in list(sightings):
            if key not in seen:
                del sightings[key]

        return newly_registered

    # How long a single whose copy into this node's DLC queue failed waits
    # before the intake offers it again (see _copy_failed_retry_due).
    COPY_RETRY_WAIT_S = 3600

    def _copy_failed_retry_due(self, row: dict) -> bool:
        """True for a 'failed' row whose copy from the shared singles folder
        into this node's DLC queue failed (its error starts with
        single_claim.COPY_FAILED_REASON), that has retries left
        (error_count < watcher.max_retries) and whose last failure is at
        least COPY_RETRY_WAIT_S old. The caller then validates it again once
        the file is back at the top of the folder, stable and claimed by
        nobody -- exactly as it does for a failed collage.

        WHY: a GPU node's work loop has no job list for 'failed' rows, so a
        copy that failed (a full disk, a dropped share) was never retried by
        this node, only by a person or another node -- with one GPU node, never.
        WHY the wait and the limit: without them a node with a full disk
        would copy a whole video every couple of minutes, for ever."""
        from mousereach.watcher.single_claim import COPY_FAILED_REASON
        if row.get('state') != 'failed':
            return False
        if not (row.get('error_message') or '').startswith(COPY_FAILED_REASON):
            return False
        max_retries = getattr(self.config, 'max_retries', 3)
        if max_retries is None:
            max_retries = 3
        if int(row.get('error_count') or 0) >= int(max_retries):
            return False
        try:
            last = datetime.fromisoformat(row.get('last_error_at') or '')
        except (TypeError, ValueError):
            return True                     # no time recorded: nothing to wait for
        return (datetime.now() - last).total_seconds() >= self.COPY_RETRY_WAIT_S

    def _intake_copy_retry_due(self, row: dict) -> bool:
        """True when an intake parked for a failed copy (db.INTAKE_COPY_FAILED
        in its message) may be tried again: its last attempt
        (last_error_at) is old enough -- COPY_RETRY_WAIT_S after the first
        failed copy, growing after each later one (db.retry_wait_seconds) --
        and it has an attempt left (error_count < watcher.max_retries). A row
        with no time recorded is due -- there is nothing to wait for. The same
        limit as a single whose copy into a DLC queue failed
        (_copy_failed_retry_due)."""
        from mousereach.watcher.db import retry_wait_seconds
        max_retries = getattr(self.config, 'max_retries', 3) or 3
        if int(row.get('error_count') or 0) >= int(max_retries):
            return False
        try:
            last = datetime.fromisoformat(row.get('last_error_at') or '')
        except (TypeError, ValueError):
            return True
        wait = retry_wait_seconds(row.get('error_count'), self.COPY_RETRY_WAIT_S)
        return (datetime.now() - last).total_seconds() >= wait

    def _held_or_filed_instead(self, video_id: str, mp4_path: Path,
                               staging_dir: Path) -> bool:
        """For a posed video this server has NO row for: record it as held
        or filed, instead of taking it in, when the shared drive says so.
        True when a row was recorded (the caller then takes nothing in).

          * its bundle is in a review queue (or being routed into one): the
            row gets that queue's state -- a person holds the video;
          * it is filed and the posed pose is the one it was filed with (same
            DLC scorer): the row is 'archived' -- nothing new to analyse.
        A filed video with a DIFFERENT pose in the posed folder is new pose
        information and is taken in as before.

        WHY: a held or filed video's posed copy stays in the posed folder
        (the intake copies it and does not remove it). A server whose
        database has no row for it -- rebuilt, replaced, or a row never
        written -- would register that copy as new work, analyse the video
        again and route it into the queue folder that already held it. The
        GPU side has asked the shared drive this question before every pose
        for a long time (locate.held_or_filed_on_share)."""
        from mousereach.watcher.locate import held_or_filed_on_share
        verdict = held_or_filed_on_share(video_id)
        if not verdict:
            return False
        state, why = verdict
        if state == 'archived':
            from mousereach.pipeline.manifest import select_pose_file
            from mousereach.watcher import repose
            posed_h5 = select_pose_file(glob_in_folder(staging_dir, f"{video_id}DLC*.h5"),
                                        expected_scorer=repose.declared_scorer() or None)
            filed_with = repose._archived_scorer(video_id)
            if not filed_with or posed_h5 is None or repose.scorer_of(posed_h5) != filed_with:
                return False            # a new pose of a filed video: taken in
            why = f"{why}, with this same pose"
        self.db.register_video(video_id=video_id, source_path=str(mp4_path),
                               current_path=str(mp4_path))
        self.db.force_state(video_id, state,
                            reason=f"posed copy found with no row, but {why}; "
                                   f"recorded as such rather than taken in")
        self.db.log_step(video_id, 'intake', 'skipped', message=why)
        logger.info(f"{video_id}: in the posed folder, but {why}; recorded as "
                    f"'{state}', not taken in")
        return True

    def discover_dlc_staged(self, staging_dir: Path, should_stop=None) -> List[str]:
        """
        Scan DLC staging directory for new DLC-complete video+h5 pairs.

        Used by the Processing Server to discover videos that a GPU node
        has staged to the NAS after running DLC inference.

        Args:
            staging_dir: Directory to scan (Paths.DLC_STAGING)
            should_stop: optional function that says true when the watcher
                has been asked to stop. Asked before every video, never
                inside one (a video is registered and set to its state in one
                go), so the first pass after a start -- thousands of videos --
                ends within the time one video takes. What it did not reach
                is found by the next scan.

        Returns:
            List of newly discovered video_ids
        """
        if not staging_dir or not staging_dir.exists():
            logger.debug(f"Staging directory does not exist: {staging_dir}")
            return []

        from mousereach.config import get_video_id
        from mousereach.watcher.db import INTAKE_COPY_FAILED, INTAKE_MISS_REASON

        newly_registered = []
        looked_at = set()

        # Scan for DLC h5 files (the definitive output of DLC)
        for h5_path in staging_dir.glob("*DLC*.h5"):
            if should_stop is not None and should_stop():
                logger.info("Posed-folder scan: stopped between videos (stop requested)")
                break
            # Extract video_id from DLC filename (e.g. "20250704_CNT0101_P1DLC_..." -> "20250704_CNT0101_P1")
            video_id = h5_path.stem.split("DLC")[0].rstrip('_')
            if video_id in looked_at:
                continue            # a second pose of the same video
            looked_at.add(video_id)

            # Already in the database: skip -- unless intake parked the row
            # because the video's posed files were not all here when it
            # looked (db.INTAKE_MISS_REASON) and they are here now. Such a
            # row goes straight back to 'dlc_complete', the waiting-work state
            # the intake selects. WHY here: a scan that skips every known
            # video would never deliver the re-drive the intake's comment promises;
            # the row would come back only through the re-pose adoption, as a re-run
            # of a filed video in the lowest-priority bucket.
            row = self.db.get_video(video_id)
            # A row left at 'discovered' is a registration below that did not
            # finish: the row was written but the move to 'dlc_complete' (a
            # second write) failed, or the watcher stopped between the two.
            # Nothing else picks such a row up, so it is registered again here
            # (register_video keeps the existing row; the move is made now).
            if row is not None and row.get('state') == 'discovered':
                logger.info(f"{video_id}: its registration from the posed folder did "
                            f"not finish (left at 'discovered'); finishing it now")
                row = None
            if row is not None:
                message = row.get('error_message') or ''
                missed = (row.get('state') == 'unresolvable'
                          and message.startswith(INTAKE_MISS_REASON))
                # A row parked because a copy FAILED (its files were all
                # here) waits before it is tried again: otherwise every pass
                # would copy the video and throw it away again, for ever. The
                # intake counts the attempts and marks the row 'failed' at the
                # limit, so the wait is the only thing to check here.
                if missed and INTAKE_COPY_FAILED in message:
                    missed = self._intake_copy_retry_due(row)
                # A video that failed for a machine reason with no files on
                # this disk (its pose missing here, an error while it was
                # taken in) is taken in again from here, a few times, with a
                # growing wait (failed_intake_due says when).
                failed_back = False
                if (not missed and row.get('state') == 'failed'
                        and self.failed_intake_due is not None):
                    try:
                        failed_back = bool(self.failed_intake_due(row))
                    except Exception:
                        failed_back = False
                mp4_path = staging_dir / f"{video_id}.mp4"
                try:
                    back = (missed or failed_back) and mp4_path.is_file()
                except OSError:
                    back = False
                if back and failed_back:
                    from mousereach.pipeline.manifest import select_pose_file
                    from mousereach.watcher import repose
                    chosen = select_pose_file(
                        glob_in_folder(staging_dir, f"{video_id}DLC*.h5"),
                        expected_scorer=repose.declared_scorer() or None) or h5_path
                    tries = int(row.get('error_count') or 0)
                    # error_count is kept: it is what bounds the tries.
                    self.db.force_state(
                        video_id, 'dlc_complete',
                        reason=f"failed ({message or 'no error recorded'}); its posed "
                               f"files are in the posed folder, taken in again "
                               f"(automatic try {tries + 1})",
                        dlc_output_path=str(chosen), current_path=str(mp4_path),
                        error_message=None, log_level=logging.INFO)
                    self.db.log_step(video_id, 'intake', 'retry',
                                     message=f"taken in again after a failure: {message}")
                    newly_registered.append(video_id)
                    logger.info(f"{video_id}: failed with no files on this machine "
                                f"({message or 'no error recorded'}); its posed files "
                                f"are here, so it is taken in again "
                                f"(automatic try {tries + 1})")
                    continue
                if back:
                    from mousereach.pipeline.manifest import select_pose_file
                    from mousereach.watcher import repose
                    chosen = select_pose_file(
                        glob_in_folder(staging_dir, f"{video_id}DLC*.h5"),
                        expected_scorer=repose.declared_scorer() or None) or h5_path
                    self.db.force_state(
                        video_id, 'dlc_complete',
                        reason="its posed files are all in the posed folder now; "
                               "taken in again",
                        dlc_output_path=str(chosen), current_path=str(mp4_path),
                        error_message=None, log_level=logging.INFO)
                    newly_registered.append(video_id)
                    logger.info(f"{video_id}: its posed files are back in the posed "
                                f"folder; ready for intake again")
                continue

            # Find matching video file
            mp4_path = staging_dir / f"{video_id}.mp4"
            if not mp4_path.exists():
                logger.debug(f"No matching video for DLC output: {h5_path.name}")
                continue

            # A posed video with no row may be held for a person or already
            # filed; ask the shared drive first (_held_or_filed_instead).
            if self._held_or_filed_instead(video_id, mp4_path, staging_dir):
                continue

            # Validate filename
            result = validate_single_filename(mp4_path.name)

            if result.valid:
                # Register with parsed metadata, directly at dlc_complete state
                metadata = {}
                if result.parsed:
                    metadata = {
                        'date': result.parsed['date'],
                        'animal_id': result.parsed['animal_id'],
                        'experiment': result.parsed['experiment'],
                        'cohort': result.parsed['cohort'],
                        'subject': result.parsed['subject'],
                        'tray_type': result.parsed['tray_type'],
                    }

                self.db.register_video(
                    video_id=video_id,
                    source_path=str(mp4_path),
                    current_path=str(mp4_path),
                    dlc_output_path=str(h5_path),
                    **metadata
                )

                # Set directly to dlc_complete — DLC already done by a GPU node.
                # Bypass normal transition chain (validated→dlc_queued→...→dlc_complete)
                self.db.force_state(
                    video_id, 'dlc_complete',
                    reason="posed on another machine; found in the posed folder",
                    dlc_output_path=str(h5_path),
                    current_path=str(mp4_path),
                    # Routine: every posed video arrives this way (force_state
                    # says why the level can be lowered).
                    log_level=logging.INFO,
                )

                newly_registered.append(video_id)
                logger.info(f"Discovered staged DLC output: {video_id}")

            else:
                # Invalid filename - quarantine
                quarantine_dir = self.config.get_quarantine_dir()
                quarantine_file(
                    mp4_path,
                    quarantine_dir,
                    reason=result.error
                )

                self.db.register_video(
                    video_id=video_id,
                    source_path=str(mp4_path)
                )
                self.db.mark_quarantined(video_id, reason=result.error, is_collage=False)

                logger.warning(f"Quarantined staged video: {video_id} - {result.error}")

        return newly_registered

    def check_collage_stability(self, filename: str) -> bool:
        """
        Check if a collage file is stable (not actively being written).

        Updates database with new size/timestamps if size changed.

        Args:
            filename: Collage filename

        Returns:
            True if file is stable, False otherwise
        """
        collage = self.db.get_collage(filename)
        if not collage:
            logger.warning(f"Collage not found in database: {filename}")
            return False

        source_path = Path(collage['source_path'])
        if not source_path.exists():
            logger.warning(f"Collage file does not exist: {source_path}")
            return False

        # Get current size and last change time from DB
        recorded_size = collage['file_size']
        last_change_str = collage['last_size_change_at']

        # Convert timestamp to float
        last_change_time = None
        if last_change_str:
            try:
                dt = datetime.fromisoformat(last_change_str)
                last_change_time = dt.timestamp()
            except Exception:
                pass

        # Check stability
        is_stable, current_size, change_time = check_file_stable_quick(
            source_path,
            recorded_size,
            min_stable_seconds=self.config.stability_wait_seconds,
            last_change_time=last_change_time
        )

        # Update database with new size if changed
        if current_size != recorded_size:
            self.db.update_file_size(filename, current_size)

        # If stable, update state
        if is_stable and collage['state'] == 'validated':
            self.db.update_collage_state(filename, 'stable')
            logger.info(f"Collage now stable: {filename}")
            return True

        return is_stable

    def get_next_work_item(self) -> Optional[WorkItem]:
        """
        Get the next highest-priority work item from the queue.

        Priority order:
        1. Stable collages waiting to crop (priority=0)
        2. Singles waiting for DLC (priority=1)
        3. Singles waiting for post-DLC processing (priority=2)
        4. Singles ready for archive (priority=3)

        Returns:
            WorkItem or None if no work available
        """
        # Priority 0: Collages ready to crop
        collages = self.db.get_collages_in_state('stable')
        if collages:
            c = collages[0]
            return WorkItem(
                type='collage_crop',
                id=c['filename'],
                source_path=Path(c['source_path']),
                tray_type=c['tray_suffix'][0] if c.get('tray_suffix') else 'P',
                priority=0
            )

        # Priority 1: Singles waiting for DLC
        videos = self.db.get_videos_in_state('validated')
        if videos:
            v = videos[0]
            return WorkItem(
                type='single_dlc',
                id=v['video_id'],
                source_path=Path(v['current_path']) if v.get('current_path') else Path(v['source_path']),
                tray_type=v.get('tray_type', 'P'),
                priority=1
            )

        # Priority 2: Singles with DLC complete, waiting for processing
        videos = self.db.get_videos_in_state('dlc_complete')
        if videos:
            v = videos[0]
            return WorkItem(
                type='single_process',
                id=v['video_id'],
                source_path=Path(v['current_path']) if v.get('current_path') else Path(v['source_path']),
                tray_type=v.get('tray_type', 'P'),
                priority=2
            )

        # Priority 3: Singles processed and ready for archive
        videos = self.db.get_videos_in_state('processed')
        if videos:
            v = videos[0]
            return WorkItem(
                type='single_archive',
                id=v['video_id'],
                source_path=Path(v['current_path']) if v.get('current_path') else Path(v['source_path']),
                tray_type=v.get('tray_type', 'P'),
                priority=3
            )

        # No work available
        return None

    def get_stalled_items(self, timeout_minutes: int = 60) -> List[dict]:
        """
        Find items stuck in running states for longer than timeout.

        Args:
            timeout_minutes: How long before considering an item stalled

        Returns:
            List of dicts with id, state, time_stalled (minutes)
        """
        stalled = []
        cutoff = datetime.now() - timedelta(minutes=timeout_minutes)

        # Check collages in running states
        for state in ['cropping']:
            collages = self.db.get_collages_in_state(state)
            for c in collages:
                started_at_str = c.get('crop_started_at')
                if not started_at_str:
                    continue

                try:
                    started_at = datetime.fromisoformat(started_at_str)
                    if started_at < cutoff:
                        stalled_minutes = (datetime.now() - started_at).total_seconds() / 60
                        stalled.append({
                            'id': c['filename'],
                            'type': 'collage',
                            'state': state,
                            'time_stalled_minutes': stalled_minutes
                        })
                except Exception:
                    pass

        # Check videos in running states
        running_states = ['dlc_running', 'processing', 'archiving']
        timestamp_fields = {
            'dlc_running': 'dlc_started_at',
            'processing': 'processing_started_at',
            'archiving': 'archived_at'  # Note: archiving uses archived_at as start
        }

        for state in running_states:
            videos = self.db.get_videos_in_state(state)
            for v in videos:
                ts_field = timestamp_fields.get(state)
                if not ts_field:
                    continue

                started_at_str = v.get(ts_field)
                if not started_at_str:
                    continue

                try:
                    started_at = datetime.fromisoformat(started_at_str)
                    if started_at < cutoff:
                        stalled_minutes = (datetime.now() - started_at).total_seconds() / 60
                        stalled.append({
                            'id': v['video_id'],
                            'type': 'video',
                            'state': state,
                            'time_stalled_minutes': stalled_minutes
                        })
                except Exception:
                    pass

        return stalled

"""Filesystem hardening shared by the pipeline stages and the watcher.

WHY THIS EXISTS
---------------
A reviewer GUI (or an indexer/backup pass) briefly holding a pipeline file
surfaces as PermissionError winerror 5/32 (errno 13) and clears within
seconds. Work items died on exactly this, three ways:
a copy's destination, a copy's cleanup unlink, and finally a stage's own
OUTPUT WRITE (reach save_results, with the file open in a review tool). The
copy paths were hardened in watcher.transfer; this module is the shared
primitive so the STAGE WRITERS get the same absorption -- and so the
"is this lock transient?" rule lives in exactly one place.

Semantics: bounded retries, then the LAST error is re-RAISED. A write that
still fails after retries must fail loudly so the orchestrator marks the
video failed -- swallowing it would strand a stage with no output and no
alarm.
"""
from __future__ import annotations

import builtins
import json
import logging
import re
import time
from pathlib import Path

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 2.0

# Test seams: retries are exercised without real files or real sleeping.
_open = builtins.open


def sha256_file(path) -> str:
    """sha256 hex digest of a file's content, chunked."""
    import hashlib
    h = hashlib.sha256()
    with _open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_transient_lock(e: OSError) -> bool:
    """A lock that plausibly clears in seconds, worth retrying.

    Windows sharing violations arrive as winerror 5 (access denied) or 32
    (sharing violation); through Python both usually carry errno 13."""
    return getattr(e, "winerror", None) in (5, 32) or e.errno == 13


def retry_transient(fn, attempts: int = RETRY_ATTEMPTS,
                    base_delay: float = RETRY_BASE_DELAY, what: str = ""):
    """Run ``fn()``; retry on transient locks; re-raise the last error.

    Non-transient errors raise immediately -- retrying "disk full" or
    "no such directory" only delays the real answer.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except OSError as e:
            if attempt < attempts and is_transient_lock(e):
                time.sleep(base_delay * attempt)
                continue
            raise


def dump_json_with_retry(path, data, attempts: int = RETRY_ATTEMPTS,
                         base_delay: float = RETRY_BASE_DELAY,
                         **json_kwargs) -> None:
    """``json.dump`` to ``path``, absorbing transient holds on the file.

    The whole open+dump is one attempt (a partial write from a failed dump
    must not survive as the "output"); after the retries the last error
    raises, so a genuinely stuck file still fails the stage loudly.
    """
    path = Path(path)

    def _attempt():
        with _open(path, "w") as f:
            json.dump(data, f, **json_kwargs)

    retry_transient(_attempt, attempts=attempts, base_delay=base_delay,
                    what=str(path))


# ---------------------------------------------------------------------------
# Atomic replacement of a whole file
# ---------------------------------------------------------------------------
#
# WHY: review files, ground truth, routing records and stage outputs were
# written in place (open "w", then write). Opening for writing empties the file
# first, so a crash, a killed window or a lost share connection part-way
# through leaves a truncated file. Readers treat an unreadable review copy as
# "no answers" and an unreadable ground-truth file as "no ground truth", so a
# torn write silently loses a person's work instead of failing.
#
# The writers below never open the real file for writing. They write the whole
# content to a temporary file in the SAME folder, flush it to disk, and then
# swap it in with one os.replace. A reader sees either the old complete file or
# the new complete file, never a mix. If anything fails, the old file is left
# exactly as it was and the temporary file is removed.
#
# The temporary name starts with a dot: ".<name>.<random>.tmp". WHY: the review
# router and the archiver take every file whose name STARTS WITH the video's
# stem; a temporary file named "<stem>....tmp" left by a crash would be carried
# along as if it were one of the video's outputs. A dot-name never matches a
# stem, and remove_leftover_temps finds it again by the same pattern.
#
# os.replace is retried: on Windows (and over SMB) it is refused with a sharing
# violation while another program has the destination open, which clears in
# seconds. After the retries the error is raised, so a stuck file fails loudly.

REPLACE_ATTEMPTS = 5
REPLACE_BASE_DELAY = 1.0


def _temp_prefix(path: Path) -> str:
    return "." + path.name + "."


def _fsync_file(p) -> None:
    """Flush a closed file's content to disk (best effort on shares that do
    not support it -- the replace is still atomic)."""
    import os
    # Read-write, not read-only: on Windows flushing a file needs write access
    # (a read-only handle's flush fails and would be silently skipped).
    try:
        fd = os.open(str(p), os.O_RDWR | getattr(os, "O_BINARY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _keep_mode(tmp: Path, path: Path) -> None:
    """Give the temporary file the permissions the replaced file had (or the
    usual 0644 for a new file). WHY: mkstemp creates its file readable by its
    owner only, and after the rename that would be the real file's mode -- on a
    POSIX share other users could no longer read a review or ground truth. (On
    Windows chmod only sets or clears read-only; this leaves it writable.)"""
    import os
    import stat
    try:
        mode = stat.S_IMODE(os.stat(str(path)).st_mode)
    except OSError:
        mode = 0o644
    try:
        os.chmod(str(tmp), mode)
    except OSError:
        pass


def _unlink_temp(p) -> bool:
    """Delete one of our temporary files; True when it is gone.

    WHY the second try: _keep_mode gives the temporary file the replaced
    file's permissions, so when that file is read-only (and the replace is
    therefore refused) the temporary file is read-only too, and on Windows a
    read-only file cannot be deleted. It is made writable and deleted again,
    so a refused write never leaves a temporary file behind."""
    import os
    import stat
    try:
        os.unlink(str(p))
        return True
    except FileNotFoundError:
        return True
    except OSError:
        pass
    try:
        os.chmod(str(p), stat.S_IREAD | stat.S_IWRITE)
        os.unlink(str(p))
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _replace_into_place(tmp: Path, path: Path, attempts: int,
                        base_delay: float) -> None:
    import os
    _keep_mode(tmp, path)
    try:
        retry_transient(lambda: os.replace(str(tmp), str(path)),
                        attempts=attempts, base_delay=base_delay,
                        what=str(path))
    except BaseException:
        _unlink_temp(tmp)
        raise


def write_text_atomic(path, text: str, encoding: str = "utf-8",
                      attempts: int = REPLACE_ATTEMPTS,
                      base_delay: float = REPLACE_BASE_DELAY) -> Path:
    """Replace ``path`` with ``text`` in one step (see the block comment above).

    The folder must exist. On failure the old file is untouched, no temporary
    file is left, and the error is raised."""
    import os
    import tempfile
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=_temp_prefix(path), suffix=".tmp",
                                    dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except BaseException:
        _unlink_temp(tmp)
        raise
    _replace_into_place(tmp, path, attempts, base_delay)
    return path


def write_json_atomic(path, data, attempts: int = REPLACE_ATTEMPTS,
                      base_delay: float = REPLACE_BASE_DELAY,
                      trailing_newline: bool = False, **json_kwargs) -> Path:
    """Replace ``path`` with ``data`` as JSON in one step.

    The JSON text is built BEFORE anything touches the disk, so data that
    cannot be serialised raises with the old file untouched. ``json_kwargs``
    go to ``json.dumps`` (indent, default, ...)."""
    text = json.dumps(data, **json_kwargs)
    if trailing_newline:
        text += "\n"
    return write_text_atomic(path, text, attempts=attempts,
                             base_delay=base_delay)


def copy_file_atomic(src, dest, attempts: int = REPLACE_ATTEMPTS,
                     base_delay: float = REPLACE_BASE_DELAY) -> Path:
    """Copy ``src`` over ``dest`` in one step, keeping ``src``'s modified time
    (as shutil.copy2 does). ``dest``'s folder must exist."""
    import os
    import shutil
    import tempfile
    dest = Path(dest)
    fd, tmp_name = tempfile.mkstemp(prefix=_temp_prefix(dest), suffix=".tmp",
                                    dir=str(dest.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(str(src), str(tmp))
        _fsync_file(tmp)
    except BaseException:
        _unlink_temp(tmp)
        raise
    _replace_into_place(tmp, dest, attempts, base_delay)
    return dest


def stage_copy(src, dest) -> Path:
    """Copy ``src`` to a temporary file beside ``dest`` (same folder, named
    like every temporary file here: ".<name>.<random>.tmp") and return that
    file's path; ``dest`` itself is not touched. The copy keeps ``src``'s
    modified time and is checked to be the same size. On failure nothing is
    left behind and the error is raised.

    WHY: a mover that must put several files in place together (filing a
    video's whole generation, archive/core.py) copies every file in first
    under a name no reader takes for the real one, and only then swaps them
    in with rename_with_retry (as archive_video does) -- a rename inside one folder, which is quick and
    cannot leave half a file."""
    import os
    import shutil
    import tempfile
    dest = Path(dest)
    fd, tmp_name = tempfile.mkstemp(prefix=_temp_prefix(dest), suffix=".tmp",
                                    dir=str(dest.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(str(src), str(tmp))
        _fsync_file(tmp)
        if tmp.stat().st_size != Path(src).stat().st_size:
            raise OSError(f"the copy of {Path(src).name} came out a different size")
    except BaseException:
        _unlink_temp(tmp)
        raise
    return tmp


def aside_path(path) -> Path:
    """A free temporary name beside ``path`` (".<name>.<random>.tmp") to move
    the current file to while a new one takes its place (the renames in archive_video, archive/core.py). Only the
    name is chosen; nothing is created."""
    import uuid
    path = Path(path)
    return path.with_name(f"{_temp_prefix(path)}{uuid.uuid4().hex[:12]}.old.tmp")


def rename_with_retry(src, dst, attempts: int = REPLACE_ATTEMPTS,
                      base_delay: float = REPLACE_BASE_DELAY) -> None:
    """``os.replace(src, dst)``, retried while another program briefly holds
    one of them (retry_transient). Raises the last error. Unlike the atomic
    writers it removes nothing when it fails: the caller decides."""
    import os
    retry_transient(lambda: os.replace(str(src), str(dst)),
                    attempts=attempts, base_delay=base_delay, what=str(dst))


def remove_leftover_temps(path) -> int:
    """Delete temporary files a crashed atomic write of ``path`` left behind.

    Only for a writer that knows nobody else is writing ``path`` at the same
    moment (a temporary file in use by a live writer would be deleted under
    it). Returns how many were removed."""
    return remove_leftover_temps_for([path])


def remove_leftover_temps_for(paths) -> int:
    """``remove_leftover_temps`` for several files at once: one listing per
    folder, not one per file (a filing replaces a dozen files in one folder,
    and a listing of that folder can cost seconds on a share). The same files
    are removed as by one call per path."""
    n = 0
    by_folder = {}
    for path in paths:
        path = Path(path)
        by_folder.setdefault(path.parent, []).append(_temp_prefix(path))
    for folder, prefixes in by_folder.items():
        try:
            # Listed completely before anything is deleted (as the glob this
            # replaces did), whatever the listing method.
            for name in leftover_temp_names(folder, prefixes):
                if _unlink_temp(folder / name):
                    n += 1
        except OSError:
            pass
    return n


def leftover_temp_names(folder, prefixes) -> list:
    """The names in ``folder`` that are temporary files of any of the
    ``prefixes`` (each ".<name>." from _temp_prefix): what
    ``Path(folder).glob(glob.escape(prefix) + "*.tmp")`` returned for each
    prefix, together. The folder is asked only for names that start with what
    all the prefixes have in common (entries_starting_with), then each name is
    tested against every prefix's own pattern. Folders and files alike are
    returned, as the glob did."""
    import os
    matchers = [_temp_name_matcher(pre) for pre in prefixes]
    found = [e.name for e in
             entries_starting_with(folder, os.path.commonprefix(list(prefixes)))]
    return [name for name in found if any(m(name) for m in matchers)]


def _temp_name_matcher(prefix: str):
    """The test ``Path.glob(glob.escape(prefix) + "*.tmp")`` applied to a name:
    the same pattern translation and case rule (the file system's: ignoring
    case on Windows), so the names matched are exactly the ones that glob
    returned. ``*``, ``?`` and ``[`` in the prefix are literal."""
    import fnmatch
    import os
    flags = re.IGNORECASE if os.name == "nt" else 0
    return re.compile(fnmatch.translate(_glob_escape(prefix) + "*.tmp"),
                      flags).fullmatch


def remove_temp_file(p) -> bool:
    """Delete one temporary file found by is_leftover_temp (read-only
    included); True when it is gone."""
    return _unlink_temp(p)


def is_leftover_temp(name: str) -> bool:
    """True for a file name this module's writers use for a temporary file
    (".<name>.<random>.tmp"). A mover that takes a whole folder (the review
    return) uses it to leave such a crash leftover out of what it carries."""
    return name.startswith(".") and name.endswith(".tmp")


def _glob_escape(s: str) -> str:
    import glob
    return glob.escape(s)


# ---------------------------------------------------------------------------
# WHICH FILES IN A FOLDER BELONG TO ONE VIDEO
#
# A video's files are named <stem>.mp4, <stem>_<output>.json and
# <stem>DLC_<scorer>.h5. A bare "starts with the stem" test also takes the
# files of every video whose stem merely BEGINS with this one: tray numbers
# are any number of digits, so <date>_<animal>_P1 is a prefix of
# <date>_<animal>_P10, and filing, staging or cleaning up the first would
# move or delete the second's files -- leaving that video in no place. So the
# character after the stem must be one a file of THIS video can carry.

# Names copy programs (and transfer.safe_copy) give a file while it is still
# being written, renaming it once complete. Such a file is unfinished by
# definition and is never taken for one of a video's files.
TEMP_SUFFIXES = ('.part', '.tmp', '.partial')

# '.' -> <stem>.mp4 / <stem>.<ext>; '_' -> <stem>_<output>.json;
# 'D' -> <stem>DLC_<scorer>.h5 (the pose tool appends its scorer directly).
VIDEO_NAME_BOUNDARY = (".", "_", "D")


def is_file_of_video(name: str, video_id: str, include_temp: bool = False) -> bool:
    """True when the file name ``name`` belongs to ``video_id`` (see above)."""
    if not video_id or not name.startswith(video_id):
        return False
    n = len(video_id)
    if len(name) > n and name[n] not in VIDEO_NAME_BOUNDARY:
        return False
    if not include_temp and name.lower().endswith(TEMP_SUFFIXES):
        return False
    return True


# A RUN MARKER is a file the pipeline leaves beside a video in Processing to say how its run is to go: today the one of a person-started re-run from the
# segmentation step (watcher/rerun_from_segmentation.py; the segmentation step reads it: segmentation/core/batch.py). It belongs to the run, not to the video: it stays in
# Processing until the run has reached its end state (filed, or back in a review queue, the re-segmentation queue included) and is removed there. It is never carried
# out of Processing with the video's files -- not into a queue's bundle, not into the filed folder -- so the movers that take a video's files leave it out
# (review_routing._bundle_files, archive.core) and the end of the run removes it (remove_run_markers).
RERUN_MARKER_SUFFIX = "_rerun_from_segmentation.json"
# The second run marker: a person's take-back ordered this video through the added steps of the pellet outcome algorithm and the causal reach assignment
# algorithm (mousereach/added_steps; it makes them run whatever the settings' switch says). It belongs to the run and never leaves Processing with the video's files.
ADDED_STEPS_MARKER_SUFFIX = "_run_added_steps.json"
# The third run marker: a person's take-back ordered the answers of the blind AI checkers written into this video's outcome and assignment files
# (mousereach/checker_answers; the marker carries the video's rows of the answers file). It belongs to the run and never leaves Processing with the video's files.
CHECKER_ANSWERS_MARKER_SUFFIX = "_run_checker_answers.json"
RUN_MARKER_SUFFIXES = (RERUN_MARKER_SUFFIX, ADDED_STEPS_MARKER_SUFFIX, CHECKER_ANSWERS_MARKER_SUFFIX)


def is_run_marker(name: str, video_id: str) -> bool:
    """True when the file name ``name`` is a run marker of ``video_id`` (see above)."""
    return any(name == "%s%s" % (video_id, s) for s in RUN_MARKER_SUFFIXES)


def without_run_markers(files, video_id: str) -> list:
    """``files`` (paths) without the run markers of ``video_id``: what a mover that carries a video's files out of Processing takes."""
    return [f for f in files if not is_run_marker(Path(f).name, video_id)]


def remove_run_markers(directory, video_id: str) -> list:
    """Remove the run markers of ``video_id`` from ``directory`` (the run has reached its end state). Returns the names removed. Never raises: a marker that cannot be
    removed is logged and left, and the next end state of the run (or a person's new take-back, which replaces it) clears it."""
    removed = []
    for suffix in RUN_MARKER_SUFFIXES:
        p = Path(directory) / ("%s%s" % (video_id, suffix))
        try:
            p.unlink()
            removed.append(p.name)
        except FileNotFoundError:
            pass
        except OSError as e:
            logging.getLogger(__name__).warning("%s: could not remove the run marker %s (%s)", video_id, p.name, e)
    return removed


def files_of_video(directory, video_id: str, include_temp: bool = False) -> list:
    """Every file in ``directory`` that belongs to ``video_id`` -- the one
    rule every mover uses (filing, staging, clean-up). A missing folder holds
    nothing. Unfinished copies (TEMP_SUFFIXES) are left out unless asked for.

    The folder is asked only for names that START WITH the video's id
    (entries_starting_with): the folders searched can hold tens of thousands
    of entries on a share, where reading them all costs seconds per call and
    asking for a prefix costs a fraction of a second. The name test above is
    then applied to what came back, exactly as before, so ``_P1`` still never
    takes ``_P10``'s files. The name is tested before asking whether the entry
    is a file, and the listing's own entry answers that (no extra round trip
    on Windows)."""
    out = []
    try:
        for e in entries_starting_with(directory, video_id):
            if is_file_of_video(e.name, video_id, include_temp) and e.is_file():
                out.append(Path(e.path))
    except (FileNotFoundError, NotADirectoryError):
        return []
    return out


# ---------------------------------------------------------------------------
# LISTING ONLY THE NAMES THAT START WITH A GIVEN TEXT
#
# WHY: a video's files are found among the files of every video filed in the
# same folder -- one flat folder per cohort, tens of thousands of entries on a
# network share. Python's directory listing (os.scandir, glob, iterdir) always
# reads the WHOLE folder, and filtering happens afterwards on this side: several
# seconds per listing over the share, and filing a video asked for one listing
# per file it moved. Windows can filter a listing on the file server
# (FindFirstFileEx with a name pattern), which reads only the matching
# entries. entries_starting_with asks for "<prefix>*" that way.
#
# The server's answer is only a PRE-FILTER, never the rule: it may hold more
# than the exact matches (the file system ignores case; the pattern characters
# below are cut off the prefix), never fewer. Every caller still applies its own
# exact name test to the entries, so what a caller ends up with is what it got
# from the whole listing. Wherever the pattern listing cannot give a clear
# answer (not Windows, a call that failed, a folder that cannot be opened) the
# whole folder is listed as before, so errors and results are those of
# os.scandir.

# Characters the pattern language treats as wildcards or that cannot be in a
# name; the prefix is cut at the first one (a shorter prefix only lets more
# names through the pre-filter).
_PATTERN_STOPS = '*?<>"|/\\:'

_FILE_ATTRIBUTE_DIRECTORY = 0x10
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_IO_REPARSE_TAG_SYMLINK = 0xA000000C
_ERROR_FILE_NOT_FOUND = 2
_ERROR_NO_MORE_FILES = 18

_win_find = []   # [(FIND_DATA, FindFirstFileExW, FindNextFileW, FindClose)] once loaded; [None] = not available


class _FoundEntry:
    """A directory entry found by name: ``name``, ``path`` and ``is_file()``
    like os.DirEntry, from the attributes the listing returned (no extra
    round trip). A symbolic link is followed, as os.DirEntry does."""
    __slots__ = ("name", "path", "_attrs", "_tag")

    def __init__(self, name, path, attrs, tag):
        self.name = name
        self.path = path
        self._attrs = attrs
        self._tag = tag

    def is_file(self) -> bool:
        import os
        import stat
        if self._attrs & _FILE_ATTRIBUTE_REPARSE_POINT and self._tag == _IO_REPARSE_TAG_SYMLINK:
            try:
                return stat.S_ISREG(os.stat(self.path).st_mode)
            except FileNotFoundError:
                return False
        return not self._attrs & _FILE_ATTRIBUTE_DIRECTORY


def _load_windows_listing():
    """The three Windows calls, or None where they are not available."""
    if not _win_find:
        api = None
        import os
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class FIND_DATA(ctypes.Structure):
                    _fields_ = [("dwFileAttributes", wintypes.DWORD),
                                ("ftCreationTime", wintypes.FILETIME),
                                ("ftLastAccessTime", wintypes.FILETIME),
                                ("ftLastWriteTime", wintypes.FILETIME),
                                ("nFileSizeHigh", wintypes.DWORD),
                                ("nFileSizeLow", wintypes.DWORD),
                                ("dwReserved0", wintypes.DWORD),
                                ("dwReserved1", wintypes.DWORD),
                                ("cFileName", wintypes.WCHAR * 260),
                                ("cAlternateFileName", wintypes.WCHAR * 14)]

                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                first = k32.FindFirstFileExW
                first.argtypes = [wintypes.LPCWSTR, ctypes.c_int,
                                  ctypes.POINTER(FIND_DATA), ctypes.c_int,
                                  ctypes.c_void_p, wintypes.DWORD]
                first.restype = ctypes.c_void_p
                nxt = k32.FindNextFileW
                nxt.argtypes = [ctypes.c_void_p, ctypes.POINTER(FIND_DATA)]
                nxt.restype = wintypes.BOOL
                close = k32.FindClose
                close.argtypes = [ctypes.c_void_p]
                close.restype = wintypes.BOOL
                api = (FIND_DATA, first, nxt, close)
            except Exception:
                api = None
        _win_find.append(api)
    return _win_find[0]


def _find_by_prefix(directory, prefix):
    """The entries of ``directory`` whose name starts with ``prefix`` as the
    file server's own wildcard filter sees it (a superset of the exact
    matches, see above), or None when this cannot be answered cleanly and the
    caller must list the folder as before."""
    import ctypes
    import os
    api = _load_windows_listing()
    if api is None:
        return None
    try:
        folder = os.fspath(directory)
    except TypeError:
        return None
    if not isinstance(folder, str) or not folder or not isinstance(prefix, str):
        return None
    literal = prefix
    for i, ch in enumerate(prefix):
        if ch in _PATTERN_STOPS or ord(ch) < 32:
            literal = prefix[:i]
            break
    FIND_DATA, first, nxt, close = api
    data = FIND_DATA()
    invalid = ctypes.c_void_p(-1).value
    # FindExInfoBasic (1): no short names; FindExSearchNameMatch (0);
    # FIND_FIRST_EX_LARGE_FETCH (2).
    pattern = os.path.join(folder, literal + "*")
    if len(pattern) >= 260:
        # Over the classic path limit the name request can fail where the plain
        # listing of the folder (its path plus "\*.*") still works, depending on
        # whether this machine allows long paths; let the whole listing answer.
        return None
    handle = first(pattern, 1, ctypes.byref(data), 0, None, 2)
    if handle is None or handle == invalid:
        # "No file matches" in a folder that exists: nothing found. Any other
        # failure (no such folder, not a folder, no access, ...) is left to the
        # whole-folder listing, which raises what it always raised.
        return [] if ctypes.get_last_error() == _ERROR_FILE_NOT_FOUND else None
    out = []
    try:
        while True:
            name = data.cFileName
            if name not in (".", ".."):
                out.append(_FoundEntry(name, os.path.join(folder, name),
                                       data.dwFileAttributes, data.dwReserved0))
            if not nxt(handle, ctypes.byref(data)):
                if ctypes.get_last_error() == _ERROR_NO_MORE_FILES:
                    break
                return None
    finally:
        close(handle)
    return out


def _list_whole_folder(directory):
    """Every entry of ``directory`` (os.scandir), for where a name filter on
    the file server is not available. The one place filing code reads a whole
    folder; tests count calls here."""
    import os
    with os.scandir(directory) as entries:
        yield from entries


def entries_starting_with(directory, prefix: str):
    """The entries of ``directory`` whose name starts with ``prefix``, as
    objects with ``name``, ``path`` and ``is_file()`` (like os.DirEntry). May
    also hold other entries (see above): the caller applies its own exact name
    test. Raises what os.scandir would (FileNotFoundError for a missing
    folder, NotADirectoryError, ...); a generator, so the error comes on the
    first step of the loop."""
    found = _find_by_prefix(directory, prefix)
    if found is not None:
        yield from found
    else:
        yield from _list_whole_folder(directory)


def glob_in_folder(directory, pattern: str) -> list:
    """``list(Path(directory).glob(pattern))`` for a pattern that names files
    directly in the folder (``<id>DLC*.h5``, ``<id>*.mp4``): the same paths,
    but a folder that can hold tens of thousands of entries is asked only for
    the names that start with the pattern's fixed beginning
    (entries_starting_with), and the whole pattern is then matched against
    those, with the translation and case rule pathlib uses. A folder that does
    not exist, is not a folder or cannot be read holds nothing, as for
    ``glob``. A pattern this does not cover (a path separator, ``**``, no
    wildcard at all, a drive or stream colon) goes to pathlib unchanged."""
    import fnmatch
    import os
    path = Path(directory)
    cuts = [pattern.index(c) for c in "*?[" if isinstance(pattern, str) and c in pattern]
    if (not isinstance(pattern, str) or not cuts or "/" in pattern
            or "\\" in pattern or ":" in pattern or "**" in pattern):
        return list(path.glob(pattern))
    match = re.compile(fnmatch.translate(pattern),
                       re.IGNORECASE if os.name == "nt" else 0).fullmatch
    try:
        names = [e.name for e in entries_starting_with(path, pattern[:min(cuts)])]
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return []
    return [path / n for n in names if match(n)]

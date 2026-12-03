"""Open a review tool on one group of videos only (``--group NAME`` or a
shortcut such as ``--PROJECT_A``).

A group is any name the lab's filing already gives a video: its project code
(the letters of the animal id), any level of its project folder under Analyzed
(a project may sit inside a larger group folder), its cohort folder, or code
plus cohort number. The names come from the same labels the lab's work order
uses (watcher.work_priority.project_labels / cohort_labels), so a group means
the same thing here as everywhere else.

WHY whole labels, compared in a set: a name typed by a reviewer is matched
against each label as one whole string, never as a part of the video name. A
part-wise pattern would let one project's code match inside another's (a short
code that begins a longer one), and a bare cohort number ("04") exists in every
project, so bare numbers are not group names at all.

The filter only narrows which bundles a tool lists. It never moves, renames or
writes anything in the queue.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Optional

# A shortcut flag must be a plain word so it reads as --NAME on a command line.
_FLAG_WORD = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def group_labels(stem: str) -> set:
    """Every group name this video belongs to, upper case.

    Project code, each level of the project folder, the cohort folder and
    code+cohort number; never a bare cohort number (it is in every project)."""
    from mousereach.watcher.work_priority import cohort_labels, project_labels
    item = {"video_id": stem}
    try:
        labels = set(project_labels(item)) | set(cohort_labels(item))
    except Exception:
        return set()
    return {lab for lab in labels if lab and not lab.isdigit()}


def in_group(stem: str, group: Optional[str]) -> bool:
    """True when ``group`` is None (no filter) or names this video's group."""
    if not group:
        return True
    return group.strip().upper() in group_labels(stem)


def filter_bundles(bundles: Iterable[Path], group: Optional[str]) -> List[Path]:
    """The bundle folders whose video belongs to ``group`` (all when None).
    Decided from the folder name alone: nothing is opened or written."""
    bundles = list(bundles)
    if not group:
        return bundles
    return [b for b in bundles if in_group(Path(b).name, group)]


def shortcut_groups() -> List[str]:
    """Group names offered as their own flag (--NAME): every level of every
    project folder in the lab's filing rules, in rule order, each once.

    WHY the folders, not the rule codes: the rules also list legacy id letters
    that file into an existing project's folder; the folders are the groups a
    reviewer sees under Analyzed. Any other label still works with --group.
    Empty when the lab's filing rules cannot be read (--group still works)."""
    try:
        from mousereach.config import filing_rules
        rules = filing_rules() or {}
    except Exception:
        return []
    out: List[str] = []
    seen = set()
    for rule in rules.values():
        folder = str((rule or {}).get("folder", "")).replace("\\", "/")
        for part in folder.split("/"):
            part = part.strip()
            if part and _FLAG_WORD.match(part) and part.upper() not in seen:
                seen.add(part.upper())
                out.append(part)
    return out


def add_group_arguments(parser: argparse.ArgumentParser) -> List[str]:
    """Add --group NAME (alias --project) and one --NAME shortcut per lab
    group to ``parser``; all of them set ``args.group``. Returns the shortcut
    names that were added (a name that would clash with an existing option is
    left out; --group NAME still reaches it)."""
    ex = parser.add_mutually_exclusive_group()
    ex.add_argument(
        "--group", "--project", dest="group", default=None, metavar="NAME",
        help="Only offer videos of this group: a project (its code or its "
             "folder under Analyzed, at any level) or a cohort (its folder "
             "name, or code plus cohort number). Lists only; nothing in the "
             "queue is moved or changed.")
    added = []
    for name in shortcut_groups():
        try:
            ex.add_argument("--" + name, dest="group", action="store_const",
                            const=name, help="Same as --group %s." % name)
        except argparse.ArgumentError:
            continue
        added.append(name)
    return added


def no_group_videos_message(group: str, queue: Path) -> str:
    return "no %s videos in this queue (%s)" % (group, queue)


def count_in_group(queue: Path, group: str) -> int:
    """How many bundle folders in ``queue`` belong to ``group``, by name only."""
    import os
    n = 0
    try:
        with os.scandir(queue) as it:
            for e in it:
                if (e.is_dir() and not e.name.startswith((".", "_"))
                        and in_group(e.name, group)):
                    n += 1
    except OSError:
        return 0
    return n


NO_CONFIG_MESSAGE = (
    "[FAIL] No review queue is configured for this account (MouseReach has no "
    "settings here: ~/.mousereach/config.json is missing or names no pipeline "
    "folder). Run mousereach-setup once, or pass the queue folder with %s.")

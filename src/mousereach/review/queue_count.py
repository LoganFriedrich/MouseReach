"""The quiet "N videos left" line at the top of the review tools.

WHAT IT SAYS
------------
    Triage queue: 1,234 videos left in the queue (PROJA 1,000 | PROJB 234)

One line: how many videos of the queue the tool is walking the person has not
got to yet, split by the project each video's name carries. The numbers and
project names above are made up; the projects come from the video names.

WHAT IS COUNTED, EXACTLY
------------------------
The videos of the tool's own listing that the tool has not moved past. In the
triage / causal tool the listing is every bundle in the queue folder, made when
the tool opens (and again whenever the folder is listed again), and some of
those bundles may need no review: the tool finds that out one bundle at a time
as it picks, and skips them by itself. So the number is the listing's size at
open and goes down by one for every bundle the tool moves past -- one the
person answered or one the tool skipped as needing nothing -- ending at
"nothing left" only when the walk ends. It is NOT a count of the videos that
need review: that is known only when the walk is over, and finding it out would
mean opening every bundle. In the re-segmentation tool the listing is already
the videos that need their cuts checked (the tool decides that when it opens),
so there the number is exactly those.

WHY A SEPARATE, PURE MODULE
---------------------------
Both review tools (the triage / causal tool and the re-segmentation tool) show
this line, and the count must cost nothing: it is a tally of the list of names
the tool ALREADY holds in memory after its own queue listing. It reads no
folder and opens no file. A person who wants it to be right when the queue is
long (thousands of videos) must also not wait for it, so the tally is one pass
over the names (well under a tenth of a second for five thousand).

The project of a video is found the way the pipeline census finds it
(``mousereach.census.runner.project_of``): one way of reading a name, not a
second one here.

No Qt in this module; the tools place the text in a label themselves.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple


def _project_of(name: str) -> str:
    from mousereach.census.runner import project_of
    return project_of(name)


class QueueCount:
    """The videos left in a queue, tallied by project.

    Built from the names of the videos in the queue listing (a bundle's folder
    name is its video's name). Holds names only; touches no disk.
    """

    def __init__(self, names: Iterable[str] = (), scope: Optional[str] = None):
        # ``scope`` says why the queue is narrower than the whole folder, in
        # plain words ("your worklist only", "PROJA only"); None = not narrowed.
        self.scope = scope
        counts: Dict[str, int] = {}
        total = 0
        # One local-bound loop: this runs on every "next video" with the whole
        # queue's names.
        project_of = _project_of
        cache: Dict[str, str] = {}
        for name in names:
            # A name's project is the leading letters of its animal id; most
            # of a queue shares a handful of ids, so remember the answer for
            # the animal token (the name's second part) rather than redo it.
            parts = name.split("_", 2)
            key = parts[1] if len(parts) > 1 else name
            proj = cache.get(key)
            if proj is None:
                proj = cache[key] = project_of(name)
            counts[proj] = counts.get(proj, 0) + 1
            total += 1
        self._counts = counts
        self.total = total

    def by_project(self) -> List[Tuple[str, int]]:
        """``[(project, videos)]``, the biggest first, ties by name."""
        return sorted(self._counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def line(self, queue_name: str) -> str:
        """The status line for a queue called ``queue_name`` (for example
        "Triage queue")."""
        head = queue_name
        if self.scope:
            head = "%s (%s)" % (queue_name, self.scope)
        if self.total <= 0:
            return "%s: nothing left" % head
        word = "video" if self.total == 1 else "videos"
        split = " | ".join("%s %s" % (p, format(n, ",")) for p, n in self.by_project())
        return "%s: %s %s left in the queue (%s)" % (head, format(self.total, ","), word, split)


    def brief(self) -> str:
        """The count alone, for a panel that has no room for the project split
        ("306 videos left (PROJA only)"); ``line`` has the split."""
        if self.total <= 0:
            text = "nothing left"
        else:
            text = "%s %s left" % (format(self.total, ","),
                                   "video" if self.total == 1 else "videos")
        return "%s (%s)" % (text, self.scope) if self.scope else text


# The three modes of the triage / causal tool, in the words a person sees.
TRIAGE_QUEUE = "Triage queue"
RESEG_QUEUE = "Re-segmentation queue"
REVIEW_QUEUE = "Review queue"


def queue_name_for(triage_only: bool, deep_review: bool) -> str:
    """The name of the queue the causal tool is walking, by its mode."""
    if deep_review:
        return RESEG_QUEUE
    return TRIAGE_QUEUE if triage_only else REVIEW_QUEUE


def show_queue_line(widget, names: Optional[Iterable[str]], queue_name: str,
                    scope: Optional[str] = None, brief: bool = False) -> Optional[str]:
    """Put the queue's line in ``widget``'s ``_queue_line`` label, if it has one.

    ``names`` is the list of names the tool already holds (None = no queue is
    loaded: the line is hidden). Never raises: a status line must never stop a
    review. Returns the text shown, or None when hidden / nowhere to show it.
    """
    label = getattr(widget, "_queue_line", None)
    if label is None:
        return None
    try:
        if names is None:
            label.setVisible(False)
            return None
        count = QueueCount(names, scope=scope)
        text = count.brief() if brief else count.line(queue_name)
        label.setText(text)
        if brief:
            # The short form on the label; on hover the full line (by project)
            # above what the label said it counts when it was made.
            if not hasattr(label, "_base_tip"):
                tip_of = getattr(label, "toolTip", None)
                label._base_tip = tip_of() if tip_of else ""
            label.setToolTip(count.line(queue_name)
                             + (("\n\n" + label._base_tip) if label._base_tip else ""))
        label.setVisible(True)
        return text
    except Exception:
        return None


# What the line counts, in words, for each tool (the label's tooltip).
LISTED_TOOLTIP = (
    "The videos in this queue's folder listing that you have not got to yet, by "
    "project. At the start it is every video listed; some of them may need no "
    "review, and the tool skips those by itself. It goes down by one for every "
    "video you finish and for every video the tool skips, and says 'nothing "
    "left' when the last one has been passed. It is not the number of videos "
    "that need a review.")
CHECKED_TOOLTIP = (
    "The videos in this queue that you have not got to yet, by project. The "
    "tool already checked, when it opened, that each of them needs its cuts "
    "looked at. It goes down by one for every video you finish and for every "
    "video skipped because another window has it open.")


def make_queue_line_label(tooltip: str = LISTED_TOOLTIP):
    """The label both tools put at their top: small, grey, hidden until a queue
    is loaded. Qt is imported here, not at module load."""
    from qtpy.QtWidgets import QLabel
    label = QLabel("")
    label.setStyleSheet("color: #888; font-size: 10px; padding: 1px 2px;")
    label.setToolTip(tooltip)
    label.setVisible(False)
    return label

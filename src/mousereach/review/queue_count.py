"""The quiet "N videos left" line at the top of the review tools.

WHAT IT SAYS
------------
    Triage queue: 4,328 videos left (PROJA 4,300 | PROJB 28)

One line: how many videos are still in the queue the tool is walking, split by
the project each video's name carries. The numbers and project names above are
an example; the projects come from the video names in the queue.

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
        return "%s: %s %s left (%s)" % (head, format(self.total, ","), word, split)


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
                    scope: Optional[str] = None) -> Optional[str]:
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
        text = QueueCount(names, scope=scope).line(queue_name)
        label.setText(text)
        label.setVisible(True)
        return text
    except Exception:
        return None


def make_queue_line_label():
    """The label both tools put at their top: small, grey, hidden until a queue
    is loaded. Qt is imported here, not at module load."""
    from qtpy.QtWidgets import QLabel
    label = QLabel("")
    label.setStyleSheet("color: #888; font-size: 10px; padding: 1px 2px;")
    label.setToolTip("How many videos are left in this queue, by project. "
                     "It counts the queue as it was listed; it goes down by "
                     "one each time you finish a video.")
    label.setVisible(False)
    return label

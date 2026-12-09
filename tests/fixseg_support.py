"""Shared stand-ins for the tests of the re-segmentation panel
(mousereach-fix-segmentation): a synthetic queue folder with invented ids, a
stand-in viewer that only holds a playhead, a frozen clock, and a way to read
every text a person can see in the panel. Nothing here touches a real folder:
everything is built under the test's tmp_path.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint  # noqa: E402
from qtpy.QtWidgets import (QAbstractButton, QApplication, QGroupBox,  # noqa: E402
                            QLabel, QSpinBox, QWidget)

_APP = None
STEM = "20990101_ABC9901_P1"
ENTERED = "2099-01-02T09:00:00"
SAVED_EARLIER = "2098-12-01T13:09:52.504936"
RECUT_REASON = "segmentation: boundaries not all explicitly accepted/corrected"


class Viewer:
    """Just enough of napari's viewer for the panel: a playhead."""

    def __init__(self):
        self.step = [0]
        self.dims = SimpleNamespace(
            current_step=self.step,
            set_current_step=lambda axis, f: self.step.__setitem__(0, int(f)))
        self.layers = []

    def bind_key(self, *a, **k):
        pass


class FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2099, 1, 3, 10, 0, 0)


def make_bundle(root, n_cuts=21, calls_for=0, spacing=1800, first=201,
                total=37576, reason=RECUT_REASON, decisions=None, uncut=False,
                candidates=True, human=True, needs_human=("synthetic: cuts to be confirmed",),
                stem=None, cand_frames=(2035, 3874, 5714, 7553)):
    """Review/deep_review/<stem>/ under ``root``. ``calls_for`` of its cuts are
    already answered by a person on an earlier visit."""
    stem = stem or STEM
    b = Path(root) / "Review" / "deep_review" / stem
    b.mkdir(parents=True)
    (b / ("%s_routing.json" % stem)).write_text(json.dumps(
        {"routed_at": ENTERED, "routed_reason": reason}), encoding="utf-8")
    if uncut:
        return b
    cuts = [first + i * spacing for i in range(n_cuts)]
    cands = []
    if candidates:
        cands = [{"frame": f, "n_proposers": 4, "consensus_score": 1.0,
                  "proposers": ["a", "b", "c", "d"]} for f in cand_frames]
        cands.append({"frame": 34, "n_proposers": 2, "consensus_score": 0.62,
                      "proposers": ["a", "b"]})
    seg = {"video_name": stem, "total_frames": total, "fps": 60.0,
           "boundaries": cuts, "candidates": cands,
           "needs_human": list(needs_human)}
    if human:
        seg.update(boundary_source="human", corrected_at=SAVED_EARLIER,
                   corrected_by="person-b")
    if calls_for:
        seg["boundary_calls"] = [
            {"frame": f, "action": "accepted", "by": "person-b",
             "at": SAVED_EARLIER, "shown_frame": f} for f in cuts[:calls_for]]
    if decisions:
        seg["boundary_decisions"] = [
            {"frame": cuts[i], "decided": ok, "pellet": i + 1, "rule": "r",
             "reason": why} for i, (ok, why) in decisions.items()]
    (b / ("%s_segments.json" % stem)).write_text(json.dumps(seg), encoding="utf-8")
    return b


def build_panel(root, monkeypatch, **kw):
    """The real panel over a synthetic queue, a stand-in viewer, a frozen
    clock and no lab policy. Returns (app, viewer, panel)."""
    import mousereach.review.fix_segmentation_widget as fsw
    from mousereach.review import causal_review_io, hand_cuts
    import mousereach.watcher.work_priority as wp
    for mod in (fsw, hand_cuts, causal_review_io):
        monkeypatch.setattr(mod, "datetime", FrozenClock)
    # "Add" waits a moment after the panel switches to it; tests that press it
    # at once set the wait to 0 (the wait itself has its own test).
    monkeypatch.setattr(fsw, "ADD_DELAY_MS", 0)
    monkeypatch.setenv("USERNAME", "person-a")
    monkeypatch.setenv("USER", "person-a")

    def _no_lab_policy(*a, **k):
        raise RuntimeError("tests never read the lab's policy")
    monkeypatch.setattr(wp, "load_lab_policy", _no_lab_policy)
    # The panel looks for a video's file under the finished-work tree when the
    # bundle has none: point that (and the review root) at empty folders here,
    # never at this machine's real ones.
    from mousereach.config import Paths
    for name in ("ANALYZED_OUTPUT", "REVIEW_ROOT"):
        folder = Path(root) / ("empty_" + name.lower())
        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(Paths, name, folder, raising=False)
    make_bundle(root, **kw)
    global _APP     # kept: Qt deletes the panel when its application is collected
    _APP = QApplication.instance() or QApplication([])
    app = _APP
    viewer = Viewer()
    panel = fsw.FixSegmentationWidget(viewer, Path(root) / "Review" / "deep_review")
    # The stand-in viewer plays the part of a loaded video: its playhead takes
    # any frame (a panel with no video refuses to place anything by it).
    panel._video_ok = True
    return app, viewer, panel


# ------------------------------------------------------------- what is seen

def _text_of(x):
    if isinstance(x, QLabel):
        return x.text()
    if isinstance(x, QGroupBox):
        return x.title()
    if isinstance(x, QAbstractButton):
        return x.text()
    return None


def visible_texts(panel: QWidget):
    """Every text a person can see in the panel, top to bottom: labels, group
    titles, button texts (a folded section's contents are not seen)."""
    panel.resize(max(panel.sizeHint().width(), 380), 900)
    panel.show()
    QApplication.processEvents()
    out = []
    for c in panel.findChildren(QWidget):
        if not c.isVisibleTo(panel):
            continue
        t = _text_of(c)
        if t:
            p = c.mapTo(panel, QPoint(0, 0))
            out.append((p.y(), p.x(), t))
    out.sort()
    return [t for _, _, t in out]


def button(panel, text):
    for b in panel.findChildren(QAbstractButton):
        if b.text() == text:
            return b
    raise KeyError(text)


def buttons_visible(panel):
    return [b.text() for b in panel.findChildren(QAbstractButton)
            if b.isVisibleTo(panel)]


def tree_text(root):
    """{relative path: text with newlines normalised} of every file under
    ``root``, except the review-claim file (it names a process and a time)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and ".review_claims" not in p.parts:
            out[p.relative_to(root).as_posix()] = (
                p.read_bytes().decode("utf-8").replace("\r\n", "\n"))
    return out





def use_real_font():
    """The offscreen platform has no fonts at all, so every text is about twice
    as wide as on a screen. Load the machine's own UI font when it has one
    (Windows) and returns the font it replaced, for the caller to put back;
    returns None when none is found, and the width checks skip."""
    global _APP
    from qtpy.QtGui import QFont, QFontDatabase
    _APP = QApplication.instance() or QApplication([])
    for path in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.isfile(path):
            families = QFontDatabase.applicationFontFamilies(
                QFontDatabase.addApplicationFont(path))
            if families:
                before = _APP.font()
                _APP.setFont(QFont(families[0], 9))
                return before
    return None


def help_text(panel):
    """What the "?" dialog shows for the panel as it is now: plain text, white
    space collapsed."""
    from qtpy.QtWidgets import QTextBrowser
    from mousereach.review.help_button import HelpDialog
    dlg = HelpDialog("Re-segmentation", panel._help_text())
    return " ".join(dlg.findChild(QTextBrowser).toPlainText().split())

"""
A tab that builds itself the first time it is shown
===================================================

The launcher has a dozen tabs. Building them all before the window opened
meant importing every tool's modules and running every tool's start-up reads
(folder scans, queue counts, settings and version files over the network) while
a person waited, for tabs most sessions never look at.

A ``LazyTab`` holds the place of one tab: a scroll area with a short "opens
when you click this tab" note in it. The first time the tab is shown,
``request()`` runs the tab's ``prepare`` step (if it has one: a read that only
this tab needs, done off the screen's thread), then its ``build`` function
(which imports the tool's modules and constructs the widget), and puts the
widget in place of the note. After that the tab behaves exactly as if it had
been built at launch.

A tab that cannot be built shows why in its place, in words; the terminal gets
the same line.
"""

import threading

from qtpy.QtCore import QObject, QTimer, Signal
from qtpy.QtWidgets import QScrollArea, QWidget, QVBoxLayout

from mousereach.ui.panel_fit import WrapLabel, fit_panel

WAITING = "waiting"          # nothing asked for it yet
PREPARING = "preparing"      # the prepare step is running
BUILDING = "building"        # the widget is being constructed
BUILT = "built"
FAILED = "failed"


class LazyTab(QObject):
    """One tab's place in the launcher; see the module note."""

    #: emitted once, on the screen's thread, with the finished widget
    opened = Signal(object)
    #: emitted once if the tab could not be built, with the reason
    failed = Signal(str)
    _prepared = Signal(str)

    def __init__(self, name, build, prepare=None, preparing_note=None):
        """name: the tab's title. build: () -> QWidget. prepare: optional
        () -> None, a read that only this tab needs, run on a worker thread
        before build; preparing_note: what the tab says while it runs."""
        super().__init__()
        self.name = name
        self._build = build
        self._prepare = prepare
        self._preparing_note = preparing_note or ("Getting %s ready..." % name)
        self.state = WAITING
        self.widget = None
        self.error = None

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(10, 10, 10, 10)
        self._note = WrapLabel("%s opens when you click this tab." % name)
        lay.addWidget(self._note)
        lay.addStretch(1)
        self.scroll.setWidget(holder)
        self._prepared.connect(self._after_prepare)

    @property
    def built(self):
        return self.state == BUILT

    def request(self):
        """Ask for the tab to be built. Does nothing once it is built or while
        it is being built. The work starts on the next turn of the event loop,
        so the tab is drawn (with its note) first."""
        if self.state != WAITING:
            return
        if self._prepare is not None:
            self.state = PREPARING
            self._note.setText(self._preparing_note)
            QTimer.singleShot(0, self._start_prepare)
        else:
            self.state = BUILDING
            self._note.setText("Opening %s..." % self.name)
            QTimer.singleShot(0, self._build_now)

    def build_now(self):
        """Build at once, on the calling thread (for the first tab shown, and
        for tests). Runs the prepare step first, if there is one."""
        if self.state in (BUILT, FAILED):
            return
        if self._prepare is not None and self.state == WAITING:
            self.state = PREPARING
            try:
                self._prepare()
            except Exception as e:      # a failed read is reported, the tab still opens
                print("  (%s: %s)" % (self.name, e))
        self._build_now()

    # -- steps -----------------------------------------------------------

    def _start_prepare(self):
        def job():
            error = ""
            try:
                self._prepare()
            except Exception as e:
                error = str(e) or type(e).__name__
            self._prepared.emit(error)
        threading.Thread(target=job, daemon=True,
                         name="prepare-%s" % self.name).start()

    def _after_prepare(self, error):
        if self.state != PREPARING:
            return      # built meanwhile by build_now(); nothing left to do
        if error:
            print("  (%s: %s)" % (self.name, error))
        self.state = BUILDING
        self._note.setText("Opening %s..." % self.name)
        QTimer.singleShot(0, self._build_now)

    def _build_now(self):
        if self.state in (BUILT, FAILED):
            return
        self.state = BUILDING
        try:
            widget = self._build()
        except Exception as e:
            self.state = FAILED
            self.error = e
            reason = "%s could not be opened: %s" % (self.name, e)
            self._note.setText(reason)
            self.failed.emit(reason)
            return
        self.widget = widget
        self.scroll.setWidget(widget)
        fit_panel(widget)
        self.state = BUILT
        self.opened.emit(widget)

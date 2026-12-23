""""Set up this computer": the setup window.

WHY A WINDOW: a scientist who reads no documentation must be able to say what
this computer is for and how much of it MouseReach may use. ``mousereach-setup``
is the same setup for people who prefer typing: both write through the same
functions of setup/wizard.py (watcher_section, role_settings, validate_share,
same_folder, make_pipeline_folder, save_config), so the same answers give the
same settings file.

The same panel is the "7 - Setup" tab, the first-run screen and, inside
SetupWindow, the window behind the launcher's "Set up this computer" button.

THE ROLE. Three choices: "Pose videos only" (watcher.mode dlc_pc, with
also_process off), "Run the pipeline only" (processing_server) and "Both"
(standalone: watcher/standalone.py). The two that pose are switched off when no
graphics card can be used, asked the way the watcher's own check asks
(gpu.setup_gpu_env + gpu.check_gpu), in a separate process so the window does
not load the deep-learning libraries.

Settings are read when a program starts, so Save says what must be restarted.

ASCII-only console output (Windows cp1252). Qt text may use Unicode.
"""
from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from mousereach.ui.idle_guard import BusyThread
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QGroupBox,
    QHBoxLayout, QLineEdit, QMessageBox, QPushButton, QRadioButton,
    QScrollArea, QSlider, QVBoxLayout, QWidget,
)
# WrapLabel stands in for QLabel so this panel's text wraps (ui/panel_fit.py).
from mousereach.ui.panel_fit import WrapLabel as QLabel
from mousereach.ui.panel_fit import group_note as _group_note
from mousereach.setup import wizard

logger = logging.getLogger(__name__)

# (watcher.mode, caption, the one line under it). The captions stay short: a
# button cannot wrap, and the panel is narrow.
ROLES = (
    (wizard.ROLE_GPU, "Pose videos only",
     "Cuts recordings and finds the paw in each video (needs a graphics card). "
     "Another computer does the rest."),
    (wizard.ROLE_SERVER, "Run the pipeline only",
     "For a computer without a suitable graphics card: analyzes posed videos, "
     "takes reviews back and files the results."),
    (wizard.ROLE_STANDALONE, "Both: pose first, help when idle",
     "Poses first; helps with the pipeline when there is nothing left to pose. "
     "Choose this if this is your only MouseReach computer."),
)
_POSE_ROLES = (wizard.ROLE_GPU, wizard.ROLE_STANDALONE)

NO_GPU_TEXT = ("The two choices that pose videos are switched off: no graphics "
               "card that can do this was found on this computer.")

HELP_TEXT = (
    "This window says what this computer does for MouseReach, how much of the "
    "computer it may use and where its folders are. Nothing changes until you "
    "press Save; Cancel leaves everything as it was.\n\n"
    "Advanced users: the same setup is the command mousereach-setup "
    "(mousereach-setup --help).")


def gpu_usable() -> Optional[bool]:
    """Whether a graphics card can pose on this computer; None when the check
    itself could not run."""
    code = ("from mousereach.gpu import setup_gpu_env, check_gpu; setup_gpu_env(); "
            "print('GPU' if check_gpu().has_any_gpu else 'NOGPU')")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=300,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:
        logger.warning(f"graphics card check failed: {e}")
        return None
    last = (out.stdout.strip().splitlines() or [""])[-1]
    return {"GPU": True, "NOGPU": False}.get(last)


def running_watcher() -> bool:
    """True when background processing is running on this computer."""
    try:
        from mousereach.watcher.health import watcher_running
        return watcher_running() is not None
    except Exception:
        return False


def resource_use(watcher: dict) -> Optional[dict]:
    """What the share means on this computer (watcher/resource_share.py), or
    None when this install cannot say."""
    try:
        from mousereach.watcher.resource_share import current_resource_use
        from mousereach.config import WatcherConfig
        return current_resource_use(WatcherConfig(watcher))
    except Exception as e:
        logger.debug(f"resource use unavailable: {e}")
        return None


def recording_text(watcher: dict) -> str:
    """This computer's recording times, in words."""
    days = watcher.get("recording_days")
    if isinstance(days, (list, tuple)):
        days = ", ".join(str(d) for d in days)
    when = " ".join(str(x) for x in (days, watcher.get("recording_hours")) if x)
    if not when:
        return "No recording times are set on this computer."
    if watcher.get("pause_during_recording_hours"):
        return f"This computer records {when}: MouseReach does no work then."
    if watcher.get("pause_while_running"):
        return (f"This computer records {when}: MouseReach does no work then "
                "while the recording program is open.")
    return f"Recording times on this computer: {when}."


class SetupWidget(QWidget):
    """The setup panel."""

    def __init__(self, napari_viewer=None, on_saved: Optional[Callable] = None,
                 gpu_check: Optional[Callable] = None):
        super().__init__()
        self.viewer = napari_viewer
        self._on_saved = on_saved
        self._on_cancel: Optional[Callable] = None
        self._gpu_check = gpu_check
        self._gpu: Optional[bool] = None
        self._gpu_thread = None
        self._profile = {}
        self._have_watcher = {}
        self._build_ui()
        self._load_existing()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QVBoxLayout(self)

        role_box = QGroupBox("What this computer does")
        rl = QVBoxLayout(role_box)
        self._current = QLabel("")
        self._current.setStyleSheet("font-weight:bold;")
        rl.addWidget(self._current)
        self._roles = {}
        group = QButtonGroup(self)
        for mode, caption, line in ROLES:
            button = QRadioButton(caption)
            group.addButton(button)
            button.toggled.connect(self._share_changed)
            rl.addWidget(button)
            rl.addWidget(_group_note(line))
            self._roles[mode] = button
        self._gpu_note = QLabel("")
        self._gpu_note.setStyleSheet("color:#c80;")
        rl.addWidget(self._gpu_note)
        root.addWidget(role_box)

        share_box = QGroupBox("How much it may use")
        sl = QVBoxLayout(share_box)
        sl.addWidget(_group_note("How much of this computer may MouseReach use? "
                                 "Lower it if people also work on this computer."))
        row = QHBoxLayout()
        self._share = QSlider(Qt.Horizontal)
        self._share.setRange(wizard.SHARE_MIN, wizard.SHARE_MAX)
        self._share.setPageStep(5)
        self._share.setValue(wizard.SHARE_DEFAULT)
        self._share_value = QLabel("")
        self._share_value.setMinimumWidth(44)
        self._share.valueChanged.connect(self._share_changed)
        row.addWidget(self._share, 1)
        row.addWidget(self._share_value)
        sl.addLayout(row)
        self._share_meaning = QLabel("")
        sl.addWidget(self._share_meaning)
        root.addWidget(share_box)

        rec_box = QGroupBox("Recording times")
        rc = QVBoxLayout(rec_box)
        self._recording = QLabel("")
        rc.addWidget(self._recording)
        rc.addWidget(_group_note("To change them: tick 'Advanced tabs' in the main "
                                 "window and open '5 - Watcher'."))
        root.addWidget(rec_box)

        folders = QGroupBox("Folders")
        fl = QVBoxLayout(folders)
        detect_btn = QPushButton("Fill in automatically")
        detect_btn.setToolTip("Fill empty boxes if this computer is one your lab "
                              "has described.")
        detect_btn.clicked.connect(lambda: self._detect())
        fl.addWidget(detect_btn)
        self._detected_label = QLabel("")
        self._detected_label.setStyleSheet("color:#888;")
        fl.addWidget(self._detected_label)
        self._proc = self._path_row(
            fl, "Working folder on this computer (required; a fast local disk):",
            r"e.g. C:\MyLab\MouseReach_Work", self._browse)
        self._nas = self._path_row(
            fl, "Shared MouseReach folder, where recordings and results live "
                "(required for 'Both'; it is set up for you):",
            r"e.g. Z:\MouseReach_Data", self._browse)
        self._dlc = self._path_row(
            fl, "Pose model file, config.yaml (computers that pose):",
            r"e.g. C:\MyLab\DLC_model\config.yaml", self._browse_dlc)
        root.addWidget(folders)

        ready = QGroupBox("Is this computer ready?")
        yl = QVBoxLayout(ready)
        # The place for the readiness list.
        self.readiness = QVBoxLayout()
        yl.addLayout(self.readiness)
        self._ready_note = _group_note("A readiness check is not available yet.")
        self.readiness.addWidget(self._ready_note)
        root.addWidget(ready)
        root.addStretch()

        self.footer = QWidget()
        foot = QVBoxLayout(self.footer)
        foot.setContentsMargins(0, 0, 0, 0)
        self._status = QLabel("")
        foot.addWidget(self._status)
        self._restart_btn = QPushButton("Restart background processing now")
        self._restart_btn.clicked.connect(self._restart)
        self._restart_btn.hide()
        foot.addWidget(self._restart_btn)
        buttons = QHBoxLayout()
        self._save_btn = QPushButton("Save")
        self._save_btn.setStyleSheet("background:#1a5; color:white; font-weight:bold;")
        self._save_btn.clicked.connect(self._save)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._cancel)
        self._help_btn = QPushButton("Help")
        self._help_btn.setToolTip(HELP_TEXT)
        self._help_btn.clicked.connect(
            lambda: QMessageBox.information(self, "Set up this computer", HELP_TEXT))
        for b in (self._save_btn, self._cancel_btn, self._help_btn):
            buttons.addWidget(b)
        foot.addLayout(buttons)
        root.addWidget(self.footer)

    def _path_row(self, layout, note, placeholder, browse) -> QLineEdit:
        layout.addWidget(QLabel(note))
        row = QHBoxLayout()
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: browse(field))
        row.addWidget(field)
        row.addWidget(button)
        layout.addLayout(row)
        return field

    # ------------------------------------------------------------- loading
    def selected_role(self) -> Optional[str]:
        return next((m for m, b in self._roles.items() if b.isChecked()), None)

    def _say(self, text: str, color: str):
        self._status.setText(text)
        self._status.setStyleSheet(f"color:{color}; font-weight:bold;")

    def _load_existing(self):
        try:
            cfg = wizard.load_config()
        except Exception as e:
            # A damaged settings file is said here, in the panel: the fields
            # stay empty, and Save refuses too (load_config raises), so the
            # damaged file is never overwritten.
            logger.warning(f"load_config failed: {e}")
            self._say("[!] " + str(e), "#c33")
            return
        w = cfg.get("watcher") or {}
        self._have_watcher = dict(w)
        self._proc.setText(str(cfg.get("processing_root", "") or ""))
        self._nas.setText(str(cfg.get("nas_root", "") or ""))
        self._dlc.setText(str(w.get("dlc_config_path", "") or ""))
        self._detect(quiet=True)
        have = w.get("mode")
        names = {m: c for m, c, _ in ROLES}
        self._current.setText("Now set to: " + names[have] if have in names
                              else "This computer has not been set up yet.")
        # No role anywhere = a new lab: one computer doing everything.
        mode = have or (self._profile.get("watcher") or {}).get("mode")
        self._roles.get(mode, self._roles[wizard.ROLE_STANDALONE]).setChecked(True)
        try:
            share = wizard.validate_share(w.get(
                "resource_share",
                (self._profile.get("watcher") or {}).get("resource_share",
                                                         wizard.SHARE_DEFAULT)))
        except ValueError:
            share = wizard.SHARE_DEFAULT
        self._share.setValue(share)
        self._share_changed()
        self._recording.setText(recording_text(
            {**(self._profile.get("watcher") or {}), **w}))

    def _share_changed(self, *_):
        share = self._share.value()
        self._share_value.setText(f"{share}%")
        watcher = dict(self._have_watcher, resource_share=share)
        if self.selected_role():
            watcher["mode"] = self.selected_role()
        use = resource_use(watcher)
        text = ""
        if use:
            text = (f"On this computer right now: up to "
                    f"{use['allowed_processors']} processors")
            n = use.get("lanes_now") or use.get("lanes_ceiling")
            if n and self.selected_role() != wizard.ROLE_GPU:
                text += f", working on up to {n} video{'s' if n != 1 else ''} at a time"
            text += "."
        self._share_meaning.setText(text)

    def _detect(self, quiet: bool = False):
        """Fill the empty boxes from the lab's description of this computer.
        This computer's own settings always win, as in the command."""
        try:
            profile, _drives, _method = wizard.detect_lab_profile()
        except Exception as e:
            if not quiet:
                self._say(f"Could not look this computer up: {e}", "#c33")
            return
        if not profile:
            if not quiet:
                self._detected_label.setText(
                    "Your lab has no description of this computer: fill the boxes "
                    "in by hand.")
            return
        d = profile.get("defaults", {}) or {}
        self._profile = d
        watcher = d.get("watcher") or {}
        for field, value in ((self._proc, d.get("processing_root")),
                             (self._nas, d.get("nas_root")),
                             (self._dlc, watcher.get("dlc_config_path"))):
            if value and not field.text().strip():
                field.setText(str(value))
        self._detected_label.setText(
            f"This computer is known to your lab as: {profile.get('name', '?')}. "
            "Settings it already has are kept.")

    # ------------------------------------------------------- graphics card
    def showEvent(self, event):
        super().showEvent(event)
        self.check_graphics_card()

    def check_graphics_card(self):
        """Start the graphics card check once; the choices follow its answer."""
        if self._gpu_thread is not None:
            return
        check = self._gpu_check or gpu_usable
        found = []
        self._gpu_thread = BusyThread(
            target=lambda: found.append(check()), daemon=True, name="setup-gpu-check")
        self._gpu_note.setText("Looking for a graphics card...")
        self._gpu_thread.start()

        def poll():
            if self._gpu_thread.is_alive():
                QTimer.singleShot(200, poll)
                return
            self.apply_graphics_card(found[0] if found else None)

        QTimer.singleShot(0, poll)

    def apply_graphics_card(self, usable: Optional[bool]):
        self._gpu = usable
        for mode in _POSE_ROLES:
            self._roles[mode].setEnabled(usable is not False)
        if usable is False:
            self._gpu_note.setText(NO_GPU_TEXT)
        elif usable is None:
            self._gpu_note.setText("Could not check for a graphics card.")
        else:
            self._gpu_note.setText("")

    # ------------------------------------------------------------- actions
    def _browse_dlc(self, field: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, "Pose model file (config.yaml)",
                                              field.text() or "", "YAML (*.yaml *.yml)")
        if path:
            field.setText(path)

    def _browse(self, field: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "Select folder", field.text() or "")
        if path:
            field.setText(path)

    def _cancel(self):
        """Change nothing: close the window, or put the panel back."""
        if self._on_cancel:
            self._on_cancel()
            return
        self._say("", "#888")
        self._load_existing()

    def _problem(self, role, proc, nas_root) -> Optional[str]:
        if not role:
            return "Choose what this computer does."
        if role in _POSE_ROLES and self._gpu is False:
            return NO_GPU_TEXT + " Choose 'Run the pipeline only'."
        if not proc:
            return "Fill in the working folder on this computer."
        if role == wizard.ROLE_STANDALONE and not nas_root:
            return ("'Both' needs the shared MouseReach folder: any folder with room "
                    "for the videos and results.")
        return wizard.same_folder(proc, nas_root)

    def _save(self):
        self._restart_btn.hide()
        role = self.selected_role()
        proc = self._proc.text().strip()
        nas_root = self._nas.text().strip() or None
        problem = self._problem(role, proc, nas_root)
        if problem:
            self._say("Not saved. " + problem, "#c33")
            return
        try:
            d = self._profile
            existing = wizard.load_config()
            have = existing.get("watcher") or {}
            watcher = wizard.watcher_section(
                role, Path(proc), have, d.get("watcher") or {},
                dlc_config_path=self._dlc.text().strip() or None,
                share=self._share.value())
            if role == wizard.ROLE_STANDALONE:
                wizard.make_pipeline_folder(Path(nas_root))
            for sub in ("DLC_Queue", "Processing"):
                (Path(proc) / sub).mkdir(parents=True, exist_ok=True)
            drive = wizard.KEEP
            if not existing.get("nas_drive") and d.get("nas_drive"):
                drive = d["nas_drive"]
            saved = wizard.save_config(
                nas_drive=drive, processing_root=Path(proc),
                nas_root=Path(nas_root) if nas_root else None, watcher=watcher,
                sections={k: v for k, v in d.items()
                          if k not in wizard._PROFILE_HANDLED_SECTIONS})
            if not saved:
                raise OSError("the settings file could not be written")
        except Exception as e:
            self._say(f"Not saved: {e}", "#c33")
            return
        self._have_watcher = dict(have, **watcher)
        self._current.setText(
            "Now set to: " + next(c for m, c, _ in ROLES if m == role))
        msg = "Saved."
        if running_watcher():
            msg += (" Background processing is running with the old settings: it "
                    "must be restarted for the new ones to take effect.")
            self._restart_btn.show()
        else:
            msg += (" Background processing is not running; it uses the new "
                    "settings when it starts.")
        msg += " Close MouseReach and open it again to use them in its screens."
        self._say(msg, "#1a5")
        if self._on_saved:
            try:
                self._on_saved()
            except Exception:
                logger.exception("after-save action failed")

    def _restart(self):
        """The Dashboard's own "Restart processor" action."""
        if QMessageBox.question(
                self, "Restart background processing",
                "Stop the background processing and start it again?\n\n"
                "Work in progress is safe: it is picked up again.",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        try:
            from mousereach.watcher.health import restart_watcher
            ok, msg = restart_watcher()
        except Exception as e:
            ok, msg = False, str(e)
        self._say(msg, "#1a5" if ok else "#c33")
        if ok:
            self._restart_btn.hide()


def in_scroll_area(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setWidget(widget)
    return area


class SetupWindow(QDialog):
    """"Set up this computer" in a window of its own: the panel scrolls, Save,
    Cancel and Help stay in sight."""

    def __init__(self, parent=None, napari_viewer=None, **panel_args):
        super().__init__(parent)
        self.setWindowTitle("Set up this computer")
        self.panel = SetupWidget(napari_viewer, **panel_args)
        self.panel._on_cancel = self.reject
        layout = QVBoxLayout(self)
        self.scroll = in_scroll_area(self.panel)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.panel.footer)
        screen = QApplication.primaryScreen()
        space = screen.availableGeometry() if screen else None
        width, height = 640, 700
        if space:
            width = min(width, space.width() - 40)
            height = min(height, space.height() - 60)
        self.resize(width, height)


def main():
    """Standalone launch of the setup panel."""
    import napari
    viewer = napari.Viewer()
    viewer.window.add_dock_widget(SetupWidget(viewer), name="Setup", area="right")
    from mousereach.ui.idle_guard import run_app
    run_app("Setup")


if __name__ == "__main__":
    main()

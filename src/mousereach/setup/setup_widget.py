"""First-run setup, in the app.

"The GUI is god": configuring where the pipeline folders live must be possible
from the app, not only via the ``mousereach-setup`` terminal command. This
widget collects the two paths mousereach needs -- the local Processing root
(required) and the shared pipeline folder, ``nas_root`` (optional) -- with a
Detect button that auto-fills from this machine's lab profile, and saves via
the same ``save_config`` the CLI wizard uses (so the two stay in sync). Saving
changes only these settings; everything else in the config file is kept.

WHY the second field is ``nas_root``: a field saving ``nas_drive`` instead, from
which the code would guess a retired folder layout, would put a pipeline folder
typed here one level too deep, in a folder that does not exist.

THE MACHINE'S ROLE. The tab also asks what this machine does:
"Single machine" (the only MouseReach PC in the lab: cut, pose, analyse, take
reviews back, file -- watcher/standalone.py), "Graphics-card PC" or
"Processing machine". WHY: a role that comes only from a lab profile and
defaults to a pose-only graphics-card PC gives a new one-PC lab cutting and
posing and then a hand-off to a machine that does not exist. Saving a single
machine also builds its pipeline folder (the folder layout and
pipeline_versions.json, which the watcher needs before it starts) and names
its watcher database. The settings written are the wizard's own
(wizard.role_settings, wizard.make_pipeline_folder).

Config is read at import time, so a save takes effect on the NEXT launch; the UI
says so.

ASCII-only console output (Windows cp1252). Qt text may use Unicode.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLineEdit,
    QGroupBox, QFileDialog
)
# WrapLabel and FitCombo stand in for QLabel and QComboBox so this panel's text wraps
# and its drop-downs do not widen it (ui/panel_fit.py).
from mousereach.ui.panel_fit import WrapLabel as QLabel, FitCombo as QComboBox
from mousereach.ui.panel_fit import short_note
from mousereach.ui.panel_fit import show_choice_in_full, group_note as _group_note
from napari.utils.notifications import show_info, show_error

logger = logging.getLogger(__name__)


class SetupWidget(QWidget):
    """Collect + save the pipeline paths (Processing root + shared pipeline folder)."""

    def __init__(self, napari_viewer=None, on_saved: Optional[Callable] = None):
        super().__init__()
        self.viewer = napari_viewer
        self._on_saved = on_saved
        self._detected_defaults = None
        self._build_ui()
        self._load_existing()

    def _build_ui(self):
        root = QVBoxLayout(self)

        root.addWidget(short_note(
            "Tell MouseReach where its folders live (one-time setup per machine).",
            "Tell MouseReach where its folders live. This is a one-time setup per "
            "machine. 'Detect' fills these in automatically if this computer is a "
            "known lab machine; otherwise enter them by hand.",
            "Setup"))

        detect_btn = QPushButton("Detect automatically")
        detect_btn.clicked.connect(self._detect)
        root.addWidget(detect_btn)
        self._detected_label = QLabel("")
        self._detected_label.setStyleSheet("color:#888;")
        self._detected_label.setWordWrap(True)
        root.addWidget(self._detected_label)

        # The machine's role (module docstring).
        rgrp = QGroupBox("What this machine does")
        rl = QVBoxLayout(rgrp)
        self._role = QComboBox()
        self._role.addItem("Single machine -- the only MouseReach PC in the lab: cuts, "
                           "poses, analyses, takes reviews back, files (needs a graphics "
                           "card)", "standalone")
        self._role.addItem("Graphics-card PC -- cuts and poses, hands each pose on to the "
                           "processing machine", "dlc_pc")
        self._role.addItem("Processing machine -- analyses posed videos, takes reviews "
                           "back, files (no graphics card needed)", "processing_server")
        rl.addWidget(self._role)
        # The drop-down cuts a long entry off; the chosen one is said in full.
        show_choice_in_full(self._role, rl)
        rl.addWidget(QLabel("DeepLabCut model config.yaml (machines that pose):"))
        dl = QHBoxLayout()
        self._dlc = QLineEdit()
        self._dlc.setPlaceholderText(r"e.g. C:\MyLab\DLC_model\config.yaml")
        dbrowse = QPushButton("Browse...")
        dbrowse.clicked.connect(self._browse_dlc)
        dl.addWidget(self._dlc)
        dl.addWidget(dbrowse)
        rl.addLayout(dl)
        root.addWidget(rgrp)

        # Processing root (required)
        # A group title cannot wrap: the part in brackets is a wrapped line
        # inside the group (ui/panel_fit.py).
        pgrp = QGroupBox("Processing root")
        pbox = QVBoxLayout(pgrp)
        pbox.addWidget(_group_note(
            "(required -- local fast disk for working files)"))
        pl = QHBoxLayout()
        pbox.addLayout(pl)
        self._proc = QLineEdit()
        self._proc.setPlaceholderText(r"e.g. C:\MyLab\MouseReach_Pipeline")
        pbrowse = QPushButton("Browse...")
        pbrowse.clicked.connect(lambda: self._browse(self._proc))
        pl.addWidget(self._proc)
        pl.addWidget(pbrowse)
        root.addWidget(pgrp)

        # Shared pipeline folder (optional)
        ngrp = QGroupBox("Pipeline folder")
        nbox = QVBoxLayout(ngrp)
        nbox.addWidget(_group_note(
            "(the folder holding Unanalyzed, Processing, Analyzed and "
            "pipeline_versions.json; required on a single machine, where it is "
            "created for you)"))
        nl = QHBoxLayout()
        nbox.addLayout(nl)
        self._nas = QLineEdit()
        self._nas.setPlaceholderText(r"e.g. Z:\MouseReach_Pipeline  (leave blank if none)")
        nbrowse = QPushButton("Browse...")
        nbrowse.clicked.connect(lambda: self._browse(self._nas))
        nl.addWidget(self._nas)
        nl.addWidget(nbrowse)
        root.addWidget(ngrp)

        save_btn = QPushButton("Save configuration")
        save_btn.setStyleSheet("background:#1a5; color:white; font-weight:bold;")
        save_btn.clicked.connect(self._save)
        root.addWidget(save_btn)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        root.addWidget(self._status)
        root.addStretch()

    def _load_existing(self):
        try:
            from mousereach.setup.wizard import load_config
            cfg = load_config()
            self._proc.setText(str(cfg.get("processing_root", "") or ""))
            self._nas.setText(str(cfg.get("nas_root", "") or ""))
            w = cfg.get("watcher") or {}
            self._dlc.setText(str(w.get("dlc_config_path", "") or ""))
            # No role yet = a new lab: single machine is the default.
            i = self._role.findData(w.get("mode") or "standalone")
            if i >= 0:
                self._role.setCurrentIndex(i)
        except Exception as e:
            # A damaged settings file is said here, in the panel: the fields
            # stay empty, and Save refuses too (load_config raises), so the
            # damaged file is never overwritten with only these two paths.
            logger.warning(f"load_config failed: {e}")
            self._status.setText("[!] " + str(e))
            self._status.setStyleSheet("color:#c33; font-weight:bold;")

    def _detect(self):
        try:
            from mousereach.setup.wizard import detect_lab_profile
            profile, drives, method = detect_lab_profile()
        except Exception as e:
            show_error(f"Detection failed: {e}")
            return
        if not profile:
            self._detected_label.setText(
                "No lab profile matched this machine -- enter the paths by hand."
            )
            return
        # Fill only what this machine does not have yet: its own settings
        # always win over a profile's, as in the command-line wizard. WHY:
        # Detect must not overwrite both folders, nor Save let the profile's
        # watcher settings replace the machine's -- one click from
        # pointing a working machine at a profile's folders.
        d = profile.get("defaults", {}) or {}
        if d.get("processing_root") and not self._proc.text().strip():
            self._proc.setText(str(d["processing_root"]))
        if d.get("nas_root") and not self._nas.text().strip():
            self._nas.setText(str(d["nas_root"]))
        self._detected_defaults = d
        self._detected_label.setText(
            f"Detected: {profile.get('name', '?')} (via {method}). "
            f"{profile.get('description', '')} Settings this machine already "
            f"has are kept; the profile fills in only what is missing."
        )

    def _browse_dlc(self):
        path, _ = QFileDialog.getOpenFileName(self, "DeepLabCut config.yaml",
                                              self._dlc.text() or "", "YAML (*.yaml *.yml)")
        if path:
            self._dlc.setText(path)

    def _browse(self, field: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "Select folder", field.text() or "")
        if path:
            field.setText(path)

    def _save(self):
        proc = self._proc.text().strip()
        if not proc:
            show_error("Processing root is required.")
            return
        nas_root = self._nas.text().strip() or None
        role = self._role.currentData()
        if role == "standalone" and not nas_root:
            show_error("A single machine needs a pipeline folder (any folder with room "
                       "for the videos and results; it is created for you).")
            return
        from mousereach.setup.wizard import same_folder
        clash = same_folder(proc, nas_root)
        if clash:
            show_error(clash)
            return
        built = []
        try:
            from mousereach.setup.wizard import (
                _PROFILE_HANDLED_SECTIONS, load_config, save_config, role_settings,
                make_pipeline_folder)
            d = self._detected_defaults or {}
            have = load_config().get("watcher") or {}
            missing = {k: v for k, v in (d.get("watcher") or {}).items()
                       if k not in have}
            # The role chosen here is a person's explicit choice: it wins
            # over a profile's (wizard.role_settings).
            missing.update(role_settings(role, proc, have, d.get("watcher") or {}))
            if self._dlc.text().strip():
                missing["dlc_config_path"] = self._dlc.text().strip()
            if role == "standalone":
                built = make_pipeline_folder(Path(nas_root))
                for sub in ("DLC_Queue", "Processing"):
                    (Path(proc) / sub).mkdir(parents=True, exist_ok=True)
            save_config(processing_root=Path(proc), nas_root=nas_root,
                        watcher=missing or None,
                        sections={k: v for k, v in d.items()
                                  if k not in _PROFILE_HANDLED_SECTIONS})
        except Exception as e:
            show_error(f"Could not save configuration: {e}")
            return
        msg = "Saved to ~/.mousereach/config.json. Restart MouseReach for it to take effect."
        if role == "standalone":
            msg += (f" Pipeline folder ready ({len(built)} item(s) created). Put "
                    f"recordings in {Path(nas_root) / 'Unanalyzed' / 'Multi-Animal'}, then "
                    f"press 'Run the pipeline now' on the Run Pipeline tab.")
        show_info(msg)
        self._status.setText("[OK] " + msg)
        self._status.setStyleSheet("color:#1a5; font-weight:bold;")
        if self._on_saved:
            try:
                self._on_saved()
            except Exception:
                pass


def main():
    """Standalone launch of the setup panel."""
    import napari
    viewer = napari.Viewer()
    viewer.window.add_dock_widget(SetupWidget(viewer), name="Setup", area="right")
    from mousereach.ui.idle_guard import run_app
    run_app("Setup")


if __name__ == "__main__":
    main()

"""The "Check camera alignment" window: are the eight cameras of the recording
picture zoomed and aimed alike?

The window way of ``mousereach-check-box-alignment``: both call
video_prep/box_alignment.check and show its report. It only reads; the new
crop and scale it shows are typed into the recording program by a person.
Opened from the cropping window.
"""
from __future__ import annotations

from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from mousereach.video_prep import box_alignment

INTRO = (
    "Checks from a still of the whole recording picture whether every box is at the "
    "same zoom and in the same place. Take the still on the recording PC in the "
    "recording program at full size (OBS: right-click the preview, Screenshot), with "
    "the trays in and nothing covering the coloured squares. A screenshot of the "
    "program's window does not work. Add the program's scene file to also get the new "
    "crop and scale for each box that is off. Nothing is changed.")


class AlignmentDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check camera alignment")
        self.resize(980, 640)
        self.pictures = []
        self.scene = None

        layout = QVBoxLayout(self)
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        row = QHBoxLayout()
        layout.addLayout(row)
        self.pictures_btn = QPushButton("Choose still(s)...")
        self.pictures_btn.clicked.connect(self._choose_pictures)
        row.addWidget(self.pictures_btn)
        self.scene_btn = QPushButton("Scene file (optional)...")
        self.scene_btn.setToolTip("The recording program's scene collection (OBS: a .json "
                                  "in its basic/scenes folder). Only read.")
        self.scene_btn.clicked.connect(self._choose_scene)
        row.addWidget(self.scene_btn)
        self.check_btn = QPushButton("Check")
        self.check_btn.setEnabled(False)
        self.check_btn.clicked.connect(self.run_check)
        row.addWidget(self.check_btn)

        self.chosen = QLabel("No still chosen")
        self.chosen.setWordWrap(True)
        layout.addWidget(self.chosen)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        self.report.setFont(font)
        layout.addWidget(self.report)

    def set_inputs(self, pictures, scene=None):
        self.pictures = [str(p) for p in pictures]
        self.scene = str(scene) if scene else None
        self.check_btn.setEnabled(bool(self.pictures))
        self.chosen.setText("%d still(s); scene file: %s" % (
            len(self.pictures), self.scene or "none (no new values will be shown)")
            if self.pictures else "No still chosen")

    def _choose_pictures(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Still(s) of the whole recording picture", "",
            "Pictures and recordings (*.png *.jpg *.jpeg *.bmp *.mkv *.mp4);;All files (*)")
        if files:
            self.set_inputs(files, self.scene)

    def _choose_scene(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "Scene collection of the recording program", "", "Scene files (*.json)")
        if file:
            self.set_inputs(self.pictures, file)

    def run_check(self):
        try:
            pc, results = box_alignment.check(self.pictures, "auto", self.scene)
        except box_alignment.InputError as e:
            self.report.setPlainText("Cannot check: %s" % e)
            return
        self.report.setPlainText(box_alignment.table(pc, results))

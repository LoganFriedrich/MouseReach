"""The "Check camera alignment" window: are the eight cameras of the recording
picture zoomed and aimed alike?

The window way of ``mousereach-check-box-alignment``: both call
video_prep/box_alignment.check_all and show its report: the alignment of each
box and whether each box shows its own camera (box_identity.py). It changes
nothing in the recording program; the new crop and scale it shows are typed in
there by a person. Its one writing button saves the reference marks of the box
identity check in this user's MouseReach settings folder. Opened from the
cropping window.
"""
from __future__ import annotations

from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QVBoxLayout,
)

from mousereach.video_prep import box_alignment

INTRO = (
    "Checks from a still of the whole recording picture whether every box is at the "
    "same zoom and in the same place. Take the still on the recording PC in the "
    "recording program at full size (OBS: right-click the preview, Screenshot), with "
    "the trays in and nothing covering the coloured squares. A screenshot of the "
    "program's window does not work. Add the program's scene file to also get the new "
    "crop and scale for each box that is off. Nothing is changed. It also says whether "
    "each box shows its own camera, by comparing the mark above each square with "
    "reference marks saved on a day the boxes were known to be in order.")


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
        self.save_btn = QPushButton("Save marks as reference...")
        self.save_btn.setToolTip(
            "Only with the boxes known to be in order: saves the mark above each square "
            "of the first still as that box's reference. Boxes that are off target are "
            "not saved. Older references are kept.")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._ask_save)
        row.addWidget(self.save_btn)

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
        self.save_btn.setEnabled(bool(self.pictures))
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
            pc, results, identity = box_alignment.check_all(
                self.pictures, "auto", self.scene)
        except box_alignment.InputError as e:
            self.report.setPlainText("Cannot check: %s" % e)
            return
        self.report.setPlainText(box_alignment.full_report(pc, results, identity))

    def _ask_save(self):
        answer = QMessageBox.question(
            self, "Save marks as reference",
            "Is every camera in its own box right now?\n\nThe mark above each square of "
            "the first still becomes that box's reference: later checks say \"wrong "
            "camera\" when a box no longer looks like it.")
        if answer == QMessageBox.Yes:
            self.save_references()

    def save_references(self):
        try:
            pc, results, lines = box_alignment.save_references(self.pictures, "auto")
        except box_alignment.InputError as e:
            self.report.setPlainText("Cannot save: %s" % e)
            return
        self.report.setPlainText(
            box_alignment.table(pc, results)
            + "\n\nReference marks for the box identity check:\n" + "\n".join(lines))

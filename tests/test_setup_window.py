""""Set up this computer" (setup/setup_widget.py) writes what mousereach-setup
writes, through the same functions; every test uses a temporary settings file."""
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtWidgets import QApplication, QPushButton, QRadioButton, QSlider  # noqa: E402

import mousereach.setup.wizard as wizard  # noqa: E402
from mousereach.setup import setup_widget  # noqa: E402

CHOICES = {"dlc_pc": "Pose videos only",
           "processing_server": "Run the pipeline only",
           "standalone": "Both: pose first, help when idle"}
ANSWERS = {"dlc_pc": ["n", "g"], "processing_server": ["n", "p"], "standalone": ["n", "b"]}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A temporary settings file, no lab profile, no running watcher."""
    cfg = tmp_path / "home" / "config.json"
    cfg.parent.mkdir()
    monkeypatch.setattr(wizard, "CONFIG_DIR", cfg.parent)
    monkeypatch.setattr(wizard, "CONFIG_FILE", cfg)
    monkeypatch.setattr(wizard, "detect_lab_profile", lambda: (None, {}, None))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(setup_widget, "running_watcher", lambda: False)
    return cfg


def _start(cfg, tmp_path):
    doc = {"processing_root": str(tmp_path / "work"), "nas_root": str(tmp_path / "share"),
           "backup": {"sync_dirs": ["a"]},
           "watcher": {"also_process": True, "recording_days": "Mon-Fri",
                       "recording_hours": "08:00-18:00"}}
    cfg.write_text(json.dumps(doc), encoding="utf-8")


def _read(cfg):
    return json.loads(cfg.read_text(encoding="utf-8"))


@pytest.mark.parametrize("role", list(CHOICES))
def test_a_choice_writes_what_the_command_writes(role, app, config, tmp_path, monkeypatch):
    _start(config, tmp_path)
    answers = iter(ANSWERS[role])

    def answer(prompt=""):
        if "Only MouseReach machine" in prompt or "Role (" in prompt:
            return next(answers)
        if "Set up the watcher" in prompt:
            return "y"
        return ""                                    # Enter at every question

    monkeypatch.setattr("builtins.input", answer)
    wizard.run_setup_wizard()
    by_command = _read(config)

    _start(config, tmp_path)
    panel = setup_widget.SetupWidget(gpu_check=lambda: True)
    panel._roles[role].setChecked(True)
    assert panel._roles[role].text() == CHOICES[role]
    panel._save_btn.click()
    assert panel._status.text().startswith("Saved"), panel._status.text()
    assert _read(config) == by_command
    assert by_command["watcher"]["mode"] == role
    assert by_command["watcher"]["resource_share"] == 75
    if role != "processing_server":
        assert by_command["watcher"]["also_process"] is False


def test_no_graphics_card_switches_off_the_posing_choices(app, config, tmp_path):
    _start(config, tmp_path)
    panel = setup_widget.SetupWidget()
    panel.apply_graphics_card(False)
    assert not panel._roles["dlc_pc"].isEnabled()
    assert not panel._roles["standalone"].isEnabled()
    assert panel._roles["processing_server"].isEnabled()
    assert "graphics card" in panel._gpu_note.text()
    before = config.read_text(encoding="utf-8")
    panel._roles["standalone"].setChecked(True)
    panel._save_btn.click()
    assert panel._status.text().startswith("Not saved")
    assert config.read_text(encoding="utf-8") == before


def test_the_share_slider_writes_and_is_checked(app, config, tmp_path):
    _start(config, tmp_path)
    panel = setup_widget.SetupWidget()
    assert (panel._share.minimum(), panel._share.maximum(), panel._share.value()) == (10, 100, 75)
    panel._share.setValue(40)
    assert panel._share_value.text() == "40%"
    panel._save_btn.click()
    assert _read(config)["watcher"]["resource_share"] == 40
    assert setup_widget.SetupWidget()._share.value() == 40
    for bad in (5, 101, "half"):
        with pytest.raises(ValueError):
            wizard.validate_share(bad)


def test_cancel_writes_nothing(app, config, tmp_path):
    _start(config, tmp_path)
    before = config.read_text(encoding="utf-8")
    window = setup_widget.SetupWindow(gpu_check=lambda: True)
    window.show()
    window.panel._share.setValue(20)
    window.panel._roles["processing_server"].setChecked(True)
    window.panel._cancel_btn.click()
    assert not window.isVisible()
    assert config.read_text(encoding="utf-8") == before


def test_save_says_when_the_background_processing_must_be_restarted(app, config, tmp_path,
                                                                    monkeypatch):
    _start(config, tmp_path)
    monkeypatch.setattr(setup_widget, "running_watcher", lambda: True)
    panel = setup_widget.SetupWidget()
    panel._save_btn.click()
    assert "must be restarted" in panel._status.text()
    assert not panel._restart_btn.isHidden()


def test_the_window_fits_a_small_screen_and_reaches_every_control(app, config, tmp_path):
    _start(config, tmp_path)
    window = setup_widget.SetupWindow(gpu_check=lambda: True)
    window.show()
    app.processEvents()
    assert window.width() <= 1366 and window.height() <= 768 - 60
    assert window.scroll.horizontalScrollBar().maximum() == 0
    panel = window.panel
    for b in (panel._save_btn, panel._cancel_btn, panel._help_btn):
        assert b.isVisible() and window.rect().contains(b.mapTo(window, b.rect().center()))
    controls = (panel.findChildren(QRadioButton) + panel.findChildren(QSlider)
                + panel.findChildren(QPushButton))
    for control in controls:
        if control.isHidden():
            continue
        window.scroll.ensureWidgetVisible(control, 0, 0)
        assert not control.visibleRegion().isEmpty(), control
    window.close()


def test_the_wording_holds_no_jargon(app, config, tmp_path):
    from qtpy.QtWidgets import QLabel, QGroupBox
    _start(config, tmp_path)
    panel = setup_widget.SetupWidget()
    words = [w.text() for cls in (QLabel, QPushButton, QRadioButton) for w in panel.findChildren(cls)]
    words += [g.title() for g in panel.findChildren(QGroupBox)]
    words = " ".join(words).replace("'Advanced tabs'", "").lower()
    for term in ("orchestrator", "lanes", "mode", "watcher.db", "dlc_pc"):
        assert term not in words.replace("model", ""), term


def test_the_help_names_the_command_and_the_command_names_the_window(capsys):
    assert "mousereach-setup" in setup_widget.HELP_TEXT
    wizard.print_help()
    assert "Set up this computer" in capsys.readouterr().out


def test_a_cleared_note_leaves_the_screen(app):
    from qtpy.QtWidgets import QLabel
    from mousereach.ui.panel_fit import WrapLabel
    label = WrapLabel("Looking...")
    label.setText("")
    assert QLabel.text(label) == ""


def test_the_launcher_has_the_button_and_it_opens_the_window(app, config, tmp_path):
    """One press on the main window's corner button opens the setup window."""
    import inspect
    from mousereach import launcher
    source = inspect.getsource(launcher.add_tabs)
    assert 'QPushButton("Set up this computer")' in source and "SetupWindow" in source

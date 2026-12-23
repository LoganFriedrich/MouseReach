""""Redo a recording" in a window: the same action as
mousereach-watch-unresolvable --forget-recordings, on temporary databases."""
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_forget_recordings import GONE, KEPT, _setup, _snapshot
from test_dashboard_opens_light import _until, dash  # noqa: F401 (fixture)

from mousereach.watcher import forget, singleton

THIRD = "20250103_ABC0103,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000_P1.mkv"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Temporary records, and no real lock, shared database or marker folder."""
    db, coord, claims = _setup(tmp_path)
    from mousereach.watcher import coordination
    monkeypatch.setattr(coordination, "_coordination_db_path", lambda: coord.db_path)
    monkeypatch.setattr(forget, "default_marker_dirs", lambda: [(claims, ".claimed")])
    held = {"by_watcher": False}
    monkeypatch.setattr(singleton, "acquire_watcher_lock",
                        lambda *a: None if held["by_watcher"] else "lock")
    monkeypatch.setattr(singleton, "release_watcher_lock", lambda h: None)
    return type("R", (), dict(db=db, coord=coord, claims=claims, held=held,
                              path=db.db_path, tmp=tmp_path,
                              state=lambda self: _snapshot(db, coord, claims)))()


@pytest.fixture
def win(rig, monkeypatch):
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mousereach.dashboard import redo_recording as rr
    monkeypatch.setattr(rr, "_database_path", lambda: rig.path)
    calls = []
    real = forget.forget_by_name

    def spy(path, names, **kw):
        calls.append((list(names), kw))
        return real(path, names, **kw)

    monkeypatch.setattr(forget, "forget_by_name", spy)
    done = []
    d = rr.RedoRecordingDialog(on_forgotten=lambda: done.append(True))
    d.wait = lambda: _until(app, lambda: not d._busy())
    d.answer = True
    d.asked = []
    d._confirm = lambda names: (d.asked.append(list(names)), d.answer)[1]
    assert d.wait()
    yield type("W", (), dict(d=d, calls=calls, done=done))
    d.wait()
    d.close()


def _select(d, *names):
    d.list.clearSelection()
    for i in range(d.list.count()):
        if d.list.item(i).text() in names:
            d.list.item(i).setSelected(True)


def _preview(d):
    d.preview_btn.click()
    assert d.wait()


def _forget(d):
    d.forget_btn.click()
    assert d.wait()


def test_lists_what_is_on_record_and_nothing_is_chosen(win):
    d = win.d
    assert [d.list.item(i).text() for i in range(d.list.count())] == [GONE, KEPT]
    assert not d.preview_btn.isEnabled() and not d.forget_btn.isEnabled()
    assert win.calls == []


def test_a_recording_known_only_to_the_shared_records_or_the_videos_is_listed(rig):
    with rig.coord.engine.connect() as conn:
        from sqlalchemy import text
        conn.execute(text("INSERT INTO pipeline_collages (filename, hostname, state, "
                          "claimed_at) VALUES (:f, 'other', 'cropped', 'x')"), {"f": THIRD})
        conn.commit()
    assert forget.known_recordings(rig.path) == [GONE, KEPT, THIRD]
    assert forget.known_recordings(rig.path, local_only=True) == [GONE, KEPT]
    stem = THIRD[:-len(".mkv")]
    rig.db.register_video("20250103_ABC0103_P1", str(rig.tmp / "v.mp4"), collage_id=stem)
    assert stem in forget.known_recordings(rig.path, local_only=True)


@pytest.mark.parametrize("chosen", [(GONE,), (GONE, KEPT)])
def test_preview_shows_the_commands_lines_and_changes_nothing(win, rig, chosen):
    before = rig.state()
    _select(win.d, *chosen)
    _preview(win.d)
    assert win.calls[-1][0] == list(chosen) and win.calls[-1][1]["dry_run"] is True
    shown = win.d.output.toPlainText().splitlines()
    assert shown[0] == f"[watcher db] {rig.path}"
    assert f"Recordings named: {len(chosen)}" in shown
    assert f"  videos: {2 * len(chosen)}" in shown
    assert shown[-1] == "DRY RUN -- nothing was written."
    assert rig.state() == before


def test_select_all_takes_every_recording(win):
    win.d.all_btn.click()
    assert win.d.chosen() == [GONE, KEPT]


def test_cancel_at_the_question_changes_nothing(win, rig):
    before = rig.state()
    _select(win.d, GONE)
    _preview(win.d)
    win.d.answer = False
    _forget(win.d)
    assert win.d.asked == [[GONE]]
    assert len(win.calls) == 1 and rig.state() == before


def test_confirm_calls_the_shared_function_once_with_the_previewed_names(win, rig):
    _select(win.d, GONE)
    _preview(win.d)
    win.calls.clear()
    _forget(win.d)
    assert [(n, kw.get("dry_run", False)) for n, kw in win.calls] == [([GONE], False)]
    assert not rig.db.collage_exists(GONE) and rig.db.collage_exists(KEPT)
    assert win.d.output.toPlainText().endswith("Deleted.")
    assert win.done == [True]
    assert not win.d.forget_btn.isEnabled()      # a second press does nothing


def test_changing_the_choice_after_a_preview_needs_a_new_preview(win):
    _select(win.d, GONE)
    _preview(win.d)
    assert win.d.forget_btn.isEnabled()
    _select(win.d, GONE, KEPT)
    assert not win.d.forget_btn.isEnabled()
    assert "Preview again" in win.d.output.toPlainText()


def test_records_that_changed_since_the_preview_are_not_deleted(win, rig):
    _select(win.d, GONE)
    _preview(win.d)
    rig.db.log_step("20250101_ABC0101_P1", "dlc", "completed")
    before = rig.state()
    _forget(win.d)
    assert "changed since the preview" in win.d.output.toPlainText()
    assert rig.state() == before and win.done == []


def test_a_running_watcher_is_refused_in_words(win, rig):
    before = rig.state()
    _select(win.d, GONE)
    _preview(win.d)
    rig.held["by_watcher"] = True
    _forget(win.d)
    assert "watcher" in win.d.output.toPlainText()
    assert rig.state() == before
    _preview(win.d)
    assert "watcher" in win.d.output.toPlainText()
    assert not win.d.forget_btn.isEnabled()


def test_this_computer_only_leaves_the_shared_records(win, rig):
    win.d.local_only.setChecked(True)
    assert win.d.wait()
    _select(win.d, GONE)
    _preview(win.d)
    _forget(win.d)
    assert not rig.db.collage_exists(GONE)
    assert len(rig.coord.get_all_video_states()) == 4
    assert len(list(rig.claims.iterdir())) == 4


def test_a_shared_database_that_cannot_be_reached_is_said_and_nothing_changes(
        win, rig, monkeypatch):
    from mousereach.watcher import coordination
    _select(win.d, GONE)
    monkeypatch.setattr(coordination, "_coordination_db_path",
                        lambda: rig.tmp / "gone" / "central.db")
    _preview(win.d)
    assert "shared database cannot be reached" in win.d.output.toPlainText()
    assert rig.db.collage_exists(GONE) and not win.d.forget_btn.isEnabled()


def test_command_prints_the_same_lines_as_the_window(rig, monkeypatch, capsys):
    from mousereach.watcher import cli
    monkeypatch.setattr(cli, "_resolve_db_path", lambda: rig.path)
    listed = rig.tmp / "names.txt"
    listed.write_text(f"# replaced\n{GONE}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--forget-recordings", str(listed), "--dry-run"])
    cli.main_unresolvable()
    counts = forget.forget_by_name(rig.path, [GONE], dry_run=True)
    assert capsys.readouterr().out.splitlines() == forget.report_lines(1, counts, True)
    assert rig.db.collage_exists(GONE)


def test_the_dashboard_has_the_button_and_opens_the_window(dash, monkeypatch):
    from qtpy.QtWidgets import QPushButton, QWidget
    from mousereach.dashboard import redo_recording as rr
    opened = []

    class Stand(QWidget):
        def __init__(self, parent=None, on_forgotten=None):
            super().__init__()
            opened.append(on_forgotten)

        def setModal(self, _on):
            pass

    monkeypatch.setattr(rr, "RedoRecordingDialog", Stand)
    dash.d.details_section.toggle.setChecked(True)
    buttons = [b for b in dash.d.findChildren(QPushButton)
               if b.text() == "Redo a recording..."]
    assert len(buttons) == 1 and opened == []    # nothing is made until pressed
    buttons[0].click()
    assert opened == [dash.d._refresh_data]

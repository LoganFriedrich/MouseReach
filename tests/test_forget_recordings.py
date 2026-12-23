"""--forget-recordings: the named recordings are gone, everything else stays."""
from pathlib import Path

from sqlalchemy import text

from mousereach.watcher.coordination import PipelineCoordinator
from mousereach.watcher.db import WatcherDB
from mousereach.watcher.forget import forget_recordings, single_stems
from mousereach.watcher.state import WatcherStateManager

GONE = "20250101_ABC0101,ABC0102,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000_P1.mkv"
KEPT = "20250102_ABC0101,ABC0102,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000,CNT0000_P1.mkv"


def _setup(tmp_path):
    db = WatcherDB(tmp_path / "watcher.db")
    coord = PipelineCoordinator(tmp_path / "central.db")
    claims = tmp_path / "claims"
    claims.mkdir()
    for name in (GONE, KEPT):
        db.register_collage(name, str(tmp_path / name))
        coord.ensure_tables()
        with coord.engine.connect() as conn:
            conn.execute(text("INSERT INTO pipeline_collages (filename, hostname, state, "
                              "claimed_at) VALUES (:f, 'h', 'cropped', 'x')"), {"f": name})
            conn.commit()
        for stem in single_stems(name):
            db.register_video(stem, str(tmp_path / f"{stem}.mp4"), collage_id=name)
            db.log_step(stem, "crop", "completed")
            coord.insert_video_state_if_absent(stem, "h", "validated", "x", collage_id=name)
            (claims / f"{stem}.claimed").write_text("h")
    return db, coord, claims


def _snapshot(db, coord, claims):
    return (sorted(n for n in (GONE, KEPT) if db.collage_exists(n)),
            sorted(s for n in (GONE, KEPT) for s in single_stems(n) if db.video_exists(s)),
            sorted(coord.get_all_video_states()), sorted(coord.get_all_collage_states()),
            sorted(p.name for p in claims.iterdir()))


def test_stems_skip_empty_slots():
    assert single_stems(GONE) == ["20250101_ABC0101_P1", "20250101_ABC0102_P1"]


def test_dry_run_changes_nothing(tmp_path):
    db, coord, claims = _setup(tmp_path)
    before = _snapshot(db, coord, claims)
    counts = forget_recordings(db, [GONE], coord, [(claims, ".claimed")], dry_run=True)
    assert counts["videos"] == 2 and counts["collages"] == 1
    assert counts["shared pipeline_collages"] == 1
    assert _snapshot(db, coord, claims) == before


def test_forget_removes_only_the_named_and_it_is_new_again(tmp_path):
    db, coord, claims = _setup(tmp_path)
    counts = forget_recordings(db, [GONE], coord, [(claims, ".claimed")])
    assert counts["processing_log"] == 2 and counts["claim markers *.claimed"] == 2
    assert _snapshot(db, coord, claims) == (
        [KEPT], single_stems(KEPT), single_stems(KEPT), [KEPT],
        [f"{s}.claimed" for s in single_stems(KEPT)])
    scan = tmp_path / "intake"
    scan.mkdir()
    (scan / GONE).write_bytes(b"x")
    state = WatcherStateManager.__new__(WatcherStateManager)
    state.db = db
    assert state.discover_new_collages(scan) == [GONE]


def test_local_only_leaves_the_shared_records(tmp_path):
    db, coord, claims = _setup(tmp_path)
    forget_recordings(db, [GONE], coord, [(claims, ".claimed")], local_only=True)
    assert not db.collage_exists(GONE)
    assert len(coord.get_all_video_states()) == 4
    assert len(list(claims.iterdir())) == 4

"""pipeline_index.json keeps every writer's changes when several save at once.

Several processes write the index (the watcher's pipeline lanes, review
windows, the scanner), each from its own copy loaded earlier. A save used to
write the whole copy (putting back other writers' entries as they were when it
loaded) through one shared temp name (which made concurrent saves fail). A save
now merges only what its copy changed, under the index's lock file.
"""
import json
import multiprocessing
from pathlib import Path

from mousereach.index.index import PipelineIndex


def _record(index, vid, stage="Processing"):
    index.record_video(vid, stage, {stage: [vid + ".mp4"]},
                       {"seg_validation": "needs_review"})


def test_two_copies_loaded_together_keep_both_changes(tmp_path):
    first = PipelineIndex(tmp_path)
    second = PipelineIndex(tmp_path)
    first.load()
    second.load()
    _record(first, "20250101_CNT0101_P1")
    _record(second, "20250101_CNT0102_P1")
    first.save()
    second.save()
    on_disk = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())
    assert set(on_disk["videos"]) == {"20250101_CNT0101_P1", "20250101_CNT0102_P1"}
    assert not (tmp_path / "pipeline_index.json.lock").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_a_removal_and_another_copys_change_both_hold(tmp_path):
    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT0101_P1")
    _record(seed, "20250101_CNT0102_P1")
    seed.save()

    remover = PipelineIndex(tmp_path)
    changer = PipelineIndex(tmp_path)
    remover.load()
    changer.load()
    remover.remove_video("20250101_CNT0101_P1")
    changer.record_validation_changed("20250101_CNT0102_P1", "seg", "validated")
    remover.save()
    changer.save()

    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    assert set(videos) == {"20250101_CNT0102_P1"}
    assert videos["20250101_CNT0102_P1"]["metadata"]["seg_validation"] == "validated"


def test_an_untouched_entry_is_never_written_back_stale(tmp_path):
    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT0101_P1")
    seed.save()

    stale = PipelineIndex(tmp_path)
    stale.load()                       # holds the entry as 'needs_review'
    fresh = PipelineIndex(tmp_path)
    fresh.load()
    fresh.record_validation_changed("20250101_CNT0101_P1", "seg", "validated")
    fresh.save()
    _record(stale, "20250101_CNT0199_P1")   # changes only another video
    stale.save()

    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    assert videos["20250101_CNT0101_P1"]["metadata"]["seg_validation"] == "validated"
    assert "20250101_CNT0199_P1" in videos


def test_a_rebuild_replaces_the_whole_file(tmp_path):
    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT0101_P1")
    seed.save()

    rebuilt = PipelineIndex(tmp_path)
    rebuilt.start_over()
    _record(rebuilt, "20250101_CNT0102_P1")
    rebuilt.save()

    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    assert set(videos) == {"20250101_CNT0102_P1"}


def test_a_corrupt_file_is_rebuilt_from_the_saved_changes(tmp_path):
    (tmp_path / PipelineIndex.INDEX_FILE).write_text("{ not json")
    index = PipelineIndex(tmp_path)
    index.load()
    _record(index, "20250101_CNT0101_P1")
    index.save()
    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    assert set(videos) == {"20250101_CNT0101_P1"}


def test_a_save_that_cannot_lock_says_so_and_keeps_the_file(tmp_path, monkeypatch, caplog):
    from mousereach.review import causal_review_io

    seed = PipelineIndex(tmp_path)
    seed.load()
    _record(seed, "20250101_CNT0101_P1")
    seed.save()
    before = (tmp_path / PipelineIndex.INDEX_FILE).read_text()

    def busy(lock, token, wait_s=None):
        raise causal_review_io.IndexLockBusy("held by another writer")

    monkeypatch.setattr(causal_review_io, "_take_lock", busy)
    index = PipelineIndex(tmp_path)
    index.load()
    _record(index, "20250101_CNT0102_P1")
    with caplog.at_level("WARNING"):
        index.save()
    assert (tmp_path / PipelineIndex.INDEX_FILE).read_text() == before
    assert "Pipeline index not saved" in caplog.text
    assert index._dirty        # the change is still to be written


def _writer(root, prefix, count, start):
    """One process: load once, then record and save one video at a time --
    the way each pipeline step records its file."""
    start.wait()
    index = PipelineIndex(Path(root))
    index.load()
    for i in range(count):
        _record(index, "%s_%02d" % (prefix, i))
        index.save()


def test_processes_saving_at_once_lose_nothing(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    writers = [ctx.Process(target=_writer,
                           args=(str(tmp_path), "20250101_CNT01%02d_P1" % n, 12, start))
               for n in range(4)]
    for w in writers:
        w.start()
    start.set()
    for w in writers:
        w.join(120)
        assert w.exitcode == 0
    videos = json.loads((tmp_path / PipelineIndex.INDEX_FILE).read_text())["videos"]
    expected = {"20250101_CNT01%02d_P1_%02d" % (n, i) for n in range(4) for i in range(12)}
    assert set(videos) == expected
    assert not (tmp_path / "pipeline_index.json.lock").exists()
    assert not list(tmp_path.glob("*.tmp"))

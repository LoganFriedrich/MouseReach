"""Cuts a person made (``boundary_source: human``) or confirmed (``cuts_confirmed``) are a person's everywhere: every place that asks "are these a person's cuts?" asks
the one function, review.causal_review_io.cuts_taken_as_made. A segments file with either mark gets the same answer at each of those places; one with neither gets the
other.

Built under tmp_path with invented ids.
"""
import json

import pytest

STEM = "20990101_ABC0101_P1"
CONFIRMED = {"by": "someone", "at": "2099-01-01T10:00:00", "note": ""}
KINDS = {"human": {"boundary_source": "human"}, "confirmed": {"cuts_confirmed": CONFIRMED}, "machine": {"boundary_source": "algorithm"}, "bare": {}}
PERSONS = ("human", "confirmed")


def _seg(kind, version="2.1.3"):
    d = {"segmenter_version": version, "boundaries": [10, 1800, 3600]}
    d.update(KINDS[kind])
    return d


def _write(folder, kind, version="2.1.3", name=None):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / (name or ("%s_segments.json" % STEM))
    p.write_text(json.dumps(_seg(kind, version)), encoding="utf-8")
    return p


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_one_function(kind):
    from mousereach.review.causal_review_io import cuts_taken_as_made
    assert cuts_taken_as_made(_seg(kind)) is (kind in PERSONS)


# ---------------------------------------------------------------- the resume rules: a person's cuts are exempt from the segmenter's version, later outputs are kept

SCORER = "DLC_resnet50_TestModelshuffle1_100"
DECL = {"versions": {"segmenter": "2.2.4", "reach_detector": "8.1.0", "outcome_detector": "6.1.0", "assignment": "2.1.0", "kinematic_extractor": "2.6.0", "dlc_scorer": SCORER}}


def _processing(tmp_path, kind):
    d = tmp_path / "Processing"
    _write(d, kind)                                                   # a segmenter version older than any floor
    (d / ("%s_reaches.json" % STEM)).write_text(json.dumps({"detector_version": "8.1.0"}))
    (d / ("%s_pellet_outcomes.json" % STEM)).write_text(json.dumps({"detector_version": "6.1.0"}))
    (d / ("%s_reach_assignments.json" % STEM)).write_text(json.dumps({"version": "2.1.0"}))
    (d / ("%s_processing_manifest.json" % STEM)).write_text(json.dumps({"dlc_model": {"dlc_scorer": SCORER}}))
    return d


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_returning_or_restored_video_with_a_persons_cuts_keeps_its_later_outputs(tmp_path, kind):
    from mousereach.watcher.resume_point import current_start, restored_hold_start
    d = _processing(tmp_path, kind)
    want = "checks" if kind in PERSONS else "segmentation"
    assert current_start(d, STEM, "checks", DECL, SCORER)[0] == want
    assert restored_hold_start(d, STEM, DECL, SCORER, {})[0] == want


# ---------------------------------------------------------------- the version scan and recording retirement

COMPARISON = {"is_current": False, "stale_components": ["segmenter"], "unrecorded_components": [], "needs_full_reprocess": False, "compat_used": []}


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_scan_and_retirement_do_not_stale_a_persons_cuts(tmp_path, kind):
    from mousereach.watcher.reprocessor import ReprocessingScanner
    import mousereach.video_prep.core.collage_provenance as cp
    folder = tmp_path / "Analyzed" / "P" / "C"
    manifest = folder / ("%s_processing_manifest.json" % STEM)
    _write(folder, kind)
    manifest.write_text("{}", encoding="utf-8")
    scanner = ReprocessingScanner.__new__(ReprocessingScanner)
    kept = scanner._drop_human_seg_staleness(STEM, {STEM: manifest}, dict(COMPARISON))
    retired = cp._drop_human_seg_staleness(STEM, folder, dict(COMPARISON))
    for out in (kept, retired):
        assert (out["stale_components"] == []) is (kind in PERSONS) and out["is_current"] is (kind in PERSONS)


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_filed_segments_file_a_person_fixed_is_told_apart_from_a_machines(tmp_path, kind):
    from mousereach.watcher.reprocessor import ReprocessingScanner
    scanner = ReprocessingScanner.__new__(ReprocessingScanner)
    folder = tmp_path / "Analyzed" / "P" / "C"
    _write(folder, kind)
    scanner.archive_dir = tmp_path / "Analyzed"
    import mousereach.pipeline.analyzed_tree as at
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(at, "first_file", lambda root, name: folder / name)
        assert scanner._segments_human_fixed(STEM) is (kind in PERSONS)
    finally:
        mp.undo()


# ---------------------------------------------------------------- a failed run that holds a person's cuts, the release check, the triage view

@pytest.mark.parametrize("kind", list(KINDS))
def test_an_unfiled_cut_of_a_person_stays_with_the_failed_run(tmp_path, kind):
    from mousereach.watcher.orchestrator import ProcessingOrchestrator
    o = object.__new__(ProcessingOrchestrator)
    o.processing_dir = tmp_path / "Processing"
    local = _write(o.processing_dir, kind)
    import mousereach.archive.core as arch
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(arch, "get_archive_destination", lambda vid: tmp_path / "nothing_filed")
        assert (o._unfiled_cuts_of_a_person(STEM) == local) is (kind in PERSONS)
    finally:
        mp.undo()


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_release_check_sees_a_persons_cuts(tmp_path, kind):
    from mousereach.review.release_cli import _boundary_source_human
    _write(tmp_path, kind)
    assert _boundary_source_human(tmp_path, STEM) is (kind in PERSONS)


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_triage_view_counts_a_persons_cuts_as_fixed_by_a_person(tmp_path, kind):
    from mousereach.review.triage_status import triage_status
    _write(tmp_path, kind)
    for suffix in ("_pellet_outcomes.json", "_reach_assignments.json"):
        (tmp_path / ("%s%s" % (STEM, suffix))).write_text("{}", encoding="utf-8")
    st = triage_status(tmp_path, STEM)
    assert st.seg_human_fixed is (kind in PERSONS)

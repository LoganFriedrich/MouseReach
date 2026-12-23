# Segmentation: cutting a video into one stretch per pellet

Describes: `src/mousereach/segmentation/` (all of it), plus the places outside it that run segmentation or read its output: `src/mousereach/pipeline/run_all.py`, `src/mousereach/pipeline/reprocess_to_current.py`, `src/mousereach/watcher/orchestrator.py`, `src/mousereach/watcher/review_gate.py`, `src/mousereach/review/staging.py`, `src/mousereach/review/triage_status.py`, `src/mousereach/review/fix_segmentation_widget.py`

Code is named by function, class or constant; line numbers are not given because they move.

**The segmenter in use is the tray-chain segmenter, version 3.0.0** (`src/mousereach/segmentation/v3/`, section 0). It is the tool's segmenter: every video the pipeline processes is cut by it, with no marker and no setting, and 3.0.0 is the segmenter version the tool declares (`pipeline/versions.py: code_stamped_versions`, `pipeline_versions.json`). The previous segmenter, the multi-proposer segmenter (version 2.2.4, sections 1 to 11 below), is kept in the code so the lab can go back: it runs only where the setting `segmentation.algorithm: "multi"` or the environment variable `MOUSEREACH_SEGMENTER=multi` names it. Both are asked for through `segmentation/core/engine.py`. `tools/check_segmenter_golden.py` compares the tray-chain segmenter's results with stored ones.

**Performance against the previous segmenter.** On 250 videos (4,996 segments) scored against boundaries people set:

| Segmenter | Segments right | Segments wrong | Sent to a person |
|---|---|---|---|
| multi-proposer 2.2.4 (previous) | 2,429 | 2,567 | 0 |
| tray-chain 3.0.0 (in use) | 4,896 | 5 | 95 |

The tray-chain segmenter's boundaries sit a median of 3 frames late. It costs about two and a half minutes a video (the previous one took seconds), because it reads the video as well as the pose.

**What the raise from 2.2.4 to 3.0.0 does and does not do.** Only videos processed from now on are cut by the tray-chain segmenter. A filed video is final and is never re-run, re-queued or changed by the raise (`watcher/reprocessor.py: filed_is_final`). The segmenter's floor (`pipeline/versions.py: DEFAULT_MINIMUM_VERSIONS`, 2.2.3) did not rise, so a video that already has cuts of 2.2.3 or 2.2.4 (waiting in the triage or re-segmentation queue, held for hand scores, or resuming in Processing) keeps them; such a video is cut by the tray-chain segmenter only when a person orders it (`mousereach-rerun-from-segmentation`). To go back: set `segmentation.algorithm` to `multi` in the lab settings (no deploy needed), or revert the commit and deploy.

---

## 0. The segmenter in use: the tray-chain segmenter (3.0.0)

**One seam.** Every caller cuts a video through `segmentation/core/engine.py: run_segmenter(pose_path, video_path, algorithm=None)`: the segmentation step (`batch.process_single`, which the watcher, the by-hand run "Run chosen videos" and bring-current all call), the review stager (`review/staging.py: stage_video`) and the old per-step review window (`segmentation/review_widget.py`, which does not cut). With no `algorithm` the selected one runs (`engine.selected_algorithm`): the tray-chain segmenter (`tray_chain`, 3.0.0), unless the setting or the environment variable says `multi`. The only caller that names a segmenter is the segmentation step, for a video that carries the marker of a person-ordered re-run (`batch.algorithm_for`): such a video is cut by the tray-chain segmenter whatever the setting says. The worker process, the precomputed records, the hand-over to the re-segmentation queue and `boundary_decisions` exist only on the tray-chain segmenter's path. The tool's declared segmenter version is 3.0.0 (`engine.declared_segmenter_version`, read by `pipeline/versions.py: code_stamped_versions`), whatever a setting selects on one machine.

**How its cuts are told apart.** Its segments file carries `segmenter_version` 3.0.0 and `segmenter_algorithm` (`tray_chain_<chain version>`); its processing manifest carries the same version under `pipeline_versions.segmenter`, plus `segmenter_algorithm`. Before it became the default it ran only on ordered re-runs and its files also carried `segmenter_trial: true`: those are cuts of the same segmenter and are read as such (`engine.is_tray_chain_cut`); no file is written with that key any more. A file of version 2.2.x is a cut of the previous segmenter.

**What it needs and how it runs.** The pose file and the video (the mp4 beside the pose; a node that has no video parks the video as unresolvable before the step; nothing is fetched only where a setting names the previous segmenter, which reads the pose alone). It proves which pellet is in front by the number the tray shows above each presented area. It takes about two and a half minutes a video, so the step runs it in a worker process (`python -m mousereach.segmentation.worker`) at idle priority under a time limit (settings, section `segmentation`: `run_in_worker`, `worker_time_limit_s` default 1800, `worker_priority` default `idle`); the watcher never imports the number reader's libraries. The worker is told which process started it (`--parent-pid`) and ends itself, with what it started, when that process is gone; its temporary folder is removed however the call ends; its thread pools are capped as the rest of the tool's are (`segmentation/worker.py`). The old per-step review window (`segmentation/review_widget.py`) does not run a segmenter on its own thread: a video with no segments file there is shown with no cuts, its saving buttons off and a message naming the tool that cuts it ("Run chosen videos..." or `mousereach-segment`). The fitted files (number-reader network, learned end cuts, frozen length ranges) ship inside the package (`segmentation/v3/models/`).

**Three outcomes, told apart by a fact** (`batch.process_single` result `error_kind`):

| What happened | `success` | `error_kind` | Where the video goes |
|---|---|---|---|
| It decided every cut of a full tray (20 presentations, 21 cuts) | true | - | on through reach detection |
| It left a boundary to a person, or found fewer presentations than a full tray | false | `to_a_person` | the WHOLE video to the re-segmentation (deep review) queue, as `segmentation_failed: the segmenter left it to a person: ...`, with the segments file in its bundle |
| The step broke (video or pose unreadable, fitted file or library missing, worker killed or past its time limit) | false | `infrastructure` | nowhere: the step is marked failed and the watcher's retry runs it again (`orchestrator.segmentation_could_not_run` reads the fact; it never matches error text first) |

**A person-ordered re-run and its marker.** A video taken back with `mousereach-rerun-from-segmentation` carries the marker `<video>_rerun_from_segmentation.json`. A step that broke leaves the marker where it is. **The marker stays with the video until the re-run has ended.** The step does not take it away when the cuts are written: it writes `trial_cuts_written_at` into it (the key keeps its earlier name) and goes on. A later pass of the step in the same run (the retry of a step after it that broke, a restart of the watcher, a restored hold) finds the tray-chain segmenter's cuts in the segments file (`engine.is_tray_chain_cut`, a version at least the segmenter's number: `pipeline/versions.py: version_acceptable`) and the marker saying its cuts are written, and keeps them like any acceptable existing segmentation: the step is not redone. Without a marker, on an ordinary run, the step cuts whenever it is asked to run, as a step always did; where a setting names the previous segmenter, that segmenter never cuts over the tray-chain segmenter's cuts. The keep sits in the step, so it does not depend on where the run is told to start: the cuts of a re-run survive a start at segmentation that a pose difference caused. A kept cut gives the verdict the first pass gave (a boundary left to a person goes to a person again, from the file's `needs_human`). The marker is removed where the run ends: filed (`archive/core.py: archive_video`), or back in a review queue, the re-segmentation queue included (`watcher/review_routing.py: move_video_bundle`); a person's cuts or a tray that is not cut end it at once. It is never carried out of Processing with the video's files (`pipeline/fsutil.py: RUN_MARKER_SUFFIXES`): not into a queue's bundle, not into the filed folder. A marker that does not say its cuts are written is a person's new order, so a video already cut is cut again when it is taken back a second time. The marker counts as a machine file (`review_routing.is_machine_output`), never a person's: a marker left in Processing by an earlier attempt does not block a new take-back (the new marker replaces it), and an ordinary review return drops a marker found in a bundle instead of carrying it back into Processing. A step that broke keeps it; a restart of a video from a new crop removes it with the video's other machine files. A segments file that exists but cannot be read is left as it is and the step fails as `infrastructure` (what it holds cannot be told, and it may be a person's cuts); an error while writing the cuts is `infrastructure` too. Both hold for every run of the tray-chain segmenter, ordinary or ordered. Only where a setting names the previous segmenter does the step do what that segmenter always did: a segments file it cannot read is cut again over, and an error while writing the cuts is a failed result with no `error_kind`, judged by `segmentation_could_not_run` on the facts it always read.

**What is in the segments file.** The schema is unchanged (`boundaries`, `detection`, `intervals`, `boundary_flags`, `needs_human`, `candidates`, ...). The cuts written are every cut the segmenter placed, one per frame, strictly increasing: no padding to 21 and no cut invented, so a tray that stopped early has fewer. Keys of its own, ignored by older readers: `boundary_decisions` (per boundary, in the order of `boundaries`: `decided`, the `pellet` number it read, the `rule` that placed the cut and the `reason`) and `segmenter_detail` (`chain_version`, `n_decided_pellets`, `fewer_presentations`, `pellets_presented`, `unplaced_pellets`, `source`: `computed` or `precomputed`). A boundary left to a person also has an entry in `boundary_flags` with `needs_check` true.

**The hand-over.** In the fix-segmentation tool the placed cuts are the proposals a person accepts or moves (the guided walk, as for any machine's cuts); the ones the segmenter left to the person are marked in the walk (a small line "The segmenter left this cut to you" under the answer buttons, the reason on hover) and in the segment table, and the full reason (the **?** help, and the tooltip of the "Here because" line) says how many, which pellets have no cut at all and that the tray stopped early (`review/resegmented.py: boundary_marks, boundary_note, segmenter_summary`). When the person saves, the record moves to `boundary_decisions_resolved` as `needs_human` moves to `needs_human_resolved`, and from then on the cuts are a person's and are never re-cut. When nothing could be placed there is no segments file and the person cuts from the start, as before. The boundaries people set there are still used to improve the segmenter.

**Cuts and the numbers after them.** A short tray reaches the steps after segmentation only with a person's cuts (`cuts_taken_as_made`): `pipeline/triage.py: check_structural` takes them as made, `segmentation/review_widget.py: _load_algorithm_boundaries` no longer pads to or cuts at 21, and readers number pellets by position without a fixed count (`review/causal_review_io.py: segments_from_segmentation`). `reach/core/triage.py`, `outcomes/core/triage.py` (the deprecated triage commands) and `segmentation/core/triage.py` still name 20 or 21 in flag text; the watcher runs none of them.

**Versions.** The tool's declared segmenter version is 3.0.0. The segmenter's number (`minimum_versions`, else 2.2.3) did not rise with it, so a cut of 3.0.0 and a cut of the previous segmenter (2.2.3, 2.2.4) are both at or above it, and a review return, a restored hold and the version scan keep either (`pipeline/versions.py: version_acceptable`; see "an existing output is kept when its version is at least the step's number" in `docs/PIPELINE_AS_BUILT.md`). The version scan marks no filed video (filed is final).

**Precomputed results.** The setting `segmentation.precomputed_results_dir` names a folder of `<video id>.json` records (`segmentation/core/records.py`). A record is used by the step only when its code version is the running chain's (`v3.result.ALGORITHM_VERSION`), the code that made it is the code that is running, and its video file and pose file have the size and modification time recorded in it (two seconds' give); any other record is ignored with the reason in the log and the step computes. "The code that is running" is the content hash of the package `segmentation/v3` (`records.package_hash`): a record of this tool's worker carries it (`code_sha256`) and must equal it; a record of the bulk job names only its commit (`code_commit`) and counts only when that commit is `records.CODE_COMMIT` (`4e7a94a`) and the package still hashes to `records.PACKAGE_SHA256`, the hash of the package at that commit. Changing the segmenter's code therefore stops every record that names only a commit. Unset, the feature is off. The previous segmenter never looks at it.

**Re-running triage videos from segmentation.** `mousereach-rerun-from-segmentation` and the Run Pipeline tab's "Re-run triage videos from segmentation..." button (`watcher/rerun_from_segmentation.py`). With `--from-resegmentation` the command also takes named videos of the re-segmentation queue whose boundaries no person set or confirmed there (CLI_REFERENCE.md; a person's answers and notes never keep a video out of the re-run, in either queue: they are put back by frame as below); the reason each was there is kept in `<video>_reason_before_rerun_<time>.json` beside it, and the rest of this paragraph holds for them alike. The video is taken back with the return scan's own function, `review_return._return_to_processing(..., resume_from="segmentation")`, and a marker file (`<video>_rerun_from_segmentation.json`) goes back with it. The segmentation step reads the marker, cuts the video with the tray-chain segmenter (whatever a setting names), writes `segmenter_recut_by_frames: true` beside the re-cut record, and notes in the marker that the cuts are written; the marker is taken away only where the run ends (above). The answers a person gave then follow their frames (`review/causal_review_io.py: recut_verdict, answer_is_same_presentation`): an answer is attached to a new stretch only when that stretch is essentially the same presentation -- the old stretch the answer was given on and the new stretch correspond one to one (each holds more than half of the other), no other old stretch overlaps the new one by more than a small edge (a tenth of it, `SAME_PRESENTATION_EDGE`) and no other new stretch overlaps the old one by more than a tenth of it (no merge, no split), and every frame the answer names (causal reach, interaction frame, ignore window) lies inside the new stretch; an answer that names no frames needs the first two alone, so a cut that moved a few frames keeps its answers. An answer a save set aside after an earlier re-cut is considered again by the same rule against the cuts as they are now, so a later re-cut that brings its stretch back attaches it again (a newer answer of the pellet's own stands over it). The pellet number on the answer is not evidence. In every other case (a merge, a split, a cut that moved across the answer's frames, a named reach now in another stretch) the answer stays in the review file as a previous answer, applied nowhere, and its pellet is asked again (`recut_voided_segments`, the gate flags it for triage; the triage window shows the earlier answer in words on that pellet, `earlier_answers_on`). `recut_answer_fates` counts them: every earlier answer is attached or kept. An answer whose frames lie past every new pellet is asked on the nearest pellet (`pellets_for`). Two earlier answers that land in one new pellet (a short old pellet merged into a long one passes the same-presentation test for the long one, being under a tenth of the new pellet): the pellet is asked again with every earlier answer on it shown; when they say different things (another outcome or another causal reach) none is applied until a person answers, when they agree the long one's stays applied meanwhile. Whether an "untouched" short pellet contradicts a reach outside its frames is not decided in code: it is asked. The command records the video's history of such a re-run at take-back: `answers_follow_frames_since` (`ORDERED_RERUN_KEY`) goes into the bundle's segments file, if any, and into every copy of the review file (`rerun_from_segmentation._record_rerun_history`; a failed take-back puts every file back as it was). Every later segments file keeps it (the segmenter's next re-cut record carries it, and a person's cuts in the segmentation fixer or from ground truth keep the file's fields) and every save of the review keeps it, so it survives a run that places no cut and a first segments file written by the fixer; every later re-cut of that video follows the answers -- and the notes -- by their frames the same way (`recut_keys`, `ordered_rerun_history`, `review_rerun_history`). A video with an open "are you sure?" recheck in its review -- one whose frames no answer given since covers -- is refused, naming those frames; a review copy that cannot be read refuses it in both queues, because its answers could not be put back and the next save would rewrite the durable copy without them. A bundle whose segments file is a person's cuts (`boundary_source: human`) or carries `cuts_confirmed`, or whose reach, outcome or assignment file carries a person's mark, is refused before anything moves, with the reason said per video; for the others a copy of every output the run replaces is kept first in `<Processing>/_archived/segmentation_before_rerun_<time>`. Every other refusal (the machine's role, a stop request, the one-watcher lock, the video's state) is asked before the bundle leaves the queue (`run_one.preflight_refusal`); a failure after the take-back leaves the video in Processing, set to start at segmentation. The rule is the same on a video with no such re-run in its history: after every re-cut (a person's in the fixer, the segmenter's) the answers follow their frames this way; the history is a record only and decides nothing. The button asks before it takes anything back (`pipeline/batch_widget.py: confirm_rerun`): for a project it says how many videos and that EVERY video of the project that waits in the triage queue will be taken back and re-cut by the segmenter; Yes and Cancel are offered and Cancel is the default.

---

## 1. The previous segmenter (multi-proposer, 2.2.4): what it does

Sections 1 to 11 describe the previous segmenter, which runs only where a setting names it (top of this page). They are kept because its code is kept.

A session video shows a mouse reaching for food pellets. A machine (the ASPA tray) advances a new pellet into place roughly every 30 seconds. Segmentation finds the frames at which the tray advanced, so that everything downstream can talk about "segment 7" instead of "frames 11213 to 13052".

It does **not** look at the video. It reads a DeepLabCut pose file (`.h5`), which gives, per frame, an x/y position and a "likelihood" (a 0-to-1 confidence from the tracking network) for each of 18 tracked points (`reach/v8/features.py`). Segmentation reads **seven** of them:

- `BOXL`, `BOXR` -- two points on the enclosure that should never move. Used as a fixed reference (`segmenter_robust.py`).
- `SABL`, `SABR`, `SATL`, `SATR` -- four corners of the tray's scoring area. These sweep sideways when the tray advances. That sweep is the signal (`segmenter_multi.py`).
- `Pellet` -- only its likelihood, only to find where in the recording pellets exist at all (`segmenter_multi.py`).

An eighth, `Pillar`, is named in the code but only inside a test that is switched off (`tray_motion.py`, section 5.5).

**What a cut is.** A cut is the exact frame where, after the tray slides left and snaps right, the line through `SATL` and `SABL` moves past the midpoint of the slit opening (`BOXL` to `BOXR`). A tray move that does not end in that position is not a cut: trays stick and are adjusted by hand, so cut spacing is irregular, and the tray's usual resting place means nothing. A segmenter or check keyed on step changes or on regular spacing is wrong by design.

The output is a single file, `{video_id}_segments.json`, whose core content is a list of **exactly 21 frame numbers**, always sorted, always length 21. 21 is hard-coded as the expectation (`n_expected: int = 21`, `segmenter_multi.py`) and is forced by a safety net (section 5.6). Every archived output file has exactly 21. **The count is never evidence that anything worked.**

**Easy and Flat trays are not segmented.** All of the above is about pillar-tray videos. For an Easy or Flat tray video (`config.is_outcome_free_tray`), `process_single` does not run the segmenter at all: it writes a whole-video span (`write_whole_video_span` in `core/batch.py`) whose `boundaries` list is `[0]` -- a single boundary at frame 0 -- with `boundary_source: "outcome_free_tray"` and `segmenter_algorithm: "whole_video_outcome_free_tray"`. Reach detection then reads one segment running from frame 0 to the end of the video. These trays have no per-pellet outcomes, so the 21/20 segment split below does not apply to them.

### How boundaries become segments

Segmentation emits boundaries, not segments. The two direct consumers turn them into segments differently, and the difference is real:

- Reach detection (`reach/core/span_to_reaches.py`): **21 segments**. Segment *i* runs from boundary *i* up to (not including) boundary *i+1*; segment 21 runs from the last boundary to the end of the video.
- Outcome detection (`outcomes/core/batch.py`): **20 segments**. Segment *i* runs from boundary *i* to `boundary i+1 - 1`. There is nothing after boundary 21.

So the two files disagree by exactly one segment at the end: a reaches file has 21 segments and an outcomes file 20. Section 8 explains what that costs.

**Frames before boundary 1 belong to no segment in either convention.** Neither consumer creates a "segment 0", and neither treats the lead-in as segment 1.

---

## 2. Which code actually runs

There are two segmenters in the tree.

| File | Status |
|---|---|
| `core/segmenter_multi.py` -- `segment_video_multi()` | Every production path runs this. Version string `2.2.4` (`segmenter_multi.py`); 2.2.4 differs from 2.2.3 only in the duplicate-boundary dedupe (see "Zero-length segments ship", now fixed), and `pipeline_versions.json` declares 2.2.3 compatible so the corpus is not mass-staled by the bump. |
| `core/segmenter_robust.py` -- `segment_video_robust()` | Mostly a library of helper functions (signal loading, quality checks, anomaly text, and the function that writes the JSON file). Version string `2.1.3` (`segmenter_robust.py`). **It is still called in one place**: the napari boundary-review widget runs it live when it can find no precomputed segments file for the video it is opening (`segmentation/review_widget.py`). Its result is shown in the window; it reaches disk only if the reviewer saves. |

### Everything that runs a segmenter

Seven call sites, in three groups.

**Through `segmentation/core/batch.py:process_single`**, which calls `segment_video_multi(dlc_path)` then `save_segmentation(...)` (`core/batch.py`):

1. `mousereach-segment -i <dir>` -> `segmentation/cli.py:main_batch` -> `core/batch.py:process_batch` -> 
2. (removed) The old "Run Pipeline" tab's own runner, `pipeline/core.py`. The tab now runs one pass of the watcher (call site 3), so it no longer has a call site of its own.
3. The watcher, local-pipeline path -> `watcher/orchestrator.py`
4. The watcher, dependency-aware reprocess path -> `watcher/orchestrator.py`
5. (no call site of its own) A manual single-video run, the Run Pipeline tab's "Run chosen videos..." (`pipeline/run_all.py`): it drives the watcher's own handlers for the one chosen video (`watcher/run_one.py`), so it reaches segmentation through call site 3.
6. Reprocessing to current versions -> `pipeline/reprocess_to_current.py`

Before anything else, `process_single` checks the tray type: an Easy or Flat tray video (`is_outcome_free_tray`) gets the whole-video span file (`boundaries` `[0]`, see section 1) and no segmenter runs. This check comes before the human-cuts check, so a hand-set cut on such a video is not kept either.

A person's cuts can also come from the ground-truth tool: when every cut in the video's `<video>_unified_ground_truth.json` is determined, `process_single` writes them over the segmenter's file (or over an older fixer save) as a person's cuts (`review/hand_cuts.apply_ground_truth_cuts`; also when the segmenter itself fails), never in the filed tree. A person's cuts (a segments file marked `boundary_source: "human"`) survive every one of these: `process_single` keeps such a file when it finds one in its output folder, bring-current copies it from beside the filed video into its work folder first, and the stager (7) keeps it as it is and does not segment.

**Bypassing `process_single` entirely:**

7. The review-bundle stager calls `segment_video_multi` and `save_segmentation` directly (`review/staging.py`). Because it skips `process_single`, it also skips the grading of section 9 and never calls `add_validation_status`. The same function instead writes a **hand-built** segments JSON when a reviewer supplies their own boundaries (`staging.py`): that file has `segmenter_version: "manual_resegmentation"`, and no `detection` block, no `intervals`, no `sa_coverage`, no `candidates` and no `needs_human`. Nothing calls it with boundaries: the review tool's re-cut editor, its only caller, was removed (a wrong cut found in triage is escalated to re-segmentation).

One more script re-runs the segmenter without using its boundaries: a backfill script (no longer in this repository; it lived at `scripts/backfill_segmentation_candidates.py`) calls `segment_video_multi` purely to regenerate the candidate list for an old file, and deliberately leaves the stored boundaries alone.

### Who sets `validation_status`

Only three of those paths ever write `validation_status` into the file: `process_batch` (`core/batch.py`), the old Run Pipeline tab's runner (`pipeline/core.py`, removed; files it wrote still carry the key), and human review. **The watcher does not.** `orchestrator.py` imports `add_validation_status` and never calls it -- that import is the only mention of the name in the file. `reprocess_to_current.py` and `staging.py` do not set it either (and the Run Pipeline tab's "Run chosen videos..." runs the watcher's own steps). In the archive, a large share of files have no `validation_status` key at all.

### Two constants with the same name and different values

`SEGMENTER_VERSION` is `"2.2.4"` in `segmenter_multi.py` and `"2.1.3"` in `segmenter_robust.py`. Which one you get depends on where you import from:

- `from mousereach.segmentation.core.batch import SEGMENTER_VERSION` -> 2.2.4 (`core/batch.py`)
- `from mousereach.segmentation.core import SEGMENTER_VERSION` -> **2.1.3** (`core/__init__.py` re-exports the robust one)

This ambiguity matters because stamping `segmenter_robust`'s own constant into every file would make files produced by the 2.2.x segmenter claim to be 2.1.3, and the pipeline's version check would never mark a video as needing reprocessing for the 2.2 changes. So, in both places, `save_segmentation` takes the version as an argument and defaults to importing `segmenter_multi`'s constants (`segmenter_robust.py`), and the pipeline-index update writes the same value (`segmenter_robust.py`).

Two consequences were live when this was written:

- The napari review widget imports `SEGMENTER_VERSION` from `segmenter_multi` as "the current version" (importing the **robust** constant would flag every correctly stamped file OUTDATED). A separate message in the same widget, "Using old segments format. Run batch_segment.py to upgrade.", still names a file that does not exist.
- The version check reads `segmenter_version` straight out of `_segments.json` (`pipeline/manifest.py`), and the pipeline declares `segmenter: "2.2.4"` with 2.2.3 listed under `compatible_versions` (`<nas_root>/pipeline_versions.json`), so 2.2.3 files are not marked outdated. Segments files stamped `2.1.3` still read as outdated.

---

## 3. Reference quality -- the gate before anything else

`assess_reference_quality` (`segmenter_robust.py`) takes `BOXL_x` and `BOXR_x` over the whole file, blanks frames whose likelihood is below 0.5, fills them by interpolation, and takes the standard deviation of each.

| Both standard deviations | Verdict |
|---|---|
| under 5 pixels | `good` |
| under 15 pixels | `suspect` |
| otherwise | `bad` |
| either point missing from the file | `missing` |

It also returns `box_center` = the midpoint of the two medians. Every proposer measures corner positions relative to that number.

**`suspect` changes nothing.** It is written into the output file. The only branch on the verdict is `ref_quality == 'bad'` (`segmenter_multi.py`), plus one line that records anything other than `good` as a reason a person should look (`segmenter_multi.py`) -- which nothing acts on (section 7). In the archive almost every file is `good`; `suspect` and `bad` are rare.

A separate measure, `assess_sa_quality` (`segmenter_robust.py`), records for each of the four corners the fraction of frames whose likelihood exceeds 0.5. **It is recorded and never read.** Grep finds no consumer of `sa_coverage` anywhere in the tree, and nothing in the segmenter branches on it. In the worst current-segmenter archived case all four corners tracked on well under half of the frames, and nothing about that video's handling differed.

### The over-long-recording rescue (added in 2.2.3)

If the whole-file verdict is `bad`, the code does not immediately give up (`segmenter_multi.py`). A common cause of `bad` is that the operator left the camera running long past the session; the trailing junk frames have no reference tracking and wreck the standard deviation even though the session itself tracked fine. So:

1. Find the pellet-active window (section 4).
2. If that window covers less than 90% of the file, re-run the reference check on just that window.
3. If the window's verdict is not `bad`, adopt its `box_center` and quality, re-measure corner coverage on the window, and continue -- with an anomaly line reading `reference rescued on pellet-active window [lo,hi] of N frames`.

**What the rescue does not do:** it changes only the reference numbers. Candidate detection in step 5.1 still runs over the *whole* dataframe, junk frames included (`segmenter_multi.py` passes `df`, not the sub-window). Trimming the out-of-session candidates is left to the pellet-window gate, which only acts under specific conditions.

### The bailout

If the reference is still `bad` (or `BOXL`/`BOXR` are absent), the segmenter gives up entirely (`segmenter_multi.py`): it returns 21 **evenly spaced** frames at `total_frames / 22` intervals, with every boundary's method set to `fallback` and every confidence set to `0.0`. These numbers have no relationship to the tray at all.

The bailout returns before the block that fills `candidates` and `needs_human` (`segmenter_multi.py`), so **a bailed-out file carries an empty `needs_human` list and no candidate timepoints** -- the two things a person correcting it would most want.

A `reference_quality: bad` file can only come from the older segmenter, not from the current segmenter's bailout; section 9 explains why the review gate does not catch them.

---

## 4. The pellet-active window

`_pellet_active_window` (`segmenter_multi.py`) computes where in the recording pellets are present:

1. Mark each frame 1 if `Pellet_likelihood > 0.5`, else 0 (`pellet_window_lk_threshold = 0.5`).
2. Smooth with a centred 60-frame box average (`pellet_window_smooth = 60`), which at 60 fps is one second.
3. Keep frames where the smoothed value exceeds 0.3 (`pellet_window_active_frac = 0.3`), i.e. a pellet was visible in at least about 30% of the surrounding second.
4. Return `(first such frame, last such frame)`.

If there is no `Pellet_likelihood` column, or no frame passes, it returns `None` and everything that depends on it becomes a no-op.

This is used for two things only: the reference rescue above, and the pellet-window gate below. It is a "where is the session" marker, never a per-segment "this segment must contain a pellet" test.

---

## 5. How boundaries are proposed and chosen

### 5.1 Four independent proposers

`sa_proposer` (`core/proposers.py`) runs once per corner, on `SABL`, `SABR`, `SATL`, `SATR` (`segmenter_multi.py`). For one corner:

- Take the x positions. Frames whose likelihood is below 0.5 are blanked and linearly interpolated (`get_clean_signal`, `segmenter_robust.py`).
- Speed = absolute frame-to-frame change, then a 30-frame box average (`compute_velocity`, `segmenter_robust.py`; `sa_smooth_window = 30`).
- **Pass 1, centred crossings** (`proposers.py`). Keep frames where the corner sits between 5 pixels left and 10 pixels right of `box_center` (`sa_center_range = (-5, 10)`) **and** speed exceeds 0.8 (`sa_vel_threshold`). Group runs of such frames that are 25 frames or less apart into one event (`sa_min_gap = 25`). From each event pick the single frame with the best score, where score = `-(distance from 2.5 px right of centre) + 2 * speed` (`proposers.py`). One candidate per event.
- **Pass 2, endpoint rescue** (`proposers.py`). Runs only if pass 1 produced 15 or more candidates. It has two halves and **they are not symmetric**:
  - Looking *before* the first candidate happens only if that first candidate sits more than `0.7 x cadence` into the recording (`proposers.py`), where cadence is the median pass-1 interval between 500 and 5000 frames, or 1839 if there is none.
  - Looking *after* the last candidate has no such condition (`proposers.py`).

  In both halves it adds every speed peak above 1.4 (`sa_endpoint_vel_threshold`) as a candidate, provided it is more than 25 frames from an existing one. Neither half is limited to one candidate, so a noisy stretch can add several.

A fifth proposer exists, `pellet_swap_proposer` (`proposers.py`), which fires on pellet likelihood drops and position jumps. It is **off** (`pellet_enabled: bool = False`, `segmenter_multi.py`); the comment says it was too noisy in production. The code is dead but present. `get_all_sa_candidates` (`proposers.py`) has no callers anywhere.

### 5.2 The pellet-window gate (added in 2.2.2)

`_gate_candidates_to_window` (`segmenter_multi.py`), applied per corner at `segmenter_multi.py`.

**The problem it solves,** per the design comment at `segmenter_multi.py`: a stronger tracking model (Model 4.0) tracks the corners so stably that it produces plausible slow-motion candidates during pre-session setup and post-session shutdown, when no pellet is on the pillar at all. Those extra candidates push a proposer above 21, which knocks it out of the reliable path in 5.3 and into the fragile one, which can shift the whole segment numbering by one. The case the comment names is a video whose first boundary was missed by thousands of frames.

**What it does.** Drop candidates that fall outside `[window_start - 200, window_end + 200]` frames (`pellet_window_margin = 200`).

**What stops it from doing harm.** Two guards, both in `_gate_candidates_to_window`:

- It runs **only** on a corner that has **more than 21** candidates. A corner already at or below 21 is untouched, so the gate can never strip a real boundary from a clean count.
- If trimming would leave **fewer than 21**, the trim is discarded entirely and the original list is kept. That means it was not clean phantom removal.

It only excludes the dead zones at the two ends. A middle segment with no visible pellet is always kept. Each trim writes an anomaly line: `pellet_window_gate: SATL dropped 1 dead-zone candidate(s)`.

### 5.3 The two selection paths

All surviving candidates from all four corners are pooled and clustered by frame proximity: sort by frame, start a new cluster whenever the next candidate is more than 30 frames from the previous one (`merge_window = 30`; `consensus.py`). Each cluster becomes one merged candidate (`consensus.py`) with:

- a **frame**, taken from the highest-confidence `SABL` or `SATL` candidate in the cluster; if the cluster contains neither, the highest-confidence candidate of any corner (`consensus.py`).
- a **consensus score** = the average of the cluster's individual confidences, multiplied by 1.5 (four distinct corners), 1.3 (three), 1.1 (two) or 0.9 (one), capped at 1.0.

Then (`segmenter_multi.py`):

**Path A -- SABL-primary** (`segmenter_multi.py`). Taken when `SABL` produced *exactly* 21 candidates. For each of the 21 SABL frames, find the nearest merged cluster; if it is less than 30 frames away, use the cluster's frame, otherwise keep the raw SABL frame. Records `SABL-primary mode: 21 SABL candidates`.

**Path B -- consensus** (`segmenter_multi.py`). Everything else. `select_boundaries` (`consensus.py`) runs a chain of repair steps in order:

- No merged candidates at all: lay an even grid and record `No candidates found - using evenly spaced fallback` (`consensus.py`).
- More than 23: keep only the densest plausible time window (`consensus.py`).
- Still more than 21: drop the lowest-ranked, by fewest agreeing corners then lowest consensus score (`consensus.py`).
- Between 17 and 20: project past the last boundary, or before the first, or interpolate into the widest internal gaps (`consensus.py`).
- Further off than that: abandon the candidates and lay a uniform grid from the first candidate at the median interval, snapping to a candidate only if one sits within 20% of an interval (`consensus.py`). **This last branch skips the repair step of 5.4 entirely.**

Records `Consensus mode: SABL=N != 21`. The SABL counts that put a file on path B are most often 22, 20 or 23, with a tail of much higher counts and the occasional very low one.

Both branches assign a local variable `selected` (`segmenter_multi.py`) which is never read again.

### 5.4 Phantom removal and endpoint projection

`_validate_and_correct` (`consensus.py`) is reached only from path B, and only from its middle branches (`consensus.py`). A near-identical copy, `_validate_and_correct_boundaries` (`segmenter_robust.py`), lives on the robust path and nothing the production pipeline runs reaches it.

- **Phantom removal** (`consensus.py`). Look for a pair of adjacent gaps that are each shorter than 0.95 x the median gap, whose *sum* is within 15% of the median, and where the gaps immediately before and after are each within 15% of the median. That signature means the detector wedged a spurious boundary inside one real tray advance. Drop the boundary between them, and repeat.
- **Endpoint projection** (`consensus.py`). While there are fewer than 21 boundaries and there is a gap at the start or end larger than 0.9 x the median, insert a boundary one median interval before the first (or after the last). Capped at 4 insertions.

The endpoint loop tests `len(frames) < 21` as a literal (`consensus.py`) rather than the configured `n_expected`. Today those are the same number, so it has no effect; it would silently break if `n_expected` were ever changed.

### 5.5 The tray-motion gate (added in 2.2.1)

`core/tray_motion.py`, applied at `segmenter_multi.py`. It asks, per boundary: does the pose data actually show a tray cycle here?

The module documents two tests. **Only one of them runs.**

- **Test 1, corner excursion (live)** (`tray_motion.py`). In the 50 frames each side of the boundary (`tray_motion_window = 50`), take each corner's x range (largest minus smallest). If any corner spans at least 30 pixels (`tray_motion_excursion_threshold = 30.0`), pass. The rationale in the module docstring is that a real cycle sweeps the tray a long way, while an operator nudging the apparatus only shifts it 5-15 pixels.
- **Test 2, pillar likelihood drop (dead)** (`tray_motion.py`). The idea was that a fresh pellet lands on the pillar after each cycle and hides the pillar tip, so pillar likelihood should fall sharply across a real boundary. It is **hard-disabled** by a module-level constant, `PILLAR_LK_TEST_ENABLED = False` (`tray_motion.py`). The comment above it says why: smoke-testing on a test corpus showed it rejecting real boundaries on many videos, because plenty of segments have stable pillar likelihood across a boundary. The comment is explicit that the earlier assumption that pillar likelihood always drops is not borne out by the data.

Consequences worth knowing:

- The configuration field `tray_motion_pillar_lk_drop_threshold` (`segmenter_multi.py`) is threaded through three function calls and **has no effect on anything**. `PILLAR_LK_TEST_ENABLED` is a module constant with no configuration hook, so the test cannot be turned back on without editing the file.
- The comment at `tray_motion.py` says the disabled test is "still computed and logged as a diagnostic". It is not. The whole block is inside `if PILLAR_LK_TEST_ENABLED and ...` (`tray_motion.py`), so nothing is computed and nothing is logged.
- The excursion test reads `df[f"{bp}_x"]` **raw** (`tray_motion.py`) -- it is the only position read in this subsystem that skips the likelihood filter. Positions from badly-tracked frames jump around wildly and count toward the 30-pixel span, so a boundary sitting in a poorly-tracked stretch can pass this gate on tracking noise alone.

**What happens on rejection** (`replace_invalid_boundaries`, `tray_motion.py`): the boundary is thrown away and replaced by a projection -- the nearest earlier surviving boundary plus *n* median intervals, or, if there is no earlier survivor, the nearest later one minus *n* intervals. The median is taken over the surviving boundaries only. If nothing survives anywhere, the original frame is kept. The result is clamped to the video and re-sorted. **Re-sorting means a projection that lands past its neighbour silently renumbers every segment after it.** Each rejection writes `tray_motion_gate_rejected b{index}@{original}: {reason}`. Most affected archived files have one rejection; the worst single file (called `20250101_CNT0101_P1` in this document) has 10.

### 5.6 The safety net

Before the tray-motion gate (`segmenter_multi.py`):

- More than 21 boundaries: truncate to the first 21 by frame order, not by quality, and record `safety_net: discarded N boundary(ies) beyond 21`.
- Fewer than 21: repeatedly append `last + median interval` (or `last + 1839` if there are fewer than two boundaries) until there are 21, clamped to the last frame, and record `safety_net: invented N boundary(ies) at the median cadence ... these mark no observed tray movement`.

There are three `safety_net:` lines. Besides the two above, the duplicate-boundary repair of segmenter 2.2.4 and later (run after the tray-motion gate, see "Zero-length segments ship" in section 9) writes `safety_net: removed N duplicate boundary(ies) ...`.

---

## 6. What "confidence" means, and what it does not

Two numbers in the output are called confidence.

**Per-boundary confidence** (`detection.confidences`). Set at `segmenter_multi.py`: find the merged cluster nearest the final boundary; if it is within 30 frames, the confidence is that cluster's **consensus score** and the "method" is the sorted list of corners in the cluster joined with `+` (for example `SABL+SABR+SATL+SATR`). Otherwise the method is `interpolated` and the confidence is `0.0`. If there were no merged candidates at all, the method is `fallback` and the confidence is `0.0`.

The consensus score is built from (a) how close to `box_center + 2.5 px` the corner was, (b) how fast it was moving, scaled so any speed at or above 2.5 scores full marks, and (c) how many corners agreed (`proposers.py`, `consensus.py`). **It is not a probability that the frame is correct.** Nothing in it compares the boundary to anything external.

It also has almost no range. **Most boundaries have a per-boundary confidence of exactly 1.0**, because the 1.5x four-corner multiplier saturates the cap.

**Overall confidence** (`overall_confidence`) is the plain mean of the per-boundary confidences (`segmenter_robust.py`). It is bunched just below 1.0, with only rare files far lower. It is not a usable ranking signal. It is, however, the only segmentation number the pipeline's review gate reads (section 9).

The order is: selection -> safety net -> tray-motion gate -> duplicate-boundary repair (2.2.4) -> anomaly detection -> per-boundary confidences. Note that the tray-motion gate runs *after* the boundary is chosen but *before* confidences are assigned, and a projected replacement frame (from the gate or from the duplicate repair) is looked up against the merged clusters like any other -- so a boundary the gate rejected and replaced can still end up labelled with four-corner agreement and a confidence of 1.0.

---

## 7. "Found or forced" -- the `needs_human` verdict, which nothing acts on

Because the safety net guarantees 21 boundaries, a forced answer and a measured one look identical downstream. The segmenter now says which it was. At `segmenter_multi.py` it builds a list of plain-English reasons, `needs_human`, from four sources plus the interval structure (and, since 2.2.4, a fifth: see item 6):

1. Boundaries invented by the safety net.
2. Boundaries discarded by the safety net.
3. Boundaries whose method is `interpolated` or `fallback`.
4. `reference_quality` other than `good`.
5. Any segment at least 1.6x the median length ("what a missed tray advance looks like"), any segment at most half the median ("what an extra cut looks like"), or a first-half/second-half median cadence ratio of 1.35 or more.
6. (2.2.4) Duplicate boundaries removed, whose replacements were projected rather than detected ("N boundary(ies) were duplicates and their replacements were projected rather than detected").

It also saves every merged candidate it considered, chosen or not, as `candidates` -- frame, which corners voted, the consensus score, and whether it became a boundary (`segmenter_multi.py`). Both fields go into the JSON at `segmenter_robust.py`.

**Nothing routes on `needs_human`.** It was wired into the review gate for a day and removed. The comment that replaced it (`watcher/review_gate.py`) records why: the rule fired on a sizeable share of ordinary videos with no evidence they were the right ones, and of the few videos a person had actually judged mis-segmented it caught only some -- the others had textbook segmentation output because they were *offset* rather than malformed, which no measurement taken inside a single video can see. `TriageStatus.seg_needs_human` is still declared (`review/triage_status.py`) and still filled from the file, and **nothing reads it**; `TriageStatus.clean` explicitly excludes it.

The parts derivable from a written file (reasons 3, 4 and 5) can be recomputed; the invented and discarded counts are not recorded anywhere. The commonest reason is a short segment, then a long segment.

The one thing that reads it and changes behaviour is the correction tool, `mousereach-fix-segmentation` (`review/fix_segmentation_widget.py`). It walks the re-segmentation queue and lists every pillar bundle that cannot leave until a person sets or confirms its cuts and whose cuts nobody has set since it arrived (`_needs_reseg` -> `review/resegmented.needs_recut`, whatever sent the video there; `needs_human` no longer decides it), sorts what remains so videos with the most unused candidates come first and videos with none come last, shows the reason to the reviewer (one short line, the full reason behind the **?** help), lets a person add the cuts of a video that has none (the **Add** button, or *Add a cut at the current frame*), and on save writes the new boundary list, copies `needs_human` into `needs_human_resolved`, and empties `needs_human`. Since nothing puts videos into that queue *because of* `needs_human`, the tool only sees videos that landed there for some other reason, and only some of the bundles in the re-segmentation queue carry a non-empty `needs_human`.

A backfill script (no longer in this repository) added `candidates` and `needs_human` to already-segmented files without moving any boundary. It has one defect: it reads the boundary methods from `seg.get("boundary_methods")`, a key that exists in no segments file -- the real path is `seg["detection"]["methods"]` -- so reason 3 can never fire in a backfilled file. It was run on files in the processing folder.

No file under `Analyzed/` has `needs_human` or `candidates`.

---

## 8. What depends on a segment being right

This is why boundary accuracy matters, stated concretely.

**Segment membership.** Reach detection finds reach spans across the whole video and then assigns each to a segment by which `[seg_start, seg_end)` window contains its **start** frame (`span_to_reaches.py`). Move a boundary and reaches cross from one segment to the next. A reach that STARTS before the first cut belongs to no pellet: it is written into the reaches file's own top-level list `reaches_before_first_cut` (its id, frames and apex; no reach number, no segment) and into no segment, and no segment is flagged for it. Every reader that maps reaches to pellets -- outcome detection's input, reach assignment, the ground-truth layering, kinematics and the exports -- also takes such a reach out of segment 1 when it reads an older file (`reach/core/before_first_cut.py`).

**Everything numbered within a segment.** `reach_num` is assigned by position within the segment's own sorted span list (`span_to_reaches.py`). The kinematics extractor derives `is_first_reach`, `is_last_reach` and `n_reaches_in_segment` from that same list (`kinematics/core/feature_extractor.py`). One reach moved across a boundary changes all four values, on both sides of the boundary.

**Pellet number.** The causal-review tool sets `pellet_num = seg_num` outright, with the comment "In the segmenter's numbering, segment N == pellet N" (`review/causal_review_widget.py`). So a segmentation that misses one tray advance renumbers every pellet after it, and the pellet a person scored as number 7 on the bench is compared against footage of pellet 8. That is the failure the correction tool exists for (`review/fix_segmentation_widget.py`).

**The pixel-to-millimetre scale.** `compute_segment_geometry` (`reach/core/geometry.py`) measures the tray corners over the middle of each segment window and derives the pillar position and `ruler_pixels` from them. Boundaries in the wrong place put tray-in-motion frames inside that window, which shifts the corner medians and therefore the scale that every distance in that segment is expressed in.

**Reaches silently dropped at the end of every video.** The kinematics extractor pairs reach segments with outcome segments by `segment_num` (`feature_extractor.pair_segments_by_number`). The reaches file has 21 segments and the outcomes file has 20, and a reach segment numbered after every outcome segment is left out, so the last reach segment is never processed. Such reaches are detected and written to `_reaches.json` but are absent from `_features.json` and from the database. (`span_to_reaches.py`'s SEGMENT CONVENTION note says the feature extractor pairs reach and outcome segments by `segment_num` and holds a video whose reach segments skip a pellet the outcomes file has.)

**Human corrections do not renumber cleanly.** The napari boundary reviewer compares old and new lists with `zip(original_boundaries, self.boundaries)` (`segmentation/review_widget.py`); if the reviewer changed the number of boundaries, the extra entries are silently missing from the change log. The correction tool imposes no count at all -- it accepts any list of two or more (`fix_segmentation_widget.py`) -- so after a human fix a video can have any number of segments, and the 21/20 split above no longer holds.

---

## 9. What a failure looks like

### The one failure the pipeline recognises

`review/triage_status.py` defines `segmentation_failed` as: a missing or empty file, **or** `overall_confidence <= 0`, **or** any anomaly line containing the text "reference quality" (case-insensitive). `watcher/review_gate.py` sends such a video to deep human review.

Those conditions describe the multi-proposer segmenter's total bailout (section 3), which sets every confidence to 0.0 and writes `Bad reference quality: bad`. Every partial failure -- ten rejected boundaries, consensus mode with only 11 SABL candidates, a zero-length segment, a video whose intervals say a tray advance was missed -- is invisible to this gate.

**One partial failure is now acted on: a triaged segment too short to be a pellet presentation.** A segment of fewer than 5 frames (`causal_review_io.MIN_REAL_SEGMENT_FRAMES`: two cuts almost on top of each other) on cuts no person made cannot be answered in triage -- the review tool refuses any answer there, and the review matching drops one. So when such a segment is among a video's triaged questions, the gate sends the video to re-segmentation with the reason "segmentation: segment(s) N (frames a-b, k frame(s)) too short to be a pellet presentation", and the return scan moves any such bundle already sitting in triage (`TriageStatus.too_short`, `triage_status.short_segment_reason`). A person's re-segmentation clear that kept those cuts stops it holding the video. ("Kept" means confirmed: a clear releases a video from re-segmentation only once a person has saved its cuts in the segmentation fixer after it arrived there -- see PIPELINE_AS_BUILT.md. Ground truth is not proof of re-segmentation: boundaries verified in ground truth are never copied into the segments file, so they neither release the video nor count as new cuts.) Short segments that are not triaged are still not acted on.

**A person's word that the cuts number a pellet wrongly is acted on too.** When a review record says a segment is really another pellet (`true_segment_num` with `segmentation_wrong`) and the current cuts, matched by frames, still number that stretch otherwise, the gate sends the video to re-segmentation with the reason "segmentation: a reviewer said segment(s) N show a different pellet ..." (`review_gate.mislabel_on_current_cuts`, the hand-score check's rule `hand_scores.unresolved_mislabels`). This holds on every run, re-runs of filed videos included; a person's re-cut saved after the record settles it.

**The test does not catch the older segmenter's bailouts.** Files with `reference_quality: bad` come from segmenter 2.1.0, and their anomaly text is `Primary method unavailable: ref_quality=bad, sabl=True` -- which does not contain the string "reference quality". Their `overall_confidence` is 0.3 or 0.5, above zero. So none of them trips either half of the test. Some of them additionally carry `validation_status: auto_approved`: a segmentation that never looked at the tray, marked as needing no review.

### Uniform slicing scores well on the grading rule

`core/batch.py` grades a video on two things: are there 21 boundaries, and is the interval coefficient of variation (standard deviation divided by mean) below 0.3? Both reward evenness. Uniform slicing produces perfectly even intervals, and so does every interpolated or projected boundary.

For example, a video with ten of its 21 boundaries `interpolated` and a mean confidence of 0.51 can have an interval coefficient of variation near 0.001 -- far below the threshold, and lower than a well-segmented video's, precisely because half its boundaries were laid on an even grid. `process_single` would call it `good`. A file from the current segmenter normally comes in under 0.3.

The `failed` branch at `core/batch.py` is unreachable: it fires only when the boundary count is not 21, and the safety net guarantees it is. The only way `process_single` returns `failed` is through its exception handler.

### Zero-length segments ship

**FIXED in 2.2.4:** `_dedupe_boundaries` (`segmenter_multi.py`, run
after the tray-motion gate so every producer below is covered) removes duplicate
boundary values and re-inserts replacements at the median cadence inside the
largest gap -- which is where the missed tray advance actually is, since a miss
leaves a double-length segment. The repair is recorded in `anomalies`
(`safety_net: removed N duplicate boundary(ies) ...`) and routes to
`needs_human`. Already-archived videos with degenerate segments are re-run
individually rather than staling the corpus. The paragraphs
below describe the 2.2.3-and-earlier behaviour that produced them.

**Some files the 2.2.3 segmenter produced contain two identical adjacent boundary frames**, i.e. a segment of length zero. Nothing rejects them. Most of them have an interval coefficient of variation comfortably under the 0.3 threshold.

Two causes are visible in the anomaly lines:

- Most come from path A: it maps each of the 21 SABL frames onto its nearest merged cluster within 30 frames, and two SABL candidates a few dozen frames apart can map to the **same** cluster and collapse. Most of these duplicate near the first boundary. **None of them is otherwise clean** -- every one carries a `Very short interval ...: 0 frames` line, most also carry `Interval drift detected`, and some carry a pellet-window-gate line or `Very long interval` and `Possible stuck tray`.
- The rest come from a tray-motion-gate projection landing exactly on an existing boundary.

### Exceptions are swallowed

- `core/batch.py` catches everything from segmentation and returns `status: 'failed'` with the message. No file is written.
- `save_segmentation`'s pipeline-index update is wrapped in a bare `except Exception: pass` (`segmenter_robust.py`), as is `process_batch`'s (`core/batch.py`). In `process_batch` that second handler also hides a real bug: on a failed video the result dict has no `output_file` key, so `core/batch.py` raises `KeyError` and it is silently discarded.
- The two index updates disagree about what `seg_confidence` means. `save_segmentation` writes `overall_confidence` (`segmenter_robust.py`); `process_batch` then overwrites the same key with the interval coefficient of variation (`core/batch.py`).

### The severity classifier is largely dead, and miscounts what is left

`classify_anomaly_severity` (`segmenter_robust.py`) turns anomaly text into CRITICAL / WARNING / INFO. It checks text patterns first, then three context conditions, then more text patterns, then defaults to INFO.

- Of the three CRITICAL text patterns, `"Primary method unavailable"` and `"fallback motion detection"` belong to the dead robust segmenter and the current one never emits them. **`"No candidates found"` is reachable** -- the live consensus path emits `No candidates found - using evenly spaced fallback` (`consensus.py`) -- though in the archive it has fired only on files from the older segmenter.
- The INFO pattern `"lower velocity threshold"` likewise belongs to the dead segmenter.
- The multi-proposer segmenter's bailout writes `Bad reference quality: bad`, which matches no text pattern. It does **not** fall through to INFO: the bailout sets every confidence to 0.0, so `mean_confidence < 0.50` (`segmenter_robust.py`) fires and the line is CRITICAL.

The three context checks are: fewer than 19 boundaries (impossible by construction), 5 or more interpolated boundaries, or mean confidence below 0.50. Because they run for *every* anomaly line, a file that trips one has *all* of its anomalies stamped CRITICAL. `20250101_CNT0101_P1` reports `critical: 11` -- eleven anomaly lines, all stamped by the one condition `Too many boundaries interpolated`, of which ten are tray-motion rejections and one is the consensus-mode line. It is the only file in the current-segmenter archive with any critical count at all. **`anomaly_summary.critical` counts anomaly lines, not distinct problems.**

Finally, `save_segmentation` decides the pipeline index's `seg_validation` value as `"needs_review" if warning > 0 else "auto_review"` (`segmenter_robust.py`) -- **the critical count is not consulted.** `20250101_CNT0101_P1` has 11 criticals and 0 warnings, so the index records it as `auto_review`.

### A stricter grader exists and never runs automatically

`segmentation/core/triage.py` grades far harder than `core/batch.py` does: it fails a video on any critical anomaly or on fewer than 10 primary candidates. It is reachable only from `mousereach-triage` (`segmentation/cli.py`). No automated path calls it. Its `triage_reason` field appears on the older archived files and on none of the newer ones.

### Tests

`segmentation/core/test_tray_motion.py` is a real pytest suite over the tray-motion gate (`validate_tray_motion`, `replace_invalid_boundaries`, `apply_tray_motion_gate`). Nothing tests `segment_video_multi`, the proposers, the consensus merge, the safety net, or `save_segmentation`.

---

## 10. The output file, field by field

Written by `save_segmentation` (`segmenter_robust.py`). Everything below is at the top level of `{video_id}_segments.json` unless noted.

An Easy or Flat tray video's file is different and much smaller: it is written by `write_whole_video_span` (`core/batch.py`), not `save_segmentation`, and holds only `segmenter_version`, `segmenter_algorithm` (`"whole_video_outcome_free_tray"`), `boundary_source` (`"outcome_free_tray"`), `segmented_at`, `video_name`, `total_frames`, `fps`, `boundaries` (`[0]`), `needs_human` (`[]`), `candidates` (`[]`) and a `note`. It has no `detection`, `intervals`, `anomalies` or `overall_confidence`. All numbers are converted from numpy to plain JSON types first.

| Field | What it is |
|---|---|
| `segmenter_version` | Version of the segmenter that ran; defaults to `segmenter_multi`'s `"2.2.4"`. Files written by earlier versions say 2.2.3, 2.1.3 or 2.1.0. |
| `needs_human` | Plain-English reasons a person should check the cuts. Section 7. Files written before this key existed lack it. Nothing routes on it. |
| `candidates` | Every merged candidate the segmenter considered, chosen or not. Section 7. Files written before this key existed lack it. |
| `segmenter_algorithm` | Same source: `"multi_proposer_sabl_primary_v1+tray_motion_gate+pellet_window_gate"`. **Files still say `"sabl_centered_crossing_v2"`**, the old value, so no file on disk records the real algorithm string. |
| `segmented_at` | ISO timestamp of the run. **No file on disk has it yet** -- not in `Analyzed/`, not in either `Processing/` tree. Before it, "which segmenter made this" had to be guessed from the file's modification date. |
| `video_name` | The DLC file's stem, so it includes the tracking-model suffix, e.g. `20250101_CNT0101_P1DLC_resnet101_<project><date>shuffle3_100000`. Not the video id. Human review overwrites it with the plain id, so the field's meaning depends on whether a human touched the file. |
| `total_frames` | Number of rows in the pose file. |
| `fps` | **Always 60.0. It is never measured.** It is the default argument of `segment_video_multi` (`segmenter_multi.py`) and no caller passes one -- not `core/batch.py`, not `staging.py`, not the backfill script. Every archived file says 60.0. |
| `boundaries` | The 21 frame numbers, sorted. This is the only field the rest of the pipeline depends on. |
| `reference_quality` | `good` / `suspect` / `bad` / `missing`, from section 3. After a rescue this is the *rescued window's* verdict, not the whole file's. Read by nothing except the backfill script. |
| `sa_coverage` | Per-corner fraction (0-1) of frames whose tracking likelihood exceeded 0.5. **No code reads it.** After a rescue, measured on the rescued window. |
| `detection.n_primary` | Number of `SABL` candidates after gating. Anything other than 21 means path B was taken. **0 means the bailout.** Read only by `core/triage.py`, which no automated path runs. |
| `detection.n_fallback` | **Misleading name.** It is the count of candidates from the other three corners (`SABR + SATL + SATR`), computed as total minus SABL (`segmenter_multi.py`). Nothing "fell back". |
| `detection.methods` | Per boundary, either the `+`-joined names of the corners that agreed (e.g. `SABL+SABR+SATL+SATR`) or the literal `interpolated` or `fallback`. Most boundaries are four-corner, three- and two-corner clusters with `SABL` are next, `interpolated` is rare, `fallback` is not produced, and **a cluster can have neither `SABL` nor `SATL`** -- meaning the frame came from `SABR` or `SATR`, contrary to `consensus.py`. |
| `detection.confidences` | Per boundary, the consensus score. See section 6: the large majority are exactly 1.0. |
| `intervals.mean_frames`, `.std_frames`, `.cv` | Mean, standard deviation and coefficient of variation of the 20 gaps between boundaries. `cv` is the number `core/batch.py` grades on. |
| `intervals.mean_seconds` | `mean_frames / fps`, and `fps` is always 60. |
| `anomalies` | Free-text lines accumulated through the run. This is the honest record of what happened -- the mode taken, gate trims and rejections, phantom removals, projections, safety-net actions and interval complaints. Three of these strings contain a Unicode right-arrow (`segmenter_robust.py`), which violates the project's ASCII-only rule and raises `UnicodeEncodeError` if the line is printed to a Windows console. That is not hypothetical; it has happened in practice. |
| `anomaly_details` | Each anomaly with a `severity`, an `explanation`, and `boundaries_affected`. See section 9. |
| `anomaly_summary` | Counts of `critical` / `warning` / `info`. Counts anomaly *lines*, not distinct problems. |
| `boundary_flags` | Meant to mark which boundaries need a human look. **Empty (`{}`) in current-segmenter output.** It can only be populated from `boundaries_affected`, which is non-empty for exactly three classifications: `"lower velocity threshold"` (dead segmenter), `"Late-start"`, and `"Estimated B1"`. The current segmenter can emit `Estimated B1` (`consensus.py`) but it is rare. In the older files where it is non-empty, the only key ever used is `"1"`. Any metric that counts this field as segmentation triage is therefore structurally zero for current files. |
| `overall_confidence` | Mean of `detection.confidences`. Read by the review gate as the failure test (`<= 0`). |
| `segmenter_recut_at`, `segmenter_recut_replaced` | `save_segmentation`, from `causal_review_io.segmenter_recut_record` | Written only when these cuts REPLACED a segments file with different cuts: when, and the replaced cut frames (the time alone when the earlier file could not be read). The same cuts again carry the earlier file's record over unchanged; a first segmentation writes neither. The review readers treat it as a re-cut, exactly like a person's (`corrected_at` / `algo_boundaries`): earlier answers on pellets whose frames moved are void and dropped (asked only if the re-run algorithms flag the pellet). Never `boundary_source: "human"`. See REVIEW_TOOLS.md, "The segmenter's re-cut is a re-cut too". |

### Fields added afterwards, not by the segmenter

- `validation_status` (`auto_approved` / `needs_review` / `validated`) and `validation_timestamp` are added by `add_validation_status` (`core/batch.py`), called only from `process_batch`. Section 2 lists the paths that never set them.
- Human review in the napari boundary tool (`segmentation/review_widget.py`, `_save_validated`) saves through `review/hand_cuts.py`, the same code the Segmentation Fixer uses: `boundaries` become a person's cuts (`boundary_source: "human"`, `corrected_at`, `corrected_by`, `algo_boundaries` = the cuts replaced; `needs_human` moves to `needs_human_resolved`), the old file and the reaches, outcomes, reach-assignment and kinematics files of the old cuts are archived and removed, and the file is replaced in one step. It also adds `n_boundaries`, `boundary_corrections` (per boundary: was it moved, from what frame, by whom, when), `validation_status: "validated"`, and `validation_record` (an audit trail with the original boundary list and the deltas), and rewrites `video_name` to the plain video id. **It does not recompute `intervals`, `detection`, `anomalies` or `overall_confidence`** -- those still describe the algorithm's original answer. Before this change it wrote the boundaries in place without the person's mark, so a later segmentation run replaced them. It refuses (writes nothing) for a filed, publication-locked or triage-queue video.
- The correction tool (`review/fix_segmentation_widget.py`) overwrites `boundaries` and adds `algo_boundaries`, `boundary_source: "human"`, `corrected_by`, `corrected_at`, `needs_human_resolved`, and an emptied `needs_human`. It archives the original first and refuses to save if it cannot. It does not recompute `intervals`, `detection`, `anomalies`, `overall_confidence` or `n_boundaries` either, and it does not re-run reach or outcome detection -- those files still describe the old cuts until the video goes back through the pipeline. It saves only 21 boundaries, unless the person recorded a filming problem that says which pellets were filmed: then it adds `filming_problem`, and a one-frame placeholder segment keeps the place of each pellet that was not filmed, so segment N stays pellet N (`review/filming_problem.py`).
- A person may also CONFIRM cuts as they stand: a `cuts_confirmed` record (`{"by", "at", "note"}`) added by hand to `<video>_segments.json`. Cuts a person made or confirmed are never questioned by an automated length, spacing or count check (`causal_review_io.cuts_taken_as_made`; the too-short rule of section 9, `segmentation_failed`, the quality check's boundary count, and `core/triage.py`'s classifiers). See PIPELINE_AS_BUILT.md, "A person's cuts are never questioned by length".
- `candidates_backfilled_at` and `candidates_backfill_note` are added by the backfill script (no longer in this repository).
- `triage_reason` appears in files written by the older `core/triage.py`.
- `segmenter_version_provenance` appears in the files whose version stamps were corrected.
- **`_seg_validation.json` has no writer.** A dozen modules glob for `{video_id}_seg_validation.json` as a higher-priority alternative to `_segments.json`, and `advance_videos` (`core/advance.py`) does nothing unless it finds one. Nothing in the tree creates that file.

---

## 11. Configuration

**There is no configuration.** Every tunable lives in the `MultiProposerConfig` dataclass (`segmenter_multi.py`), and the class is never instantiated with non-default arguments anywhere in the tree. `segment_video_multi` accepts a `config` argument; no caller passes one. The same is true of `fps`. Changing any of these requires editing the source.

| Setting | Value | Effect |
|---|---|---|
| `sa_vel_threshold` | 0.8 | Minimum smoothed corner speed for a pass-1 candidate. |
| `sa_center_range` | (-5, 10) | How far from the reference centre a corner may sit and still count. Pixels. |
| `sa_center_target` | 2.5 | The position the scoring function prefers, in pixels right of centre. |
| `sa_min_gap` | 25 | Frames. Candidates this close or closer merge into one event. |
| `sa_smooth_window` | 30 | Frames in the speed-smoothing average. |
| `sa_endpoint_vel_threshold` | 1.4 | Speed needed for a pass-2 endpoint-rescue candidate. |
| `pellet_enabled` | `False` | Keeps the pellet proposer off. |
| `merge_window` | 30 | Frames. Cluster width, and the tolerance used when snapping SABL frames to clusters and when labelling method and confidence. |
| `expected_interval` | 1839.0 | Frames between tray advances, about 30.6 s at 60 fps. Used as a fallback whenever a measured median is unavailable or implausible. |
| `n_expected` | 21 | Number of boundaries forced. Not honoured by the endpoint-projection loop, which hard-codes 21 (`consensus.py`). |
| `tray_motion_gate_enabled` | `True` | Section 5.5. |
| `tray_motion_window` | 50 | Frames each side of a boundary in which corner excursion is measured. |
| `tray_motion_excursion_threshold` | 30.0 | Pixels. The only live test in the gate. |
| `tray_motion_pillar_lk_drop_threshold` | 0.3 | **No effect.** The test it belongs to is disabled by a module constant with no configuration hook. |
| `pellet_window_gate_enabled` | `True` | Section 5.2, and the reference rescue in section 3. |
| `pellet_window_lk_threshold` | 0.5 | Pellet likelihood above which a frame counts as "pellet visible". |
| `pellet_window_smooth` | 60 | Frames in the presence-smoothing average. |
| `pellet_window_active_frac` | 0.3 | Smoothed presence above which a frame is inside the active window. |
| `pellet_window_margin` | 200 | Frames of slack each side of the active window before a candidate is called a dead-zone phantom. |

Thresholds outside the dataclass: `detect_anomalies` (`segmenter_robust.py`) hard-codes `expected = 1839` for its stuck-tray and drift checks, independent of `fps` and of the configured interval; the likelihood cut of 0.5 is a default argument of `get_clean_signal` (`segmenter_robust.py`) and a literal in `assess_sa_quality`; `SAME_BOUNDARY_FRAMES = 30` sits in the correction tool (`fix_segmentation_widget.py`).

---

## 12. Declared and does nothing

The most useful list in this document.

- `sa_coverage` in the output file -- computed, written, read by nobody.
- `needs_human` -- computed, written, and deliberately not acted on (`review_gate.py`). `TriageStatus.seg_needs_human` is filled (`triage_status.py`) and never read.
- `boundary_flags` -- empty in every current-segmenter file.
- `tray_motion_pillar_lk_drop_threshold` -- passed through three calls, gated behind a constant that is `False`.
- `reference_quality: "suspect"` -- written, never branched on inside the segmenter.
- `detection.n_primary` and `detection.n_fallback` -- read only by `core/triage.py`, which nothing runs automatically.
- The `failed` status branch in `process_single` (`core/batch.py`) -- unreachable, because the safety net guarantees 21 boundaries.
- Local variables `selected` (`segmenter_multi.py`) and `n_unused` -- computed, never read.
- `get_all_sa_candidates` (`proposers.py`) -- no callers.
- `pellet_swap_proposer` (`proposers.py`) -- reachable only if `pellet_enabled` is flipped in source.
- `_validate_and_correct_boundaries` (`segmenter_robust.py`) -- superseded by the copy in `consensus.py`; the production pipeline never reaches it.
- `mousereach-advance` **cannot run**: `segmentation/cli.py` calls `advance_videos(args.input, require_validation=not args.force)`, and `advance_videos` (`core/advance.py`) takes `(source_dir, dest_dir, verbose)` with no such keyword and no `**kwargs`. The command raises `TypeError` immediately. Even if it ran it would find nothing, because it globs for `_seg_validation.json`, which nothing writes.
- The hand bundle move behind `mousereach-triage` and `mousereach-advance` (`move_file_bundle` in `core/triage.py` and `core/advance.py`) is all or nothing (`core/triage.py`, `move_bundle_all_or_nothing`): if any of a video's file names is already taken at the destination, nothing of that video moves and it prints "NOT moved" with the names; the other files do not move, which would split the video between two folders. A move that fails part-way puts back what it had moved.
- The backfill script's "interpolated or fell back" reason -- it reads a key, `boundary_methods`, that no segments file has (`backfill_segmentation_candidates.py`).

---

## 13. Documentation in this subsystem that is wrong

Do not trust these.

- `segmenter_robust.py`'s module docstring (lines 1-89) describes an algorithm with a 5-frame median filter, a velocity threshold of 0.03, a minimum interval of 300 frames and a maximum of 1200. **None of those numbers appear in any code**, and the function it describes is not what the pipeline runs. Its "OUTPUT FORMAT" section lists a `validation_status` field that `save_segmentation` does not write, and gives the reference-quality values as `"good" / "acceptable" / "poor"`; the code emits `good` / `suspect` / `bad` / `missing`.
- `core/__init__.py`'s docstring (lines 50-67) gives an output schema containing `boundary_confidence` and `diagnostics`, neither of which anything writes. (`n_boundaries` in the same block is real, but appears only after a human saves in the napari boundary tool -- and no archived file has it.) It states an auto-approval rule of `overall_confidence >= 0.85`; the real rule is 21 boundaries and interval coefficient of variation below 0.3 (`core/batch.py`). It says segments are "~1800 frames at 30fps" while the code assumes 60 (about 1840 frames at 60 frames per second).
- `segmenter_multi.py`'s own module docstring (lines 1-23) still calls itself v2.2.0 and says segmenter_robust "is unchanged". Both the version constant and that file have moved since.
- `tray_motion.py` claims the disabled pillar test is still computed and logged. It is not.
- `consensus.py` says `SABR` and `SATR` "never set the frame". They do, in a few boundaries, when a cluster contains neither `SABL` nor `SATL`.
- `core/batch.py`'s module docstring lists `"auto_approved" / "needs_review" / "validated"` as the statuses, without noting that most calling paths never set one.
- `segmentation/cli.py` document an auto-approval rule based on a 0.85 confidence threshold and a `Failed/` folder. Neither exists in the code the CLI calls.
- `segmentation/review_widget.py` tells the user to re-run `batch_segment.py`. There is no such file. (the separate "Using old segments format. Run batch_segment.py to upgrade." message in the same widget still names the missing file.)

---

## the review widget compares against the right version

The napari boundary-review widget compares each file's version with the constant of the segmenter that runs (importing segmenter_robust's stale constant would flag every correctly stamped file OUTDATED against a version older than itself), and its warning names the real command.

## filed is final

A new version of this algorithm is used only for videos that are not filed yet. A filed video's
result from this step is final: the version scan never marks a filed video to run this step again,
and a filed video's kinematics-only re-run never recomputes it (if the filed output is missing, that
re-run is given up and the filed results stand). To see how a new version would do on filed videos,
use the evaluation tools (or bring-current without finalize); they write outside Analyzed and never
replace a filed file. See docs/PIPELINE_AS_BUILT.md, "filed is final".

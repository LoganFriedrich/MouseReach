# Outcome detection: what happened to each pellet

Describes: `src/mousereach/outcomes/v6_cascade/` (all files), `src/mousereach/outcomes/core/` (`batch.py`, `pellet_outcome.py`, `triage.py`, `advance.py`, `geometry.py`, `__init__.py`), `src/mousereach/outcomes/cli.py`, `src/mousereach/outcomes/_review.py`, `src/mousereach/lib/pillar_geometry.py`

The file:line references below were taken from an older version of the code and many no longer match; find the code by the function, class or constant named beside each reference.

---

## What this step does

The video has already been cut into **segments** (one per pellet presentation) and **reaches** (windows where the mouse pushed a paw out) have already been found. This step answers one question per segment: *what happened to that pellet?*

It writes one file per video, `{video}_pellet_outcomes.json`, with one record per segment.

It reads the video's pixels in only two narrow places (described below). Everything else is computed from the DeepLabCut pose file — the per-frame x, y and confidence value for each tracked body part.

---

## Which detector runs

There are two detectors in this directory.

**v6 cascade** (`v6_cascade/`, version string `6.2.0` at `v6_cascade/__init__.py:16`). This is what the batch pipeline and the watcher run:

- `outcomes/core/batch.py:154` `process_single()` runs v6 unless the caller passes `legacy=True`. Every caller of it uses the default: `watcher/orchestrator.py:1068` and `:1981` (also the Run Pipeline tab's "Run chosen videos...", `pipeline/run_all.py`, which runs the watcher's own handlers through `watcher/run_one.py`), `pipeline/reprocess_to_current.py:213`.
- `mousereach-detect-outcomes` runs v6 through the same `process_batch` -> `process_single` path (`outcomes/cli.py` `main_batch`). It has no detection or input-reading code of its own.

**Legacy detector** (`core/pellet_outcome.py`; its `VERSION` constant is `"4.0.0_step2"` at line 110). Its output has a completely different shape (see "What is not in the file").

### `--legacy` reaches the legacy detector 

`mousereach-detect-outcomes --legacy` passes `legacy=True` by name through `process_batch` (`core/batch.py`) into `process_single`, whose `legacy` branch is the only place that constructs `PelletOutcomeDetector`. Passing `legacy` positionally would leave it `False` (it is the fifth parameter of `process_single`), so the flag is passed by name; a file stamped `6.1.0` was produced by v6 whatever flag was typed.

### The "Run Pipeline" tab does not run the legacy detector

The napari **"Run Pipeline"** tab does not run its own processor (one that constructs `PelletOutcomeDetector` directly would run BEFORE reach detection with no reach file, and stamp its files `4.0.0_step2`). The tab runs one pass of this machine's watcher (`pipeline/batch_widget.py`, the same code as the Watcher Control tab's Run Once), so on the processing machine it runs v6 through `process_single` after reach detection, exactly as the watcher does. (On a pose-only graphics-card PC the pass only cuts and poses; no outcome detector runs there.) Files stamped `4.0.0_step2` that already exist were made by the old tab. The tab's "Run chosen videos..." runs the same handlers for the chosen videos only, several at once in pipeline lanes when asked (`PIPELINE_AS_BUILT.md`, "Chosen videos in lanes").

Nothing announces which detector produced a given file except the `detector_version` string inside it. Anything reading outcomes files has to cope with at least three shapes: v6 (`6.1.0`), archived legacy (`2.4.4`), and legacy-as-it-stands-today (`4.0.0_step2`).

The rest of this document describes v6 unless it says otherwise.

**Outcome detection is skipped entirely for tray types E and F.** `watcher/orchestrator.py:1062` and `:1971` (and so the Run Pipeline tab's "Run chosen videos...", which runs the watcher's steps) check the tray letter parsed from the filename and skip the step, because those trays have no reliable pellet. No outcomes file is produced at all for those videos.

---

## Inputs, and what happens when one is missing

`detect_outcomes_v6_cascade(dlc_df, segments, reaches, video_id, video_dir)` (`v6_cascade/detector.py:183`).

| Input | Where it comes from | If absent |
|---|---|---|
| Pose data (`dlc_df`) | the DeepLabCut `.h5`, loaded by `mousereach.reach.v8.features.load_dlc_h5` | hard failure; the whole video fails |
| `segments` | `{video}_segments.json`. Boundary frames become inclusive pairs `(b[j], b[j+1]-1)` at `core/batch.py:197-198`. Segment numbers are 1-based array positions (`detector.py:217`), **not** read from the segments file | hard failure |
| `reaches` | `{video}_reaches.json` | silently becomes an empty list (`core/batch.py:199-202`). The cascade still runs — see below for exactly what changes |
| `video_dir` | searched for `{video}.avi/.mp4/.mkv` next to the output directory (`core/batch.py:145-151`, called at `:203-204`) | the two pixel-reading checks become no-ops. The outcomes file records `"cv_video": "missing"` and a warning is logged (before, nothing was printed) |

A reach belongs to a segment if its **start** frame falls inside the segment (`detector.py:166-180`). A reach that runs past the segment end is still assigned to the segment it started in.

### What "no reaches" actually does

It is not true that everything then triages. Stages differ:

- Stages 1, 3, 5, 6b, 8 and 98 never read the reach list at all. They behave identically.
- Stage 4's search window normally starts after the last reach ends; with no reaches it starts at frame 0 of the segment (`stage_4_pellet_returns_to_pillar.py:93-96`), so it becomes *more* likely to commit `untouched`.
- Stages 2 and 6 use reaches only to exclude during-reach frames from their averages; with none, every frame counts, making them slightly stricter.
- Stage 7 (a broad rule that commits many segments) defers immediately with `no_reaches_in_segment` (`stage_7_pellet_settled_off_pillar_late.py:437-442`). Stages 9-29 similarly lose their evidence.

So the effect is a systematic shift toward `untouched` and toward triage, not uniform triage.

### The CLI reads reaches nested per segment

`core/batch.py:107-142` `_extract_reaches()` reads the current reach-file format, where reaches are nested per segment under `segments[].reaches`, and falls back to an older flat top-level `reaches` list. It is now the only reader: `mousereach-detect-outcomes` calls `process_batch`, which calls `process_single`, which calls it. It also reads the reaches file's top-level `reaches_before_first_cut` list (reaches that start before the first cut, which belong to no pellet and are no longer written inside segment 1): the cascade gets exactly the reach list it got before, and places reaches by its own windows, which start at the first cut, so no call changes.

**`outcomes/cli.py` has no private copy of `_extract_reaches`.** Current reach files have no top-level `reaches` key at all; the reaches are nested per segment. A copy that read only the flat top-level `reaches` key would return `[]` on every real reach file, and `mousereach-detect-outcomes` would produce materially different (and worse) outcomes than the pipeline on the same inputs.

---

## What a wrong segment boundary does to this step

Segment identity is not something this step checks — it is something this step inherits and silently trusts.

**Numbering is positional.** `segment_num` is the 1-based index into the list built from the boundary array (`detector.py:216-217`); it is never read from the segments file. If the segmenter emits one boundary too few or too many, every segment number after that point shifts, and the outcome recorded for "segment 7" describes a different pellet presentation. Anything keyed to pellet number downstream inherits that shift with no way to detect it.

**The analysis window is the boundary.** Every stage slices the pose data positionally as `dlc_df.iloc[seg_start : seg_end - 5 + 1]`. Move a boundary and you move the whole window.

**Reach membership follows the boundary.** A reach is assigned by its start frame (`detector.py:166-180`). A boundary that lands mid-reach hands that reach to the wrong segment, which changes which reaches each stage sees, which changes the answer.

**Every late-zone test is measured backwards from `seg_end`.** Stage 1 looks at the last 30 clean frames; stages 9, 11 and 21 at the last 50%; stages 16 and 17 at the last 30%; stage 8 at the last 25%. A boundary placed too late drags the *next* pellet's arrival into the current segment's late zone. A boundary placed too early truncates the evidence that a stage needs.

**Segment start matters too.** Stage 5 decides whether the pellet arrived already lying in the tray by looking at the first 30 frames after the tray settles (`stage_5_pellet_off_pillar_throughout.py:397-412`). An early boundary means it is looking at a still-moving tray.

**`outcome_known_frame` for every `untouched` commit is exactly `seg_end - 5`.** A boundary that is N frames off moves that reported frame by N frames, one for one.

**Very short segments produce triage.** If `seg_end - 5 <= seg_start`, most stages return `continue` with reason `too_short` and the segment falls to stage 99.

**Nothing records which boundaries were used.** The outcomes file carries five top-level keys -- `video_id`, `detector`, `detector_version`, `cv_video`, `segments` -- and no segment start/end frames, no segmenter version, no source-file reference. If `{video}_segments.json` is later regenerated with different boundaries, the outcomes file silently no longer matches it, and no code compares them.

---

## The vocabulary the stages share

Nearly every stage is built from the same handful of measurements.

**Clean zone.** Almost every stage ignores the last 5 frames of the segment: `clean_end = seg_end - 5`. The reasoning (written out at `stage_2_pellet_stable_untouched.py:45-52`) is that the segmenter's boundary marks "the old segment is clearly ending", and the frames around it are a no-man's-land where the tray is moving.

**Pillar circle.** The pillar is the small post the pellet sits on. Its position is *not* tracked directly for this purpose — it is computed from the two front corners of the scoring-area tray, `SABL` and `SABR` (`lib/pillar_geometry.py:31-32` for the constants, `:97-105` for the arithmetic):

- `ruler` = pixel distance between SABL and SABR
- pillar centre = midpoint of SABL/SABR, moved `0.944 * ruler` upward
- pillar radius = `0.10 * ruler`

Three things follow, and all three matter:

1. **It moves with the tray.** That is deliberate — when the mouse shifts the apparatus, the pellet's position relative to the pillar still makes sense.
2. **"Upward" means straight up in the image, not perpendicular to the tray.** The docstring at `pillar_geometry.py:14` says "perpendicular", but the code only subtracts from y (`:104`). If the tray sits at an angle in frame, the computed pillar does not tilt with it.
3. **The confidence of SABL and SABR is never checked.** No function in `pillar_geometry.py` reads a likelihood column. If DeepLabCut misplaces a tray corner, the pillar circle moves with it and no stage notices.

**Radii — and what one radius actually is.** Distances are expressed as multiples of `pillar_r`. That is 0.10 ruler units. The tray ruler is 9 mm (`outcomes/core/geometry.py:17`) and the physical pillar is 4.125 mm across, i.e. 0.229 ruler units in radius (`outcomes/review_widget.py:1154-1160`). So the cascade's "radius" is a fixed fraction of tray width, roughly 0.9 mm, and is **less than half the real pillar's radius**. "Within 1.0 radii" is about 0.9 mm from the computed centre; "more than 3.0 radii" is about 2.7 mm. The v6 cascade never converts to millimetres anywhere.

**Slit line.** `pillar_cy + pillar_r` — a horizontal line just below the pillar. A body part above it (smaller y) is inside the mouse's reaching space; below it is out in the tray. Used two ways: a paw above the line counts as "paw is out reaching", and a *pellet* above the line is taken as evidence the pellet is in the mouse's mouth or paw rather than lying in the tray.

**Paw parts.** Four body parts are pooled as "the paw": `RightHand`, `RHLeft`, `RHOut`, `RHRight`. (Stage 2 is the exception — its paw-nearby test uses `RightHand` alone, `stage_2_pellet_stable_untouched.py:152-160`.)

**"Sustained" / "run".** `guards.lrun()` (`guards.py:24-33`) returns the longest unbroken stretch of consecutive frames where a condition holds. Almost every threshold in the cascade is a run length, not a total count — a real event lasts many frames, tracking noise does not.

**Cleaning.** Most stages pass the pose data through `mousereach.lib.dlc_cleaning.clean_dlc_bodyparts` first, which replaces implausible tray-corner and pellet *positions* with a rolling median of nearby confident frames. It does **not** touch likelihood columns (stated at `dlc_cleaning.py:37-38`, and the code only assigns `_x`/`_y` at `:239-250`). So it makes no difference whether a stage reads confidence from the cleaned or the raw frame — they are the same numbers. Where cleaning does matter is the pillar circle, because that is computed from corner positions with no confidence filter at all.

**Two stages do not clean.** `stage_1` and `stage_2` compute pillar geometry straight from raw positions. `pillar_geometry.py:125-129` says this is on purpose — their validation provenance is locked in. Stage 1 is the second-largest committer in the archive, so a meaningful share of all outcomes rests on uncleaned tray corners. (Stage 1's *guard* does clean, because `guards.pellet_displaced_or_vanished` cleans internally.)

---

## The labels it can write

Only four values ever appear in the `outcome` field of a v6 file. Across `v6_cascade/`, ten `committed_class="displaced_sa"` sites, ten `committed_class="retrieved"` sites, eight `committed_class="untouched"` sites, and nothing else.

| Label | Meaning |
|---|---|
| `untouched` | No reach in this segment moved the pellet. This includes the case where the pellet arrived already lying in the tray from a previous segment and the mouse pushed it around within the tray — it was never on the pillar to be taken off it (`stage_5_pellet_off_pillar_throughout.py:10-23`) |
| `retrieved` | The pellet left the apparatus: the mouse grasped it and ate it. The evidence is always some form of "the pellet stopped being visible after a reach and never came back" |
| `displaced_sa` | The pellet was knocked off the pillar and came to rest in the scoring area (the tray) |
| `triaged` | The cascade declined to decide. This is not an outcome; it is a request for a human to look |

Three further labels exist in the documentation, the review tool's key bindings and the legacy detector, but **v6 never writes them**: `displaced_outside`, `no_pellet`, `uncertain`. `outcomes/cli.py:20-24` and `outcomes/core/__init__.py:18-23` both advertise all of them as live categories. They are not.

---

## How the cascade works

`detector.py:112-146` builds a fixed list of 33 stage objects, in a fixed order. For each segment, `detector.py:234-243` calls each stage's `decide()` in turn. Each returns one of three things:

- **commit** — "I am confident; the answer is X". The loop stops. Nothing after this stage is consulted.
- **triage** — "I recognise this as a case nobody should score automatically". The loop also stops.
- **continue** — "not my case", with a short reason. Move on.

First one to commit or triage wins. There is no voting, no confidence score, no comparison between stages. Ordering is the entire arbitration mechanism: the early stages are the safe, obvious ones, and the late ones are progressively more speculative rescues of what is left.

The stage list is rebuilt from scratch for every video (`detector.py:212`). All stages are stateless.

Every stage also fills a `features` dictionary with the numbers it computed. **None of it is ever written anywhere.** `StageDecision.features` (`stage_base.py:50`) is read by no production code path; `detector.py:247-268` builds the output record from `committed_class`, `whens` and `reason` only. Every distance, count and intermediate that would explain a decision is discarded at the end of each segment.

### The two frames a commit emits

A commit must supply `whens["outcome_known_frame"]`, and (for `retrieved` and `displaced_sa`) `whens["interaction_frame"]`.

- **`outcome_known_frame`** — the earliest frame from which the outcome is determinable. For every `untouched` stage this is exactly `seg_end - 5`, the last clean frame (verified at all eight untouched commit sites). For touched outcomes it is anchored to the event — the reach end plus a small settling offset, or the frame the pellet first appears at its resting place.
- **`interaction_frame`** — when the paw was over the pellet. Always `null` for `untouched`. For touched outcomes it is a point inside the causal reach window: the middle of the reach in most stages, 40% of the way in for stages 7 and 8 (`IFR_POSITION_IN_BOUT = 0.4`).

`stage_base.py:39-44` states this contract. It is not enforced anywhere — a stage that committed without setting `outcome_known_frame` would emit `null` and nothing would complain (`detector.py:251-252`, `.get()` with no default). In practice no stage has ever done so: across the archived v6 segments, every committed segment carries a non-null `outcome_known_frame`, and every touched one carries a non-null `interaction_frame`.

---

## Guards wrapped around every stage

After the stage list is built, `detector.py:154-163` wraps three extra checks around **every** stage's `decide()`, plus one attribute override. Each only does anything when the stage underneath commits `displaced_sa`. They run in this order (vanish, then presence, then pixels):

**1. Vanish guard** (`guards.py:123-138`, test at `guards.py:62-73`). If the pellet's confidence drops below 0.5 for 60 or more consecutive frames in the clean zone, a `displaced_sa` commit is converted to **continue**. A displaced pellet stays visible in the tray; a pellet that disappears for two seconds was retrieved.

`guards.py:106-111` defines `DISPLACED_VANISH_GUARD_CLASSES`, a set naming exactly four stage classes — Stage16, Stage17, Stage27, Stage29 — and the module docstring (`guards.py:10`) says the guard applies only to those. `detector.py:88` imports the set and **never uses it**; the wrapping at `detector.py:159` is unconditional. So the guard is on all 33 stages. The stages that get it against the design note's intent, and that actually commit `displaced_sa`, are **7, 8, 10, 21 and the two retry stages 22 and 25** (plus 14, 18, 20 and 24, which are disabled and never commit anything). Stage 7 alone is the largest single source of archived decisions, so this is not a marginal difference.

**2. Scoring-area presence guard** (`guards.py:141-158`, test at `guards.py:76-99`). If the pellet was never held at more than 3 pillar-radii from the pillar, at confidence ≥ 0.7, for 30 or more consecutive frames, a `displaced_sa` commit is converted to **continue**. "Displaced" means the pellet ended up somewhere, and somewhere is a place it stays. The guards docstring correctly says this one applies to all stages.

**3. Pixel check on the landing spot** (`cv_artifact_gate.py:171-195`, measurement at `:81-157`). This is the only guard that can *create* a triage. It opens the video, finds where the pellet supposedly landed (median position of the last 60 confident off-pillar sightings), and measures brightness in a small patch there before and after. It computes `(after − before) / pellet_brightness`, where `pellet_brightness` is the same pellet sampled on the pillar earlier in this same video. A real pellet arriving makes a dark spot bright. If the change is below **0.10** (`CV_CHANGE_GATE_T`, `cv_artifact_gate.py:45`), the tracker had latched onto something already bright at that location — dust, a corner marker, a reflection — and the commit becomes **triage** with reason `cv_artifact_landing_no_pellet_arrival`.

This guard is a no-op if `video_dir` is `None`, if the file is not found, if `cv2` will not import, if the segment is shorter than 20 clean frames, if there are fewer than three confident off-pillar sightings, or if any of the sampled brightness measurements come back unusable — every one of those returns `None` and the commit stands. It finds the video through `cv_artifact_gate.resolve_video`, which accepts `.mp4`, `.avi` and `.mkv` (the same rule Stage 98 and the batch runner use).

**4. Paw-confidence override.** `detector.py:157-158` raises `paw_lk_threshold` from 0.5 to 0.9 on exactly two stages, `Stage16DisplacedViaMaxDisplacement` and `Stage17DisplacedViaDominantMaxDisplacement` (`guards.py:114-117`), because DeepLabCut 4.0 detects an approaching paw past the slit far more often than 3.x did. The override is applied only to the objects in the top-level list. Stages 22 and 25 construct **their own private copies** of stages 16 and 17 inside `__init__` (`stage_22_retry_with_stabilized_dlc.py:48-53`, `stage_25_retry_with_strict_pellet_confidence.py:46-51`), and those copies keep the 0.5 threshold. The three wrapping guards still apply to 22 and 25, because they wrap the outer object's `decide` — confirmed in the archive, where stage 22 appears with a `cv_artifact` triage reason.

---

## The stages, in order

Names in the first column are exactly the strings that appear in the `stage` field of the output file. They come from `detector.py:112-146`, and several differ from the stage class's own `name` attribute — e.g. the file `stage_2_pellet_stable_untouched.py` reports as `stage_2_stable_on_pillar`.

### Untouched stages (0–6b)

| Stage | Asks | Commits when |
|---|---|---|
| `stage_0_short_segment_triage` | — | **Never does anything.** See "Stages that can never fire" |
| `stage_1_position_never_changed` | Is the pellet still sitting on the pillar at the end? | In the last 30 clean frames (needs at least 10), ≥ 50% have the pellet at confidence ≥ 0.9 and within 1.0 radii of the pillar centre — **and** the shared touched-guard does not fire |
| `stage_2_stable_on_pillar` | Was the pellet parked inside the pillar circle all segment, and is the last 11-frame window clean? | Pellet inside the circle for ≥ 95% of non-reach frames, and in the final 11-frame window either every frame is clean or ≥ 60% are. "Clean" = pellet confidence ≥ 0.7, inside the circle, and `RightHand` not within 2 median radii at confidence ≥ 0.7 |
| `stage_3_paw_never_in_pellet_area` | Could any reach even have touched it? | The paw never got within 2.5 radii of the pillar centre while above the slit at confidence ≥ 0.5 (best 3-frame average), **and** the pellet was not sustained beyond 3 radii for 15+ frames. No vanish test |
| `stage_4_pellet_returns_to_pillar` | After the last reach, is the pellet back on the pillar? | 3 consecutive frames with the pellet within 1.2 radii, at least 15 frames after the last reach ends, with no paw out; blocked if the `Pillar` body part becomes visible in that window (confidence ≥ 0.5) or if the pellet vanished (confidence < 0.5) for 60+ frames. No sustained-in-tray test |
| `stage_5_pellet_off_pillar_throughout` | Did the pellet arrive already lying in the tray, and stay there? | Three checks: (a) in a window starting when the tray settles and ending at either +30 frames or the first paw-over-the-slit bout, 5 consecutive frames with the pellet at confidence ≥ 0.7 and more than 3 radii out; (b) it never returns within 1.2 radii for 5 consecutive frames afterwards; (c) it is seen again for 5 consecutive confident frames afterwards |
| `stage_6_predominantly_on_pillar` | Was it visible and on the pillar essentially the whole time? | Pellet visible in ≥ 99% of non-reach frames **and** inside 1.0 radii in ≥ 99% of those, and the shared touched-guard does not fire |
| `stage_6b_never_entered_sa` | Same question, tolerating more tracking noise | Confident (≥ 0.7) in ≥ 70% of frames, present in ≥ 50% of the last 30, median radius when confident < 1.8, never below 0.7 for more than 10 frames in a row, never sustained beyond 3 radii for 15+ frames |

Stages **1, 3 and 4** carry a "(4.0 recalibration)" note in their docstrings explaining what the old DeepLabCut-3.1 signal was and why it died. Stages 5 and 6b do not — `stage_5` mentions "4.0" only as the divisor in a four-corner average, and `stage_6b` never mentions it at all.

Only stages **1 and 6** use the shared safety net `guards.pellet_displaced_or_vanished` (`guards.py:36-59`), which requires that the pellet was neither sustained beyond 3 radii for 15+ frames nor absent (confidence < 0.5) for 60+ frames. Stage 3 implements the sustained-in-tray half inline and has no vanish test; stage 4 implements the vanish half inline and has no sustained-in-tray test. They are three different guards, not one shared one.

Stage 5 is the only untouched stage that can triage: if the pellet started off-pillar and then apparently vanished, that is physically impossible (nothing can be retrieved out of the tray), so the segment goes to a human with reason `pellet_appears_retrieved_from_off_pillar_state` (`stage_5_pellet_off_pillar_throughout.py:506-518`). In the archive this path has never fired.

### Touched stages (7–29)

| Stage | Commits | Asks |
|---|---|---|
| `stage_7_settled_off_pillar_late` | `displaced_sa` | In the last half of the segment, is the pellet parked at one spot more than 1.0 radii off the pillar, inside the tray quadrilateral, at confidence ≥ 0.95, for ≥ 100 frames? Then it walks back from the first sustained off-pillar sighting to pick the causal reach, and requires (a) that reach's pellet displacement ≥ 1.5 radii, (b) the pellet never seen at that resting spot before it, and (c) that reach to also be the largest-displacement reach — otherwise it defers |
| `stage_8_pellet_displaced_to_sa` | `displaced_sa` | Same idea, different route, and it uses paw-over-slit bouts rather than the reach list: pellet confidently within 1.2 radii for 5 frames in the 30 before the bout, then accumulating 40 frames at rest more than 1.0 radii out inside the tray. Pellet confidence 0.95, paw confidence 0.95 |
| `stage_9_pellet_vanished_after_reach` | `retrieved` | Given the segment is touched, did the pellet disappear rather than land in the tray? Late-half visibility ≤ 10%; from the causal reach onward, at most 5 sustained frames of any pellet sighting; from the first reach onward, at most 5 sustained frames of the pellet off-pillar inside the tray. Reaches less than 20 frames apart are chained into one retrieval action. Has a second attempt (`_recheck`, `stage_9...py:176`) that re-picks the causal reach using a sustained on-pillar test when the first pass deferred with `no_candidate_reach_for_retrieval` |
| `stage_10_pillar_revealed_after_reach` | `displaced_sa` | *(filename is stale — this is not about the pillar; the docstring is honest)* One run of ≥ 5 confident frames (≥ 0.95) with the pellet more than 2.0 radii out and inside the tray, after a reach; requires ≥ 30 such frames in total afterwards and **zero** sustained sightings back within 1.5 radii |
| `stage_11_single_reach_clean_displacement` | `retrieved` | *(filename is stale — this commits retrieved; the docstring is honest)* Did tracking lose the pellet completely? ≤ 100 sustained frames of pellet sighting (confidence ≥ 0.7) in the whole clean zone, ≤ 5 in the late half, and a single reach or single paw bout to hang the interaction frame on |
| `stage_12_retrieved_pellet_above_slit` | `retrieved` | Are the post-reach pellet sightings *above* the slit line (in the mouse's face) rather than below it (in the tray)? Needs ≥ 3 sustained above-slit frames and ≤ 5 below-slit ones. Requires exactly one reach in the segment (or, when the segment has no reaches, exactly one paw-over-slit bout), and no more than 15 paw-over-slit bouts in total |
| `stage_13_retrieved_via_pillar_lk_transition` | `retrieved` | In a segment with exactly one reach, does the `Pillar` body part go from hidden (confidence < 0.3 for ≥ 5 frames) to revealed (> 0.5 for ≥ 30 frames) across the reach, with the pellet gone afterwards? |
| `stage_14`, `stage_15` | — | **Disabled** |
| `stage_16_displaced_via_max_displacement` | `displaced_sa` | Across the segment's reaches, is there exactly one where the pellet's median position (30 frames before vs after) shifts by ≥ 1.5 radii? Requires ≥ 50 off-pillar sightings in the last 30% of the segment |
| `stage_17_displaced_via_dominant_max_displacement` | `displaced_sa` | Same, but when several reaches show displacement and one is at least 3× the next largest |
| `stage_18`, `stage_19`, `stage_20` | — | **Disabled** |
| `stage_21_causal_reach_via_on_off_transition` | `displaced_sa` **or** `retrieved` | The physics test: exactly one reach has the pellet confidently (≥ 0.9) on the pillar in a paw-free window immediately before (≥ 2 on-pillar frames among ≥ 3 paw-clear frames within 10) and none immediately after. If more than one reach shows this, the detection is noisy and it defers. Class then follows: pellet later parked in the tray (≥ 30 frames within a 15 px cluster, > 1.5 radii out) → displaced; late half essentially empty (≤ 3 sightings) → retrieved |
| `stage_22_retry_with_stabilized_dlc` | whatever the inner stage says | Re-runs stages 21, 9, 16, 17 in that order against pose data where short gaps in pellet tracking have been filled in. The code passes gaps of ≤ 5 frames with endpoints within 10 px (`:58-59`); its own docstring says 10 frames and 15 px (`:18-20`). Never touches confident detections, never smooths across a real position jump |
| `stage_23`, `stage_24` | — | **Disabled** |
| `stage_25_retry_with_strict_pellet_confidence` | whatever the inner stage says | Re-runs the same four stages with every pellet detection below confidence 0.85 zeroed out, on the theory that most false "pellet seen in the tray" evidence is the tracker firing on the wrong object. Adds its own block: if the *original* pose data shows the pellet sustained off-pillar (> 1.5 radii at confidence ≥ 0.5) for more than 10 frames, a `retrieved` commit from an inner stage is refused |
| `stage_26_retrieved_via_unique_vanish_reach` | `retrieved` | Per reach, in windows capped by the neighbouring reaches (30 before, 60 after): pellet confidently seen before, essentially absent after (< 20% of post frames). Commits if **exactly one** reach shows this, no earlier reach already moved the pellet ≥ 10 px, no run of ≥ 10 frames afterwards with the pellet confidently (≥ 0.85) more than 1.5 radii out, and no unannotated paw activity of ≥ 10 frames before it |
| `stage_27_displaced_sa_via_unique_high_displacement` | `displaced_sa` | Exactly one reach moves the pellet ≥ 10 px, no reach shows the vanish signal, that reach is the first to move it at all (≥ 5 px), and the pellet stays visible off-pillar afterwards. **Also triages**: if the chosen reach starts within 30 frames of the segment start or ends within 60 frames of the segment end, boundary noise makes the pick unreliable and it goes to a human |
| `stage_28_retrieved_via_pillar_visibility_transition` | `retrieved` | Exactly one reach where the `Pillar` body part goes from hidden (< 0.4) to clearly visible (> 0.8, a rise of > 0.5) **and** the same reach shows the pellet-vanish signal. Works in raw pixels — this stage never computes pillar geometry |
| `stage_29_displaced_sa_pillar_disambiguated_multi_disp` | `displaced_sa` | Two or more reaches move the pellet ≥ 10 px, but exactly one of them is the reach that reveals the pillar. That one is causal — the later ones were bouncing an already-displaced pellet. Also raw pixels |
| `stage_98_lost_in_shadow_triage` | triage only | See below |
| `stage_99_residual_triage` | triage only | Always triages. Reached by anything left |

The touched half has a clear shape: 7–17 are the broad rules, 21–25 are careful re-examinations of what those missed, and 26–29 are late per-reach rules built on the physical constraints that the pellet cannot return to the pillar, cannot be retrieved out of the tray, and cannot move without a reach moving it.


---

## Stages that can never fire

Eight of the 33 stages cannot produce any decision. They defer 100% of the time. All are still constructed, still called once per segment, and still cost time.

| Stage | Why |
|---|---|
| `stage_0_short_segment_triage` | `decide()` returns `continue` on its only line, reason `stage0_bypassed` (`stage_0_short_segment_triage.py:64`). Segment length is algorithm 1's problem now. Its 37-line docstring still describes the length-300 triage it no longer performs |
| `stage_14_single_reach_moderate_displacement` | `MIN_SUSTAINED_DISPLACEMENT_FRAMES = 100000` (line 53) |
| `stage_15_multi_reach_retrieved_above_slit` | `MIN_POST_ABOVE_SLIT = 10000` (line 60) |
| `stage_18_displaced_via_first_significant_displacement` | `DISPLACEMENT_RADII_MIN = 100000` (line 59) |
| `stage_19_retrieved_via_pillar_lk_first_reach` | `MIN_PRE_LOW_FRAMES = 100000` (line 62) |
| `stage_20_per_bout_classifier_displaced` | `MIN_PRE_BOUT_ON_PILLAR = 100000` (line 73) |
| `stage_23_retrieved_with_pillar_tip_noise` | `CLUSTER_STD_PX_MAX = 0` (line 61), tested as `if cluster_std > 0: defer` (line 236) — it demands that five or more separate pellet sightings sit at *exactly* the same pixel |
| `stage_24_transition_triangulation` | `MIN_TRANSITION_STRENGTH = 100.0` (line 58) |

Each of the seven threshold-disabled ones carries a dated comment explaining what was tried and why it did not reach acceptable accuracy, and says the file is kept for documentation. That is a defensible choice, but it means the docstrings at the top of those files describe behaviour that does not happen, and the archive above confirms none of them has ever committed anything.

Two helper modules are reachable only from dead code: `pellet_calibration.py` is imported only by stage 20, and `transition_detector.py` only by stage 24. A third, `trust_calibrator.py` (225 lines, computes per-stage agreement with ground truth), is imported by no code under `src/` — but it *is* imported by one-off calibration scripts outside this repository. Its docstring says "the trust score is what determines triage at runtime"; that is wrong about runtime. No runtime code reads a trust score. Triage is decided entirely by the ordering and the hard-coded thresholds.

---

## When it declines to decide

A segment comes out as `"outcome": "triaged"` with `"flagged_for_review": true` and a `flag_reason` string. Five modules can emit a triage (`grep 'decision="triage"'` in `v6_cascade/` returns `cv_artifact_gate.py:187`, `stage_27...py:249` and `:260`, `stage_5...py:508`, `stage_98...py:400`, `stage_99...py:35`). In the archive, from most to least frequent:

1. **`stage_99_residual_triage`** — nothing committed. Reason `fell_through_all_committing_stages`. By far the largest source.
2. **The pixel guard on displaced commits** — `cv_artifact_landing_no_pellet_arrival`. A stage was willing to say "displaced", but the video shows nothing arrived at the landing spot. Attributed to whichever stage tried to commit.
3. **`stage_27`, causal reach too near a segment edge** — `causal_reach_too_near_segment_start` (the more common) / `..._end`.
4. **`stage_98_lost_in_shadow_triage`** — the deliberate "this is unscorable and here is why" case. Rare.
5. **`stage_5`**, when a pellet that started in the tray appears to vanish.

Together these account for every triaged segment.

`detector.py:256-268` also has a fallback for a segment where every stage returned `continue`, producing `stage: "residual (auto-triage)"` and reason `fell_through_all_stages`. Since stage 99 always triages, this cannot happen, and it does not appear in any archived file.

### Stage 98 in detail

Stage 98 is the only stage whose purpose is to give a triage a *specific* reason instead of the generic one. It fires when tracking lost the pellet **and** the video shows the tray is genuinely too dark to track in. Its gates, in order:

- pellet detected (≥ 0.7) in less than 10% of clean-zone frames — otherwise tracking worked, defer (`:147`)
- no in-mouth signal: fewer than 3 sustained frames of the pellet above the slit line — otherwise this is a retrieval, defer (`:248`)
- at least 3 sustained frames of the pellet off-pillar inside the tray, over the whole clean zone (`:264`)
- at least 3 sustained such frames in the **late half** of the clean zone as well, or it defers with `no_late_zone_off_pillar_in_sa_evidence` (`:281-294`)
- then it opens the video, samples 10 evenly spaced frames, takes the bounding box of the four tray corners, and measures the fraction of pixels darker than intensity 60. If no frame reaches 30% dark, defer (`:387`)

An earlier block at `:231-233` computes the same late-zone count using a 0.75 cut-point and stores it under the same feature key; `:281-283` overwrites it with the 0.5 version. The 0.75 computation has no effect.

**Finding the video.** Stage 98, the CV-artifact guard and the batch runner find the video by one rule (`cv_artifact_gate.resolve_video`: `.mp4`, `.avi`, `.mkv`), so a video stored as `.avi` is found by all three.

Every failure inside stage 98 becomes a `continue`: `cv2` not installed (`:336-343`), video will not open (`:345-351`), tray box degenerate (`:324-329`). Nothing is logged. The result is indistinguishable from "not a shadow case".

---

## Exactly what lands in `{video}_pellet_outcomes.json`

Written by `process_single` in `core/batch.py` (both the pipeline and `mousereach-detect-outcomes` go through it). Built in `detector.py` (`_detect_outcomes_v6_cascade_impl`). Here is a real file, unedited except for the video name:

```json
{
  "video_id": "20250101_CNT0101_P1",
  "detector": "v6_cascade",
  "detector_version": "6.2.0",
  "cv_video": "found",
  "segments": [
    {
      "segment_num": 1,
      "outcome": "displaced_sa",
      "outcome_known_frame": 1684,
      "interaction_frame": 1664,
      "stage": "stage_7_settled_off_pillar_late",
      "flagged_for_review": false
    }
  ]
}
```

Top level -- five keys: `video_id`, `detector`, `detector_version`, `cv_video`, `segments`. Files written before `cv_video` was added carry only the other four.

| Key | Value |
|---|---|
| `video_id` | whatever the caller passed; the pipeline derives it from the pose filename by splitting on `"DLC"` (`core/batch.py:193`) |
| `detector` | the constant string `"v6_cascade"` |
| `detector_version` | `"6.2.0"` (`"6.1.0"` in files written before the added steps). Read by `pipeline/manifest.py:152-158` to decide whether a video needs reprocessing |
| `cv_video` | `"found"` or `"missing"`: whether the video file was beside the pose, i.e. whether the two pixel-reading checks (the CV-artifact guard and Stage 98) could run. Files written before this field existed do not carry it. The watcher never runs a Pillar tray's cascade without the video (it fetches a copy, or records the video as unresolvable); a hand run of `mousereach-detect-outcomes` without the video still runs, writes `"missing"` and logs a warning |
| `segments` | the list |

Per segment, committed case — exactly six keys (every committed segment has this key set):

| Key | Value |
|---|---|
| `segment_num` | 1-based position in the segment list |
| `outcome` | `retrieved`, `displaced_sa` or `untouched` |
| `outcome_known_frame` | integer frame, absolute in the video |
| `interaction_frame` | integer frame, or `null` for `untouched` |
| `stage` | the build label of the deciding stage |
| `flagged_for_review` | always `false` here |

Per segment, triaged case — the same six keys plus `flag_reason`, with `outcome` set to `"triaged"` and both frame fields set to `null`. The human-readable reason string is the **only** surviving trace of why the cascade behaved as it did.

### What is not in the file

**Computed and thrown away:**
- `StageDecision.features` — every measurement each stage made, discarded per segment.
- `StageDecision.reason` for committed segments. The reason string is built (often with the actual numbers interpolated into it) and then dropped; only triage reasons survive.

**Documented but never produced by v6:**
- `confidence` — advertised per segment in `outcomes/core/__init__.py:77`, implied by `cli.py:31-33`, and used as the triage gate in `core/triage.py:128-135`. v6 has no notion of confidence at all.
- `causal_reach_id` — advertised at `outcomes/core/__init__.py:76`. v6 identifies a causal reach internally in most touched stages and does not record which one it was. Causal reach attribution is a **separate step** (algorithm 4) that writes `{video}_reach_assignments.json` (`assignment/run.py:71-73`). It never writes back into the outcomes file.
- `causal_reach_frame` — exists only as a field of the legacy dataclass (`core/pellet_outcome.py:135`) and in evaluation code that reads legacy files.
- `summary` — the per-video counts block, in the documented schema at `core/__init__.py:84-92`. Not written. `core/triage.py:81` and `_review.py:84` both index it directly.
- `n_segments`, `video_name`, `total_frames`, `detected_at`, `validated`, `validated_by`, `corrections_made`, `segments_flagged` — all fields of the legacy `VideoOutcomes` dataclass (`core/pellet_outcome.py:144-161`). v6 writes none of them. Note `video_name` vs `video_id`: the key changed, so `_review.py:83`'s `data.get('video_name')` prints `None`.
- `validation_status` — documented at `cli.py:26-58` as the field that drives the whole review workflow (`auto_approved` / `needs_review` / `validated`). v6 never writes it. The legacy detector does, at detection time (`core/pellet_outcome.py:1771-1772`), so files from the napari batch-pipeline path carry it. `pipeline/manifest.py:229` reads it and, per `manifest.py:167-177`, records `"unknown"` for every v6 video.
- `pellet_visible_start` / `pellet_visible_end` / `distance_from_pillar_start` / `distance_from_pillar_end` — legacy-only.

**Present only in the legacy detector's output.** Every file with `detector_version: 2.4.4` carries `confidence`, `causal_reach_id`, `causal_reach_frame`, `summary`, `n_segments`, `distance_from_pillar_*`, `pellet_visible_*`, `human_verified` and `original_outcome`. They carry **no `stage` key at all** (on no segment), and `"outcome_known_frame": null` on every single segment — the legacy detector documents that field as set by an annotator and never fills it. So a consumer reading mixed files sees the *older* files carrying more fields than the newer ones, and one important field carrying less.

### What later steps add

An old triage-clearing tool wrote back into this file when a person resolved a segment, setting on that segment `flagged_for_review: false`, `triage_cleared: true`, `human_verified: true`, `cleared_by`, `cleared_at`, `original_triage_reason`, `original_outcome` and `causal_reach_id`. It no longer does anything (it prints a pointer to `mousereach-review-tool` and stops); a person's answer now goes into the review record `{stem}_causal_review.json`, never into this file. So `causal_reach_id` and those clearing fields appear in an outcomes file only if an old copy of the tool wrote them.

In practice it appears nowhere: a scan of every `_pellet_outcomes.json` under `Analyzed` and `Processing` found **zero** v6 segments carrying `triage_cleared`, `human_verified`, `cleared_by`, `original_triage_reason` or `causal_reach_id`. Every v6 file in the pipeline is exactly as the detector wrote it.

`flagged_for_review` (or `outcome == "triaged"`, or a touched outcome with no committed causal reach in the assignment file) is what puts a segment in front of a person: the rule is `review/triage_status.triaged_segments`, read by the review window and the watcher's release check. So the file's own flag is not the complete picture of what needs review.

---

## Things that are broken or misleading

**Three of the four installed command-line tools do not work against v6 output.** (`pyproject.toml:100-104` installs four commands plus one deprecated alias, `mousereach-review-outcomes`.)

- `mousereach-advance-outcomes` crashes immediately. `cli.py:340` calls `advance_videos(args.input, require_validation=not args.force)`; the function signature is `advance_videos(input_dir, output_dir, verbose=True)` (`core/advance.py:38`). There is no `require_validation` parameter and `output_dir` has no default. Every invocation raises `TypeError`.
- `mousereach-review-pellet-outcomes` crashes on any v6 file. `_review.py:84` does `data['summary']` on the raw JSON; v6 files have no `summary` key. It also offers `displaced_outside`, `no_pellet` and `uncertain` as corrections, which the detector never produces.
- `mousereach-triage-outcomes` does not crash, and it is not harmless. `core/triage.py:77-84` requires `data['n_segments']` and `data['summary']`; on a v6 file the `KeyError` is caught at `:85-90` and stored as the video's `error`. `triage_results` then counts the video as `failed` and **writes into the file** `validation_status: "needs_review"` and `triage_reason: "'n_segments'"` (`core/triage.py:184-186`, `:199-205`). Every v6 video, always. The function also raises a `DeprecationWarning` when called (`:153-160`).
- `mousereach-detect-outcomes` works: it runs the pipeline path (`process_batch` -> `process_single`), so it reads reaches the way the watcher does and its `--legacy` flag reaches the legacy detector. Before that it silently loaded zero reaches from current reach files (see "Inputs" above) and `--legacy` did nothing.

**Docstrings and names that describe something other than what the code does.** Each checked individually against the code at this commit:

- `v6_cascade/__init__.py:4` and `detector.py:7` say "30 stages". There are 33 (stage 6b is extra, and 0/98/99 are outside the 0–29 numbering).
- `detector.py:27` says `detector_version` is `"6.0.0"`. It is `6.2.0`.
- Three stage files open with the wrong stage number: `stage_2_...py:2` says "Stage 1", `stage_5_...py:2` says "Stage 4", `stage_8_...py:2` says "Stage 5". The cascade was renumbered and these three headers were not. Files 1, 3, 4, 6, 6b and 7 are correctly headed.
- `stage_10_pillar_revealed_after_reach.py` has nothing to do with the pillar being revealed, and `stage_11_single_reach_clean_displacement.py` commits `retrieved`. In both cases the **filename** is the stale part; the docstrings describe the real behaviour.
- `stage_5_pellet_off_pillar_throughout.py:35-42` says co-detection of pellet and pillar at the same place is triaged. The code defers instead (`:306-322`), with an inline comment explaining the change. The docstring above it was not updated.
- `stage_2`'s commit comments (`:188-195`) say the emitted frame is `seg_end - 10`; the value is computed as `seg_end - 5` at `:138` and emitted unchanged.
- `stage_11`'s docstring says "< 10 sustained frames" and "≤ 2 late"; the constants are 100 and 5 (`:59`, `:61`).
- `stage_22`'s docstring says gaps of ≤ 10 frames and endpoints within 15 px; the call passes 5 and 10.0 (`:58-59`).
- `stage_26:22` and `stage_27:15` say the displacement threshold is 12 px; both constants are 10.0.
- `guards.py:10` says the vanish guard applies to four named stage classes; it applies to all 33.
- `lib/pillar_geometry.py:14` describes the pillar offset as "perpendicular" to the tray front edge; the code offsets straight up in image y (`:104`).
- `v6_cascade/STAGE_DESCRIPTIONS.md` is headed "v6.0.0_dev" and its stage table still says stage 0 triages abnormally short segments. (it opens with a banner marking it as the historical validation record and pointing here.)
- `outcomes/core/__init__.py` describes the legacy geometric algorithm, ruler units, `displaced_outside`, confidence scores and the `validation_status` workflow. It does not mention the v6 cascade at all.

**Parameters and imports that have no effect.**
- `Stage2PelletStableUntouched` is constructed with `commit_distance_radii=1.5` (`detector.py:115`). The attribute is stored (`stage_2:85`) and never read. `start_end_window` is likewise stored (`:86`) and never read, and the feature its docstring names as an input, `pellet_position_start_end_distance_in_radii`, is only ever set to `None` in one early-return branch (`:116`) — it is never computed.
- `stage_2` imports `detect_tray_motion_onset` (`:34`) and never calls it. It also defines `ANCHOR_BACK_OFFSET = 10` (`:53`), used only inside a comment.
- `DISPLACED_VANISH_GUARD_CLASSES` is imported by `detector.py:88` and never used.

**Failures that are swallowed.** `process_batch` (`core/batch.py`), which `mousereach-detect-outcomes` runs, catches every exception per video, prints `FAILED: <message>`, and continues (the CLI no longer has a loop of its own). Nothing is raised and no file is written; a video with a corrupt pose file simply has no outcomes file afterwards. The watcher's reprocess path is better: `watcher/orchestrator.py:1994-1998` logs the step as failed, marks the video failed, and re-raises. Inside stage 98 and the pixel guard, every video-access failure becomes a silent `continue`.

---

## Configuration

There is almost none. This subsystem has **no config file, no environment variables and no tunable settings** — nothing under `v6_cascade/` reads `os.environ` or `mousereach.config`. Every threshold in the cascade is a module-level constant in the stage file that uses it. Changing behaviour means editing code.

The only things that vary at runtime:

| What | Where | Effect |
|---|---|---|
| `legacy=True` | `core/batch.py` `process_single`, passed through by `process_batch` | Runs the old geometric detector: different algorithm, different output shape, different version string. Reached by `process_single(..., legacy=True)` from Python or by `mousereach-detect-outcomes --legacy` |
| `video_dir` | `core/batch.py:145-151`, defaults to searching the output directory | If no video file is found, the pixel-based artefact guard and stage 98 both become no-ops. Displaced commits that would have been triaged are committed instead. Nothing reports that this happened |
| Tray type | `watcher/orchestrator.py:1062`, `:1971` (the Run Pipeline tab's "Run chosen videos..." runs these) | Tray `E` or `F` → the whole step is skipped, no file written |
| Whether reaches exist | `core/batch.py:199-202` | No reach file → empty reach list → stage 7 and most touched stages defer, stage 4 loosens; net shift toward `untouched` and toward triage |

The stage list itself (`detector.py:112-146`) is hard-coded and identical for every video. There is no way to enable, disable or reorder a stage without editing `detector.py` or the stage's constants.

---

## filed is final

A new version of this algorithm is used only for videos that are not filed yet. A filed video's
result from this step is final: the version scan never marks a filed video to run this step again,
and a filed video's kinematics-only re-run never recomputes it (if the filed output is missing, that
re-run is given up and the filed results stand). To see how a new version would do on filed videos,
use the evaluation tools (or bring-current without finalize); they write outside Analyzed and never
replace a filed file. See docs/PIPELINE_AS_BUILT.md, "filed is final".

## added steps decide pellets the cascade sent to a person (6.2.0)

From version 6.2.0 the pellet outcome algorithm ends with added steps (`mousereach/added_steps`). After reach assignment a frozen chain of checks
looks at every segment the tool still calls open for a person (`review/triage_status.py`) and settles it or leaves it.

**The outcome steps and what each decides** (names as recorded in the file):

| step | says | from |
|---|---|---|
| `today` | the cascade's own outcome | only where the assignment step, not the cascade, sent the pellet, and the cascade's stage was stage 8 |
| `incell_v1` | displaced | a pellet-like object seen resting in the cell after the departure (stored pictures; several measures, in cell if any says so) |
| `gone_v2` | retrieved | nothing pellet-like left anywhere on the tray after the departure (with the later refusals of gone_v3) |
| `segstart_v3b` | displaced or retrieved | the pellet point and the picture at the segment's end; a "retrieved" stands only when the wide picture shows no new resting object |
| `U1b` | untouched | every sign of a miss |
| `forest_v3` | untouched | the reach chooser found no reach that moved the pellet |

A pellet's outcome is settled only when every step that speaks names the same class (untouched / displaced / retrieved) and, for a touched class, the
reach steps name one reach (docs/ALGO_4_REACH_ASSIGNMENT.md). **It stays with a person** when the steps disagree or none speaks (outcome open), when no
reach is agreed (reach open), when the cascade flagged it for a hand-score (bench) disagreement or it was reopened by rule, when a step could not run
for the video, and always when a person has answered it (it is then not open and not looked at).

**What a settled segment reads**: `outcome` = `untouched`, `displaced_sa` or `retrieved`; `flagged_for_review` false and no `flag_reason`; `stage` =
`added_steps:<the outcome steps, joined by +>`; `interaction_frame` kept only when it lies inside the named reach, else empty; and an `added_steps`
block with `outcome_decided_by` (`algorithm`: pellet outcome algorithm, `steps`), `reach_decided_by` (`algorithm`: causal reach assignment algorithm,
`steps`; empty for untouched), `reach` and `before` (what the cascade wrote). The file carries `added_steps_run`: the chain's name and hash, where the
calls came from (`calls`: computed, or precomputed with folder, batch and table hashes), when, how many pellets were open, how many were settled, and
why each other one stays with a person. A segment the steps do not settle is left as the cascade wrote it.

**A pellet without a call has one of two kinds of reason, never mixed.** NOT SURE: the chain judged it and a rule held it back (outcome open, reach
open, floor); the designed result, recorded per pellet with the rule in `added_steps_run.left_with_a_person` (`kind: "not sure"`), and the video is done.
COULD NOT RUN: nothing was judged (the chain not set up or not the frozen one, the drive or a file missing, a stage that failed twice, a stage that
left out a pellet, the forest's feature table empty for a video that has reaches, a video the chain holds in its own cache). Then nothing is decided
for the video at all, the cause is recorded per open pellet in `added_steps_could_not_run` (`kind: "could not run"`), the file keeps the version it
had (`detector_version` 6.1.0, the cascade's own stamp: the steps raise it to 6.2.0 only when their turn was complete) and is not marked done, so
the steps are tried again at the video's next pass or when it is sent again. The watcher logs a could-not-run as a WARNING and as a `failed` line of
the `added_steps` step in the processing log; the take-back's lot report counts them by cause.

**Where the chain lives.** Not in the package: the lab settings' section `added_steps` names its folder (`chain_dir`), its hash list (`hash_file`) and
further hash lists for the inputs it reads elsewhere (`extra_hash_files`); every listed file is verified before each run. **The switch**:
`added_steps.run_in_normal_processing` (on unless false). **The fallback**: when the chain cannot run nothing is written, the reason is logged as the
`added_steps` step, and the file is exactly the cascade's; the steps are tried again at the video's next pass. The previous algorithm is the tagged
commit before this version; filed videos are not re-run by the version change.

**Record of the previous version against this one** (unknown = sent to a person; counted by the lab on its own videos, figures and counts archived
in the `progress_report/history` folder of the lab's algorithm-improvement workspace):

| set | sent to a person before | settled by the added steps | differ from the person |
|---|---|---|---|
| 600-video sample (every pellet) | 1,002 | 452 (550 still sent) | 0 with the owner's rulings |
| sealed test set of two newer projects (308 videos, 55,669 reaches) | 986 | 426 | 12 pellets = 19 reaches, 0.034% of all reaches |
| test on the older project's videos | 400 | 188 | 0 |
| sealed test set of the older project (378 videos, 72,967 reaches) | 1,656 | 624 (38%) | 4 pellets (2 outcome, 2 reach) = 6 reaches, 0.008% of all reaches |
| the older project's open triage queue, first 1,120 videos | 5,089 | 1,699 | not scored (no answers) |

See docs/PIPELINE_AS_BUILT.md, the paragraph on the added steps.

**Checker answers.** The outcome of a pellet still open can also come from the blind AI checkers, when a person orders it for named videos.
It is saved as a person's triage answer is, under the name `decided by the checkers`, not as this algorithm's call. This includes a pellet open because the hand score disagrees with this algorithm's outcome:
the checkers' agreed answer settles it and the hand-score check does not ask again. See docs/PIPELINE_AS_BUILT.md, "checker answers".

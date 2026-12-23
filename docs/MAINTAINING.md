# Maintaining MouseReach

This page is for whoever looks after MouseReach: a person, or an AI assistant,
who did not build it and has no memory of how it came to be. It answers twelve
questions in order and links to the document that holds the detail. It does not
repeat those documents.

Two companions:

- [OPERATIONS_RUNBOOK.md](OPERATIONS_RUNBOOK.md): what runs when, how to check
  health, the common faults and their fixes in order, going back after a bad
  deploy.
- [FOR_AI_ASSISTANTS.md](FOR_AI_ASSISTANTS.md): what an AI assistant reads first
  and what it may do without asking.

One lab's own values (which computer, which folder, job times, the list of open
problems) are not in this repository. They are in **the lab's own notes**;
question 12 says what those must hold.

Words used here: the **storage root** is the shared pipeline folder every
machine can reach (the `nas_root` setting). The **processing root** is a
machine's own local working folder (the `processing_root` setting). The
**processing machine** is the one whose watcher runs in mode
`processing_server`. A **GPU PC** runs in mode `dlc_pc`.

---

## 1. What is this tool for, and what are its main parts?

MouseReach turns videos of mice doing the single-pellet reaching task into one
row per reach: when each reach happened, which pellet it was aimed at, what
happened to that pellet (retrieved, displaced, untouched), which reach caused
it, and the kinematics of every reach. Where the algorithms are not sure, a
person is asked in a review window, and that person's answer is the result.

The chain, in the order it runs:

| Part | What it does | Code | Document |
|------|--------------|------|----------|
| Intake and cutting | A multi-animal recording is checked, then cut into one video per animal | `watcher/`, `video_prep/` | PIPELINE_AS_BUILT.md, sections 1 to 3 |
| Pose | DeepLabCut tracks 18 points in every frame (GPU PCs) | `dlc/` | PIPELINE_AS_BUILT.md, section 3 |
| 1. Segmentation | Which pellet is in front of the slit at each frame: 21 boundaries, 20 pellets | `segmentation/v3` (tray-chain segmenter) | ALGO_1_SEGMENTATION.md |
| 2. Reach detection | Where every reach starts and ends | `reach/v8` | ALGO_2_REACH_DETECTION.md |
| 3. Pellet outcome | What happened to each pellet; unsure pellets go to a person | `outcomes/v6_cascade` | ALGO_3_OUTCOME_CASCADE.md |
| 4. Reach assignment | Which reach caused each outcome | `assignment/v2` | ALGO_4_REACH_ASSIGNMENT.md |
| Added steps | The last steps of algorithms 3 and 4: a frozen chain, kept outside the package and verified by hash before every run, that settles some pellets the earlier steps leave for a person | `added_steps/` | the module text of `added_steps/__init__.py`; PIPELINE_AS_BUILT.md |
| Checks and gate | Quality check, comparison with the bench hand scores, then either a review queue or on to kinematics | `watcher/review_gate.py`, `watcher/hand_scores.py` | README.md, "Checked against the hand scores before triage" |
| Review | Triage (outcome and causal reach), re-segmentation (boundaries), ground truth; desktop and phone windows | `review/` | REVIEW_TOOLS.md, PHONE_TRIAGE.md |
| Kinematics | Per-reach measurements with every person's answer applied | `kinematics/` | KINEMATICS_FIELDS.md |
| Filing | The finished video moves to `Analyzed/<project>/<cohort>/` | `archive/` | PIPELINE_AS_BUILT.md, section 8 |
| Export | Spreadsheets at reach, pellet, session, day or animal level | `export/` | RESULTS_EXPORT.md |

Around the chain:

- **The watcher** (`watcher/`) is the program that does all of the above
  unattended, one copy per machine, each doing that machine's part.
- **The dashboard** (`dashboard/`, tab 1 of the `mousereach` window) shows where
  every video is and what needs a person.
- **The watcher databases** are bookkeeping, not results: see
  WATCHER_DB_DICTIONARY.md. The folder a video is in is the record of its
  stage (DESIGN_FILESYSTEM_AS_STATE.md).
- **About 110 console commands** are declared in `pyproject.toml`; each one's
  help text is collected in CLI_REFERENCE.md.

What the chain is trying to achieve, so that a change can be judged: every
touched pellet attributed to the right reach, with that reach's start and end
frames right. A wrong decided answer is the worst outcome; an unsure pellet
sent to a person is the pipeline working.

## 2. On which machines does it run, and what does each do?

A machine's part is its **role**, set once with `mousereach-setup --set-role`
and stored as `watcher.mode` in that login's `~/.mousereach/config.json`
(README.md, "Machine Roles"):

| Role (`watcher.mode`) | Does | Does not |
|------|------|----------|
| Processing machine (`processing_server`) | Takes posed videos from `Processing/Posed`, runs algorithms 1 to 4 and the added steps, the checks, kinematics and filing; takes finished reviews back; hosts the review windows | Pose |
| GPU PC (`dlc_pc`) | Cuts recordings, poses the single-animal videos, hands them to `Processing/Posed` | Analyse or file (unless `watcher.also_process` is true) |
| Recording + GPU PC (`dlc_pc` with a recording window) | The same, but does no work inside its recording window, and can send finished recordings to the intake by itself (SENDING_RECORDINGS.md) | Work while recording can happen |
| Single machine (`standalone`) | Everything on one PC (STANDALONE_LAB.md) | |

Rules that follow from the roles:

- A node's liveness is read from its status file,
  `<storage root>/Processing/.node_status/<host>.json`
  (`mousereach-watch-status`), not from database rows.
- A fix to a review window reaches reviewers only when it is deployed where
  they run the window and the window is reopened: an open window keeps the
  code it started with.
- Every GPU PC is kept on the current main branch, review-only changes
  included.

**Choosing or changing a computer's role.** In the `mousereach` window, press
**Set up this computer** (top right; also on the dashboard and as the **Setup**
tab), pick a choice, press **Save** and restart the background processing if the
window says so. The `mousereach-setup` command asks the same and writes the same
settings:

| Choice in the window | `watcher.mode` | Meaning |
|---|---|---|
| Pose videos only | `dlc_pc` (`also_process` off) | Pose only |
| Run the pipeline only | `processing_server` | Analysis only; no graphics card needed |
| Both: pose first, help when idle | `standalone` | Pose and analysis on one PC |

The window also sets `watcher.resource_share` (10-100 percent, default 75) and
switches the two posing choices off on a computer with no usable graphics card.

`standalone` runs the other two roles' programs unchanged on one machine; the
opening text of `src/mousereach/watcher/standalone.py` explains how. A running
watcher keeps its old role until it is stopped by flag and started again.
Walkthrough: STANDALONE_LAB.md, section 2.

Order of work in its automatic watcher (`watcher/pose_first.py`): posing comes
first. Only while there is nothing to pose does it take new pipeline work (a
posed video, a finished review, a re-run), at most
`watcher.idle_pipeline_batch` (4) before it looks for pose work again; videos
already taken in are finished. With neither, it logs that it is idle (then every
30 minutes) and `mousereach-watch-status` shows "idle since". A failed pose is
offered again after 1 h, then 2 h, 4 h, at most 8 h apart, up to
`watcher.max_retries`; this holds on pose-only PCs too.

Which real machine has which role: the lab's own notes.

## 3. How do I install it on a new machine from nothing?

The general instructions are INSTALL.md (every dependency, step by step) and,
for a lab with one PC, STANDALONE_LAB.md. In short: a conda environment with
Python 3.10, DeepLabCut on a GPU PC, `pip install -e .` from a clone, then
`mousereach-setup --set-role "<role>"` and `mousereach-setup`.

What INSTALL.md does not say, and a maintainer needs:

1. **Roles come from the lab's profiles file.** `--set-role` only knows roles
   it can find. It looks, in this order, at the file named by the environment
   variable `MOUSEREACH_LAB_PROFILES`, at `~/.mousereach/lab_profiles.json`,
   and at a `lab_profiles.json` beside the setup module (a template to copy is
   `src/mousereach/setup/lab_profiles.json.example`). Without it the answer is
   "Unknown role" with an empty list. The variable is per login, so every new
   login sets it once, and the drive the file is on must already be mapped for
   that login.
2. **Settings are per login, the program is per machine.** One environment
   serves every login of a multi-user machine; each login runs
   `mousereach-setup` once. On the processing machine every login's settings
   must carry both `watcher.mode` and `watcher.db_path` (README.md,
   "Configuration File"), which the role fills in.
3. **Two copies of the code can exist on one machine.** An installation may
   keep the git clone on shared storage (edited, committed, pushed there) and
   install the environment from a separate plain copy on a local disk, so a
   half-finished edit never runs. Then the local copy is refreshed only from
   git (question 4), never by hand, and never copied back. GPU PCs in such an
   installation run straight from their own clone.
4. **A GPU PC's environment has no test tools.** pytest is in the `dev`
   extra, which a GPU PC does not install; on a GPU PC ask for import checks
   only, and run the tests where the change was made.
5. **Git hooks are not in the repository.** After every fresh clone, install
   the commit hooks again (`mousereach-doc-check --install-hook` for the
   document check; a lab's own guards if it has any) and set the clone's
   `user.email` before the first commit.
6. **`install.bat` and `deploy/install.bat` are old.** They assume folder
   names from an earlier layout and are on the open-work list; follow
   INSTALL.md by hand instead.

First-time steps for a new person's login on a shared processing machine:
OPERATIONS_RUNBOOK.md, 7.1, point 3.

## 4. How do I deploy a change, and how do I go back?

The change itself: one branch per change (`feature/`, `fix/` or `docs/` plus a
descriptive name), commit, push the branch, run the tests, merge into the main
branch. Commit rules are in CONTRIBUTING.md. Nothing is deployed from a branch.

Then each machine takes the main branch:

- **A machine that runs from its own clone (GPU PCs).** Decide first whether
  the watcher must stop. A pull under a running watcher is safe only when
  nothing under `src/mousereach/watcher/` changed and no function the watcher
  calls changed; prove it from the diff, do not assume it. Otherwise: stop by
  flag, wait for the clean exit, pull, run the import check, reinstall only if
  `pyproject.toml` changed, remove the flag, start. The exact steps are in
  OPERATIONS_RUNBOOK.md, "Updating a GPU PC".
- **A machine that runs from a separate runtime copy (a processing machine set
  up as in question 3, point 3).** Stop the watcher by flag, move the old copy
  aside under a dated name, extract the main branch's head from git into the
  runtime folder, reinstall only if `pyproject.toml` changed, remove the flag,
  start the watcher. A lab scripts this once; its own notes say where the
  script is. Read the script's header first.

Before any deploy: look at failing scheduled jobs first. A reinstall can
un-break a job that has been failing for weeks, and everything it had queued
then happens at once.

**Going back.** Two ways, both leave data alone:

1. *Revert and deploy.* Revert the merge commit on the main branch, push, and
   deploy as usual. This is the normal way and the only one for a GPU PC.
2. *Put the previous runtime copy back* (only where a runtime copy exists):
   with the watcher stopped by flag, rename the new folder away and the dated
   aside folder back to its name. Use it when the new code does not start at
   all. The clone then disagrees with what runs, so follow it with a revert.

An algorithm change has two more handles: the code before each algorithm
release is tagged (`pre-<what>-<date>`), and the segmenter can be switched
back without a deploy (`segmentation.algorithm` set to `multi` in the lab
settings file, or the environment variable `MOUSEREACH_SEGMENTER`). The added
steps can be switched off the same way (`added_steps.run_in_normal_processing`
false). Going back never touches filed videos: they keep the results they were
filed with.

## 5. What runs on a schedule, and how do I tell that a job failed?

The tool itself schedules nothing; a lab registers the jobs with its operating
system. What the tool expects to be running:

| Job | Command | When |
|-----|---------|------|
| The watcher | `mousereach-watch` | Always, started at logon; one per machine (a second start exits by itself) |
| A watcher guard (optional, lab-side) | Restarts a watcher that died, raises an alarm for one that hangs | Every few minutes |
| Backup sync (optional) | `python -m mousereach.watcher.backup --once` | Nightly |
| Session coverage (optional) | `mousereach-session-coverage --sessions-file <list>` | Nightly |

Inside the running watcher, on its own clock: the scan for new work every
cycle, the review return, the version scan of filed videos every 30 minutes
(`reprocess_scan_interval_seconds`), and the hand-score comparison of filed
videos when new scores arrive.

How failure shows:

- **Watcher**: `mousereach-watch-status` (the node's state, stopped videos and
  their reasons), `<processing root>/watcher_logs/watcher.log`, and the
  dashboard's "Needs your attention" section, which lists what a person must
  fix. A video that failed for a machine reason is retried by itself up to
  `watcher.max_retries` times; a video the algorithms could not decide is in a
  review queue, which is not a failure.
- **Scheduled jobs**: the job's own log and exit code. The backup exits
  non-zero and names what failed.

The real schedule and log places: the lab's own notes, and the operating
system's scheduler. The checks in order:
OPERATIONS_RUNBOOK.md.

## 6. Where does the data live, what must never be deleted or edited, and what are the backups?

Layout of the storage root (PIPELINE_AS_BUILT.md, "stage folders";
DESIGN_FILESYSTEM_AS_STATE.md):

| Place | Holds |
|-------|-------|
| `Unanalyzed/Multi-Animal`, `Unanalyzed/Single_Animal` | Intake: recordings waiting for a machine |
| `Processing/Posed` | Posed videos, and the files of every video waiting in a review queue |
| `Processing/Review/triage`, `Processing/Review/deep_review` | The review queues: one folder (bundle) per waiting video |
| `Processing/Failed`, `Processing/Quarantine` | Waiting for a person: errors, unreadable names |
| `Analyzed/<project>/<cohort>/` | The final results, beside each video |
| `Analyzed/Archive` | Superseded results; every reader skips it |
| `review_records/` | The durable copy of every person's review answers |
| `pipeline_versions.json`, `mousereach_lab_config.json`, `priority_order.json` | Declared versions, lab settings, the work order |
| `watcher_central.db` | The shared record between machines |

Each machine's processing root holds its working copies, its own watcher
database, `watcher_logs/`, and `_finished_elsewhere/` (README.md, "Data Flow").

**Never deleted:**

- **Multi-animal recordings.** They are the only source of every single-animal
  video and cannot be recorded again. No tool, purge or cleanup removes one.
  Single-animal videos are derived, but are not deleted routinely either.
- **A person's work**: review answers (`*_causal_review.json` and
  `review_records/`), boundaries a person set (`*_segments.json` with
  `boundary_source` human), ground truth, the deep-review cleared marker.
- **Guard files.** Three retired folder names exist as files on purpose so
  that old code stops with an error instead of rebuilding the old folder. If a
  program trips over one, fix the program.
- **Anything in `_finished_elsewhere/`** before the check README.md describes.

**Never edited by hand:**

- A bundle's algorithm files, to take a pellet off a queue. Un-flagging a
  pellet in the outcomes file strands the bundle: the return scan no longer
  sees a triage pellet and never takes the folder back. Only an answered
  review record, or ground truth, clears a pellet.
- Review records, by anything but the review tools' own save
  (`save_causal_review`): readers merge every copy and take the newest
  statement, so an edit to one copy is undone or never applied.
- Filed results. Filed is final (question 8).
- The watcher databases while watchers run. They are SQLite files, and the
  shared one is on a network share: read it only with short indexed queries,
  and to measure anything copy the file and query the copy.

**Backups.** `mousereach.watcher.backup` copies the folders named in the
`backup` section of the machine's settings from `source_root` to `backup_root`
with robocopy, adding and updating files and never deleting on the backup
side. Which folders it covers is a setting, so check the list: a folder that is
not listed is not backed up by this job. The durable review store
(`review_records/`) is a second copy of people's answers, not a backup of
anything else.

## 7. A user reports the tool does not start, or a queue does not move: what do I check?

The ordered checks are in OPERATIONS_RUNBOOK.md, "Faults". The three ideas
behind them:

1. **Read the watcher's own account first.** `mousereach-watch-status`, then
   the log from its last start line. A watcher runs under one login and uses
   that login's settings, not yours.
2. **A full folder is not a backlog.** `Processing/Posed` is mostly videos
   waiting in review; "idle" in a status snapshot is usually the moment between
   two items.
3. **Stop only by flag.** `watcher_stop.flag` in the processing root, then
   wait. Never end the process: a killed pose or a killed filing step is lost
   or half-done work.

## 8. What are the standing rules a maintainer must not break?

Data safety:

- Multi-animal recordings are never deleted.
- Recording is never disturbed. A recording PC does no pipeline work inside
  its recording window, and an update that stops its watcher happens outside
  that window. Whether a PC is recording is judged by its recording file
  growing, not by processor load; nobody closes a recording program on an
  inference.
- A GPU PC or recording PC is never restarted remotely. Fix in place; a needed
  restart is work for a person at the machine.
- `mousereach-watch --once` and the "Run Once" button are real runs that change
  state. Only `--dry-run`, `mousereach-watch-status`,
  `mousereach-watch-toggle --status` and `mousereach-watch-recorders --list`
  are safe looks.
- Tests and ad hoc checks never write into live folders (TEST_GUARD.md).
- A repair of live files is first a dry run that lists every change, then
  applied with the watcher stopped by flag and a backup of each changed file.
- A video is in exactly one place: one review queue, one pipeline step, or
  filed.
- Videos are processed under the name a person gave the recording. Nothing
  automatic names a recording, and inputs are multi-animal recordings: single
  videos are not fed in to skip the cut.

Review answers:

- A person's names, boundaries and answers are final. They are applied to every
  later step, nothing re-derives them, and none is dropped because pose or
  frames seem to contradict it.
- An answer is tied to its frames, not to a pellet or segment number. After
  any re-cut an answer follows its frames onto the same presentation, or its
  pellet is asked again with the earlier answer shown. None is voided.
- An answered review record reads downstream as a person's answer whoever
  wrote it. So an algorithm's decision is never stored as a review record; it
  comes from a pipeline step with its own source. A suggestion for a reviewer
  lives in its own sidecar file (`review_records/triage_suggestions/`).
- Every hold must be visible in the review window with a reason the reviewer
  can resolve there. A step that broke is retried; only a step that ran and
  could not decide goes to a person.
- The hand-score check has no exemptions. No project and no mismatch pattern
  is excused, and neither side is presumed right: a person decides.
- Review queues are live: any file in a bundle may be new human work.

Versions and results:

- **Filed is final.** A filed video's boundaries, reaches, outcomes and causal
  reaches are never re-run by a version change. Only kinematics are
  recalculated. Only a person's explicit command reopens a filed video.
- A change that alters analysis output raises that step's version (question
  9).
- The pose model is not retrained or relabelled as a fix. Where pose is wrong
  on a video, the later steps cope or send the pellet to a person.
- The reach detector is left as it is: moving reach starts and ends changes
  the kinematics of every filed video.
- An algorithm change adds no new wrong decided answer, whatever review work
  it saves. Doubt goes to a person.
- Only pillar trays are segmented and scored against hand scores; easy and
  flat trays pass through as one span.

Repository:

- The repository holds the tool, never one lab's facts (paths, machines,
  people, counts measured on its recordings). Credentials are never written
  anywhere.
- Terminal output is ASCII only: one other character crashes a command on a
  Windows console.

## 9. How do I add or change an algorithm step or a field safely, and how are versions handled?

**Where the work happens.** Algorithm work is done on a copy of the code with
its own environment and its own settings, pointed at scratch folders, never in
the live pipeline. An improvement reaches the tool only as a normal reviewed
change. RECALIBRATION_PLAYBOOK.md is the procedure for re-tuning after a new
pose model or a changed rig.

**The bar.**

- Evaluate on everything, not a sample: the rare cases are where the
  algorithms fail. Score against people's answers matched by frame window,
  never by pellet number or reach id.
- Zero new wrong decided answers on the cases the current version already
  decides; a pellet the new step is unsure of goes to a person.
- A rule found by searching reviewed pellets is judged on videos it never saw,
  grouped by video.
- A new rule sits at the very end of its algorithm's chain, where every
  existing check has already declined. In front of an existing check it could
  overrule that check on cases nobody reviewed.
- The steps must stay faster than recording adds videos.

**Versions.**

- Each step stamps its outputs with a version constant: `segmentation/core/
  engine.py` (`TRAY_CHAIN_VERSION`), `reach/v8/__init__.py`,
  `outcomes/v6_cascade/__init__.py`, `assignment/v2/assign.py`, and
  `FeatureExtractor.VERSION` for kinematics. `pipeline/versions.py`
  (`code_stamped_versions`) reads them.
- `<storage root>/pipeline_versions.json` declares the current versions for
  the whole installation. Raise the constant, the package version and the
  declaration in the same change.
- **An existing output is kept when its version is at least the step's
  floor.** The floor is `minimum_versions` in the declaration, else a fixed
  number in the code (`DEFAULT_MINIMUM_VERSIONS`), lowered by anything listed
  under `compatible_versions`. Raising the current version does not raise the
  floor. Newer is always accepted; there is no list of rejected versions.
  (PIPELINE_AS_BUILT.md, "an existing output is kept when its version is at
  least the step's number".)
- Kinematics are the exception: they are recalculated, never reused, and a
  filed video's kinematics are recalculated when the declared extractor
  version moves.

**What a new version reaches.**

- Videos not yet analysed: automatically.
- Filed videos: never (filed is final).
- Videos waiting in a review queue: not by themselves. The version scan looks
  at filed videos only, and a waiting bundle is compared with the floors only
  when it returns. To send waiting videos through a new step, a person orders
  a take-back: `mousereach-rerun-from-segmentation` (re-cut and run
  everything), or with `--added-steps` (run only the added steps, nothing
  re-cut). People's answers travel with the bundle. What the command refuses
  is listed in its help text and in REVIEW_TOOLS.md.

**The added steps** run a chain that is deliberately frozen: its folder and
hash lists are named in the lab settings file (section `added_steps`), every
hashed file is verified before each run, and the chain is never edited. A
video they cannot run on is tried again at its next pass, with the cause
recorded; a failed stage never looks like a judgement. A new quirk is handled
in `added_steps/runner.py` with a test.

**A new or changed field.** A field can be computed and then lost between a
stage and the data. After the change, run
`python -m mousereach.pipeline.field_audit` and check that the
field varies, not merely that it is filled (FIELD_AUDIT.md). Update
WATCHER_DB_DICTIONARY.md for a database column and KINEMATICS_FIELDS.md or
REACH_KINEMATIC_DATA_DICTIONARY.md for a result column; the commit check
(CONTRIBUTING.md) will ask for the matching document anyway.

## 10. What is unfinished or known to be broken, and where is that tracked?

Open problems are tracked outside the repository, in the installation's own
issues list (one item per problem, each with what "done" looks like; the item
is deleted when done); the lab's own notes say where. The repository has no
issue tracker in use.

Known at the time of writing, so nobody is surprised:

- The per-step commands (`mousereach-triage-outcomes`,
  `mousereach-review-pellet-outcomes`, the three `advance` commands) do not
  get a video to a filed result, and some stop with an error. The route is the
  watcher or the Run Pipeline tab (README.md, "Running without the automatic
  watcher").
- `mousereach-sync-watch` stops with an error on start (SYNC_TO_DATABASE.md).
- `install.bat`, `deploy/install.bat` and `deploy/MouseReach-Toggle.bat`
  search folder names of an earlier layout.
- `mousereach-setup --set-role` says "Unknown role" without saying where it
  looked when the profiles file cannot be found.
- `docs/DOC_COVERAGE.json` lists per-folder agent files that are not in the
  repository.
- PIPELINE_AS_BUILT.md is accurate but reads as a sequence of changes, not as
  a description; start from this page and search it for the heading you need.
- DESIGN_FILESYSTEM_AS_STATE.md is partly built; its status block says which
  parts.
- REVIEW_TOOLS.md carries its own short list of what is wrong at its commit.
- **The checkers command is not on the main branch.** A command that runs
  blind AI checkers over the triage queue by itself is in build on its own
  branch. As built it needs an API key held in an environment variable and
  spends API credits; a way to run it under an account sign-in with no key is
  wanted and not built. Until it is merged with its own document, nothing in
  the tool calls a model, and nothing in the tool needs a key or an account.

## 11. I am an AI assistant starting cold in this repository. What do I read first, and what may I do without asking?

Read [FOR_AI_ASSISTANTS.md](FOR_AI_ASSISTANTS.md). It is written for any
assistant, whatever its vendor.

## 12. Which settings are per machine or per user, where are they, and what are the right values?

| Where | Scope | Holds |
|-------|-------|-------|
| `~/.mousereach/config.json` | One login on one machine | `processing_root`, `nas_root`, everything under `watcher.*`, `backup.*` |
| `~/.mousereach/machine_role.json` | One login on one machine | The role chosen with `--set-role` |
| Environment variable `MOUSEREACH_LAB_PROFILES` | One login (or the machine) | Where the lab's profiles file is |
| The lab's profiles file (`lab_profiles.json`) | The lab | One profile per machine role: the defaults `mousereach-setup` writes |
| `<storage root>/mousereach_lab_config.json` | The lab | `hand_scores`, `filing`, `segmentation`, `added_steps`, `dashboard_focus` |
| `<storage root>/pipeline_versions.json` | The lab | Declared versions and floors (question 9) |
| `<storage root>/priority_order.json` | The lab | Which video comes next, for machines and reviewers alike (WORK_PRIORITY.md) |

Rules for changing them:

- A lab fact goes in the lab file once, never into each person's own settings.
  A personal `config.json` may override a lab setting for that person (except
  `filing`), and that is rarely what is wanted.
- Change one key at a time, keep a copy of the file beside it first, and keep
  it valid JSON. A lab settings file that cannot be read holds videos rather
  than guessing (README.md, "Lab settings file").
- Keep each profile in step with what its machine really runs, so a reinstall
  reproduces the machine.
- In code, load watcher settings with `WatcherConfig.load()`. `WatcherConfig()`
  ignores the user's file and silently gives defaults.
- A running watcher follows edits to the work order, the lab settings file and
  the recording settings without a restart; other `watcher.*` keys are read at
  start.

The settings that matter most, with what each does: README.md ("Configuration
File", "Lab settings file"), SENDING_RECORDINGS.md (the recording outbox),
WORK_PRIORITY.md, and the comments beside each key in `WatcherConfig`
(`src/mousereach/config.py`).

**The lab's own notes** are one private file, outside this repository, that
holds: each machine with its role, login and environment; where the git clone
is, and where the runtime copy and its previous copy are; the storage root and
each processing root; the deploy script; the scheduled jobs with their times
and logs; what is backed up, and where; the lab's profiles file; the list of
open problems; how to install the commit guards; who decides on deploys and
data repairs. If you cannot find the file, ask the lab; do not guess paths. On
any machine, `mousereach-setup --show` and
`python -c "import mousereach; print(mousereach.__file__)"` show the settings
and the copy of the code really in use.

---

## Not verified

Stated here from the notes of the previous maintainer and not re-checked
against the code for this page:

- That some of the processing machine's commands should be absent from a GPU
  PC's environment: the previous maintainer's notes say so for a CPU posing
  command that `pyproject.toml` no longer declares.
- The exact list of settings a running watcher re-reads without a restart,
  beyond the recording settings, the lab settings file and the work order.
- Whether every purge command refuses a multi-animal recording. The rule is
  stated in question 6; no single guard in the code enforces it everywhere.

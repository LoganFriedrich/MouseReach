# MouseReach operations runbook

For the person or assistant on call for a running installation. It assumes you
have read [MAINTAINING.md](MAINTAINING.md), questions 1, 2 and 8. Machine
names, paths, task names and times are in the lab's own notes (MAINTAINING.md,
question 12); this page uses placeholders:

- `<storage root>`: the shared pipeline folder (`nas_root`).
- `<processing root>`: this machine's local working folder (`processing_root`).
- `<env>`: the conda environment MouseReach is installed in.

Every command here is typed in a prompt where `<env>` is active.

---

## 1. What runs, and when

| What | Where | When | Leaves behind |
|------|-------|------|---------------|
| Watcher | Every pipeline machine | Always; started at logon of the account that owns it | `<processing root>/watcher_logs/watcher.log`; `<storage root>/Processing/.node_status/<host>.json` |
| Inside the processing machine's watcher: scan, then a drain of ready items, then scan again | Processing machine | Continuously; `watcher.drain_seconds` sets the drain, `watcher.pipeline_lanes` how many videos run side by side | The same log |
| Review return (finished reviews go back into the pipeline) | Processing machine's watcher | Every scan | `review_status_cache.json` in the processing root |
| Version scan of filed videos | Processing machine's watcher | Every 30 minutes | Marks a filed video for a kinematics-only re-run when its review or the extractor version changed |
| Sending recordings | A recording PC's watcher with `watcher.recording_outbox` set | Outside the recording window | `watcher_logs/recording_sends.jsonl` |
| Backup sync | One machine | Nightly, as a scheduled job | Its own log; exits non-zero on failure |
| Session coverage | One machine | Nightly, as a scheduled job | `<list>.coverage.json` beside each priority list |

Nobody is expected to watch these. A job that can fail without recovering by
itself and without showing in the dashboard or a status file has a defect:
write it on the open-work list and fix the job.

## 2. Health check, in order

1. **Is each watcher alive?** `mousereach-watch-status` on the machine, or read
   `<storage root>/Processing/.node_status/<host>.json` from anywhere: its time
   is rewritten on every loop turn and at each item's start.
2. **What does the dashboard say needs a person?** Tab 1 of `mousereach`,
   section "Needs your attention". The lists behind it are
   `<storage root>/attention/<host>_hand_scores.json`.
3. **Are there stopped videos?** `mousereach-watch-status` lists failed videos
   with their reasons; the dashboard has the same list with a Re-run button.
4. **Did the scheduled jobs run?** Each job's log and last exit code.
5. **Is every video accounted for?** `mousereach-reconcile` checks each video
   against "done" from files only; `mousereach-census` counts videos by place.

Read a log from its last start line, not by timestamp: find the line
"Starting watcher daemon", then read what follows. Traceback lines carry no
timestamp, so a filter on time lets old errors through or drops new ones.

Four ways a node's state is misread:

1. A claim file's modified time is a heartbeat, renewed about every 30
   seconds, not the time the claim was made.
2. "idle" in `mousereach-watch-status` is usually the moment between two
   items. Read the log before concluding anything.
3. "archived" in a GPU PC's log means handed to the shared folder, not filed.
   Filing happens on the processing machine.
4. The watcher database mixes clocks: columns the program writes are local
   time, `created_at` is UTC, and the status tool's activity list prints UTC
   while `watcher.log` is local.

## 3. Starting, stopping and pausing a watcher

**Stop**: create the file `watcher_stop.flag` in the machine's processing root
and wait. The flag is read between items; whatever is running is allowed to
finish. On the processing machine that is within the lane stop limit (up to
600 seconds, plus the scan in progress). On a GPU PC a pose takes many minutes:
wait at least 15 minutes before calling a stop stuck. The log line is "Watcher
daemon stopped".

Never end the process, and never end a scheduled task that wraps it: a wrapper
kills everything it started, and a killed pose or filing step is lost or
half-done work.

**Start**: remove the flag, then start the watcher the way that machine starts
it at logon (its scheduled task, or its Startup-folder launcher). A start while
the flag is still there is refused with a message that names the file and its
age, and a non-zero exit code. A second start beside a running watcher exits by
itself: one machine-wide lock allows one watcher.

**Pause** (work stops, the program stays up): `mousereach-watch-toggle
--pause` / `--resume`, which sets `watcher_paused.flag`. A recording PC also
pauses itself (README.md, "Pausing while recording").

**After a start** the processing machine's watcher first puts interrupted work
back, then scans. The first scan is the long one, because the review return
looks at every bundle in both queues; later scans reuse a per-bundle status
kept on disk. If that file is missing, or a deploy changed the code that
computes the status, the first pass re-reads every bundle at about a second
each. Plan a deploy with that in mind.

## 4. Updating a GPU PC

The clone is the running code. First decide: live pull, or stop first.

A live pull is allowed only when nothing under `src/mousereach/watcher/`
changed in the range and no function the watcher calls changed. To decide:

1. `git fetch origin` as its own command, and check the range is not empty
   before comparing anything (a stale ref makes everything look identical).
2. Read the whole commit range and its files yourself; resolve every changed
   hunk to its enclosing function.
3. If any doubt remains, stop first. A clean stop costs minutes; a wrong live
   pull can break the running watcher.

Stop-first procedure:

1. Create `watcher_stop.flag` in the processing root. Wait for "Watcher daemon
   stopped" in the log and for the process to exit.
2. `git fetch`, then `git pull --ff-only origin <main branch>`.
3. Import check: `python -I -c "import mousereach.watcher.orchestrator"`.
4. Only if `pyproject.toml` changed in the range: `pip install -e . --no-deps`
   now, while the watcher is stopped. Console commands are created at install
   time, and the install fails while the watcher's own command is running.
5. Delete the flag.
6. Start the launcher the machine uses at logon, in the session of the account
   that owns the watcher, not elevated.
7. Confirm in the log: "Starting watcher daemon" after the restart and no
   Traceback after that line. Afterwards check that the wanted commit is an
   ancestor of what is checked out (`git merge-base --is-ancestor <commit>
   HEAD`): the main branch may have moved while you waited.

Do it outside the PC's recording window. Never leave backup files in a
Startup folder: Windows opens every file there at logon.

## 5. Deploying to a processing machine that runs from a runtime copy

1. Check for failing scheduled jobs; understand each before going on.
2. Check that nobody has a MouseReach window open if `pyproject.toml` changed:
   an open window locks its command file and the reinstall then fails half-way
   (the package still imports, the commands are gone until a clean reinstall).
   A code-only deploy needs no reinstall and is not blocked by open windows.
3. Stop the watcher by flag and wait for the exit.
4. Move the old runtime copy aside under a dated name.
5. Extract the main branch's head from the clone into the runtime folder
   (`git archive`), from a clean clone that is on the main branch.
6. Reinstall (`pip install -e . --no-deps`) only if `pyproject.toml` changed.
7. Remove the flag, start the watcher, confirm it in the log.
8. Tell reviewers to reopen their windows: an open window keeps the old code.

On Windows run the script that does this from PowerShell, not from a Git Bash
shell: there `tar` is a different program that reads `C:\...` as a remote host
and fails after the old copy has already been moved aside.

## 6. Going back after a bad deploy

Decide which it is:

- **The new code runs but decides wrongly**: revert the merge on the main
  branch, push, deploy as usual. For the segmenter or the added steps a
  setting switches them off at once while the revert is prepared
  (MAINTAINING.md, question 4).
- **The new code does not start**: with the watcher stopped by flag, check the
  new runtime folder, rename it away, rename the newest dated aside folder
  back to the runtime folder's name, remove the flag, start the watcher. Then
  revert on the main branch so the clone and the running code agree again.
- **A deploy stopped half-way** (the runtime folder is empty or partial, the
  flag is still in place): delete the empty folder, rename the aside folder
  back, run the deploy again from PowerShell. The flag is still there, so the
  second run only waits for a watcher that is already gone.

Videos the bad version already analysed: unfiled ones are redone only if the
step's floor is raised above the bad version (`minimum_versions` in
`pipeline_versions.json`); filed ones are named and re-run by a person's
command (`mousereach-route-to-queue`, or the dashboard's Re-run). Decide that
with whoever owns the data; it is never automatic.

## 7. Faults, in the order to check

### 7.1 A person cannot start MouseReach

1. Are they in a prompt where conda works (the conda prompt from the Start
   menu), with `<env>` activated? Plain PowerShell does not know conda for a
   new login.
2. Does the login see the shared drive? Drive mappings are per login.
3. `mousereach-setup --show`. No role, or `nas_root` unset: the login has
   never been set up. It needs `MOUSEREACH_LAB_PROFILES` pointing at the lab's
   profiles file (set once per login; open a new prompt afterwards), then
   `mousereach-setup --set-role "<role>"`, then `mousereach-setup`.
4. "Unknown role" with an empty list: the profiles file was not found. Check
   the variable and, first, whether the drive it names is mapped.
5. A refusal that names `watcher.db_path`: on the processing machine the
   login's settings say `processing_server` and name no database. Run the role
   step again.
6. "attempt to write a readonly database": another login created the SQLite
   side files (`-wal`, `-shm`). Check who owns them before anything else.
7. A command is "not recognized" after an install: a reinstall failed half-way
   because a window was open (5, point 2). Close the windows, reinstall.
8. The phone triage window closed by itself: it closes after 30 minutes
   without input, with a warning in its tab title first (PHONE_TRIAGE.md).

### 7.2 The watcher is not running, or will not start

1. Is `watcher_stop.flag` in the processing root? Then it is stopped on
   purpose, or the flag was forgotten. Find out who set it before removing it.
2. Is the owning account logged on? A watcher started at logon runs in that
   account's session; if the session was logged off (not merely disconnected),
   nothing runs until the account signs in again. After a machine restart
   nothing runs until then either. Never log such a session off.
3. Read the end of `watcher.log`, and the launcher's own output file if it has
   one. "Another watcher instance already holds the singleton mutex" means one
   is already running.
4. "waiting" in the status: the shared drive does not answer. The watcher
   waits and resumes by itself; fix the drive (7.6), not the watcher.
5. A main loop that keeps failing says so in the log and waits longer each
   time: read the Traceback after the last start line.

### 7.3 New recordings are not picked up

1. Is the file's name readable? An unreadable name goes to
   `Processing/Quarantine` (`mousereach-watch-quarantine --list`).
2. Is it a failed recording? A recording that is too short or too small is set
   aside in `Processing/Review/_Problematic` with a reason file
   (RECORDING_ISSUES.md).
3. Is it still changing? A file is taken only after it has stopped changing.
4. Is the GPU PC paused: its recording window, a listed recording program
   open, or a hand pause (`mousereach-watch-toggle --status`)?
5. Was the recording never sent from the recording PC? See
   SENDING_RECORDINGS.md and `watcher_logs/recording_sends.jsonl`.
6. Is the GPU PC's watcher alive (section 2)?

### 7.4 Posed videos are not analysed

1. Is the processing machine's watcher alive and past its first scan?
2. The intake limit: the processing machine takes a new posed video in only
   while fewer than `watcher.max_local_pending` videos that intake brought in
   are being processed. Re-runs and review returns do not count against it.
   The message saying intake is waiting is a DEBUG line, so a log at INFO does
   not show it.
3. Held for hand scores: the video was analysed and waits for its session's
   scores (dashboard, grey line), or needs a person (red line). README.md,
   "Checked against the hand scores before triage", says what to fix in each
   case. If the lab settings file cannot be read, every analysed pillar video
   is held until it is fixed.
4. Failed: `mousereach-watch-status` names the reason. A machine fault is
   retried up to `watcher.max_retries` times; after that
   `mousereach-watch-reprocess <video>` gives the retries back.
5. Do not judge by counting `Processing/Posed`: most of what it holds is
   waiting in a review queue, and the processing machine removes a video's
   files from there as it takes it in.

### 7.5 A review queue does not move

1. Is anyone answering? The queue is the set of bundle folders; a pellet is
   cleared only by an answered review record for its frames, or ground truth.
2. Is the watcher running? Finished reviews are taken back by the watcher's
   return scan, 10 to 50 per scan. Without a watcher:
   "Release finished videos" on the Review Queues tab, or the Run Pipeline tab.
3. Is the bundle finished? Triage: every open pellet answered. Re-segmentation:
   the cleared marker is there AND a person set or confirmed every boundary in
   the Segmentation Fixer since the video arrived. A video sent there for a
   reason other than segmentation, with pellets still open, is finished in the
   re-segmentation review window (REVIEW_TOOLS.md).
4. Is a window holding it? An open review window claims its video.
5. Is the filming the problem (started late, ended early, segments missing,
   unusable)? The reviewer presses **Bad video, or a segment is missing** in either review
   tool, says which pellets are usable, and the video can move on or leaves the
   queue for good (REVIEW_TOOLS.md, "Bad video, or a segment is missing").
6. Is the bundle stranded? If someone edited its outcomes file so that no
   pellet is flagged, the return scan sees no triage pellet and never takes it
   back, and no window offers it. That is a repair (section 8); do not
   hand-edit further.
7. An answered pellet that comes back: read the banner. A pellet is asked
   again when a re-cut could not place its earlier answer, when it was routed
   back on purpose, or when it disagrees with the hand score.

### 7.6 The shared drive dropped

Watchers wait and resume by themselves; nothing needs stopping or restarting
(README.md, "If the shared drive drops"). To map the drive again for a login,
use a `.cmd` file or PowerShell with single-quoted paths: a Git Bash shell
collapses the leading `\\` of a network path and the command then fails with a
false "network name not found". An elevated prompt does not see the login's
drive letters; use the full network path there. While the storage itself is
down, do not poll it.

### 7.7 A GPU PC looks dead

1. Read its status file and its log before anything else (section 2).
2. Quiet after a restart of the PC usually means nobody has signed in yet.
3. A watcher that seems hung may be waiting on the shared record: look for a
   resumed cycle in the log before stopping it.
4. Never search the shared drive recursively from a GPU PC: the watcher and
   everything else on that PC share one connection to the storage, and a
   recursive walk starves the watcher for hours.
5. A pose takes nearly all of the graphics card's memory. A second GPU program
   on that card fails, or makes the pose fail.
6. Never restart the PC remotely. Report a needed restart as work for a person
   at the machine.

### 7.8 The added steps report "could not run"

Nothing was written and the video is tried again at its next pass; it is not
stuck. The cause is recorded in the outcomes file
(`added_steps_could_not_run`) and in the watcher log. In order: is the chain
folder reachable; does every file match its hash list (a changed file is
refused, never replaced); are the chain's small input files present (a missing
one is put back from its permanent copy only when the copy matches the hash
list); does the interpreter named in the lab settings exist. The failing
stage's own log is under the run folder named in the settings. To take the
steps out of normal processing while this is sorted out:
`added_steps.run_in_normal_processing` false.

### 7.9 All machines stall on the shared record

The shared record is a SQLite file on a network share. One long reader blocks
every writer, and a waiting writer blocks new readers. Find and stop the long
reader (an analysis script, a database browser left open). Analyses read a
copy, never the live file.

## 8. Repairing live data

1. Write the repair so that it first runs dry and lists every change.
2. Stop the watcher by flag after a full cycle; check no review window holds a
   claim on what you will change.
3. Back up each file you change, beside it or in one dated folder.
4. Apply. For a review answer, go through the review tools' own save so that
   every copy and the index agree.
5. Remove the flag, start the watcher, and check the first scan's log.
6. Record what was changed and why where the installation keeps its
   corrections.

If a command you started was interrupted or refused part-way, look at once
for what it already did (moved files, written rows). An interruption is not a
rollback.

---

## Not verified

- The 15-minute wait for a GPU PC's stop rests on measured pose times of one
  installation, not on a limit in the code.
